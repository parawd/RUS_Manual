"""训练 RU 基线和双残差 RUS，并比较验证集与测试集上的增益。"""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

from data import add_dataset_arguments, load_dataset_from_args
from metrics import multilabel_metrics
from model import StagedRUS, classification_loss
from residual import residual_coefficients
from train import ru_regularizers


def batches(loader, device):
    for views, labels in loader:
        yield tuple(view.to(device) for view in views), labels.to(device)


def loss_for_stage(model, ib, projected, fusion, labels, stage, args):
    losses = []
    target = fusion["Hf"].detach()
    if stage != "s":
        losses.extend(ru_regularizers(model, ib, projected, fusion, labels, args))
        losses.append(args.lambda_decoder * F.mse_loss(fusion["H_hat"], target))
        losses.append(classification_loss(fusion["logits_ru"], labels))
    if stage != "ru":
        # alpha 只用于校准重构，零门控也不影响残差头继续学习。
        residual = target - fusion["H_hat"].detach()
        losses.append(args.lambda_rec * F.mse_loss(fusion["delta"], residual))
        logits = fusion["logits_ru"].detach() + fusion["gamma"] * fusion["delta_logits"]
        losses.append(args.lambda_cls * classification_loss(logits, labels))
    return torch.stack(losses).sum()


def train_stage(model, loader, device, stage, epochs, lr, args):
    model.set_stage(stage)
    model.train()
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad), lr=lr,
    )
    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        for views, labels in batches(loader, device):
            optimizer.zero_grad(set_to_none=True)
            ib, projected, fusion = model(views)
            loss = loss_for_stage(model, ib, projected, fusion, labels, stage, args)
            if not loss.isfinite():
                raise FloatingPointError(f"{stage} 第 {epoch} 轮出现非有限损失。")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        print(f"{stage:>5} {epoch:>3}/{epochs}  loss={loss_sum / len(loader.dataset):.6f}", flush=True)


@torch.no_grad()
def calibrate_residuals(model, train_loader, device, args, *, fit_ridge):
    """只用训练集估计 alpha，并选择性保留岭回归对照系数。"""
    model.eval()
    cross = delta_sq = 0.0
    count = 0
    for views, _ in batches(train_loader, device):
        _, _, fusion = model(views)
        residual = (fusion["Hf"] - fusion["H_hat"]).double()
        delta = fusion["delta"].double()
        cross += (residual * delta).sum().item()
        delta_sq += delta.square().sum().item()
        count += delta.numel()
    alpha = cross / (delta_sq + count * 1e-8)
    model.alpha.fill_(min(1.0, max(0.0, alpha)))

    if not fit_ridge or args.no_ridge:
        return None
    weight, bias = residual_coefficients(
        model, train_loader.dataset, args.batch_size, device, args.seed,
        passes=1, ridge=args.ridge_penalty,
    )
    return {
        "weight": weight.to(model.alpha),
        "bias": bias.to(model.alpha),
    }


@torch.no_grad()
def evaluate(model, loader, device, *, include_synergy=True, ridge=None):
    model.eval()
    totals = {}
    multilabel_logits, multilabel_targets = {}, []
    for views, labels in batches(loader, device):
        _, _, output = model(views, include_synergy=include_synergy)
        target = output["Hf"]
        reconstructions = {"ru": output["H_hat"]}
        classifiers = {"ru": output["logits_ru"]}
        if include_synergy:
            reconstructions["rus"] = output["H_recon"]
            reconstructions["raw_rus"] = output["H_hat"] + output["delta"]
            classifiers["rus"] = output["logits_rus"]
        if ridge is not None:
            reconstructions["ridge"] = output["H_hat"] + F.linear(output["S"], ridge["weight"], ridge["bias"])
        values = {
            f"mse_{name}": (prediction - target).square().mean(dim=1).sum()
            for name, prediction in reconstructions.items()
        }
        if model.multilabel:
            multilabel_targets.append(labels.cpu())
            for name, logits in classifiers.items():
                multilabel_logits.setdefault(name, []).append(logits.cpu())
        else:
            for name, logits in classifiers.items():
                values[f"ce_{name}"] = F.cross_entropy(logits, labels, reduction="sum")
                values[f"acc_{name}"] = (logits.argmax(dim=1) == labels).sum()
        for name, value in values.items():
            totals[name] = totals.get(name, 0.0) + value.item()

    metrics = {name: value / len(loader.dataset) for name, value in totals.items()}
    if model.multilabel:
        labels = torch.cat(multilabel_targets)
        for name, logits in multilabel_logits.items():
            scores = multilabel_metrics(torch.cat(logits), labels)
            metrics.update({f"{metric}_{name}": value for metric, value in scores.items()})
    if include_synergy:
        metrics["gain_rec"] = metrics["mse_ru"] - metrics["mse_rus"]
        metrics["gain_rec_raw"] = metrics["mse_ru"] - metrics["mse_raw_rus"]
        if model.multilabel:
            metrics["gain_cls"] = metrics["bce_ru"] - metrics["bce_rus"]
            for name in ("f1_micro", "f1_macro", "subset_acc"):
                metrics[f"gain_{name}"] = metrics[f"{name}_rus"] - metrics[f"{name}_ru"]
        else:
            metrics["gain_cls"] = metrics["ce_ru"] - metrics["ce_rus"]
            metrics["gain_acc"] = metrics["acc_rus"] - metrics["acc_ru"]
    if ridge is not None:
        metrics["gain_rec_ridge"] = metrics["mse_ru"] - metrics["mse_ridge"]
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    data_args = parser.add_argument_group("数据")
    add_dataset_arguments(data_args)
    training = parser.add_argument_group("训练")
    training.add_argument("--ru-epochs", type=int, default=20)
    training.add_argument("--s-epochs", type=int, default=15)
    training.add_argument("--joint-epochs", type=int, default=5)
    training.add_argument("--ru-lr", type=float, default=0.001)
    training.add_argument("--s-lr", type=float, default=0.0005)
    training.add_argument("--joint-lr", type=float, default=0.0001)
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--num-workers", type=int, default=0)
    training.add_argument("--device", default="auto", help="auto、cpu 或 cuda 等 PyTorch 设备")
    training.add_argument("--projection-dim", type=int, default=1024)
    training.add_argument("--hidden-dims", type=int, nargs="*", default=(1024, 1024))
    training.add_argument("--latent-dim", type=int, default=1024)
    training.add_argument("--attention-heads", type=int, default=1)
    training.add_argument("--lambda-rec", type=float, default=1.0)
    training.add_argument("--lambda-cls", type=float, default=1.0)
    training.add_argument("--beta-h", type=float, default=1.0)
    training.add_argument("--lambda-h", type=float, default=1.0)
    training.add_argument("--temperature", type=float, default=0.1)
    for loss in ("ib", "tcp", "align", "dis", "sep", "decoder"):
        training.add_argument(f"--lambda-{loss}", type=float, default=1.0)
    training.add_argument("--sep-kind", choices=("hsic", "cka"), default="cka")
    training.add_argument("--u-negatives", choices=("sum", "balanced", "mod"), default="sum")
    training.add_argument("--ridge-penalty", type=float, default=0.01)
    training.add_argument("--no-ridge", action="store_true")
    training.add_argument("--output-dir", type=Path, help="本次运行使用的全新目录")
    args = parser.parse_args()
    if args.ru_epochs < 1 or min(args.s_epochs, args.joint_epochs) < 0:
        parser.error("RU 至少训练一轮，S 和联合阶段可以设为零。")
    rates = (args.ru_lr, args.s_lr, args.joint_lr, args.ridge_penalty)
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        parser.error("学习率和岭回归正则参数必须为有限正数。")
    weights = [v for k, v in vars(args).items() if k.startswith("lambda_") or k == "beta_h"]
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        parser.error("损失权重必须为有限非负数。")
    if args.batch_size < 1 or args.num_workers < 0 or any(dim < 1 for dim in (*args.hidden_dims, args.latent_dim)):
        parser.error("批次大小和 IB 隐层宽度必须为正，进程数不能为负。")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("温度必须为有限正数。")
    return args


def main():
    args = parse_args()
    dataset = load_dataset_from_args(args)
    torch.manual_seed(args.seed)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model_config = {
        "input_dims": dataset.input_dims,
        "num_classes": dataset.num_classes,
        "multilabel": dataset.multilabel,
        "projection_dim": args.projection_dim,
        "hidden_dims": tuple(args.hidden_dims),
        "latent_dim": args.latent_dim,
        "attention_heads": args.attention_heads,
    }
    model = StagedRUS(**model_config).to(device)
    loaders = dataset.make_dataloaders(
        args.batch_size, seed=args.seed, num_workers=args.num_workers,
    )
    # 用固定顺序和后验均值估计门控，独立于训练迭代器的打乱状态。
    calibration_loader = torch.utils.data.DataLoader(
        dataset.train, batch_size=args.batch_size, num_workers=args.num_workers,
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = args.output_dir or Path("runs") / f"{args.dataset}-{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    print(f"{dataset.path}  views={dataset.modalities}  device={device}  output={output_dir}", flush=True)

    metadata = {
        "model_config": model_config, "modalities": dataset.modalities,
        "class_values": dataset.class_values,
    }
    train_stage(model, loaders["train"], device, "ru", args.ru_epochs, args.ru_lr, args)
    baseline_path = output_dir / "ru.pt"
    torch.save({**metadata, "stage": "ru", "model_state": model.state_dict()}, baseline_path)
    results = {
        "ru_baseline": {
            "val": evaluate(model, loaders["val"], device, include_synergy=False),
        },
    }

    has_synergy = bool(args.s_epochs or args.joint_epochs)
    ridge = None
    if args.s_epochs:
        train_stage(model, loaders["train"], device, "s", args.s_epochs, args.s_lr, args)
        ridge = calibrate_residuals(
            model, calibration_loader, device, args, fit_ridge=not args.joint_epochs,
        )
        results["s_stage"] = {
            "alpha": model.alpha.item(),
            "val": evaluate(model, loaders["val"], device, ridge=ridge),
        }
    if args.joint_epochs:
        train_stage(
            model, loaders["train"], device, "joint", args.joint_epochs, args.joint_lr,
            args,
        )
        ridge = calibrate_residuals(model, calibration_loader, device, args, fit_ridge=True)

    if has_synergy:
        cpu_ridge = {name: value.cpu() for name, value in ridge.items()} if ridge is not None else None
        torch.save({
            **metadata, "stage": model.stage, "model_state": model.state_dict(), "ridge": cpu_ridge,
        }, output_dir / "rus.pt")
        results["rus"] = {
            "alpha": model.alpha.item(),
            "gamma": model.gamma_logit.sigmoid().item(),
            "val": evaluate(model, loaders["val"], device, ridge=ridge),
            "test": evaluate(model, loaders["test"], device, ridge=ridge),
        }
        baseline = torch.load(baseline_path, map_location="cpu", weights_only=True)
        model.load_state_dict(baseline["model_state"])

    results["ru_baseline"]["test"] = evaluate(
        model, loaders["test"], device, include_synergy=False,
    )
    report = json.dumps({**metadata, "options": vars(args), **results}, indent=2, default=str)
    (output_dir / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
