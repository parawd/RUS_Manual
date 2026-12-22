"""Train the RUS model with decision fusion or TCP-weighted feature concatenation."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from residual import fit_residual_head
from data import DATASETS, load_dataset
from model import (
    MultiModalRUSClassifier,
    alignment_loss,
    ib_loss,
    reconstruction_loss,
    rus_classification_loss,
    separation_loss,
    tcp_loss,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent / "datasets")
    parser.add_argument("--modalities", nargs="+")
    parser.add_argument("--task", type=int, choices=(2, 7), default=2)
    parser.add_argument("--zero-policy", choices=("drop", "nonnegative"), default="drop")
    parser.add_argument("--trust-pickle", action="store_true")

    parser.add_argument("--fusion-mode", choices=("decision", "weighted_concat"), default="decision")
    parser.add_argument("--hidden-dims", type=int, nargs="*", default=(1024, 1024))
    parser.add_argument("--latent-dim", type=int, default=1024)
    parser.add_argument("--projection-dim", type=int, default=1024)
    parser.add_argument("--attention-heads", type=int, default=1)
    parser.add_argument("--classifier-hidden-dim", type=int, default=256)
    parser.add_argument("--concat-uniform-mix", type=float, default=0.0)

    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--beta-h", type=float, default=1.0)
    parser.add_argument("--lambda-h", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    for name in ("ib", "tcp", "align", "dis", "sep", "decoder", "synergy", "branch-ce", "branch-tcp"):
        parser.add_argument(f"--lambda-{name}", type=float, default=1.0)

    parser.add_argument("--sep-kind", choices=("hsic", "cka"), default="cka")
    parser.add_argument("--u-negatives", choices=("sum","balanced","mod"), default="sum")
    parser.add_argument("--fit-passes", type=int, default=4, help="训练集残差头拟合采样次数，0 保留联合训练的残差头")
    parser.add_argument("--ridge", type=float, default=0.01, help="残差头的相对岭惩罚")
    parser.add_argument("--eval-draws", type=int, default=10, help="最后评估的独立采样次数")
    args = parser.parse_args()
    if args.fit_passes < 0 or args.ridge <= 0 or args.eval_draws < 1:
        parser.error("fit-passes 不能为负，ridge 和 eval-draws 必须为正")
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0.0:
        parser.error("--epochs、--batch-size 和 --lr 必须大于 0。")
    if args.temperature <= 0.0 or any(
        value < 0.0 for key, value in vars(args).items()
        if key.startswith("lambda_") or key == "beta_h"
    ):
        parser.error("temperature 必须大于 0，损失权重必须为非负数。")
    return args


def ru_regularizers(model, ib_outputs, projected, fusion, labels, args):
    losses = []
    if args.lambda_ib:
        loss_ib = torch.stack([
            ib_loss(out, labels, args.beta_h, args.lambda_h, args.temperature)["total"]
            for out in ib_outputs
        ]).mean()
        losses.append(args.lambda_ib * loss_ib)
    if args.lambda_tcp:
        losses.append(args.lambda_tcp * tcp_loss(ib_outputs, fusion["tcp"], labels))
    if args.lambda_align:
        losses.append(args.lambda_align * alignment_loss(projected, args.temperature))
    if args.lambda_dis:
        loss_dis = model.discrimination_loss(
            ib_outputs, projected, labels, temperature=args.temperature, negatives=args.u_negatives
        )
        losses.append(args.lambda_dis * loss_dis)
    if args.lambda_sep:
        losses.append(args.lambda_sep * separation_loss(projected, normalized=args.sep_kind == "cka"))
    return losses


def train_epoch(model, batches, optimizer, device, args):
    model.train()
    total_loss = 0.0
    total_samples = 0
    for views, labels in batches:
        views = tuple(view.to(device) for view in views)
        labels = labels.to(device)
        ib_outputs, projected, fusion = model(views)

        cls = rus_classification_loss(fusion, labels)
        losses = [cls["final"]]
        losses.extend(ru_regularizers(model, ib_outputs, projected, fusion, labels, args))
        rec = reconstruction_loss(fusion)
        losses.extend((
            args.lambda_decoder * rec["decoder"],
            args.lambda_synergy * rec["synergy"],
            args.lambda_branch_ce * cls["branch_ce"],
            args.lambda_branch_tcp * cls["branch_tcp"],
        ))
        loss = torch.stack(losses).sum()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.detach().item() * labels.numel()
        total_samples += labels.numel()
    return total_loss / total_samples


@torch.inference_mode()
def evaluate(model, batches, device, seed):
    model.eval()
    log_probs = []
    all_labels = []
    base_error = full_error = 0.0
    elements = 0
    if device.type == "cuda":
        cuda_index = torch.cuda.current_device() if device.index is None else device.index
        cuda_devices = [cuda_index]
    else:
        cuda_devices = []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            with torch.cuda.device(cuda_devices[0]):
                torch.cuda.manual_seed(seed)
        for views, labels in batches:
            _, _, fusion = model(tuple(view.to(device) for view in views))
            log_probs.append(fusion["final_log_probs"].cpu())
            all_labels.append(labels)
            base_error += (fusion["Hf"] - fusion["H_hat"]).square().sum().item()
            full_error += (fusion["Hf"] - fusion["H_recon"]).square().sum().item()
            elements += fusion["Hf"].numel()

    log_probs = torch.cat(log_probs)
    labels = torch.cat(all_labels)
    confidence, predictions = log_probs.exp().max(dim=1)
    correct = predictions.eq(labels)
    num_classes = log_probs.size(1)

    support = torch.bincount(labels, minlength=num_classes)
    predicted = torch.bincount(predictions, minlength=num_classes)
    true_positive = torch.bincount(labels[correct], minlength=num_classes)
    counts = support + predicted
    macro_f1 = (2.0 * true_positive[counts > 0] / counts[counts > 0]).mean()

    bins = (confidence * 15).long().clamp_max(14)
    bin_gaps = torch.bincount(bins, weights=confidence - correct.float(), minlength=15)
    return {
        "mse_ru": base_error / elements,
        "mse_rus": full_error / elements,
        "gain": (base_error - full_error) / elements,
        "acc": correct.float().mean().item(),
        "macro_f1": macro_f1.item(),
        "nll": F.nll_loss(log_probs, labels).item(),
        "ece": (bin_gaps.abs().sum() / labels.numel()).item(),
    }


def repeated_eval(model, batches, device, seed, draws):
    # 报告各次评估的指标均值，并非先平均类别概率再做决策。
    runs = [evaluate(model, batches, device, seed + j) for j in range(draws)]
    return {k: sum(r[k] for r in runs) / draws for k in runs[0]}


def format_metrics(metrics):
    return " ".join(f"{name}={value:.4f}" for name, value in metrics.items())


def main():
    args = parse_args()
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else args.device
    )
    torch.manual_seed(args.seed)
    data = load_dataset(
        args.dataset, path=args.data, data_root=args.data_root, modalities=args.modalities,
        task=args.task, zero_policy=args.zero_policy, trust_pickle=args.trust_pickle,
        seed=args.seed,
    )
    loaders = data.make_dataloaders(args.batch_size, seed=args.seed, num_workers=args.num_workers)
    model_config = {
        "input_dims": data.input_dims,
        "num_classes": data.num_classes,
        "hidden_dims": tuple(args.hidden_dims),
        "latent_dim": args.latent_dim,
        "projection_dim": args.projection_dim,
        "attention_heads": args.attention_heads,
        "classifier_hidden_dim": args.classifier_hidden_dim,
        "concat_uniform_mix": args.concat_uniform_mix,
        "fusion_mode": args.fusion_mode,
    }
    model = MultiModalRUSClassifier(**model_config).to(device)
    torch.manual_seed(args.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    output = args.out or Path("runs_residual") / f"{args.dataset}_{args.fusion_mode}_{args.sep_kind}_{args.u_negatives}.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0
    best_nll = float("inf")

    print(f"dataset={args.dataset} fusion={args.fusion_mode} modalities={data.modalities}")
    for epoch in range(1, args.epochs + 1):
        training_loss = train_epoch(model, loaders["train"], optimizer, device, args)
        val = evaluate(model, loaders["val"], device, args.seed)
        print(f"epoch={epoch} train_loss={training_loss:.4f} val {format_metrics(val)}")
        if (val["acc"], -val["nll"]) > (best_acc, -best_nll):
            best_acc, best_nll = val["acc"], val["nll"]
            temporary = output.with_suffix(output.suffix + ".tmp")
            torch.save({
                "model_state": model.state_dict(),
                "model_config": model_config,
                "class_values": data.class_values,
                "modalities": data.modalities,
                "epoch": epoch,
                "val": val,
            }, temporary)
            temporary.replace(output)

    best = torch.load(output, map_location=device, weights_only=True)
    model.load_state_dict(best["model_state"])
    # 选好分类模型后再拟合残差头，不改变分类分支、TCP、编码器或基础解码器。
    def average(split):
        return repeated_eval(model, loaders[split], device, args.seed, args.eval_draws)
    raw = average("val")
    print("validation_before_fit", format_metrics(raw))
    selected = "joint"
    if args.fit_passes:
        original = {k: v.clone() for k, v in model.synergy_projection.state_dict().items()}
        fit_residual_head(model, data.train, args.batch_size, device, args.seed,
                          args.fit_passes, args.ridge)
        candidate = average("val")
        print("validation_ridge", format_metrics(candidate))
        if candidate["mse_rus"] < raw["mse_rus"]:
            selected = "ridge"
        else:
            model.synergy_projection.load_state_dict(original)
        # 两个候选都没改善验证集时，显式退回 RU 并报告，不能记为协同增益。
        if max(raw["gain"], candidate["gain"]) <= 0:
            with torch.no_grad():
                model.synergy_projection.weight.zero_()
                model.synergy_projection.bias.zero_()
            selected = "ru_only"
    best["model_state"] = model.state_dict()
    best["residual_head"] = selected
    best["settings"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    best["joint_val"] = best["val"]
    best["val"] = average("val")
    print("residual_head=" + selected, "validation_selected", format_metrics(best["val"]))
    torch.save(best, temporary)
    temporary.replace(output)
    test = evaluate(model, loaders["test"], device, args.seed)
    print("test_draw_mean", format_metrics(average("test")))
    print(f"best_epoch={best['epoch']} test {format_metrics(test)}")
    print(f"checkpoint={output}")


if __name__ == "__main__":
    main()
