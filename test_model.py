"""合成小批次验证。执行 python test_model.py，无需外部数据。"""
import torch
from metrics import multilabel_metrics
from model import (
    MultiModalRUSClassifier, alignment_loss, ib_loss, reconstruction_loss,
    rus_classification_loss, separation_loss, tcp_loss,
)


def check():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    for count in (2, 3):
        for mode in ("decision", "weighted_concat"):
            dims = (8, 10, 12)[:count]
            model = MultiModalRUSClassifier(dims, 3, hidden_dims=(12,), latent_dim=8,
                                           projection_dim=6, fusion_mode=mode)
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
            for step, negatives in enumerate(("sum", "balanced", "mod", "balanced")):
                n = 1 if step == 3 else 6
                y = torch.arange(n) % 3
                x = [torch.randn(n, d) for d in dims]
                ib, ru, f = model(x)
                torch.testing.assert_close(f["H_hat"] + f["delta"], f["H_recon"])
                torch.testing.assert_close(f["final_probs"].sum(1), torch.ones(n))
                losses = rus_classification_loss(f, y)
                losses.update(reconstruction_loss(f))
                losses["sep"] = separation_loss(ru, normalized=step != 0)
                losses["dis"] = model.discrimination_loss(ib, ru, y, negatives=negatives)
                losses["align"] = alignment_loss(ru)
                losses["tcp"] = tcp_loss(ib, f["tcp"], y)
                losses["ib"] = torch.stack([ib_loss(o, y)["total"] for o in ib]).mean()
                # 零初始化时，残差头先更新。第二步起应有梯度流入查询。
                if step == 1:
                    g = torch.autograd.grad(losses["synergy"],
                                            (model.ts, model.decoder.weight),
                                            retain_graph=True, allow_unused=True)
                    assert g[0].norm() > 0 and g[1] is None
                opt.zero_grad()
                sum(losses.values()).backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all()
                           for p in model.parameters())
                opt.step()
            print(count, mode, "OK")


def check_multilabel():
    labels = torch.tensor([[1., 1., 0.], [1., 0., 0.], [0., 0., 1.], [0., 0., 0.]])
    views = (torch.randn(4, 5), torch.randn(4, 7))
    for mode in ("decision", "weighted_concat"):
        model = MultiModalRUSClassifier(
            (5, 7), 3, hidden_dims=(8,), latent_dim=6, projection_dim=4,
            multilabel=True, fusion_mode=mode,
        )
        ib, projected, out = model(views)
        torch.testing.assert_close(out["final_logits"].sigmoid(), out["final_probs"])
        if mode == "decision":
            weighted = (out["branch_weights"][..., None] * out["branch_logits"].sigmoid()).sum(1)
            torch.testing.assert_close(out["final_probs"], weighted)
        losses = rus_classification_loss(out, labels)
        losses["ib"] = torch.stack([ib_loss(o, labels)["total"] for o in ib]).mean()
        losses["tcp"] = tcp_loss(ib, out["tcp"], labels)
        losses["dis"] = model.discrimination_loss(ib, projected, labels, negatives="balanced")
        loss = sum(losses.values())
        assert loss.isfinite()
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    perfect = multilabel_metrics((2 * labels - 1) * 30, labels)
    assert perfect["f1_micro"] == perfect["f1_macro"] == perfect["subset_acc"] == 1
    assert perfect["hamming_loss"] == 0
    print("multilabel decision and weighted_concat OK")


if __name__ == "__main__":
    check()
    check_multilabel()
