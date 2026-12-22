"""仅用训练集拟合 S 的线性残差头。验证集决定是否采用，测试集不参与。"""
import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def fit_residual_head(model, train_split, batch_size, device, seed, passes=4, ridge=0.01):
    """拟合并替换联合训练模型的线性残差头。"""
    weight, bias = residual_coefficients(model, train_split, batch_size, device, seed, passes, ridge)
    model.synergy_projection.weight.copy_(weight)
    model.synergy_projection.bias.copy_(bias)


@torch.no_grad()
def residual_coefficients(model, train_split, batch_size, device, seed, passes=4, ridge=0.01):
    """累计中心化岭回归的统计量，返回线性头系数而不修改网络权重。"""
    model.eval()
    layer = model.synergy_projection
    d = layer.in_features
    gram = torch.zeros((d + 1, d + 1), dtype=torch.float64)
    cross = torch.zeros((d + 1, layer.out_features), dtype=torch.float64)
    # 使用独立的随机数生成器，不改变用于训练的 shuffle 次序。
    loader = DataLoader(train_split, batch_size=batch_size, shuffle=False,
                        generator=torch.Generator().manual_seed(seed))
    for j in range(passes):
        torch.manual_seed(seed + 10000 + j)
        for views, _ in loader:
            _, _, out = model(tuple(x.to(device) for x in views))
            x = out["S"].cpu().double()
            y = (out["Hf"] - out["H_hat"]).cpu().double()
            aug = torch.cat((x, x.new_ones((len(x), 1))), dim=1)
            gram.addmm_(aug.T, aug)
            cross.addmm_(aug.T, y)
    # 最后一列为截距，不参与 L2 惩罚。用每维平均离差平方和确定相对尺度。
    n = gram[-1, -1]
    scale = (gram.diagonal()[:-1] - gram[:-1, -1].square() / n).mean()
    gram.diagonal()[:-1].add_(ridge * scale.clamp_min(1e-8))
    coeff = torch.linalg.solve(gram, cross)
    if not torch.isfinite(coeff).all():
        raise FloatingPointError("残差头系数非有限，请查看输入特征或增大 ridge")
    return coeff[:-1].T.contiguous(), coeff[-1].clone()
