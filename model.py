import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Independent, Normal, kl_divergence


class _BatchNorm1d(nn.BatchNorm1d):
    def forward(self, x):
        if self.training and x.shape[0] == 1:
            # 单样本批次使用已有的运行统计量。
            return F.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias,
                training=False, eps=self.eps,
            )
        return super().forward(x)


class ModalIB(nn.Module):
    def __init__(
        self, input_dim, num_classes, hidden_dim=256, latent_dim=1024,
        *, hidden_dims=(1024, 1024, 1024),
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = (hidden_dim, hidden_dim)

        output_dims = (*hidden_dims, latent_dim)
        input_dims = (input_dim, *output_dims[:-1])
        self.layer_num = len(output_dims)

        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(dim_in, dim_out), _BatchNorm1d(dim_out), nn.ReLU())
            for dim_in, dim_out in zip(input_dims, output_dims)
        )
        self.gaussian_heads = nn.ModuleList(
            nn.Linear(dim, 2 * dim) for dim in output_dims
        )
        self.classifier = nn.Linear(latent_dim, num_classes)

    def getDistribution(self, index, h_feature):
        params = self.gaussian_heads[index](h_feature)
        mu, raw_sigma = params.chunk(2, dim=1)
        sigma = F.softplus(raw_sigma) + 1e-7

        h_distribution = Independent(Normal(loc=mu, scale=sigma), 1)
        h_feature = h_distribution.rsample()
        return h_feature, h_distribution

    def forward(self, x):
        h_features = {}
        h_distributions = {}

        for index, block in enumerate(self.blocks):
            x = block(x)
            h_features[index], h_distributions[index] = self.getDistribution(index, x)

        h_final = h_features[self.layer_num - 1]
        logits = self.classifier(h_final)
        return h_features, logits, h_distributions


class MultiModalIB(nn.Module):
    def __init__(
        self, input_dims, num_classes, hidden_dim=256, latent_dim=1024,
        *, hidden_dims=(1024, 1024, 1024),
    ):
        super().__init__()
        self.models = nn.ModuleList(
            ModalIB(dim, num_classes, hidden_dim, latent_dim, hidden_dims=hidden_dims)
            for dim in input_dims
        )

    def forward(self, views):
        if len(views) != len(self.models):
            raise ValueError("输入视图数必须和 input_dims 一致。")
        return tuple(model(view) for model, view in zip(self.models, views))


def supervised_contrastive_loss(h, labels, temperature=0.1):
    """同一模态内，同类不同样本为正对，异类样本为负对。"""
    if temperature <= 0.0:
        raise ValueError("temperature 必须大于 0。")
    if h.shape[0] < 2:
        return h.sum() * 0.0

    # 用 float32 计算低精度输入的相似度，保留 float64 输入的精度。
    if h.dtype in (torch.float16, torch.bfloat16):
        h = h.float()
    unit_h = F.normalize(h, dim=1)
    similarity = (unit_h @ unit_h.T) / temperature

    self_pairs = torch.eye(h.shape[0], dtype=torch.bool, device=h.device)
    positive_pairs = labels[:, None].eq(labels[None, :]) & ~self_pairs
    log_denom = similarity.masked_fill(self_pairs, -torch.inf).logsumexp(
        dim=1, keepdim=True
    )
    log_prob = similarity - log_denom

    positive_count = positive_pairs.sum(dim=1)
    positive_log_prob = log_prob.masked_fill(~positive_pairs, 0.0).sum(dim=1)
    per_anchor = -positive_log_prob / positive_count.clamp_min(1)
    valid_anchor_count = (positive_count > 0).sum()
    return per_anchor.sum() / valid_anchor_count.clamp_min(1)


def ib_loss(output, labels, beta_h=1e-3, lambda_h=0.1, temperature=0.1):
    h_features, logits, h_distributions = output
    if labels.shape != (logits.shape[0],) or labels.dtype != torch.long:
        raise ValueError("labels 必须为形状 [B] 的 torch.long 张量。")
    if beta_h < 0.0 or lambda_h < 0.0:
        raise ValueError("损失权重必须为非负数。")

    kl_per_layer = []
    for posterior in h_distributions.values():
        mu = posterior.base_dist.loc
        prior = Independent(Normal(torch.zeros_like(mu), torch.ones_like(mu)), 1)
        kl_per_layer.append(kl_divergence(posterior, prior).mean())

    kl = torch.stack(kl_per_layer).mean()
    ce = F.cross_entropy(logits, labels)

    supcon = logits.new_zeros(())
    if lambda_h > 0.0:
        supcon = torch.stack([
            supervised_contrastive_loss(h, labels, temperature)
            for h in h_features.values()
        ]).mean()

    total = beta_h * kl + ce + lambda_h * supcon
    return {"total": total, "kl": kl, "ce": ce, "supcon": supcon}
