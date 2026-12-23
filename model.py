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
        self, input_dim, num_classes, hidden_dim=1024, latent_dim=1024,
        *, hidden_dims=None,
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

    def getDistribution(self, index, h_feature, *, sample=True):
        params = self.gaussian_heads[index](h_feature)
        mu, raw_sigma = params.chunk(2, dim=1)
        sigma = F.softplus(raw_sigma) + 1e-7

        h_distribution = Independent(Normal(loc=mu, scale=sigma), 1)
        h_feature = h_distribution.rsample() if sample else mu
        return h_feature, h_distribution

    def forward(self, x, *, sample=True):
        h_features = {}
        h_distributions = {}

        for index, block in enumerate(self.blocks):
            x = block(x)
            h_features[index], h_distributions[index] = self.getDistribution(index, x, sample=sample)

        h_final = h_features[self.layer_num - 1]
        logits = self.classifier(h_final)
        return h_features, logits, h_distributions


class MultiModalIB(nn.Module):
    def __init__(
        self, input_dims, num_classes, hidden_dim=1024, latent_dim=1024,
        *, hidden_dims=None,
    ):
        super().__init__()
        self.models = nn.ModuleList(
            ModalIB(dim, num_classes, hidden_dim, latent_dim, hidden_dims=hidden_dims)
            for dim in input_dims
        )

    def forward(self, views, *, sample=True):
        if len(views) != len(self.models):
            raise ValueError("输入视图数必须和 input_dims 一致。")
        return tuple(model(view, sample=sample) for model, view in zip(self.models, views))


class MultiModalRUKV(MultiModalIB):
    """从每个模态末层的采样特征 H_i 投影出 R_i、U_i、K_i、V_i。"""

    def __init__(
        self, input_dims, num_classes, hidden_dim=1024, latent_dim=1024,
        *, hidden_dims=None, projection_dim=1024,
    ):
        super().__init__(
            input_dims, num_classes, hidden_dim, latent_dim,
            hidden_dims=hidden_dims,
        )
        self.projection_heads = nn.ModuleList(
            nn.ModuleDict({
                "R": nn.Linear(latent_dim, projection_dim),
                "U": nn.Linear(latent_dim, projection_dim),
                "K": nn.Linear(latent_dim, projection_dim),
                "V": nn.Linear(latent_dim, projection_dim),
            })
            for _ in self.models
        )

    def forward(self, views, *, sample=True, include_synergy=True):
        ib_outputs = super().forward(views, sample=sample)
        rukv_outputs = []
        for encoder, heads, ib_output in zip(
            self.models, self.projection_heads, ib_outputs,
        ):
            h_features, _, _ = ib_output
            h = h_features[encoder.layer_num - 1]
            rukv_outputs.append({
                name: head(h) for name, head in heads.items()
                if include_synergy or name in ("R", "U")
            })
        return ib_outputs, tuple(rukv_outputs)


    def discrimination_loss(self, ib_outputs, rukv_outputs, labels, temperature=0.1, negatives="sum"):
        """同模态重采样为正对，跨模态同样本及无共同标签的样本为负对。"""
        if temperature <= 0.0:
            raise ValueError("temperature 必须大于 0。")
        if len(self.models) < 2:
            raise ValueError("U 辨别性损失至少需要两个模态。")
        if len(ib_outputs) != len(self.models) or len(rukv_outputs) != len(self.models):
            raise ValueError("IB 和 RUKV 输出数必须与模型的模态数一致。")

        embeddings = [_unit_embedding(out["U"]) for out in rukv_outputs]
        batch_size = embeddings[0].size(0)
        self_pairs = torch.eye(batch_size, dtype=torch.bool, device=labels.device)
        different_labels = ~_shared_label_pairs(labels, batch_size) & ~self_pairs
        targets = torch.zeros(batch_size, dtype=torch.long, device=labels.device)
        losses = []

        for i, (encoder, heads, ib_output) in enumerate(zip(
            self.models, self.projection_heads, ib_outputs,
        )):
            _, _, h_distributions = ib_output
            h_second = h_distributions[encoder.layer_num - 1].rsample()
            positive = _unit_embedding(heads["U"](h_second))
            anchor = embeddings[i]
            positive_scores = (anchor * positive).sum(dim=1, keepdim=True)

            modal_negatives = torch.stack([
                (anchor * other).sum(dim=1)
                for j, other in enumerate(embeddings) if j != i
            ], dim=1)
            class_negatives = (anchor @ anchor.T).masked_fill(
                ~different_labels, -torch.inf
            )
            scores = [positive_scores / temperature, modal_negatives / temperature]
            if negatives == "balanced":
                # 分别对两组负对的指数相似度求均值，保留 log-sum-exp 的稳定性。
                scores[1] = scores[1] - scores[1].new_tensor(scores[1].size(1)).log()
                counts = different_labels.sum(1, keepdim=True).clamp_min(1)
                scores.append(class_negatives / temperature - counts.float().log())
            elif negatives == "sum":
                scores.append(class_negatives / temperature)
            elif negatives != "mod":
                raise ValueError("U 负对选项应为 sum、balanced 或 mod")
            losses.append(F.cross_entropy(torch.cat(scores, dim=1), targets))

        return torch.stack(losses).mean()


class MultiModalRUKVWithTCP(MultiModalRUKV):
    """用模态级预测 TCP 加权拼接末层特征，得到全局特征 Hf。"""

    def __init__(
        self, input_dims, num_classes, hidden_dim=1024, latent_dim=1024,
        *, hidden_dims=None, projection_dim=1024,
    ):
        super().__init__(
            input_dims, num_classes, hidden_dim, latent_dim,
            hidden_dims=hidden_dims, projection_dim=projection_dim,
        )
        self.tcp_heads = nn.ModuleList(
            nn.Linear(latent_dim, 1) for _ in self.models
        )

    def forward(self, views, *, sample=True, include_synergy=True):
        ib_outputs, rukv_outputs = super().forward(
            views, sample=sample, include_synergy=include_synergy,
        )
        features = tuple(
            h_features[encoder.layer_num - 1]
            for encoder, (h_features, _, _) in zip(self.models, ib_outputs)
        )
        tcp_scores = torch.cat([
            head(h).sigmoid() for head, h in zip(self.tcp_heads, features)
        ], dim=1)
        hf = torch.cat([
            score * h for score, h in zip(tcp_scores.split(1, dim=1), features)
        ], dim=1)
        return ib_outputs, rukv_outputs, {"Hf": hf, "tcp": tcp_scores}


class MultiModalRUKVWithReconstruction(MultiModalRUKVWithTCP):
    """用 R 和各模态 U 估计 Hf，再用跨注意力提取重构残差 S。"""

    def __init__(
        self, input_dims, num_classes, hidden_dim=1024, latent_dim=1024,
        *, hidden_dims=None, projection_dim=1024, attention_heads=1,
    ):
        super().__init__(
            input_dims, num_classes, hidden_dim, latent_dim,
            hidden_dims=hidden_dims, projection_dim=projection_dim,
        )
        num_modalities = len(self.models)
        self.fusion_dim = num_modalities * latent_dim
        self.decoder = nn.Linear((num_modalities + 1) * projection_dim, self.fusion_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=projection_dim, num_heads=attention_heads, batch_first=True,
        )
        self.synergy_projection = nn.Linear(projection_dim, self.fusion_dim)
        # S 用于分类，投影层只预测残差。初始残差为零，避免随机修正破坏基础重构。
        nn.init.zeros_(self.synergy_projection.weight)
        nn.init.zeros_(self.synergy_projection.bias)
        self.ts = nn.Parameter(torch.randn(1, 1, projection_dim) * 0.02)

    def forward(self, views, *, sample=True, include_synergy=True):
        ib_outputs, rukv_outputs, fusion = super().forward(
            views, sample=sample, include_synergy=include_synergy,
        )

        r_views = torch.stack([out["R"] for out in rukv_outputs], dim=1)
        tcp_scores = fusion["tcp"]
        r_weights = tcp_scores / tcp_scores.sum(dim=1, keepdim=True).clamp_min(1e-7)
        shared_r = (r_views * r_weights.unsqueeze(-1)).sum(dim=1)
        unique_views = tuple(out["U"] for out in rukv_outputs)
        ru = torch.cat((shared_r, *unique_views), dim=1)
        h_hat = self.decoder(ru)
        fusion.update(R=shared_r, RU=ru, H_hat=h_hat)
        if not include_synergy:
            return ib_outputs, rukv_outputs, fusion

        # 每个模态提供一个 K token 和一个 V token。
        keys = torch.stack([out["K"] for out in rukv_outputs], dim=1)
        values = torch.stack([out["V"] for out in rukv_outputs], dim=1)
        ts = self.ts.expand(keys.size(0), -1, -1)
        attended, _ = self.cross_attention(ts, keys, values, need_weights=False)
        synergy = attended.squeeze(1)
        correction = self.synergy_projection(synergy)

        fusion.update({
            "Ts": ts,
            "S": synergy,
            "delta": correction,
            "H_recon": h_hat + correction,
        })
        return ib_outputs, rukv_outputs, fusion


class MultiModalRUSClassifier(MultiModalRUKVWithReconstruction):
    """分支预测归一化 TCP 后，按指定方式完成 RUS 分类。"""

    def __init__(
        self, input_dims, num_classes, hidden_dim=1024, latent_dim=1024,
        *, hidden_dims=None, projection_dim=1024, attention_heads=1,
        fusion_mode="decision", classifier_hidden_dim=256, concat_uniform_mix=0.0,
        multilabel=False,
    ):
        super().__init__(
            input_dims, num_classes, hidden_dim, latent_dim,
            hidden_dims=hidden_dims, projection_dim=projection_dim,
            attention_heads=attention_heads,
        )
        if fusion_mode not in ("decision", "weighted_concat"):
            raise ValueError("fusion_mode 必须为 decision 或 weighted_concat。")
        if not 0.0 <= concat_uniform_mix <= 1.0:
            raise ValueError("concat_uniform_mix 必须在 [0, 1] 内。")

        self.fusion_mode = fusion_mode
        self.concat_uniform_mix = concat_uniform_mix
        self.multilabel = multilabel
        num_modalities = len(self.models)
        self.branch_names = ("R", *(f"U{i + 1}" for i in range(num_modalities)), "S")
        branch_dims = (projection_dim,) * (num_modalities + 2)
        self.branch_classifiers = nn.ModuleList(
            nn.Linear(dim, num_classes) for dim in branch_dims
        )
        self.branch_tcp_heads = nn.ModuleList(nn.Linear(dim, 1) for dim in branch_dims)

        if fusion_mode == "weighted_concat":
            self.fusion_classifier = nn.Sequential(
                nn.Linear(sum(branch_dims), classifier_hidden_dim),
                nn.ReLU(),
                nn.Linear(classifier_hidden_dim, num_classes),
            )

    def forward(self, views):
        ib_outputs, rukv_outputs, fusion = super().forward(views)
        branches = (fusion["R"], *(out["U"] for out in rukv_outputs), fusion["S"])
        branch_logits = torch.stack([
            head(z) for head, z in zip(self.branch_classifiers, branches)
        ], dim=1)
        tcp_logits = torch.cat([
            head(z) for head, z in zip(self.branch_tcp_heads, branches)
        ], dim=1)

        # 在对数空间归一化 sigmoid TCP，避免置信度很小时分母下溢。
        if tcp_logits.dtype in (torch.float16, torch.bfloat16):
            tcp_logits = tcp_logits.float()
        log_tcp = F.logsigmoid(tcp_logits)
        log_weights = log_tcp - log_tcp.logsumexp(dim=1, keepdim=True)
        weights = log_weights.exp()

        if self.fusion_mode == "decision":
            log_weights = log_weights.unsqueeze(-1)
            if self.multilabel:
                # 分别混合各标签为正和为负的概率，再用对数几率计算稳定的 BCE。
                final_log_probs = torch.logsumexp(F.logsigmoid(branch_logits) + log_weights, dim=1)
                log_negative = torch.logsumexp(F.logsigmoid(-branch_logits) + log_weights, dim=1)
                fusion["final_logits"] = final_log_probs - log_negative
            else:
                branch_log_probs = F.log_softmax(branch_logits, dim=-1)
                final_log_probs = torch.logsumexp(branch_log_probs + log_weights, dim=1)
        else:
            mix = self.concat_uniform_mix
            weights = (1.0 - mix) * weights + mix / len(branches)
            weighted_features = torch.cat([
                weight * z for weight, z in zip(weights.split(1, dim=1), branches)
            ], dim=1)
            logits = self.fusion_classifier(weighted_features)
            if self.multilabel:
                fusion["final_logits"] = logits
                final_log_probs = F.logsigmoid(logits)
            else:
                final_log_probs = F.log_softmax(logits, dim=-1)

        fusion.update({
            "branch_names": self.branch_names,
            "branch_logits": branch_logits,
            "branch_tcp": log_tcp.exp(),
            "branch_weights": weights,
            "final_log_probs": final_log_probs,
            "final_probs": final_log_probs.exp(),
        })
        return ib_outputs, rukv_outputs, fusion



class StagedRUS(MultiModalRUKVWithReconstruction):
    """复用原 RUKV 和重构模型，由 S 补充 RU 的特征和分类残差。"""

    def __init__(
        self, input_dims, num_classes, hidden_dim=1024, latent_dim=1024,
        *, hidden_dims=None, projection_dim=1024, attention_heads=1, multilabel=False,
    ):
        super().__init__(
            input_dims, num_classes, hidden_dim, latent_dim, hidden_dims=hidden_dims,
            projection_dim=projection_dim, attention_heads=attention_heads,
        )
        self.ru_classifier = nn.Linear(self.decoder.in_features, num_classes)
        self.multilabel = multilabel
        self.class_residual = nn.Linear(projection_dim, num_classes)
        nn.init.zeros_(self.class_residual.weight)
        nn.init.zeros_(self.class_residual.bias)
        self.gamma_logit = nn.Parameter(torch.zeros(()))
        self.register_buffer("alpha", torch.ones(()))
        self.stage = "joint"

    def set_stage(self, stage):
        if stage not in ("ru", "s", "joint"):
            raise ValueError(f"未知训练阶段 {stage}。")
        self.stage = stage
        self.zero_grad(set_to_none=True)
        self.requires_grad_(stage != "s")
        for heads in self.projection_heads:
            heads["K"].requires_grad_(stage != "ru")
            heads["V"].requires_grad_(stage != "ru")
        self.cross_attention.requires_grad_(stage != "ru")
        self.synergy_projection.requires_grad_(stage != "ru")
        self.class_residual.requires_grad_(stage != "ru")
        self.ts.requires_grad_(stage != "ru")
        self.gamma_logit.requires_grad_(stage != "ru")
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.stage == "s":
            # BatchNorm 只存在于模态 IB 中。其余冻结的 RU 组件是线性层。
            self.models.eval()
        return self

    def forward(self, views, *, include_synergy=None):
        if include_synergy is None:
            include_synergy = self.stage != "ru"
        ib, projected, fusion = super().forward(
            views, sample=self.training and self.stage != "s",
            include_synergy=include_synergy,
        )
        logits_ru = self.ru_classifier(fusion["RU"])
        fusion["logits_ru"] = logits_ru
        if include_synergy:
            delta_logits = self.class_residual(fusion["S"])
            gamma = self.gamma_logit.sigmoid()
            fusion.update(
                delta_logits=delta_logits, gamma=gamma,
                logits_rus=logits_ru + gamma * delta_logits,
                H_recon=fusion["H_hat"] + self.alpha * fusion["delta"],
            )
        return ib, projected, fusion


def _unit_embedding(h):
    if h.dtype in (torch.float16, torch.bfloat16):
        h = h.float()
    return F.normalize(h, dim=1)


def alignment_loss(rukv_outputs, temperature=0.1):
    """双向 R 对齐，分母包含跨模态正对与锚点模态内的其他样本。"""
    if temperature <= 0.0:
        raise ValueError("temperature 必须大于 0。")
    if len(rukv_outputs) < 2:
        raise ValueError("R 对齐损失至少需要两个模态。")

    embeddings = [_unit_embedding(out["R"]) for out in rukv_outputs]
    batch_size = embeddings[0].size(0)
    device = embeddings[0].device
    self_pairs = torch.eye(batch_size, dtype=torch.bool, device=device)
    targets = torch.zeros(batch_size, dtype=torch.long, device=device)
    losses = []

    for i, anchor in enumerate(embeddings):
        negatives = (anchor @ anchor.T).masked_fill(self_pairs, -torch.inf)
        for j, other in enumerate(embeddings):
            if j == i:
                continue
            positive = (anchor * other).sum(dim=1, keepdim=True)
            scores = torch.cat((positive, negatives), dim=1)
            losses.append(F.cross_entropy(scores / temperature, targets))

    return torch.stack(losses).mean()


def _centered_rbf_kernel(features):
    if features.dtype in (torch.float16, torch.bfloat16):
        features = features.float()
    squared_distances = torch.cdist(features, features).square()
    with torch.no_grad():
        upper = squared_distances.triu(diagonal=1)
        nonzero = upper[upper > 0]
        bandwidth = nonzero.median() if nonzero.numel() else features.new_ones(())
        bandwidth = bandwidth.clamp_min(torch.finfo(features.dtype).eps)
    kernel = torch.exp(-squared_distances / (2.0 * bandwidth))
    return kernel - kernel.mean(dim=0, keepdim=True) - kernel.mean(dim=1, keepdim=True) + kernel.mean()


def hsic(r, u, normalized=False):
    """用中心化的 RBF 核估计同批 R 和 U 的 HSIC。"""
    if r.size(0) != u.size(0):
        raise ValueError("HSIC 要求 R 和 U 具有相同的样本数。")
    batch_size = r.size(0)
    if batch_size < 2:
        return (r.sum() + u.sum()) * 0.0
    centered_r = _centered_rbf_kernel(r)
    centered_u = _centered_rbf_kernel(u)
    product = (centered_r * centered_u).sum()
    if normalized:
        # 核 CKA，保持分母参与梯度计算。常量特征时防止除零。
        denom = centered_r.norm() * centered_u.norm()
        return product / denom.clamp_min(1e-8)
    return product / (batch_size - 1) ** 2


def separation_loss(rukv_outputs, normalized=False):
    """分别约束各模态 R_i 与 U_i 的依赖，再对模态取平均。"""
    return torch.stack([hsic(out["R"], out["U"], normalized) for out in rukv_outputs]).mean()


def _shared_label_pairs(labels, batch_size):
    if labels.shape == (batch_size,) and labels.dtype == torch.long:
        return labels[:, None].eq(labels[None, :])
    if labels.ndim == 2 and len(labels) == batch_size and labels.is_floating_point():
        indicators = labels.float()
        return indicators @ indicators.T > 0
    raise ValueError("标签应为整数类别 [B] 或浮点二值矩阵 [B,L]。")


def classification_loss(logits, labels):
    if labels.ndim == 2:
        if labels.shape != logits.shape or not labels.is_floating_point():
            raise ValueError("多标签分类需要与 logits 同形状的浮点二值标签。")
        return F.binary_cross_entropy_with_logits(logits, labels.to(logits))
    if labels.shape != (logits.shape[0],) or labels.dtype != torch.long:
        raise ValueError("标签应为形状 [B] 的 torch.long 张量。")
    return F.cross_entropy(logits, labels)


def supervised_contrastive_loss(h, labels, temperature=0.1):
    """同一模态内，有共同标签的不同样本为正对。"""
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
    positive_pairs = _shared_label_pairs(labels, len(h)) & ~self_pairs
    log_denom = similarity.masked_fill(self_pairs, -torch.inf).logsumexp(
        dim=1, keepdim=True
    )
    log_prob = similarity - log_denom

    positive_count = positive_pairs.sum(dim=1)
    positive_log_prob = log_prob.masked_fill(~positive_pairs, 0.0).sum(dim=1)
    per_anchor = -positive_log_prob / positive_count.clamp_min(1)
    valid_anchor_count = (positive_count > 0).sum()
    return per_anchor.sum() / valid_anchor_count.clamp_min(1)


def ib_loss(output, labels, beta_h=1.0, lambda_h=1.0, temperature=0.1):
    h_features, logits, h_distributions = output
    if beta_h < 0.0 or lambda_h < 0.0:
        raise ValueError("损失权重必须为非负数。")

    kl_per_layer = []
    for posterior in h_distributions.values():
        mu = posterior.base_dist.loc
        prior = Independent(Normal(torch.zeros_like(mu), torch.ones_like(mu)), 1)
        # 对批次和潜在维度同时取均值，各层的 KL 以每维为单位。
        kl_per_layer.append(kl_divergence(posterior, prior).mean() / mu.size(-1))

    kl = torch.stack(kl_per_layer).mean()
    ce = classification_loss(logits, labels)

    supcon = logits.new_zeros(())
    if lambda_h > 0.0:
        supcon = torch.stack([
            supervised_contrastive_loss(h, labels, temperature)
            for h in h_features.values()
        ]).mean()

    total = beta_h * kl + ce + lambda_h * supcon
    return {"total": total, "kl": kl, "ce": ce, "supcon": supcon}


def _tcp_regression_loss(logits, tcp_scores, labels):
    with torch.no_grad():
        if labels.ndim == 2:
            if labels.shape != (logits.shape[0], logits.shape[-1]) or not labels.is_floating_point():
                raise ValueError("多标签 TCP 需要浮点二值标签 [B,L]。")
            # 用各标签的正确二元状态概率取平均，得到每个分支的一个置信度。
            targets = torch.where(labels[:, None, :].bool(), logits, -logits).sigmoid().mean(dim=-1)
        else:
            if labels.shape != (tcp_scores.shape[0],) or labels.dtype != torch.long:
                raise ValueError("单标签 TCP 需要形状 [B] 的 torch.long 标签。")
            targets = logits.softmax(dim=-1).gather(
                -1, labels[:, None, None].expand(-1, logits.size(1), 1)
            ).squeeze(-1)
    return F.mse_loss(tcp_scores, targets.to(tcp_scores.dtype))


def tcp_loss(ib_outputs, tcp_scores, labels):
    """用真实类别概率监督各模态 TCP。"""
    logits = torch.stack([logits for _, logits, _ in ib_outputs], dim=1)
    return _tcp_regression_loss(logits, tcp_scores, labels)


def rus_classification_loss(fusion, labels):
    """最终与分支分类损失，以及分支 TCP 回归损失。"""
    logits = fusion["branch_logits"]
    if labels.ndim == 2:
        final = classification_loss(fusion["final_logits"], labels)
        targets = labels[:, None, :].expand_as(logits).to(logits)
        branch = F.binary_cross_entropy_with_logits(logits, targets)
    else:
        final = F.nll_loss(fusion["final_log_probs"], labels)
        targets = labels[:, None].expand(-1, logits.size(1))
        branch = F.cross_entropy(logits.transpose(1, 2), targets)
    return {
        "final": final,
        "branch_ce": branch,
        "branch_tcp": _tcp_regression_loss(logits, fusion["branch_tcp"], labels),
    }


def reconstruction_loss(fusion):
    """先监督解码器，再用停止梯度的残差监督 S。"""
    h_target = fusion["Hf"].detach()
    h_hat = fusion["H_hat"]
    loss_decoder = F.mse_loss(h_hat, h_target)
    residual = h_target - h_hat.detach()
    loss_synergy = F.mse_loss(fusion["delta"], residual)
    return {"decoder": loss_decoder, "synergy": loss_synergy}
