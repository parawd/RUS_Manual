"""Metrics for binary label indicators used by the MIRFlickr benchmark."""

import torch
import torch.nn.functional as F


def multilabel_metrics(logits, labels):
    """Score each label independently at probability 0.5."""
    truth = labels.bool()
    predicted = logits >= 0
    true_positives = (predicted & truth).sum(dim=0)
    denominator = predicted.sum(dim=0) + truth.sum(dim=0)
    present = denominator > 0
    f1_per_label = 2 * true_positives / denominator.clamp_min(1)
    correct = predicted.eq(truth)
    return {
        "bce": F.binary_cross_entropy_with_logits(logits, labels.to(logits)).item(),
        "f1_micro": (2 * true_positives.sum() / denominator.sum().clamp_min(1)).item(),
        "f1_macro": (f1_per_label.sum() / present.sum().clamp_min(1)).item(),
        "subset_acc": correct.all(dim=1).float().mean().item(),
        "hamming_loss": (~correct).float().mean().item(),
    }
