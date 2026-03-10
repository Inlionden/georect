import torch
import torch.nn.functional as F
import numpy as np

def compute_full_metrics(pred_logits, mask, thr=0.5):
    """Compute ALL paper-table metrics: IoU, Dice, Precision, Recall, Specificity, Accuracy, MCC."""
    p = torch.sigmoid(pred_logits)
    pred = (p > thr).float()
    pf, mf = pred.view(-1), mask.view(-1)
    eps = 1e-6

    tp = (pf * mf).sum().item()
    fp = (pf * (1 - mf)).sum().item()
    tn = ((1 - pf) * (1 - mf)).sum().item()
    fn = ((1 - pf) * mf).sum().item()

    precision   = tp / (tp + fp + eps)
    recall      = tp / (tp + fn + eps)
    f1          = 2 * precision * recall / (precision + recall + eps)
    iou         = tp / (tp + fp + fn + eps)
    accuracy    = (tp + tn) / (tp + tn + fp + fn + eps)
    specificity = tn / (tn + fp + eps)
    dice        = 2 * tp / (2 * tp + fp + fn + eps)

    # Matthews Correlation Coefficient
    num = tp * tn - fp * fn
    den = ((tp+fp) * (tp+fn) * (tn+fp) * (tn+fn)) ** 0.5
    mcc = num / (den + eps)

    return {
        "iou": iou, "dice": dice, "f1": f1,
        "precision": precision, "recall": recall,
        "specificity": specificity, "accuracy": accuracy,
        "mcc": mcc, "tp": tp, "fp": fp, "tn": tn, "fn": fn
    }

def compute_iou(pred_logits, mask, thr=0.5, eps=1e-6):
    p = (torch.sigmoid(pred_logits) > thr).float()
    inter = (p * mask).sum(dim=(1,2,3))
    union = ((p + mask) >= 1).float().sum(dim=(1,2,3))
    return ((inter + eps) / (union + eps)).mean().item()

# auto-commit
