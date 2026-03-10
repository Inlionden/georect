import torch
import torch.nn as nn
import torch.nn.functional as F

class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, eps=1e-6):
        super().__init__()
        self.a, self.b, self.eps = alpha, beta, eps
    def forward(self, logits, target):
        p = torch.sigmoid(logits)
        tp = (p * target).sum()
        fp = (p * (1 - target)).sum()
        fn = ((1 - p) * target).sum()
        return 1 - (tp + self.eps) / (tp + self.a*fp + self.b*fn + self.eps)

def edge_target(mask):
    k = torch.tensor([[[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]], dtype=torch.float32,
                     device=mask.device).unsqueeze(0)
    return (F.conv2d(mask, k, padding=1).abs() > 0).float()

def soft_envelope(mask, margin=11):
    k = torch.ones(1, 1, margin, margin, device=mask.device)
    return (F.conv2d(mask, k, padding=margin//2) > 0).float()

def osl_loss(pred, gt, margin=11):
    return (torch.sigmoid(pred) * (1 - soft_envelope(gt, margin))).mean()

def gal_loss(pred, gt):
    p = torch.sigmoid(pred)
    return F.l1_loss(p.mean(3), gt.mean(3)) + F.l1_loss(p.mean(2), gt.mean(2))

def interior_loss(pred, mask):
    p = torch.sigmoid(pred)
    interior = (F.avg_pool2d(mask, 7, 1, 3) > 0.9).float()
    return ((1 - p) * interior).mean()

def erode_mask(mask, k=3):
    kern = torch.ones(1, 1, k, k, device=mask.device)
    return (F.conv2d(mask, kern, padding=k//2) == k*k).float()

# auto-commit
