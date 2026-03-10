import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast

def make_green_overlay(img_np, pred_bin, alpha=0.45):
    ov = img_np.copy()
    if ov.max() > 1.0: ov = ov / 255.0
    m = pred_bin.astype(bool)
    ov[m, 0] *= (1 - alpha)
    ov[m, 1] = np.clip(ov[m, 1] * (1 - alpha) + alpha, 0, 1)
    ov[m, 2] *= (1 - alpha)
    return ov

def visualize_predictions(model, dataset, device, config, num_samples=5, save_dir=None,
                          epoch=None, ablation_name=""):
    model.eval()
    if save_dir: os.makedirs(save_dir, exist_ok=True)
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
    fig, axes = plt.subplots(num_samples, 5, figsize=(20, 4 * num_samples))
    if num_samples == 1: axes = axes.reshape(1, -1)
    fig.suptitle(f'{ablation_name} - Epoch {epoch}', fontsize=14, fontweight='bold')
    for i, idx in enumerate(indices):
        img, mask = dataset[idx]
        with torch.no_grad():
            with autocast(enabled=config["mixed_precision"]):
                logits, ef, _ = model(img.unsqueeze(0).to(device))
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            pred_bin = (prob > 0.5).astype(np.uint8)
            edge = torch.sigmoid(ef[0, 0]).cpu().numpy() if ef is not None else np.zeros_like(prob)
        img_np = img.permute(1, 2, 0).numpy()
        gt_np = mask[0].numpy()
        ov = make_green_overlay(img_np, pred_bin)
        for ax in axes[i]: ax.axis('off')
        axes[i, 0].imshow(img_np);     axes[i, 0].set_title(f'Input #{idx}')
        axes[i, 1].imshow(gt_np, cmap='gray'); axes[i, 1].set_title('GT')
        axes[i, 2].imshow(pred_bin, cmap='gray'); axes[i, 2].set_title('Pred')
        axes[i, 3].imshow(ov);         axes[i, 3].set_title('Overlay')
        axes[i, 4].imshow(edge, cmap='hot'); axes[i, 4].set_title('Edge')
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, f'epoch_{epoch:03d}.png'), dpi=150, bbox_inches='tight')
    plt.close()

def plot_training_history(history, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training History', fontsize=16, fontweight='bold')
    axes[0,0].plot(history['train_loss'], lw=2); axes[0,0].set_title('Loss'); axes[0,0].grid(True, alpha=0.3)
    if history['val_iou']:
        axes[0,1].plot(history['val_iou'], 'g-o', lw=2); axes[0,1].set_title('Val IoU'); axes[0,1].grid(True, alpha=0.3)
    if history['lr']:
        axes[1,0].plot(history['lr'], 'r-', lw=2); axes[1,0].set_title('LR'); axes[1,0].set_yscale('log'); axes[1,0].grid(True, alpha=0.3)
    if history['time']:
        axes[1,1].plot(history['time'], 'm-', lw=2); axes[1,1].set_title('Time/epoch (min)'); axes[1,1].grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def print_ieee_table(metrics, title, ablation_name, tables_dir):
    """Print and save table matching paper Tables II/III format."""
    loss_val = metrics.get('loss', 0)
    rows = [
        ("Loss",            f"{loss_val:.4f}"),
        ("mIoU",            f"{metrics['iou']:.4f}"),
        ("Dice / F1 Score", f"{metrics['dice']:.4f}"),
        ("Precision",       f"{metrics['precision']:.4f}"),
        ("Recall",          f"{metrics['recall']:.4f}"),
        ("Specificity",     f"{metrics['specificity']:.4f}"),
        ("Accuracy",        f"{metrics['accuracy']:.4f}"),
        ("MCC",             f"{metrics['mcc']:.4f}"),
    ]
    w = 52
    print(f"\n{'='*w}")
    print(f"  TABLE: {title}")
    print(f"  {ablation_name}")
    print(f"{'='*w}")
    print(f"  {'Metric':<22} {'Value':>10}")
    print(f"  {'-'*22} {'-'*10}")
    for name, val in rows:
        print(f"  {name:<22} {val:>10}")
    print(f"{'='*w}\n")
    os.makedirs(tables_dir, exist_ok=True)
    table_path = os.path.join(tables_dir, f"{ablation_name}_table.json")
    with open(table_path, 'w') as f:
        json.dump({"title": title, "ablation": ablation_name,
                   "metrics": {r[0]: r[1] for r in rows}}, f, indent=2)
    return rows

def generate_fig3_qualitative(models_dict, test_ds, device, config, save_path=None, n_scenes=2):
    """Fig 3: Input | GT | Pred (Binary) | Overlay — for A3_full model."""
    model = models_dict.get("A3_full")
    if model is None:
        print("A3_full not available for Fig 3"); return
    model.eval()
    indices = [0, len(test_ds)//3]
    fig, axes = plt.subplots(n_scenes, 4, figsize=(16, 4*n_scenes))
    if n_scenes == 1: axes = axes.reshape(1, -1)
    titles = ['Input', 'GT', 'Pred (Binary)', 'Overlay']
    for i, idx in enumerate(indices[:n_scenes]):
        img, mask = test_ds[idx]
        with torch.no_grad():
            with autocast(enabled=config["mixed_precision"]):
                logits, _, _ = model(img.unsqueeze(0).to(device))
            pred_bin = (torch.sigmoid(logits)[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
        img_np = img.permute(1, 2, 0).numpy()
        gt_np = mask[0].numpy()
        ov = make_green_overlay(img_np, pred_bin)
        axes[i, 0].imshow(img_np)
        axes[i, 1].imshow(gt_np, cmap='gray')
        axes[i, 2].imshow(pred_bin, cmap='gray')
        axes[i, 3].imshow(ov)
        for j in range(4):
            axes[i, j].axis('off')
            if i == 0: axes[i, j].set_title(titles[j], fontsize=12, fontweight='bold')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()

def generate_fig4_ablation(models_dict, test_ds, device, config, save_path=None):
    """Fig 4: Input | GT | A0 | A1 | A2 | A3 ablation comparison."""
    idx = 0
    img, mask = test_ds[idx]
    img_np = img.permute(1, 2, 0).numpy()
    gt_np = mask[0].numpy()
    preds = {}
    for name, model in models_dict.items():
        model.eval()
        with torch.no_grad():
            with autocast(enabled=config["mixed_precision"]):
                logits, _, _ = model(img.unsqueeze(0).to(device))
            preds[name] = (torch.sigmoid(logits)[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
    cols = ['Input', 'GT'] + list(models_dict.keys())
    fig, axes = plt.subplots(1, len(cols), figsize=(3.2*len(cols), 3.2))
    axes[0].imshow(img_np); axes[0].set_title('Input', fontsize=10, fontweight='bold')
    axes[1].imshow(gt_np, cmap='gray'); axes[1].set_title('GT', fontsize=10, fontweight='bold')
    for j, name in enumerate(models_dict.keys()):
        axes[j+2].imshow(preds[name], cmap='gray')
        axes[j+2].set_title(name.replace('_', '\n'), fontsize=9, fontweight='bold')
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()

def compare_ablations(results_dict, save_path=None):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    names = list(results_dict.keys())
    colors = ['#3B82F6', '#22C55E', '#F97316', '#EF4444'][:len(names)]
    ious = [results_dict[n]['best_iou'] for n in names]
    axes[0].bar(names, ious, color=colors, alpha=0.8)
    for i, v in enumerate(ious): axes[0].text(i, v+0.01, f'{v:.4f}', ha='center', fontweight='bold')
    axes[0].set_title('Best Validation IoU'); axes[0].set_ylim(0, 1)
    mets = ['iou', 'precision', 'recall', 'f1']
    x = np.arange(len(names)); w = 0.18
    for j, met in enumerate(mets):
        vals = [results_dict[n].get('final_metrics', {}).get(met, 0) for n in names]
        axes[1].bar(x + j*w, vals, w, label=met.upper(), alpha=0.8)
    axes[1].set_xticks(x + w*1.5); axes[1].set_xticklabels(names, rotation=15)
    axes[1].legend(); axes[1].set_title('Test Metrics'); axes[1].set_ylim(0, 1)
    times = [results_dict[n].get('total_time', 0)/60 for n in names]
    axes[2].bar(names, times, color=colors, alpha=0.8)
    axes[2].set_title('Training Time (min)')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

# auto-commit
