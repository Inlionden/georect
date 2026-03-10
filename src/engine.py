import os
import json
import time
import glob
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from collections import OrderedDict

from src.models import EdgeUNetViT
from src.losses import TverskyLoss, interior_loss, edge_target, osl_loss, gal_loss
from src.metrics import compute_iou, compute_full_metrics
from src.utils import visualize_predictions, plot_training_history, print_ieee_table, generate_fig3_qualitative, generate_fig4_ablation, compare_ablations
from src.dataset import get_data_loaders

class CheckpointManager:
    def __init__(self, base_dir, ablation_name, config, top_k=3):
        self.save_dir = os.path.join(base_dir, ablation_name)
        os.makedirs(self.save_dir, exist_ok=True)
        self.name = ablation_name
        self.top_k = top_k
        self.config = config
        self.best_ckpts = []

    def save(self, model, optimizer, scheduler, scaler, epoch, iou,
             history, val_metrics, abl_cfg):
        fn = f"{self.name}_epoch{epoch:03d}_iou{iou:.4f}.pth"
        path = os.path.join(self.save_dir, fn)
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'iou': iou, 'val_metrics': val_metrics,
            'history': history, 'config': self.config,
            'ablation': self.name, 'ablation_config': abl_cfg,
        }, path)
        mj = os.path.join(self.save_dir, f"{self.name}_epoch{epoch:03d}_metrics.json")
        with open(mj, 'w') as f:
            json.dump({'epoch': epoch, 'iou': iou, **val_metrics}, f, indent=2)
        print(f"    Saved: {fn}")
        self.best_ckpts.append((iou, path, epoch))
        self.best_ckpts.sort(reverse=True)
        if len(self.best_ckpts) > self.top_k: self.best_ckpts.pop()
        return path


def find_latest_checkpoint(base_dir, ablation_name, device, preemptive_epochs={}):
    """Find latest checkpoint. Respects preemptive_epochs override."""
    ckpt_dir = os.path.join(base_dir, ablation_name)
    if not os.path.isdir(ckpt_dir):
        return None, 0
    pth_files = sorted(glob.glob(os.path.join(ckpt_dir, f"{ablation_name}_epoch*.pth")))
    if not pth_files:
        return None, 0

    preemptive_ep = preemptive_epochs.get(ablation_name, None)
    if preemptive_ep is not None:
        best_match = None
        for pf in pth_files:
            ckpt = torch.load(pf, map_location='cpu', weights_only=False)
            if ckpt['epoch'] <= preemptive_ep:
                best_match = pf
        if best_match:
            print(f"    PREEMPTIVE: Loading {ablation_name} (requested <= {preemptive_ep})")
            return best_match, preemptive_ep # Note: original returned ckpt['epoch'] but logic below needs the path
        return None, 0

    latest = pth_files[-1]
    ckpt = torch.load(latest, map_location='cpu', weights_only=False)
    print(f"    Found checkpoint: {ablation_name} epoch {ckpt['epoch']}")
    return latest, ckpt['epoch']


def _freeze(model):
    for p in model.encoder.parameters(): p.requires_grad = False
def _unfreeze(model):
    for p in model.encoder.parameters(): p.requires_grad = True


def train_one_epoch(model, loader, optimizer, scaler, criterion, device, config,
                    use_edge, use_osl, use_gal, epoch):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc=f"  Epoch {epoch}", leave=False)
    for bi, (img, mask) in enumerate(pbar):
        img, mask = img.to(device), mask.to(device)
        optimizer.zero_grad()
        with autocast(enabled=config["mixed_precision"]):
            pred, ef, _ = model(img)
            loss = 0.5 * criterion['bce'](pred, mask) + 0.5 * criterion['tversky'](pred, mask)
            loss += 0.1 * interior_loss(pred, mask)
            if use_edge and ef is not None:
                loss += 0.2 * torch.nn.functional.binary_cross_entropy_with_logits(ef[:, :1], edge_target(mask))
            if use_osl and epoch <= config["epochs"] // 2:
                loss += 0.2 * osl_loss(pred, mask)
            if use_gal and epoch <= config["epochs"] // 2:
                loss += 0.1 * gal_loss(pred, mask)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{total_loss/(bi+1):.4f}")
    return total_loss / len(loader)


def validate(model, loader, device, config):
    model.eval()
    all_ious, all_metrics = [], []
    with torch.no_grad():
        for img, mask in tqdm(loader, desc="  Val", leave=False):
            img, mask = img.to(device), mask.to(device)
            with autocast(enabled=config["mixed_precision"]):
                pred, _, _ = model(img)
            all_ious.append(compute_iou(pred, mask))
            all_metrics.append(compute_full_metrics(pred, mask))
    avg = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0]}
    return np.mean(all_ious), avg


def train_model(abl_name, abl_cfg, train_ld, val_ld, val_ds, device, config, dirs, preemptive_epochs={}):
    """Full training with auto-resume."""
    print(f"\n{'='*60}")
    print(f"  {abl_name}: {abl_cfg['desc']}")
    print(f"  edge={abl_cfg['edge']} osl={abl_cfg['osl']} gal={abl_cfg['gal']}")
    print(f"{'='*60}")

    ckpt_dir = dirs['checkpoints']
    results_dir = dirs['results']

    resume_path, _ = find_latest_checkpoint(ckpt_dir, abl_name, device, preemptive_epochs)
    model = EdgeUNetViT(use_edge=abl_cfg['edge']).to(device)

    bb = list(model.encoder.parameters())
    bb_ids = set(id(p) for p in bb)
    head = [p for p in model.parameters() if id(p) not in bb_ids]

    optimizer = torch.optim.AdamW([
        {'params': bb,   'lr': config["lr_backbone"]},
        {'params': head, 'lr': config["lr_head"]},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"], 1e-7)
    scaler = GradScaler(enabled=config["mixed_precision"])
    criterion = {'bce': nn.BCEWithLogitsLoss(), 'tversky': TverskyLoss(0.55, 0.45)}
    ckpt_mgr = CheckpointManager(ckpt_dir, abl_name, config, config["save_top_k"])

    history = {'train_loss': [], 'val_iou': [], 'val_metrics': [], 'lr': [], 'time': []}
    best_iou, best_epoch, best_path = 0.0, 0, None
    bad_epochs, start_epoch = 0, 1
    warmup = config.get("warmup_epochs", 3)

    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        scaler.load_state_dict(ckpt['scaler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_iou = ckpt['iou']
        best_epoch = ckpt['epoch']
        if ckpt.get('history'): history = ckpt['history']
        print(f"    RESUMING from epoch {start_epoch} (best IoU={best_iou:.4f})")
    else:
        print(f"    Starting from scratch")

    if start_epoch > config["epochs"]:
        print(f"    Already completed - skipping")
        fm = history['val_metrics'][-1] if history['val_metrics'] else {}
        return {'model': model, 'best_iou': best_iou, 'best_epoch': best_epoch,
                'best_path': resume_path, 'history': history, 'total_time': 0, 'final_metrics': fm}

    t0 = time.time()
    for epoch in range(start_epoch, config["epochs"] + 1):
        ep_t = time.time()
        if epoch <= warmup: _freeze(model)
        else: _unfreeze(model)

        if epoch == warmup + 1:
            print(f"    Backbone UNFROZEN at epoch {epoch}")

        loss = train_one_epoch(model, train_ld, optimizer, scaler, criterion, device, config,
                               abl_cfg['edge'], abl_cfg['osl'], abl_cfg['gal'], epoch)
        history['train_loss'].append(loss)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        val_iou, val_met = validate(model, val_ld, device, config)
        val_met['loss'] = loss
        history['val_iou'].append(val_iou)
        history['val_metrics'].append(val_met)
        ep_min = (time.time() - ep_t) / 60
        history['time'].append(ep_min)

        print(f"  Ep {epoch}/{config['epochs']} | Loss={loss:.4f} IoU={val_iou:.4f} "
              f"P={val_met['precision']:.4f} R={val_met['recall']:.4f} | {ep_min:.1f}m")

        vis_dir = os.path.join(results_dir, abl_name, "viz")
        visualize_predictions(model, val_ds, device, config, config["num_vis_samples"], vis_dir, epoch, abl_name)
        ckpt_mgr.save(model, optimizer, scheduler, scaler, epoch, val_iou, history, val_met, abl_cfg)

        if val_iou > best_iou:
            best_iou, best_epoch, bad_epochs = val_iou, epoch, 0
            best_path = os.path.join(ckpt_dir, abl_name, f"{abl_name}_BEST.pth")
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'iou': val_iou, 'val_metrics': val_met, 'config': config}, best_path)
            print(f"    NEW BEST IoU: {best_iou:.4f}")
        else:
            bad_epochs += 1
            print(f"    No improvement ({bad_epochs}/{config['patience']})")

        if epoch > warmup and bad_epochs >= config['patience']:
            print(f"    EARLY STOPPING at epoch {epoch}")
            break
        scheduler.step()

    total_t = time.time() - t0
    print(f"\n  {abl_name} done | Best IoU={best_iou:.4f} @ ep {best_epoch} | {total_t/3600:.2f}h")

    if best_path and os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)['model_state_dict'])

    plot_training_history(history, os.path.join(results_dir, abl_name, "history.png"))
    return {'model': model, 'best_iou': best_iou, 'best_epoch': best_epoch,
            'best_path': best_path, 'history': history, 'total_time': total_t, 'final_metrics': val_met}


def evaluate_on_test(model, test_loader, ablation_name, device, config, dirs, abl_configs):
    """Full test evaluation."""
    print(f"\n  Evaluating {ablation_name} on test set...")
    model.eval()
    all_metrics, all_ious, all_losses = [], [], []
    criterion_bce = nn.BCEWithLogitsLoss()

    results_dir = dirs['results']
    tables_dir = dirs['tables']

    result_dir = os.path.join(results_dir, ablation_name, "test_predictions")
    os.makedirs(result_dir, exist_ok=True)

    with torch.no_grad():
        for idx, (img, mask) in enumerate(tqdm(test_loader, desc="Testing", leave=False)):
            img, mask = img.to(device), mask.to(device)
            with autocast(enabled=config["mixed_precision"]):
                pred, _, _ = model(img)
                loss = criterion_bce(pred, mask).item()
            all_losses.append(loss)
            for b in range(img.shape[0]):
                m = compute_full_metrics(pred[b:b+1], mask[b:b+1])
                all_metrics.append(m)
                all_ious.append(m['iou'])

            if idx < 10:
                from src.utils import make_green_overlay
                import matplotlib.pyplot as plt
                for b in range(min(img.shape[0], 2)):
                    img_np = img[b].permute(1, 2, 0).cpu().numpy()
                    gt_np = mask[b, 0].cpu().numpy()
                    prob = torch.sigmoid(pred[b, 0]).cpu().numpy()
                    pred_bin = (prob > 0.5).astype(np.uint8)
                    ov = make_green_overlay(img_np, pred_bin)

                    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
                    axes[0].imshow(img_np);          axes[0].set_title('Input');       axes[0].axis('off')
                    axes[1].imshow(gt_np, cmap='gray');   axes[1].set_title('GT');     axes[1].axis('off')
                    axes[2].imshow(pred_bin, cmap='gray'); axes[2].set_title('Pred');  axes[2].axis('off')
                    axes[3].imshow(ov);              axes[3].set_title('Overlay');      axes[3].axis('off')
                    axes[4].imshow(prob, cmap='jet'); axes[4].set_title('Prob Map');    axes[4].axis('off')
                    sp = os.path.join(result_dir, f"test_{idx*img.shape[0]+b:04d}.png")
                    plt.savefig(sp, dpi=100, bbox_inches='tight')
                    plt.close()

    final = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0]}
    final['loss'] = np.mean(all_losses)
    final['iou_mean'] = np.mean(all_ious)
    final['iou_std'] = np.std(all_ious)

    print_ieee_table(final, abl_configs[ablation_name]['desc'], ablation_name, tables_dir)

    jp = os.path.join(results_dir, ablation_name, "test_metrics.json")
    with open(jp, 'w') as f:
        json.dump(final, f, indent=2)
    print(f"    Saved: {jp}")

    return final


def run_full_ablation(device, config, dirs, abl_configs, preemptive_epochs={}):
    """Complete ablation pipeline."""
    print(f"\n{'#'*70}")
    print(f"# FULL ABLATION STUDY ({len(abl_configs)} configs)")
    print(f"{'#'*70}")

    train_ld, val_ld, test_ld, val_ds, test_ds = get_data_loaders(
        config["data_root"], config["labeled_fraction"], config["batch_size"], config["img_size"])

    all_results = {}
    all_models  = {}

    for abl_name, abl_cfg in abl_configs.items():
        result = train_model(abl_name, abl_cfg, train_ld, val_ld, val_ds, device, config, dirs, preemptive_epochs)
        test_met = evaluate_on_test(result['model'], test_ld, abl_name, device, config, dirs, abl_configs)
        result['test_metrics'] = test_met
        all_results[abl_name] = result
        all_models[abl_name]  = result['model']

        with open(os.path.join(dirs['results'], "ablation_results.json"), 'w') as f:
            json.dump({
                k: {
                    'best_iou': v['best_iou'],
                    'best_epoch': v['best_epoch'],
                    'total_time': v['total_time'],
                    'test_metrics': v['test_metrics']
                }
                for k, v in all_results.items()
            }, f, indent=2)

    print(f"\n{'='*60}")
    print("  Generating paper figures...")
    print(f"{'='*60}")
    generate_fig3_qualitative(all_models, test_ds, device, config, os.path.join(dirs['figures'], "fig3_qualitative.png"))
    generate_fig4_ablation(all_models, test_ds, device, config, os.path.join(dirs['figures'], "fig4_ablation.png"))
    
    compare_ablations({
        k: {
            'best_iou': v['best_iou'],
            'best_epoch': v['best_epoch'],
            'final_metrics': v['test_metrics'],
            'total_time': v['total_time']
        }
        for k, v in all_results.items()
    }, os.path.join(dirs['figures'], "ablation_comparison.png"))

    return all_results

# auto-commit
