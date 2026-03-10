import os
import torch
import argparse
from src.engine import run_full_ablation

def main():
    parser = argparse.ArgumentParser(description="GeoRectNet Ablation Study")
    parser.add_argument("--data-root", type=str, default="/kaggle/input/whu-building-dataset/WHU", help="Path to WHU dataset")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs per ablation")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--img-size", type=int, default=512, help="Input image size")
    parser.add_argument("--lr-backbone", type=float, default=5e-6, help="Backbone learning rate")
    parser.add_argument("--lr-head", type=float, default=5e-4, help="Head learning rate")
    parser.add_argument("--labeled-fraction", type=float, default=0.10, help="Fraction of training data to use")
    parser.add_argument("--mixed-precision", action="store_true", default=True, help="Use mixed precision training")
    parser.add_argument("--num-vis-samples", type=int, default=5, help="Number of samples to visualize per epoch")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--save-top-k", type=int, default=3, help="Number of top checkpoints to keep")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Directory to save logs and checkpoints")
    parser.add_argument("--preemptive-epochs", type=str, default="{}", help="JSON string for preemptive epoch overrides")
    args = parser.parse_args()

    # Paths
    dirs = {
        'checkpoints': os.path.join(args.output_dir, "checkpoints"),
        'results': os.path.join(args.output_dir, "results"),
        'tables': os.path.join(args.output_dir, "tables"),
        'figures': os.path.join(args.output_dir, "figures"),
    }
    for d in dirs.values(): os.makedirs(d, exist_ok=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Ablation Configs
    ABL_CONFIGS = {
        "A0_base": {'edge': False, 'osl': False, 'gal': False, 'desc': "Base (Enc+Dec+ASPP)"},
        "A1_edge": {'edge': True,  'osl': False, 'gal': False, 'desc': "Base + Edge Branch"},
        "A2_osl":  {'edge': True,  'osl': True,  'gal': False, 'desc': "Base + Edge + OSL Loss"},
        "A3_full": {'edge': True,  'osl': True,  'gal': True,  'desc': "Base + Edge + OSL + GAL (Full)"},
    }

    import json
    preemptive_epochs = json.loads(args.preemptive_epochs)

    config = vars(args)
    run_full_ablation(device, config, dirs, ABL_CONFIGS, preemptive_epochs)

if __name__ == "__main__":
    main()

# auto-commit
