import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class WHUDataset(Dataset):
    def __init__(self, image_paths, mask_paths=None, img_size=512, augment=False):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.img_size = img_size
        self.augment = augment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = None
        if self.mask_paths and len(self.mask_paths) > idx:
            mask = Image.open(self.mask_paths[idx]).convert("L")
            mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        if self.augment:
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                if mask: mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                if mask: mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
            k = random.randint(0, 3)
            rot_map = {1: Image.ROTATE_90, 2: Image.ROTATE_180, 3: Image.ROTATE_270}
            if k in rot_map:
                img = img.transpose(rot_map[k])
                if mask: mask = mask.transpose(rot_map[k])
            img_np = np.array(img).astype(np.float32)
            img_np *= random.uniform(0.85, 1.15)
            mean_v = img_np.mean()
            img_np = (img_np - mean_v) * random.uniform(0.85, 1.15) + mean_v
            img = Image.fromarray(np.clip(img_np, 0, 255).astype(np.uint8))

        img_t = torch.tensor(np.array(img) / 255.0).permute(2, 0, 1).float()
        if mask is not None:
            mask_t = torch.tensor(np.array(mask) / 255.0).unsqueeze(0).float()
            return img_t, mask_t
        return img_t


def find_whu_dataset(data_root="/kaggle/input/whu-building-dataset/WHU"):
    candidates = [
        "/kaggle/input/datasets/sengulgs/whu-building-dataset/WHU",
        "/kaggle/input/whu-building-dataset/WHU",
        "/kaggle/input/whu-building-dataset",
        data_root,
    ]
    for p in candidates:
        if os.path.isdir(p) and (os.path.isdir(os.path.join(p, "train")) or
                                  os.path.isdir(os.path.join(p, "test"))):
            print(f"Dataset found: {p}")
            return p
    if os.path.exists("/kaggle/input"):
        for dp, dns, _ in os.walk("/kaggle/input"):
            if "train" in dns and os.path.isdir(os.path.join(dp, "train", "Image")):
                print(f"Dataset found (deep): {dp}")
                return dp
    raise FileNotFoundError("WHU dataset not found!")


def get_data_loaders(data_root="/kaggle/input/whu-building-dataset/WHU", labeled_fraction=0.10, batch_size=2, img_size=512):
    root = find_whu_dataset(data_root)
    exts = ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp"]
    def load_paths(d):
        if not os.path.isdir(d): return []
        out = []
        for e in exts:
            out.extend(glob.glob(os.path.join(d, e)))
            out.extend(glob.glob(os.path.join(d, e.upper())))
        return sorted(out)

    ti = load_paths(os.path.join(root, "train", "Image"))
    tm = load_paths(os.path.join(root, "train", "Mask"))
    vi = load_paths(os.path.join(root, "val", "Image"))
    vm = load_paths(os.path.join(root, "val", "Mask"))
    tei = load_paths(os.path.join(root, "test", "Image"))
    tem = load_paths(os.path.join(root, "test", "Mask"))
    if not vi:
        s = len(tei) // 2
        vi, vm = tei[:s], tem[:s]
        tei, tem = tei[s:], tem[s:]
    k = max(1, int(len(ti) * labeled_fraction))
    ti, tm = ti[:k], tm[:k]
    print(f"Train: {len(ti)} | Val: {len(vi)} | Test: {len(tei)} ({labeled_fraction*100:.0f}% labeled)")

    train_ds = WHUDataset(ti, tm, img_size, augment=True)
    val_ds   = WHUDataset(vi, vm, img_size, augment=False)
    test_ds  = WHUDataset(tei, tem, img_size, augment=False)
    kw = dict(num_workers=2, pin_memory=True)
    train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=len(train_ds)>=batch_size, **kw)
    val_ld   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **kw)
    test_ld  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **kw)
    return train_ld, val_ld, test_ld, val_ds, test_ds

# auto-commit
