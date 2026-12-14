from __future__ import annotations
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

IMG_EXTS = {'.png', '.jpg', '.jpeg'}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(img_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])


class PathLabelDataset(Dataset):
    def __init__(self, paths, labels, cls_to_idx, tfm):
        self.paths = paths
        self.labels = labels
        self.cls_to_idx = cls_to_idx
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        return self.tfm(img), self.cls_to_idx[self.labels[i]]


class TestDataset(Dataset):
    def __init__(self, root: Path, tfm):
        self.root = Path(root)
        self.files = sorted(
            p for p in self.root.iterdir() if p.suffix.lower() in IMG_EXTS
        )
        self.tfm = tfm

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        p = self.files[i]
        return self.tfm(Image.open(p).convert('RGB')), p.name


def discover_classes(train_dir: Path) -> list[str]:
    return sorted(p.name for p in Path(train_dir).iterdir() if p.is_dir())


def make_train_val_split(train_dir: Path, val_size: float, seed: int):
    classes = discover_classes(train_dir)
    all_paths, all_labels = [], []
    for c in classes:
        for p in sorted((Path(train_dir) / c).glob('*')):
            if p.suffix.lower() in IMG_EXTS:
                all_paths.append(str(p))
                all_labels.append(c)
    idx = np.arange(len(all_paths))
    tr_idx, va_idx = train_test_split(
        idx, test_size=val_size, stratify=all_labels, random_state=seed
    )
    return (
        classes,
        [all_paths[i] for i in tr_idx], [all_paths[i] for i in va_idx],
        [all_labels[i] for i in tr_idx], [all_labels[i] for i in va_idx],
    )


def build_loaders(cfg):
    root = Path(cfg['data']['root'])
    train_dir = root / cfg['data']['train_dir']
    img_size = cfg['data']['img_size']
    seed = cfg['seed']
    classes, tr_p, va_p, tr_l, va_l = make_train_val_split(
        train_dir, cfg['data']['val_size'], seed
    )
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    tr_ds = PathLabelDataset(tr_p, tr_l, cls_to_idx,
                             build_transforms(img_size, True))
    va_ds = PathLabelDataset(va_p, va_l, cls_to_idx,
                             build_transforms(img_size, False))
    tr_ld = DataLoader(tr_ds, batch_size=cfg['train']['batch_size'],
                       shuffle=True, num_workers=cfg['data']['num_workers'],
                       pin_memory=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=cfg['train']['batch_size'],
                       shuffle=False, num_workers=cfg['data']['num_workers'],
                       pin_memory=True)
    return classes, tr_ld, va_ld


def build_test_loader(cfg):
    root = Path(cfg['data']['root'])
    ds = TestDataset(root / cfg['data']['test_dir'],
                     build_transforms(cfg['data']['img_size'], False))
    return DataLoader(ds, batch_size=cfg['train']['batch_size'],
                      shuffle=False, num_workers=cfg['data']['num_workers'])