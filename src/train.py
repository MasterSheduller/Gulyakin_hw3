import argparse, json, time
from pathlib import Path
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import f1_score
from tqdm import tqdm

from .data import seed_everything, build_loaders
from .model import build_model, freeze_backbone, unfreeze_all


@torch.inference_mode()
def evaluate_f1(model, loader, device):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        preds.append(logits.argmax(1).cpu().numpy())
        targets.append(y.numpy())
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    return f1_score(targets, preds, average='micro'), preds, targets


def run_epoch(model, loader, criterion, optimizer, scaler, device, train: bool):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    pbar = tqdm(loader, leave=False, desc='train' if train else 'val')
    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            with torch.cuda.amp.autocast(enabled=scaler is not None):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        loss_sum += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
        pbar.set_postfix(loss=f'{loss_sum/total:.4f}', acc=f'{correct/total:.4f}')
    return loss_sum / total, correct / total


def train(cfg_path: str):
    cfg = yaml.safe_load(open(cfg_path))
    seed_everything(cfg['seed'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    classes, tr_ld, va_ld = build_loaders(cfg)
    num_classes = len(classes)
    model = build_model(cfg['model']['name'], num_classes,
                        cfg['model']['pretrained'], cfg['model']['dropout']).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg['train']['label_smoothing'])
    use_amp = cfg['train']['amp'] and device == 'cuda'
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    history = {'epoch': [], 'phase': [], 'train_loss': [], 'train_acc': [],
               'val_loss': [], 'val_acc': [], 'val_f1': []}
    t0 = time.time()

    if cfg['train']['epochs_head'] > 0:
        freeze_backbone(model)
        opt = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                    lr=cfg['train']['lr_head'],
                    weight_decay=cfg['train']['weight_decay'])
        sched = CosineAnnealingLR(opt, T_max=cfg['train']['epochs_head'])
        for ep in range(cfg['train']['epochs_head']):
            trl, tra = run_epoch(model, tr_ld, criterion, opt, scaler, device, True)
            val, _, _ = evaluate_f1(model, va_ld, device)
            vll, vaa = run_epoch(model, va_ld, criterion, None, None, device, False)
            sched.step()
            history['epoch'].append(ep + 1); history['phase'].append('head')
            history['train_loss'].append(trl); history['train_acc'].append(tra)
            history['val_loss'].append(vll); history['val_acc'].append(vaa)
            history['val_f1'].append(val)
            print(f'[head] ep={ep+1} tr_loss={trl:.4f} tr_acc={tra:.4f} '
                  f'val_loss={vll:.4f} val_f1={val:.4f}')

    best_f1, best_state = 0.0, None
    if cfg['train']['epochs_ft'] > 0:
        unfreeze_all(model)
        opt = AdamW(model.parameters(), lr=cfg['train']['lr_ft'],
                    weight_decay=cfg['train']['weight_decay'])
        sched = CosineAnnealingLR(opt, T_max=cfg['train']['epochs_ft'])
        for ep in range(cfg['train']['epochs_ft']):
            trl, tra = run_epoch(model, tr_ld, criterion, opt, scaler, device, True)
            val, _, _ = evaluate_f1(model, va_ld, device)
            vll, vaa = run_epoch(model, va_ld, criterion, None, None, device, False)
            sched.step()
            history['epoch'].append(cfg['train']['epochs_head'] + ep + 1)
            history['phase'].append('ft')
            history['train_loss'].append(trl); history['train_acc'].append(tra)
            history['val_loss'].append(vll); history['val_acc'].append(vaa)
            history['val_f1'].append(val)
            print(f'[ft]   ep={ep+1} tr_loss={trl:.4f} tr_acc={tra:.4f} '
                  f'val_loss={vll:.4f} val_f1={val:.4f}')
            if val > best_f1:
                best_f1 = val
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    else:
        best_f1, _, _ = evaluate_f1(model, va_ld, device)
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    print(f'best val micro-F1 = {best_f1:.4f}, time = {elapsed/60:.1f} min')

    out_w = Path(cfg['paths']['weights']); out_w.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': best_state, 'classes': classes, 'config': cfg}, out_w)
    out_h = Path(cfg['paths']['history']); out_h.parent.mkdir(parents=True, exist_ok=True)
    json.dump({'history': history, 'best_val_f1': best_f1,
               'time_min': elapsed / 60, 'cfg_path': cfg_path},
              open(out_h, 'w'), indent=2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    train(ap.parse_args().config)