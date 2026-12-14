import argparse, json
from pathlib import Path
import yaml
import numpy as np
import torch
from sklearn.metrics import f1_score, confusion_matrix
from tqdm import tqdm

from .data import build_loaders
from .model import build_model


@torch.inference_mode()
def main(cfg_path: str, weights: str):
    cfg = yaml.safe_load(open(cfg_path))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    classes, _, va_ld = build_loaders(cfg)
    model = build_model(cfg['model']['name'], len(classes),
                        pretrained=False, dropout=cfg['model']['dropout']).to(device)
    ckpt = torch.load(weights, map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    preds, targets = [], []
    for x, y in tqdm(va_ld, desc='eval'):
        logits = model(x.to(device))
        preds.append(logits.argmax(1).cpu())
        targets.append(y)
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    f1 = f1_score(targets, preds, average='micro')
    print(f'val micro-F1 = {f1:.4f}')

    out = Path('reports/figures'); out.mkdir(parents=True, exist_ok=True)
    json.dump({'val_micro_f1': float(f1)},
              open(out / 'final_eval.json', 'w'), indent=2)

    errors = np.where(preds != targets)[0]
    with open(out / 'errors.txt', 'w') as f:
        for i in errors[:100]:
            f.write(f'{va_ld.dataset.paths[i]}\ttrue={classes[targets[i]]}'
                    f'\tpred={classes[preds[i]]}\n')

    cm = confusion_matrix(targets, preds)
    np.savetxt(out / 'confusion_matrix.csv', cm, fmt='%d', delimiter=',')
    return f1


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--weights', required=True)
    main(ap.parse_args().config, ap.parse_args().weights)