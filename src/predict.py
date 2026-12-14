import argparse
from pathlib import Path
import yaml
import pandas as pd
import torch
from tqdm import tqdm

from .data import build_test_loader
from .model import build_model


@torch.inference_mode()
def main(cfg_path: str, weights: str, output: str):
    cfg = yaml.safe_load(open(cfg_path))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = torch.load(weights, map_location=device)
    classes = ckpt['classes']
    model = build_model(cfg['model']['name'], len(classes),
                        pretrained=False, dropout=cfg['model']['dropout']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    loader = build_test_loader(cfg)
    rows = []
    for x, names in tqdm(loader, desc='predict'):
        preds = model(x.to(device)).argmax(1).cpu().tolist()
        for name, p in zip(names, preds):
            rows.append({'Id': name, 'Expected': classes[p]})

    sample = pd.read_csv(Path(cfg['data']['root']) / cfg['data']['sample_submission'],
                         dtype={'Id': str})
    sub = pd.DataFrame(rows)
    sub = sample[['Id']].merge(sub, on='Id', how='left')
    assert sub['Expected'].notna().all(), 'Не все Id покрыты предсказаниями'
    sub.to_csv(output, index=False)
    print(f'{output}: {len(sub)} строк')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--output', required=True)
    main(ap.parse_args().config, ap.parse_args().weights, ap.parse_args().output)