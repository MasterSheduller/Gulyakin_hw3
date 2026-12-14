import json, glob
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

FIG = Path('reports/figures')
FIG.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(10, 5))
for f in sorted(glob.glob(str(FIG / '*_history.json'))):
    d = json.load(open(f))
    h = d['history']
    name = Path(f).stem.replace('_history', '')
    plt.plot(h['epoch'], h['val_f1'], 'o-', label=f"{name} (best={d['best_val_f1']:.4f})")
plt.xlabel('epoch'); plt.ylabel('val micro-F1')
plt.title('Сравнение запусков: val micro-F1 по эпохам')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(FIG / 'comparison_val_f1.png', dpi=120)
plt.close()

d = json.load(open(FIG / 'final_history.json'))
h = d['history']
plt.figure(figsize=(10, 5))
plt.plot(h['epoch'], h['train_loss'], 'o-', label='train_loss')
plt.plot(h['epoch'], h['val_loss'], 'o-', label='val_loss')
plt.xlabel('epoch'); plt.ylabel('loss')
plt.title('Итоговая модель: loss по эпохам')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(FIG / 'final_loss.png', dpi=120)
plt.close()

cm = np.loadtxt(FIG / 'confusion_matrix.csv', delimiter=',', dtype=int)
classes = sorted(p.name for p in Path('data/train/train').iterdir() if p.is_dir())
plt.figure(figsize=(16, 14))
sns.heatmap(cm, xticklabels=classes, yticklabels=classes, cmap='Blues', cbar_kws={'label': 'count'})
plt.xlabel('predicted'); plt.ylabel('true')
plt.title('Confusion matrix (final model, val)')
plt.xticks(rotation=90, fontsize=7); plt.yticks(fontsize=7)
plt.tight_layout()
plt.savefig(FIG / 'confusion_matrix.png', dpi=120)
plt.close()

print('Figures saved to', FIG)