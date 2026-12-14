# HW3. Journey to Springfield

## Команда
- Гулякин Николай
- Репозиторий: https://github.com/твой-username/hw3

## Данные
- 20 933 train (42 класса), 991 test
- Папки `train/train/<класс>`, `test/testset/`
- Разбиение: stratified 85/15, `random_state=42`, фиксировано в `configs/*.yaml`
- Обоснование: сохраняет доли классов; validation используется только для выбора модели; test не трогаем до финальной посылки

## Воспроизведение

```bash
python -m pip install -r requirements.txt
python -m src.train --config configs/exp_finetune_r50.yaml
python -m src.evaluate --config configs/final.yaml --weights models/final.pt
python -m src.predict --config configs/final.yaml --weights models/final.pt --output submission.csv

Эксперименты
#	Модель	head ep	ft ep	LR head	LR ft	Batch	Аугментации	val micro-F1	Время, мин
1	resnet50, linear probe	5	0	1e-3	—	64	crop+flip+jitter	0.6277	216
2	resnet50, full FT	2	10	1e-3	1e-4	64	crop+flip+jitter	0.9513	1142

Графики
reports/figures/comparison_val_f1.png — сравнение запусков
reports/figures/final_loss.png — loss итоговой модели
reports/figures/confusion_matrix.png — матрица ошибок 42×42
reports/figures/errors.txt — примеры ошибок

Выводы
Linear probe даёт 0.6277 — уже выше порога 0.58, но далеко от цели.
Fine-tune всей сети даёт 0.9513 — превышает порог 0.95.
Пик на 8-й ft-эпохе; 9–10 эпохи чуть ниже (0.9497, 0.9503) → лёгкое переобучение, best_state сохранён с 8-й эпохи.
Итоговая модель — ResNet50, full FT, 2+10 эпох, LS=0.1.

Итоговая посылка
Файл: submission.csv (991 строка, Id,Expected)
Команда: kaggle competitions submit mipt-dafe-ml-2026-simpsons -f submission.csv -m "resnet50_ft_final_val9513"
Submission ref: 59882411
Public score: 0.90000
Веса: https://github.com/MasterSheduller/Gulyakin_hw3/releases/download/v1.0/final.pt