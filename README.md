# Stroke Prediction — ML Pipeline

Предсказание инсульта по клиническим данным пациента.  
Бинарная классификация с сильным дисбалансом классов (~5% позитивных).

---

## Результаты

| Метрика | Значение |
|---|---|
| ROC-AUC | **0.7953** |
| Recall (stroke) | **0.72** |
| Precision (stroke) | 0.15 |
| F1 (stroke) | 0.24 |

> Модель находит **72% реальных инсультов** в тестовой выборке.  
> Для медицинской задачи recall важнее precision: лучше лишний раз предупредить, чем пропустить.

### Сравнение базовых моделей

| Модель | ROC-AUC |
|---|---|
| Logistic Regression | 0.7978 |
| Random Forest | 0.7739 |
| LightGBM (baseline) | 0.7716 |
| **LightGBM + Optuna** | **0.7953** |

### Графики

<p align="center">
  <img src="results/roc_curve.png" width="48%"/>
  <img src="results/confusion_matrix.png" width="38%"/>
</p>

<p align="center">
  <img src="results/feature_importance.png" width="80%"/>
</p>

---

## Датасет

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) — 5110 записей о пациентах.

| Признак | Описание |
|---|---|
| age | Возраст пациента |
| hypertension | Наличие гипертонии |
| heart_disease | Наличие болезни сердца |
| avg_glucose_level | Средний уровень глюкозы |
| bmi | Индекс массы тела |
| gender, ever_married, work_type, ... | Социальные признаки |
| **stroke** | Целевая переменная (0 / 1) |

Распределение классов: **95% — нет инсульта**, 5% — инсульт.

---

## Структура проекта

```
stroke_prediction/
├── data/
│   └── healthcare-dataset-stroke-data.csv
├── results/
│   ├── roc_curve.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── config.py        # пути и гиперпараметры
├── preprocess.py    # очистка данных + feature engineering
├── train.py         # обучение, Optuna, MLflow
└── evaluate.py      # графики и метрики
```

---

## Пайплайн

```
CSV
 ↓
Preprocessing
  • удаление строк с gender=Other
  • заполнение пропусков bmi медианой по полу
  • Label Encoding категориальных признаков
  • Feature Engineering: age×glucose, bmi×age, risk_score, is_obese
 ↓
Train / Test split  80% / 20%, stratify=stroke
 ↓
Baseline: LogisticRegression, RandomForest, LightGBM
 ↓
Optuna (100 trials, CV=5 с SMOTE внутри фолдов)
  • оптимизирует F-beta (beta=2) — приоритет recall
 ↓
Финальная LightGBM + оптимальный порог → MLflow artifact
```

---

## Установка и запуск

```bash
pip install pandas scikit-learn imbalanced-learn lightgbm optuna mlflow matplotlib
```

Положи датасет в `data/`:
```
data/healthcare-dataset-stroke-data.csv
```

```bash
python train.py      # обучение (~5 мин)
python evaluate.py   # графики в results/
```

Просмотр экспериментов в MLflow:
```bash
mlflow ui
# http://localhost:5000
```
