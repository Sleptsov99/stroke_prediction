# Stroke Prediction — Classic ML Pipeline

Предсказание инсульта по клиническим данным пациента.  
Бинарная классификация с сильным дисбалансом классов (~5% позитивных).

---

## Особенности

- Устранение дисбаланса классов через **SMOTE**
- Сравнение базовых моделей: Logistic Regression, Random Forest, LightGBM
- Подбор гиперпараметров через **Optuna** (50 trials)
- Трекинг экспериментов через **MLflow**
- Визуализация: ROC-кривая, Confusion Matrix, Feature Importance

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
| **stroke** | Целевая переменная |

---

## Структура проекта

```
stroke_prediction/
├── data/                  # датасет (скачать с Kaggle)
├── results/               # графики после evaluate.py
├── config.py              # пути и настройки
├── preprocess.py          # загрузка, обработка пропусков, SMOTE
├── train.py               # сравнение моделей + Optuna + MLflow
└── evaluate.py            # ROC, Confusion Matrix, Feature Importance
```

---

## Запуск

**Установка зависимостей:**
```bash
pip install pandas scikit-learn imbalanced-learn lightgbm optuna mlflow matplotlib
```

**Скачай датасет с Kaggle** и положи в `data/`:
```
data/healthcare-dataset-stroke-data.csv
```
Или укажи путь через переменную окружения:
```bash
export DATA_PATH=/path/to/healthcare-dataset-stroke-data.csv
```

**Обучение:**
```bash
python train.py
```

**MLflow UI:**
```bash
mlflow ui
# http://localhost:5000
```

**Визуализация:**
```bash
python evaluate.py
```

---

## Пайплайн

```
CSV
 ↓
Preprocessing
  - удаление выбросов (gender=Other)
  - заполнение пропусков bmi медианой по полу
  - LabelEncoding категориальных признаков
 ↓
Train / Test split (80/20, stratify)
 ↓
SMOTE (только на train)
 ↓
Baseline comparison
  LogisticRegression | RandomForest | LightGBM
 ↓
Optuna: подбор гиперпараметров LightGBM (50 trials)
 ↓
Финальная модель → MLflow artifact
```
