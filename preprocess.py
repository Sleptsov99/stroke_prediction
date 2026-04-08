import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

import config


CATEGORICAL_COLS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
NUMERICAL_COLS   = ["age", "avg_glucose_level", "bmi"]
DROP_COLS        = ["id"]
TARGET           = "stroke"


def load_and_preprocess():
    df = pd.read_csv(config.DATA_PATH)

    # Убираем единственную строку с gender == "Other" (не информативно)
    df = df[df["gender"] != "Other"].reset_index(drop=True)

    # Удаляем id
    df = df.drop(columns=DROP_COLS)

    # Заполняем пропуски в bmi медианой по полу
    df["bmi"] = df.groupby("gender")["bmi"].transform(lambda x: x.fillna(x.median()))

    # Кодируем категориальные признаки
    le = LabelEncoder()
    for col in CATEGORICAL_COLS:
        df[col] = le.fit_transform(df[col].astype(str))

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.VAL_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    # SMOTE: устраняем дисбаланс только на train
    smote = SMOTE(random_state=config.RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    print(f"Train до SMOTE:  {y_train.value_counts().to_dict()}")
    print(f"Train после SMOTE: {pd.Series(y_train_res).value_counts().to_dict()}")
    print(f"Test:            {y_test.value_counts().to_dict()}")

    return X_train_res, X_test, y_train_res, y_test, X.columns.tolist()
