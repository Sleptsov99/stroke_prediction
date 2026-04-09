import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import config


CATEGORICAL_COLS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
DROP_COLS        = ["id"]
TARGET           = "stroke"


def add_features(df):
    df["age_glucose"] = df["age"] * df["avg_glucose_level"]
    df["bmi_age"]     = df["bmi"] * df["age"]
    df["risk_score"]  = df["hypertension"] + df["heart_disease"]
    df["is_obese"]    = (df["bmi"] >= 30).astype(int)
    return df


def load_and_preprocess():
    df = pd.read_csv(config.DATA_PATH)

    df = df[df["gender"] != "Other"].reset_index(drop=True)
    df = df.drop(columns=DROP_COLS)

    df["bmi"] = df.groupby("gender")["bmi"].transform(lambda x: x.fillna(x.median()))

    le = LabelEncoder()
    for col in CATEGORICAL_COLS:
        df[col] = le.fit_transform(df[col].astype(str))

    df = add_features(df)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.VAL_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    print(f"Train: {y_train.value_counts().to_dict()}")
    print(f"Test:  {y_test.value_counts().to_dict()}")

    return X_train, X_test, y_train, y_test, X.columns.tolist()
