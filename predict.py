import pickle
import pandas as pd
from preprocess import CATEGORICAL_COLS
from sklearn.preprocessing import LabelEncoder

import config


def prepare_input(data: dict) -> pd.DataFrame:
    df = pd.DataFrame([data])

    df["bmi"] = df["bmi"].fillna(df["bmi"].median())

    le = LabelEncoder()
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    df["age_glucose"] = df["age"] * df["avg_glucose_level"]
    df["bmi_age"]     = df["bmi"] * df["age"]
    df["risk_score"]  = df["hypertension"] + df["heart_disease"]
    df["is_obese"]    = (df["bmi"] >= 30).astype(int)

    return df


def predict(data: dict) -> dict:
    with open(config.MODEL_PATH, "rb") as f:
        checkpoint = pickle.load(f)

    model         = checkpoint["model"]
    feature_names = checkpoint["feature_names"]
    threshold     = checkpoint.get("threshold", 0.5)

    df = prepare_input(data)
    df = df[feature_names]

    proba = model.predict_proba(df)[0][1]
    pred  = int(proba >= threshold)

    return {
        "stroke_probability": round(float(proba), 4),
        "prediction":         "ИНСУЛЬТ" if pred == 1 else "НЕТ ИНСУЛЬТА",
        "threshold":          threshold,
    }


if __name__ == "__main__":
    example = {
        "gender":             "Male",
        "age":                67,
        "hypertension":       1,
        "heart_disease":      1,
        "ever_married":       "Yes",
        "work_type":          "Private",
        "Residence_type":     "Urban",
        "avg_glucose_level":  228.69,
        "bmi":                36.6,
        "smoking_status":     "formerly smoked",
    }

    result = predict(example)
    print(f"Вероятность инсульта: {result['stroke_probability']:.1%}")
    print(f"Решение:              {result['prediction']}")
    print(f"Порог:                {result['threshold']}")
