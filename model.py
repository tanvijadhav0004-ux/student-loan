import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

MODEL_FILE = Path(__file__).resolve().parent / "model.pkl"
EMPLOYMENT = ["Unemployed", "Self-employed", "Salaried"]
FEATURES = ["income", "age", "credit_score", "loan_amount", "employment",
            "loan_to_income"]


def make_features(income, age, credit_score, loan_amount, employment):
    row = [income, age, credit_score, loan_amount,
           EMPLOYMENT.index(employment), loan_amount / income]
    return pd.DataFrame([row], columns=FEATURES)


def train():
    rng = np.random.default_rng(42)
    n = 6000
    df = pd.DataFrame({
        "income": rng.integers(100_000, 2_500_000, n),
        "age": rng.integers(18, 71, n),
        "credit_score": rng.integers(300, 901, n),
        "employment": rng.choice([0, 1, 2], n, p=[0.15, 0.3, 0.55]),
    })
    df["loan_amount"] = (df.income * rng.uniform(0.2, 8, n)).astype(int)
    df["loan_to_income"] = df.loan_amount / df.income

    limit = np.where(df.employment == 2, 5, 4)
    approved = ((df.credit_score >= 650) & (df.employment > 0)
                & df.age.between(21, 60) & (df.loan_to_income <= limit))
    noise = rng.random(n) < 0.03
    y = np.where(approved ^ noise, "Approved", "Rejected")

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], y, test_size=0.2, random_state=42, stratify=y)
    model = DecisionTreeClassifier(max_depth=8, min_samples_leaf=15,
                                   random_state=42)
    model.fit(X_train, y_train)
    print(f"Test accuracy: {accuracy_score(y_test, model.predict(X_test)):.1%}")
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)
    return model


if __name__ == "__main__":
    train()