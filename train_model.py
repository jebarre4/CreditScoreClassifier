"""Train the deployed model and write everything the Streamlit app needs.

Run once:  python train_model.py path/to/train.csv
Outputs:   model.joblib, model_card.json, sample_customers.csv
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prep import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, clean

LABELS = ["Poor", "Standard", "Good"]

raw = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "train.csv", low_memory=False)
df = clean(raw)

# time ordered split, same as the team notebook: train January to June, hold out July to August
train = df[df["Month_Num"] <= 6]
test = df[df["Month_Num"] >= 7]

# same pipeline and settings as the team notebook (tuned random forest, depth 24)
model = Pipeline([
    ("prep", ColumnTransformer([
        ("numeric", Pipeline([("fill_missing", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)])),
    ("rf", RandomForestClassifier(n_estimators=150, max_depth=24, min_samples_leaf=5,
                                  random_state=42, n_jobs=-1)),
])
model.fit(train[FEATURES], train[TARGET])

pred_tr = model.predict(train[FEATURES])
pred_te = model.predict(test[FEATURES])
cm = confusion_matrix(test[TARGET], pred_te, labels=LABELS)

# importance rolled back up to the original column names
names = model.named_steps["prep"].get_feature_names_out()
imp = pd.Series(model.named_steps["rf"].feature_importances_, index=names)
rolled = {}
for n, v in imp.items():
    base = n.split("__", 1)[1]
    for c in CATEGORICAL_FEATURES:
        if base.startswith(c + "_"):
            base = c
    rolled[base] = rolled.get(base, 0) + float(v)

card = {
    "train_months": "January to June",
    "holdout_months": "July to August",
    "n_train": int(len(train)),
    "n_holdout": int(len(test)),
    "train_accuracy": round(accuracy_score(train[TARGET], pred_tr), 4),
    "holdout_accuracy": round(accuracy_score(test[TARGET], pred_te), 4),
    "holdout_macro_f1": round(f1_score(test[TARGET], pred_te, average="macro"), 4),
    "poor_recall": round(cm[0, 0] / cm[0].sum(), 4),
    "poor_to_good": int(cm[0, 2]),
    "labels": LABELS,
    "confusion_matrix": cm.tolist(),
    "importance": dict(sorted(rolled.items(), key=lambda kv: -kv[1])),
    "params": {"n_estimators": 150, "max_depth": 24, "min_samples_leaf": 5},
    "numeric_stats": {c: {"min": float(df[c].quantile(0.01)), "max": float(df[c].quantile(0.99)),
                          "median": float(df[c].median())} for c in NUMERIC_FEATURES},
    "categories": {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL_FEATURES},
}

joblib.dump(model, "model.joblib", compress=("xz", 9))  # keeps the file under GitHub's 25 MB upload limit
json.dump(card, open("model_card.json", "w"), indent=2)

# a small slice of the July to August holdout (never seen in training) for the demo
sample = pd.concat([test[test[TARGET] == c].sample(100, random_state=1) for c in LABELS]).sample(frac=1, random_state=1)
sample.drop(columns=["ID"]).to_csv("sample_customers.csv", index=False)

print(json.dumps({k: card[k] for k in ["train_accuracy", "holdout_accuracy", "holdout_macro_f1",
                                       "poor_recall", "poor_to_good"]}, indent=2))
print(cm)
