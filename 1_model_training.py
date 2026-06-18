"""
Load the Adult Income (UCI) dataset, preprocess it, train a
RandomForestClassifier, and save all artefacts needed by the
other scripts.

Dataset source:
  Dua, D. and Graff, C. (2019). UCI Machine Learning Repository.
  Adult dataset. https://archive.ics.uci.edu/ml/datasets/adult
  (Mirror used: raw.githubusercontent.com/jbrownlee/Datasets)
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ──────────────────────────────────────────────
# 1.  Load raw data
# ──────────────────────────────────────────────
URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
]

print("Loading Adult Income dataset...")
df = pd.read_csv(URL, header=None, names=COLUMNS,
                 na_values=[" ?", "?"], skipinitialspace=True)
df = df.dropna().reset_index(drop=True)
print(f"  Loaded {len(df)} rows after dropping missing values.")

# ──────────────────────────────────────────────
# 2.  Encode
# ──────────────────────────────────────────────
# Binary target: 1 = income >50K
df["income"] = (df["income"].str.strip().isin([">50K", ">50K."])).astype(int)

# Select 10 features (mix of numeric and ordinal-encoded categorical)
FEATURE_COLS = [
    "age", "education-num", "capital-gain", "capital-loss",
    "hours-per-week", "workclass", "marital-status",
    "occupation", "relationship", "sex",
]
CATEGORICAL = ["workclass", "marital-status", "occupation", "relationship", "sex"]

encoders = {}
for col in CATEGORICAL:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

X = df[FEATURE_COLS].values.astype(float)
y = df["income"].values
feature_names = np.array(FEATURE_COLS)

print(f"  Features: {FEATURE_COLS}")
print(f"  Class balance: {y.mean():.3f} positive rate")

# ──────────────────────────────────────────────
# 3.  Split
# ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ──────────────────────────────────────────────
# 4.  Train model
#     Keep n_estimators and max_depth moderate:
#     - large enough to be a realistic ensemble
#     - shallow enough that brute-force SHAP remains tractable
#       and feature repetition on a single root-to-leaf path is rare
# ──────────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=8,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print(f"\nModel trained.  Test accuracy: {acc:.4f}")

# ──────────────────────────────────────────────
# 5.  Save artefacts
# ──────────────────────────────────────────────
os.makedirs("data", exist_ok=True)

with open("data/model.pkl", "wb") as f:
    pickle.dump(model, f)

np.save("data/X_train.npy", X_train)
np.save("data/X_test.npy", X_test)
np.save("data/y_train.npy", y_train)
np.save("data/y_test.npy", y_test)
np.save("data/feature_names.npy", feature_names)

print("\nSaved:")
print("  data/model.pkl")
print("  data/X_train.npy, X_test.npy")
print("  data/y_train.npy, y_test.npy")
print("  data/feature_names.npy")

# ──────────────────────────────────────────────
# 6.  Also save a small model for correctness verification
#     (brute-force Shapley is O(2^n), so it needs a tiny forest)
# ──────────────────────────────────────────────
model_small = RandomForestClassifier(
    n_estimators=5,
    max_depth=4,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1,
)
model_small.fit(X_train, y_train)
acc_small = model_small.score(X_test, y_test)
print(f"\nSmall model (for verification).  Test accuracy: {acc_small:.4f}")

with open("data/model_small.pkl", "wb") as f:
    pickle.dump(model_small, f)
print("  data/model_small.pkl")
