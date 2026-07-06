# train_and_save_model.py
# Trains the winning model (SVM RBF) on heart_disease.csv and saves it to disk
# so the Streamlit app can load it without retraining.

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

RANDOM_STATE = 42

# ---- 1. Load & clean data (same steps as your notebook) ----
df = pd.read_csv("heart_disease.csv")
df.replace("?", np.nan, inplace=True)

for col in ["ca", "thal"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

numerical_cols = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
categorical_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

for col in numerical_cols:
    df[col].fillna(df[col].median(), inplace=True)
for col in categorical_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

df["num"] = df["num"].apply(lambda x: 0 if x == 0 else 1)

X = df.drop("num", axis=1)
y = df["num"]

# ---- 2. Build the full pipeline: preprocessing + model in ONE object ----
# Bundling everything into a single sklearn Pipeline means the app only
# has to load one file and call .predict() — no separate encoder/scaler bookkeeping.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols),
    ]
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
    ]
)

# ---- 3. Train on ALL data for the deployed model ----
# (Use a train/test split first if you still want a held-out accuracy check.)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
pipeline.fit(X_train, y_train)
print(f"Test accuracy: {pipeline.score(X_test, y_test):.4f}")

# Refit on the full dataset for the final deployed artifact
pipeline.fit(X, y)

# ---- 4. Save the whole pipeline ----
joblib.dump(pipeline, "heart_disease_pipeline.joblib")
print("Saved pipeline to heart_disease_pipeline.joblib")