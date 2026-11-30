import os
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_PATH = os.path.join(BASE_DIR, "data", "UNSW_NB15_training-set.csv")
TEST_PATH = os.path.join(BASE_DIR, "data", "UNSW_NB15_testing-set.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

print("Carregando dados...")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

TARGET = "attack_cat"

train_df = train_df.drop(columns=["id", "label"], errors="ignore")
test_df = test_df.drop(columns=["id", "label"], errors="ignore")

train_df[TARGET] = train_df[TARGET].astype(str).str.strip()
test_df[TARGET] = test_df[TARGET].astype(str).str.strip()

train_df = train_df[train_df[TARGET] != ""]
test_df = test_df[test_df[TARGET] != ""]

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

numeric_features = X_train.select_dtypes(include="number").columns.tolist()
categorical_features = X_train.select_dtypes(exclude="number").columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1
    )
}

results = {}
best_model = None
best_score = -1
best_name = ""

print("\nTreinando modelos...")

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="weighted")

    results[name] = {
        "accuracy": float(accuracy),
        "f1_weighted": float(f1),
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )
    }

    print(f"\n{name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-score ponderado: {f1:.4f}")

    if f1 > best_score:
        best_score = f1
        best_model = pipeline
        best_name = name
        best_predictions = predictions

# Matriz de confusão do melhor modelo
class_names = sorted(y_test.unique().tolist())

matrix = confusion_matrix(
    y_test,
    best_predictions,
    labels=class_names
)

results["confusion_matrix"] = matrix.tolist()
results["class_names"] = class_names
results["best_model"] = best_name
results["test_samples"] = int(len(y_test))
results["train_samples"] = int(len(y_train))

model_path = os.path.join(MODEL_DIR, "cyberguard_model.joblib")
joblib.dump(best_model, model_path)

report_path = os.path.join(REPORT_DIR, "results.json")

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print("\n" + "=" * 50)
print(f"Melhor modelo: {best_name}")
print(f"F1-score: {best_score:.4f}")
print(f"Modelo salvo em: {model_path}")
print("=" * 50)