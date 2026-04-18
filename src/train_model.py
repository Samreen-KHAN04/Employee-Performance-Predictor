import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/employee_data.csv")

# =========================
# TARGET TRANSFORMATION
# =========================
def convert_perf(x):
    if x == 4:
        return "High"
    elif x == 3:
        return "Medium"
    else:
        return "Low"

df["performance"] = df["PerformanceRating"].apply(convert_perf)

# =========================
# DROP USELESS COLUMNS
# =========================
drop_cols = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours", "PerformanceRating"]
df = df.drop(columns=drop_cols)

# =========================
# SPLIT FEATURES & TARGET
# =========================
X = df.drop("performance", axis=1)
y = df["performance"]

# =========================
# COLUMN TYPES
# =========================
cat_cols = X.select_dtypes(include="object").columns
num_cols = X.select_dtypes(include=["int64", "float64"]).columns

# =========================
# PREPROCESSING PIPELINE
# =========================
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

# =========================
# MODEL PIPELINE
# =========================
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(class_weight="balanced", random_state=42))
])

# =========================
# HYPERPARAMETER TUNING
# =========================
param_grid = {
    "model__n_estimators": [200, 300],
    "model__max_depth": [10, None],
    "model__min_samples_leaf": [1, 3]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=1
)

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# TRAIN MODEL
# =========================
grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("\n🔥 Best Parameters:", grid.best_params_)

# =========================
# EVALUATION
# =========================
y_pred = best_model.predict(X_test)

print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# SAVE FULL PIPELINE
# =========================
joblib.dump(best_model, "models/model.pkl")

print("✅ Model + Preprocessing Pipeline Saved Successfully!")