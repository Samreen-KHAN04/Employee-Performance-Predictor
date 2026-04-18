import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# =========================
# STEP 1: CREATE DATASET
# =========================
np.random.seed(42)

n = 500

df = pd.DataFrame({
    'age': np.random.randint(22, 50, n),
    'experience': np.random.randint(1, 20, n),
    'salary': np.random.randint(20000, 150000, n),
    'training_hours': np.random.randint(5, 100, n),
    'projects': np.random.randint(1, 10, n),
    'attendance': np.random.uniform(0.7, 1.0, n)
})

# Create target
df['performance'] = np.where(
    (df['experience'] > 10) & (df['training_hours'] > 50), 'High',
    np.where(df['experience'] > 5, 'Medium', 'Low')
)

# Save dataset
df.to_csv("data.csv", index=False)

print("Dataset Created!")

# =========================
# STEP 2: LOAD DATA
# =========================
df = pd.read_csv("data.csv")

# =========================
# STEP 3: EDA
# =========================
sns.countplot(x='performance', data=df)
plt.title("Performance Distribution")
plt.show()

# =========================
# STEP 4: SPLIT
# =========================
X = df.drop("performance", axis=1)
y = df["performance"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# STEP 5: MODEL
# =========================
model = RandomForestClassifier()
model.fit(X_train, y_train)

# =========================
# STEP 6: EVALUATION
# =========================
y_pred = model.predict(X_test)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# =========================
# STEP 7: SAVE MODEL
# =========================
joblib.dump(model, "model.pkl")

print("Model Saved!")

# =========================
# STEP 8: PREDICTION
# =========================
sample = X_test.iloc[0:1]
prediction = model.predict(sample)

print("\nSample Prediction:", prediction)