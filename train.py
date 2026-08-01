# =========================
# Fertilizer Recommendation Model
# =========================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import joblib

# =========================
# 1. Load Dataset
# =========================
df = pd.read_csv("fertilizer_recommendation_dataset.csv")

print("Dataset Preview:")
print(df.head())

# =========================
# 2. Preprocessing
# =========================

# Encode categorical column (Crop)
le_crop = LabelEncoder()
df['Crop'] = le_crop.fit_transform(df['Crop'])

# Encode target label
le_fert = LabelEncoder()
df['Fertilizer'] = le_fert.fit_transform(df['Fertilizer'])

# Split features and target
X = df.drop("Fertilizer", axis=1)
y = df["Fertilizer"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# 3. Model Training
# =========================

model = RandomForestClassifier(random_state=42)

# Hyperparameter tuning
param_grid = {
    'n_estimators': [100, 150],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5]
}

grid_search = GridSearchCV(
    model,
    param_grid,
    cv=3,
    n_jobs=-1,
    verbose=2
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

print("\nBest Parameters:", grid_search.best_params_)

# =========================
# 4. Evaluation
# =========================

y_pred = best_model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# =========================
# 5. Save Model
# =========================

joblib.dump(best_model, "fertilizer_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le_crop, "crop_encoder.pkl")
joblib.dump(le_fert, "fertilizer_encoder.pkl")

print("\nModel and preprocessors saved successfully!")