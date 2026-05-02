"""
train_xgboost_risk.py — Trains XGBoost ESI classifier
Produces:
  - models/weights/risk_scoring_xgboost.json
  - models/weights/risk_features.pkl
  - models/weights/risk_model_metadata.json
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import xgboost as xgb
import joblib
import json
import os

# ─── Load Dataset ─────────────────────────────────────────────────────────────
df = pd.read_csv('data/esi_dataset.csv')
print(f"Loaded {len(df)} rows")

# ─── Feature Engineering ──────────────────────────────────────────────────────
# Raw features from dataset
raw_features = [
    'systolic_bp', 'diastolic_bp', 'heart_rate', 'respiratory_rate',
    'temperature', 'spo2', 'pain_score',
    'wbc', 'hemoglobin', 'platelet_count', 'sodium', 'potassium',
    'creatinine', 'glucose', 'troponin', 'bnp', 'lactate', 'inr'
]

# Drop rows missing critical vitals
df = df.dropna(subset=['systolic_bp', 'heart_rate', 'spo2', 'esi_level'])

# Fill remaining NaN with median
for col in raw_features:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

# Encode sex
df['sex_encoded'] = (df['sex'] == 'M').astype(int)

# Derived features
df['shock_index'] = df['heart_rate'] / df['systolic_bp'].replace(0, 1)
df['pulse_pressure'] = df['systolic_bp'] - df['diastolic_bp']
df['map'] = df['diastolic_bp'] + (df['pulse_pressure'] / 3)

# Final feature list (23 features)
feature_names = raw_features + ['age', 'sex_encoded', 'shock_index', 'pulse_pressure', 'map']

X = df[feature_names].values
y = df['esi_level'].values - 1  # Convert ESI 1-5 → classes 0-4

print(f"Features: {len(feature_names)}")
print(f"Samples after cleaning: {len(X)}")
print(f"Class distribution: {np.bincount(y)}")

# ─── Train/Test Split ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# ─── Train XGBoost ───────────────────────────────────────────────────────────
model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='multi:softprob',
    num_class=5,
    eval_metric='mlogloss',
    random_state=42,
    use_label_encoder=False,
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=50
)

# ─── Evaluate ─────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"\nAccuracy: {accuracy:.4f}")
print(f"F1 (weighted): {f1:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['ESI-1','ESI-2','ESI-3','ESI-4','ESI-5']))

# ─── Save Outputs ─────────────────────────────────────────────────────────────
os.makedirs('models/weights', exist_ok=True)

# 1. Save model
model.save_model('models/weights/risk_scoring_xgboost.json')
print("✓ Saved model → models/weights/risk_scoring_xgboost.json")

# 2. Save feature names (for explainability)
joblib.dump(feature_names, 'models/weights/risk_features.pkl')
print("✓ Saved features → models/weights/risk_features.pkl")

# 3. Save metadata
metadata = {
    "accuracy": accuracy,
    "f1_weighted": f1,
    "features": feature_names,
    "num_classes": 5,
    "class_mapping": {"0": "ESI-1", "1": "ESI-2", "2": "ESI-3", "3": "ESI-4", "4": "ESI-5"},
    "training_samples": len(X_train),
    "test_samples": len(X_test),
    "note": "Trained on vitals + labs + demographics only. No text features (avoids label leakage)."
}
with open('models/weights/risk_model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)
print("✓ Saved metadata → models/weights/risk_model_metadata.json")

print("\nDone. Model ready for inference.")