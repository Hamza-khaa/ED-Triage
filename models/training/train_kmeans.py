"""
Train K-Means Clustering on ESI dataset.
Run once: python models/training/train_kmeans.py
Saves: models/weights/kmeans_model.pkl, models/weights/kmeans_profiles.json
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from collections import Counter
import joblib
import json

# ─── Load Dataset ────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'esi_dataset.csv')
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'weights')

df = pd.read_csv(DATA_PATH)

FEATURE_COLS = [
    'systolic_bp', 'diastolic_bp', 'heart_rate', 'respiratory_rate',
    'temperature', 'spo2', 'pain_score', 'age',
    'wbc', 'hemoglobin', 'platelet_count', 'creatinine', 'troponin', 'lactate'
]

# Clean
df_clean = df.dropna(subset=['systolic_bp', 'heart_rate', 'spo2', 'esi_level'])
df_clean = df_clean.fillna(df_clean[FEATURE_COLS].median())

X = df_clean[FEATURE_COLS].values
esi_labels = df_clean['esi_level'].values

print(f"Dataset: {len(df_clean)} patients, {len(FEATURE_COLS)} features")

# ─── Normalize ───────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ─── Fit K-Means (K=5) ──────────────────────────────────────────
K = 5
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10, max_iter=300)
kmeans.fit(X_scaled)

cluster_labels = kmeans.labels_
print(f"\nCluster sizes: {Counter(cluster_labels)}")

# ─── Build Cluster Profiles ─────────────────────────────────────
profiles = []
for c in range(K):
    mask = cluster_labels == c
    cluster_data = df_clean[mask]
    cluster_X = X[mask]
    cluster_esi = esi_labels[mask]
    
    # Mean vitals for this cluster
    means = {}
    for i, col in enumerate(FEATURE_COLS):
        means[col] = round(float(np.mean(cluster_X[:, i])), 1)
    
    # ESI distribution
    esi_dist = Counter(cluster_esi.astype(int))
    total = len(cluster_esi)
    esi_pct = {int(k): round(v / total, 2) for k, v in sorted(esi_dist.items())}
    
    # Dominant ESI
    dominant_esi = max(esi_dist, key=esi_dist.get)
    
    # Auto-generate profile name based on dominant characteristics
    hr_mean = means['heart_rate']
    sbp_mean = means['systolic_bp']
    spo2_mean = means['spo2']
    temp_mean = means['temperature']
    lac_mean = means['lactate']
    trop_mean = means['troponin']
    
    # Heuristic naming
    if dominant_esi <= 1.5:
        if trop_mean > 0.5:
            name = "Cardiac Critical"
            desc = "Elevated troponin, tachycardia, hypotension — acute cardiac events"
        elif lac_mean > 3:
            name = "Sepsis / Shock"
            desc = "High lactate, tachycardia, fever — septic shock pattern"
        else:
            name = "Critical Unstable"
            desc = "Severely abnormal vitals requiring immediate resuscitation"
    elif dominant_esi <= 2.5:
        if spo2_mean < 94:
            name = "Respiratory Distress"
            desc = "Low SpO2, elevated respiratory rate — respiratory failure pattern"
        elif hr_mean > 105:
            name = "Cardiovascular Urgent"
            desc = "Tachycardia with moderate hemodynamic compromise"
        else:
            name = "Emergent Mixed"
            desc = "Urgent presentation requiring rapid workup and intervention"
    elif dominant_esi <= 3.5:
        name = "Moderate / Urgent"
        desc = "Mildly abnormal vitals, requires multiple resources"
    elif dominant_esi <= 4.5:
        name = "Low Acuity"
        desc = "Near-normal vitals, single resource needed"
    else:
        name = "Minor / Non-Urgent"
        desc = "Normal vitals, minimal intervention required"
    
    profiles.append({
        'cluster_id': int(c),
        'name': name,
        'description': desc,
        'dominant_esi': int(dominant_esi),
        'size': int(sum(mask)),
        'esi_distribution': esi_pct,
        'mean_vitals': means,
    })
    
    print(f"\n  Cluster {c}: '{name}' (n={sum(mask)}, dominant ESI-{dominant_esi})")
    print(f"    HR={hr_mean:.0f}, SBP={sbp_mean:.0f}, SpO2={spo2_mean:.1f}, Temp={temp_mean:.1f}")
    print(f"    ESI dist: {esi_pct}")

# ─── Compute Outlier Threshold ───────────────────────────────────
# Distance from each point to its cluster centroid
distances = np.min(kmeans.transform(X_scaled), axis=1)
outlier_threshold = float(np.mean(distances) + 2 * np.std(distances))
print(f"\nOutlier threshold: {outlier_threshold:.2f} (mean + 2σ)")

# ─── Save ────────────────────────────────────────────────────────
os.makedirs(WEIGHTS_DIR, exist_ok=True)

joblib.dump({
    'kmeans': kmeans,
    'scaler': scaler,
    'feature_cols': FEATURE_COLS,
    'outlier_threshold': outlier_threshold,
}, os.path.join(WEIGHTS_DIR, 'kmeans_model.pkl'))

with open(os.path.join(WEIGHTS_DIR, 'kmeans_profiles.json'), 'w') as f:
    json.dump(profiles, f, indent=2)

print(f"\n✓ Saved: models/weights/kmeans_model.pkl")
print(f"✓ Saved: models/weights/kmeans_profiles.json")
print(f"  K={K}, features={len(FEATURE_COLS)}, outlier_threshold={outlier_threshold:.2f}")
