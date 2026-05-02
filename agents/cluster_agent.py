"""
K-Means Cluster Agent — Assigns incoming patients to a learned cluster profile.
Uses the pre-trained model from models/weights/kmeans_model.pkl.
"""

import numpy as np
import joblib
import json
import os


class ClusterAgent:
    """Assigns a patient to one of K clusters and detects outliers."""

    def __init__(self):
        weights_dir = os.path.join(os.path.dirname(__file__), '..', 'models', 'weights')
        model_path = os.path.join(weights_dir, 'kmeans_model.pkl')
        profiles_path = os.path.join(weights_dir, 'kmeans_profiles.json')

        bundle = joblib.load(model_path)
        self.kmeans = bundle['kmeans']
        self.scaler = bundle['scaler']
        self.feature_cols = bundle['feature_cols']
        self.outlier_threshold = bundle['outlier_threshold']

        with open(profiles_path, 'r') as f:
            self.profiles = json.load(f)

    def process(self, state: dict) -> dict:
        vitals = state.get('vitals', {})
        labs = state.get('labs', {})
        age = state.get('patient_age', 50)

        query = self._build_query(vitals, labs, age)
        query_scaled = self.scaler.transform([query])

        # Predict cluster
        cluster_id = int(self.kmeans.predict(query_scaled)[0])

        # Distance to assigned centroid
        distances_all = self.kmeans.transform(query_scaled)[0]
        distance_to_centroid = float(distances_all[cluster_id])
        is_outlier = distance_to_centroid > self.outlier_threshold

        # Get profile
        profile = self.profiles[cluster_id]

        # Generate clinical narrative
        clinical_insight = self._generate_insight(query, profile, is_outlier)

        cluster_result = {
            'cluster_id': cluster_id,
            'cluster_name': profile['name'],
            'cluster_description': profile['description'],
            'clinical_insight': clinical_insight,
            'dominant_esi': profile['dominant_esi'],
            'cluster_size': profile['size'],
            'esi_distribution': profile['esi_distribution'],
            'distance_to_centroid': round(distance_to_centroid, 2),
            'outlier_threshold': round(self.outlier_threshold, 2),
            'is_outlier': is_outlier,
        }

        return {
            'cluster': cluster_result,
            'agents_completed': state.get('agents_completed', []) + ['cluster']
        }

    def _generate_insight(self, query, profile, is_outlier):
        """Generate clinical narrative explaining why patient matches this cluster."""
        means = profile['mean_vitals']
        name = profile['name']
        labels = [
            ('SBP', 'systolic_bp'), ('DBP', 'diastolic_bp'),
            ('HR', 'heart_rate'), ('RR', 'respiratory_rate'),
            ('Temp', 'temperature'), ('SpO2', 'spo2'),
            ('Pain', 'pain_score'), ('Age', 'age'),
            ('WBC', 'wbc'), ('Hgb', 'hemoglobin'),
            ('Plt', 'platelet_count'), ('Cr', 'creatinine'),
            ('Troponin', 'troponin'), ('Lactate', 'lactate'),
        ]
        matching_traits = []
        for i, (short, key) in enumerate(labels):
            patient_val = query[i]
            cluster_mean = means.get(key, patient_val)
            if cluster_mean == 0:
                continue
            diff_pct = abs(patient_val - cluster_mean) / max(abs(cluster_mean), 1) * 100
            if diff_pct <= 25:
                if key == 'heart_rate' and cluster_mean > 100:
                    matching_traits.append(f'high HR ({patient_val:.0f} bpm)')
                elif key == 'systolic_bp' and cluster_mean > 140:
                    matching_traits.append(f'elevated BP ({patient_val:.0f} mmHg)')
                elif key == 'systolic_bp' and cluster_mean < 100:
                    matching_traits.append(f'low BP ({patient_val:.0f} mmHg)')
                elif key == 'temperature' and cluster_mean > 37.8:
                    matching_traits.append(f'fever ({patient_val:.1f}\u00b0C)')
                elif key == 'spo2' and cluster_mean < 95:
                    matching_traits.append(f'low SpO2 ({patient_val:.0f}%)')
                elif key == 'respiratory_rate' and cluster_mean > 20:
                    matching_traits.append(f'tachypnea (RR {patient_val:.0f})')
                elif key == 'wbc' and cluster_mean > 11:
                    matching_traits.append(f'elevated WBC ({patient_val:.1f})')
                elif key == 'lactate' and cluster_mean > 2.0:
                    matching_traits.append(f'high lactate ({patient_val:.1f})')
                elif key == 'troponin' and cluster_mean > 0.04:
                    matching_traits.append(f'elevated troponin ({patient_val:.2f})')
                elif key == 'creatinine' and cluster_mean > 1.3:
                    matching_traits.append(f'elevated creatinine ({patient_val:.1f})')
                elif key == 'pain_score' and cluster_mean >= 7:
                    matching_traits.append(f'severe pain ({patient_val:.0f}/10)')
        if matching_traits:
            traits_str = ', '.join(matching_traits[:4])
            insight = f"This patient's vitals/labs match the {name} cluster (Cluster {profile['cluster_id']}). Typical pattern: {traits_str}."
        else:
            insight = f"Patient assigned to {name} cluster based on overall feature similarity."
        if is_outlier:
            insight += " \u26a0 Patient is an OUTLIER \u2014 more extreme than typical cluster members."
        return insight

    def _build_query(self, vitals, labs, age):
        return [
            vitals.get('systolic_bp', 120),
            vitals.get('diastolic_bp', 80),
            vitals.get('heart_rate', 80),
            vitals.get('respiratory_rate', 16),
            vitals.get('temperature', 37.0),
            vitals.get('spo2', 98),
            vitals.get('pain_score', 5),
            age,
            labs.get('wbc', 8.0),
            labs.get('hemoglobin', 13.5),
            labs.get('platelet_count', 250),
            labs.get('creatinine', 1.0),
            labs.get('troponin', 0.01),
            labs.get('lactate', 1.0),
        ]
