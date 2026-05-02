import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import joblib
import os

class SimilarPatientAgent:
    """KNN-based agent that finds similar historical patients for evidence-based triage."""
    
    def __init__(self, dataset_path='data/esi_dataset.csv', k=5):
        self.k = k
        self.feature_cols = [
            'systolic_bp', 'diastolic_bp', 'heart_rate', 'respiratory_rate',
            'temperature', 'spo2', 'pain_score', 'age',
            'wbc', 'hemoglobin', 'platelet_count', 'creatinine', 'troponin', 'lactate'
        ]
        self._build_index(dataset_path)

    def _build_index(self, dataset_path):
        df = pd.read_csv(dataset_path)
        
        # Keep only rows with sufficient vital data
        df_clean = df.dropna(subset=['systolic_bp', 'heart_rate', 'spo2', 'esi_level'])
        df_clean = df_clean.fillna(df_clean[self.feature_cols].median())
        
        self.reference_data = df_clean[self.feature_cols].values
        self.reference_esi = df_clean['esi_level'].values
        self.reference_complaints = df_clean['chief_complaint'].values
        self.reference_ids = df_clean['encounter_id'].values
        
        # Standardize features for distance computation
        self.scaler = StandardScaler()
        self.scaled_data = self.scaler.fit_transform(self.reference_data)
        
        # Build KNN index
        self.knn = NearestNeighbors(n_neighbors=self.k, metric='euclidean', algorithm='ball_tree')
        self.knn.fit(self.scaled_data)

    def process(self, state: dict) -> dict:
        vitals = state.get('vitals', {})
        labs = state.get('labs', {})
        age = state.get('patient_age', 50)

        query = self._build_query(vitals, labs, age)
        query_scaled = self.scaler.transform([query])
        
        distances, indices = self.knn.kneighbors(query_scaled)
        
        similar_patients = []
        esi_votes = []
        
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            similarity = 1.0 / (1.0 + dist)
            esi = int(self.reference_esi[idx])
            esi_votes.append(esi)
            similar_patients.append({
                'rank': i + 1,
                'encounter_id': str(self.reference_ids[idx]),
                'esi_level': esi,
                'distance': float(dist),
                'similarity': float(similarity),
                'chief_complaint': str(self.reference_complaints[idx])
            })

        # Majority vote for evidence summary
        from collections import Counter
        vote_counts = Counter(esi_votes)
        majority_esi = vote_counts.most_common(1)[0][0]
        agreement = vote_counts.most_common(1)[0][1] / self.k

        evidence_summary = (
            f"KNN ({self.k} neighbors): {vote_counts.most_common(1)[0][1]}/{self.k} "
            f"similar patients were ESI-{majority_esi}. "
            f"Agreement: {agreement*100:.0f}%"
        )

        return {
            'similar_patients': similar_patients,
            'evidence_summary': evidence_summary,
            'knn_confidence': float(agreement),
            'agents_completed': state.get('agents_completed', []) + ['similar_patient']
        }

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
