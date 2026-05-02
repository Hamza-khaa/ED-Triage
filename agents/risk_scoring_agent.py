import numpy as np
import xgboost as xgb
import joblib
import json
import os

ESI_COLORS = {1: 'red', 2: 'orange', 3: 'yellow', 4: 'green', 5: 'blue'}
ESI_LABELS = {1: 'Resuscitation', 2: 'Emergent', 3: 'Urgent', 4: 'Less Urgent', 5: 'Non-Urgent'}

class RiskScoringAgent:
    def __init__(self, model_path='models/weights/risk_scoring_xgboost.json',
                 features_path='models/weights/risk_features.pkl'):
        self.model = xgb.XGBClassifier()
        self.model.load_model(model_path)
        self.feature_names = joblib.load(features_path)
        with open('models/weights/risk_model_metadata.json') as f:
            self.metadata = json.load(f)

    def process(self, state: dict) -> dict:
        vitals = state.get('vitals', {})
        labs = state.get('labs', {})
        age = state.get('patient_age', 50)
        gender = state.get('patient_gender', 'M')

        features = self._build_features(vitals, labs, age, gender)
        X = np.array([features])
        
        proba = self.model.predict_proba(X)[0]
        predicted_class = int(np.argmax(proba))
        esi_level = predicted_class + 1
        confidence = float(proba[predicted_class])

        # Context-aware adjustment using Intake Agent's output
        esi_level, confidence = self._apply_context_adjustment(
            esi_level, confidence, state
        )

        importances = self._get_top_features(vitals, labs, age)

        return {
            'esi_level': esi_level,
            'risk_confidence': confidence,
            'risk_color': ESI_COLORS[esi_level],
            'risk_explanation': f"ESI-{esi_level} ({ESI_LABELS[esi_level]}): {confidence*100:.1f}% confidence",
            'feature_importances': importances,
            'agents_completed': state.get('agents_completed', []) + ['risk_scoring']
        }

    def _apply_context_adjustment(self, esi_level, confidence, state):
        """
        Adjusts XGBoost prediction using clinical context from Intake Agent.
        Prevents overtriage (minor injury getting ESI-3) and undertriage.
        """
        urgency = state.get('urgency_flag', 'P3')
        red_flags = state.get('red_flags', [])
        icd_codes = state.get('icd_codes', [])
        vitals = state.get('vitals', {})
        imaging = state.get('imaging_results')

        max_icd_severity = max((icd.get('severity', 0) for icd in icd_codes), default=0)
        num_red_flags = len(red_flags)
        vitals_normal = self._vitals_are_normal(vitals)

        # RULE 1: Low-acuity patient being overtriaged
        if urgency == 'P3' and vitals_normal and max_icd_severity <= 1 and esi_level <= 3:
            esi_level = max(esi_level + 1, 4)
            confidence = confidence * 0.7

        # RULE 2: Critical patient being undertriaged
        # If P1 + red flags but vitals are normal → ESI-2 (Emergent), not ESI-1
        # ESI-1 reserved for actively unstable patients (abnormal vitals)
        if urgency == 'P1' and num_red_flags > 0 and esi_level >= 2:
            if vitals_normal:
                esi_level = 2  # High acuity complaint + stable vitals = Emergent
            else:
                esi_level = 1  # High acuity + unstable vitals = Resuscitation
            confidence = confidence * 0.85

        # RULE 3: Imaging found severe pathology -> at minimum ESI-3
        if imaging and imaging.get('overall_severity', 0) >= 3 and esi_level >= 4:
            esi_level = 3
            confidence = confidence * 0.85

        # RULE 4: P2 with high-severity ICD codes, model too relaxed
        if urgency == 'P2' and max_icd_severity >= 3 and esi_level >= 4:
            esi_level = 3
            confidence = confidence * 0.8

        return esi_level, confidence

    def _vitals_are_normal(self, vitals):
        """Check if all vitals are within non-concerning ranges."""
        if not vitals:
            return True
        hr = vitals.get('heart_rate', 80)
        sbp = vitals.get('systolic_bp', 120)
        spo2 = vitals.get('spo2', 98)
        rr = vitals.get('respiratory_rate', 16)
        temp = vitals.get('temperature', 37.0)

        return (60 <= hr <= 100 and
                90 <= sbp <= 160 and
                spo2 >= 95 and
                12 <= rr <= 20 and
                36.5 <= temp <= 37.5)

    def _build_features(self, vitals, labs, age, gender):
        sbp = vitals.get('systolic_bp', 120)
        dbp = vitals.get('diastolic_bp', 80)
        hr = vitals.get('heart_rate', 80)
        rr = vitals.get('respiratory_rate', 16)
        temp = vitals.get('temperature', 37.0)
        spo2 = vitals.get('spo2', 98)
        pain = vitals.get('pain_score', 5)
        
        wbc = labs.get('wbc', 8.0)
        hgb = labs.get('hemoglobin', 13.5)
        plt = labs.get('platelet_count', 250)
        na = labs.get('sodium', 140)
        k = labs.get('potassium', 4.0)
        cr = labs.get('creatinine', 1.0)
        glu = labs.get('glucose', 100)
        trop = labs.get('troponin', 0.01)
        bnp_val = labs.get('bnp', 50)
        lac = labs.get('lactate', 1.0)
        inr = labs.get('inr', 1.0)

        sex_encoded = 1 if gender == 'M' else 0
        shock_index = hr / sbp if sbp > 0 else 1.0
        pulse_pressure = sbp - dbp
        map_val = dbp + (pulse_pressure / 3)

        return [sbp, dbp, hr, rr, temp, spo2, pain,
                wbc, hgb, plt, na, k, cr, glu, trop, bnp_val, lac, inr,
                age, sex_encoded, shock_index, pulse_pressure, map_val]

    def _get_top_features(self, vitals, labs, age):
        model_importances = self.model.feature_importances_
        feat_pairs = list(zip(self.feature_names, model_importances))
        feat_pairs.sort(key=lambda x: x[1], reverse=True)
        return [{'feature': name, 'importance': float(imp)} for name, imp in feat_pairs[:8]]
