from datetime import datetime
import json

class AuditAgent:
    """Cross-validates outputs from all agents, detects conflicts, flags for human review."""
    
    def process(self, state: dict) -> dict:
        conflicts = []
        requires_human = False
        
        esi_level = state.get('esi_level')
        urgency_flag = state.get('urgency_flag')
        knn_confidence = state.get('knn_confidence', 0)
        risk_confidence = state.get('risk_confidence', 0)
        similar_patients = state.get('similar_patients', [])
        red_flags = state.get('red_flags', [])
        referral = state.get('referral', {})
        
        # CHECK 1: ESI vs Urgency flag mismatch
        if esi_level and urgency_flag:
            if esi_level <= 2 and urgency_flag == 'P3':
                conflicts.append({
                    'type': 'ESI_URGENCY_MISMATCH',
                    'detail': f'ESI-{esi_level} (critical) but Intake flagged P3 (low)',
                    'severity': 'HIGH'
                })
                requires_human = True
            elif esi_level >= 4 and urgency_flag == 'P1':
                conflicts.append({
                    'type': 'ESI_URGENCY_MISMATCH',
                    'detail': f'ESI-{esi_level} (low) but Intake flagged P1 (critical)',
                    'severity': 'MEDIUM'
                })
        
        # CHECK 2: KNN disagrees with Risk model
        if similar_patients and esi_level:
            knn_esis = [p['esi_level'] for p in similar_patients]
            knn_majority = max(set(knn_esis), key=knn_esis.count)
            knn_agreement = knn_esis.count(knn_majority) / len(knn_esis)
            if abs(knn_majority - esi_level) >= 2:
                conflicts.append({
                    'type': 'KNN_RISK_DISAGREEMENT',
                    'detail': f'KNN suggests ESI-{knn_majority} ({knn_agreement*100:.0f}% agreement), Risk model says ESI-{esi_level}',
                    'severity': 'HIGH'
                })
                requires_human = True
            elif abs(knn_majority - esi_level) == 1 and knn_agreement >= 0.8:
                conflicts.append({
                    'type': 'KNN_RISK_DISAGREEMENT',
                    'detail': f'KNN suggests ESI-{knn_majority} ({knn_agreement*100:.0f}% agreement), Risk model says ESI-{esi_level}',
                    'severity': 'MEDIUM'
                })
        
        # CHECK 3: Low confidence from any model
        if risk_confidence > 0 and risk_confidence < 0.5:
            conflicts.append({
                'type': 'LOW_CONFIDENCE',
                'detail': f'Risk model confidence only {risk_confidence*100:.0f}%',
                'severity': 'MEDIUM'
            })
            requires_human = True
        
        if knn_confidence > 0 and knn_confidence < 0.4:
            conflicts.append({
                'type': 'LOW_KNN_AGREEMENT',
                'detail': f'KNN neighbor agreement only {knn_confidence*100:.0f}%',
                'severity': 'LOW'
            })
        
        # CHECK 4: Red flags present but ESI not critical
        if red_flags and esi_level and esi_level >= 3:
            conflicts.append({
                'type': 'RED_FLAG_ESI_MISMATCH',
                'detail': f'{len(red_flags)} red flags but ESI-{esi_level} (not critical)',
                'severity': 'HIGH'
            })
            requires_human = True
        
        # CHECK 5: Referral destination mismatch
        if referral and esi_level:
            dest = referral.get('destination', '')
            dist = referral.get('distance_km', 0)
            if esi_level <= 2 and ('Clinic' in dest or dist == 0):
                conflicts.append({
                    'type': 'REFERRAL_SEVERITY_MISMATCH',
                    'detail': f'ESI-{esi_level} kept at clinic (should be referred to hospital with ICU/specialty)',
                    'severity': 'HIGH'
                })
                requires_human = True
        
        # Build audit log
        audit_log = {
            'timestamp': datetime.now().isoformat(),
            'agents_run': state.get('agents_completed', []),
            'conflicts_found': len(conflicts),
            'requires_human_review': requires_human,
            'final_esi': esi_level,
            'final_urgency': urgency_flag,
            'confidence_risk': risk_confidence,
            'confidence_knn': knn_confidence,
        }
        
        return {
            'conflicts': conflicts,
            'requires_human_review': requires_human,
            'audit_log': audit_log,
            'agents_completed': state.get('agents_completed', []) + ['audit']
        }
