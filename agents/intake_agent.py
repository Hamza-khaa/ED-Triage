import re
from rapidfuzz import fuzz, process
import json

ICD10_LOOKUP = {
    'chest pain': {'code': 'R07.9', 'name': 'Chest pain, unspecified', 'severity': 3},
    'shortness of breath': {'code': 'R06.0', 'name': 'Dyspnea', 'severity': 3},
    'difficulty breathing': {'code': 'R06.0', 'name': 'Dyspnea', 'severity': 3},
    'abdominal pain': {'code': 'R10.9', 'name': 'Abdominal pain', 'severity': 2},
    'headache': {'code': 'R51', 'name': 'Headache', 'severity': 1},
    'fever': {'code': 'R50.9', 'name': 'Fever', 'severity': 2},
    'cough': {'code': 'R05', 'name': 'Cough', 'severity': 1},
    'nausea': {'code': 'R11.0', 'name': 'Nausea', 'severity': 1},
    'vomiting': {'code': 'R11.1', 'name': 'Vomiting', 'severity': 2},
    'dizziness': {'code': 'R42', 'name': 'Dizziness', 'severity': 1},
    'back pain': {'code': 'M54.9', 'name': 'Back pain', 'severity': 1},
    'fracture': {'code': 'T14.8', 'name': 'Fracture', 'severity': 2},
    'laceration': {'code': 'T14.1', 'name': 'Laceration', 'severity': 2},
    'seizure': {'code': 'R56.9', 'name': 'Seizure', 'severity': 3},
    'syncope': {'code': 'R55', 'name': 'Syncope', 'severity': 2},
    'palpitations': {'code': 'R00.2', 'name': 'Palpitations', 'severity': 2},
    'allergic reaction': {'code': 'T78.4', 'name': 'Allergic reaction', 'severity': 3},
    'rash': {'code': 'R21', 'name': 'Rash', 'severity': 1},
    'swelling': {'code': 'R60.9', 'name': 'Edema', 'severity': 1},
    'bleeding': {'code': 'R58', 'name': 'Hemorrhage', 'severity': 3},
    'pneumonia': {'code': 'J18.9', 'name': 'Pneumonia', 'severity': 2},
    'asthma': {'code': 'J45.9', 'name': 'Asthma', 'severity': 2},
    'diabetes': {'code': 'E11.9', 'name': 'Diabetes mellitus', 'severity': 1},
    'hypertension': {'code': 'I10', 'name': 'Hypertension', 'severity': 1},
    'stroke': {'code': 'I64', 'name': 'Stroke', 'severity': 4},
    'cardiac arrest': {'code': 'I46.9', 'name': 'Cardiac arrest', 'severity': 4},
    'overdose': {'code': 'T50.9', 'name': 'Drug overdose', 'severity': 3},
    'suicidal': {'code': 'R45.851', 'name': 'Suicidal ideation', 'severity': 3},
    'altered mental status': {'code': 'R41.82', 'name': 'Altered mental status', 'severity': 3},
    'unconscious': {'code': 'R40.2', 'name': 'Unconsciousness', 'severity': 4},
}

RED_FLAG_PATTERNS = [
    r'crushing chest pain',
    r'unresponsive|unconscious',
    r'cardiac arrest',
    r'severe bleeding|hemorrhag',
    r'anaphyla',
    r'stroke|facial droop|slurred speech',
    r'seizure.*first time',
    r'suicide|self.harm',
    r'overdose',
    r'not breathing|apnea',
]


class IntakeAgent:
    def __init__(self):
        self.icd_lookup = ICD10_LOOKUP
        self.red_flag_patterns = [re.compile(p, re.IGNORECASE) for p in RED_FLAG_PATTERNS]

    def process(self, state: dict) -> dict:
        symptoms_text = state.get("symptoms_text", "") or ""
        chief_complaint = state.get("chief_complaint", "") or ""
        vitals = state.get("vitals", {})
        combined_text = f"{chief_complaint} {symptoms_text}".lower()

        icd_codes = self._match_icd_codes(combined_text)
        text_red_flags = self._check_text_red_flags(combined_text)
        vital_red_flags = self._check_vital_red_flags(vitals)
        all_red_flags = text_red_flags + vital_red_flags

        if all_red_flags:
            urgency_flag = "P1"
        elif any(icd.get("severity", 0) >= 3 for icd in icd_codes):
            urgency_flag = "P2"
        else:
            urgency_flag = "P3"

        vitals_validated = self._validate_vitals(vitals)

        return {
            "icd_codes": icd_codes,
            "urgency_flag": urgency_flag,
            "red_flags": all_red_flags,
            "vitals_validated": vitals_validated,
            "agents_completed": state.get("agents_completed", []) + ["intake"]
        }

    def _match_icd_codes(self, text: str) -> list:
        matched = []
        for term, info in self.icd_lookup.items():
            if term in text:
                matched.append({
                    "code": info["code"],
                    "name": info["name"],
                    "severity": info["severity"],
                    "confidence": 1.0,
                    "matched_term": term
                })
            else:
                words = text.split()
                for i in range(len(words)):
                    chunk = " ".join(words[i:i+3])
                    score = fuzz.partial_ratio(term, chunk)
                    if score > 85:
                        matched.append({
                            "code": info["code"],
                            "name": info["name"],
                            "severity": info["severity"],
                            "confidence": score / 100.0,
                            "matched_term": term
                        })
                        break

        seen_codes = set()
        unique = []
        for m in matched:
            if m["code"] not in seen_codes:
                seen_codes.add(m["code"])
                unique.append(m)
        return sorted(unique, key=lambda x: x["severity"], reverse=True)

    def _check_text_red_flags(self, text: str) -> list:
        flags = []
        for pattern in self.red_flag_patterns:
            if pattern.search(text):
                flags.append(f"TEXT: {pattern.pattern}")
        return flags

    def _check_vital_red_flags(self, vitals: dict) -> list:
        flags = []
        if not vitals:
            return flags
        spo2 = vitals.get("spo2")
        if spo2 and spo2 < 88:
            flags.append(f"VITAL: SpO2={spo2}% critical")
        hr = vitals.get("heart_rate")
        if hr and (hr > 180 or hr < 35):
            flags.append(f"VITAL: HR={hr} critical")
        sbp = vitals.get("systolic_bp")
        if sbp and (sbp > 200 or sbp < 70):
            flags.append(f"VITAL: SBP={sbp} critical")
        temp = vitals.get("temperature")
        if temp and (temp > 40.5 or temp < 32):
            flags.append(f"VITAL: Temp={temp} critical")
        rr = vitals.get("respiratory_rate")
        if rr and (rr > 35 or rr < 8):
            flags.append(f"VITAL: RR={rr} critical")
        return flags

    def _validate_vitals(self, vitals: dict) -> bool:
        if not vitals:
            return False
        ranges = {
            "heart_rate": (30, 250),
            "systolic_bp": (50, 260),
            "diastolic_bp": (20, 180),
            "spo2": (50, 100),
            "temperature": (30, 45),
            "respiratory_rate": (4, 60),
        }
        for key, (low, high) in ranges.items():
            val = vitals.get(key)
            if val is not None and (val < low or val > high):
                return False
        return True
