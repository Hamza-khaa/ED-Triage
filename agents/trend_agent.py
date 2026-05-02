"""
Trend Monitoring Agent (Agent #9) - The Vigilant Eye
Continuous patient monitoring using Linear Regression for vital trend analysis.
Detects silent deterioration and predicts future vital values.
"""

import numpy as np
import sqlite3
import os
import time
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression


DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'monitoring.db')


class TrendAgent:
    """Predictive trend monitoring agent using Linear Regression."""

    def __init__(self):
        self._init_db()

    def _init_db(self):
        """Initialize SQLite database with required tables."""
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()

        c.execute('''CREATE TABLE IF NOT EXISTS patients (
            patient_id TEXT PRIMARY KEY,
            name TEXT,
            age INTEGER,
            gender TEXT,
            chief_complaint TEXT,
            initial_esi INTEGER,
            current_esi INTEGER,
            admission_dept TEXT,
            admitted_at TEXT,
            status TEXT DEFAULT 'monitoring'
        )''')

        c.execute('''CREATE TABLE IF NOT EXISTS readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            timestamp TEXT,
            heart_rate REAL,
            systolic_bp REAL,
            diastolic_bp REAL,
            respiratory_rate REAL,
            spo2 REAL,
            temperature REAL,
            pain_score REAL,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
        )''')

        c.execute('''CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            timestamp TEXT,
            level TEXT,
            message TEXT,
            acknowledged INTEGER DEFAULT 0,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
        )''')

        conn.commit()
        conn.close()

    # ─── Patient Management ──────────────────────────────────────────────────

    def admit_patient(self, patient_id, name, age, gender, chief_complaint, esi, dept):
        """Register a new patient for monitoring after triage."""
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''INSERT OR REPLACE INTO patients 
                     (patient_id, name, age, gender, chief_complaint, initial_esi, current_esi, admission_dept, admitted_at, status)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                  (patient_id, name, age, gender, chief_complaint, esi, esi, dept, 
                   datetime.now().isoformat(), 'monitoring'))
        conn.commit()
        conn.close()

    def get_patients(self, status='monitoring'):
        """Get all patients currently being monitored."""
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute('SELECT * FROM patients WHERE status = ? ORDER BY admitted_at DESC', (status,))
        patients = [dict(row) for row in c.fetchall()]
        conn.close()
        return patients

    def get_patient(self, patient_id):
        """Get a single patient by ID."""
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute('SELECT * FROM patients WHERE patient_id = ?', (patient_id,))
        row = c.fetchone()
        conn.close()
        return dict(row) if row else None

    def discharge_patient(self, patient_id):
        """Mark patient as discharged (stop monitoring)."""
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('UPDATE patients SET status = ? WHERE patient_id = ?', ('discharged', patient_id))
        conn.commit()
        conn.close()

    # ─── Vital Readings ──────────────────────────────────────────────────────

    def add_reading(self, patient_id, vitals):
        """Store a new timestamped vital reading."""
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''INSERT INTO readings 
                     (patient_id, timestamp, heart_rate, systolic_bp, diastolic_bp,
                      respiratory_rate, spo2, temperature, pain_score)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                  (patient_id, datetime.now().isoformat(),
                   vitals.get('heart_rate', 80),
                   vitals.get('systolic_bp', 120),
                   vitals.get('diastolic_bp', 80),
                   vitals.get('respiratory_rate', 16),
                   vitals.get('spo2', 98),
                   vitals.get('temperature', 37.0),
                   vitals.get('pain_score', 5)))
        conn.commit()
        conn.close()

    def get_readings(self, patient_id, limit=20):
        """Get all readings for a patient, ordered by time."""
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute('''SELECT * FROM readings WHERE patient_id = ? 
                     ORDER BY timestamp ASC LIMIT ?''', (patient_id, limit))
        readings = [dict(row) for row in c.fetchall()]
        conn.close()
        return readings

    def get_reading_count(self, patient_id):
        """Get count of readings for a patient."""
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT COUNT(*) FROM readings WHERE patient_id = ?', (patient_id,))
        count = c.fetchone()[0]
        conn.close()
        return count

    # ─── Analysis Engine (Linear Regression) ─────────────────────────────────

    def analyze(self, patient_id):
        """
        Run Linear Regression trend analysis on patient's vitals.
        Returns slopes, predictions, shock index, and alert levels.
        """
        readings = self.get_readings(patient_id)
        n = len(readings)

        if n < 3:
            return {
                'status': 'collecting',
                'message': f'Need at least 3 readings for analysis. Currently have {n}.',
                'readings_count': n,
                'alert_level': 'NONE',
            }

        # Extract time-series arrays
        hr_values = np.array([r['heart_rate'] for r in readings])
        sbp_values = np.array([r['systolic_bp'] for r in readings])
        dbp_values = np.array([r['diastolic_bp'] for r in readings])
        spo2_values = np.array([r['spo2'] for r in readings])
        rr_values = np.array([r['respiratory_rate'] for r in readings])
        temp_values = np.array([r['temperature'] for r in readings])

        # Time points (assume ~30 min intervals)
        X_time = np.arange(n).reshape(-1, 1)

        # Run Linear Regression on each vital
        hr_analysis = self._fit_trend(X_time, hr_values, n)
        sbp_analysis = self._fit_trend(X_time, sbp_values, n)
        dbp_analysis = self._fit_trend(X_time, dbp_values, n)
        spo2_analysis = self._fit_trend(X_time, spo2_values, n)
        rr_analysis = self._fit_trend(X_time, rr_values, n)
        temp_analysis = self._fit_trend(X_time, temp_values, n)

        # Shock Index: HR / SBP (normal: 0.5-0.7, >1.0 = critical)
        shock_index_values = hr_values / np.maximum(sbp_values, 1)
        si_analysis = self._fit_trend(X_time, shock_index_values, n)

        # Determine alert level based on trends
        alert_level, alert_messages = self._compute_alert(
            hr_analysis, sbp_analysis, spo2_analysis, rr_analysis, 
            temp_analysis, si_analysis, readings[-1]
        )

        # Suggested ESI adjustment
        esi_suggestion = self._suggest_esi_adjustment(alert_level, 
                                                      self.get_patient(patient_id))

        # Store alert if critical
        if alert_level in ('CRITICAL', 'WARNING'):
            self._store_alert(patient_id, alert_level, '; '.join(alert_messages))

        return {
            'status': 'analyzed',
            'readings_count': n,
            'alert_level': alert_level,
            'alert_messages': alert_messages,
            'esi_suggestion': esi_suggestion,
            'trends': {
                'heart_rate': hr_analysis,
                'systolic_bp': sbp_analysis,
                'diastolic_bp': dbp_analysis,
                'spo2': spo2_analysis,
                'respiratory_rate': rr_analysis,
                'temperature': temp_analysis,
                'shock_index': si_analysis,
            },
            'latest_vitals': readings[-1],
            'timestamps': [r['timestamp'] for r in readings],
            'values': {
                'heart_rate': hr_values.tolist(),
                'systolic_bp': sbp_values.tolist(),
                'diastolic_bp': dbp_values.tolist(),
                'spo2': spo2_values.tolist(),
                'respiratory_rate': rr_values.tolist(),
                'temperature': temp_values.tolist(),
                'shock_index': shock_index_values.tolist(),
            }
        }

    def _fit_trend(self, X_time, values, n):
        """Fit Linear Regression and return slope + predictions."""
        model = LinearRegression()
        model.fit(X_time, values)

        slope = float(model.coef_[0])
        intercept = float(model.intercept_)
        r_squared = float(model.score(X_time, values))

        # Predict next 2 readings
        future_X = np.array([[n], [n + 1]])
        predictions = model.predict(future_X).tolist()

        # Trend line over existing points
        trend_line = model.predict(X_time).tolist()

        return {
            'slope': slope,
            'slope_per_hour': slope * 2,  # 2 readings per hour (30 min intervals)
            'intercept': intercept,
            'r_squared': r_squared,
            'current': float(values[-1]),
            'predicted_next': predictions[0],
            'predicted_next2': predictions[1],
            'trend_line': trend_line,
            'direction': 'rising' if slope > 0.5 else ('falling' if slope < -0.5 else 'stable'),
        }

    def _compute_alert(self, hr, sbp, spo2, rr, temp, si, latest):
        """Determine alert level based on trend analysis."""
        messages = []
        severity_score = 0

        # BP dropping fast
        if sbp['slope_per_hour'] < -8:
            messages.append(f"CRITICAL: BP dropping at {abs(sbp['slope_per_hour']):.1f} mmHg/hr. "
                          f"Predicted next: {sbp['predicted_next']:.0f} mmHg")
            severity_score += 3
        elif sbp['slope_per_hour'] < -4:
            messages.append(f"WARNING: BP declining at {abs(sbp['slope_per_hour']):.1f} mmHg/hr")
            severity_score += 1

        # HR climbing fast
        if hr['slope_per_hour'] > 10:
            messages.append(f"CRITICAL: HR rising at {hr['slope_per_hour']:.1f} bpm/hr. "
                          f"Predicted next: {hr['predicted_next']:.0f} bpm")
            severity_score += 3
        elif hr['slope_per_hour'] > 5:
            messages.append(f"WARNING: HR climbing at {hr['slope_per_hour']:.1f} bpm/hr")
            severity_score += 1

        # SpO2 dropping
        if spo2['slope_per_hour'] < -3:
            messages.append(f"CRITICAL: SpO2 dropping at {abs(spo2['slope_per_hour']):.1f}%/hr. "
                          f"Predicted next: {spo2['predicted_next']:.1f}%")
            severity_score += 3
        elif spo2['slope_per_hour'] < -1.5:
            messages.append(f"WARNING: SpO2 declining at {abs(spo2['slope_per_hour']):.1f}%/hr")
            severity_score += 1

        # Shock Index worsening (HR going up while BP going down)
        if si['slope_per_hour'] > 0.15:
            messages.append(f"CRITICAL: Shock Index worsening (HR↑ + BP↓). "
                          f"Current SI: {si['current']:.2f}")
            severity_score += 3
        elif si['slope_per_hour'] > 0.08:
            messages.append(f"WARNING: Shock Index trending up. Current: {si['current']:.2f}")
            severity_score += 1

        # RR climbing
        if rr['slope_per_hour'] > 6:
            messages.append(f"WARNING: Respiratory rate rising at {rr['slope_per_hour']:.1f}/hr")
            severity_score += 1

        # Temperature spike
        if temp['slope_per_hour'] > 0.8:
            messages.append(f"WARNING: Temperature rising at {temp['slope_per_hour']:.1f}°C/hr")
            severity_score += 1

        # Absolute value checks on latest reading
        if latest['systolic_bp'] < 90:
            messages.append(f"CRITICAL: Current BP {latest['systolic_bp']:.0f} below shock threshold")
            severity_score += 2
        if latest['spo2'] < 90:
            messages.append(f"CRITICAL: Current SpO2 {latest['spo2']:.1f}% - hypoxia")
            severity_score += 2
        if latest['heart_rate'] > 140:
            messages.append(f"WARNING: Current HR {latest['heart_rate']:.0f} - tachycardia")
            severity_score += 1

        # Determine overall alert level
        if severity_score >= 4:
            alert_level = 'CRITICAL'
        elif severity_score >= 2:
            alert_level = 'WARNING'
        elif messages:
            alert_level = 'CAUTION'
        else:
            # Check for improvement
            if sbp['direction'] == 'rising' and hr['direction'] == 'falling':
                messages.append("IMPROVING: Vitals stabilizing toward normal range")
            elif sbp['direction'] == 'stable' and hr['direction'] == 'stable':
                messages.append("STABLE: No significant trends detected")
            else:
                messages.append("STABLE: Vitals within acceptable variation")
            alert_level = 'STABLE'

        return alert_level, messages

    def _suggest_esi_adjustment(self, alert_level, patient):
        """Suggest ESI change based on trend analysis."""
        if not patient:
            return None
        current_esi = patient.get('current_esi', 3)

        if alert_level == 'CRITICAL' and current_esi > 2:
            return {
                'action': 'UPGRADE',
                'from_esi': current_esi,
                'to_esi': max(current_esi - 1, 1),
                'reason': 'Trend analysis detected critical deterioration'
            }
        elif alert_level == 'WARNING' and current_esi > 2:
            return {
                'action': 'REVIEW',
                'from_esi': current_esi,
                'to_esi': current_esi,
                'reason': 'Concerning trends detected - recommend physician review'
            }
        elif alert_level == 'STABLE' and current_esi <= 2:
            return {
                'action': 'CONSIDER_DOWNGRADE',
                'from_esi': current_esi,
                'to_esi': min(current_esi + 1, 5),
                'reason': 'Vitals stable - consider step-down if clinically appropriate'
            }
        return None

    def _store_alert(self, patient_id, level, message):
        """Store alert in database."""
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''INSERT INTO alerts (patient_id, timestamp, level, message)
                     VALUES (?, ?, ?, ?)''',
                  (patient_id, datetime.now().isoformat(), level, message))
        conn.commit()
        conn.close()

    def get_alerts(self, patient_id, unacknowledged_only=True):
        """Get alerts for a patient."""
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        if unacknowledged_only:
            c.execute('''SELECT * FROM alerts WHERE patient_id = ? AND acknowledged = 0
                         ORDER BY timestamp DESC LIMIT 10''', (patient_id,))
        else:
            c.execute('''SELECT * FROM alerts WHERE patient_id = ? 
                         ORDER BY timestamp DESC LIMIT 20''', (patient_id,))
        alerts = [dict(row) for row in c.fetchall()]
        conn.close()
        return alerts

    def acknowledge_alert(self, alert_id):
        """Mark an alert as acknowledged."""
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('UPDATE alerts SET acknowledged = 1 WHERE id = ?', (alert_id,))
        conn.commit()
        conn.close()

    # ─── Simulation (for Demo) ───────────────────────────────────────────────

    def simulate_deterioration(self, patient_id, scenario='septic_shock'):
        """Generate 5 deteriorating readings for demo purposes."""
        readings = self.get_readings(patient_id)
        
        if readings:
            last = readings[-1]
            base_hr = last['heart_rate']
            base_sbp = last['systolic_bp']
            base_dbp = last['diastolic_bp']
            base_spo2 = last['spo2']
            base_rr = last['respiratory_rate']
            base_temp = last['temperature']
        else:
            base_hr, base_sbp, base_dbp = 92, 115, 72
            base_spo2, base_rr, base_temp = 95, 18, 37.5

        scenarios = {
            'septic_shock': {
                'hr_delta': [4, 7, 9, 12, 15],
                'sbp_delta': [-3, -7, -12, -18, -25],
                'dbp_delta': [-2, -5, -8, -12, -16],
                'spo2_delta': [-1, -2, -3, -4, -6],
                'rr_delta': [2, 3, 5, 6, 8],
                'temp_delta': [0.3, 0.5, 0.7, 0.9, 1.2],
            },
            'respiratory_failure': {
                'hr_delta': [3, 5, 8, 10, 14],
                'sbp_delta': [-1, -2, -4, -6, -10],
                'dbp_delta': [-1, -1, -3, -4, -6],
                'spo2_delta': [-2, -4, -6, -8, -10],
                'rr_delta': [3, 5, 8, 10, 13],
                'temp_delta': [0.1, 0.2, 0.3, 0.3, 0.4],
            },
            'cardiac_decompensation': {
                'hr_delta': [8, 14, 20, 28, 35],
                'sbp_delta': [-5, -10, -16, -22, -30],
                'dbp_delta': [-3, -6, -10, -14, -20],
                'spo2_delta': [-1, -2, -3, -5, -7],
                'rr_delta': [2, 4, 6, 8, 10],
                'temp_delta': [0, 0, 0.1, 0.1, 0.2],
            },
        }

        deltas = scenarios.get(scenario, scenarios['septic_shock'])
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        for i in range(5):
            noise_hr = np.random.uniform(-1, 1)
            noise_bp = np.random.uniform(-2, 2)
            noise_spo2 = np.random.uniform(-0.5, 0.5)

            # Simulate 30-min intervals
            ts = (datetime.now() + timedelta(minutes=30 * (i + 1))).isoformat()
            
            c.execute('''INSERT INTO readings 
                         (patient_id, timestamp, heart_rate, systolic_bp, diastolic_bp,
                          respiratory_rate, spo2, temperature, pain_score)
                         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                      (patient_id, ts,
                       base_hr + deltas['hr_delta'][i] + noise_hr,
                       max(base_sbp + deltas['sbp_delta'][i] + noise_bp, 50),
                       max(base_dbp + deltas['dbp_delta'][i] + noise_bp * 0.5, 30),
                       base_rr + deltas['rr_delta'][i],
                       max(base_spo2 + deltas['spo2_delta'][i] + noise_spo2, 70),
                       base_temp + deltas['temp_delta'][i],
                       min(7 + i, 10)))
        
        conn.commit()
        conn.close()

    def simulate_recovery(self, patient_id):
        """Generate 5 improving readings for demo purposes."""
        readings = self.get_readings(patient_id)
        
        if readings:
            last = readings[-1]
            base_hr = last['heart_rate']
            base_sbp = last['systolic_bp']
            base_dbp = last['diastolic_bp']
            base_spo2 = last['spo2']
            base_rr = last['respiratory_rate']
            base_temp = last['temperature']
        else:
            base_hr, base_sbp, base_dbp = 118, 92, 58
            base_spo2, base_rr, base_temp = 89, 26, 38.8

        # Recovery: HR comes down, BP comes up, SpO2 improves
        hr_targets = np.linspace(base_hr, max(base_hr - 20, 75), 5)
        sbp_targets = np.linspace(base_sbp, min(base_sbp + 20, 125), 5)
        dbp_targets = np.linspace(base_dbp, min(base_dbp + 12, 78), 5)
        spo2_targets = np.linspace(base_spo2, min(base_spo2 + 6, 98), 5)
        rr_targets = np.linspace(base_rr, max(base_rr - 6, 15), 5)
        temp_targets = np.linspace(base_temp, max(base_temp - 0.8, 37.0), 5)

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()

        for i in range(5):
            noise = np.random.uniform(-1, 1)
            ts = (datetime.now() + timedelta(minutes=30 * (i + 1))).isoformat()
            
            c.execute('''INSERT INTO readings 
                         (patient_id, timestamp, heart_rate, systolic_bp, diastolic_bp,
                          respiratory_rate, spo2, temperature, pain_score)
                         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                      (patient_id, ts,
                       hr_targets[i] + noise,
                       sbp_targets[i] + noise,
                       dbp_targets[i] + noise * 0.5,
                       rr_targets[i],
                       min(spo2_targets[i] + noise * 0.3, 100),
                       temp_targets[i],
                       max(5 - i, 2)))
        
        conn.commit()
        conn.close()

    def clear_patient_data(self, patient_id):
        """Clear all readings and alerts for a patient (for reset/demo)."""
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('DELETE FROM readings WHERE patient_id = ?', (patient_id,))
        c.execute('DELETE FROM alerts WHERE patient_id = ?', (patient_id,))
        conn.commit()
        conn.close()
