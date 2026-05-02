import streamlit as st
import os
import time
import json
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from datetime import datetime

# Load API key from environment variable (set GEMINI_API_KEY before running)
if not os.environ.get('GEMINI_API_KEY'):
    os.environ['GEMINI_API_KEY'] = os.getenv('GEMINI_API_KEY', '')

st.set_page_config(
    page_title="Agentic Clinical Intelligence Partner",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --bg-primary: #0a0e1a;
    --bg-secondary: #111827;
    --bg-card: #1a2332;
    --bg-card-hover: #1f2b3d;
    --accent-blue: #3b82f6;
    --accent-cyan: #06b6d4;
    --accent-purple: #8b5cf6;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --border: #1e293b;
}

.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #111827 50%, #0f172a 100%);
}

.main-header {
    background: linear-gradient(135deg, rgba(59,130,246,0.1), rgba(139,92,246,0.1));
    border: 1px solid rgba(59,130,246,0.2);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    backdrop-filter: blur(10px);
}

.main-header h1 {
    background: linear-gradient(135deg, #3b82f6, #8b5cf6, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-family: 'Inter', sans-serif;
    font-weight: 800;
    font-size: 2.2rem;
    margin: 0;
}

.main-header p {
    color: #94a3b8;
    font-size: 1rem;
    margin-top: 0.5rem;
}

.metric-card {
    background: linear-gradient(135deg, #1a2332, #1f2b3d);
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    transition: all 0.3s ease;
}

.metric-card:hover {
    border-color: rgba(59,130,246,0.4);
    box-shadow: 0 0 20px rgba(59,130,246,0.1);
}

.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #f1f5f9;
    font-family: 'Inter', sans-serif;
}

.metric-label {
    font-size: 0.8rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.3rem;
}

.esi-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 100%;
    padding: 1.5rem;
    border-radius: 16px;
    font-size: 2.5rem;
    font-weight: 800;
    font-family: 'Inter', sans-serif;
    text-align: center;
    animation: pulse-glow 2s infinite;
}

@keyframes pulse-glow {
    0%, 100% { box-shadow: 0 0 20px rgba(0,0,0,0.3); }
    50% { box-shadow: 0 0 40px rgba(0,0,0,0.5); }
}

.esi-1 { background: linear-gradient(135deg, #991b1b, #dc2626); color: white; }
.esi-2 { background: linear-gradient(135deg, #9a3412, #ea580c); color: white; }
.esi-3 { background: linear-gradient(135deg, #854d0e, #ca8a04); color: white; }
.esi-4 { background: linear-gradient(135deg, #166534, #16a34a); color: white; }
.esi-5 { background: linear-gradient(135deg, #1e40af, #2563eb); color: white; }

.agent-step {
    display: flex;
    align-items: center;
    padding: 0.6rem 1rem;
    margin: 0.3rem 0;
    border-radius: 8px;
    font-size: 0.85rem;
    font-family: 'Inter', sans-serif;
}

.agent-done {
    background: rgba(34,197,94,0.1);
    border-left: 3px solid #22c55e;
    color: #86efac;
}

.agent-skipped {
    background: rgba(100,116,139,0.05);
    border-left: 3px solid #475569;
    color: #475569;
    text-decoration: line-through;
    opacity: 0.6;
}

.agent-pending {
    background: rgba(100,116,139,0.05);
    border-left: 3px solid #334155;
    color: #475569;
}

/* Agent Flow Visualization */
.agent-flow-container {
    position: relative;
    padding: 0.5rem 0;
}

.agent-flow-node {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.7rem 1rem;
    margin: 0;
    border-radius: 10px;
    font-size: 0.82rem;
    font-family: 'Inter', sans-serif;
    position: relative;
    transition: all 0.3s ease;
}

.agent-flow-node:hover {
    transform: translateX(4px);
}

.agent-flow-done {
    background: linear-gradient(135deg, rgba(34,197,94,0.08), rgba(16,185,129,0.08));
    border: 1px solid rgba(34,197,94,0.25);
    color: #86efac;
}

.agent-flow-skipped {
    background: rgba(100,116,139,0.04);
    border: 1px solid rgba(71,85,105,0.2);
    color: #64748b;
}

.agent-flow-icon {
    width: 32px;
    height: 32px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1rem;
    flex-shrink: 0;
}

.agent-flow-done .agent-flow-icon {
    background: rgba(34,197,94,0.15);
}

.agent-flow-skipped .agent-flow-icon {
    background: rgba(71,85,105,0.1);
}

.agent-flow-info {
    flex: 1;
    min-width: 0;
}

.agent-flow-name {
    font-weight: 600;
    font-size: 0.82rem;
    line-height: 1.2;
}

.agent-flow-detail {
    font-size: 0.68rem;
    opacity: 0.7;
    line-height: 1.2;
    margin-top: 1px;
}

.agent-flow-badge {
    font-size: 0.65rem;
    padding: 0.15rem 0.5rem;
    border-radius: 20px;
    font-weight: 600;
    flex-shrink: 0;
    letter-spacing: 0.5px;
}

.badge-done {
    background: rgba(34,197,94,0.15);
    color: #4ade80;
}

.badge-skipped {
    background: rgba(71,85,105,0.15);
    color: #94a3b8;
}

.agent-flow-connector {
    display: flex;
    align-items: center;
    justify-content: center;
    height: 18px;
    position: relative;
}

.agent-flow-connector::before {
    content: '';
    width: 2px;
    height: 100%;
    position: absolute;
    left: 2.05rem;
}

.connector-done::before {
    background: linear-gradient(180deg, #22c55e, #06b6d4);
}

.connector-skipped::before {
    background: #334155;
    opacity: 0.4;
}

.connector-to-skip::before {
    background: linear-gradient(180deg, #22c55e, #475569);
}

.flow-mode-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.4rem 1rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    font-family: 'Inter', sans-serif;
    letter-spacing: 0.5px;
    margin-bottom: 0.8rem;
}

.mode-fast-track {
    background: rgba(239,68,68,0.12);
    border: 1px solid rgba(239,68,68,0.3);
    color: #fca5a5;
}

.mode-urgent {
    background: rgba(245,158,11,0.12);
    border: 1px solid rgba(245,158,11,0.3);
    color: #fcd34d;
}

.mode-standard {
    background: rgba(34,197,94,0.12);
    border: 1px solid rgba(34,197,94,0.3);
    color: #86efac;
}

.section-card {
    background: linear-gradient(135deg, #1a2332, #1f2b3d);
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

.section-title {
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    font-size: 1rem;
    color: #e2e8f0;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.finding-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.5rem 0.8rem;
    margin: 0.25rem 0;
    border-radius: 6px;
    background: rgba(15,23,42,0.5);
    font-size: 0.85rem;
}

.red-flag-badge {
    background: rgba(239,68,68,0.15);
    border: 1px solid rgba(239,68,68,0.3);
    color: #fca5a5;
    padding: 0.4rem 0.8rem;
    border-radius: 6px;
    font-size: 0.8rem;
    margin: 0.2rem 0;
}

.recommendation-box {
    background: linear-gradient(135deg, rgba(139,92,246,0.05), rgba(6,182,212,0.05));
    border: 1px solid rgba(139,92,246,0.2);
    border-radius: 12px;
    padding: 1.5rem;
}

.stButton>button {
    background: linear-gradient(135deg, #3b82f6, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.75rem 2rem !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    transition: all 0.3s ease !important;
    width: 100% !important;
}

.stButton>button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 30px rgba(59,130,246,0.3) !important;
}

div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #1e293b;
}

div[data-testid="stSidebar"] .stMarkdown h1,
div[data-testid="stSidebar"] .stMarkdown h2,
div[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e2e8f0;
}

.stNumberInput label, .stTextInput label, .stTextArea label, .stSelectbox label {
    color: #94a3b8 !important;
    font-weight: 500 !important;
}

div[data-testid="stExpander"] {
    background: #1a2332;
    border: 1px solid #1e293b;
    border-radius: 10px;
}

.alert-critical {
    background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(185,28,28,0.15));
    border: 2px solid #ef4444;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    animation: alert-pulse 1.5s infinite;
}

@keyframes alert-pulse {
    0%, 100% { border-color: #ef4444; box-shadow: 0 0 10px rgba(239,68,68,0.3); }
    50% { border-color: #f87171; box-shadow: 0 0 25px rgba(239,68,68,0.5); }
}

.alert-warning {
    background: linear-gradient(135deg, rgba(245,158,11,0.1), rgba(217,119,6,0.1));
    border: 2px solid #f59e0b;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
}

.alert-stable {
    background: linear-gradient(135deg, rgba(34,197,94,0.08), rgba(22,163,74,0.08));
    border: 1px solid rgba(34,197,94,0.3);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
}

.trend-stat {
    background: rgba(15,23,42,0.6);
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
}

.trend-stat-value {
    font-size: 1.4rem;
    font-weight: 700;
    font-family: 'Inter', sans-serif;
}

.trend-stat-label {
    font-size: 0.7rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.3rem;
}
</style>
""", unsafe_allow_html=True)


# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>⚕️ Agentic Clinical Intelligence Partner</h1>
    <p>Multi-Agent ED Triage & Monitoring System • 9 AI Agents • Real-Time Trend Analysis</p>
</div>
""", unsafe_allow_html=True)


# ─── Initialize Systems (cached) ─────────────────────────────────────────────
@st.cache_resource(ttl=60)
def load_orchestrator():
    from agents.graph import TriageOrchestrator
    return TriageOrchestrator()

@st.cache_resource
def load_trend_agent():
    from agents.trend_agent import TrendAgent
    return TrendAgent()


# ─── Tab Layout ──────────────────────────────────────────────────────────────
tab_triage, tab_monitor = st.tabs(["🚀 Triage", "📈 Continuous Monitor"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: TRIAGE
# ══════════════════════════════════════════════════════════════════════════════
with tab_triage:
    with st.sidebar:
        st.markdown("### 📋 Patient Intake")
        st.markdown("---")
        
        # ── Demo Preset Profiles ─────────────────────────────────────────────
        DEMO_PRESETS = {
            '(Manual Entry)': None,
            '🔴 Cardiac Critical (STEMI)': {
                'age': 55, 'gender': 'M',
                'chief_complaint': 'Crushing chest pain radiating to left arm',
                'symptoms': 'Diaphoresis, nausea, shortness of breath, crushing substernal pressure for 30 min',
                'vitals': {'heart_rate': 110, 'systolic_bp': 85, 'diastolic_bp': 52, 'respiratory_rate': 24, 'spo2': 91, 'temperature': 37.2, 'pain_score': 9},
                'labs': {'wbc': 12.0, 'hemoglobin': 13.0, 'platelet_count': 220.0, 'creatinine': 1.4, 'sodium': 138, 'potassium': 4.2, 'glucose': 180, 'troponin': 2.8, 'bnp': 850, 'lactate': 3.5, 'inr': 1.1},
            },
            '🟠 Sepsis / Inflammatory': {
                'age': 68, 'gender': 'F',
                'chief_complaint': 'High fever, confusion, chills',
                'symptoms': 'Fever 39.5C for 2 days, rigors, decreased urine output, altered mental status, recent UTI',
                'vitals': {'heart_rate': 118, 'systolic_bp': 92, 'diastolic_bp': 58, 'respiratory_rate': 26, 'spo2': 93, 'temperature': 39.5, 'pain_score': 6},
                'labs': {'wbc': 18.5, 'hemoglobin': 11.2, 'platelet_count': 140.0, 'creatinine': 2.3, 'sodium': 134, 'potassium': 5.1, 'glucose': 165, 'troponin': 0.05, 'bnp': 200, 'lactate': 4.2, 'inr': 1.4},
            },
            '🟡 Moderate / Urgent (Pneumonia)': {
                'age': 45, 'gender': 'M',
                'chief_complaint': 'Productive cough, fever, shortness of breath',
                'symptoms': 'Worsening cough with yellow sputum for 5 days, pleuritic chest pain, mild dyspnea on exertion',
                'vitals': {'heart_rate': 95, 'systolic_bp': 132, 'diastolic_bp': 82, 'respiratory_rate': 20, 'spo2': 95, 'temperature': 38.3, 'pain_score': 5},
                'labs': {'wbc': 14.0, 'hemoglobin': 13.8, 'platelet_count': 260.0, 'creatinine': 1.0, 'sodium': 139, 'potassium': 4.0, 'glucose': 110, 'troponin': 0.01, 'bnp': 45, 'lactate': 1.6, 'inr': 1.0},
            },
            '🟢 Low Acuity (Ankle Sprain)': {
                'age': 22, 'gender': 'M',
                'chief_complaint': 'Twisted ankle while playing football',
                'symptoms': 'Right ankle swelling and pain after inversion injury, able to bear weight partially, no deformity',
                'vitals': {'heart_rate': 72, 'systolic_bp': 118, 'diastolic_bp': 76, 'respiratory_rate': 14, 'spo2': 99, 'temperature': 36.8, 'pain_score': 4},
                'labs': {'wbc': 7.0, 'hemoglobin': 15.0, 'platelet_count': 270.0, 'creatinine': 0.9, 'sodium': 141, 'potassium': 4.1, 'glucose': 95, 'troponin': 0.0, 'bnp': 20, 'lactate': 0.8, 'inr': 1.0},
            },
            '🟠 Respiratory Distress (COPD)': {
                'age': 72, 'gender': 'M',
                'chief_complaint': 'Severe shortness of breath, cannot speak full sentences',
                'symptoms': 'Acute exacerbation of COPD, wheezing, accessory muscle use, 2-pillow orthopnea, worsening over 6 hours',
                'vitals': {'heart_rate': 105, 'systolic_bp': 148, 'diastolic_bp': 88, 'respiratory_rate': 28, 'spo2': 88, 'temperature': 37.8, 'pain_score': 7},
                'labs': {'wbc': 10.5, 'hemoglobin': 16.0, 'platelet_count': 230.0, 'creatinine': 1.1, 'sodium': 137, 'potassium': 4.5, 'glucose': 130, 'troponin': 0.02, 'bnp': 380, 'lactate': 2.2, 'inr': 1.0},
            },
            '🔵 Non-Urgent (Sore Throat)': {
                'age': 19, 'gender': 'F',
                'chief_complaint': 'Sore throat for 3 days',
                'symptoms': 'Mild sore throat, no fever, no difficulty swallowing, no rash, able to eat and drink normally',
                'vitals': {'heart_rate': 68, 'systolic_bp': 112, 'diastolic_bp': 72, 'respiratory_rate': 14, 'spo2': 99, 'temperature': 36.9, 'pain_score': 2},
                'labs': {'wbc': 6.5, 'hemoglobin': 13.2, 'platelet_count': 265.0, 'creatinine': 0.7, 'sodium': 140, 'potassium': 3.9, 'glucose': 88, 'troponin': 0.0, 'bnp': 15, 'lactate': 0.7, 'inr': 1.0},
            },
        }
        
        preset_choice = st.selectbox("⚡ Quick-Fill Demo Patient", list(DEMO_PRESETS.keys()), index=0)
        preset = DEMO_PRESETS[preset_choice]
        
        if preset:
            p_age = preset['age']
            p_gender = preset['gender']
            p_complaint = preset['chief_complaint']
            p_symptoms = preset['symptoms']
            p_v = preset['vitals']
            p_l = preset['labs']
        else:
            p_age = 45
            p_gender = 'M'
            p_complaint = ''
            p_symptoms = ''
            p_v = {'heart_rate': 80, 'systolic_bp': 120, 'diastolic_bp': 80, 'respiratory_rate': 16, 'spo2': 98, 'temperature': 37.0, 'pain_score': 5}
            p_l = {'wbc': 8.0, 'hemoglobin': 13.5, 'platelet_count': 250.0, 'creatinine': 1.0, 'sodium': 140, 'potassium': 4.0, 'glucose': 100, 'troponin': 0.01, 'bnp': 50, 'lactate': 1.0, 'inr': 1.0}
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=0, max_value=120, value=p_age, step=1)
        with col2:
            gender = st.selectbox("Gender", ["M", "F", "Other"], index=["M", "F", "Other"].index(p_gender))
        
        chief_complaint = st.text_input("Chief Complaint", value=p_complaint, placeholder="e.g., Crushing chest pain")
        symptoms = st.text_area("Symptoms", value=p_symptoms, placeholder="e.g., Shortness of breath, diaphoresis...", height=80)
        
        st.markdown("### 🫀 Vitals")
        v_col1, v_col2 = st.columns(2)
        with v_col1:
            hr = st.number_input("Heart Rate", 30, 250, p_v['heart_rate'])
            sbp = st.number_input("Systolic BP", 50, 300, p_v['systolic_bp'])
            rr = st.number_input("Resp Rate", 5, 60, p_v['respiratory_rate'])
            temp = st.number_input("Temp (°C)", 34.0, 42.0, float(p_v['temperature']), step=0.1)
        with v_col2:
            dbp = st.number_input("Diastolic BP", 20, 200, p_v['diastolic_bp'])
            spo2 = st.number_input("SpO2 (%)", 50, 100, p_v['spo2'])
            pain = st.number_input("Pain Score", 0, 10, p_v['pain_score'])
        
        st.markdown("### 🧪 Labs")
        with st.expander("Enter Lab Values", expanded=False):
            wbc = st.number_input("WBC", 0.0, 50.0, p_l['wbc'], step=0.1)
            hgb = st.number_input("Hemoglobin", 3.0, 22.0, p_l['hemoglobin'], step=0.1)
            plt_val = st.number_input("Platelets", 10.0, 900.0, p_l['platelet_count'], step=10.0)
            cr = st.number_input("Creatinine", 0.1, 15.0, p_l['creatinine'], step=0.1)
            na_val = st.number_input("Sodium", 110, 170, p_l['sodium'])
            k_val = st.number_input("Potassium", 2.0, 8.0, p_l['potassium'], step=0.1)
            glucose = st.number_input("Glucose", 20, 600, p_l['glucose'])
            troponin = st.number_input("Troponin", 0.0, 50.0, p_l['troponin'], step=0.01, format="%.3f")
            bnp = st.number_input("BNP", 0, 5000, p_l['bnp'])
            lactate = st.number_input("Lactate", 0.0, 20.0, p_l['lactate'], step=0.1)
            inr = st.number_input("INR", 0.5, 10.0, p_l['inr'], step=0.1)
        
        st.markdown("### 🩻 Imaging")
        uploaded_file = st.file_uploader("Upload X-ray (optional)", type=["jpg", "jpeg", "png"])
        
        st.markdown("---")
        run_triage = st.button("🚀 Run Triage", use_container_width=True)

    if run_triage:
        patient_input = {
            'age': age,
            'gender': gender,
            'chief_complaint': chief_complaint,
            'symptoms': symptoms,
            'vitals': {
                'heart_rate': hr, 'systolic_bp': sbp, 'diastolic_bp': dbp,
                'respiratory_rate': rr, 'spo2': spo2, 'temperature': temp, 'pain_score': pain,
            },
            'labs': {
                'wbc': wbc, 'hemoglobin': hgb, 'platelet_count': plt_val,
                'creatinine': cr, 'sodium': na_val, 'potassium': k_val, 'glucose': glucose,
                'troponin': troponin, 'bnp': bnp, 'lactate': lactate, 'inr': inr,
            },
            'files': [],
        }
        
        if uploaded_file is not None:
            upload_dir = Path("uploads")
            upload_dir.mkdir(exist_ok=True)
            xray_path = upload_dir / uploaded_file.name
            with open(xray_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            patient_input['files'] = [str(xray_path.resolve())]
        
        with st.spinner("Loading AI models and running triage pipeline..."):
            orchestrator = load_orchestrator()
            result = orchestrator.run(patient_input)
        
        st.session_state['triage_result'] = result
        st.session_state['patient_input'] = patient_input

    # Display results from session_state (persists across reruns)
    if 'triage_result' in st.session_state:
        result = st.session_state['triage_result']
        patient_input = st.session_state['patient_input']
        
        # ─── Display Results ──────────────────────────────────────────────────
        esi = result.get('esi_level', 0)
        color_map = {1: 'RED', 2: 'ORANGE', 3: 'YELLOW', 4: 'GREEN', 5: 'BLUE'}
        esi_color = color_map.get(esi, 'GRAY')
        latency = result.get('total_latency_ms', 0)
        conflicts = result.get('conflicts', [])
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f'<div class="esi-badge esi-{esi}">ESI-{esi} ({esi_color})</div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{result.get("risk_confidence",0)*100:.0f}%</div><div class="metric-label">Confidence</div></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{latency}ms</div><div class="metric-label">Pipeline Latency</div></div>', unsafe_allow_html=True)
        with col4:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{len(result.get("agents_completed",[]))}</div><div class="metric-label">Agents Run</div></div>', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        left_col, right_col = st.columns([3, 2])
        
        with left_col:
            # ICD-10 Codes
            st.markdown('<div class="section-card"><div class="section-title">🏷️ ICD-10 Codes</div>', unsafe_allow_html=True)
            for icd in result.get('icd_codes', [])[:5]:
                st.markdown(f'<div class="finding-row"><span style="color:#93c5fd;font-weight:600;">[{icd["code"]}]</span><span style="color:#e2e8f0;">{icd["name"]}</span><span style="color:#22c55e;">{icd["confidence"]:.0%}</span></div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Red Flags
            red_flags = result.get('red_flags', [])
            if red_flags:
                st.markdown('<div class="section-card"><div class="section-title">🚨 Red Flags</div>', unsafe_allow_html=True)
                for rf in red_flags:
                    st.markdown(f'<div class="red-flag-badge">⚠️ {rf}</div>', unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
            
            # Imaging
            imaging = result.get('imaging_results')
            if imaging:
                st.markdown('<div class="section-card"><div class="section-title">🩻 Imaging Analysis (DenseNet-121 + GradCAM)</div>', unsafe_allow_html=True)
                st.markdown(f"<p style='color:#94a3b8;font-size:0.9rem;'>{imaging.get('summary','')}</p>", unsafe_allow_html=True)
                st.markdown(f"<p style='color:#e2e8f0;'>Severity Score: <strong>{imaging.get('overall_severity',0):.2f}/4</strong></p>", unsafe_allow_html=True)
                for f in imaging.get('findings', [])[:5]:
                    sev_color = {'severe':'#ef4444','moderate':'#f97316','mild':'#eab308'}.get(f['severity'],'#94a3b8')
                    st.markdown(f'<div class="finding-row"><span style="color:#e2e8f0;width:180px;">{f["pathology"]}</span><span style="color:{sev_color};font-weight:600;">{f["severity"].upper()}</span><span style="color:#94a3b8;">{f["confidence"]*100:.1f}%</span></div>', unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
                gradcam_path = imaging.get('gradcam_path')
                if gradcam_path and os.path.exists(gradcam_path):
                    with st.expander("🔥 GradCAM Heatmap", expanded=True):
                        st.image(gradcam_path, caption="GradCAM Attention Map", use_container_width=True)
            
            # RAG
            rag = result.get('rag_recommendation')
            if rag:
                st.markdown('<div class="recommendation-box"><div class="section-title">📚 Clinical Recommendations (RAG + Gemini)</div>', unsafe_allow_html=True)
                st.markdown(f"<p style='color:#c4b5fd;font-weight:600;'>{rag.get('summary','')}</p>", unsafe_allow_html=True)
                if rag.get('actions'):
                    st.markdown("<p style='color:#94a3b8;font-size:0.8rem;text-transform:uppercase;letter-spacing:1px;margin-top:1rem;'>Immediate Actions</p>", unsafe_allow_html=True)
                    for i, action in enumerate(rag['actions'][:5], 1):
                        st.markdown(f"<p style='color:#e2e8f0;font-size:0.9rem;margin:0.3rem 0;'>{i}. {action}</p>", unsafe_allow_html=True)
                if rag.get('disposition'):
                    st.markdown(f"<p style='color:#fbbf24;margin-top:1rem;'><strong>Disposition:</strong> {rag['disposition']}</p>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
                sources = result.get('rag_sources', [])
                if sources:
                    st.markdown("<p style='color:#64748b;font-size:0.75rem;margin-top:0.5rem;'>Sources: " + " • ".join(sources) + "</p>", unsafe_allow_html=True)
        
        with right_col:
            # ─── Agent Flow Visualization ─────────────────────────────────────
            routing = result.get('routing_decision', {})
            agent_trace = result.get('agent_trace', [])
            flow_mode = routing.get('mode', 'standard')
            skipped_agents = routing.get('skipped_agents', {})
            
            # Mode badge
            mode_labels = {
                'fast-track': ('🚨 FAST-TRACK (P1)', 'mode-fast-track'),
                'urgent': ('⚠️ URGENT (P2)', 'mode-urgent'),
                'standard': ('✅ STANDARD (P3)', 'mode-standard'),
            }
            mode_text, mode_cls = mode_labels.get(flow_mode, ('STANDARD', 'mode-standard'))
            
            st.markdown(f'<div class="section-card"><div class="section-title">⚡ Agent Pipeline Flow</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="flow-mode-badge {mode_cls}">{mode_text}</div>', unsafe_allow_html=True)
            
            # Build trace lookup
            trace_lookup = {}
            for t in agent_trace:
                trace_lookup[t['agent']] = t
            
            # Define the full pipeline in order
            pipeline_agents = [
                ('intake',          '🧠', 'Intake Agent',         'NLP + ICD-10 + Red Flags'),
                ('router',          '🔀', 'Router Agent',         'Priority-Based Routing'),
                ('imaging',         '🩻', 'Imaging Agent',        'DenseNet-121 + GradCAM'),
                ('risk_scoring',    '📊', 'Risk Scoring',         'XGBoost ESI Prediction'),
                ('similar_patient', '👥', 'Similar Patients',     'KNN Ball Tree Search'),
                ('cluster',         '🔬', 'Cluster Profiling',    'K-Means (K=5)'),
                ('reconciliation',  '⚖️', 'ESI Reconciliation',   'KNN vs XGBoost'),
                ('referral',        '🏥', 'Referral Agent',       'A* Graph Search'),
                ('audit',           '🛡️', 'Audit Agent',          'Conflict Detection'),
                ('rag',             '📚', 'RAG Agent',            'FAISS + Gemini'),
            ]
            
            flow_html = '<div class="agent-flow-container">'
            
            for i, (key, icon, name, detail) in enumerate(pipeline_agents):
                trace = trace_lookup.get(key)
                
                if trace and trace['status'] == 'completed':
                    latency = trace.get('latency_ms', 0)
                    extra_detail = trace.get('detail', '')
                    badge_text = f'{latency}ms' if latency > 0 else (extra_detail if extra_detail else '✓')
                    flow_html += f'''
                    <div class="agent-flow-node agent-flow-done">
                        <div class="agent-flow-icon">{icon}</div>
                        <div class="agent-flow-info">
                            <div class="agent-flow-name">{name}</div>
                            <div class="agent-flow-detail">{detail}</div>
                        </div>
                        <div class="agent-flow-badge badge-done">{badge_text}</div>
                    </div>'''
                elif trace and trace['status'] == 'skipped':
                    reason = trace.get('skip_reason', 'Skipped by router')
                    # Truncate long reasons
                    short_reason = reason if len(reason) <= 45 else reason[:42] + '...'
                    flow_html += f'''
                    <div class="agent-flow-node agent-flow-skipped">
                        <div class="agent-flow-icon">{icon}</div>
                        <div class="agent-flow-info">
                            <div class="agent-flow-name">{name}</div>
                            <div class="agent-flow-detail">{short_reason}</div>
                        </div>
                        <div class="agent-flow-badge badge-skipped">SKIPPED</div>
                    </div>'''
                elif key in skipped_agents:
                    reason = skipped_agents[key]
                    short_reason = reason if len(reason) <= 45 else reason[:42] + '...'
                    flow_html += f'''
                    <div class="agent-flow-node agent-flow-skipped">
                        <div class="agent-flow-icon">{icon}</div>
                        <div class="agent-flow-info">
                            <div class="agent-flow-name">{name}</div>
                            <div class="agent-flow-detail">{short_reason}</div>
                        </div>
                        <div class="agent-flow-badge badge-skipped">SKIPPED</div>
                    </div>'''
                else:
                    # Not in trace at all (e.g., imaging when no file uploaded)
                    continue
                
                # Add connector arrow between nodes (except after last)
                if i < len(pipeline_agents) - 1:
                    # Look ahead to determine connector style
                    next_key = pipeline_agents[i + 1][0]
                    next_trace = trace_lookup.get(next_key)
                    is_next_done = next_trace and next_trace['status'] == 'completed'
                    is_current_done = trace and trace['status'] == 'completed' if trace else (key not in skipped_agents)
                    is_next_skipped = (next_trace and next_trace['status'] == 'skipped') or (next_key in skipped_agents)
                    
                    if is_current_done and is_next_done:
                        conn_cls = 'connector-done'
                    elif is_current_done and is_next_skipped:
                        conn_cls = 'connector-to-skip'
                    else:
                        conn_cls = 'connector-skipped'
                    
                    flow_html += f'<div class="agent-flow-connector {conn_cls}"></div>'
            
            flow_html += '</div>'
            st.markdown(flow_html, unsafe_allow_html=True)
            
            # Summary line
            completed_count = len([t for t in agent_trace if t['status'] == 'completed'])
            skipped_count = len([t for t in agent_trace if t['status'] == 'skipped'])
            total_agent_time = sum(t.get('latency_ms', 0) for t in agent_trace if t['status'] == 'completed')
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;margin-top:0.8rem;padding:0.5rem 0.8rem;background:rgba(15,23,42,0.5);border-radius:8px;font-size:0.75rem;">
                <span style="color:#4ade80;">✓ {completed_count} ran</span>
                <span style="color:#94a3b8;">⊘ {skipped_count} skipped</span>
                <span style="color:#06b6d4;">⏱ {total_agent_time}ms agent time</span>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # KNN
            st.markdown('<div class="section-card"><div class="section-title">👥 Similar Patients (KNN)</div>', unsafe_allow_html=True)
            st.markdown(f"<p style='color:#94a3b8;font-size:0.85rem;'>{result.get('evidence_summary','')}</p>", unsafe_allow_html=True)
            for p in result.get('similar_patients', [])[:5]:
                p_color = {1:'#ef4444',2:'#f97316',3:'#eab308',4:'#22c55e',5:'#3b82f6'}.get(p['esi_level'],'#94a3b8')
                st.markdown(f'<div class="finding-row"><span style="color:{p_color};font-weight:600;">ESI-{p["esi_level"]}</span><span style="color:#e2e8f0;font-size:0.8rem;">{p["chief_complaint"][:30]}</span><span style="color:#64748b;">{p["similarity"]:.2f}</span></div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # K-Means Cluster Profiling
            cluster = result.get('cluster', {})
            if cluster:
                cl_name = cluster.get('cluster_name', 'Unknown')
                cl_desc = cluster.get('cluster_description', '')
                cl_dom_esi = cluster.get('dominant_esi', 3)
                cl_dist = cluster.get('distance_to_centroid', 0)
                cl_outlier = cluster.get('is_outlier', False)
                cl_size = cluster.get('cluster_size', 0)
                cl_esi_dist = cluster.get('esi_distribution', {})
                
                cl_color = {1:'#ef4444',2:'#f97316',3:'#eab308',4:'#22c55e',5:'#3b82f6'}.get(cl_dom_esi, '#94a3b8')
                outlier_badge = '<span style="background:#dc2626;color:#fff;padding:2px 8px;border-radius:4px;font-size:0.7rem;font-weight:700;margin-left:8px;">⚠ OUTLIER</span>' if cl_outlier else ''
                dist_color = '#ef4444' if cl_outlier else '#22c55e'
                
                # Build ESI distribution pills
                esi_colors = {1:'#ef4444',2:'#f97316',3:'#eab308',4:'#22c55e',5:'#3b82f6'}
                bar_html = ''
                for esi_k, pct in sorted(cl_esi_dist.items(), key=lambda x: int(x[0])):
                    esi_int = int(esi_k)
                    pct_val = int(float(pct) * 100)
                    if pct_val > 0:
                        ec = esi_colors.get(esi_int, '#64748b')
                        bar_html += f'<span style="background:{ec}33;border:1px solid {ec};color:{ec};padding:2px 10px;border-radius:4px;font-size:0.75rem;font-weight:600;">ESI-{esi_int}: {pct_val}%</span>'
                
                cluster_html = f'''<div class="section-card" style="border-left:3px solid {cl_color};">
<div class="section-title">🔬 Patient Cluster Profile (K-Means)</div>
<div style="display:flex;align-items:center;gap:12px;margin:8px 0;">
<span style="background:{cl_color}22;border:1px solid {cl_color};color:{cl_color};padding:4px 14px;border-radius:6px;font-weight:700;font-size:1rem;">{cl_name}</span>
{outlier_badge}
</div>
<p style="color:#94a3b8;font-size:0.85rem;margin:4px 0 4px 0;">{cl_desc}</p>
<p style="color:#e2e8f0;font-size:0.82rem;margin:0 0 12px 0;font-style:italic;">{cluster.get('clinical_insight', '')}</p>
<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;">
<div style="text-align:center;background:#1e293b;border-radius:6px;padding:8px;">
<div style="color:#64748b;font-size:0.7rem;">DOMINANT ESI</div>
<div style="color:{cl_color};font-size:1.2rem;font-weight:700;">ESI-{cl_dom_esi}</div>
</div>
<div style="text-align:center;background:#1e293b;border-radius:6px;padding:8px;">
<div style="color:#64748b;font-size:0.7rem;">CLUSTER SIZE</div>
<div style="color:#e2e8f0;font-size:1.2rem;font-weight:700;">{cl_size:,}</div>
</div>
<div style="text-align:center;background:#1e293b;border-radius:6px;padding:8px;">
<div style="color:#64748b;font-size:0.7rem;">DISTANCE</div>
<div style="color:{dist_color};font-size:1.2rem;font-weight:700;">{cl_dist:.1f}</div>
</div>
</div>
<div style="margin-top:10px;">
<div style="color:#64748b;font-size:0.7rem;margin-bottom:4px;">ESI DISTRIBUTION IN CLUSTER</div>
<div style="display:flex;gap:6px;flex-wrap:wrap;">{bar_html}</div>
</div>
</div>'''
                st.markdown(cluster_html, unsafe_allow_html=True)
            
            # Referral
            ref = result.get('referral', {})
            if ref:
                st.markdown('<div class="section-card"><div class="section-title">🏥 Hospital Referral (A* Haversine)</div>', unsafe_allow_html=True)
                urg = ref.get('urgency_routing', 'ROUTINE')
                urg_color = {'STAT':'#ef4444','URGENT':'#f97316','ROUTINE':'#22c55e'}.get(urg,'#94a3b8')
                hosp_name = ref.get('hospital_name', ref.get('destination', '?'))
                dist = ref.get('distance_km', 0)
                eta = ref.get('eta_minutes', 0)
                phone = ref.get('phone', '')
                address = ref.get('address', '')
                st.markdown(f"<p style='color:#e2e8f0;font-size:1.1rem;font-weight:700;'>{hosp_name}</p>", unsafe_allow_html=True)
                if dist > 0:
                    st.markdown(f"<p style='color:#60a5fa;font-size:0.95rem;'>📍 {dist} km &bull; ~{eta} min</p>", unsafe_allow_html=True)
                else:
                    st.markdown("<p style='color:#22c55e;font-size:0.95rem;'>✅ Can be managed at clinic</p>", unsafe_allow_html=True)
                if address:
                    st.markdown(f"<p style='color:#94a3b8;font-size:0.8rem;'>{address}</p>", unsafe_allow_html=True)
                if phone:
                    st.markdown(f"<p style='color:#94a3b8;font-size:0.8rem;'>📞 {phone}</p>", unsafe_allow_html=True)
                # Specialties as tag badges
                specs = ref.get('specialties', [])
                if specs:
                    tags = ''.join(f"<span style='display:inline-block;background:#1e293b;color:#38bdf8;border:1px solid #334155;border-radius:12px;padding:2px 10px;margin:2px 3px;font-size:0.75rem;'>{s}</span>" for s in specs[:6])
                    st.markdown(f"<div style='margin:6px 0;'>{tags}</div>", unsafe_allow_html=True)
                st.markdown(f"<p style='color:{urg_color};font-weight:600;margin-top:6px;'>{urg}</p>", unsafe_allow_html=True)
                # Alternative hospital
                alt = ref.get('alternative')
                if alt:
                    st.markdown(f"<p style='color:#94a3b8;font-size:0.8rem;margin-top:4px;'>Also consider: <strong>{alt['name']}</strong> ({alt['distance_km']} km, ~{alt['eta_minutes']} min)</p>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
            
            # Feature Importances
            fi_data = result.get('feature_importances', [])[:5]
            if fi_data:
                st.markdown('<div class="section-card"><div class="section-title">📊 Top Risk Features</div>', unsafe_allow_html=True)
                for fi in fi_data:
                    st.markdown(f'<div class="finding-row"><span style="color:#e2e8f0;">{fi["feature"]}</span><span style="color:#8b5cf6;font-weight:600;">{fi["importance"]*100:.1f}%</span></div>', unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
            
            # Audit
            st.markdown('<div class="section-card"><div class="section-title">🛡️ Audit</div>', unsafe_allow_html=True)
            if conflicts:
                for c in conflicts:
                    st.markdown(f'<div class="red-flag-badge">[{c["severity"]}] {c["type"]}: {c["detail"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown("<p style='color:#22c55e;'>✓ No conflicts detected</p>", unsafe_allow_html=True)
            if result.get('requires_human_review'):
                st.markdown("<p style='color:#ef4444;font-weight:700;'>⚠️ REQUIRES HUMAN REVIEW</p>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Admit & Monitor button (only for ESI ≤ 3)
            if esi <= 3:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("🏥 Admit & Start Monitoring →", key="admit_btn"):
                    trend = load_trend_agent()
                    pid = f"PT-{int(time.time())}"
                    dept = ref.get('destination', 'ED_Acute') if ref else 'ED_Acute'
                    p_vitals = patient_input.get('vitals', {})
                    trend.admit_patient(pid, f"{patient_input['age']}y {patient_input['gender']}", patient_input['age'], patient_input['gender'], patient_input['chief_complaint'], esi, dept)
                    trend.add_reading(pid, {
                        'heart_rate': p_vitals.get('heart_rate', 80),
                        'systolic_bp': p_vitals.get('systolic_bp', 120),
                        'diastolic_bp': p_vitals.get('diastolic_bp', 80),
                        'respiratory_rate': p_vitals.get('respiratory_rate', 16),
                        'spo2': p_vitals.get('spo2', 98),
                        'temperature': p_vitals.get('temperature', 37.0),
                        'pain_score': p_vitals.get('pain_score', 5),
                    })
                    st.session_state['monitoring_patient'] = pid
                    st.success(f"✓ Patient admitted as {pid}. Switch to **📈 Continuous Monitor** tab →")

    else:
        st.markdown("""
        <div style="text-align:center; padding: 4rem 2rem;">
            <p style="font-size:4rem; margin-bottom:1rem;">🏥</p>
            <h2 style="color:#e2e8f0; font-family:'Inter',sans-serif; font-weight:600;">Ready for Patient Triage</h2>
            <p style="color:#64748b; font-size:1.1rem; max-width:500px; margin:1rem auto;">
                Enter patient information in the sidebar and click <strong style="color:#3b82f6;">Run Triage</strong> to activate the 9-agent pipeline.
            </p>
            <div style="display:flex; justify-content:center; gap:1.5rem; margin-top:3rem; flex-wrap:wrap;">
                <div class="metric-card" style="min-width:110px;"><div class="metric-value" style="font-size:1.5rem;">🧠</div><div class="metric-label">NLP</div></div>
                <div class="metric-card" style="min-width:110px;"><div class="metric-value" style="font-size:1.5rem;">🩻</div><div class="metric-label">DenseNet</div></div>
                <div class="metric-card" style="min-width:110px;"><div class="metric-value" style="font-size:1.5rem;">📊</div><div class="metric-label">XGBoost</div></div>
                <div class="metric-card" style="min-width:110px;"><div class="metric-value" style="font-size:1.5rem;">👥</div><div class="metric-label">KNN</div></div>
                <div class="metric-card" style="min-width:110px;"><div class="metric-value" style="font-size:1.5rem;">🏥</div><div class="metric-label">A*</div></div>
                <div class="metric-card" style="min-width:110px;"><div class="metric-value" style="font-size:1.5rem;">📚</div><div class="metric-label">RAG</div></div>
                <div class="metric-card" style="min-width:110px;"><div class="metric-value" style="font-size:1.5rem;">📈</div><div class="metric-label">Trend</div></div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: CONTINUOUS MONITOR
# ══════════════════════════════════════════════════════════════════════════════
with tab_monitor:
    trend_agent = load_trend_agent()
    patients = trend_agent.get_patients()
    
    if not patients:
        st.markdown("""
        <div style="text-align:center; padding: 4rem 2rem;">
            <p style="font-size:3rem; margin-bottom:1rem;">📈</p>
            <h2 style="color:#e2e8f0; font-family:'Inter',sans-serif; font-weight:600;">No Patients Being Monitored</h2>
            <p style="color:#64748b; font-size:1rem; max-width:450px; margin:1rem auto;">
                Triage a patient in the <strong style="color:#3b82f6;">Triage tab</strong> first, then click 
                <strong style="color:#8b5cf6;">"Admit & Start Monitoring"</strong> to begin continuous observation.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Patient selector
        patient_options = {f"{p['patient_id']} | {p['age']}y {p['gender']} | {p['chief_complaint'][:35]} | ESI-{p['initial_esi']}": p['patient_id'] for p in patients}
        selected_label = st.selectbox("Select Patient", list(patient_options.keys()))
        selected_pid = patient_options[selected_label]
        patient_info = trend_agent.get_patient(selected_pid)
        
        # Patient Info Banner
        st.markdown(f"""
        <div class="section-card" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem;">
            <div>
                <span style="color:#94a3b8;font-size:0.75rem;">PATIENT</span><br>
                <span style="color:#e2e8f0;font-size:1.1rem;font-weight:700;">{patient_info['patient_id']}</span>
            </div>
            <div>
                <span style="color:#94a3b8;font-size:0.75rem;">AGE/SEX</span><br>
                <span style="color:#e2e8f0;">{patient_info['age']}y {patient_info['gender']}</span>
            </div>
            <div>
                <span style="color:#94a3b8;font-size:0.75rem;">COMPLAINT</span><br>
                <span style="color:#e2e8f0;">{patient_info['chief_complaint'][:45]}</span>
            </div>
            <div>
                <span style="color:#94a3b8;font-size:0.75rem;">INITIAL ESI</span><br>
                <span style="color:#f97316;font-weight:700;font-size:1.1rem;">ESI-{patient_info['initial_esi']}</span>
            </div>
            <div>
                <span style="color:#94a3b8;font-size:0.75rem;">DEPARTMENT</span><br>
                <span style="color:#06b6d4;">{patient_info['admission_dept']}</span>
            </div>
            <div>
                <span style="color:#94a3b8;font-size:0.75rem;">ADMITTED</span><br>
                <span style="color:#e2e8f0;">{patient_info['admitted_at'][:16]}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Controls
        ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4, ctrl_col5 = st.columns(5)
        with ctrl_col1:
            sim_deteriorate = st.button("⚠️ Sim Deterioration", key="sim_det")
        with ctrl_col2:
            sim_scenario = st.selectbox("Scenario", ["septic_shock", "respiratory_failure", "cardiac_decompensation"], key="scenario", label_visibility="collapsed")
        with ctrl_col3:
            sim_recover = st.button("✅ Sim Recovery", key="sim_rec")
        with ctrl_col4:
            reset_data = st.button("🗑️ Reset Data", key="reset")
        with ctrl_col5:
            st.button("🔄 Refresh", key="refresh")
        
        if sim_deteriorate:
            trend_agent.simulate_deterioration(selected_pid, sim_scenario)
            st.rerun()
        if sim_recover:
            trend_agent.simulate_recovery(selected_pid)
            st.rerun()
        if reset_data:
            trend_agent.clear_patient_data(selected_pid)
            trend_agent.add_reading(selected_pid, {
                'heart_rate': 88, 'systolic_bp': 118, 'diastolic_bp': 72,
                'respiratory_rate': 18, 'spo2': 96, 'temperature': 37.4, 'pain_score': 5
            })
            st.rerun()
        
        # Manual Vital Update
        with st.expander("📝 Manual Vital Update", expanded=False):
            mu_col1, mu_col2, mu_col3, mu_col4 = st.columns(4)
            with mu_col1:
                m_hr = st.number_input("HR", 30, 250, 88, key="m_hr")
                m_sbp = st.number_input("SBP", 50, 300, 118, key="m_sbp")
            with mu_col2:
                m_dbp = st.number_input("DBP", 20, 200, 72, key="m_dbp")
                m_rr = st.number_input("RR", 5, 60, 18, key="m_rr")
            with mu_col3:
                m_spo2 = st.number_input("SpO2", 50, 100, 96, key="m_spo2")
                m_temp = st.number_input("Temp", 34.0, 42.0, 37.4, key="m_temp", step=0.1)
            with mu_col4:
                m_pain = st.number_input("Pain", 0, 10, 5, key="m_pain")
                if st.button("Submit Reading", key="submit_reading"):
                    trend_agent.add_reading(selected_pid, {
                        'heart_rate': m_hr, 'systolic_bp': m_sbp, 'diastolic_bp': m_dbp,
                        'respiratory_rate': m_rr, 'spo2': m_spo2, 'temperature': m_temp, 'pain_score': m_pain
                    })
                    st.rerun()
        
        # Run Analysis
        analysis = trend_agent.analyze(selected_pid)
        
        if analysis['status'] == 'collecting':
            st.info(f"📊 {analysis['message']} Click 'Sim Deterioration' to add test readings.")
        else:
            # Alert Banner
            alert_level = analysis['alert_level']
            alert_msgs = analysis.get('alert_messages', [])
            
            if alert_level == 'CRITICAL':
                st.markdown(f"""
                <div class="alert-critical">
                    <div style="display:flex;align-items:center;gap:0.8rem;">
                        <span style="font-size:1.8rem;">🚨</span>
                        <div>
                            <p style="color:#fca5a5;font-weight:700;font-size:1.1rem;margin:0;">CRITICAL DETERIORATION DETECTED</p>
                            <p style="color:#fca5a5;font-size:0.85rem;margin:0.3rem 0 0 0;">{'<br>'.join(alert_msgs)}</p>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            elif alert_level == 'WARNING':
                st.markdown(f"""
                <div class="alert-warning">
                    <div style="display:flex;align-items:center;gap:0.8rem;">
                        <span style="font-size:1.8rem;">⚠️</span>
                        <div>
                            <p style="color:#fcd34d;font-weight:700;font-size:1.1rem;margin:0;">WARNING: Concerning Trends</p>
                            <p style="color:#fcd34d;font-size:0.85rem;margin:0.3rem 0 0 0;">{'<br>'.join(alert_msgs)}</p>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            elif alert_level == 'CAUTION':
                st.markdown(f"""
                <div class="alert-warning" style="border-color:#fb923c;">
                    <div style="display:flex;align-items:center;gap:0.8rem;">
                        <span style="font-size:1.5rem;">👁️</span>
                        <div>
                            <p style="color:#fdba74;font-weight:600;margin:0;">CAUTION: Mild trends detected</p>
                            <p style="color:#fdba74;font-size:0.85rem;margin:0.3rem 0 0 0;">{'<br>'.join(alert_msgs)}</p>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="alert-stable">
                    <div style="display:flex;align-items:center;gap:0.8rem;">
                        <span style="font-size:1.5rem;">✅</span>
                        <div>
                            <p style="color:#86efac;font-weight:600;margin:0;">STABLE: No significant deterioration</p>
                            <p style="color:#86efac;font-size:0.85rem;margin:0.3rem 0 0 0;">{'<br>'.join(alert_msgs)}</p>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # ESI Suggestion
            esi_sug = analysis.get('esi_suggestion')
            if esi_sug and esi_sug['action'] == 'UPGRADE':
                st.markdown(f"""
                <div class="red-flag-badge" style="font-size:0.9rem;padding:0.8rem 1.2rem;">
                    📊 <strong>Trend Agent recommends:</strong> Upgrade ESI-{esi_sug['from_esi']} → ESI-{esi_sug['to_esi']} | {esi_sug['reason']}
                </div>
                """, unsafe_allow_html=True)
            
            # Trend Statistics
            trends = analysis['trends']
            st_col1, st_col2, st_col3, st_col4 = st.columns(4)
            
            hr_slope = trends['heart_rate']['slope_per_hour']
            hr_color = '#ef4444' if hr_slope > 5 else ('#22c55e' if hr_slope < -2 else '#94a3b8')
            with st_col1:
                st.markdown(f'<div class="trend-stat"><div class="trend-stat-value" style="color:{hr_color};">{"↑" if hr_slope > 0 else "↓"} {abs(hr_slope):.1f} bpm/hr</div><div class="trend-stat-label">Heart Rate Trend</div></div>', unsafe_allow_html=True)
            
            bp_slope = trends['systolic_bp']['slope_per_hour']
            bp_color = '#ef4444' if bp_slope < -5 else ('#22c55e' if bp_slope > 2 else '#94a3b8')
            with st_col2:
                st.markdown(f'<div class="trend-stat"><div class="trend-stat-value" style="color:{bp_color};">{"↑" if bp_slope > 0 else "↓"} {abs(bp_slope):.1f} mmHg/hr</div><div class="trend-stat-label">Blood Pressure Trend</div></div>', unsafe_allow_html=True)
            
            spo2_slope = trends['spo2']['slope_per_hour']
            spo2_color = '#ef4444' if spo2_slope < -2 else ('#22c55e' if spo2_slope > 0.5 else '#94a3b8')
            with st_col3:
                st.markdown(f'<div class="trend-stat"><div class="trend-stat-value" style="color:{spo2_color};">{"↑" if spo2_slope > 0 else "↓"} {abs(spo2_slope):.1f} %/hr</div><div class="trend-stat-label">SpO2 Trend</div></div>', unsafe_allow_html=True)
            
            si_current = trends['shock_index']['current']
            si_color = '#ef4444' if si_current > 1.0 else ('#f97316' if si_current > 0.8 else '#22c55e')
            with st_col4:
                st.markdown(f'<div class="trend-stat"><div class="trend-stat-value" style="color:{si_color};">{si_current:.2f}</div><div class="trend-stat-label">Shock Index (HR/SBP)</div></div>', unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # ─── Plotly Charts ────────────────────────────────────────────────
            values = analysis['values']
            n_readings = analysis['readings_count']
            x_actual = list(range(1, n_readings + 1))
            x_labels = [f"R{i}" for i in x_actual]
            x_predicted = [n_readings + 1, n_readings + 2]
            x_pred_labels = [f"P{i}" for i in [1, 2]]
            all_x = x_labels + x_pred_labels
            
            chart_layout = dict(
                plot_bgcolor='rgba(26,35,50,0.8)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94a3b8', family='Inter', size=11),
                margin=dict(l=50, r=30, t=45, b=40),
                xaxis=dict(gridcolor='rgba(30,41,59,0.5)'),
                yaxis=dict(gridcolor='rgba(30,41,59,0.5)'),
                height=270,
                legend=dict(orientation='h', y=1.15, font=dict(size=10)),
            )
            
            # Heart Rate
            fig_hr = go.Figure()
            fig_hr.add_trace(go.Scatter(x=x_labels, y=values['heart_rate'], mode='lines+markers',
                name='Actual HR', line=dict(color='#06b6d4', width=3), marker=dict(size=7)))
            fig_hr.add_trace(go.Scatter(x=x_labels, y=trends['heart_rate']['trend_line'], mode='lines',
                name='Trend (Linear Reg)', line=dict(color='#8b5cf6', width=2, dash='dash')))
            fig_hr.add_trace(go.Scatter(x=x_pred_labels, y=[trends['heart_rate']['predicted_next'], trends['heart_rate']['predicted_next2']],
                mode='lines+markers', name='Predicted', line=dict(color='#ef4444', width=2, dash='dot'), marker=dict(size=10, symbol='x')))
            fig_hr.add_hline(y=130, line_dash="dot", line_color="rgba(239,68,68,0.4)", annotation_text="Tachy")
            fig_hr.update_layout(title="❤️ Heart Rate (bpm)", **chart_layout)
            
            # Blood Pressure
            fig_bp = go.Figure()
            fig_bp.add_trace(go.Scatter(x=x_labels, y=values['systolic_bp'], mode='lines+markers',
                name='Systolic', line=dict(color='#06b6d4', width=3), marker=dict(size=7)))
            fig_bp.add_trace(go.Scatter(x=x_labels, y=values['diastolic_bp'], mode='lines+markers',
                name='Diastolic', line=dict(color='#a78bfa', width=2), marker=dict(size=5)))
            fig_bp.add_trace(go.Scatter(x=x_labels, y=trends['systolic_bp']['trend_line'], mode='lines',
                name='SBP Trend', line=dict(color='#f97316', width=2, dash='dash')))
            fig_bp.add_trace(go.Scatter(x=x_pred_labels, y=[trends['systolic_bp']['predicted_next'], trends['systolic_bp']['predicted_next2']],
                mode='lines+markers', name='SBP Predicted', line=dict(color='#ef4444', width=2, dash='dot'), marker=dict(size=10, symbol='x')))
            fig_bp.add_hline(y=90, line_dash="dot", line_color="rgba(239,68,68,0.4)", annotation_text="Shock")
            fig_bp.update_layout(title="🩸 Blood Pressure (mmHg)", **chart_layout)
            
            # SpO2
            fig_spo2 = go.Figure()
            fig_spo2.add_trace(go.Scatter(x=x_labels, y=values['spo2'], mode='lines+markers',
                name='SpO2', line=dict(color='#06b6d4', width=3), marker=dict(size=7)))
            fig_spo2.add_trace(go.Scatter(x=x_labels, y=trends['spo2']['trend_line'], mode='lines',
                name='Trend', line=dict(color='#8b5cf6', width=2, dash='dash')))
            fig_spo2.add_trace(go.Scatter(x=x_pred_labels, y=[trends['spo2']['predicted_next'], trends['spo2']['predicted_next2']],
                mode='lines+markers', name='Predicted', line=dict(color='#ef4444', width=2, dash='dot'), marker=dict(size=10, symbol='x')))
            fig_spo2.add_hline(y=92, line_dash="dot", line_color="rgba(239,68,68,0.4)", annotation_text="Hypoxia")
            fig_spo2.update_layout(title="🫁 SpO2 (%)", **chart_layout)
            
            # Shock Index
            fig_si = go.Figure()
            fig_si.add_trace(go.Scatter(x=x_labels, y=values['shock_index'], mode='lines+markers',
                name='Shock Index', line=dict(color='#f97316', width=3), marker=dict(size=7)))
            fig_si.add_trace(go.Scatter(x=x_labels, y=trends['shock_index']['trend_line'], mode='lines',
                name='Trend', line=dict(color='#8b5cf6', width=2, dash='dash')))
            fig_si.add_hline(y=1.0, line_dash="dot", line_color="rgba(239,68,68,0.5)", annotation_text="Critical")
            fig_si.add_hline(y=0.7, line_dash="dot", line_color="rgba(34,197,94,0.4)", annotation_text="Normal")
            fig_si.update_layout(title="⚡ Shock Index (HR/SBP)", **chart_layout)
            
            # 2x2 chart grid
            chart_c1, chart_c2 = st.columns(2)
            with chart_c1:
                st.plotly_chart(fig_hr, use_container_width=True)
                st.plotly_chart(fig_spo2, use_container_width=True)
            with chart_c2:
                st.plotly_chart(fig_bp, use_container_width=True)
                st.plotly_chart(fig_si, use_container_width=True)
            
            # Detailed Analysis Table
            st.markdown('<div class="section-card"><div class="section-title">📊 Linear Regression Breakdown</div>', unsafe_allow_html=True)
            vital_names = {
                'heart_rate': ('Heart Rate', 'bpm'), 'systolic_bp': ('Systolic BP', 'mmHg'),
                'spo2': ('SpO2', '%'), 'respiratory_rate': ('Resp Rate', '/min'), 'temperature': ('Temperature', '°C'),
            }
            for key, (name, unit) in vital_names.items():
                t = trends[key]
                bad_rising = key in ('heart_rate', 'respiratory_rate', 'temperature')
                bad_falling = key in ('systolic_bp', 'spo2')
                if t['direction'] == 'rising' and bad_rising:
                    icon = '🔴↑'
                elif t['direction'] == 'falling' and bad_falling:
                    icon = '🔴↓'
                elif t['direction'] == 'falling' and bad_rising:
                    icon = '🟢↓'
                elif t['direction'] == 'rising' and bad_falling:
                    icon = '🟢↑'
                else:
                    icon = '⚪→'
                st.markdown(f'<div class="finding-row"><span style="color:#e2e8f0;min-width:130px;">{icon} {name}</span><span style="color:#94a3b8;">Slope: {t["slope_per_hour"]:+.2f} {unit}/hr</span><span style="color:#06b6d4;">Now: {t["current"]:.1f}</span><span style="color:#f97316;">Next: {t["predicted_next"]:.1f}</span><span style="color:#64748b;">R²={t["r_squared"]:.2f}</span></div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # History
            with st.expander("📋 All Readings", expanded=False):
                readings = trend_agent.get_readings(selected_pid)
                if readings:
                    import pandas as pd
                    df = pd.DataFrame(readings)
                    df = df[['timestamp', 'heart_rate', 'systolic_bp', 'diastolic_bp', 'spo2', 'respiratory_rate', 'temperature', 'pain_score']]
                    df.columns = ['Time', 'HR', 'SBP', 'DBP', 'SpO2', 'RR', 'Temp', 'Pain']
                    df['Time'] = df['Time'].apply(lambda x: x[11:19] if len(x) > 19 else x)
                    st.dataframe(df, use_container_width=True)
