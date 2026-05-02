import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.intake_agent import IntakeAgent
from agents.risk_scoring_agent import RiskScoringAgent
from agents.similar_patient_agent import SimilarPatientAgent
from agents.cluster_agent import ClusterAgent
from agents.referral_agent import ReferralAgent
from agents.router_agent import RouterAgent
from agents.audit_agent import AuditAgent
from agents.imaging_agent import ImagingAgent
from agents.rag_agent import RAGAgent
import time
import json


class TriageOrchestrator:
    """LangGraph-style sequential orchestrator for the multi-agent triage system."""
    
    def __init__(self):
        print("Initializing Agentic Clinical Intelligence Partner...")
        self.intake = IntakeAgent()
        self.router = RouterAgent()
        self.risk = RiskScoringAgent()
        self.knn = SimilarPatientAgent()
        self.cluster = ClusterAgent()
        self.referral = ReferralAgent()
        self.audit = AuditAgent()
        self.imaging = ImagingAgent()
        self.rag = RAGAgent()
        print("All agents loaded.\n")
    
    def run(self, patient_input: dict) -> dict:
        start_time = time.time()
        
        # Initialize state
        state = {
            'session_id': f"session_{int(time.time())}",
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'patient_age': patient_input.get('age', 50),
            'patient_gender': patient_input.get('gender', 'M'),
            'vitals': patient_input.get('vitals', {}),
            'labs': patient_input.get('labs', {}),
            'symptoms_text': patient_input.get('symptoms', ''),
            'chief_complaint': patient_input.get('chief_complaint', ''),
            'uploaded_files': patient_input.get('files', []),
            'agents_completed': [],
            'agent_trace': [],  # Track each agent's execution for flow visualization
        }
        
        def run_agent(name, agent, state):
            """Run an agent and record its execution trace."""
            t0 = time.time()
            out = agent.process(state)
            elapsed = int((time.time() - t0) * 1000)
            state.update(out)
            state['agent_trace'].append({
                'agent': name,
                'status': 'completed',
                'latency_ms': elapsed,
            })
            return state
        
        # ── Step 1: Intake Agent (always runs) ────────────────────────────────
        state = run_agent('intake', self.intake, state)
        
        # ── Step 2: Router Agent (always runs — decides what comes next) ──────
        state = run_agent('router', self.router, state)
        
        # ── Get routing decision ──────────────────────────────────────────────
        routing = state.get('routing_decision', {})
        active_agents = routing.get('agents_to_run', {})
        skipped = routing.get('skipped_agents', {})
        
        # Record skipped agents in trace
        for agent_name, reason in skipped.items():
            state['agent_trace'].append({
                'agent': agent_name,
                'status': 'skipped',
                'latency_ms': 0,
                'skip_reason': reason,
            })
        
        # ── Step 3: Imaging Agent (only if router activated it) ───────────────
        if 'imaging' in active_agents:
            state = run_agent('imaging', self.imaging, state)
        
        # ── Step 4: Risk Scoring Agent (only if router activated it) ──────────
        if 'risk_scoring' in active_agents:
            state = run_agent('risk_scoring', self.risk, state)
        
        # ── Step 5: Similar Patient / KNN (only if router activated it) ───────
        if 'similar_patient' in active_agents:
            state = run_agent('similar_patient', self.knn, state)
            
            # ── Step 5b: ESI Reconciliation (KNN vs XGBoost) ──────────────────
            # SAFETY: Only adjust toward MORE urgent (lower ESI), never downgrade
            similar_patients = state.get('similar_patients', [])
            if similar_patients:
                knn_esis = [p['esi_level'] for p in similar_patients]
                knn_majority = max(set(knn_esis), key=knn_esis.count)
                knn_agreement = knn_esis.count(knn_majority) / len(knn_esis)
                esi = state.get('esi_level', 3)
                if knn_agreement >= 0.8 and knn_majority < esi and abs(knn_majority - esi) == 1:
                    state['esi_level'] = knn_majority
                    state['risk_color'] = {1:'red',2:'orange',3:'yellow',4:'green',5:'blue'}[knn_majority]
                    esi_labels = {1:'Resuscitation',2:'Emergent',3:'Urgent',4:'Less Urgent',5:'Non-Urgent'}
                    state['risk_explanation'] = f"ESI-{knn_majority} ({esi_labels[knn_majority]}): Reconciled (KNN {knn_agreement*100:.0f}% agreement overrides XGBoost ESI-{esi})"
                    state['agent_trace'].append({
                        'agent': 'reconciliation',
                        'status': 'completed',
                        'latency_ms': 0,
                        'detail': f'KNN override: ESI-{esi} → ESI-{knn_majority}'
                    })
                else:
                    state['agent_trace'].append({
                        'agent': 'reconciliation',
                        'status': 'completed',
                        'latency_ms': 0,
                        'detail': 'No override needed'
                    })
        
        # ── Step 5c: K-Means Cluster Profiling (runs alongside KNN) ─────────
        if 'similar_patient' in active_agents:
            state = run_agent('cluster', self.cluster, state)
        
        # ── Step 6: Referral Agent (only if router activated it) ──────────────
        if 'referral' in active_agents:
            state = run_agent('referral', self.referral, state)
        
        # ── Step 7: Audit Agent (only if router activated it) ─────────────────
        if 'audit' in active_agents:
            state = run_agent('audit', self.audit, state)
        
        # ── Step 8: RAG Agent (only if router activated it) ───────────────────
        if 'rag' in active_agents:
            state = run_agent('rag', self.rag, state)
        
        # Compute total latency
        elapsed_ms = int((time.time() - start_time) * 1000)
        state['total_latency_ms'] = elapsed_ms
        
        return state
    
    def format_report(self, state: dict) -> str:
        lines = []
        lines.append("=" * 70)
        lines.append("  AGENTIC CLINICAL INTELLIGENCE PARTNER - TRIAGE REPORT")
        lines.append("=" * 70)
        lines.append(f"  Session: {state['session_id']}")
        lines.append(f"  Time:    {state['timestamp']}")
        lines.append(f"  Latency: {state['total_latency_ms']}ms")
        lines.append("")
        
        # Patient Info
        lines.append(f"  Patient: {state['patient_age']}y {state['patient_gender']}")
        lines.append(f"  Chief Complaint: {state.get('chief_complaint', 'N/A')}")
        lines.append("")
        
        # Risk Assessment
        lines.append(f"  {'='*50}")
        lines.append(f"  ESI LEVEL: {state.get('esi_level', '?')} ({state.get('risk_color', '').upper()})")
        lines.append(f"  {state.get('risk_explanation', '')}")
        lines.append(f"  {'='*50}")
        lines.append("")
        
        # ICD Codes
        lines.append("  ICD-10 Codes Matched:")
        for icd in state.get('icd_codes', [])[:5]:
            lines.append(f"    [{icd['code']}] {icd['name']} (conf: {icd['confidence']:.0%})")
        lines.append("")
        
        # Red Flags
        red_flags = state.get('red_flags', [])
        if red_flags:
            lines.append(f"  RED FLAGS ({len(red_flags)}):")
            for rf in red_flags:
                lines.append(f"    * {rf}")
            lines.append("")
        
        # Imaging Results
        imaging = state.get('imaging_results')
        if imaging:
            lines.append("  IMAGING ANALYSIS (DenseNet-121 + CLAHE + GradCAM):")
            lines.append(f"    Summary: {imaging.get('summary', 'N/A')}")
            lines.append(f"    Severity Score: {imaging.get('overall_severity', 0)}/4")
            lines.append(f"    Findings:")
            for f in imaging.get('findings', [])[:5]:
                lines.append(f"      {f['pathology']:25s} | conf: {f['confidence']:.3f} | {f['severity']}")
            if imaging.get('gradcam_path'):
                lines.append(f"    GradCAM: {imaging['gradcam_path']}")
            lines.append("")
        
        # KNN Evidence
        lines.append(f"  KNN Evidence: {state.get('evidence_summary', 'N/A')}")
        lines.append("  Similar Patients:")
        for p in state.get('similar_patients', [])[:3]:
            lines.append(f"    #{p['rank']}: ESI-{p['esi_level']} (sim={p['similarity']:.2f}) - {p['chief_complaint']}")
        lines.append("")
        
        # Referral
        ref = state.get('referral', {})
        if ref:
            lines.append(f"  Referral (A* Haversine):")
            lines.append(f"    Hospital: {ref.get('hospital_name', ref.get('destination', '?'))}")
            dist = ref.get('distance_km', 0)
            eta = ref.get('eta_minutes', 0)
            if dist > 0:
                lines.append(f"    Distance: {dist} km (~{eta} min)")
            else:
                lines.append(f"    Managed at clinic")
            lines.append(f"    Routing: {ref.get('urgency_routing', '?')}")
            lines.append("")
        
        # Audit
        conflicts = state.get('conflicts', [])
        lines.append(f"  Audit: {len(conflicts)} conflicts found")
        if conflicts:
            for c in conflicts:
                lines.append(f"    [{c['severity']}] {c['type']}: {c['detail']}")
        if state.get('requires_human_review'):
            lines.append("    >>> REQUIRES HUMAN REVIEW <<<")
        lines.append("")
        
        # Feature importances
        lines.append("  Top Risk Features:")
        for fi in state.get('feature_importances', [])[:5]:
            lines.append(f"    {fi['feature']:20s} | {fi['importance']:.4f}")
        lines.append("")
        
        # RAG Recommendations
        rag = state.get('rag_recommendation')
        if rag:
            lines.append("  CLINICAL RECOMMENDATIONS (RAG + Gemini):")
            lines.append(f"    {rag.get('summary', 'N/A')}")
            lines.append("")
            if rag.get('actions'):
                lines.append("    Immediate Actions:")
                for i, action in enumerate(rag['actions'][:5], 1):
                    lines.append(f"      {i}. {action}")
                lines.append("")
            if rag.get('medications'):
                lines.append("    Medications:")
                for med in rag['medications'][:5]:
                    lines.append(f"      - {med}")
                lines.append("")
            if rag.get('investigations'):
                lines.append("    Investigations:")
                for inv in rag['investigations'][:5]:
                    lines.append(f"      - {inv}")
                lines.append("")
            if rag.get('disposition'):
                lines.append(f"    Disposition: {rag['disposition']}")
            if rag.get('caution'):
                lines.append(f"    CAUTION: {rag['caution']}")
            lines.append("")
            sources = state.get('rag_sources', [])
            if sources:
                lines.append("    Sources:")
                for s in sources:
                    lines.append(f"      - {s}")
            lines.append("")
        
        lines.append(f"  Agents Run: {' -> '.join(state.get('agents_completed', []))}")
        lines.append("=" * 70)
        
        return "\n".join(lines)


if __name__ == '__main__':
    orchestrator = TriageOrchestrator()
    
    # Test Case: Critical cardiac patient
    patient = {
        'age': 62,
        'gender': 'M',
        'chief_complaint': 'Crushing chest pain radiating to left arm',
        'symptoms': 'Diaphoresis, shortness of breath, nausea, started 30 min ago',
        'vitals': {
            'heart_rate': 110,
            'systolic_bp': 85,
            'diastolic_bp': 55,
            'respiratory_rate': 24,
            'spo2': 91,
            'temperature': 37.2,
            'pain_score': 9,
        },
        'labs': {
            'troponin': 2.5,
            'bnp': 450,
            'lactate': 3.2,
            'creatinine': 1.4,
            'wbc': 12.0,
            'hemoglobin': 13.0,
            'platelet_count': 220,
            'sodium': 138,
            'potassium': 4.2,
            'glucose': 180,
            'inr': 1.1,
        },
        'files': [],
    }
    
    result = orchestrator.run(patient)
    report = orchestrator.format_report(result)
    print(report)
