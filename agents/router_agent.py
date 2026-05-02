class RouterAgent:
    """Conditional routing agent that decides which specialist agents to invoke.
    
    Routing Strategy:
      P1 (Critical)  → Fast-track: imaging(if available) → risk_scoring → referral
                        SKIPS: KNN (ESI-1 can't be upgraded), RAG (no time), Audit (act first)
      P2 (Emergent)  → Full minus RAG: imaging → risk_scoring → KNN → reconciliation → referral → audit
                        SKIPS: RAG (speed matters, but still need validation)
      P3 (Standard)  → Full pipeline: all agents run for maximum diagnostic information
    """
    
    def process(self, state: dict) -> dict:
        urgency_flag = state.get('urgency_flag', 'P3')
        uploaded_files = state.get('uploaded_files', [])
        vitals = state.get('vitals', {})
        
        # Determine available data
        has_vitals = bool(vitals)
        has_imaging = False
        if uploaded_files:
            for f in uploaded_files:
                if any(ext in f.lower() for ext in ['.dcm', '.png', '.jpg', '.jpeg']):
                    has_imaging = True
                    break
        
        # Build agent activation map based on urgency
        agents_to_run = {}
        skipped_agents = {}
        
        if urgency_flag == 'P1':
            # FAST-TRACK: Only essential agents — every second counts
            if has_imaging:
                agents_to_run['imaging'] = 'X-ray uploaded, check for critical findings'
            if has_vitals:
                agents_to_run['risk_scoring'] = 'Predict ESI from vitals (critical path)'
            agents_to_run['referral'] = 'Route to resuscitation/ICU immediately'
            agents_to_run['audit'] = 'Safety validation (ESI vs urgency, confidence, referral checks)'
            # Skip non-essential agents
            skipped_agents['similar_patient'] = 'P1 fast-track: ESI-1 cannot be upgraded further by KNN'
            skipped_agents['rag'] = 'P1 fast-track: no time for treatment generation'
            
        elif urgency_flag == 'P2':
            # URGENT: Full validation but skip slow RAG generation
            if has_imaging:
                agents_to_run['imaging'] = 'X-ray uploaded, assess findings'
            if has_vitals:
                agents_to_run['risk_scoring'] = 'Predict ESI from vitals'
            agents_to_run['similar_patient'] = 'KNN validation of ESI prediction'
            agents_to_run['referral'] = 'Find optimal department pathway'
            agents_to_run['audit'] = 'Cross-validate for contradictions'
            # Skip slow agents
            skipped_agents['rag'] = 'P2 urgent: defer treatment plan to save time'
            
        else:
            # P3 STANDARD: Full pipeline — patient is stable, maximize information
            if has_imaging:
                agents_to_run['imaging'] = 'X-ray uploaded, full analysis'
            if has_vitals:
                agents_to_run['risk_scoring'] = 'Predict ESI from vitals'
            agents_to_run['similar_patient'] = 'KNN validation of ESI prediction'
            agents_to_run['referral'] = 'Find optimal department pathway'
            agents_to_run['audit'] = 'Cross-validate for contradictions'
            agents_to_run['rag'] = 'Generate evidence-based treatment plan'
        
        return {
            'routing_decision': {
                'urgency': urgency_flag,
                'agents_to_run': agents_to_run,
                'skipped_agents': skipped_agents,
                'total_agents_active': len(agents_to_run),
                'mode': 'fast-track' if urgency_flag == 'P1' else ('urgent' if urgency_flag == 'P2' else 'standard'),
            },
            'agents_completed': state.get('agents_completed', []) + ['router']
        }
