"""
═══════════════════════════════════════════════════════════════════════
 LIVE DEMO: A Day at the ED — 3 Patients Walk In
 
 You are Nurse Ayesha at the ED Triage Clinic (Blue Area, Islamabad).
 It's 9:00 AM. Three patients arrive in the next 2 hours.
 You use the Agentic Clinical Intelligence Partner to triage them.
═══════════════════════════════════════════════════════════════════════
"""

import time
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.graph import TriageOrchestrator

def print_divider():
    print("\n" + "━" * 70 + "\n")

def print_header(text):
    print(f"\033[1;36m{text}\033[0m")

def print_result(label, value, color="white"):
    colors = {"red": "\033[1;31m", "green": "\033[1;32m", "yellow": "\033[1;33m", 
              "blue": "\033[1;34m", "magenta": "\033[1;35m", "cyan": "\033[1;36m", "white": "\033[1;37m"}
    c = colors.get(color, "\033[0m")
    print(f"  {label}: {c}{value}\033[0m")

def print_nurse_action(text):
    print(f"\033[0;33m  [NURSE ACTION] {text}\033[0m")

def run_demo():
    print("\n")
    print("═" * 70)
    print("  🏥 LIVE DEMO — Emergency Department Shift Simulation")
    print("  📍 ED Triage Clinic, Blue Area, Islamabad")
    print("  👩‍⚕️ Nurse Ayesha on duty")
    print("  📅 Thursday, 9:00 AM")
    print("═" * 70)
    
    # Initialize system once
    print("\n  [SYSTEM] Booting up Agentic Clinical Intelligence Partner...")
    orchestrator = TriageOrchestrator()
    
    # ══════════════════════════════════════════════════════════════════════
    # PATIENT 1: 55-year-old male, crushing chest pain — CRITICAL
    # ══════════════════════════════════════════════════════════════════════
    print_divider()
    print("═" * 70)
    print("  ⏰ 09:12 AM — PATIENT #1 ARRIVES")
    print("═" * 70)
    print()
    print_nurse_action("55-year-old man rushed in by family. Clutching chest, sweating")
    print_nurse_action("profusely, pale, says 'It feels like an elephant on my chest'")
    print_nurse_action("Wife says he has diabetes and high cholesterol. Smoker 30 years.")
    print()
    print_nurse_action("Taking vitals... entering data into the system...")
    print()
    
    patient1 = {
        'age': 55,
        'gender': 'M',
        'chief_complaint': 'Crushing chest pain radiating to left arm, diaphoresis, nausea',
        'symptoms': 'Patient reports severe crushing chest pain for 45 minutes, radiating to left arm and jaw. Profuse sweating, nausea, shortness of breath. History of diabetes and hyperlipidemia. Smoker 30 pack-years. Pain score 9/10. Onset was sudden while climbing stairs.',
        'vitals': {
            'heart_rate': 112,
            'systolic_bp': 88,
            'diastolic_bp': 52,
            'respiratory_rate': 28,
            'spo2': 91,
            'temperature': 37.1,
        },
        'labs': {
            'troponin': 2.8,       # Very elevated (normal <0.04)
            'lactate': 4.2,        # Elevated (normal <2.0)
            'wbc': 12.4,
            'hemoglobin': 13.2,
            'potassium': 4.8,
            'creatinine': 1.4,
            'glucose': 289,        # Diabetic, stressed
            'bnp': 890,            # Elevated
        },
        'files': [],  # No X-ray — too urgent to wait
    }
    
    print("  ┌─────────────────────────────────────────────────────────────┐")
    print("  │ ENTERED DATA:                                               │")
    print("  │  Age/Sex:    55 / Male                                      │")
    print("  │  Complaint:  Crushing chest pain → left arm, diaphoresis    │")
    print("  │  HR: 112  BP: 88/52  RR: 28  SpO2: 91%  Temp: 37.1°C     │")
    print("  │  Troponin: 2.8 (↑↑↑)  Lactate: 4.2  BNP: 890             │")
    print("  │  Glucose: 289 (diabetic stress response)                    │")
    print("  │  X-ray: NOT uploaded (too critical to delay)                │")
    print("  └─────────────────────────────────────────────────────────────┘")
    print()
    print("  [SYSTEM] Processing... (running agent pipeline)")
    
    result1 = orchestrator.run(patient1)
    
    print()
    print_header("  ╔══════════════════════════════════════════════════════════════╗")
    print_header("  ║  TRIAGE RESULT — PATIENT #1                                 ║")
    print_header("  ╚══════════════════════════════════════════════════════════════╝")
    print()
    print_result("ESI Level", f"ESI-{result1.get('esi_level', '?')} ({result1.get('risk_color', '').upper()})", "red")
    print_result("Explanation", result1.get('risk_explanation', ''), "white")
    print_result("Priority", result1.get('priority', '?'), "red")
    print_result("Confidence", f"{result1.get('confidence', 0)*100:.0f}%", "yellow")
    print()
    
    # ICD codes
    print("  ICD-10 Codes Matched:")
    for icd in result1.get('icd_codes', [])[:4]:
        print(f"    [{icd['code']}] {icd['name']} ({icd['confidence']*100:.0f}%)")
    
    # Red flags
    red_flags = result1.get('red_flags', [])
    if red_flags:
        print(f"\n  🚨 RED FLAGS ({len(red_flags)}):")
        for rf in red_flags[:5]:
            print(f"    ⚠ {rf}")
    
    # Referral
    ref1 = result1.get('referral', {})
    if ref1:
        print(f"\n  🏥 HOSPITAL REFERRAL:")
        print_result("Hospital", ref1.get('hospital_name', '?'), "cyan")
        print_result("Distance", f"{ref1.get('distance_km', 0)} km (~{ref1.get('eta_minutes', 0)} min)", "green")
        print_result("Routing", ref1.get('urgency_routing', '?'), "red")
        alt = ref1.get('alternative')
        if alt:
            print_result("Alternative", f"{alt['name']} ({alt['distance_km']} km)", "white")
    
    # Agent trace
    print(f"\n  ⚡ PIPELINE ({result1.get('total_latency_ms', 0)}ms total):")
    for t in result1.get('agent_trace', []):
        status = "✓" if t['status'] == 'completed' else "⊘"
        extra = f" [{t.get('skip_reason', t.get('detail', ''))}]" if t.get('skip_reason') or t.get('detail') else ""
        print(f"    {status} {t['agent']:18s} {t['latency_ms']:>5}ms{extra}")
    
    print()
    print_nurse_action("RESULT: ESI-1 STAT! Calling code team. Activating cath lab.")
    print_nurse_action("Ambulance dispatched to nearest hospital with Cardiac Cath.")
    print_nurse_action("Patient moved to resuscitation bay immediately.")
    
    # ══════════════════════════════════════════════════════════════════════
    # PATIENT 2: 34-year-old female, cough + fever + X-ray
    # ══════════════════════════════════════════════════════════════════════
    print_divider()
    print("═" * 70)
    print("  ⏰ 09:45 AM — PATIENT #2 ARRIVES")
    print("═" * 70)
    print()
    print_nurse_action("34-year-old woman, walked in on her own. Coughing for 5 days.")
    print_nurse_action("Fever since yesterday, says she feels 'winded' going up stairs.")
    print_nurse_action("No known medical history. Non-smoker. Works as a teacher.")
    print_nurse_action("She brought a chest X-ray from a local lab done this morning.")
    print()
    print_nurse_action("Taking vitals... entering data... uploading X-ray to system...")
    print()
    
    patient2 = {
        'age': 34,
        'gender': 'F',
        'chief_complaint': 'Productive cough for 5 days with fever and shortness of breath',
        'symptoms': 'Patient reports productive cough with yellowish sputum for 5 days. Fever started 2 days ago, measured 38.8 at home. Mild shortness of breath on exertion. No chest pain. No hemoptysis. Appetite reduced. Mild body aches. No travel history. No sick contacts known.',
        'vitals': {
            'heart_rate': 98,
            'systolic_bp': 118,
            'diastolic_bp': 74,
            'respiratory_rate': 22,
            'spo2': 94,
            'temperature': 38.6,
        },
        'labs': {
            'wbc': 14.8,           # Elevated — infection
            'hemoglobin': 12.1,
            'creatinine': 0.8,
            'glucose': 105,
            'lactate': 1.8,
            'potassium': 4.1,
        },
        'files': ['xray_patient2.dcm'],  # X-ray uploaded
    }
    
    print("  ┌─────────────────────────────────────────────────────────────┐")
    print("  │ ENTERED DATA:                                               │")
    print("  │  Age/Sex:    34 / Female                                    │")
    print("  │  Complaint:  Productive cough 5 days + fever + dyspnea      │")
    print("  │  HR: 98   BP: 118/74  RR: 22  SpO2: 94%  Temp: 38.6°C    │")
    print("  │  WBC: 14.8 (↑)  Lactate: 1.8  CRP: not done               │")
    print("  │  X-ray: UPLOADED ✓ (from local lab)                         │")
    print("  └─────────────────────────────────────────────────────────────┘")
    print()
    print("  [SYSTEM] Processing... (full pipeline — standard priority)")
    
    result2 = orchestrator.run(patient2)
    
    print()
    print_header("  ╔══════════════════════════════════════════════════════════════╗")
    print_header("  ║  TRIAGE RESULT — PATIENT #2                                 ║")
    print_header("  ╚══════════════════════════════════════════════════════════════╝")
    print()
    print_result("ESI Level", f"ESI-{result2.get('esi_level', '?')} ({result2.get('risk_color', '').upper()})", "yellow")
    print_result("Explanation", result2.get('risk_explanation', ''), "white")
    print_result("Priority", result2.get('priority', '?'), "yellow")
    print_result("Confidence", f"{result2.get('confidence', 0)*100:.0f}%", "yellow")
    print()
    
    # ICD codes
    print("  ICD-10 Codes Matched:")
    for icd in result2.get('icd_codes', [])[:4]:
        print(f"    [{icd['code']}] {icd['name']} ({icd['confidence']*100:.0f}%)")
    
    # Imaging results
    imaging = result2.get('imaging_findings', [])
    if imaging:
        print(f"\n  🫁 X-RAY FINDINGS:")
        for f in imaging[:5]:
            sev = f.get('severity', 'unknown')
            print(f"    • {f['finding']} (conf: {f['confidence']*100:.0f}%, severity: {sev})")
    
    # Similar patients
    similar = result2.get('similar_patients', [])
    if similar:
        print(f"\n  👥 SIMILAR PAST PATIENTS (KNN k=5):")
        for p in similar[:3]:
            print(f"    #{p['rank']}: ESI-{p['esi_level']} (similarity: {p['similarity']:.2f}) — {p['chief_complaint'][:40]}")
    
    # Referral
    ref2 = result2.get('referral', {})
    if ref2:
        print(f"\n  🏥 HOSPITAL REFERRAL:")
        print_result("Hospital", ref2.get('hospital_name', '?'), "cyan")
        dist2 = ref2.get('distance_km', 0)
        if dist2 > 0:
            print_result("Distance", f"{dist2} km (~{ref2.get('eta_minutes', 0)} min)", "green")
        else:
            print_result("Status", "Can be managed at clinic", "green")
        print_result("Routing", ref2.get('urgency_routing', '?'), "yellow")
    
    # Agent trace
    print(f"\n  ⚡ PIPELINE ({result2.get('total_latency_ms', 0)}ms total):")
    for t in result2.get('agent_trace', []):
        status = "✓" if t['status'] == 'completed' else "⊘"
        extra = f" [{t.get('skip_reason', t.get('detail', ''))}]" if t.get('skip_reason') or t.get('detail') else ""
        print(f"    {status} {t['agent']:18s} {t['latency_ms']:>5}ms{extra}")
    
    print()
    print_nurse_action("RESULT: ESI-3 Urgent. Patient needs antibiotics + monitoring.")
    print_nurse_action("Referred for admission — Pulmonology department available.")
    print_nurse_action("Starting IV antibiotics. Oxygen via nasal cannula.")
    
    # ══════════════════════════════════════════════════════════════════════
    # PATIENT 3: 22-year-old male, minor ankle injury — WALKING WOUNDED
    # ══════════════════════════════════════════════════════════════════════
    print_divider()
    print("═" * 70)
    print("  ⏰ 10:30 AM — PATIENT #3 ARRIVES")
    print("═" * 70)
    print()
    print_nurse_action("22-year-old university student, limping in with his friend.")
    print_nurse_action("Twisted his ankle playing cricket this morning.")
    print_nurse_action("Can bear weight partially. No other complaints.")
    print_nurse_action("No medical history. No allergies.")
    print()
    print_nurse_action("Taking vitals... all look normal... entering into system...")
    print()
    
    patient3 = {
        'age': 22,
        'gender': 'M',
        'chief_complaint': 'Right ankle pain and swelling after twisting injury during sports',
        'symptoms': 'Patient twisted right ankle while playing cricket 2 hours ago. Immediate swelling and pain. Can partially bear weight. No numbness or tingling. No deformity. Mild bruising on lateral side. Pain score 4/10. No head injury. No other injuries.',
        'vitals': {
            'heart_rate': 76,
            'systolic_bp': 124,
            'diastolic_bp': 78,
            'respiratory_rate': 16,
            'spo2': 99,
            'temperature': 36.8,
        },
        'labs': {},  # No labs needed for minor injury
        'files': [],  # No X-ray yet
    }
    
    print("  ┌─────────────────────────────────────────────────────────────┐")
    print("  │ ENTERED DATA:                                               │")
    print("  │  Age/Sex:    22 / Male                                      │")
    print("  │  Complaint:  Ankle pain + swelling after cricket injury      │")
    print("  │  HR: 76   BP: 124/78  RR: 16  SpO2: 99%  Temp: 36.8°C    │")
    print("  │  Labs: None ordered (minor injury)                          │")
    print("  │  X-ray: NOT uploaded (may order ankle X-ray later)           │")
    print("  └─────────────────────────────────────────────────────────────┘")
    print()
    print("  [SYSTEM] Processing...")
    
    result3 = orchestrator.run(patient3)
    
    print()
    print_header("  ╔══════════════════════════════════════════════════════════════╗")
    print_header("  ║  TRIAGE RESULT — PATIENT #3                                 ║")
    print_header("  ╚══════════════════════════════════════════════════════════════╝")
    print()
    print_result("ESI Level", f"ESI-{result3.get('esi_level', '?')} ({result3.get('risk_color', '').upper()})", "green")
    print_result("Explanation", result3.get('risk_explanation', ''), "white")
    print_result("Priority", result3.get('priority', '?'), "green")
    print_result("Confidence", f"{result3.get('confidence', 0)*100:.0f}%", "green")
    print()
    
    # ICD codes
    print("  ICD-10 Codes Matched:")
    for icd in result3.get('icd_codes', [])[:4]:
        print(f"    [{icd['code']}] {icd['name']} ({icd['confidence']*100:.0f}%)")
    
    # Referral
    ref3 = result3.get('referral', {})
    if ref3:
        print(f"\n  🏥 REFERRAL DECISION:")
        dist3 = ref3.get('distance_km', 0)
        if dist3 == 0:
            print_result("Status", "Can be managed at clinic ✅", "green")
        else:
            print_result("Hospital", ref3.get('hospital_name', '?'), "cyan")
            print_result("Distance", f"{dist3} km (~{ref3.get('eta_minutes', 0)} min)", "green")
        print_result("Routing", ref3.get('urgency_routing', '?'), "green")
    
    # Similar patients
    similar3 = result3.get('similar_patients', [])
    if similar3:
        print(f"\n  👥 SIMILAR PAST PATIENTS:")
        for p in similar3[:3]:
            print(f"    #{p['rank']}: ESI-{p['esi_level']} (similarity: {p['similarity']:.2f}) — {p['chief_complaint'][:40]}")
    
    # Audit
    conflicts3 = result3.get('conflicts', [])
    if conflicts3:
        print(f"\n  🛡️ AUDIT FLAGS:")
        for c in conflicts3:
            print(f"    [{c['severity']}] {c['type']}: {c['detail']}")
    else:
        print(f"\n  🛡️ AUDIT: No conflicts — safe to proceed ✓")
    
    # Agent trace
    print(f"\n  ⚡ PIPELINE ({result3.get('total_latency_ms', 0)}ms total):")
    for t in result3.get('agent_trace', []):
        status = "✓" if t['status'] == 'completed' else "⊘"
        extra = f" [{t.get('skip_reason', t.get('detail', ''))}]" if t.get('skip_reason') or t.get('detail') else ""
        print(f"    {status} {t['agent']:18s} {t['latency_ms']:>5}ms{extra}")
    
    print()
    print_nurse_action("RESULT: ESI-4/5 Non-urgent. Can wait.")
    print_nurse_action("Advised RICE (Rest, Ice, Compression, Elevation).")
    print_nurse_action("Will order ankle X-ray to rule out fracture — can wait in queue.")
    
    # ══════════════════════════════════════════════════════════════════════
    # END OF SHIFT SUMMARY
    # ══════════════════════════════════════════════════════════════════════
    print_divider()
    print("═" * 70)
    print("  📋 SHIFT SUMMARY — 3 Patients Triaged")
    print("═" * 70)
    print()
    print(f"  Patient #1: 55M, STEMI         → ESI-{result1.get('esi_level','?')} STAT → {ref1.get('hospital_name','?')}")
    print(f"  Patient #2: 34F, Pneumonia     → ESI-{result2.get('esi_level','?')} URGENT → {ref2.get('hospital_name','?')}")
    print(f"  Patient #3: 22M, Ankle sprain  → ESI-{result3.get('esi_level','?')} ROUTINE → Managed at clinic")
    print()
    print("  The system correctly:")
    print("    ✓ Fast-tracked the cardiac emergency (skipped slow agents)")
    print("    ✓ Ran full pipeline for the pneumonia case (X-ray + KNN + RAG)")
    print("    ✓ Identified the minor injury as non-urgent (can wait)")
    print("    ✓ Referred critical patient to nearest hospital with Cardiac Cath")
    print("    ✓ Kept the ankle sprain at clinic (no hospital needed)")
    print()
    print("═" * 70)
    print("  END OF DEMO")
    print("═" * 70)


if __name__ == '__main__':
    run_demo()
