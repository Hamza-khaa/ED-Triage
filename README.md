# Agentic Clinical Intelligence Partner

This is my ai-ml semester project. It's a multi-agent system that helps with emergency department triage and patient monitoring for hospitals and clinics .

## What it does

The system takes in a patient's info (vitals, symptoms, labs, x-ray if available) and runs it through 9 AI agents in sequence to produce a triage decision (ESI level 1-5). After triage, it can also continuously monitor admitted patients and detect if they're getting worse over time.

## Agents

- **Intake Agent** — reads symptoms, matches ICD-10 codes using fuzzy matching, detects red flags
- **Router Agent** — decides which agents to skip based on urgency (P1 patients skip slow agents)
- **Risk Scoring Agent** — XGBoost model (300 trees) trained on ~87K ED encounters, predicts ESI level
- **Similar Patient Agent** — KNN with Ball Tree, finds 5 most similar historical patients
- **Cluster Agent** — K-Means (5 clusters) assigns patient to a clinical profile
- **Imaging Agent** — DenseNet-121 pretrained on CheXpert, analyzes chest x-rays + GradCAM heatmap
- **Referral Agent** — A* search over 11 Islamabad hospitals to find nearest with required specialty
- **Audit Agent** — checks for contradictions between agents, flags for human review if needed
- **RAG Agent** — retrieves clinical guidelines with FAISS, generates treatment plan via Gemini

There's also a **Trend Agent** for the monitoring tab that fits linear regression on vitals over time and alerts if slopes cross clinical thresholds.

## Tech stack

- Python, Streamlit, Plotly
- XGBoost, scikit-learn, FAISS
- PyTorch + torchxrayvision (DenseNet-121)
- Google Gemini API (gemini-2.0-flash + embeddings)
- SQLite for monitoring data
- RapidFuzz for ICD-10 matching

## How to run

```
pip install -r requirements.txt
```

Set your Gemini API key:
```
$env:GEMINI_API_KEY = "your-key-here"
```

Then:
```
streamlit run app.py
```

## Dataset

esi_dataset.csv — 87,234 emergency department encounters with vitals, labs, demographics and ESI levels assigned by triage nurses.

## Model accuracy

- XGBoost ESI prediction: **89.97% accuracy**, 87.54% weighted F1
- KNN agreement used to override XGBoost when 4/5 neighbors agree on a more urgent level
- DenseNet-121: pretrained, published AUC 0.86 across 18 pathologies

## Project structure

```
app.py                  — Streamlit dashboard (2 tabs: Triage + Monitor)
agents/
  graph.py              — orchestrator that runs the pipeline
  intake_agent.py       — NLP + ICD-10 matching
  router_agent.py       — conditional routing
  risk_scoring_agent.py — XGBoost classifier
  similar_patient_agent.py — KNN search
  cluster_agent.py      — K-Means profiling
  imaging_agent.py      — DenseNet-121 + GradCAM
  referral_agent.py     — A* hospital routing
  audit_agent.py        — safety cross-validation
  rag_agent.py          — FAISS + Gemini recommendations
  trend_agent.py        — linear regression monitoring
  state.py              — shared state schema
data/
  esi_dataset.csv       — training data
  hospitals.json        — hospital database
  clinical_guidelines.json — RAG knowledge base
models/weights/         — trained model files
```

## Notes

- The monitoring tab uses simulated data for demo purposes (you can click "Sim Deterioration" to see the charts react)
- ESI upgrade suggestions in the monitor are recommendations only, they don't auto-modify anything
- The system is meant as a decision support tool, not a replacement for clinical judgment
```
