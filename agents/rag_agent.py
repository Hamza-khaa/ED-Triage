"""
RAG Agent — Retrieval-Augmented Generation for Clinical Recommendations
Uses FAISS for vector search + Google Gemini for response generation.

Pipeline:
  Patient State (ICD codes, ESI, findings) 
    → Build query
    → FAISS retrieves top-k relevant guidelines
    → Gemini generates personalized recommendation
    → Structured output for triage report
"""

import json
import os
import numpy as np
from google import genai

try:
    import faiss
except ImportError:
    faiss = None


class RAGAgent:
    """
    Clinical Protocol Recommendation Agent.
    Retrieves relevant guidelines and generates actionable treatment recommendations.
    """

    def __init__(self, guidelines_path='data/clinical_guidelines.json', api_key=None):
        # Configure Gemini (new SDK)
        self.api_key = api_key or os.environ.get('GEMINI_API_KEY', '')
        if self.api_key:
            self.client = genai.Client(api_key=self.api_key)
        else:
            self.client = None
            print("WARNING: No Gemini API key. RAG agent will use fallback (no LLM generation).")

        # Load guidelines
        with open(guidelines_path, 'r') as f:
            self.guidelines = json.load(f)

        # Build FAISS index
        self._build_index()
        print("✓ RAG Agent initialized (FAISS + Gemini)")

    def _build_index(self):
        """Build FAISS vector index from clinical guidelines. Uses cache to avoid re-embedding."""
        self.texts = []
        self.metadata = []

        for g in self.guidelines:
            text = f"{g['condition']} {' '.join(g['icd_codes'])} ESI {g['esi_range']} {g['guideline']}"
            self.texts.append(text)
            self.metadata.append(g)

        cache_path = 'data/rag_embeddings_cache.npy'

        # Try loading cached embeddings
        if os.path.exists(cache_path) and faiss:
            try:
                embeddings_np = np.load(cache_path)
                dimension = embeddings_np.shape[1]
                self.index = faiss.IndexFlatIP(dimension)
                faiss.normalize_L2(embeddings_np)
                self.index.add(embeddings_np)
                self.use_faiss = True
                print(f"  Loaded cached embeddings ({embeddings_np.shape[0]} docs)")
                return
            except Exception as e:
                print(f"  Cache load failed: {e}, regenerating...")

        # Generate embeddings via API
        if self.client and faiss:
            try:
                embeddings = []
                print(f"  Embedding {len(self.texts)} guidelines via Gemini API...")
                for i, text in enumerate(self.texts):
                    result = self.client.models.embed_content(
                        model='gemini-embedding-001',
                        contents=text
                    )
                    embeddings.append(result.embeddings[0].values)
                    if (i + 1) % 5 == 0:
                        print(f"    {i+1}/{len(self.texts)} done")

                embeddings_np = np.array(embeddings, dtype=np.float32)

                # Save cache
                np.save(cache_path, embeddings_np)
                print(f"  Saved embeddings cache to {cache_path}")

                dimension = embeddings_np.shape[1]
                self.index = faiss.IndexFlatIP(dimension)
                faiss.normalize_L2(embeddings_np)
                self.index.add(embeddings_np)
                self.use_faiss = True
            except Exception as e:
                print(f"  FAISS index build failed: {e}. Using keyword fallback.")
                self.use_faiss = False
        else:
            self.use_faiss = False

    def process(self, state: dict) -> dict:
        """
        Main agent method. Retrieves guidelines and generates recommendations.
        """
        # Build search query from patient state
        query = self._build_query(state)

        # Retrieve relevant guidelines
        retrieved = self._retrieve(query, state, top_k=3)

        # Generate recommendation using Gemini
        recommendation = self._generate_recommendation(state, retrieved)

        return {
            'rag_recommendation': recommendation,
            'rag_sources': [r['source'] for r in retrieved],
            'rag_guidelines_used': [r['id'] for r in retrieved],
            'agents_completed': state.get('agents_completed', []) + ['rag']
        }

    def _build_query(self, state):
        """Build a search query from patient state."""
        parts = []

        # Chief complaint
        cc = state.get('chief_complaint', '')
        if cc:
            parts.append(cc)

        # ICD codes
        icd_codes = state.get('icd_codes', [])
        for icd in icd_codes[:3]:
            parts.append(f"{icd['name']} {icd['code']}")

        # ESI level
        esi = state.get('esi_level')
        if esi:
            parts.append(f"ESI-{esi}")

        # Imaging findings
        imaging = state.get('imaging_results')
        if imaging and imaging.get('findings'):
            for f in imaging['findings'][:2]:
                parts.append(f['pathology'])

        # Red flags
        red_flags = state.get('red_flags', [])
        if red_flags:
            parts.append("red flag critical")

        return ' '.join(parts)

    def _retrieve(self, query, state, top_k=3):
        """Retrieve top-k relevant guidelines using FAISS or keyword fallback."""
        if self.use_faiss and self.client:
            try:
                # Embed query
                result = self.client.models.embed_content(
                    model='gemini-embedding-001',
                    contents=query
                )
                query_embedding = np.array([result.embeddings[0].values], dtype=np.float32)
                faiss.normalize_L2(query_embedding)

                # Search
                distances, indices = self.index.search(query_embedding, top_k)

                retrieved = []
                for idx in indices[0]:
                    if idx < len(self.metadata):
                        retrieved.append(self.metadata[idx])
                return retrieved
            except Exception as e:
                print(f"FAISS search failed: {e}. Using keyword fallback.")
                return self._keyword_fallback(state, top_k)
        else:
            return self._keyword_fallback(state, top_k)

    def _keyword_fallback(self, state, top_k=3):
        """Fallback: match guidelines by ICD codes and ESI level."""
        icd_codes = [icd['code'] for icd in state.get('icd_codes', [])]
        esi = state.get('esi_level', 3)
        chief = state.get('chief_complaint', '').lower()

        scored = []
        for g in self.guidelines:
            score = 0
            # ICD code match
            for code in g['icd_codes']:
                if code in icd_codes:
                    score += 10
            # ESI range match
            if g['esi_range'][0] <= esi <= g['esi_range'][1]:
                score += 5
            # Keyword match in condition name
            if g['condition'].lower() in chief:
                score += 8
            # Check symptoms text
            symptoms = state.get('symptoms_text', '').lower()
            if g['condition'].lower() in symptoms:
                score += 3

            if score > 0:
                scored.append((score, g))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    def _generate_recommendation(self, state, retrieved):
        """Use Gemini to generate a personalized recommendation from retrieved guidelines."""
        if not retrieved:
            return {
                'summary': 'No matching clinical guidelines found.',
                'actions': [],
                'medications': [],
                'investigations': [],
                'disposition': 'Clinical judgment required.',
                'generated': False
            }

        # Build context from retrieved guidelines
        context_parts = []
        for g in retrieved:
            context_parts.append(f"[{g['condition']}] ({g['source']}): {g['guideline']}")
        context = '\n\n'.join(context_parts)

        # Patient summary
        patient_summary = self._build_patient_summary(state)

        if self.client:
            try:
                prompt = f"""You are an emergency medicine clinical decision support system.
Based on the patient presentation and relevant clinical guidelines, provide a structured treatment recommendation.

PATIENT:
{patient_summary}

RELEVANT GUIDELINES:
{context}

Provide your recommendation in this exact format:
SUMMARY: (one sentence clinical impression and plan)
IMMEDIATE ACTIONS: (numbered list of what to do NOW)
MEDICATIONS: (specific drugs with doses)
INVESTIGATIONS: (tests to order)
DISPOSITION: (admit/discharge/observe and where)
CAUTION: (important warnings or contraindications)

Be specific with drug names and doses. Be concise."""

                response = self.client.models.generate_content(
                    model='gemini-2.0-flash',
                    contents=prompt
                )
                recommendation_text = response.text

                # Parse structured response
                return self._parse_llm_response(recommendation_text, retrieved)

            except Exception as e:
                print(f"Gemini generation failed: {e}. Using guideline text directly.")
                return self._fallback_recommendation(retrieved, state)
        else:
            return self._fallback_recommendation(retrieved, state)

    def _build_patient_summary(self, state):
        """Build a concise patient summary for the LLM prompt."""
        parts = []
        parts.append(f"Age: {state.get('patient_age', '?')}, Gender: {state.get('patient_gender', '?')}")
        parts.append(f"Chief Complaint: {state.get('chief_complaint', 'N/A')}")
        parts.append(f"ESI Level: {state.get('esi_level', '?')}")

        vitals = state.get('vitals', {})
        if vitals:
            parts.append(f"Vitals: HR={vitals.get('heart_rate','?')}, BP={vitals.get('systolic_bp','?')}/{vitals.get('diastolic_bp','?')}, SpO2={vitals.get('spo2','?')}%, Temp={vitals.get('temperature','?')}, RR={vitals.get('respiratory_rate','?')}")

        icd_codes = state.get('icd_codes', [])
        if icd_codes:
            codes_str = ', '.join([f"{c['name']} ({c['code']})" for c in icd_codes[:3]])
            parts.append(f"ICD Codes: {codes_str}")

        red_flags = state.get('red_flags', [])
        if red_flags:
            parts.append(f"Red Flags: {', '.join(red_flags)}")

        imaging = state.get('imaging_results')
        if imaging:
            parts.append(f"Imaging: {imaging.get('summary', 'N/A')}")

        return '\n'.join(parts)

    def _parse_llm_response(self, text, retrieved):
        """Parse the structured LLM response into a dict."""
        sections = {
            'summary': '',
            'actions': [],
            'medications': [],
            'investigations': [],
            'disposition': '',
            'caution': ''
        }

        current_section = None
        for line in text.split('\n'):
            line = line.strip()
            if not line:
                continue

            upper = line.upper()
            if upper.startswith('SUMMARY:'):
                current_section = 'summary'
                sections['summary'] = line.split(':', 1)[1].strip()
            elif upper.startswith('IMMEDIATE ACTIONS:'):
                current_section = 'actions'
            elif upper.startswith('MEDICATIONS:'):
                current_section = 'medications'
            elif upper.startswith('INVESTIGATIONS:'):
                current_section = 'investigations'
            elif upper.startswith('DISPOSITION:'):
                current_section = 'disposition'
                sections['disposition'] = line.split(':', 1)[1].strip()
            elif upper.startswith('CAUTION:'):
                current_section = 'caution'
                sections['caution'] = line.split(':', 1)[1].strip()
            elif current_section in ('actions', 'medications', 'investigations'):
                # Strip numbering
                cleaned = line.lstrip('0123456789.-) ')
                if cleaned:
                    sections[current_section].append(cleaned)
            elif current_section == 'disposition' and not sections['disposition']:
                sections['disposition'] = line
            elif current_section == 'caution' and not sections['caution']:
                sections['caution'] = line

        sections['sources'] = [g['source'] for g in retrieved]
        sections['generated'] = True
        return sections

    def _fallback_recommendation(self, retrieved, state):
        """Fallback when Gemini is unavailable — return guideline text directly."""
        if not retrieved:
            return {
                'summary': 'No matching guidelines.',
                'actions': [],
                'medications': [],
                'investigations': [],
                'disposition': 'Clinical judgment required.',
                'generated': False
            }

        primary = retrieved[0]
        return {
            'summary': f"Matched protocol: {primary['condition']} ({primary['source']})",
            'actions': [primary['guideline']],
            'medications': [],
            'investigations': [],
            'disposition': 'See guideline above.',
            'sources': [g['source'] for g in retrieved],
            'generated': False
        }
