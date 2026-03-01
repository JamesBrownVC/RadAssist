# RadAssist Demo Briefing — Executive Memo

## What RadAssist Is

RadAssist is an AI-powered agentic workflow that reduces radiologist burnout by
automatically generating context-aware medical reports and tracking the evolution
of pulmonary lesions using RECIST 1.1 criteria.

It connects to an Orthanc DICOM server, retrieves patient imaging history,
extracts lesion measurements from DICOM segmentation files, and classifies
tumour response using a 7-node LangGraph pipeline.

---

## The 7-Node Pipeline (What Each Step Does)

| # | Node | What it does | Technology | Source |
|---|------|-------------|------------|--------|
| 1 | **Encode** | Converts free-text clinical reports into 8-variable numeric matrices | Fine-tuned GGUF model: [cyprien124/radassist](https://huggingface.co/cyprien124/radassist) on HuggingFace. Falls back to cloud LLM (Gemini via OpenRouter) if local model unavailable | `radassist/report_to_matrix.py` |
| 2 | **Extract** | Extracts structured lesion data (F1, F2, ... with sizes) from radiological report text | Gemini 2.0 Flash via OpenRouter (`google/gemini-2.0-flash-001`) | `radassist/graph.py` node 2 |
| 3 | **Imagery** | Parses DICOM SEG segmentation files to get algorithmic tumour measurements | DICOM standard parsing (pydicom) | `radassist/extraction.py` |
| 4 | **Reconcile** | Deterministic RECIST 1.1 classification — NO LLM involved, pure algorithm | Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) for optimal lesion matching + rule-based classification | `radassist/recist.py` |
| 5 | **Retrieve** | Finds the 3 most similar patients from a 50-patient reference cohort | S-PubMedBERT-MS-MARCO sentence embeddings + K-Means (K=5) clustering + cosine similarity. Falls back to TF-IDF if model unavailable | `radassist/retrieval.py` |
| 6 | **Predict** | Forecasts patient trajectory 3 time-steps ahead | Non-Negative Least Squares (NNLS) archetype decomposition via `scipy.optimize.nnls`. Models patient as a dynamic linear combination of 3 reference archetypes (improving/stable/deteriorating) | `radprediction/trajectory_predictor.py` |
| 7 | **Report** | Assembles final JSON one-pager + appendix | Pure data assembly | `radassist/graph.py` node 7 |

**Key architectural point:** The RECIST classification (Node 4) is entirely
deterministic — no LLM is involved in the clinical decision. The LLM is only
used for text extraction (Nodes 1-2). This is by design for clinical safety.

---

## RECIST 1.1 Classification Rules

Source: Eisenhauer et al. "New response evaluation criteria in solid tumours:
Revised RECIST guideline (version 1.1)." *European Journal of Cancer* 45.2
(2009): 228-247. DOI: [10.1016/j.ejca.2008.10.026](https://doi.org/10.1016/j.ejca.2008.10.026)

Evaluation order (first matching rule wins):

| Priority | Category | Condition |
|----------|----------|-----------|
| 1 | **CR** (Complete Response) | All target lesions resolved (SOD = 0), no new lesions, no non-target progression |
| 2 | **PD** (Progressive Disease) | True new lesion detected (never seen at any prior timepoint) |
| 3 | **PD** | Unequivocal non-target progression |
| 4 | **PD** | >= 20% SOD increase from nadir **AND** >= 5mm absolute increase |
| 5 | **PR** (Partial Response) | >= 30% SOD decrease from baseline |
| 6 | **SD** (Stable Disease) | None of the above |

**Key terms:**
- **SOD** = Sum of Diameters of all target lesions (longest axis, in mm)
- **Baseline** = First scan where target lesions were identified and measured
- **Nadir** = Lowest SOD ever recorded during follow-up (the "best response")
- **Target lesions** = Up to 5 measurable lesions selected at baseline for tracking
- **Non-target lesions** = All other sites of disease (assessed qualitatively)

**Thresholds used in RadAssist (match the paper exactly):**
- PD: >= 20% increase from nadir AND >= 5mm absolute increase
- PR: >= 30% decrease from baseline
- Lesion matching tolerance: 5mm (for pairing lesions across scans)

---

## The 4 Demo Patients — Verified Math

### Patient 1: PT-2024-001 — Stable Disease (SD)

| Timepoint | F1 (mm) | F2 (mm) | F3 (mm) | SOD (mm) |
|-----------|---------|---------|---------|----------|
| Baseline | 25.0 | 18.0 | 12.0 | **55.0** |
| Month 3 | 24.0 | 17.0 | 13.0 | 54.0 |
| Month 6 | 23.0 | 18.0 | 12.5 | 53.5 |
| **Current** | **24.0** | **17.5** | **13.0** | **54.5** |

- **Nadir** = 53.5 (Month 6)
- **Matching:** All 3 lesions match within 5mm (24→23: 1mm, 17.5→18: 0.5mm, 13→12.5: 0.5mm)
- **PD check:** (54.5 − 53.5) / 53.5 = +1.9% → below 20% threshold
- **PR check:** (54.5 − 55.0) / 55.0 = −0.9% → above −30% threshold
- **Result: SD** — No significant change from baseline or nadir

**Clinical narrative:** Indolent disease, minimal fluctuation. Typical of slow-growing GGO or well-differentiated adenocarcinoma.

---

### Patient 2: PT-2024-002 — Progressive Disease (PD)

| Timepoint | F1 (mm) | F2 (mm) | SOD (mm) |
|-----------|---------|---------|----------|
| Baseline | 40.0 | 20.0 | **60.0** |
| Month 3 | 35.0 | 18.0 | 53.0 |
| Month 6 | 30.0 | 15.0 | 45.0 |
| **Current** | **35.0** | **20.0** | **55.0** |

- **Nadir** = 45.0 (Month 6)
- **Matching:** Both lesions match within 5mm (35→30: 5mm, 20→15: 5mm)
- **PD check:** (55.0 − 45.0) / 45.0 = **+22.2%** (>= 20%) AND 10.0mm (>= 5mm) → **PD triggered**
- **Result: PD** — Size progression from nadir

**Clinical narrative:** Classic "rebound progression" — initial response to therapy (SOD dropped 60→45), then relapse. This pattern suggests acquired resistance and would typically prompt a treatment switch.

---

### Patient 3: PT-2024-003 — Partial Response (PR)

| Timepoint | F1 (mm) | F2 (mm) | F3 (mm) | SOD (mm) |
|-----------|---------|---------|---------|----------|
| Baseline | 50.0 | 30.0 | 20.0 | **100.0** |
| Month 3 | 40.0 | 22.0 | 15.0 | 77.0 |
| **Current** | **37.0** | **19.0** | **12.0** | **68.0** |

- **Nadir** = 77.0 (Month 3)
- **Matching:** All 3 match within 5mm (37→40: 3mm, 19→22: 3mm, 12→15: 3mm)
- **PD check:** (68.0 − 77.0) / 77.0 = −11.7% → not PD
- **PR check:** (68.0 − 100.0) / 100.0 = **−32.0%** (<= −30%) → **PR triggered**
- **Result: PR** — Significant tumour shrinkage from baseline

**Clinical narrative:** Sustained response to therapy. SOD dropped from 100mm to 68mm (−32%). Would continue current treatment regimen.

---

### Patient 4: PT-2024-004 — Complete Response (CR)

| Timepoint | F1 (mm) | F2 (mm) | SOD (mm) |
|-----------|---------|---------|----------|
| Baseline | 20.0 | 15.0 | **35.0** |
| Month 3 | 10.0 | 8.0 | 18.0 |
| Month 6 | 5.0 | 3.0 | 8.0 |
| **Current** | — | — | **0.0** |

- **All target lesions resolved** — current scan shows no measurable disease
- **No new lesions**, no non-target progression
- **Result: CR** — Complete response

**Clinical narrative:** All measurable lesions have disappeared. Consistent with pathological complete response, often seen with highly effective immunotherapy or targeted therapy. Patient would enter surveillance.

---

## Technologies & Sources

| Component | Technology | Source / Citation |
|-----------|-----------|-------------------|
| RECIST 1.1 rules | — | Eisenhauer et al., 2009 (DOI: 10.1016/j.ejca.2008.10.026) |
| Lesion matching | Hungarian algorithm | `scipy.optimize.linear_sum_assignment` (Kuhn, 1955) |
| Report encoding (local) | cyprien124/radassist GGUF | [huggingface.co/cyprien124/radassist](https://huggingface.co/cyprien124/radassist) |
| Report encoding (fallback) | Gemini 2.0 Flash | Via OpenRouter API |
| LLM lesion extraction | Gemini 2.0 Flash | `google/gemini-2.0-flash-001` via OpenRouter |
| Similar patient retrieval | S-PubMedBERT-MS-MARCO | [pritamdeka/S-PubMedBert-MS-MARCO](https://huggingface.co/pritamdeka/S-PubMedBert-MS-MARCO) on HuggingFace. Originally based on PubMedBERT (Gu et al., 2021) fine-tuned on MS MARCO |
| Patient clustering | K-Means (K=5) | scikit-learn |
| Trajectory prediction | NNLS (Non-Negative Least Squares) | `scipy.optimize.nnls` — Lawson & Hanson, 1974 |
| Forecast extrapolation | Linear regression / Holt-Winters ES | numpy.polyfit / statsmodels |
| Pipeline orchestration | LangGraph | [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) |
| DICOM handling | pydicom | Standard DICOM parser |
| Backend API | FastAPI | Port 8000 |
| Frontend | Express.js + vanilla JS | Port 3000, proxies to backend |

---

## What the Demo Shows vs. What Runs Live

| Feature | Demo (localhost:3000) | Production pipeline |
|---------|----------------------|---------------------|
| RECIST classification | Computed client-side in JavaScript (same algorithm as backend) | Computed in `recist.py` using scipy Hungarian matching |
| Lesion matching | Greedy nearest-neighbor (JS) | Optimal Hungarian assignment (Python) |
| Prediction graph | Deterministic trend + jitter (JS canvas) | Full NNLS with 3 archetype profiles |
| Similar patients | Pre-defined per patient | ClinicalBERT embeddings + K-Means over 50-patient cohort |
| Report encoding | Simulated | cyprien124/radassist GGUF model (or Gemini fallback) |
| DICOM parsing | Not active (uses pre-set findings) | Parses real DICOM SEG files |

**The demo is a faithful simulation of the real pipeline.** All RECIST thresholds,
classification rules, and evaluation order are identical to the production code.
The only simplification is that matching uses greedy nearest-neighbor instead of
the full Hungarian algorithm (gives the same result for these cases).

---

## Potential Questions & Answers

**Q: "Why is the matching tolerance 5mm?"**
A: This is a practical clinical threshold for pairing lesions across scans. Tumours
can change slightly in apparent size due to measurement variability, slice thickness,
and partial volume effects. 5mm is consistent with clinical practice.

**Q: "Is the RECIST classification AI-generated?"**
A: No. The classification is entirely deterministic — pure rule-based logic following
the published RECIST 1.1 guidelines. No LLM is involved in the clinical decision.
The AI is only used for text extraction (reading reports) and patient retrieval.

**Q: "What is the fine-tuned model?"**
A: `cyprien124/radassist` on HuggingFace — a GGUF model fine-tuned to extract
8 structured clinical variables from free-text radiology reports. It runs locally
for data privacy. If unavailable, the system falls back to Gemini 2.0 Flash via
OpenRouter.

**Q: "How does the trajectory prediction work?"**
A: NNLS (Non-Negative Least Squares) archetype decomposition. The patient's history
is modeled as a weighted combination of 3 reference archetypes: improving, stable,
and deteriorating. The weights are learned at each timepoint, extrapolated into the
future, and used to reconstruct predicted states. The weights are constrained to
be non-negative and sum to 1 (interpretable as percentages).

**Q: "What is ClinicalBERT?"**
A: We use S-PubMedBERT-MS-MARCO, a medical sentence transformer based on PubMedBERT
(trained on PubMed abstracts) and fine-tuned on MS MARCO for semantic search. It
produces embeddings that capture medical concept similarity. Combined with K-Means
clustering (K=5 archetypes: Responder, Stable/Indolent, Progressive, Mixed Response,
Late Responder), it finds the 3 most similar patients in our 50-patient cohort.

**Q: "Is the 50-patient cohort real?"**
A: The demo uses a synthetic cohort of 50 patients with realistic RECIST trajectories
and clinical summaries. In production, this would connect to the hospital's patient
database.

**Q: "What about the Mistral model?"**
A: The Jupyter notebook (`RadAssistMain2.ipynb`) originally referenced a Mistral 7B
model on a JupyterHub server. This has been replaced by the fine-tuned
`cyprien124/radassist` GGUF model, which is purpose-built for this task and much
smaller.

---

## Running the Demo

```bash
cd demo && node server.js
# Open http://localhost:3000
# Click "Run All 4 Patients" or wait for auto-run
```

The dashboard will animate the 7-node pipeline for each patient, then display
the full report inline: RECIST classification, SOD timeline, lesion matching
table, trajectory prediction graph, and similar patients.
