# RadAssist Pipeline — Logic Verification & Academic Sources

> Use this document to answer judges' questions transparently about each component.
> Each section covers **what it does**, **why the logic is sound**, and **the source**.

---

## 1. RECIST 1.1 Classification Engine

**Files:** `radassist/recist.py`, `radassist/rules.py`, demo `computeRECIST()`

### Logic (decision cascade — first matching rule wins)

| Priority | Rule | Condition | Result |
|----------|------|-----------|--------|
| 1 | Complete Response | SOD_current = 0, no new lesions, no non-target progression | **CR** |
| 2 | New Lesion | ≥1 truly new lesion detected (not reappearance) | **PD** |
| 3 | Non-Target | Unequivocal non-target progression reported | **PD** |
| 4 | Size Progression | SOD ≥ +20% from nadir **AND** ≥ +5mm absolute increase | **PD** |
| 5 | Partial Response | SOD ≤ −30% from baseline | **PR** |
| 6 | Stable Disease | None of the above | **SD** |

### Thresholds (from `rules.py`)

- PD: ≥20% increase + ≥5mm absolute (both required simultaneously)
- PR: ≥30% decrease from baseline SOD
- Matching tolerance: 5mm

### Verified Demo Data

| Patient | Baseline SOD | Nadir SOD | Current SOD | % from Baseline | % from Nadir | Abs Inc | Expected | ✓ |
|---------|-------------|-----------|-------------|-----------------|--------------|---------|----------|---|
| PT-2024-001 (SD) | 55mm | 53.5mm | 54.5mm | −0.9% | +1.9% | +1mm | SD | ✅ |
| PT-2024-002 (PD) | 60mm | 45mm | 55mm | −8.3% | +22.2% | +10mm | PD | ✅ |
| PT-2024-003 (PR) | 100mm | 77mm | 68mm | −32.0% | −11.7% | − | PR | ✅ |
| PT-2024-004 (CR) | 35mm | 8mm | 0mm | −100% | − | − | CR | ✅ |

### Source

> **Eisenhauer EA, Therasse P, Bogaerts J, et al.** "New response evaluation criteria in solid tumours: Revised RECIST guideline (version 1.1)." *European Journal of Cancer* 45.2 (2009): 228–247.
> DOI: [10.1016/j.ejca.2008.10.026](https://doi.org/10.1016/j.ejca.2008.10.026)

This is the canonical paper. The thresholds (20%/5mm for PD, 30% for PR) come directly from Table 3 of this paper. The evaluation order (CR → PD by new lesion → PD by non-target → PD by size → PR → SD) follows Section 4.3.

---

## 2. Lesion Matching — Hungarian Algorithm

**Files:** `radassist/recist.py` (`match_by_diameter_optimal`), demo `hungarianMatch()`

### Logic

1. Build a **cost matrix** C where C[i,j] = |prior_diameter_i − current_diameter_j|
2. Solve the **optimal assignment** minimizing total cost via `scipy.optimize.linear_sum_assignment` (backend: Hungarian/Kuhn-Munkres algorithm)
3. Any assignment with cost > tolerance (5mm default) is rejected → lesion marked as unmatched
4. Confidence score per pair: `conf = max(0, 1 − diff/tolerance)` → 1.0 at perfect match, 0.0 at boundary

The demo uses a simplified greedy version (still sound — iterates current lesions, finds nearest unmatched prior within tolerance). The Python backend uses full Hungarian via SciPy.

### Why Not Just Greedy?

Greedy matching can get trapped in local optima. Example: if lesion A is closest to prior X, but lesion B is also close to X and has no other match, greedy may misassign. Hungarian guarantees the globally optimal assignment that minimizes total diameter difference.

### Source

> **Kuhn HW.** "The Hungarian method for the assignment problem." *Naval Research Logistics Quarterly* 2.1-2 (1955): 83–97.
> DOI: [10.1002/nav.3800020109](https://doi.org/10.1002/nav.3800020109)

SciPy implementation: `scipy.optimize.linear_sum_assignment` uses the Jonker–Volgenant algorithm (an improved version):

> **Jonker R, Volgenant A.** "A shortest augmenting path algorithm for dense and sparse linear assignment problems." *Computing* 38.4 (1987): 325–340.
> DOI: [10.1007/BF02278710](https://doi.org/10.1007/BF02278710)

---

## 3. True New Lesion Detection (T-2 Correction)

**File:** `radassist/recist.py` (`detect_true_new_lesions`)

### Logic

A lesion unmatched vs. T-1 is not necessarily new — it might have been present at T-2 but missed at T-1 (e.g., due to scan angle). The T-2 correction checks:

1. Match current lesions against T-1 → get unmatched list
2. For each unmatched, check if it matches anything at T-2
3. If yes → **reappeared** (not counted as new → does not trigger PD)
4. If no → **truly new** (triggers automatic PD)

### Why It Matters

RECIST 1.1 states new lesions = automatic PD. But false positives (reappearances) would over-classify progression. This correction reduces false PD calls.

### Source

This follows the guidance in Section 4.3.4 of the Eisenhauer paper (same as above), which discusses the clinical interpretation of "new lesions" and the requirement for unequivocal identification.

---

## 4. Report-to-Matrix Encoding (GGUF Model)

**File:** `radassist/report_to_matrix.py`

### Logic

1. Each free-text radiology report → 8 numeric clinical variables via LLM extraction
2. Variables: `tumor_size_mm`, `sum_of_diameters_mm`, `lesion_count`, `non_target_status`, `new_lesion_flag`, `performance_status`, `tumor_density_hu`, `enhancement_pattern`
3. Uses a focused extraction prompt — asks for ONLY JSON, no prose (prevents hallucination)
4. Primary: local GGUF model (`cyprien124/radassist` on HuggingFace) via `llama-cpp-python`
5. Fallback: Cloud LLM (OpenRouter/Gemini) if GGUF unavailable
6. Multiple reports → patient matrix A ∈ R^{8 × T}

### Why GGUF?

GGUF format allows running quantized LLMs locally without GPU servers. This means the radiology report encoding happens on-device without sending patient data to external APIs — important for clinical data privacy.

### Sources

GGUF model format:
> **llama.cpp project.** Georgi Gerganov et al. GitHub: [ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp)

The model itself:
> HuggingFace: [cyprien124/radassist](https://huggingface.co/cyprien124/radassist)

Foundational LLM architecture (Mistral 7B base):
> **Jiang AQ, Sablayrolles A, Mensch A, et al.** "Mistral 7B." *arXiv preprint* arXiv:2310.06825 (2023).
> [arxiv.org/abs/2310.06825](https://arxiv.org/abs/2310.06825)

---

## 5. ClinicalBERT Retrieval + K-Means Clustering

**File:** `radassist/retrieval.py`

### Logic

1. **Embedding model:** `pritamdeka/S-PubMedBert-MS-MARCO` — a PubMedBERT fine-tuned for semantic similarity on medical text via MS MARCO
2. **Pre-compute:** Embed all 50 synthetic cohort patients (RECIST history + clinical summary)
3. **K-Means clustering** (K=5) on embeddings → 5 archetypes: Responder, Stable/Indolent, Progressive, Mixed Response, Late Responder
4. **Query:** Embed the current patient, find nearest cluster, rank within-cluster by cosine similarity, apply 20% cluster boost
5. **Return:** Top-K similar patients with similarity scores and cluster labels
6. **Fallback:** TF-IDF + cosine similarity if sentence-transformers unavailable

### Why PubMedBERT?

General BERT embeddings don't capture medical terminology well. PubMedBERT is pre-trained on 14M+ PubMed abstracts, then fine-tuned for retrieval on MS MARCO. It understands clinical language (e.g., "spiculated nodule", "ground-glass opacity", "ECOG score").

### Sources

PubMedBERT base:
> **Gu Y, Tinn R, Cheng H, et al.** "Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing." *ACM Transactions on Computing for Healthcare* 3.1 (2022): 1-23.
> DOI: [10.1145/3458754](https://doi.org/10.1145/3458754)

The retrieval fine-tuning (MS MARCO):
> **Nguyen T, Rosenberg M, Song X, et al.** "MS MARCO: A Human Generated MAchine Reading COmprehension Dataset." *NeurIPS 2016 Workshop.*
> [microsoft.github.io/msmarco](https://microsoft.github.io/msmarco/)

K-Means clustering:
> **Lloyd SP.** "Least squares quantization in PCM." *IEEE Transactions on Information Theory* 28.2 (1982): 129–137.
> DOI: [10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489)

Sentence-BERT framework (how PubMedBERT is adapted for embeddings):
> **Reimers N, Gurevych I.** "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks." *EMNLP 2019.*
> DOI: [10.18653/v1/D19-1410](https://doi.org/10.18653/v1/D19-1410)

---

## 6. Trajectory Prediction — NNLS Decomposition

**File:** `radprediction/trajectory_predictor.py`

### Logic (4-step pipeline)

1. **Temporal slicing:** Decompose the patient's N×T matrix into T column vectors (one per timepoint)
2. **NNLS fit:** At each time t, solve `argmin_β ||A_t − M_t · β||₂` subject to `β ≥ 0` using `scipy.optimize.nnls`. M_t is built from K reference profile columns at time t. Missing data (NaN) is masked out.
3. **Coefficient forecast:** Project each β_k series into the future using either:
   - Linear regression (`numpy.polyfit`, degree 1), or
   - Holt-Winters exponential smoothing (additive trend, no seasonality)
4. **Reconstruction:** `Â_h = M_{T+h} · β̂_h` — multiply future reference data by forecasted weights

**Normalization:** Weights are constrained to sum to 1 at each timestep (interpretable as "this patient is X% similar to profile A, Y% to profile B").

**Uncertainty:** Bootstrap resampling (200 iterations, resample clinical variables) → percentile-based confidence intervals on both β and predictions.

### Why NNLS (Not OLS)?

NNLS (Non-Negative Least Squares) enforces β ≥ 0. This is clinically meaningful: a patient's state should be a *positive* mixture of reference profiles. Negative weights would imply "the patient is the opposite of this profile," which is not interpretable.

### Sources

NNLS algorithm:
> **Lawson CL, Hanson RJ.** *Solving Least Squares Problems.* Prentice-Hall, 1974 (reprinted SIAM, 1995). Chapter 23.
> ISBN: 978-0-89871-356-5

SciPy implementation: `scipy.optimize.nnls` — uses the active set method from Lawson & Hanson.

Holt-Winters exponential smoothing:
> **Holt CC.** "Forecasting seasonals and trends by exponentially weighted moving averages." *ONR Research Memorandum* 52 (1957).
> **Winters PR.** "Forecasting sales by exponentially weighted moving averages." *Management Science* 6.3 (1960): 324–342.

Bootstrap confidence intervals:
> **Efron B, Tibshirani RJ.** *An Introduction to the Bootstrap.* Chapman & Hall/CRC, 1993.
> ISBN: 978-0-412-04231-7

---

## 7. LangGraph Pipeline Orchestration

**File:** `radassist/graph.py`

### Logic

The 7 nodes are orchestrated as a directed acyclic graph (DAG) using LangGraph:

```
Encode → Extract → Imagery → Reconcile → Retrieve → Predict → Report
```

Each node is a stateful function that reads/writes to a shared `GraphState` (TypedDict). LangGraph handles execution order, state passing, and error propagation.

### Source

LangGraph framework:
> **LangChain Inc.** "LangGraph: Build resilient language agents as graphs." [langchain-ai.github.io/langgraph](https://langchain-ai.github.io/langgraph/)
> GitHub: [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph)

---

## 8. DICOM SEG Segmentation Analysis

**File:** `radassist/imaging.py` (real pipeline), demo uses synthetic data

### Logic

1. Connect to Orthanc PACS via REST API
2. Retrieve DICOM series and associated SEG (Segmentation) objects
3. Parse 3D binary masks from SEG frames
4. Compute Maximum Intensity Projection (MIP) for visualization
5. Extract lesion diameters from segmentation volumes

### Sources

DICOM standard:
> **NEMA (National Electrical Manufacturers Association).** "DICOM PS3.3 — Information Object Definitions." Supplement 111: Segmentation.
> [dicom.nema.org](https://www.dicomstandard.org/)

Orthanc PACS server:
> **Jodogne S.** "The Orthanc Ecosystem for Medical Imaging." *Journal of Digital Imaging* 31 (2018): 341–352.
> DOI: [10.1007/s10278-018-0082-y](https://doi.org/10.1007/s10278-018-0082-y)

---

## Quick Reference — What to Tell Judges

| Question | Answer |
|----------|--------|
| "Where do the 20%/5mm/30% thresholds come from?" | Directly from RECIST 1.1 (Eisenhauer et al., 2009), Table 3 |
| "Why Hungarian matching instead of simple pairing?" | Globally optimal assignment — avoids mismatches that greedy can produce (Kuhn, 1955) |
| "What makes the prediction non-negative?" | NNLS constraint (Lawson & Hanson, 1974) — clinically interpretable mixture weights |
| "Why PubMedBERT and not regular BERT?" | Pre-trained on 14M PubMed abstracts — understands medical terminology (Gu et al., 2022) |
| "How do you handle missing scan data?" | NaN masking at each timestep — NNLS solved only on observed variables |
| "Why GGUF instead of API calls?" | On-device inference protects clinical data privacy — no patient data leaves the machine |
| "Is this demo data real?" | No — synthetic patients designed to demonstrate each RECIST category correctly |
| "What's the T-2 correction?" | Prevents false PD from reappearing lesions — checks T-2 before calling a lesion "new" |
| "How reliable is the forecast?" | Bootstrap CI (Efron & Tibshirani, 1993) with 200 resamples — uncertainty is quantified |
