# RadAssist

An AI-powered agentic workflow designed to reduce radiologist burnout by automatically generating context-aware medical reports and tracking the evolution of pulmonary lesions using [RECIST 1.1](https://doi.org/10.1016/j.ejca.2008.10.026) criteria.

**Model:** [cyprien124/radassist on Hugging Face](https://huggingface.co/cyprien124/radassist)

## What it does

RadAssist connects to an Orthanc DICOM server, retrieves patient imaging history, extracts lesion measurements from DICOM segmentation files, and classifies tumour response using a LangGraph-orchestrated 7-node pipeline:

1. **Report encoding** — Converts free-text clinical reports into 8-variable numeric matrices using a local GGUF model ([cyprien124/radassist](https://huggingface.co/cyprien124/radassist)) with cloud LLM fallback
2. **DICOM SEG extraction** — Parses segmentation files to get nodule measurements
3. **LLM extraction** — Uses Gemini 2.0 Flash (via OpenRouter) to extract structured lesion data from radiological reports
4. **Lesion matching** — Hungarian optimal matching across time points with T-2 correction for distinguishing truly new lesions from reappeared ones
5. **RECIST classification** — Automated CR / PR / SD / PD classification following RECIST 1.1 rules
6. **Similar patient retrieval** — ClinicalBERT embeddings (S-PubMedBERT-MS-MARCO) + K-Means clustering over a 50-patient cohort
7. **Trajectory prediction** — NNLS archetype decomposition to forecast future clinical state

## Project structure

```
RadAssist/
├── radassist/              # Python package — 7-node RECIST pipeline
│   ├── __init__.py
│   ├── api.py              # FastAPI REST endpoints
│   ├── config.py           # Environment-based configuration
│   ├── constants.py        # RECIST thresholds & named constants
│   ├── extraction.py       # DICOM SEG parsing & Excel report lookup
│   ├── graph.py            # LangGraph pipeline (7 nodes + builder)
│   ├── orthanc.py          # Orthanc REST API client
│   ├── recist.py           # RECIST 1.1 classification logic
│   ├── report_to_matrix.py # GGUF/cloud LLM report → numeric matrix encoder
│   ├── retrieval.py        # ClinicalBERT + K-Means similar patient retrieval
│   └── schemas.py          # Pydantic models & TypedDict state
├── radprediction/          # Patient trajectory prediction
│   ├── __init__.py
│   ├── trajectory_predictor.py  # NNLS archetype decomposition + forecasting
│   ├── test_trajectory.py       # 17 standalone tests
│   ├── generate_plot.py         # Publication-quality visualizations
│   └── RadAssist.ipynb          # Trajectory analysis notebook
├── tests/
│   ├── test_recist.py      # Unit tests for classification & matching
│   ├── test_extraction.py  # Unit tests for parsing
│   └── test_prediction.py  # Integration tests for trajectory prediction
├── demo/                   # Interactive demo dashboard (Node.js + Express)
│   ├── public/index.html   # Live dashboard — 4 RECIST scenario reports
│   └── server.js           # Express server (port 3000) + API proxy
├── RadAssistMain.ipynb     # Clinical analysis notebook (RECIST pipeline)
├── RadAssistMain2.ipynb    # Report generation notebook (DICOM + Orthanc + radiological reports)
├── run_demo.py             # Single-command demo launcher
├── .env.example            # Template for secrets
├── requirements.txt        # Python dependencies
└── README.md
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your actual credentials
```

Required environment variables:

| Variable | Description |
|----------|-------------|
| `ORTHANC_URL` | Orthanc server base URL |
| `ORTHANC_USER` | Orthanc username |
| `ORTHANC_PASSWORD` | Orthanc password |
| `EXCEL_PASSWORD` | Password for the encrypted Excel data file |
| `OPENROUTER_API_KEY` | OpenRouter API key for LLM access |

### 3. Run tests

```bash
pytest tests/ -v
```

## Usage

### As a Python package

```python
from radassist.config import get_config
from radassist.graph import build_graph

config = get_config()
graph = build_graph(config)

result = graph.invoke({
    "patient_id": "P001",
    "study_id": "12345",
    "findings": [{"id": "F1", "diameter_mm": 12.5}],
    "latest_analysis": "...",       # T-1 report text
    "penultimate_analysis": "...",  # T-2 report text
})

print(result["final_output"])
```

### Via the notebooks

Two Jupyter notebooks are provided:

- **`RadAssistMain.ipynb`** — Clinical analysis pipeline. Runs the full RECIST assessment on a patient using the `radassist` package.
- **`RadAssistMain2.ipynb`** — End-to-end report generation. Connects to the Orthanc DICOM server, extracts DICOM SEG segmentations, retrieves and decrypts clinical reports from Excel, runs the LangGraph RECIST pipeline (via Gemini), generates MIP projections, tumor kinetics plots, and produces a formatted radiological report.

## RECIST 1.1 classification rules

Evaluation order (first matching rule wins):

| Priority | Category | Condition |
|----------|----------|-----------|
| 1 | **PD** (Progressive Disease) | True new lesion detected |
| 2 | **PD** | Unequivocal non-target progression |
| 3 | **PD** | >= 20% SOD increase from nadir AND >= 5mm absolute increase |
| 4 | **PR** (Partial Response) | >= 30% SOD decrease from baseline |
| 5 | **SD** (Stable Disease) | None of the above |

## Trajectory Prediction

The `radprediction` module predicts a patient's future clinical state by modeling their history as a dynamic linear combination of reference patient profiles (archetypes) using **Non-Negative Least Squares (NNLS)**:

1. **Fit** — learns time-varying weights β for each reference profile
2. **Forecast** — projects β into the future via linear regression or exponential smoothing
3. **Reconstruct** — multiplies forecasted β by known reference futures
4. **Uncertainty** — bootstrap confidence intervals on predictions and weights

```python
from radprediction import PatientTrajectoryPredictor

predictor = PatientTrajectoryPredictor(normalize_weights=True)
A_hat = predictor.fit_predict(A, X_profiles, H=5)
```

### Report → Matrix Encoding

The `radassist.report_to_matrix` module converts free-text clinical reports into structured 8-variable numeric matrices using the [cyprien124/radassist](https://huggingface.co/cyprien124/radassist) GGUF model locally, with automatic fallback to a cloud LLM (OpenRouter) if the local model is unavailable.

Extracted variables: `tumor_size_mm`, `sum_of_diameters_mm`, `lesion_count`, `non_target_status`, `new_lesion_flag`, `performance_status`, `tumor_density_hu`, `enhancement_pattern`.

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check + config validation |
| POST | `/analyze` | Full 7-node pipeline for a single patient |
| POST | `/batch` | Parallel multi-patient analysis |
| POST | `/predict` | Trajectory prediction from pre-built matrices |
| POST | `/predict/from-reports` | Encode reports + predict in one call |

### Interactive Demo

```bash
# Option 1: Full launcher (backend + frontend + sample analysis)
python run_demo.py

# Option 2: Frontend only
cd demo && npm install && node server.js
# Open http://localhost:3000
```

The demo dashboard runs all 4 RECIST scenarios (SD, PD, PR, CR) through the animated 7-node pipeline, displaying for each patient: RECIST classification, SOD timeline, lesion matching table, trajectory prediction graph with NNLS forecast, and ClinicalBERT similar patient retrieval.

## License

MIT — see [LICENSE](LICENSE) for details.
