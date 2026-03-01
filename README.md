# RadAssist

An AI-powered agentic workflow designed to reduce radiologist burnout by automatically generating context-aware medical reports and tracking the evolution of pulmonary lesions using [RECIST 1.1](https://doi.org/10.1016/j.ejca.2008.10.026) criteria.

## What it does

RadAssist connects to an Orthanc DICOM server, retrieves patient imaging history, extracts lesion measurements from DICOM segmentation files, and classifies tumour response using a LangGraph-orchestrated pipeline:

1. **DICOM SEG extraction** — Parses segmentation files to get nodule measurements
2. **Report retrieval** — Decrypts and searches clinical reports from encrypted Excel files
3. **LLM extraction** — Uses Gemini (via OpenRouter) to extract structured lesion data from radiological reports
4. **Lesion matching** — Greedy nearest-neighbour matching across time points with T-2 correction for distinguishing truly new lesions from reappeared ones
5. **RECIST classification** — Automated PD / PR / SD classification following RECIST 1.1 rules

## Project structure

```
RadAssist/
├── radassist/              # Python package — RECIST pipeline
│   ├── __init__.py
│   ├── api.py              # FastAPI REST endpoints
│   ├── config.py           # Environment-based configuration
│   ├── constants.py        # RECIST thresholds & named constants
│   ├── extraction.py       # DICOM SEG parsing & Excel report lookup
│   ├── graph.py            # LangGraph pipeline (nodes + builder)
│   ├── orthanc.py          # Orthanc REST API client
│   ├── recist.py           # RECIST 1.1 classification logic
│   ├── report_to_matrix.py # LLM report → matrix converter (placeholder)
│   └── schemas.py          # Pydantic models & TypedDict state
├── radprediction/          # Patient trajectory prediction
│   ├── __init__.py
│   ├── trajectory_predictor.py  # NNLS archetype decomposition + forecasting
│   ├── test_trajectory.py       # 17 standalone tests
│   └── generate_plot.py         # Publication-quality visualizations
├── tests/
│   ├── test_recist.py      # Unit tests for classification & matching
│   ├── test_extraction.py  # Unit tests for parsing
│   └── test_prediction.py  # Integration tests for trajectory prediction
├── demo/                   # Interactive demo (Node.js + Express)
├── RadAssistMain.ipynb     # Interactive notebook (uses the package)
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

### Via the notebook

Open `RadAssistMain.ipynb` and run cells sequentially. The notebook uses the `radassist` package under the hood.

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

### API Endpoints

| Method | Path | Status | Description |
|--------|------|--------|-------------|
| POST | `/predict` | ✅ Live | Predict from pre-built matrices |
| POST | `/predict/from-reports` | 🔜 Placeholder | Predict directly from clinical reports (awaiting fine-tuned LLM) |

### Report → Matrix Pipeline (Coming Soon)

The `radassist.report_to_matrix` module will house a fine-tuned LLM that converts free-text clinical reports into structured numerical matrices, bridging the gap between raw reports and the trajectory predictor. Use `generate_synthetic_matrix()` for testing in the meantime.

## License

MIT — see [LICENSE](LICENSE) for details.
