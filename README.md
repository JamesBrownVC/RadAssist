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
├── radassist/              # Python package
│   ├── __init__.py
│   ├── config.py           # Environment-based configuration
│   ├── constants.py        # RECIST thresholds & named constants
│   ├── extraction.py       # DICOM SEG parsing & Excel report lookup
│   ├── graph.py            # LangGraph pipeline (nodes + builder)
│   ├── orthanc.py          # Orthanc REST API client
│   ├── recist.py           # RECIST 1.1 classification logic
│   └── schemas.py          # Pydantic models & TypedDict state
├── tests/
│   ├── test_recist.py      # Unit tests for classification & matching
│   └── test_extraction.py  # Unit tests for parsing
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

## License

MIT — see [LICENSE](LICENSE) for details.
