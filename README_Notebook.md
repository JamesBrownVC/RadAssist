# 🫁 RadAssist — Jupyter Notebook (Clinical Interface)

> **AI-Powered RECIST 1.1 Clinical Analysis Pipeline**

## Why a Separate Notebook?

RadAssist is intentionally split into **two distinct environments**:

| | **`radassist/` Package** | **Jupyter Notebook** |
|---|---|---|
| **Purpose** | Core pipeline engine & API | Clinical workflow & patient analysis |
| **Users** | Engineers, DevOps | Radiologists, Clinicians |
| **Contains** | Algorithms, models, REST API | Patient data, DICOM files, reports |
| **Runs on** | Any server | Hospital Jupyter environment (UNBOXED) |

This separation is **by design** — patient imaging data and clinical reports remain within the hospital's secure Jupyter environment (connected to the Orthanc PACS), while the reusable pipeline code lives in the main package. The notebook acts as the **doctor-facing interface** where clinicians configure patients, review segmentations, and generate final reports without ever touching the codebase.

---

## Notebook Workflow

The notebook runs **sequentially in 7 stages**:

```
 ① Verify libs  →  ② Connect Orthanc  →  ③ Set Patient/Study
       ↓
 ④ Extract DICOM SEG findings  →  ⑤ Fetch clinical history from encrypted Excel
       ↓
 ⑥ Run LangGraph RECIST pipeline (Gemini extraction → matching → classification)
       ↓
 ⑦ Generate radiological report (HTML with MIP + tumor kinetics chart)
```

---

## Quick Start

```bash
# 1. Launch notebook on the hospital Jupyter server
jupyter notebook RadAssistMain2.ipynb

# 2. Set the patient to analyze (Cell 5)
PATIENT_ID = "136F50A1"
STUDY_ID   = "20890776"

# 3. Run all cells sequentially (Shift+Enter through each)

# 4. Outputs:
#    → output_results.json        (structured findings + reports)
#    → mip.png                    (MIP with segmentation overlay)
#    → evolution_patient_*.png    (diameter evolution chart)
#    → Inline HTML report         (Cell 23)
```

---

## Cell-by-Cell Breakdown

### Stage 1 — Environment Setup (Cells 1–3)
- **Cell 1**: Verifies all medical imaging libraries are installed (`pydicom`, `SimpleITK`, etc.)
- **Cell 3**: Tests connectivity to the Orthanc PACS server

### Stage 2 — Patient Configuration (Cells 5–6)
- **Cell 5**: Set `PATIENT_ID` and `STUDY_ID` — the only variables a clinician needs to change
- **Cell 6**: Auto-detects the radiologist name from the DICOM folder structure

### Stage 3 — DICOM SEG Extraction (Cell 8)
Scans the patient's study folder, finds segmentation files, and extracts nodule measurements:
```
input/PATIENTS_FOLDER/<PATIENT_ID>/
  └── <STUDY_ID> TC TRAX .../
        ├── CT CEV torax/           ← CT series
        ├── SEG Review ... by Dr.X  ← Radiologist's segmentation
        └── SR Review ...           ← Structured report
```
Output: `output_results.json` with findings (`F1: 55mm`, etc.)

### Stage 4 — Clinical History (Cell 9)
- Queries Orthanc for the patient's **full study history**
- Decrypts the Excel file (`data.xlsx`) containing pseudonymized clinical reports
- Extracts the current (T) and prior (T-2) report texts
- Updates `output_results.json` with report data

### Stage 5 — Visualization (Cells 10–12)
- **Cell 10**: Plots diameter evolution from `diametres_chronologiques.xlsx`
- **Cell 11**: Green MIP projection of the segmentation
- **Cell 12**: CT + segmentation overlay → saves `mip.png`

### Stage 6 — RECIST Pipeline (Cells 13–15)
Runs the full **4-node LangGraph pipeline**:

| Node | What it does |
|------|-------------|
| `extract_history` | LLM extraction of lesion data via Gemini 2.0 Flash |
| `merge_timeline` | Chronological sorting + SOD computation |
| `detect_and_classify` | True new lesion detection (T-2 correction) + RECIST classification |
| `build_output` | Final JSON assembly |

Then generates a contextual title using Gemini (Cell 15).

### Stage 7 — Report Generation (Cell 23)
Renders a complete radiological report in HTML:
- Blue header with study ID
- Clinical information & study technique
- Detailed findings report
- Side-by-side figures (MIP + Tumor Kinetics)
- RECIST conclusion with electronic signature

---

## Patients Analyzed

| Patient ID | Study ID | RECIST | Details |
|------------|----------|--------|---------|
| `0301B7D6` | `11092835` | 🔴 PD | Size progression — apical nodule 43→55mm |
| `136F50A1` | `20890776` | 🔴 PD | True new lesions (10.8, 19.3, 28.6mm) |
| `063F6BB9` | `10969511` | 🔴 PD | Non-target progression (mediastinal lymph nodes) |

---

## Orthanc Configuration

| Field | Value |
|-------|-------|
| Internal URL | `http://10.0.1.215:8042` |
| Public URL | `https://orthanc.unboxed-2026.ovh` |
| Username | `unboxed` |
| Password | `unboxed2026` |
| DICOM AET | `UNBOXED` · Port `4242` |

---

## Generated Files

| File | Description |
|------|-------------|
| `output_results.json` | Patient data + DICOM findings + clinical report texts |
| `mip.png` | Maximum Intensity Projection with green segmentation overlay |
| `evolution_patient_*.png` | Multi-line diameter evolution chart |
| `results/CT CEV torax/output-seg.dcm` | Extracted DICOM SEG file |

---

## License

MIT — see [LICENSE](LICENSE)
