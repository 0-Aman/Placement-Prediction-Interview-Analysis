# Smart Placement Prediction & Interview Analysis

An ML engineering readiness demo that combines profile features, resume text, model inference, an API, a Streamlit interface, and a webcam/snapshot-based OpenCV heuristic. It is an educational prototype, not a validated hiring or psychological assessment tool.

## Architecture

```mermaid
flowchart LR
  Synthetic[Generated training data] --> Prep[Cleaning and feature engineering]
  Prep --> Train[Scikit-learn / XGBoost training and evaluation]
  Train --> Artifact[Persisted model pipeline]
  Artifact --> API[FastAPI prediction service]
  Artifact --> UI[Streamlit dashboard]
  Resume[Profile and resume text] --> Features[Feature and skill extraction]
  Features --> API
  Camera[Optional image frames] --> CV[OpenCV heuristic signals]
  CV --> UI
```

## Stack

Python, Pandas, NumPy, Scikit-learn, XGBoost, FastAPI, Streamlit, and OpenCV.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Train a model

```powershell
python scripts/make_dataset.py --rows 1200 --output data/students.csv
python scripts/train_model.py --data data/students.csv --model-path models/placement_model.joblib
```

The training command reports cross-validation results and saves the pipeline and metrics under `models/`.

## Run the services

Start the API:

```powershell
uvicorn placement_ai.api:app --reload --host 127.0.0.1 --port 8000
```

Start the dashboard in another terminal:

```powershell
streamlit run app.py
```

The API exposes `POST /predict`; interactive examples and the request schema are in `src/placement_ai/schemas.py` and the API documentation at `http://127.0.0.1:8000/docs`.

## Validate

```powershell
pytest
python scripts/run_cases.py
```

The OpenCV module is a heuristic based on visible cues such as face visibility, lighting, sharpness, and smile detection. It is not a clinical or psychological measurement. Training uses generated data unless an alternative dataset is supplied; model output must not be used to make real hiring decisions.