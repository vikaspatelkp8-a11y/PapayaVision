# PapayaVision AI

PapayaVision AI is a local web application for classifying papaya images as **Ripen**, **Unripen**, or **Defective**. It combines a React dashboard with a FastAPI service that runs trained image-classification models and stores inspection results.

## Features

- Upload a papaya image or capture one with a camera.
- View the predicted class, confidence, and image-derived inspection details.
- Review saved classifications, filter inspection history, and export it as CSV.
- Compare EfficientNetV2-B2, MobileNetV2, and a baseline CNN, with model evaluation charts.
- View classification totals and recent inspection activity on the dashboard.

> This is a research/demo application, not a substitute for expert produce grading. Predictions depend on the training data and image conditions.

## Project layout

```text
AGRO/
  backend/    FastAPI API, inference code, model checkpoints, and SQLite database
  frontend/   React + Vite web application
  run_project.bat
README.md
run_project.bat
```

The backend expects the model checkpoints and `models_comparison.json` to be present in `AGRO/backend`. The checkpoints are:

- `agrovision_efficientnetv2_b2.pt`
- `agrovision_model.pt`
- `agrovision_baseline_cnn.pt`

## Run locally

Requirements: Python 3.10+ and Node.js/npm. The backend uses PyTorch and computer-vision packages; installation may take some time.

1. In a terminal, create and activate a Python environment, then install the backend packages:

   ```powershell
   cd AGRO\backend
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. Start the API from `AGRO\backend`:

   ```powershell
   python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
   ```

   The interactive API documentation is at <http://127.0.0.1:8000/docs>.

3. In a second terminal, install and start the frontend:

   ```powershell
   cd AGRO\frontend
   npm install
   npm run dev
   ```

4. Open <http://localhost:5173>.

The frontend is configured to call the API at `http://localhost:8000`. Start the backend with `AGRO\backend` as its working directory so its relative upload and sample-image paths resolve correctly.

## API overview

The service provides endpoints for image upload/classification, side-by-side model comparison, model and evaluation data, sample images, dashboard statistics, and inspection history. See the generated Swagger UI at `/docs` for request and response schemas.

## Technology

- **Frontend:** React, Vite, Tailwind CSS, Recharts
- **Backend:** FastAPI, SQLAlchemy, SQLite
- **Inference:** PyTorch, Torchvision, OpenCV, Pillow

## Evaluation and research notes

Project architecture, dataset methodology, and evaluation details are documented in `AGRO/PROJECT_ARCHITECTURE_AND_EVALUATION.txt` and `AGRO/backend/KAGGLE_TRAINING.md`. Consult the checked-in evaluation artifacts for the reported results; performance can vary with the dataset and validation protocol.
