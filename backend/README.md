
# EdgeAIPlatform – Edge AI Intelligence Platform

An AI-powered image classification platform combining deep learning, edge deployment, and performance benchmarking.

## Features

- Image classification using MobileNetV2.
- Top-5 predictions with confidence scores.
- Edge inference using ExecuTorch and XNNPACK.
- Image upload validation.
- SQLite prediction history.
- Dashboard statistics.
- PyTorch vs ExecuTorch performance benchmarking.
- Flask REST API.
- Automated testing using Pytest.

## Technology Stack

- Python
- Flask
- PyTorch
- Torchvision
- ExecuTorch
- XNNPACK
- HTML, CSS, JavaScript
- SQLite
- Pytest

## Project Structure

```text
EdgeAIPlatform/
├── backend/
├── frontend/
├── models/
├── tests/
├── database/
├── .gitignore
├── requirements.txt
└── README.md
```

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m backend.app
```

Open http://127.0.0.1:5000

## Run Tests

```powershell
python -m pytest tests -v
```

## Model

Uses MobileNetV2 for image classification and ExecuTorch for edge inference.

## Project Status

Working implementation. Further improvements and optimizations are ongoing.
