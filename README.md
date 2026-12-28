# EdgeAIPlatform – Edge AI Intelligence Platform

An AI-powered image classification and benchmarking platform designed to explore efficient deep learning inference on edge devices.

EdgeAIPlatform combines image classification, model deployment using ExecuTorch, real-time inference measurements, and performance comparison between PyTorch and ExecuTorch in a single interactive platform.

## Key Features

- **AI Image Classification:** Image recognition using a pretrained MobileNetV2 model.
- **Top-5 Predictions:** Displays the five most likely classifications with confidence percentages.
- **Edge AI Inference:** Executes an exported model using ExecuTorch and XNNPACK.
- **Performance Benchmarking:** Compares PyTorch and ExecuTorch inference performance.
- **Inference Timing:** Measures and displays prediction execution time.
- **Prediction History:** Stores previous predictions using SQLite.
- **Dashboard Statistics:** Provides insights into prediction activity and confidence.
- **History Management:** Delete individual predictions or clear the complete history.
- **Secure Image Validation:** Supports JPG, JPEG and PNG with file-size and image-dimension restrictions.
- **REST API:** Flask-powered backend for prediction, benchmarking and history management.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Edge Deployment | ExecuTorch, XNNPACK |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| Testing | Pytest |

## Project Architecture

```text
EdgeAIPlatform/
│
├── backend/
│   ├── app.py
│   ├── model.py
│   ├── predict.py
│   ├── export_model.py
│   ├── performance.py
│   ├── history.py
│   └── requirements.txt
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── models/
├── database/
│
├── tests/
│   ├── test_api.py
│   ├── test_benchmark.py
│   └── test_history.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## How It Works

1. The user uploads an image through the web interface.
2. The backend validates the uploaded image.
3. The image is preprocessed for MobileNetV2 inference.
4. The exported edge model performs inference using ExecuTorch.
5. The platform generates the top-five predictions and confidence scores.
6. Inference time is measured and the prediction is stored in SQLite.
7. The dashboard displays prediction results, history and statistics.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd EdgeAIPlatform
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

### 5. Run the application

```powershell
python -m backend.app
```

### 6. Open in your browser

```text
http://127.0.0.1:5000
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Open the application |
| POST | `/predict` | Perform image classification |
| GET | `/history` | Retrieve prediction history |
| DELETE | `/history/<prediction_id>` | Delete a prediction |
| DELETE | `/history/clear` | Clear prediction history |
| POST | `/benchmark` | Compare inference performance |
| GET | `/stats` | Retrieve dashboard statistics |

### Image Upload Requirements

- Supported formats: JPG, JPEG and PNG.
- Maximum file size: 10 MB.
- Maximum image dimensions: 20 million pixels.

## Performance Benchmarking

EdgeAIPlatform includes a benchmarking module to compare inference performance between PyTorch and ExecuTorch.

The benchmarking functionality helps evaluate:

- Model inference latency.
- Execution performance.
- Differences between standard and edge inference.
- Potential optimization opportunities for edge deployment.

Benchmark results are generated through the application's benchmarking API.

## Testing

The project uses Pytest for automated testing.

Run the test suite using:

```powershell
python -m pytest tests -v
```

The tests cover API functionality, benchmarking and prediction history management.

## Future Improvements

- Support for additional lightweight neural network architectures.
- Model quantization and optimization.
- More comprehensive hardware-specific benchmarking.
- Expanded performance analytics.
- Deployment on resource-constrained edge devices.

## Project Status

Working implementation with image classification, edge inference, prediction history, dashboard statistics and performance benchmarking.

Further improvements and optimizations are ongoing.

---

**EdgeAIPlatform**  
*Exploring efficient AI inference through edge deployment and performance benchmarking.*