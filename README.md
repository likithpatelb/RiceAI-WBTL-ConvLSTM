# Optimized Spatio-Temporal Rice Yield Prediction Using Weighted Balanced Transfer Learning ConvLSTM

An AI-powered rice yield prediction framework integrating deep learning, satellite remote sensing, agricultural datasets, and Google Earth Engine.

## 📌 Project Overview

This project proposes a leakage-free spatio-temporal rice yield prediction framework using Weighted Balanced Transfer Learning ConvLSTM (WBTL-ConvLSTM).

The framework combines agricultural, soil, weather, and satellite-derived information to predict rice yield across districts and agricultural seasons.

## ✨ Key Features

- Rice yield prediction using WBTL-ConvLSTM.
- Satellite data integration using Google Earth Engine.
- NDVI, EVI, Land Surface Temperature (LST), and rainfall analysis.
- SA-BSOA-based tabular feature selection.
- Robust Interquartile Normalization (RIN).
- SHAP-based model explainability.
- Interactive prediction dashboard and history.
- Model evaluation and validation.

## 🧠 Proposed Model Architecture

The proposed framework consists of four main components:

1. SA-BSOA tabular feature selection.
2. Robust Interquartile Normalization (RIN).
3. Weighted Balanced Transfer Learning.
4. Multimodal learning and feature fusion.

The spatial branch uses ConvLSTM2D with CBAM-like spatial attention, while the tabular branch uses LSTM and Multi-Head Attention.

The framework integrates both branches to generate rice yield predictions.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Backend | FastAPI |
| Frontend | React, JavaScript, Vite |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Remote Sensing | Google Earth Engine |
| Explainability | SHAP |
| Data Processing | NumPy, Pandas |

## 📊 Independent Test Performance

The proposed model was evaluated on an independent test set covering 2023–2025.

| Evaluation Metric | Result |
|---|---:|
| R² Score | 0.6338 |
| MAE | 67.29 kg/ha |
| RMSE | 82.28 kg/ha |
| MAPE | 2.32% |

## 📁 Project Structure

```text
RiceAI-WBTL-ConvLSTM/
├── backend/
├── frontend/
├── datasets/
├── models/
├── notebooks/
├── results/
├── validation/
├── flowchart..png
├── paper code.tex
└── run_app.sh
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/likithpatelb/RiceAI-WBTL-ConvLSTM.git
cd RiceAI-WBTL-ConvLSTM
```

### 2. Create a Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

### 3. Start the backend

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### 4. Install and start the frontend

Open another terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173` in your browser.

**Note:** Google Earth Engine authentication and an authorized Google Cloud project are required for live satellite-data retrieval.

## 👥 Project Team

**Student Authors**

1. Likith Patel B
2. Subhash S
3. Thanvitha
4. Trishan R

**Project Guide:** Sunitha K

**Department:** Information Science and Engineering

**Institution:** RNS Institute of Technology, Bengaluru, India

## 🔮 Future Scope

- Integration of high-resolution Sentinel-1 and Sentinel-2 imagery.
- Expansion across additional agro-climatic regions.
- Integration of real-time IoT soil moisture data.
- Exploration of Spatio-Temporal Vision Transformers.

---

*This is an academic research project. Predictions are estimates and are not guaranteed agricultural outcomes.*
