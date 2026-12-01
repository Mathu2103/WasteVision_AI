# WasteVision AI – Intelligent Waste Classification System

[![CI Pipeline](https://github.com/your-username/WasteVision-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/WasteVision-AI/actions)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5.1%20MPS-EE4C2C?logo=pytorch)
![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)

An end-to-end, production-ready full-stack AI waste classification platform powered by Computer Vision. Users upload or drag-and-drop waste images to receive instant AI classifications across 6 recyclable categories, complete with probability breakdowns, municipal bin disposal guidance, and an indexed audit history.

---

## 🌟 Key Features

- **Transfer Learning at 85.0% Accuracy:** Fine-tuned **MobileNetV2** backbone trained with a 2-phase strategy on TrashNet, achieving an **85.0% test accuracy** (+24.5% lift over baseline custom CNN).
- **Sub-10ms Real-Time Inference:** Hardware-accelerated inference leveraging Apple Silicon Metal Performance Shaders (`mps`) or CUDA.
- **Domain-Shift Robust:** Resolves transparent plastic bottle misclassification via pre-trained spatial contour and neck filters.
- **Reactive React 19 Frontend:** Built with React 19, TypeScript, Vite 6, and Tailwind CSS 4, featuring drag-and-drop file ingestion, local image previews, and interactive probability charts.
- **Zero-ORM SQLite Audit Persistence:** Fast, lightweight metadata history logging with UTC timestamps and index-optimized pagination (`created_at DESC`).
- **Production DevOps:** Multi-stage `Dockerfile`s, `docker-compose.yml`, and automated GitHub Actions CI testing every commit.

---

## 🏗️ Architecture Overview

```text
WasteVision-AI/
├── .github/workflows/ci.yml       # GitHub Actions CI (Backend tests + Frontend build)
├── docker-compose.yml             # Single-command multi-container orchestration
├── .dockerignore
├── .gitignore
├── README.md
├── backend/                       # Python 3.12 + FastAPI Async API
│   ├── Dockerfile                 # Multi-stage Python 3.12 container
│   ├── requirements.txt
│   ├── app/
│   │   ├── api/                   # Health, prediction, and history routers
│   │   │   ├── health.py          # GET /api/health
│   │   │   ├── history.py         # GET /api/history, DELETE /api/history/{id}
│   │   │   └── predict.py         # POST /api/predict, GET /api/model/status
│   │   ├── core/config.py         # App configuration & CORS settings
│   │   ├── db/database.py         # SQLite connection manager & queries
│   │   ├── models/                # PyTorch neural network architectures
│   │   │   ├── cnn.py             # Baseline WasteCNN (356k params)
│   │   │   └── mobilenet.py       # Production MobileNetV2 (2.23M params)
│   │   ├── schemas/               # Pydantic v2 data models
│   │   │   ├── history.py
│   │   │   └── prediction.py
│   │   ├── services/              # Singleton ML inference service
│   │   └── main.py                # FastAPI app with lifespan manager & CORS
│   └── tests/                     # 18 automated unit and integration tests
├── frontend/                      # React 19 + TypeScript + Vite 6 UI
│   ├── Dockerfile                 # Multi-stage Node 20 build -> Nginx Alpine
│   ├── nginx.conf                 # SPA routing & API reverse proxy
│   ├── src/
│   │   ├── components/            # ImageUploader, PredictionResult, PredictionHistory
│   │   ├── pages/DashboardPage.tsx# Live state & view orchestration
│   │   ├── services/api.ts        # Native Fetch API client
│   │   └── types/index.ts         # TypeScript interfaces
│   └── package.json
├── ml/                            # Machine Learning Pipeline
│   ├── artifacts/                 # Saved checkpoints (mobilenet_best.pth, best_model.pth)
│   ├── reports/                   # Benchmark metrics, confusion matrices, JSON logs
│   └── src/                       # Training, evaluation, and benchmark scripts
└── docs/
    ├── cv-portfolio-guide.md      # Resume bullet points & technical interview prep
    └── model-comparison.md       # Transfer learning benchmark & domain shift analysis
```

---

## 📊 Benchmark: Custom CNN vs. MobileNetV2

Both models were trained and evaluated on **identical stratified data splits** (1,768 train / 379 validation / 380 held-out test):

| Metric | Baseline Custom CNN | MobileNetV2 (Production) | Delta |
| :--- | :---: | :---: | :---: |
| **Architecture** | Custom 3-Block CNN | Inverted Residuals (ImageNet-1K) | Industry Foundation |
| **Parameters** | 356,742 (0.36M) | 2,231,558 (2.23M) | $+1.87\text{M}$ |
| **Input Resolution** | $128 \times 128$ | $224 \times 224$ | $+75\%$ detail |
| **Test Accuracy** | 60.53% | **85.00%** | **$+24.47\%$** |
| **Macro Precision** | 64.83% | **85.58%** | **$+20.75\%$** |
| **Macro Recall** | 55.88% | **83.53%** | **$+27.65\%$** |
| **Macro F1-Score** | 56.19% | **84.11%** | **$+27.92\%$** |
| **Inference Latency (M2 MPS)** | 0.62 ms | **9.26 ms** | Both $< 10\text{ ms}$ |
| **Transparent Bottle Test** | ❌ Paper (61.9%) | ✅ **Plastic (86.3%)** | **Resolved** |

*For deep dive analysis, see [docs/model-comparison.md](file:///Users/mathushanmugalingam/Desktop/my%20projects%20/prj/docs/model-comparison.md).*

---

## 🚀 Quickstart Guide

### Option 1: Docker Compose (Single Command)
Ensure Docker is installed, then launch the full containerized stack:
```bash
docker compose up --build
```
- **Frontend App:** `http://localhost`
- **Backend API Docs:** `http://localhost:8000/docs`

---

### Option 2: Local Development Setup

#### 1. Backend (FastAPI + PyTorch)
```bash
# Activate existing virtual environment
source .venv/bin/activate

# Launch FastAPI server
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```
*API running at `http://127.0.0.1:8000`*

#### 2. Frontend (React 19 + Vite)
```bash
cd frontend
npm install
npm run dev
```
*Frontend running at `http://localhost:5173`*

---

## 🧪 Testing & Verification

Run the full automated test suite (18 tests covering API health, prediction, format validation, and SQLite CRUD):
```bash
source .venv/bin/activate
PYTHONPATH=backend pytest backend/tests -v
```

Verify the frontend TypeScript build:
```bash
cd frontend
npm run build
```

---

## 📚 Documentation & Interview Resources

- **[docs/cv-portfolio-guide.md](file:///Users/mathushanmugalingam/Desktop/my%20projects%20/prj/docs/cv-portfolio-guide.md):** 4 quantified resume bullet points (Google X-Y-Z formula), 30s elevator pitch, and deep-dive technical interview answers.
- **[docs/model-comparison.md](file:///Users/mathushanmugalingam/Desktop/my%20projects%20/prj/docs/model-comparison.md):** Beginner-friendly guide explaining transfer learning, domain shift, layer freezing, and confusion matrices.
