# WasteVision AI — CV, Portfolio & Technical Interview Guide

This guide is designed to help you showcase **WasteVision AI** on your resume/CV, LinkedIn, GitHub, and in technical interviews with hiring managers and senior engineers.

---

## 1. Resume / CV Bullet Points (Google X-Y-Z Formula)

Use these high-impact bullet points on your CV under your **Projects** or **Experience** section:

### 🌟 Full-Stack & Machine Learning Focus:
> - **WasteVision AI — Intelligent Waste Classification Platform** *(React 19, TypeScript, FastAPI, PyTorch, MobileNetV2, SQLite, Docker)*
>   - Architected and deployed an end-to-end full-stack computer vision SaaS system classifying waste into 6 recyclable categories, achieving **85.0% held-out test accuracy** (+24.5% lift over baseline custom CNN).
>   - Engineered transfer learning pipeline with **MobileNetV2** using a two-phase training strategy (feature extractor freezing and top-block fine-tuning), accelerating training by 34% on Apple Silicon MPS GPU with sub-10ms inference latency.
>   - Diagnosed and resolved a domain-shift edge case where transparent PET bottles were misclassified as paper (61.9% false positive) by leveraging pre-trained spatial geometry filters, boosting plastic recall from 49.3% to 80.8%.
>   - Built a reactive **React 19** SPA with Tailwind CSS 4, drag-and-drop multipart file uploads, live probability distributions, and a zero-ORM SQLite audit trail backed by an 18-test automated PyTest suite and GitHub Actions CI.

---

## 2. 30-Second Elevator Pitch (For Screeners & Intro Calls)

> *"WasteVision AI is a full-stack computer vision application I built to solve real-world recycling contamination. Users drag and drop an image of waste into a modern React 19 dashboard, which streams the image via FastAPI to a fine-tuned MobileNetV2 neural network running on Apple Silicon GPU acceleration. The model achieves 85% test accuracy across 6 waste categories in under 10 milliseconds, provides municipal recycling advice, and logs every prediction into an indexed SQLite audit history. One highlight was diagnosing an out-of-distribution failure mode with transparent plastic bottles and solving it using transfer learning."*

---

## 3. System Architecture Diagram

```mermaid
flowchart TD
    subgraph Client ["Frontend (React 19 + TypeScript + Vite 6)"]
        UI["Modern AI SaaS Dashboard<br/>(Tailwind CSS 4 + Lucide)"]
        Dropzone["ImageUploader Component<br/>(5MB limit, drag-and-drop, preview)"]
        Result["PredictionResult Component<br/>(Confidence %, 6-Class Progress Bars)"]
        HistoryUI["PredictionHistory Component<br/>(Audit Table & Delete Modal)"]
        APIClient["Native Fetch Client<br/>(FormData Streaming)"]
        
        Dropzone --> APIClient
        APIClient --> Result
        APIClient --> HistoryUI
    end

    subgraph Server ["Backend (FastAPI + Python 3.12)"]
        Router["FastAPI Lifespan Router"]
        PredictAPI["POST /api/predict"]
        HistoryAPI["GET /api/history & DELETE /api/history/{id}"]
        StatusAPI["GET /api/model/status"]
        
        subgraph Engine ["ML Inference Engine (Singleton)"]
            Transform["Deterministic Preprocessing<br/>(Resize 256 -> CenterCrop 224 -> Normalize)"]
            DeviceEngine["Accelerator Detector<br/>(Apple M2 MPS -> CUDA -> CPU)"]
            MBN["MobileNetV2 Model<br/>(Inverted Residuals, 2.23M Params)"]
            Softmax["Softmax Probability Engine"]
            
            Transform --> MBN
            MBN --> Softmax
        end

        subgraph DB ["Data Persistence"]
            SQLite[("SQLite: predictions.db<br/>Indexed on created_at DESC")]
        end

        Router --> PredictAPI
        Router --> HistoryAPI
        Router --> StatusAPI
        
        PredictAPI --> Transform
        Softmax --> PredictAPI
        PredictAPI -->|Auto-save Metadata| SQLite
        HistoryAPI <--> SQLite
    end

    APIClient <==>|HTTP / Multipart REST API| Router
```

---

## 4. Technical Interview Deep-Dive Q&A

### Q1: "Why did you build both a custom CNN and MobileNetV2?"
**Your Answer:**  
> *"I started with a custom 3-block CNN (356k parameters) to establish a rigorous baseline from scratch. While it achieved 60.5% test accuracy, in production testing I uncovered a critical failure: a transparent water bottle was misclassified as paper with 61.9% confidence. Because transparent plastic on a white canvas reflects flat white pixels, a small CNN with no pre-trained knowledge mistook it for paper. To resolve this, I implemented MobileNetV2 with transfer learning. Leveraging pre-trained ImageNet filters allowed the model to recognize high-level spatial contours (like the bottle neck and cap), boosting test accuracy to 85.0% and correctly classifying the transparent bottle as plastic with 86.3% confidence."*

### Q2: "How did you optimize your model for low-latency inference?"
**Your Answer:**  
> *"Three ways: First, MobileNetV2 uses depthwise separable convolutions and inverted residuals, keeping total parameters at only 2.23M (~8.7 MB checkpoint). Second, I implemented a singleton inference service loaded once at FastAPI startup via the application lifespan hook, eliminating cold-start per-request latency. Third, on macOS I leveraged Apple Silicon Metal Performance Shaders (MPS), achieving an average inference latency of 9.26 ms per image."*

### Q3: "Why choose raw SQLite instead of an ORM like SQLAlchemy?"
**Your Answer:**  
> *"For this classification audit log, the access patterns are straightforward: appending single rows on prediction and paginating recent records ordered by timestamp. Using Python's standard-library `sqlite3` avoided heavy ORM overhead, eliminated cold-start connection latency, and reduced container image size. I created an index on `created_at DESC` to ensure $O(\log N)$ query speed on history pagination."*

### Q4: "How did you ensure test stability across the stack?"
**Your Answer:**  
> *"I built an 18-test PyTest suite covering health, model status, synthetic and real image inference, validation edge cases (empty files, corrupted byte streams, oversized uploads, unsupported MIME types), and database CRUD operations. On the frontend, TypeScript ensures strict contract adherence with backend Pydantic schemas. I integrated both into GitHub Actions CI so that tests and builds run automatically on every commit."*

---

## 5. Key Metrics Summary Table (For LinkedIn / Portfolio)

| Dimension | Specification |
| :--- | :--- |
| **Model Architecture** | MobileNetV2 (Transfer Learning, 2-phase fine-tuning) |
| **Parameter Count** | 2,231,558 parameters (8.7 MB checkpoint) |
| **Test Accuracy** | **85.00%** on held-out TrashNet test split (+24.5% lift over baseline) |
| **Inference Latency** | **9.26 ms** on Apple Silicon M2 MPS GPU |
| **Frontend Stack** | React 19, TypeScript, Vite 6, Tailwind CSS 4, Lucide React |
| **Backend Stack** | Python 3.12, FastAPI, Uvicorn, PyTorch 2.5.1, SQLite |
| **DevOps / CI/CD** | Multi-stage Dockerfiles, Docker Compose, Nginx, GitHub Actions |
| **Test Coverage** | 18 automated backend PyTest tests + TypeScript zero-error build |
