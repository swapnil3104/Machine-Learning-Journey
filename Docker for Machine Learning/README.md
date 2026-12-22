# 🐳 Docker for Machine Learning: Comprehensive Study Notes

---

## 📑 Table of Contents
1. [🌟 Introduction & Fundamentals](#-1-introduction--fundamentals)
2. [📚 Core Terminology & Architecture](#-2-core-terminology--architecture)
3. [⚖️ Virtual Machines vs. Docker Containers](#️-3-virtual-machines-vs-docker-containers)
4. [🛠️ Writing Dockerfiles for Machine Learning](#️-4-writing-dockerfiles-for-machine-learning)
5. [💾 Data, Models & Persistent Storage](#-5-data-models--persistent-storage)
6. [🚀 GPU Acceleration with NVIDIA Docker](#-6-gpu-acceleration-with-nvidia-docker)
7. [🎼 Multi-Container ML Workflows with Docker Compose](#-7-multi-container-ml-workflows-with-docker-compose)
8. [🏗️ Advanced Concepts & Optimization](#️-8-advanced-concepts--optimization)
9. [🌍 Real-World Use Cases & Architectures](#-9-real-world-use-cases--architectures)
10. [✅ Advantages & ⚠️ Limitations](#-10-advantages--️-limitations)
11. [💡 Best Practices & ❌ Common Mistakes](#-11-best-practices--❌-common-mistakes)
12. [🧪 Practical Mini-Project: End-to-End ML API](#-12-practical-mini-project-end-to-end-ml-api)
13. [🎯 Technical Interview Preparation](#-13-technical-interview-preparation)
14. [⚡ Quick Revision & Cheat Sheet](#-14-quick-revision--cheat-sheet)

---

## 🌟 1. Introduction & Fundamentals

### 1.1 What is Docker?
**Docker** is an open-source containerization platform that enables developers and Machine Learning (ML) engineers to package applications along with all their dependencies (libraries, system tools, code, runtime) into standardized, isolated units called **containers**.

### 1.2 Why Docker in Machine Learning?
Machine Learning workflows suffer notoriously from the *"It works on my machine"* syndrome due to complex dependency trees (Python versions, CUDA drivers, cuDNN, PyTorch/TensorFlow binaries, OS-level packages).

* **Reproducibility:** Guarantees identical execution across local laptops, on-premise GPU servers, and cloud environments (AWS, GCP, Azure).
* **Dependency Isolation:** Prevents conflicts between projects requiring different versions of libraries (e.g., `scikit-learn==1.2` vs `scikit-learn==1.5`).
* **Portability:** Packages code, environment, and model artifacts into a single deployable unit.
* **Scalability:** Forms the foundational building block for orchestration tools like **Kubernetes** and **Kubeflow**.

### 1.3 The ML Containerization Lifecycle

```mermaid
flowchart LR
    A[👨‍💻 ML Code & Dependencies] --> B[📄 Dockerfile]
    B -->|docker build| C[📦 Docker Image]
    C -->|docker push| D[☁️ Container Registry]
    D -->|docker pull| E[🖥️ Production Server / Cloud]
    E -->|docker run| F[🚀 Running ML Container / API]
```

---

## 📚 2. Core Terminology & Architecture

### 2.1 Essential Docker Terminology

| Term | Description | ML Analogy / Context |
| :--- | :--- | :--- |
| **Dockerfile** | A plain-text script containing step-by-step instructions to build an image. | The "recipe" specifying Python version, `requirements.txt`, and model paths. |
| **Docker Image** | A read-only, immutable template created from a Dockerfile containing code and dependencies. | A compiled, frozen snapshot of your ML environment. |
| **Docker Container** | A runnable, isolated instance of a Docker Image. | A live running instance of your training script or FastAPI inference server. |
| **Docker Engine** | Client-server application with a background daemon (`dockerd`), REST API, and CLI (`docker`). | The underlying engine executing your ML workloads. |
| **Docker Registry** | A centralized repository for storing and distributing Docker images (e.g., Docker Hub, AWS ECR). | GitHub, but for compiled ML environments instead of source code. |
| **Volume** | Persistent storage mechanism managed by Docker outside the container's writable layer. | Used to store massive datasets (ImageNet) and trained model weights (`.pt`, `.pkl`). |
| **Bind Mount** | Maps a specific host directory directly into a container directory. | Mounting local Jupyter notebooks or live code during active ML experimentation. |
| **Layer** | An intermediate read-only filesystem change resulting from a Dockerfile instruction. | Caching `pip install torch` as a layer so rebuilds don't re-download gigabytes. |

### 2.2 Docker Client-Server Architecture

```mermaid
graph TD
    subgraph Client ["💻 Docker Client (CLI)"]
        CMD1[docker build]
        CMD2[docker pull]
        CMD3[docker run]
    end

    subgraph Host ["🖥️ Docker Host"]
        DAEMON[⚙️ Docker Daemon - dockerd]
        IMAGES[(📦 Local Images)]
        CONTAINERS[🚀 Running Containers]
        VOLUMES[(💾 Persistent Volumes)]
    end

    subgraph Registry ["☁️ Docker Registry (Docker Hub / ECR)"]
        REG_IMG[(🌐 Base ML Images: PyTorch, CUDA)]
    end

    CMD1 -->|REST API| DAEMON
    CMD2 -->|REST API| DAEMON
    CMD3 -->|REST API| DAEMON

    DAEMON <--> IMAGES
    DAEMON <--> CONTAINERS
    CONTAINERS <--> VOLUMES
    DAEMON <-->|Pull / Push| REG_IMG
```

---

## ⚖️ 3. Virtual Machines vs. Docker Containers

Unlike Virtual Machines (VMs), which virtualize hardware and run a full Guest Operating System for every instance, Docker containers share the **Host OS Kernel** and isolate processes at the OS level using Linux **Namespaces** and **Control Groups (cgroups)**.

```mermaid
graph TB
    subgraph VM_Arch ["🖥️ Virtual Machine Architecture"]
        direction TB
        App1[ML App A] --> Bins1[Bins/Libs] --> GuestOS1[Guest OS - Ubuntu]
        App2[ML App B] --> Bins2[Bins/Libs] --> GuestOS2[Guest OS - CentOS]
        GuestOS1 --> Hypervisor[Hypervisor - VMware/KVM]
        GuestOS2 --> Hypervisor
        Hypervisor --> HostOS1[Host OS] --> HW1[Physical Hardware / GPUs]
    end

    subgraph Docker_Arch ["🐳 Docker Container Architecture"]
        direction TB
        CApp1[ML App A] --> CBins1[Bins/Libs]
        CApp2[ML App B] --> CBins2[Bins/Libs]
        CBins1 --> Engine[Docker Engine]
        CBins2 --> Engine
        Engine --> HostOS2[Host OS Kernel] --> HW2[Physical Hardware / GPUs]
    end
```

### Detailed Comparison

| Feature | Virtual Machines (VMs) | Docker Containers |
| :--- | :--- | :--- |
| **Isolation Level** | Hardware-level isolation (Full Guest OS). | Process-level isolation (Shares Host OS Kernel). |
| **Startup Time** | Minutes (requires full OS boot sequence). | Milliseconds to seconds. |
| **Resource Overhead** | Heavy (GBs of RAM/disk per Guest OS). | Lightweight (MBs; minimal CPU/RAM overhead). |
| **Image Size** | Large (10 GB – 50+ GB). | Compact (100 MB – 3 GB depending on ML libs). |
| **GPU Passthrough** | Complex PCIe passthrough configuration. | Seamless via NVIDIA Container Toolkit (`--gpus all`). |
| **Portability** | Hypervisor-dependent. | Runs identically on any OS with Docker Engine. |

---

## 🛠️ 4. Writing Dockerfiles for Machine Learning

### 4.1 Key Dockerfile Instructions

| Instruction | Purpose | Example |
| :--- | :--- | :--- |
| `FROM` | Sets the base image for subsequent instructions. | `FROM python:3.11-slim` |
| `WORKDIR` | Sets the working directory inside the container. | `WORKDIR /app` |
| `COPY` | Copies files/directories from host to container. | `COPY requirements.txt .` |
| `RUN` | Executes commands during image build (creates a layer). | `RUN pip install --no-cache-dir -r requirements.txt` |
| `ENV` | Sets environment variables inside the container. | `ENV PYTHONUNBUFFERED=1` |
| `EXPOSE` | Documents the port the container listens on at runtime. | `EXPOSE 8000` |
| `CMD` | Default command executed when container starts (overridable). | `CMD ["uvicorn", "app:app", "--host", "0.0.0.0"]` |
| `ENTRYPOINT` | Configures container to run as an executable (not easily overridden). | `ENTRYPOINT ["python", "train.py"]` |

### 4.2 Layer Caching Strategy for ML Dependencies
Docker builds images in layers and caches each layer. If a file changes, Docker invalidates the cache for that `COPY` step and **all subsequent steps**.

* **Wrong Order:** Copying all source code *before* `pip install` forces Docker to reinstall PyTorch/TensorFlow every time you edit a single line of Python code!
* **Optimal Order:** Copy `requirements.txt` first, install packages, and copy source code last.

### 4.3 Production-Ready ML Dockerfile Example

```dockerfile
# Use official lightweight Python base image
FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered stdout/stderr logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Install system-level dependencies (e.g., for OpenCV or compiling packages)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy ONLY requirements first to leverage Docker layer caching
COPY requirements.txt .

# Install Python ML libraries without storing pip cache
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Create a non-root user for security
RUN useradd -m mluser
USER mluser

# Copy application code and serialized model artifacts
COPY --chown=mluser:mluser src/ ./src/
COPY --chown=mluser:mluser models/ ./models/

# Expose inference API port
EXPOSE 8000

# Start FastAPI server using Uvicorn
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## 💾 5. Data, Models & Persistent Storage

Containers are **ephemeral** by default—when a container is deleted, any data written inside its writable layer is lost. For ML workflows, datasets and trained checkpoints must persist independently of container lifecycles.

### 5.1 Storage Options Comparison

| Storage Type | Management | Best ML Use Case | Command Syntax |
| :--- | :--- | :--- | :--- |
| **Volumes** | Managed by Docker (`/var/lib/docker/volumes/`). | Storing trained model weights, checkpoints, experiment logs, and databases. | `-v ml_models:/app/models` |
| **Bind Mounts** | Mapped directly to a host filesystem path. | Active development: live-editing training scripts or accessing local datasets. | `-v $(pwd)/data:/app/data` |
| **tmpfs Mounts** | Stored strictly in host system RAM (volatile). | Sensitive API keys, temporary feature caching, high-speed I/O scratch space. | `--tmpfs /app/cache` |

### 5.2 Practical Storage Commands

```bash
# 1. Create a named volume for trained models
docker volume create model_artifacts

# 2. Run a training container mounting local dataset (read-only) and model volume
docker run --rm \
  -v $(pwd)/datasets:/app/data:ro \
  -v model_artifacts:/app/models \
  ml-trainer:latest python train.py --epochs 20
```

---

## 🚀 6. GPU Acceleration with NVIDIA Docker

Standard Docker containers cannot access host GPUs out of the box because GPUs require kernel-level drivers and specialized runtime libraries.

### 6.1 How GPU Containerization Works
The **NVIDIA Container Toolkit** bridges the host NVIDIA driver with the Docker runtime, injecting GPU device nodes (`/dev/nvidia*`) and driver libraries into the container at runtime.

```mermaid
flowchart TB
    Container["🐳 ML Container (PyTorch + CUDA Toolkit)"]
    Toolkit["🔧 NVIDIA Container Toolkit (nvidia-container-runtime)"]
    Driver["⚙️ Host NVIDIA GPU Driver"]
    Hardware["🎮 Physical NVIDIA GPU (A100 / H100 / RTX 4090)"]

    Container --> Toolkit
    Toolkit --> Driver
    Driver --> Hardware
```

### 6.2 Running GPU-Enabled Containers

```bash
# Expose all available host GPUs to the container
docker run --gpus all --rm nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi

# Expose specific GPUs (e.g., GPU 0 and GPU 1) for multi-GPU training
docker run --gpus '"device=0,1"' \
  -v $(pwd)/checkpoints:/app/checkpoints \
  pytorch-training:latest torchrun --nproc_per_node=2 train.py
```

### 6.3 GPU Base Image Selection Guide

| Image Tag Pattern | Includes | Size | When to Use |
| :--- | :--- | :--- | :--- |
| `nvidia/cuda:12.4.1-base-ubuntu22.04` | Minimal CUDA runtime only. | ~150 MB | Pre-compiled binaries with minimal dependencies. |
| `nvidia/cuda:12.4.1-runtime-ubuntu22.04` | CUDA math libraries (cuBLAS, cuFFT, cuDNN). | ~1.5 GB | Running inference with pre-built PyTorch/TensorFlow wheels. |
| `nvidia/cuda:12.4.1-devel-ubuntu22.04` | Full compiler toolchain (`nvcc`, headers). | ~4.5 GB | Compiling custom CUDA C++ extensions (e.g., FlashAttention, vLLM). |
| `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime` | Python, Conda, PyTorch, CUDA, cuDNN pre-installed. | ~3.5 GB | Ready-to-use deep learning training and inference. |

---

## 🎼 7. Multi-Container ML Workflows with Docker Compose

Real-world ML systems rarely consist of a single container. **Docker Compose** uses a declarative `docker-compose.yml` file to orchestrate multiple interconnected services (e.g., Inference API, Redis Feature Cache, MLflow Tracking Server, Postgres Metadata DB).

### 7.1 Multi-Container ML Architecture

```mermaid
flowchart LR
    Client[🌐 Client Request] --> API[🚀 FastAPI Inference Container]
    API <-->|Cache Lookup| Redis[(⚡ Redis Feature Store)]
    API -->|Log Metrics| MLflow[📊 MLflow Tracking Server]
    MLflow <--> DB[(🗄️ PostgreSQL DB)]
    MLflow <--> MinIO[(📦 MinIO S3 Artifact Store)]
```

### 7.2 Complete `docker-compose.yml` Example

```yaml
version: "3.9"

services:
  # 1. Machine Learning Inference Service
  ml-api:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: fraud_detection_api
    ports:
      - "8000:8000"
    environment:
      - REDIS_HOST=redis-cache
      - MLFLOW_TRACKING_URI=http://mlflow-server:5000
    volumes:
      - model_store:/app/models:ro
    depends_on:
      - redis-cache
      - mlflow-server
    restart: unless-stopped

  # 2. Low-Latency Feature Store / Prediction Cache
  redis-cache:
    image: redis:7.2-alpine
    container_name: feature_cache
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data

  # 3. Experiment & Model Registry Server
  mlflow-server:
    image: ghcr.io/mlflow/mlflow:v2.16.0
    container_name: mlflow_tracking
    ports:
      - "5000:5000"
    command: mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root /mlruns
    volumes:
      - mlflow_artifacts:/mlruns

volumes:
  model_store:
  redis_data:
  mlflow_artifacts:
```

---

## 🏗️ 8. Advanced Concepts & Optimization

### 8.1 Multi-Stage Builds for Slim ML Images
ML images often balloon to 5–10 GB due to build compilers (`gcc`, `g++`), pip caches, and intermediate artifacts. **Multi-stage builds** compile dependencies in a heavy "builder" stage and copy only the runtime artifacts into a slim final image.

```dockerfile
# --- STAGE 1: Builder ---
FROM python:3.11-slim AS builder

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++

COPY requirements.txt .
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /build/wheels -r requirements.txt

# --- STAGE 2: Final Runtime Image ---
FROM python:3.11-slim

WORKDIR /app
COPY --from=builder /build/wheels /wheels
RUN pip install --no-cache /wheels/* && rm -rf /wheels

COPY src/ ./src/
CMD ["python", "src/serve.py"]
```

### 8.2 Image Size Compression Formula
Reducing image size directly improves CI/CD deployment speed and cold-start latency in serverless/Kubernetes autoscaling:

$$\text{Size Reduction (\%)} = \left( \frac{\text{Original Image Size} - \text{Optimized Image Size}}{\text{Original Image Size}} \right) \times 100$$

$$\text{Container Startup Latency} \approx T_{\text{image\_pull}} + T_{\text{container\_init}} + T_{\text{model\_load}}$$

Where:
$$T_{\text{image\_pull}} = \frac{\text{Compressed Image Size (MB)}}{\text{Network Bandwidth (MB/s)}}$$

### 8.3 `.dockerignore` for Machine Learning
Without a `.dockerignore` file, `docker build` sends the entire directory (including multi-gigabyte datasets, `.git` history, and virtual environments) to the Docker daemon as build context.

```text
# .dockerignore
.git/
.venv/
venv/
__pycache__/
*.pyc
data/raw/
datasets/
notebooks/*.ipynb
.env
*.log
```

### 8.4 Multi-Architecture Builds (`docker buildx`)
ML engineers often develop on ARM64 Macs (Apple Silicon M1/M2/M3/M4) while deploying to x86_64 (`linux/amd64`) cloud servers.

```bash
# Build and push cross-platform image for both ARM64 and AMD64
docker buildx build --platform linux/amd64,linux/arm64 -t username/ml-service:v1.0 --push .
```

---

## 🌍 9. Real-World Use Cases & Architectures

1. **Reproducible Model Training Pipelines:** Packaging training scripts into versioned containers orchestrated by **Kubeflow Pipelines**, **Apache Airflow**, or **Metaflow**.
2. **Low-Latency Online Inference Microservices:** Wrapping models in **FastAPI**, **Triton Inference Server**, or **TorchServe** inside containers behind an API Gateway and Load Balancer.
3. **Batch Scoring Jobs:** Spinning up ephemeral containers on **AWS Batch** or **Google Cloud Run Jobs** to score millions of records overnight and terminate upon completion.
4. **LLM & Generative AI Serving:** Deploying open-weights LLMs (Llama, Mistral) using containerized inference engines like **vLLM** or **Text Generation Inference (TGI)** with quantized weights.
5. **CI/CD Automated Model Validation:** Running automated unit tests, data drift checks, and model evaluation benchmarks inside isolated Docker containers on every Git pull request.

---

## ✅ 10. Advantages & ⚠️ Limitations

| Category | Key Points |
| :--- | :--- |
| **✅ Advantages** | • **Environment Parity:** Identical behavior from laptop to production.<br>• **Rapid Rollbacks:** Instant rollback to `model-api:v1.2` if `v1.3` degrades in accuracy.<br>• **Dependency Isolation:** Zero conflict between CUDA, Python, and C++ system libraries.<br>• **Cloud Agnostic:** Avoids vendor lock-in across AWS ECS, GCP Cloud Run, and Azure AKS.<br>• **Resource Governance:** Enforces strict CPU (`--cpus`), RAM (`--memory`), and GPU quotas. |
| **⚠️ Limitations** | • **Large Image Bloat:** Deep learning frameworks (PyTorch + CUDA) easily exceed 4–8 GB.<br>• **Shared Kernel Security:** A kernel vulnerability affects all containers on the host.<br>• **Stateful Complexity:** Managing distributed datasets and databases requires external storage.<br>• **Shared Memory Bottlenecks:** Default `/dev/shm` is 64 MB, causing PyTorch multi-worker `DataLoader` crashes unless `--shm-size` is increased. |

---

## 💡 11. Best Practices & ❌ Common Mistakes

### 11.1 Essential ML Docker Best Practices
* **Pin Exact Dependency Versions:** Use `torch==2.4.0` instead of `torch` to prevent silent breaking upgrades.
* **Use Specific Base Image Tags:** Use `python:3.11.9-slim` instead of `python:latest` for deterministic builds.
* **Run as Non-Root User:** Mitigate container breakout risks by creating a dedicated unprivileged user (`USER mluser`).
* **Separate Code from Large Model Weights:** Either download models from S3/GCS at container startup or mount them via read-only volumes rather than baking 20 GB LLM weights directly into Docker layers.
* **Implement Health Checks:** Add `HEALTHCHECK` instructions so orchestrators know when a heavy model has finished loading into memory.

### 11.2 Common Mistakes & Fixes

| ❌ Common Mistake | 💥 Consequence | ✅ Recommended Solution |
| :--- | :--- | :--- |
| Default `--shm-size` (64 MB) with PyTorch `num_workers > 0` | `RuntimeError: DataLoader worker exited unexpectedly` | Pass `--shm-size=8g` or `--ipc=host` when running training containers. |
| Copying entire project before `pip install` | Rebuilds take 10+ minutes on every minor code change | Copy `requirements.txt` first, run `pip install`, then copy `src/`. |
| Hardcoding API keys / S3 credentials in `Dockerfile` | Secrets remain permanently visible in `docker history` | Pass secrets at runtime via `--env-file .env` or secret managers. |
| Missing `.dockerignore` file | Docker daemon hangs copying 50 GB local datasets | Exclude `data/`, `.git/`, and `venv/` in `.dockerignore`. |
| Running `pip install` without `--no-cache-dir` | Adds hundreds of megabytes of unused wheel caches | Always use `pip install --no-cache-dir -r requirements.txt`. |

---

## 🧪 12. Practical Mini-Project: End-to-End ML API

Below is a complete, runnable containerized Iris classification microservice using **Scikit-Learn** and **FastAPI**.

### 12.1 Project Directory Structure
```text
ml-docker-project/
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── train.py
└── app.py
```

### 12.2 Step 1: Dependencies (`requirements.txt`)
```text
fastapi==0.115.0
uvicorn==0.30.6
scikit-learn==1.5.2
joblib==1.4.2
pydantic==2.9.2
```

### 12.3 Step 2: Model Training Script (`train.py`)
```python
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# Load dataset and train model
X, y = load_iris(return_X_y=True)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X, y)

# Save serialized model artifact
joblib.dump(clf, "iris_model.joblib")
print("Model saved successfully as iris_model.joblib")
```

### 12.4 Step 3: FastAPI Inference Server (`app.py`)
```python
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Iris ML Inference API")
model = joblib.load("iris_model.joblib")
CLASS_NAMES = ["setosa", "versicolor", "virginica"]

class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict(features: IrisFeatures):
    data = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])
    pred_idx = int(model.predict(data)[0])
    probabilities = model.predict_proba(data)[0].tolist()
    return {
        "predicted_class": CLASS_NAMES[pred_idx],
        "confidence": round(max(probabilities), 4)
    }
```

### 12.5 Step 4: `Dockerfile`
```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY train.py app.py ./

# Train model during build so artifact is packaged inside image
RUN python train.py

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 12.6 Step 5: Build, Run & Test Commands
```bash
# Build the Docker image
docker build -t iris-ml-api:v1 .

# Run container in detached mode
docker run -d --name iris-service -p 8000:8000 iris-ml-api:v1

# Send a live prediction request
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

---

## 🎯 13. Technical Interview Preparation

1. **Q: How does `CMD` differ from `ENTRYPOINT` in an ML Dockerfile?**
   * **A:** `ENTRYPOINT` defines the fixed executable that always runs when the container starts (e.g., `ENTRYPOINT ["python", "train.py"]`), whereas `CMD` provides default arguments that can be easily overridden at runtime via `docker run image --epochs 50`.
2. **Q: Why do PyTorch `DataLoader` scripts frequently crash inside Docker containers?**
   * **A:** PyTorch uses shared memory (`/dev/shm`) for inter-process communication across worker processes. Docker defaults `/dev/shm` to **64 MB**, causing bus errors. Increasing it via `--shm-size=8g` resolves the issue.
3. **Q: Should you bake large model weights (e.g., 15 GB LLM weights) directly into a Docker image?**
   * **A:** Generally **no**. Baking huge weights creates slow CI/CD builds, bloated registries, and high pull latency. Instead, store weights in object storage (AWS S3/GCS) and mount them via volumes or download them dynamically at container startup.
4. **Q: What is the difference between `COPY` and `ADD` in a Dockerfile?**
   * **A:** `COPY` transparently copies local files/directories into the container. `ADD` has extra magic features (auto-extracting `.tar` archives and fetching remote URLs). Best practice is to always prefer `COPY` for predictability.
5. **Q: How do you debug a failing ML container that crashes immediately upon startup?**
   * **A:** Inspect logs with `docker logs <container_id>`, override the entrypoint to open an interactive shell (`docker run -it --entrypoint /bin/bash <image>`), or inspect exit codes via `docker inspect <container_id>`.

---

## ⚡ 14. Quick Revision & Cheat Sheet

### 14.1 Essential Docker CLI Commands for ML

| Task | Command |
| :--- | :--- |
| **Build image from Dockerfile** | `docker build -t ml-app:v1 .` |
| **Run container with GPU & Volume** | `docker run --gpus all -it --rm -v $(pwd):/app ml-app:v1` |
| **Run background API service** | `docker run -d -p 8000:8000 --name api ml-app:v1` |
| **View real-time container logs** | `docker logs -f api` |
| **Open shell inside running container** | `docker exec -it api /bin/bash` |
| **Monitor CPU, RAM & I/O usage** | `docker stats` |
| **Start multi-container stack** | `docker compose up -d --build` |
| **Clean up unused images & cache** | `docker system prune -af` |

### 14.2 Core Formulas Summary

* **Image Layer Caching Efficiency:**
  $$\text{Build Time} = \sum_{i=1}^{k} T_{\text{cached\_layer}_i} + \sum_{j=k+1}^{n} T_{\text{rebuilt\_layer}_j} \quad \text{where } T_{\text{cached}} \approx 0$$

* **Container Memory Limit Enforcement:**
  $$\text{Container RSS Memory} + \text{Page Cache} \le \text{Memory Limit}_{\text{cgroups}} \implies \text{OOMKilled (Exit Code 137) if exceeded}$$

### 14.3 MLOps Containerization Roadmap

```mermaid
flowchart LR
    Step1["1️⃣ Local Prototyping<br/>(Bind Mounts + Jupyter)"] --> Step2["2️⃣ Reproducible Build<br/>(Slim Dockerfile + .dockerignore)"]
    Step2 --> Step3["3️⃣ GPU Training<br/>(NVIDIA Toolkit + --shm-size)"]
    Step3 --> Step4["4️⃣ Multi-Service Stack<br/>(Docker Compose + FastAPI + Redis)"]
    Step4 --> Step5["5️⃣ Cloud Production<br/>(Registry Push + Kubernetes / Autoscaling)"]
```

---

## 📚 Official Documentation & References

- [Docker – Documentation](https://docs.docker.com/)
- [Docker – Dockerfile Reference](https://docs.docker.com/reference/dockerfile/)
- [Docker – Compose Documentation](https://docs.docker.com/compose/)
- [Docker – Storage & Volumes](https://docs.docker.com/engine/storage/)
- [Docker – Multi-stage Builds](https://docs.docker.com/build/building/multi-stage/)
- [Docker – Buildx CLI Reference](https://docs.docker.com/reference/cli/docker/buildx/build/)
- [NVIDIA – Container Toolkit Documentation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html)
- [FastAPI – Documentation](https://fastapi.tiangolo.com/)
- [Pydantic – Documentation](https://docs.pydantic.dev/latest/)
- [Uvicorn – Documentation](https://uvicorn.dev/)
- [MLflow – Documentation](https://mlflow.org/docs/latest/index.html)
- [Redis – Documentation](https://redis.io/docs/latest/)
- [PyTorch – DataLoader & torch.utils.data](https://docs.pytorch.org/docs/stable/data.html)
- [Scikit-learn – RandomForestClassifier API](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [Joblib – joblib.dump API](https://joblib.readthedocs.io/en/stable/generated/joblib.dump.html)
- [NumPy – User Guide](https://numpy.org/doc/stable/user/index.html)
