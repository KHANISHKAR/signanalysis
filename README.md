<div align="center">

# 🔍 DocVerify

### AI-Powered Document Analysis & Signature Verification

A full-stack application that uses deep learning to extract handwritten text from scanned documents and verify signatures against known references using a Siamese Convolutional Neural Network (SigNet).

---

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## 📋 Table of Contents

- [Features](#-features)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Prerequisites](#-prerequisites)
- [Installation](#-installation)
  - [Step 1 — Clone / Download the Project](#step-1--clone--download-the-project)
  - [Step 2 — Verify Python Version](#step-2--verify-python-version)
  - [Step 3 — Install Dependencies](#step-3--install-dependencies)
  - [Step 4 — (Optional) Train SigNet from Scratch](#step-4--optional-train-signet-from-scratch)
- [Running the Application](#-running-the-application)
- [Usage Guide](#-usage-guide)
- [API Reference](#-api-reference)
- [Pipeline Details](#-pipeline-details)
- [Troubleshooting](#-troubleshooting)

---

## ✨ Features

| Feature | Description |
|---|---|
| **OCR Text Extraction** | Extracts handwritten text from scanned documents using Microsoft's TrOCR (Transformer-based OCR) large model |
| **Signature Verification** | Verifies signatures using a custom Siamese CNN (SigNet) trained on the CEDAR dataset |
| **Region Detection** | Automatically separates text regions from signature regions using connected component analysis |
| **Image Preprocessing** | Deskewing, denoising, and binarisation for clean input |
| **Drag & Drop UI** | Intuitive web interface with drag-and-drop upload for documents and reference signatures |
| **Reference Management** | Add, view, and delete reference signatures through the UI |
| **Confidence Scoring** | Provides percentage-based confidence scores with per-reference breakdowns |

---

## 🏗 Architecture

```
┌──────────────────────────────────────────────────────────┐
│                     FRONTEND (Browser)                   │
│  index.html  +  style.css  +  app.js                     │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────┐  │
│  │  Reference   │  │   Document   │  │    Results     │  │
│  │  Management  │  │   Upload     │  │    Display     │  │
│  └──────┬──────┘  └──────┬───────┘  └───────▲────────┘  │
└─────────┼────────────────┼──────────────────┼────────────┘
          │ REST API       │ REST API         │ JSON
┌─────────▼────────────────▼──────────────────┼────────────┐
│                  BACKEND (FastAPI)                        │
│                                                          │
│  ┌──────────┐  ┌──────────────┐  ┌──────┐  ┌─────────┐  │
│  │preprocess│→ │region_detector│→ │ ocr  │  │ verify  │  │
│  │  .py     │  │    .py       │  │ .py  │  │  .py    │  │
│  └──────────┘  └──────────────┘  └──────┘  └─────────┘  │
│       ▲                              │          │        │
│       │                     TrOCR Model    SigNet Model  │
│    OpenCV                  (HuggingFace)   (PyTorch)     │
└──────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
DocVerify/
├── index.html                  # Frontend — main HTML page
├── style.css                   # Frontend — styles
├── app.js                      # Frontend — JavaScript logic
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variables template
├── .gitignore                  # Git ignore rules
├── metadata.json               # Project metadata
│
├── backend/
│   ├── main.py                 # FastAPI server entry point
│   ├── preprocess.py           # Image preprocessing (deskew, denoise, binarise)
│   ├── region_detector.py      # Text/signature region separation
│   ├── ocr.py                  # Handwritten text extraction (TrOCR)
│   ├── verify.py               # Signature verification (SigNet)
│   ├── requirements.txt        # Backend-specific dependencies
│   └── init_dirs.py            # Directory initialisation utility
│
└── models/
    ├── signet.py               # SigNet model architecture (Siamese CNN)
    ├── signet_weights.pth      # Pre-trained SigNet weights (~435 MB)
    ├── train_signet.py         # Training script (CEDAR dataset)
    └── download_cedar.py       # CEDAR dataset downloader
```

---

## ⚙ Prerequisites

Before you begin, make sure you have the following installed:

| Requirement | Version | Check Command |
|---|---|---|
| **Python** | 3.10 or 3.11 (recommended) | `python --version` or `py -3.11 --version` |
| **pip** | Latest | `pip --version` |
| **Git** | Any | `git --version` |
| **Disk Space** | ~5 GB free | For models and dependencies |
| **Internet** | Required | For downloading models on first run |

> [!IMPORTANT]
> **Python 3.11 is strongly recommended.** Python 3.12+ may have compatibility issues with some dependencies. Python 3.14 is **not supported** by PyTorch/transformers at this time.

> [!TIP]
> On Windows with multiple Python versions installed, use `py -0p` to list all available versions and `py -3.11` to explicitly use Python 3.11.

---

## 📦 Installation

### Step 1 — Clone / Download the Project

```bash
git clone <repository-url>
cd DocVerify
```

Or download and extract the ZIP file, then open a terminal in the project folder.

---

### Step 2 — Verify Python Version

**Windows (multiple Python versions):**

```powershell
# List all installed Python versions
py -0p

# Verify Python 3.11 is available
py -3.11 --version
# Expected output: Python 3.11.x
```

**macOS / Linux:**

```bash
python3.11 --version
# Expected output: Python 3.11.x
```

If Python 3.11 is not installed, download it from [python.org/downloads](https://www.python.org/downloads/release/python-3119/).

---

### Step 3 — Install Dependencies

#### Option A: CPU-Only (Recommended for most users)

**Windows:**

```powershell
# Install PyTorch (CPU version — smaller download)
py -3.11 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install all remaining dependencies
py -3.11 -m pip install fastapi "uvicorn[standard]" python-multipart transformers Pillow opencv-python numpy scipy scikit-learn
```

**macOS / Linux:**

```bash
# Install PyTorch (CPU version)
python3.11 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install all remaining dependencies
python3.11 -m pip install fastapi "uvicorn[standard]" python-multipart transformers Pillow opencv-python numpy scipy scikit-learn
```

#### Option B: GPU (CUDA) — For faster inference

```powershell
# Replace 'cu124' with your CUDA version (cu118, cu121, cu124)
py -3.11 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install remaining dependencies (same as above)
py -3.11 -m pip install fastapi "uvicorn[standard]" python-multipart transformers Pillow opencv-python numpy scipy scikit-learn
```

> [!NOTE]
> The first time you run the application, the **TrOCR model** (~2.2 GB) will be automatically downloaded from HuggingFace Hub and cached at `~/.cache/huggingface/`. This is a one-time download.

---

### Step 4 — (Optional) Train SigNet from Scratch

Pre-trained weights are already included at `models/signet_weights.pth`. **Skip this step** unless you want to retrain the model.

<details>
<summary><b>Click to expand training instructions</b></summary>

#### 4a. Download the CEDAR Dataset

```powershell
cd models
py -3.11 download_cedar.py
```

This downloads the CEDAR signature dataset (`signatures.rar`). You will need to:
1. Install an extraction tool (e.g., WinRAR, 7-Zip)
2. Extract to `models/signatures/` so you have:
   ```
   models/signatures/full_org/original_1_1.png ...
   models/signatures/full_forg/forgeries_1_1.png ...
   ```

#### 4b. Train the Model

```powershell
cd models
py -3.11 train_signet.py
```

- **Duration:** ~20 minutes on GPU, longer on CPU
- **Output:** Saves best model to `models/signet_weights.pth`
- **Epochs:** 50 (with early saving of best validation loss)
- **Architecture:** Siamese CNN with contrastive loss

</details>

---

## 🚀 Running the Application

### Start the Backend Server

**Windows:**

```powershell
cd backend
py -3.11 main.py
```

**macOS / Linux:**

```bash
cd backend
python3.11 main.py
```

### Expected Startup Output

```
INFO:     Will watch for changes in these directories: ['...\backend']
INFO:     Uvicorn running on http://0.0.0.0:3000 (Press CTRL+C to quit)
INFO:     Started reloader process [...] using WatchFiles
INFO:     Started server process [...]
INFO:     Waiting for application startup.
Loading weights: 100%|██████████| 635/635 [00:00<00:00]
INFO:     Application startup complete.
```

> [!WARNING]
> On the **first run**, startup will take several minutes as the TrOCR model (~2.2 GB) is downloaded and cached. Subsequent starts will be much faster.

### Access the Application

Open your browser and navigate to:

```
http://localhost:3000
```

The frontend is served directly by the FastAPI backend — no separate frontend server is needed.

### Stop the Server

Press `Ctrl + C` in the terminal to gracefully shut down.

---

## 📖 Usage Guide

### Step 1: Add Reference Signatures

1. In the **Reference Signatures** section, click the drop zone or drag a signature image (JPEG/PNG)
2. Enter the signer's name in the text field
3. Click **Add**
4. Repeat for multiple reference signatures (more references = better accuracy)

### Step 2: Upload a Document

1. In the **Document Analysis** section, click the drop zone or drag a scanned document image
2. Supported formats: JPEG, PNG, or PDF
3. A preview will appear for image files

### Step 3: Analyse

1. Click **Analyse Document**
2. Wait for processing (may take 10–30 seconds depending on document size)
3. Results will appear below with:
   - **Extracted Text** — OCR output from the document
   - **Signature Verdict** — `Legit`, `Forged`, or `No references`
   - **Confidence Score** — Percentage-based similarity metric
   - **Score Breakdown** — Per-reference comparison scores

---

## 📡 API Reference

The backend exposes a REST API at `http://localhost:3000`:

### `GET /`
Returns the frontend HTML page.

### `GET /references`
List all stored reference signatures.

**Response:**
```json
{
  "references": ["Alice", "Bob"]
}
```

### `POST /references`
Upload a new reference signature.

**Body:** `multipart/form-data`
| Field | Type | Description |
|---|---|---|
| `file` | File (JPEG/PNG) | Signature image |
| `name` | String | Signer's name |

**Response:**
```json
{
  "success": true,
  "name": "Alice",
  "total": 1
}
```

### `DELETE /references/{name}`
Delete a reference signature by name.

### `POST /analyse`
Analyse a document for text and signature verification.

**Body:** `multipart/form-data`
| Field | Type | Description |
|---|---|---|
| `document` | File (Image/PDF) | Scanned document |

**Response:**
```json
{
  "extracted_text": "Dear Sir, ...",
  "verdict": "Legit",
  "confidence": 87.5,
  "matched_ref": "Alice",
  "all_scores": [
    {"name": "Alice", "score": 0.875},
    {"name": "Bob", "score": 0.623}
  ],
  "sig_bbox": {"x": 400, "y": 800, "w": 300, "h": 100}
}
```

---

## 🔬 Pipeline Details

The document analysis pipeline follows these stages:

### 1. Preprocessing (`preprocess.py`)

| Step | Method | Purpose |
|---|---|---|
| Load | `cv2.imread()` | Read the uploaded image |
| Grayscale | `cv2.cvtColor()` | Convert to single channel |
| Deskew | Hough Line Transform | Detect and correct document skew angle |
| Denoise | `cv2.fastNlMeansDenoising()` | Remove scanner noise |
| Binarise | Otsu's Thresholding | Convert to clean black & white |

### 2. Region Detection (`region_detector.py`)

| Step | Method | Purpose |
|---|---|---|
| Invert | `cv2.bitwise_not()` | Prepare for connected components |
| Components | `cv2.connectedComponentsWithStats()` | Find text/signature blobs |
| Filter | Area threshold (>100px) | Remove noise artifacts |
| Classify | Position + aspect ratio heuristic | Separate text vs. signature |
| Fallback | Bottom-right quadrant crop | Default signature region if none detected |

### 3. OCR (`ocr.py`)

| Component | Detail |
|---|---|
| Model | `microsoft/trocr-large-handwritten` (TrOCR) |
| Input | Grayscale image → RGB PIL Image |
| Strategy | Split into 60px horizontal strips for line-by-line extraction |
| Output | Concatenated text lines |

### 4. Signature Verification (`verify.py`)

| Component | Detail |
|---|---|
| Model | Custom SigNet (Siamese CNN, 128-dim embeddings) |
| Input | Signature crop resized to 155×220 grayscale |
| Comparison | Cosine similarity against all reference embeddings |
| Threshold | ≥75% confidence → **Legit**, otherwise → **Forged** |
| Output | Verdict, confidence %, best match name, all scores |

---

## 🔧 Troubleshooting

### `ModuleNotFoundError: No module named 'fastapi'`

Dependencies are not installed. Follow [Step 3](#step-3--install-dependencies) using the correct Python version.

### `No module named 'torch'`

PyTorch is not installed or you're using the wrong Python version. Install with:
```powershell
py -3.11 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### `ImportError: cannot import name 'Inf' from 'numpy'`

Your `scipy` is outdated and incompatible with NumPy 2.x. Upgrade it:
```powershell
py -3.11 -m pip install --upgrade scipy scikit-learn pandas pyarrow
```

### `numpy.dtype size changed, may indicate binary incompatibility`

Some packages were compiled against an older NumPy. Upgrade all data packages:
```powershell
py -3.11 -m pip install --upgrade numpy scipy scikit-learn pandas pyarrow opencv-python
```

### `Python was not found` (Windows)

The `python3` command doesn't exist on Windows. Use `python` or `py -3.11` instead.

### Server starts but first request is slow

The TrOCR model (~2.2 GB) downloads on first run. Wait for `Application startup complete.` in the terminal before using the app.

### `Not enough free disk space` warning

The TrOCR model needs ~2.2 GB of free space in your home directory cache (`~/.cache/huggingface/`). Free up disk space or set a custom cache directory:
```powershell
$env:HF_HOME = "D:\hf_cache"
py -3.11 main.py
```

### Port 3000 already in use

Another process is using port 3000. Either stop it or change the port in `main.py` (line 132):
```python
uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
```

---

## 📄 License

This project is for educational and research purposes.

---

<div align="center">

**Built with ❤️ using FastAPI, PyTorch, and HuggingFace Transformers**

</div>
