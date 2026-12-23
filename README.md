# 🩺 XRAYGPT — Chest X-Ray Report Generation & Multilingual AI Workstation

An end-to-end multimodal radiology web application that scans chest X-ray images using a Vision-Language Model (**BLIP CXR**), structures truthful clinical reports with a **Large Language Model**, automatically exports a **2-page multilingual clinical PDF report** (with localized Receipt/Report IDs), and provides a **strictly report-grounded multilingual AI chatbot**.

![Homepage Hero & Animated Thoracic Scanner](images/home-hero-en.jpg)

---

## Overview

XRAYGPT is designed for medical students, educators, and clinical decision-support demonstrations. Starting from a chest radiograph, the application:

- **Opens with an animated Thoracic Radiology Homepage (`/`)** featuring a live sweeping X-ray scanner visualization, anatomical telemetry markers, ECG waveform, and workflow overview.
- **Provides a structured Patient & X-Ray Intake Form (`/generate`)** capturing Patient Name (First, Middle, Last), Date of Birth, Phone, Email, Gender, Blood Group, Smoking History, X-Ray View (`PA`, `AP`, `Lateral`), Past Health Issues, Known Allergies, and optional Past Medical Certificate upload.
- **Scans & Explains Findings Without Fabrication** using deterministic VLM decoding (`nathansutton/generate-cxr`) and strict LLM grounding, opening every report with an **"In Simple Words (What Actually Happened)"** summary.
- **Auto-Downloads a 2-Page Clinical PDF Report** containing Diagnostic Centre Information, Localized Report/Receipt ID, Report Date & Time, Patient Information, Examination Details, Past Health Issues & Certificate Reference, Embedded X-Ray Image, Detailed Findings, Impression / Conclusion, Recommendations, Radiologist Details, and Signature & Verification.
- **Supports Full 5-Language Localization (`EN`, `HI`, `UR`, `NO`, `ES`)**: Switching the language translates the entire UI, generated report, chatbot replies, off-topic refusals, PDF headings/body, and even the **Receipt/Report ID** & downloaded PDF filename (with HarfBuzz Unicode text shaping for Hindi Devanagari and Urdu Perso-Arabic RTL).
- **Enforces Report-Locked Chatbot Guardrails**: Answers questions grounded strictly in the generated report and rejects gibberish or unrelated off-topic questions.

---

## Screenshots

### 1. Animated Chest X-Ray Homepage & Thoracic Scanner
![Homepage Hero](images/home-hero-en.jpg)

### 2. Multilingual Interface (Live Hindi Example & Language Switcher)
![Homepage in Hindi](images/home-hero-hi.jpg)
![Multilingual Access & CTA](images/multilingual-cta.jpg)

### 3. Workflow Architecture & Clinical Capabilities
![How Our Chest X-Ray System Works](images/how-it-works.jpg)
![Clinical Capabilities](images/capabilities.jpg)

### 4. Chest X-Ray Upload & Patient Intake Workstation (`/generate`)
![Upload Form & Model Pipeline](images/intake-form-upload.jpg)
![Patient Details & Past Health Issues](images/intake-form-details.jpg)

### 5. Generated Report, Simple-Words Summary, X-Ray Viewer & Auto-PDF
![Generated Report & X-Ray Viewer](images/report-generated.jpg)

### 6. Grounded AI Chatbot & Off-Topic Guardrails
![Chatbot Answering Report Question](images/chatbot-answer.jpg)
![Chatbot Off-Topic Refusal](images/chatbot-guardrail.jpg)

---

## Models & Pipeline

- **Vision-Language Model (VLM):** `nathansutton/generate-cxr` (BLIP trained on chest radiographs using the `indication:` prompt format).
- **Large Language Model (LLM):** `Qwen/Qwen2.5-1.5B-Instruct` by default (ungated, multilingual, ~3.85 GB total VRAM with BLIP in `float16` on GPU). Configurable via `LLM_MODEL_NAME` and `HUGGING_FACE_HUB_TOKEN` in `.env`.
- **PDF Engine:** `fpdf2` + `uharfbuzz` + `python-bidi` for 2-page A4 PDF generation with full Indic/Arabic text shaping (`Arial` + `Nirmala UI` fallback).
- **Compute:** Runs automatically on **NVIDIA CUDA GPU** (`float16`/`bfloat16`) when available, with CPU fallback (`float32`).

---

## Features

- 🔍 **Vision-Language X-Ray Scanning** with image validation and zero fabricated fallback reports
- 💡 **Simple-Words Summary First** explaining what the scan shows in everyday language
- 📄 **Automatic 2-Page Clinical PDF Download** covering all 11 clinical & verification sections
- 🌐 **Multilingual UI, Reports, PDFs & Receipt IDs** (`English`, `हिन्दी`, `اردو`, `Norsk`, `Español`)
- 💬 **Grounded AI Chatbot** with automatic detection and refusal of unrelated or gibberish queries
- 🔎 **Interactive 1x–5x X-Ray Hover Zoom** alongside the generated report
- 📝 **Medical Student Notes & Keyword Copy** for educational review
- 🌗 **PACS Dark Mode & Clinical Light Mode** persisted across pages

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| Backend | Python 3.12, Flask, PyTorch (CUDA / CPU), Hugging Face Transformers |
| PDF Generation | `fpdf2`, `uharfbuzz`, `python-bidi`, Pillow |
| Frontend | HTML5, CSS3, Vanilla JS, Bootstrap 5, Font Awesome |
| AI Models | `nathansutton/generate-cxr` (BLIP CXR), `Qwen/Qwen2.5-1.5B-Instruct` |

---

## Application Architecture

- `app.py`: Main Flask application (`/`, `/generate`, `/predict`, `/download-report/<report_id>`, `/chat`), VLM/LLM loading, grounded structuring, and chatbot guardrails
- `pdf_report.py`: 2-page A4 multilingual PDF generator with HarfBuzz shaping and embedded X-ray image
- `localization.py`: Translations, localized Receipt/Report IDs (`XR-`, `रसीद-`, `رسید-`, `KVITT-`, `RECIBO-`), localized filenames, and prompt language helpers
- `static/i18n.js`: Client-side 5-language UI switcher and form language synchronization
- `templates/base.html`: Shared PACS Dark / Clinical Light theme, navbar, language selector, and theme toggle
- `templates/home.html`: Animated chest X-ray homepage with sweeping laser scan SVG, HUD telemetry, and pipeline overview
- `templates/index.html`: Patient intake workstation, live thumbnail preview, hover zoom viewer, PDF auto-download, student notes, and chatbot

---

## Getting Started (Windows PowerShell)

### Prerequisites
- Python 3.9+ (tested on Python 3.12)
- NVIDIA CUDA GPU recommended (tested on RTX 3050 6 GB Laptop GPU)

### Setup Instructions

```powershell
# 1. Clone the repository
git clone https://github.com/ammarlodhi255/Chest-xray-report-generation-app-using-VLM-and-LLM.git
cd Chest-xray-report-generation-app-using-VLM-and-LLM

# 2. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# (Optional for NVIDIA GPU on Windows) Install CUDA-enabled PyTorch:
pip install --upgrade --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 4. Run the application
.\venv\Scripts\python.exe app.py
```

Then open **`http://127.0.0.1:5000`** in your browser.

*(Optional)* To use a different gated Hugging Face LLM, create a `.env` file with `LLM_MODEL_NAME=...` and `HUGGING_FACE_HUB_TOKEN=...`.
