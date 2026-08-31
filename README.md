# 👁️ VISUAL SEARCH - Intelligent Cyber Terminal Dashboard

A cyber-terminal web application powered by **Python Flask**, **OpenCV**, **PyTesseract OCR**, and **Scikit-Learn K-Means Clustering**. SearchLens provides real-time in-browser webcam streaming, drag-and-drop image analysis, optical character recognition (OCR), dominant color palette extraction, shape & face detection, and reverse visual knowledge search.

---

## ⚡ Key Features

- **Cyber Terminal UI**: Retro-modern terminal HUD with scanlines, glowing status LEDs, keyboard shortcuts (`[1-5]`, arrow keys, `Enter`, `Space`), and audio-visual feedback.
- **📷 Live Camera & Snapshot Viewport**: Interactive webcam feed (`getUserMedia`) with targeting reticle and instant frame capture.
- **📁 Drag & Drop File Upload**: Supports PNG, JPG, JPEG, and WEBP image uploads with client-side drag-and-drop.
- **📄 Tesseract OCR Text Extraction**: Extracts text, word counts, and confidence scores with one-click clipboard copying.
- **🎨 Dominant Color Palette (K-Means)**: Computes 5 dominant color clusters using Scikit-Learn with interactive click-to-copy HEX values.
- **🔍 Image Quality & Metrics**: Real-time Laplacian variance sharpness/blur analysis, brightness, contrast, and composite quality score.
- **🎯 Object & Face Detection**: Detects faces via Haar Cascades and contour geometry with bounding box visualization.
- **🌐 Reverse Visual Search**: Direct query generator for Google Lens, Bing Visual Search, and keyword queries.
- **📊 Real-time Log Stream**: Live terminal execution logs displaying kernel boot details and execution timestamps.
- **🔐 Operator Authentication Protocol**: Mock operator session protocol with customizable handles.

---

## 🛠️ Tech Stack

- **Backend**: Python 3.9+, Flask, Gunicorn
- **Computer Vision & ML**: OpenCV, NumPy, Pillow, Scikit-Learn (K-Means), PyTesseract
- **Frontend**: Vanilla HTML5, CSS3 (Glassmorphism & Cyberpunk Theme), JavaScript (ES6+), JetBrains Mono & Outfit fonts

---

## 🚀 Quick Start (Local Development)

### 1. Prerequisites
- Python 3.9+ installed
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on your system:
  - **macOS**: `brew install tesseract`
  - **Ubuntu/Debian**: `sudo apt-get install -y tesseract-ocr`
  - **Windows**: Download installer from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki)

### 2. Clone and Install Dependencies
```bash
git clone https://github.com/garv2214/VISUALSEARCH.git
cd VISUALSEARCH
pip install -r requirements.txt
```

### 3. Run the Application
```bash
python app.py
```
Open your browser at `http://127.0.0.1:5000/`.

---

## 🌐 Live Deployment Options

### Option 1: Render (Recommended - Free Tier Available)
1. Fork or push this repository to GitHub.
2. Sign in to [Render](https://render.com/).
3. Click **New +** → **Web Service** → Connect your GitHub repository `VISUALSEARCH`.
4. Configure the service:
   - **Environment**: `Docker` (Render will automatically detect the `Dockerfile` and install Tesseract OCR).
   - **Branch**: `main`
   - **Instance Type**: Free or Starter.
5. Click **Create Web Service**. Your website will be live in 2-3 minutes with a free HTTPS URL!

### Option 2: Railway
1. Sign in to [Railway](https://railway.app/).
2. Click **New Project** → **Deploy from GitHub repo** → Select `garv2214/VISUALSEARCH`.
3. Railway will build using the `Dockerfile` with Tesseract and Gunicorn automatically.
4. Go to **Settings** → **Generate Domain** to get your public live URL.

### Option 3: Hugging Face Spaces (Docker Space)
1. Create a new Space on [Hugging Face Spaces](https://huggingface.co/spaces).
2. Select **Docker** as the SDK.
3. Link your GitHub repo or push code to the Space repository.

### Option 4: Self-Hosted / VPS (DigitalOcean, AWS, GCP, Ubuntu Server)
```bash
docker build -t visualsearch:latest .
docker run -d -p 5000:5000 --name visualsearch visualsearch:latest
```

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `1` | Select & Trigger Upload Image |
| `2` | Open Live Camera Feed |
| `3` | View OCR Text Results |
| `4` | View Visual Intelligence & Palette |
| `5` | Launch Visual Search |
| `↑` / `↓` | Navigate Command Menu |
| `Enter` | Execute Selected Command |
| `Space` | Snap Photo (When Camera is Active) |
| `Esc` | Close Camera / Close Modal |

---

## 👤 Author
- **Garv Sharma** ([@garv2214](https://github.com/garv2214))
