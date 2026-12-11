FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=5000

# Install system dependencies: curl, Tesseract OCR, and OpenCV runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install lightweight dependencies (zero PyTorch bloat)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files (including 13MB MobileNetV2 ONNX model & catalog)
COPY . .

# Ensure upload/capture directories exist
RUN mkdir -p uploads captures

EXPOSE 5000

CMD ["sh", "-c", "gunicorn app:app --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 120"]
