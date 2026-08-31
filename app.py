import os
import re
import io
import time
import base64
import shutil
import platform
import numpy as np
from PIL import Image
import pytesseract
import cv2
from sklearn.cluster import KMeans
from flask import Flask, render_template, request, jsonify, session

app = Flask(__name__)
app.secret_key = "visual-search-terminal-secret-key-2026"

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
CAPTURES_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CAPTURES_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Configure Tesseract path
tesseract_bin = shutil.which("tesseract")
if not tesseract_bin:
    if os.path.exists("/opt/homebrew/bin/tesseract"):
        tesseract_bin = "/opt/homebrew/bin/tesseract"
    elif os.path.exists("/usr/local/bin/tesseract"):
        tesseract_bin = "/usr/local/bin/tesseract"
    elif os.path.exists(r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
        tesseract_bin = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

if tesseract_bin:
    pytesseract.pytesseract.tesseract_cmd = tesseract_bin

# Load Haar cascade for face detection
face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(face_cascade_path) if os.path.exists(face_cascade_path) else None


def analyze_image_cv(cv_image, pil_image):
    """Computes comprehensive visual metrics, OCR, color palette, and object detections."""
    height, width = cv_image.shape[:2]

    # 1. Blur & Sharpness using Laplacian variance
    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur_status = "Sharp" if laplacian_var > 100 else ("Moderate" if laplacian_var > 40 else "Blurry")

    # 2. Brightness & Contrast
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    brightness_status = "High" if brightness > 180 else ("Low" if brightness < 60 else "Normal")

    # 3. Dominant Color Palette (K-Means)
    dominant_colors = []
    try:
        small_img = cv2.resize(cv_image, (100, 100))
        img_rgb = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)
        pixels = img_rgb.reshape(-1, 3)
        kmeans = KMeans(n_clusters=5, n_init=5, random_state=42)
        kmeans.fit(pixels)
        counts = np.bincount(kmeans.labels_)
        total_pixels = len(pixels)
        for color, count in zip(kmeans.cluster_centers_, counts):
            r, g, b = [int(max(0, min(255, c))) for c in color]
            hex_code = f"#{r:02x}{g:02x}{b:02x}".upper()
            pct = round((count / total_pixels) * 100, 1)
            dominant_colors.append({
                "hex": hex_code,
                "rgb": [r, g, b],
                "percentage": pct
            })
        dominant_colors.sort(key=lambda x: x["percentage"], reverse=True)
    except Exception as e:
        dominant_colors = [{"hex": "#333333", "rgb": [51, 51, 51], "percentage": 100.0}]

    # 4. OCR Extraction
    ocr_text = ""
    ocr_confidence = 0.0
    ocr_words_count = 0
    try:
        ocr_data = pytesseract.image_to_data(pil_image, output_type=pytesseract.Output.DICT)
        words = []
        confidences = []
        for i, word in enumerate(ocr_data.get("text", [])):
            clean = word.strip()
            if clean:
                words.append(clean)
                try:
                    conf = float(ocr_data["conf"][i])
                    if conf > 0:
                        confidences.append(conf)
                except (ValueError, KeyError):
                    pass
        ocr_text = " ".join(words)
        ocr_words_count = len(words)
        ocr_confidence = round(float(np.mean(confidences)), 1) if confidences else (90.0 if ocr_text else 0.0)
    except Exception as e:
        ocr_text = f"[OCR Error: {str(e)}]"

    # 5. Object / Face / Shape Detection
    detected_objects = []
    annotated_cv = cv_image.copy()

    # Face detection
    if face_cascade is not None:
        try:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            for (x, y, w, h) in faces:
                cv2.rectangle(annotated_cv, (x, y), (x + w, y + h), (0, 255, 128), 2)
                cv2.putText(annotated_cv, "Person/Face", (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 128), 2)
                detected_objects.append({
                    "label": "Person / Face",
                    "confidence": 92.5,
                    "bbox": [int(x), int(y), int(w), int(h)]
                })
        except Exception:
            pass

    # Edge / Contour Shape analysis
    try:
        edged = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        significant_contours = [c for c in contours if cv2.contourArea(c) > (width * height * 0.03)]
        for i, c in enumerate(significant_contours[:5]):
            x, y, w, h = cv2.boundingRect(c)
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.04 * peri, True)
            shape_name = "Object"
            if len(approx) == 3:
                shape_name = "Triangular Object"
            elif len(approx) == 4:
                shape_name = "Rectangular / Screen / Document"
            elif len(approx) > 4:
                shape_name = "Curved / Circular Object"

            # Avoid duplicating face boxes
            if not any(abs(x - obj["bbox"][0]) < 20 and abs(y - obj["bbox"][1]) < 20 for obj in detected_objects):
                cv2.rectangle(annotated_cv, (x, y), (x + w, y + h), (255, 165, 0), 2)
                cv2.putText(annotated_cv, shape_name, (x, max(20, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)
                detected_objects.append({
                    "label": shape_name,
                    "confidence": round(80.0 + len(approx), 1),
                    "bbox": [int(x), int(y), int(w), int(h)]
                })
    except Exception:
        pass

    # If no specific object was found, classify general scene
    if not detected_objects:
        detected_objects.append({
            "label": "General Scene / Texture",
            "confidence": 85.0,
            "bbox": [0, 0, width, height]
        })

    # Encode annotated image as Base64 JPEG for browser preview
    _, buffer = cv2.imencode(".jpg", annotated_cv)
    annotated_b64 = base64.b64encode(buffer).decode("utf-8")

    # Generate Google Lens query URLs
    lens_search_url = "https://lens.google.com/search?p="
    google_search_query = f"https://www.google.com/search?q={re.sub(r'[^a-zA-Z0-9 ]', '', ocr_text[:60]).replace(' ', '+')}" if ocr_text.strip() else "https://lens.google.com/"

    return {
        "dimensions": {"width": width, "height": height},
        "quality": {
            "laplacian_variance": round(laplacian_var, 2),
            "blur_status": blur_status,
            "brightness": round(brightness, 1),
            "brightness_status": brightness_status,
            "contrast": round(contrast, 1),
            "quality_score": min(100, max(20, int((laplacian_var / 150.0) * 50 + (contrast / 80.0) * 50)))
        },
        "dominant_colors": dominant_colors,
        "ocr": {
            "text": ocr_text.strip(),
            "word_count": ocr_words_count,
            "confidence": ocr_confidence
        },
        "objects": detected_objects,
        "annotated_image": f"data:image/jpeg;base64,{annotated_b64}",
        "search_links": {
            "google_lens": lens_search_url,
            "google_query": google_search_query,
            "bing_visual": "https://www.bing.com/visualsearch"
        }
    }


@app.route("/")
def index():
    user = session.get("user", None)
    return render_template("index.html", user=user, title="VISUAL SEARCH - Terminal Interface")


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    try:
        data = request.get_json(silent=True)
        cv_image = None
        pil_image = None

        if data and "image" in data:
            # Base64 string from client webcam or canvas
            image_data = data["image"]
            if "," in image_data:
                image_data = image_data.split(",")[1]
            image_bytes = base64.b64decode(image_data)
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

            # Save timestamped capture
            filename = f"capture_{int(time.time())}.jpg"
            filepath = os.path.join(CAPTURES_FOLDER, filename)
            pil_image.save(filepath)

        elif "file" in request.files:
            file = request.files["file"]
            if file.filename == "":
                return jsonify({"status": "error", "message": "No file selected"}), 400
            filename = f"upload_{int(time.time())}_{file.filename}"
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            pil_image = Image.open(filepath).convert("RGB")
            cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        else:
            return jsonify({"status": "error", "message": "No image payload provided"}), 400

        result = analyze_image_cv(cv_image, pil_image)
        return jsonify({
            "status": "success",
            "timestamp": time.strftime("%H:%M:%S"),
            "data": result
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/system_info", methods=["GET"])
def system_info():
    tess_ver = "Unknown"
    try:
        tess_ver = str(pytesseract.get_tesseract_version())
    except Exception:
        pass

    return jsonify({
        "status": "success",
        "python_version": platform.python_version(),
        "opencv_version": cv2.__version__,
        "tesseract_version": tess_ver,
        "os": platform.system() + " " + platform.release(),
        "architecture": platform.machine(),
        "tesseract_path": tesseract_bin or "Not Found"
    })


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    data = request.get_json(silent=True) or {}
    username = data.get("username", "").strip() or "operator"
    session["user"] = {"username": username, "logged_in": True}
    return jsonify({"status": "success", "user": session["user"]})


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    session.pop("user", None)
    return jsonify({"status": "success"})


@app.route("/api/auth/status", methods=["GET"])
def auth_status():
    user = session.get("user", None)
    return jsonify({"logged_in": user is not None, "user": user})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "True").lower() in ["true", "1"]
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
