import os
import re
import io
import json
import time
import base64
import shutil
import platform
import subprocess
import numpy as np
from PIL import Image, ImageOps
import pytesseract
import cv2
from sklearn.cluster import KMeans
from flask import Flask, render_template, request, jsonify, session

from search_engine import VisualSearchEngine
from shopping_search import build_smart_query, search_shopping_portals
from visual_intelligence import (
    classify_subject_domain,
    extract_text_entities,
    extract_exif_metadata,
    build_universal_query,
    run_universal_discovery,
)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "visualsearch-engine-secret-key-2026")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB upload limit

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

# Initialize ResNet-50 Visual Embedding Search Engine
search_engine = VisualSearchEngine()


def _open_oriented_image(stream_or_path) -> tuple:
    """Opens an image, preserves EXIF metadata, and auto-rotates mobile portrait photos."""
    raw_img = Image.open(stream_or_path)
    exif_meta = extract_exif_metadata(raw_img)
    oriented = ImageOps.exif_transpose(raw_img).convert("RGB")
    exif_meta["width"] = oriented.width
    exif_meta["height"] = oriented.height
    return oriented, exif_meta


def _decode_base64_image(data_str: str) -> Image.Image:
    if "," in data_str:
        data_str = data_str.split(",", 1)[1]
    raw = base64.b64decode(data_str)
    img = Image.open(io.BytesIO(raw))
    return ImageOps.exif_transpose(img).convert("RGB")


def _extract_quick_visual_dna(cropped_pil: Image.Image, exif_meta: dict = None, face_count: int = 0) -> dict:
    """Fast visual DNA metrics (sharpness, brightness, 5-color K-Means palette, dimensions, EXIF)."""
    cv_img = cv2.cvtColor(np.array(cropped_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur_status = "Sharp" if lap_var > 100 else ("Moderate" if lap_var > 40 else "Soft")
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    brightness_status = "Bright" if brightness > 180 else ("Dark" if brightness < 60 else "Balanced")

    quality_score = min(100, int(min(lap_var / 2.2, 50) + (30 if 55 <= brightness <= 200 else 15) + min(contrast / 2.5, 20)))

    palette = []
    try:
        small = cv2.resize(cv_img, (72, 72))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1, 3)
        kmeans = KMeans(n_clusters=5, n_init=3, random_state=42)
        kmeans.fit(rgb)
        counts = np.bincount(kmeans.labels_)
        total = max(1, len(rgb))
        order = np.argsort(counts)[::-1]
        for idx in order:
            c = kmeans.cluster_centers_[idx]
            r, g, b = int(c[0]), int(c[1]), int(c[2])
            palette.append({
                "hex": f"#{r:02x}{g:02x}{b:02x}",
                "percentage": round((counts[idx] / total) * 100.0, 1),
            })
    except Exception:
        pass

    return {
        "sharpness": {"status": blur_status, "score": round(lap_var, 1)},
        "brightness": {"status": brightness_status, "value": round(brightness, 1)},
        "contrast": round(contrast, 1),
        "quality_score": quality_score,
        "face_count": face_count,
        "palette": palette,
        "exif": exif_meta or extract_exif_metadata(cropped_pil),
    }


def _encode_pil_to_data_url(pil_image: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    pil_image.convert("RGB").save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _fetch_remote_image(url: str) -> Image.Image:
    """Safely fetches a remote http/https image URL using curl (respects macOS certs)."""
    if not url or not re.match(r"^https?://", url.strip(), re.IGNORECASE):
        raise ValueError("Please provide a valid http:// or https:// image URL.")

    proc = subprocess.run(
        [
            "curl",
            "-fsSL",
            "--max-time",
            "12",
            "--max-filesize",
            "12582912",
            "-A",
            "VisualSearch/2.0",
            url.strip(),
        ],
        capture_output=True,
        timeout=15,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise ValueError("Could not download image from the provided URL.")

    try:
        img = Image.open(io.BytesIO(proc.stdout)).convert("RGB")
        # Normalize very large images to keep search crisp
        img.thumbnail((1200, 1200), Image.LANCZOS)
        return img
    except Exception:
        raise ValueError("The provided URL did not return a valid image.")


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
                "percentage": pct,
            })
        dominant_colors.sort(key=lambda x: x["percentage"], reverse=True)
    except Exception:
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

    if face_cascade is not None:
        try:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            for (x, y, w, h) in faces:
                cv2.rectangle(annotated_cv, (x, y), (x + w, y + h), (0, 200, 120), 2)
                cv2.putText(
                    annotated_cv, "Person/Face", (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 120), 2,
                )
                detected_objects.append({
                    "label": "Person / Face",
                    "confidence": 92.5,
                    "bbox": [int(x), int(y), int(w), int(h)],
                })
        except Exception:
            pass

    try:
        edged = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        significant_contours = [c for c in contours if cv2.contourArea(c) > (width * height * 0.03)]
        for c in significant_contours[:5]:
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

            if not any(abs(x - obj["bbox"][0]) < 20 and abs(y - obj["bbox"][1]) < 20 for obj in detected_objects):
                cv2.rectangle(annotated_cv, (x, y), (x + w, y + h), (217, 155, 28), 2)
                cv2.putText(
                    annotated_cv, shape_name, (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (217, 155, 28), 2,
                )
                detected_objects.append({
                    "label": shape_name,
                    "confidence": round(80.0 + len(approx), 1),
                    "bbox": [int(x), int(y), int(w), int(h)],
                })
    except Exception:
        pass

    if not detected_objects:
        detected_objects.append({
            "label": "General Scene / Texture",
            "confidence": 85.0,
            "bbox": [0, 0, width, height],
        })

    _, buffer = cv2.imencode(".jpg", annotated_cv)
    annotated_b64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "dimensions": {"width": width, "height": height},
        "quality": {
            "laplacian_variance": round(laplacian_var, 2),
            "blur_status": blur_status,
            "brightness": round(brightness, 1),
            "brightness_status": brightness_status,
            "contrast": round(contrast, 1),
            "quality_score": min(100, max(20, int((laplacian_var / 150.0) * 50 + (contrast / 80.0) * 50))),
        },
        "dominant_colors": dominant_colors,
        "ocr": {
            "text": ocr_text.strip(),
            "word_count": ocr_words_count,
            "confidence": ocr_confidence,
        },
        "objects": detected_objects,
        "annotated_image": f"data:image/jpeg;base64,{annotated_b64}",
    }


@app.route("/")
def index():
    user = session.get("user", None)
    return render_template("index.html", user=user, title="SearchLens — Visual Search & Vector Discovery Engine")


@app.route("/api/catalog", methods=["GET"])
def api_catalog():
    return jsonify({"status": "success", **search_engine.get_catalog_metadata()})


@app.route("/api/search", methods=["POST"])
def api_search():
    """Runs real ResNet-50 visual embedding similarity search with optional ROI crop."""
    try:
        roi = None
        category = "All"
        sort_by = "cosine"
        top_k = 24

        if request.content_type and "multipart/form-data" in request.content_type:
            category = request.form.get("category", "All")
            sort_by = request.form.get("sort_by", "cosine")
            top_k = int(request.form.get("top_k", 24))
            roi_raw = request.form.get("roi")
            if roi_raw:
                roi = json.loads(roi_raw)

            if "file" not in request.files or not request.files["file"].filename:
                return jsonify({"status": "error", "message": "No image file provided"}), 400

            file = request.files["file"]
            pil_image = Image.open(file.stream).convert("RGB")
            pil_image.thumbnail((1200, 1200), Image.LANCZOS)

            suggested_roi = roi or search_engine.detect_auto_roi(pil_image)
            res = search_engine.search_by_image(
                pil_image, roi=suggested_roi, category=category, sort_by=sort_by, top_k=top_k
            )
            res["suggested_roi"] = suggested_roi
            res["preview_image"] = _encode_pil_to_data_url(pil_image)
            res["query_meta"] = {
                "brand": "UPLOADED PROBE",
                "title": os.path.splitext(file.filename)[0][:48] or "Uploaded Image",
                "dimensions": {"width": pil_image.width, "height": pil_image.height},
            }
            return jsonify({"status": "success", **res})

        data = request.get_json(silent=True) or {}
        roi = data.get("roi")
        category = data.get("category", "All")
        sort_by = data.get("sort_by", "cosine")
        top_k = int(data.get("top_k", 24))

        if data.get("probe_id"):
            res = search_engine.search_by_probe_id(
                data["probe_id"], roi=roi, category=category, sort_by=sort_by, top_k=top_k
            )
            return jsonify({"status": "success", **res})

        if data.get("image_base64"):
            pil_image = _decode_base64_image(data["image_base64"])
            suggested_roi = roi or search_engine.detect_auto_roi(pil_image)
            res = search_engine.search_by_image(
                pil_image, roi=suggested_roi, category=category, sort_by=sort_by, top_k=top_k
            )
            res["suggested_roi"] = suggested_roi
            res["query_meta"] = {
                "brand": data.get("brand", "CUSTOM PROBE"),
                "title": data.get("title", "Active Query Region"),
                "dimensions": {"width": pil_image.width, "height": pil_image.height},
            }
            return jsonify({"status": "success", **res})

        if data.get("image_url"):
            pil_image = _fetch_remote_image(data["image_url"])
            suggested_roi = roi or search_engine.detect_auto_roi(pil_image)
            res = search_engine.search_by_image(
                pil_image, roi=suggested_roi, category=category, sort_by=sort_by, top_k=top_k
            )
            res["suggested_roi"] = suggested_roi
            res["preview_image"] = _encode_pil_to_data_url(pil_image)
            res["query_meta"] = {
                "brand": "REMOTE URL PROBE",
                "title": data["image_url"].split("/")[-1].split("?")[0][:44] or "Fetched Image",
                "dimensions": {"width": pil_image.width, "height": pil_image.height},
            }
            return jsonify({"status": "success", **res})

        return jsonify({"status": "error", "message": "Provide probe_id, file, image_base64, or image_url"}), 400

    except ValueError as ve:
        return jsonify({"status": "error", "message": str(ve)}), 400
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/lens_search", methods=["POST"])
@app.route("/api/universal_lens", methods=["POST"])
def api_lens_search():
    """Universal Google-Lens-style visual intelligence for ANY image and its selectable parts."""
    try:
        t_start = time.perf_counter()
        roi = None
        custom_query = ""
        pil_image = None
        exif_meta = None
        preview_image = None
        query_meta = None
        fallback_title = ""
        detect_parts_flag = True

        if request.content_type and "multipart/form-data" in request.content_type:
            custom_query = (request.form.get("custom_query") or "").strip()
            roi_raw = request.form.get("roi")
            if roi_raw:
                roi = json.loads(roi_raw)
            if "file" not in request.files or not request.files["file"].filename:
                return jsonify({"status": "error", "message": "No image file provided"}), 400
            file = request.files["file"]
            pil_image, exif_meta = _open_oriented_image(file.stream)
            pil_image.thumbnail((1400, 1400), Image.LANCZOS)
            preview_image = _encode_pil_to_data_url(pil_image)
            query_meta = {
                "brand": "UPLOADED PHOTO",
                "title": os.path.splitext(file.filename)[0][:52] or "Uploaded Image",
            }
        else:
            data = request.get_json(silent=True) or {}
            roi = data.get("roi")
            custom_query = (data.get("custom_query") or "").strip()
            detect_parts_flag = bool(data.get("detect_parts", True))

            if data.get("probe_id"):
                item = search_engine.item_by_id.get(data["probe_id"])
                if not item:
                    return jsonify({"status": "error", "message": "Unknown probe_id"}), 404
                pil_image, exif_meta = _open_oriented_image(item["filepath"])
                fallback_title = f"{item['title']} {item['category']}"
                query_meta = {"brand": item["brand"], "title": item["title"]}
            elif data.get("image_base64"):
                pil_image = _decode_base64_image(data["image_base64"])
                exif_meta = extract_exif_metadata(pil_image)
                query_meta = {
                    "brand": data.get("brand", "UPLOADED PHOTO"),
                    "title": data.get("title", "Active Query Region"),
                }
            elif data.get("image_url"):
                pil_image = _fetch_remote_image(data["image_url"])
                exif_meta = extract_exif_metadata(pil_image)
                preview_image = _encode_pil_to_data_url(pil_image)
                query_meta = {
                    "brand": "REMOTE URL PHOTO",
                    "title": data["image_url"].split("/")[-1].split("?")[0][:48] or "Fetched Image",
                }
            elif custom_query:
                # Pure possibility/query exploration without re-uploading image
                discovery = run_universal_discovery(
                    knowledge_query=custom_query,
                    shopping_query=custom_query,
                    domain_slug=data.get("domain_slug", "general"),
                )
                return jsonify({
                    "status": "success",
                    "knowledge": discovery["knowledge"],
                    "web_results": discovery["web_results"],
                    "shopping": discovery["shopping"],
                    "portal_links": discovery["portal_links"],
                    "latency_ms": discovery["latency_ms"],
                })
            else:
                return jsonify({"status": "error", "message": "Provide an image, probe_id, or custom_query"}), 400

        # 1. Detect clickable Google-Lens parts, QR codes & faces on the full image
        parts_info = (
            search_engine.detect_image_parts(pil_image, face_cascade=face_cascade, max_parts=5)
            if detect_parts_flag
            else {"parts": [], "qr_codes": search_engine.detect_qr_codes(pil_image), "face_count": 0, "primary_roi": None}
        )
        if not roi:
            roi = parts_info.get("primary_roi") or search_engine.detect_auto_roi(pil_image)

        # 2. Run neural embedding + top-6 semantic possibilities on active ROI
        cropped = search_engine.crop_roi(pil_image, roi) if roi else pil_image
        vec_res = search_engine.search_by_image(pil_image, roi=roi, category="All", sort_by="cosine", top_k=24)
        predictions = vec_res.get("predictions", [])

        # 3. Run OCR + QR extraction on the active ROI
        ocr_text = ""
        try:
            small_ocr = cropped.copy()
            small_ocr.thumbnail((900, 900), Image.LANCZOS)
            ocr_text = pytesseract.image_to_string(small_ocr).strip()
        except Exception:
            ocr_text = ""

        text_intel = extract_text_entities(ocr_text)
        roi_qr_codes = search_engine.detect_qr_codes(cropped)
        qr_codes = roi_qr_codes or parts_info.get("qr_codes", [])
        text_intel["qr_codes"] = qr_codes

        # 4. Classify subject domain (Animal, Nature, Landmark, Food, Document, QR, Tech, Fashion, etc.)
        domain = classify_subject_domain(
            predictions=predictions,
            ocr_text=ocr_text,
            face_count=parts_info.get("face_count", 0),
            qr_codes=qr_codes,
        )

        # 5. Build universal knowledge + shopping queries
        if custom_query:
            detection = {
                "query": custom_query,
                "knowledge_query": custom_query,
                "shopping_query": custom_query,
                "detected_color": "",
                "detected_object": predictions[0]["label"] if predictions else custom_query,
                "ocr_keywords": text_intel.get("keywords", []),
            }
        else:
            uq = build_universal_query(
                cropped, predictions, text_intel=text_intel, domain=domain, fallback_title=fallback_title
            )
            detection = {
                "query": uq["knowledge_query"],
                "knowledge_query": uq["knowledge_query"],
                "shopping_query": uq["shopping_query"],
                "detected_color": uq["detected_color"],
                "detected_object": uq["detected_object"],
                "ocr_keywords": uq["ocr_keywords"],
            }

        # 6. Run live multi-source universal discovery in parallel (Wikipedia + Web + Shopping)
        secondary_queries = [p["label"] for p in predictions[1:3] if p.get("label")]
        discovery = run_universal_discovery(
            knowledge_query=detection["knowledge_query"],
            shopping_query=detection["shopping_query"],
            domain_slug=domain["slug"],
            secondary_queries=secondary_queries,
            text_intel=text_intel,
        )

        # 7. Compute Visual DNA (5-color palette, optical sharpness/brightness, EXIF)
        visual_dna = _extract_quick_visual_dna(
            cropped, exif_meta=exif_meta, face_count=parts_info.get("face_count", 0)
        )

        total_ms = round((time.perf_counter() - t_start) * 1000, 1)

        return jsonify({
            "status": "success",
            "suggested_roi": roi,
            "preview_image": preview_image,
            "query_meta": query_meta,
            "domain": domain,
            "detection": detection,
            "predictions": predictions,
            "parts": parts_info.get("parts", []),
            "knowledge": discovery["knowledge"],
            "web_results": discovery["web_results"],
            "shopping": discovery["shopping"],
            "portal_links": discovery["portal_links"],
            "text_intel": text_intel,
            "visual_dna": visual_dna,
            "vector_results": vec_res["results"],
            "vector_count": vec_res["vector_count"],
            "model": vec_res["model"],
            "latency_ms": total_ms,
        })

    except ValueError as ve:
        return jsonify({"status": "error", "message": str(ve)}), 400
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/catalog/add", methods=["POST"])
def api_catalog_add():
    """Indexes a newly uploaded or base64 image into the live in-memory vector store."""
    try:
        if request.content_type and "multipart/form-data" in request.content_type:
            if "file" not in request.files:
                return jsonify({"status": "error", "message": "No file uploaded"}), 400
            pil_image = Image.open(request.files["file"].stream).convert("RGB")
            brand = request.form.get("brand", "CUSTOM UPLOAD")
            title = request.form.get("title", "Indexed Item")
            category = request.form.get("category", "Objects")
            price = request.form.get("price", 0)
        else:
            data = request.get_json(silent=True) or {}
            if not data.get("image_base64"):
                return jsonify({"status": "error", "message": "image_base64 required"}), 400
            pil_image = _decode_base64_image(data["image_base64"])
            brand = data.get("brand", "CUSTOM UPLOAD")
            title = data.get("title", "Indexed Item")
            category = data.get("category", "Objects")
            price = data.get("price", 0)

        new_item = search_engine.add_catalog_item(pil_image, brand, title, category, price)
        return jsonify({
            "status": "success",
            "item": new_item,
            "vector_count": len(search_engine.items),
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """Runs OpenCV visual quality, dominant color palette, and Tesseract OCR diagnostics."""
    try:
        data = request.get_json(silent=True)
        cv_image = None
        pil_image = None

        if data and data.get("probe_id"):
            item = search_engine.item_by_id.get(data["probe_id"])
            if not item:
                return jsonify({"status": "error", "message": "Unknown probe_id"}), 404
            pil_image = Image.open(item["filepath"]).convert("RGB")
            if data.get("roi"):
                pil_image = search_engine.crop_roi(pil_image, data["roi"])
            cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        elif data and "image" in data:
            pil_image = _decode_base64_image(data["image"])
            if data.get("roi"):
                pil_image = search_engine.crop_roi(pil_image, data["roi"])
            cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        elif "file" in request.files:
            file = request.files["file"]
            if file.filename == "":
                return jsonify({"status": "error", "message": "No file selected"}), 400
            pil_image = Image.open(file.stream).convert("RGB")
            cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        else:
            return jsonify({"status": "error", "message": "No image payload provided"}), 400

        result = analyze_image_cv(cv_image, pil_image)
        return jsonify({
            "status": "success",
            "timestamp": time.strftime("%H:%M:%S"),
            "data": result,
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
        "embedding_model": search_engine.model_name,
        "embedding_dim": search_engine.embedding_dim,
        "vector_count": len(search_engine.items),
        "os": platform.system() + " " + platform.release(),
        "architecture": platform.machine(),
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
