"""VisualSearch Lightweight Neural Embedding Engine (OpenCV DNN MobileNetV2 ONNX).

Uses a 13MB MobileNetV2 ONNX neural network via cv2.dnn (zero PyTorch overhead, <130MB RAM
total — ideal for Render free-tier Docker) fused with multi-scale spatial HSV color descriptors:
  - 1000-dim ImageNet semantic Hellinger vector (softmax^0.5) + top-3 AI object labels
  - 320-dim spatial HSV color & layout descriptor
"""

import os
import time
import threading
import numpy as np
import cv2
from PIL import Image

from catalog_data import ensure_catalog_images, CATALOG_DIR, CATEGORIES

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
ONNX_PATH = os.path.join(MODELS_DIR, "mobilenetv2.onnx")
LABELS_PATH = os.path.join(MODELS_DIR, "imagenet_classes.txt")


class VisualSearchEngine:
    """In-memory vector index with MobileNetV2 ONNX semantic + HSV visual embeddings."""

    SEMANTIC_WEIGHT = 0.62
    VISUAL_WEIGHT = 0.38

    def __init__(self):
        self._lock = threading.RLock()
        self.net = None
        self.imagenet_labels = []
        self.device = "cpu"
        self.model_name = "OpenCV-HSV"
        self.embedding_dim = 320

        self.items = []
        self.item_by_id = {}
        self.vectors_full = np.zeros((0, 1), dtype=np.float32)
        self.vectors_roi = np.zeros((0, 1), dtype=np.float32)

        self._init_model()
        self._load_or_build_index()

    def _init_model(self):
        """Loads MobileNetV2 ONNX via OpenCV DNN (~13MB, zero PyTorch required)."""
        try:
            if os.path.exists(ONNX_PATH) and os.path.exists(LABELS_PATH):
                self.net = cv2.dnn.readNetFromONNX(ONNX_PATH)
                with open(LABELS_PATH, "r", encoding="utf-8") as f:
                    self.imagenet_labels = [line.strip() for line in f if line.strip()]
                self.model_name = "MobileNetV2-ONNX"
                self.embedding_dim = 1320  # 1000 semantic + 320 spatial HSV
                return
        except Exception as e:
            print(f"[VisualSearchEngine] Falling back to OpenCV HSV descriptor ({e})")

        self.net = None
        self.model_name = "OpenCV-HSV"
        self.embedding_dim = 320

    def _forward_mobilenet(self, rgb: Image.Image) -> np.ndarray:
        """Runs a single forward pass of MobileNetV2-ONNX and returns float32 logits."""
        img_224 = np.array(rgb.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm_img = (img_224 - mean) / std
        blob = norm_img.transpose(2, 0, 1)[np.newaxis, :, :, :]
        with self._lock:
            self.net.setInput(blob)
            return self.net.forward()[0].astype(np.float32)

    def extract_embedding_and_predictions(self, pil_image: Image.Image, top_n: int = 6, use_tta: bool = True) -> tuple:
        """Returns (unit_embedding_vector, top_predictions_list) with optional multi-crop TTA."""
        rgb = pil_image.convert("RGB")
        vis_np = self._extract_hsv_descriptor(rgb)
        vis_np = vis_np / (np.linalg.norm(vis_np) + 1e-12)

        if self.net is not None:
            logits = self._forward_mobilenet(rgb)
            if use_tta and rgb.width >= 96 and rgb.height >= 96:
                # Focus-weighted center crop ensemble improves accuracy on cluttered scenes
                cw, ch = int(rgb.width * 0.78), int(rgb.height * 0.78)
                cx0, cy0 = (rgb.width - cw) // 2, (rgb.height - ch) // 2
                center_crop = rgb.crop((cx0, cy0, cx0 + cw, cy0 + ch))
                center_logits = self._forward_mobilenet(center_crop)
                logits = 0.62 * logits + 0.38 * center_logits

            exp = np.exp(logits - np.max(logits))
            probs = exp / (np.sum(exp) + 1e-12)

            top_idxs = np.argsort(probs)[::-1][:top_n]
            predictions = []
            seen_names = set()
            for idx in top_idxs:
                raw_label = self.imagenet_labels[int(idx)] if int(idx) < len(self.imagenet_labels) else f"class_{idx}"
                clean = raw_label.split(",")[0].replace("_", " ").strip().title()
                if not clean or clean.lower() in seen_names:
                    continue
                seen_names.add(clean.lower())
                predictions.append({
                    "label": clean,
                    "raw_label": raw_label,
                    "confidence": round(float(probs[idx]) * 100.0, 1),
                })

            sem_np = np.sqrt(np.maximum(0.0, probs))
            sem_np = sem_np / (np.linalg.norm(sem_np) + 1e-12)

            fused = np.concatenate([
                sem_np * np.sqrt(self.SEMANTIC_WEIGHT),
                vis_np * np.sqrt(self.VISUAL_WEIGHT),
            ]).astype(np.float32)
            fused = fused / (np.linalg.norm(fused) + 1e-12)
            return fused, predictions

        return vis_np.astype(np.float32), []

    def extract_embedding(self, pil_image: Image.Image) -> np.ndarray:
        vec, _ = self.extract_embedding_and_predictions(pil_image, top_n=3, use_tta=False)
        return vec

    @staticmethod
    def _box_iou(a: dict, b: dict) -> float:
        ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
        bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        area_a = max(1e-6, a["w"] * a["h"])
        area_b = max(1e-6, b["w"] * b["h"])
        return inter / (area_a + area_b - inter)

    @staticmethod
    def detect_qr_codes(pil_image: Image.Image) -> list:
        """Detects and decodes any QR codes inside the image along with normalized bounding boxes."""
        qr_results = []
        try:
            rgb = np.array(pil_image.convert("RGB"))
            h, w = rgb.shape[:2]
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            detector = cv2.QRCodeDetector()
            ok, decoded_info, points, _ = detector.detectAndDecodeMulti(bgr)
            if ok and decoded_info:
                for idx, payload in enumerate(decoded_info):
                    if not payload:
                        continue
                    roi = {"x": 0.2, "y": 0.2, "w": 0.6, "h": 0.6}
                    if points is not None and idx < len(points):
                        pts = points[idx]
                        xs = pts[:, 0] / max(1, w)
                        ys = pts[:, 1] / max(1, h)
                        x0, y0 = float(max(0.0, min(xs))), float(max(0.0, min(ys)))
                        x1, y1 = float(min(1.0, max(xs))), float(min(1.0, max(ys)))
                        roi = {
                            "x": round(x0, 3),
                            "y": round(y0, 3),
                            "w": round(max(0.08, x1 - x0), 3),
                            "h": round(max(0.08, y1 - y0), 3),
                        }
                    qr_results.append({
                        "data": payload.strip(),
                        "is_url": payload.strip().lower().startswith(("http://", "https://")),
                        "roi": roi,
                    })
            else:
                payload, pts, _ = detector.detectAndDecode(bgr)
                if payload:
                    roi = {"x": 0.2, "y": 0.2, "w": 0.6, "h": 0.6}
                    if pts is not None and len(pts) > 0:
                        p = pts[0]
                        xs = p[:, 0] / max(1, w)
                        ys = p[:, 1] / max(1, h)
                        x0, y0 = float(max(0.0, min(xs))), float(max(0.0, min(ys)))
                        x1, y1 = float(min(1.0, max(xs))), float(min(1.0, max(ys)))
                        roi = {
                            "x": round(x0, 3),
                            "y": round(y0, 3),
                            "w": round(max(0.08, x1 - x0), 3),
                            "h": round(max(0.08, y1 - y0), 3),
                        }
                    qr_results.append({
                        "data": payload.strip(),
                        "is_url": payload.strip().lower().startswith(("http://", "https://")),
                        "roi": roi,
                    })
        except Exception:
            pass
        return qr_results

    def detect_image_parts(self, pil_image: Image.Image, face_cascade=None, max_parts: int = 5) -> dict:
        """Google-Lens-style multi-part detector: locates distinct objects, faces, and QR codes."""
        rgb = np.array(pil_image.convert("RGB"))
        h, w = rgb.shape[:2]
        img_area = float(max(1, w * h))

        candidates = []

        # 1. QR Codes (highest priority interactive hotspot)
        qr_codes = self.detect_qr_codes(pil_image)
        for idx, qr in enumerate(qr_codes[:2]):
            r = qr["roi"]
            candidates.append({
                "id": f"part-qr-{idx}",
                "kind": "qr",
                "label": "QR Code",
                "detail": qr["data"][:60],
                "confidence": 99.0,
                "roi": r,
                "score": 10.0,
            })

        # 2. Faces / People
        faces_found = 0
        if face_cascade is not None and w >= 60 and h >= 60:
            try:
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                faces = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.12, minNeighbors=5, minSize=(32, 32)
                )
                faces_found = len(faces)
                for idx, (fx, fy, fw, fh) in enumerate(faces[:2]):
                    pad_x, pad_y = fw * 0.25, fh * 0.3
                    x0 = max(0.0, (fx - pad_x) / w)
                    y0 = max(0.0, (fy - pad_y) / h)
                    x1 = min(1.0, (fx + fw + pad_x) / w)
                    y1 = min(1.0, (fy + fh + pad_y) / h)
                    candidates.append({
                        "id": f"part-face-{idx}",
                        "kind": "person",
                        "label": "Person / Portrait",
                        "detail": "Detected face region",
                        "confidence": 92.0,
                        "roi": {
                            "x": round(x0, 3),
                            "y": round(y0, 3),
                            "w": round(max(0.14, x1 - x0), 3),
                            "h": round(max(0.14, y1 - y0), 3),
                        },
                        "score": 5.0,
                    })
            except Exception:
                pass

        # 3. Salient Visual Object Regions (multi-threshold edge + contrast contours)
        raw_boxes = []
        if w >= 40 and h >= 40:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            # Combine edge map & local contrast saliency
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 30, 110)
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            sal = (
                np.abs(l_ch.astype(np.float32) - float(np.mean(l_ch)))
                + np.abs(a_ch.astype(np.float32) - float(np.mean(a_ch))) * 1.4
                + np.abs(b_ch.astype(np.float32) - float(np.mean(b_ch))) * 1.4
            )
            sal_norm = cv2.normalize(sal, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            _, sal_mask = cv2.threshold(sal_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            k_edge = cv2.getStructuringElement(cv2.MORPH_RECT, (max(7, w // 45), max(7, h // 45)))
            closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k_edge)
            dilated_edges = cv2.dilate(closed_edges, k_edge, iterations=1)

            for mask in (dilated_edges, sal_mask):
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in contours:
                    bx, by, bw, bh = cv2.boundingRect(c)
                    area_ratio = (bw * bh) / img_area
                    if 0.045 <= area_ratio <= 0.88:
                        roi = {
                            "x": round(max(0.0, (bx - w * 0.02) / w), 3),
                            "y": round(max(0.0, (by - h * 0.02) / h), 3),
                            "w": round(min(1.0, (bw + w * 0.04) / w), 3),
                            "h": round(min(1.0, (bh + h * 0.04) / h), 3),
                        }
                        # Clamp inside [0, 1]
                        roi["w"] = round(min(1.0 - roi["x"], max(0.14, roi["w"])), 3)
                        roi["h"] = round(min(1.0 - roi["y"], max(0.14, roi["h"])), 3)
                        cx = roi["x"] + roi["w"] / 2.0
                        cy = roi["y"] + roi["h"] / 2.0
                        center_pref = 1.0 - (abs(cx - 0.5) + abs(cy - 0.5)) * 0.35
                        raw_boxes.append((area_ratio * center_pref, roi))

        # Always include the auto-detected primary subject ROI as an anchor
        primary_roi = self.detect_auto_roi(pil_image)
        raw_boxes.append((0.95, primary_roi))
        raw_boxes.sort(key=lambda t: t[0], reverse=True)

        # Deduplicate overlapping boxes via IoU NMS
        selected_rois = []
        for score, r in raw_boxes:
            if any(self._box_iou(r, prev["roi"]) > 0.42 for prev in candidates):
                continue
            if any(self._box_iou(r, prev_r) > 0.42 for prev_r in selected_rois):
                continue
            selected_rois.append(r)
            if len(selected_rois) + len(candidates) >= max_parts:
                break

        # Classify each salient visual part with MobileNetV2-ONNX
        for idx, r in enumerate(selected_rois):
            crop = self.crop_roi(pil_image, r)
            _, preds = self.extract_embedding_and_predictions(crop, top_n=2, use_tta=False)
            top_label = preds[0]["label"] if preds else f"Visual Region {idx + 1}"
            top_conf = preds[0]["confidence"] if preds else 60.0
            candidates.append({
                "id": f"part-obj-{idx}",
                "kind": "primary" if idx == 0 else "object",
                "label": top_label,
                "detail": f"{top_conf:.0f}% match",
                "confidence": top_conf,
                "roi": r,
                "score": 2.0 if idx == 0 else 1.0,
            })

        # Compute center dot coordinates (cx, cy) in [0, 1] for Google-Lens clickable pulsing dots
        parts = []
        for idx, p in enumerate(candidates[:max_parts]):
            r = p["roi"]
            parts.append({
                "id": p["id"],
                "index": idx + 1,
                "kind": p["kind"],
                "label": p["label"],
                "detail": p["detail"],
                "confidence": p["confidence"],
                "roi": r,
                "cx": round(r["x"] + r["w"] / 2.0, 4),
                "cy": round(r["y"] + r["h"] / 2.0, 4),
            })

        return {
            "parts": parts,
            "qr_codes": qr_codes,
            "face_count": faces_found,
            "primary_roi": parts[0]["roi"] if parts else primary_roi,
        }

    @staticmethod
    def _extract_hsv_descriptor(pil_image: Image.Image) -> np.ndarray:
        """Multi-scale spatial HSV color & layout descriptor (320 dims)."""
        img = np.array(pil_image.resize((128, 128), Image.BILINEAR))
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        hists = []
        regions = [
            hsv,
            hsv[0:64, 0:64],
            hsv[0:64, 64:128],
            hsv[64:128, 0:64],
            hsv[64:128, 64:128],
        ]
        for reg in regions:
            h = cv2.calcHist([reg], [0, 1, 2], None, [8, 4, 2], [0, 180, 0, 256, 0, 256]).flatten()
            h = h / (np.linalg.norm(h) + 1e-8)
            hists.append(h)
        return np.concatenate(hists).astype(np.float32)

    @staticmethod
    def crop_roi(pil_image: Image.Image, roi: dict) -> Image.Image:
        """Crops a PIL image using normalized {x, y, w, h} coordinates in [0, 1]."""
        if not roi:
            return pil_image
        width, height = pil_image.size
        x = max(0.0, min(0.95, float(roi.get("x", 0.0))))
        y = max(0.0, min(0.95, float(roi.get("y", 0.0))))
        w = max(0.05, min(1.0 - x, float(roi.get("w", roi.get("width", 1.0)))))
        h = max(0.05, min(1.0 - y, float(roi.get("h", roi.get("height", 1.0)))))

        if x <= 0.02 and y <= 0.02 and w >= 0.96 and h >= 0.96:
            return pil_image

        left = int(round(x * width))
        top = int(round(y * height))
        right = max(left + 8, int(round((x + w) * width)))
        bottom = max(top + 8, int(round((y + h) * height)))
        return pil_image.crop((left, top, min(width, right), min(height, bottom)))

    @staticmethod
    def detect_auto_roi(pil_image: Image.Image) -> dict:
        """Returns a safe generous object ROI for uploaded images so the main subject isn't clipped."""
        rgb = np.array(pil_image.convert("RGB"))
        h, w = rgb.shape[:2]
        if w < 20 or h < 20:
            return {"x": 0.08, "y": 0.08, "w": 0.84, "h": 0.84}

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        edges = cv2.Canny(blurred, 35, 120)
        kernel = np.ones((9, 9), np.uint8)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_score = 0.0
        img_area = float(w * h)

        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            area_ratio = (bw * bh) / img_area
            if 0.25 <= area_ratio <= 0.92:
                cx = (bx + bw / 2.0) / w
                cy = (by + bh / 2.0) / h
                center_bonus = 1.0 - (abs(cx - 0.5) + abs(cy - 0.5)) * 0.5
                score = area_ratio * center_bonus
                if score > best_score:
                    best_score = score
                    best_box = (bx, by, bw, bh)

        if best_box is not None:
            bx, by, bw, bh = best_box
            pad_x = int(w * 0.04)
            pad_y = int(h * 0.04)
            x0 = max(0, bx - pad_x)
            y0 = max(0, by - pad_y)
            x1 = min(w, bx + bw + pad_x)
            y1 = min(h, by + bh + pad_y)
            return {
                "x": round(x0 / w, 3),
                "y": round(y0 / h, 3),
                "w": round((x1 - x0) / w, 3),
                "h": round((y1 - y0) / h, 3),
            }

        return {"x": 0.08, "y": 0.08, "w": 0.84, "h": 0.84}

    def _cache_path(self) -> str:
        safe_model = self.model_name.lower().replace("-", "_")
        return os.path.join(CATALOG_DIR, f"index_cache_{safe_model}.npz")

    def _load_or_build_index(self):
        """Loads cached multi-view catalog embeddings if matching, otherwise computes & caches them."""
        with self._lock:
            self.items = ensure_catalog_images(download=False)
            self.item_by_id = {item["id"]: item for item in self.items}
            item_ids = [item["id"] for item in self.items]

            cache_file = self._cache_path()
            if os.path.exists(cache_file):
                try:
                    data = np.load(cache_file, allow_pickle=False)
                    cached_ids = data["ids"].tolist()
                    v_full = data["vectors_full"].astype(np.float32)
                    v_roi = data["vectors_roi"].astype(np.float32)
                    if cached_ids == item_ids and v_full.shape[1] == self.embedding_dim:
                        self.vectors_full = v_full
                        self.vectors_roi = v_roi
                        return
                except Exception:
                    pass

            vecs_full = []
            vecs_roi = []
            for item in self.items:
                with Image.open(item["filepath"]) as im:
                    rgb = im.convert("RGB")
                    vecs_full.append(self.extract_embedding(rgb))
                    cropped = self.crop_roi(rgb, item.get("default_roi"))
                    vecs_roi.append(self.extract_embedding(cropped))

            if vecs_full:
                self.vectors_full = np.vstack(vecs_full).astype(np.float32)
                self.vectors_roi = np.vstack(vecs_roi).astype(np.float32)
            else:
                self.vectors_full = np.zeros((0, self.embedding_dim), dtype=np.float32)
                self.vectors_roi = np.zeros((0, self.embedding_dim), dtype=np.float32)

            try:
                np.savez_compressed(
                    cache_file,
                    ids=np.array(item_ids),
                    vectors_full=self.vectors_full,
                    vectors_roi=self.vectors_roi,
                )
            except Exception:
                pass

    def get_catalog_metadata(self) -> dict:
        with self._lock:
            public_items = [self._serialize_item(it) for it in self.items]
            sample_probes = [self._serialize_item(it) for it in self.items if it.get("is_sample_probe")]
            return {
                "items": public_items,
                "sample_probes": sample_probes,
                "categories": CATEGORIES,
                "stats": {
                    "vector_count": len(self.items),
                    "embedding_dim": self.embedding_dim,
                    "model": self.model_name,
                    "device": self.device,
                },
            }

    @staticmethod
    def _serialize_item(item: dict) -> dict:
        return {
            "id": item["id"],
            "probe_label": item.get("probe_label"),
            "is_sample_probe": bool(item.get("is_sample_probe", False)),
            "brand": item["brand"],
            "title": item["title"],
            "category": item["category"],
            "price": item["price"],
            "image_url": item["image_url"],
            "default_roi": item.get("default_roi", {"x": 0.14, "y": 0.18, "w": 0.72, "h": 0.64}),
        }

    def search_by_image(
        self,
        pil_image: Image.Image,
        roi: dict = None,
        category: str = "All",
        sort_by: str = "cosine",
        top_k: int = 24,
    ) -> dict:
        t0 = time.perf_counter()
        cropped = self.crop_roi(pil_image, roi) if roi else pil_image
        query_vec, predictions = self.extract_embedding_and_predictions(cropped)

        with self._lock:
            if len(self.items) == 0:
                return {
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "vector_count": 0,
                    "embedding_dim": self.embedding_dim,
                    "model": self.model_name,
                    "predictions": predictions,
                    "results": [],
                }

            cos_full = np.dot(self.vectors_full, query_vec)
            cos_roi = np.dot(self.vectors_roi, query_vec)
            cos_scores = np.maximum(cos_full, cos_roi)
            cos_scores = np.clip(cos_scores, -1.0, 1.0)
            l2_dists = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * cos_scores))

            results = []
            for idx, item in enumerate(self.items):
                if category and category != "All" and item["category"].lower() != category.lower():
                    continue
                cos_val = float(cos_scores[idx])
                l2_val = float(l2_dists[idx])
                match_pct = round(max(0.0, min(99.9, (cos_val ** 0.75) * 100.0)), 1)
                entry = self._serialize_item(item)
                entry.update({
                    "cosine_similarity": round(cos_val, 4),
                    "l2_distance": round(l2_val, 4),
                    "match_percent": match_pct,
                })
                results.append(entry)

        if sort_by == "l2":
            results.sort(key=lambda r: r["l2_distance"])
        elif sort_by == "price_asc":
            results.sort(key=lambda r: r["price"])
        elif sort_by == "price_desc":
            results.sort(key=lambda r: r["price"], reverse=True)
        else:
            results.sort(key=lambda r: r["cosine_similarity"], reverse=True)

        results = results[:top_k]
        for rank, r in enumerate(results):
            r["rank"] = rank + 1
            r["is_top_hit"] = rank == 0

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "latency_ms": elapsed_ms,
            "vector_count": len(self.items),
            "embedding_dim": self.embedding_dim,
            "model": self.model_name,
            "predictions": predictions,
            "results": results,
        }

    def search_by_probe_id(
        self,
        probe_id: str,
        roi: dict = None,
        category: str = "All",
        sort_by: str = "cosine",
        top_k: int = 24,
    ) -> dict:
        with self._lock:
            item = self.item_by_id.get(probe_id)
        if not item:
            raise ValueError(f"Unknown probe_id: {probe_id}")

        with Image.open(item["filepath"]) as im:
            res = self.search_by_image(im, roi=roi, category=category, sort_by=sort_by, top_k=top_k)
        res["active_probe"] = self._serialize_item(item)
        return res

    def add_catalog_item(self, pil_image: Image.Image, brand: str, title: str, category: str, price: int) -> dict:
        item_id = f"custom-{int(time.time() * 1000)}"
        filename = f"{item_id}.jpg"
        filepath = os.path.join(CATALOG_DIR, filename)
        os.makedirs(CATALOG_DIR, exist_ok=True)
        rgb = pil_image.convert("RGB")
        rgb.save(filepath, format="JPEG", quality=88)

        roi = self.detect_auto_roi(rgb)
        vec_full = self.extract_embedding(rgb)
        vec_roi = self.extract_embedding(self.crop_roi(rgb, roi))
        item = {
            "id": item_id,
            "probe_label": None,
            "is_sample_probe": False,
            "brand": (brand or "CUSTOM UPLOAD").upper()[:32],
            "title": (title or "Indexed Visual Item")[:64],
            "category": category if category in CATEGORIES and category != "All" else "Objects",
            "price": int(price) if str(price).isdigit() else 0,
            "filename": filename,
            "filepath": filepath,
            "image_url": f"/static/catalog/{filename}",
            "default_roi": roi,
        }

        with self._lock:
            self.items.append(item)
            self.item_by_id[item_id] = item
            if self.vectors_full.shape[0] == 0:
                self.vectors_full = vec_full.reshape(1, -1)
                self.vectors_roi = vec_roi.reshape(1, -1)
            else:
                self.vectors_full = np.vstack([self.vectors_full, vec_full.reshape(1, -1)]).astype(np.float32)
                self.vectors_roi = np.vstack([self.vectors_roi, vec_roi.reshape(1, -1)]).astype(np.float32)

        return self._serialize_item(item)
