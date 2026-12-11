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

    def extract_embedding_and_predictions(self, pil_image: Image.Image) -> tuple:
        """Returns (unit_embedding_vector, top_predictions_list)."""
        rgb = pil_image.convert("RGB")
        vis_np = self._extract_hsv_descriptor(rgb)
        vis_np = vis_np / (np.linalg.norm(vis_np) + 1e-12)

        if self.net is not None:
            img_224 = np.array(rgb.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            norm_img = (img_224 - mean) / std
            blob = norm_img.transpose(2, 0, 1)[np.newaxis, :, :, :]

            with self._lock:
                self.net.setInput(blob)
                logits = self.net.forward()[0].astype(np.float32)

            exp = np.exp(logits - np.max(logits))
            probs = exp / (np.sum(exp) + 1e-12)

            top_idxs = np.argsort(probs)[::-1][:3]
            predictions = []
            for idx in top_idxs:
                label = self.imagenet_labels[int(idx)] if int(idx) < len(self.imagenet_labels) else f"class_{idx}"
                predictions.append({
                    "label": label.replace("_", " ").title(),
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
        vec, _ = self.extract_embedding_and_predictions(pil_image)
        return vec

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
