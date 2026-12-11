"""Google Lens–style Live Shopping & Web Visual Search Engine.

Given an uploaded/cropped image + ResNet-50 semantic predictions + optional OCR text:
  1. Infers dominant color name and builds a smart product search query.
  2. Fetches real live product listings in parallel from:
       - Amazon India (real product photos, titles, ₹ prices, ratings, direct /dp/ URLs)
       - Flipkart (real flipkart.com product links & titles via DuckDuckGo site search)
       - Google / Web Shopping (live web shopping results + Google Lens/Shopping/Images URLs)
"""

import re
import html
import time
import urllib.parse
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from PIL import Image

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def detect_dominant_color_name(pil_image: Image.Image) -> str:
    """Returns a concise human-readable dominant color name for the central subject."""
    rgb = np.array(pil_image.convert("RGB").resize((80, 80), Image.BILINEAR))
    # Focus on center 60% to avoid background walls
    h, w = rgb.shape[:2]
    center = rgb[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
    hsv = cv2.cvtColor(center, cv2.COLOR_RGB2HSV)

    med_h = float(np.median(hsv[:, :, 0]))  # 0..179
    med_s = float(np.median(hsv[:, :, 1]))  # 0..255
    med_v = float(np.median(hsv[:, :, 2]))  # 0..255

    if med_v < 52:
        return "Black"
    if med_s < 32:
        if med_v > 205:
            return "White"
        if med_v > 120:
            return "Silver"
        return "Grey"

    if med_h < 10 or med_h >= 170:
        return "Red"
    if med_h < 22:
        return "Brown" if med_v < 145 else "Orange"
    if med_h < 35:
        return "Beige" if med_s < 85 else "Yellow"
    if med_h < 82:
        return "Green"
    if med_h < 130:
        return "Blue"
    if med_h < 155:
        return "Purple"
    return "Pink"


def build_smart_query(pil_image: Image.Image, predictions: list, ocr_text: str = "", fallback_title: str = "") -> dict:
    """Builds a clean shopping search query from ResNet-50 labels, OCR text, and color."""
    color_name = detect_dominant_color_name(pil_image)

    top_label = ""
    if predictions:
        raw_label = predictions[0].get("label", "")
        # Take the first synonym if ImageNet label has commas
        top_label = raw_label.split(",")[0].strip()

    # Extract clean short brand/product tokens from OCR if readable
    ocr_tokens = []
    if ocr_text:
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,15}", ocr_text):
            low = tok.lower()
            if low not in {"the", "and", "for", "with", "made", "china", "india", "size"}:
                ocr_tokens.append(tok)
        ocr_tokens = ocr_tokens[:2]

    if fallback_title:
        query = fallback_title.strip()
    else:
        parts = []
        if color_name:
            parts.append(color_name)
        if ocr_tokens:
            parts.extend(ocr_tokens)
        if top_label:
            parts.append(top_label)
        query = " ".join(parts).strip() or "product"

    return {
        "query": query,
        "detected_color": color_name,
        "detected_object": top_label or "Visual Object",
        "ocr_keywords": ocr_tokens,
    }


def _curl_fetch(url: str, timeout: int = 8) -> str:
    try:
        proc = subprocess.run(
            [
                "curl",
                "-sSL",
                "--max-time",
                str(timeout),
                "-A",
                USER_AGENT,
                "-H",
                "Accept-Language: en-IN,en;q=0.9",
                url,
            ],
            capture_output=True,
            timeout=timeout + 2,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout.decode("utf-8", errors="ignore")
    except Exception:
        pass
    return ""


def fetch_amazon_results(query: str, limit: int = 12) -> list:
    """Fetches real Amazon India product listings with images, ₹ prices, ratings, and links."""
    q = urllib.parse.quote_plus(query)
    raw = _curl_fetch(f"https://www.amazon.in/s?k={q}", timeout=9)
    items = []
    seen_asins = set()

    if raw and "robot check" not in raw.lower():
        for chunk in raw.split('data-asin="')[1:]:
            asin = chunk[:10]
            if not re.match(r"^[A-Z0-9]{10}$", asin) or asin in seen_asins:
                continue
            card = chunk[:18000]
            img_tag = re.search(r'<img[^>]*class="s-image"[^>]*>', card)
            if not img_tag:
                continue
            src_m = re.search(r'src="(https://m\.media-amazon\.com/images/[^"]+)"', img_tag.group(0))
            alt_m = re.search(r'alt="([^"]+)"', img_tag.group(0))
            if not src_m or not alt_m:
                continue

            title = html.unescape(alt_m.group(1)).replace("Sponsored Ad - ", "").strip()
            if not title or len(title) < 4:
                continue

            price_m = re.search(r'a-price-whole">([\d,]+)<', card)
            price = f"₹{price_m.group(1)}" if price_m else "Check on Amazon"
            rating_m = re.search(r"([\d.]+) out of 5 stars", card)
            rating = rating_m.group(1) if rating_m else ""

            seen_asins.add(asin)
            items.append({
                "id": f"amz-{asin}",
                "source": "Amazon",
                "brand": "AMAZON.IN",
                "title": title[:82],
                "price": price,
                "rating": rating,
                "image_url": src_m.group(1),
                "product_url": f"https://www.amazon.in/dp/{asin}",
                "snippet": f"Amazon India · ASIN {asin}",
            })
            if len(items) >= limit:
                break

    # Reliable fallback via DuckDuckGo site:amazon.in if direct Amazon throttles
    if not items:
        ddg_q = urllib.parse.quote_plus(f"site:amazon.in {query}")
        ddg_raw = _curl_fetch(f"https://html.duckduckgo.com/html/?q={ddg_q}", timeout=8)
        if ddg_raw:
            links = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', ddg_raw, re.S)
            snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|div)>', ddg_raw, re.S)
            seen_urls = set()
            for idx, (href, raw_title) in enumerate(links):
                url = _unwrap_ddg_url(html.unescape(href))
                if "amazon.in" not in url.lower() or url in seen_urls:
                    continue
                title = re.sub(r"<[^>]+>", "", html.unescape(raw_title)).strip()
                title = re.sub(r"\s*[-:|]\s*Amazon\.in.*$", "", title, flags=re.I).strip()
                snip = ""
                if idx < len(snippets):
                    snip = re.sub(r"<[^>]+>", "", html.unescape(snippets[idx])).strip()
                price_m = re.search(r"(₹\s?[\d,]+|Rs\.?\s?[\d,]+)", f"{title} {snip}")
                price = price_m.group(1).replace("Rs.", "₹").replace("Rs", "₹") if price_m else "View on Amazon"
                seen_urls.add(url)
                items.append({
                    "id": f"amz-ddg-{idx}",
                    "source": "Amazon",
                    "brand": "AMAZON.IN",
                    "title": title[:82] or f"{query} on Amazon",
                    "price": price,
                    "rating": "",
                    "image_url": "",
                    "product_url": url,
                    "snippet": snip[:130] if snip else "Direct Amazon India listing",
                })
                if len(items) >= limit:
                    break

    return items


def _unwrap_ddg_url(href: str) -> str:
    if "uddg=" in href:
        m = re.search(r"uddg=([^&]+)", href)
        if m:
            return urllib.parse.unquote(m.group(1))
    if href.startswith("//"):
        return "https:" + href
    return href


def fetch_flipkart_results(query: str, limit: int = 8) -> list:
    """Fetches real Flipkart product links & descriptions via DuckDuckGo site search."""
    q = urllib.parse.quote_plus(f"site:flipkart.com {query}")
    raw = _curl_fetch(f"https://html.duckduckgo.com/html/?q={q}", timeout=8)
    if not raw:
        return []

    links = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', raw, re.S)
    snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|div)>', raw, re.S)

    items = []
    seen = set()
    for idx, (href, raw_title) in enumerate(links):
        url = _unwrap_ddg_url(html.unescape(href))
        if "flipkart.com" not in url.lower() or url in seen:
            continue
        title = re.sub(r"<[^>]+>", "", html.unescape(raw_title)).strip()
        title = re.sub(r"\s*[-|]\s*Flipkart(\.com)?$", "", title, flags=re.I).strip()
        snip = ""
        if idx < len(snippets):
            snip = re.sub(r"<[^>]+>", "", html.unescape(snippets[idx])).strip()

        price_m = re.search(r"(₹\s?[\d,]+|Rs\.?\s?[\d,]+)", f"{title} {snip}")
        price = price_m.group(1).replace("Rs.", "₹").replace("Rs", "₹") if price_m else "View on Flipkart"

        seen.add(url)
        items.append({
            "id": f"fk-{idx}",
            "source": "Flipkart",
            "brand": "FLIPKART",
            "title": title[:82] or f"{query} on Flipkart",
            "price": price,
            "rating": "",
            "image_url": "",
            "product_url": url,
            "snippet": snip[:130] if snip else "Direct Flipkart listing",
        })
        if len(items) >= limit:
            break

    return items


def fetch_google_web_results(query: str, limit: int = 6) -> list:
    """Fetches general web shopping matches (Myntra, Ajio, brand stores, reviews) + Google links."""
    q = urllib.parse.quote_plus(f"{query} buy online india price")
    raw = _curl_fetch(f"https://html.duckduckgo.com/html/?q={q}", timeout=8)
    if not raw:
        return []

    links = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', raw, re.S)
    snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|div)>', raw, re.S)

    items = []
    seen = set()
    for idx, (href, raw_title) in enumerate(links):
        url = _unwrap_ddg_url(html.unescape(href))
        if not url.startswith("http") or url in seen:
            continue
        domain = urllib.parse.urlparse(url).netloc.replace("www.", "")
        if "amazon.in" in domain or "flipkart.com" in domain:
            continue

        title = re.sub(r"<[^>]+>", "", html.unescape(raw_title)).strip()
        snip = ""
        if idx < len(snippets):
            snip = re.sub(r"<[^>]+>", "", html.unescape(snippets[idx])).strip()
        price_m = re.search(r"(₹\s?[\d,]+|\$\s?[\d,]+|Rs\.?\s?[\d,]+)", f"{title} {snip}")
        price = price_m.group(1) if price_m else "Visit Store"

        seen.add(url)
        items.append({
            "id": f"web-{idx}",
            "source": "Google",
            "brand": domain.upper()[:24],
            "title": title[:82],
            "price": price,
            "rating": "",
            "image_url": "",
            "product_url": url,
            "snippet": snip[:130] if snip else domain,
        })
        if len(items) >= limit:
            break

    return items


def search_shopping_portals(query: str) -> dict:
    """Runs live Amazon, Flipkart, and Google/Web searches concurrently and returns portal links."""
    t0 = time.perf_counter()
    clean_q = (query or "").strip() or "product"
    encoded_q = urllib.parse.quote_plus(clean_q)

    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_amz = pool.submit(fetch_amazon_results, clean_q, 10)
        fut_fk = pool.submit(fetch_flipkart_results, clean_q, 8)
        fut_web = pool.submit(fetch_google_web_results, clean_q, 6)

        amz_items = fut_amz.result()
        fk_items = fut_fk.result()
        web_items = fut_web.result()

    # Interleave results cleanly so All view showcases Amazon, Flipkart, and Google together
    combined = []
    max_len = max(len(amz_items), len(fk_items), len(web_items), 0)
    for i in range(max_len):
        if i < len(amz_items):
            combined.append(amz_items[i])
        if i < len(fk_items):
            combined.append(fk_items[i])
        if i < len(web_items):
            combined.append(web_items[i])

    return {
        "query": clean_q,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "counts": {
            "all": len(combined),
            "amazon": len(amz_items),
            "flipkart": len(fk_items),
            "google": len(web_items),
        },
        "portal_links": {
            "amazon": f"https://www.amazon.in/s?k={encoded_q}",
            "flipkart": f"https://www.flipkart.com/search?q={encoded_q}",
            "google_shopping": f"https://www.google.com/search?tbm=shop&q={encoded_q}",
            "google_images": f"https://www.google.com/search?tbm=isch&q={encoded_q}",
            "google_lens": "https://lens.google.com/",
        },
        "results": combined,
    }
