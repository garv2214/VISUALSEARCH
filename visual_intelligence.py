"""Universal Visual Intelligence & Multi-Possibility Discovery Engine for SearchLens.

Handles ANY image type (animals, landmarks, plants, food, vehicles, documents,
screenshots, QR codes, portraits, electronics, fashion, artwork, general objects)
and aggregates every relevant possibility in parallel:
  - Subject Domain Classification
  - Wikipedia Knowledge Graph (primary + related topics with thumbnails & summaries)
  - General Web Discovery (reference articles, guides, videos, reviews)
  - Live Shopping Matches (Amazon, Flipkart, Web Stores)
  - OCR Text Intelligence (URLs, emails, phone numbers, translation links)
  - QR Code / Barcode Decoding
  - EXIF Camera & Image Metadata
"""

import re
import html
import json
import time
import urllib.parse
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ExifTags

from shopping_search import (
    detect_dominant_color_name,
    search_shopping_portals,
    _unwrap_ddg_url,
)

WIKI_USER_AGENT = "SearchLens/2.5 (Visual Intelligence Web Application)"
WEB_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# Domain classification keyword map for ImageNet + OCR semantics
DOMAIN_RULES = [
    ("Animal & Wildlife", "animal", [
        "dog", "retriever", "terrier", "shepherd", "poodle", "hound", "spaniel", "bulldog",
        "husky", "beagle", "pug", "corgi", "chihuahua", "cat", "tabby", "persian", "siamese",
        "tiger", "lion", "leopard", "cheetah", "wolf", "fox", "bear", "panda", "elephant",
        "giraffe", "zebra", "horse", "cow", "sheep", "deer", "monkey", "gorilla", "bird",
        "eagle", "owl", "parrot", "macaw", "penguin", "duck", "swan", "flamingo", "fish",
        "shark", "whale", "dolphin", "turtle", "frog", "snake", "lizard", "butterfly",
        "bee", "spider", "beetle", "rabbit", "hamster", "squirrel", "camel", "kangaroo",
    ]),
    ("Plant & Nature", "nature", [
        "flower", "daisy", "rose", "sunflower", "tulip", "orchid", "lily", "lotus", "tree",
        "oak", "pine", "palm", "leaf", "fern", "cactus", "mushroom", "fungus", "coral",
        "mountain", "alp", "volcano", "cliff", "valley", "lakeside", "seashore", "beach",
        "waterfall", "forest", "geyser", "glacier", "sunset", "sky", "garden", "bouquet",
    ]),
    ("Landmark & Architecture", "landmark", [
        "castle", "palace", "church", "cathedral", "mosque", "temple", "stupa", "monastery",
        "bridge", "viaduct", "tower", "lighthouse", "dome", "arch", "monument", "obelisk",
        "fountain", "stadium", "theater", "library", "museum", "skyscraper", "building",
        "barn", "boathouse", "greenhouse", "pagoda", "triumphal", "dome", "ruin", "patio",
    ]),
    ("Food & Cuisine", "food", [
        "pizza", "burger", "cheeseburger", "hotdog", "sandwich", "burrito", "taco", "pasta",
        "carbonara", "noodle", "ramen", "soup", "salad", "steak", "sushi", "cake", "cupcake",
        "ice cream", "chocolate", "donut", "pretzel", "bagel", "croissant", "bread", "loaf",
        "coffee", "espresso", "tea", "wine", "beer", "cocktail", "smoothie", "fruit", "apple",
        "banana", "orange", "lemon", "strawberry", "pineapple", "mango", "watermelon", "grape",
        "broccoli", "carrot", "corn", "pepper", "avocado", "mushroom", "plate", "dish", "trifle",
    ]),
    ("Vehicle & Transport", "vehicle", [
        "car", "sedan", "convertible", "coupe", "cab", "taxi", "limousine", "jeep", "suv",
        "minivan", "truck", "pickup", "trailer", "tractor", "ambulance", "fire engine", "bus",
        "trolleybus", "motorcycle", "moped", "scooter", "bicycle", "mountain bike", "train",
        "locomotive", "bullet train", "tram", "airliner", "airplane", "warplane", "helicopter",
        "spaceship", "rocket", "ship", "liner", "sailboat", "yacht", "speedboat", "canoe",
        "submarine", "wheel", "grille", "racer", "sports car", "go-kart",
    ]),
    ("Tech & Electronics", "tech", [
        "laptop", "notebook", "computer", "desktop", "monitor", "screen", "keyboard", "mouse",
        "smartphone", "cellular", "iphone", "ipod", "tablet", "camera", "reflex", "polaroid",
        "lens", "tripod", "headphone", "earphone", "speaker", "loudspeaker", "microphone",
        "television", "radio", "printer", "router", "modem", "joystick", "controller", "console",
        "hard disc", "usb", "circuit", "microscope", "telescope", "calculator", "smartwatch",
        "digital watch", "clock", "drone", "projector", "amplifier",
    ]),
    ("Fashion & Apparel", "fashion", [
        "shoe", "sneaker", "running shoe", "loafer", "boot", "sandal", "clog", "heel",
        "watch", "chronograph", "analog clock", "sunglass", "glasses", "eyeglass",
        "shirt", "jersey", "t-shirt", "sweatshirt", "sweater", "cardigan", "jacket", "coat",
        "trench", "suit", "blazer", "dress", "gown", "skirt", "jean", "denim", "trouser",
        "hoodie", "hat", "cap", "sombrero", "cowboy hat", "beanie", "scarf", "tie", "bowtie",
        "backpack", "handbag", "purse", "wallet", "briefcase", "luggage", "suitcase",
        "necklace", "ring", "bracelet", "umbrella", "glove", "sock", "kimono", "bikini",
    ]),
    ("Home & Objects", "object", [
        "chair", "armchair", "sofa", "couch", "table", "desk", "bed", "wardrobe", "bookcase",
        "lamp", "lampshade", "chandelier", "vase", "pot", "teapot", "kettle", "mug", "cup",
        "bottle", "glass", "goblet", "pitcher", "bowl", "pan", "wok", "knife", "fork", "spoon",
        "book", "notebook", "pen", "pencil", "envelope", "pillow", "quilt", "curtain", "rug",
        "mirror", "candle", "clock", "fan", "vacuum", "toaster", "microwave", "refrigerator",
        "tool", "hammer", "wrench", "screwdriver", "scissors", "guitar", "piano", "violin",
        "drum", "saxophone", "trumpet", "ball", "racket", "dumbbell", "barbell",
    ]),
]

# Domains where shopping results are secondary rather than primary
NON_SHOPPING_DOMAINS = {"animal", "nature", "landmark", "document", "portrait", "qr"}


def _curl_get(url: str, user_agent: str = WEB_USER_AGENT, timeout: int = 7) -> str:
    try:
        proc = subprocess.run(
            [
                "curl",
                "-sSL",
                "--max-time",
                str(timeout),
                "-A",
                user_agent,
                "-H",
                "Accept-Language: en-US,en;q=0.9",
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


def clean_imagenet_label(raw_label: str) -> str:
    """Normalizes ImageNet label strings into clean display/search titles."""
    if not raw_label:
        return "Visual Subject"
    primary = raw_label.split(",")[0].strip()
    primary = primary.replace("_", " ").strip()
    return primary.title() if primary else "Visual Subject"


def classify_subject_domain(
    predictions: list,
    ocr_text: str = "",
    face_count: int = 0,
    qr_codes: list = None,
) -> dict:
    """Classifies what kind of picture the user uploaded so UI & search adapt intelligently."""
    qr_codes = qr_codes or []
    clean_ocr = (ocr_text or "").strip()
    ocr_words = re.findall(r"[A-Za-z0-9]{2,}", clean_ocr)

    # Check QR / Barcode first if prominent
    if qr_codes:
        return {
            "label": "QR / Code Detected",
            "slug": "qr",
            "is_shopping_primary": False,
            "summary": f"Decoded {len(qr_codes)} QR code payload(s) inside the image.",
        }

    # Check if text/document/screenshot heavy
    top_conf = predictions[0].get("confidence", 0) if predictions else 0
    top_blob = " ".join(p.get("label", "").lower() for p in predictions[:3])

    if (
        len(ocr_words) >= 14
        or ("web site" in top_blob or "menu" in top_blob or "book jacket" in top_blob or "crossword" in top_blob)
        and len(ocr_words) >= 6
    ):
        return {
            "label": "Document & Text",
            "slug": "document",
            "is_shopping_primary": False,
            "summary": f"Extracted {len(ocr_words)} readable words — ready to copy, search, or translate.",
        }

    # Confidence-weighted semantic domain scoring across top-5 predictions
    best_domain = None
    best_score = 0.0
    for domain_label, slug, keywords in DOMAIN_RULES:
        score = 0.0
        for p in predictions[:5]:
            lbl = (p.get("label") or "").lower()
            conf = float(p.get("confidence", 0.0))
            if any(re.search(rf"\b{re.escape(kw)}s?\b", lbl) for kw in keywords):
                score += conf
        if score > best_score:
            best_score = score
            best_domain = (domain_label, slug)

    if best_domain and best_score >= 5.0:
        domain_label, slug = best_domain
        return {
            "label": domain_label,
            "slug": slug,
            "is_shopping_primary": slug not in NON_SHOPPING_DOMAINS,
            "summary": f"Identified under {domain_label} with {top_conf:.1f}% top visual confidence.",
        }

    # Portrait / People fallback if faces detected and no strong product match
    if face_count > 0 and top_conf < 45:
        return {
            "label": "Portrait & People",
            "slug": "portrait",
            "is_shopping_primary": False,
            "summary": f"Detected {face_count} face(s) and contextual visual features.",
        }

    return {
        "label": "General Visual Discovery",
        "slug": "general",
        "is_shopping_primary": True,
        "summary": "Explored across knowledge, web references, visual matches, and shopping.",
    }


def extract_text_entities(ocr_text: str) -> dict:
    """Extracts actionable links, emails, phone numbers, keywords, and translation links from OCR."""
    text = (ocr_text or "").strip()
    urls = re.findall(r"(?:https?://|www\.)[^\s<>\"']+", text, flags=re.I)
    urls = [u if u.lower().startswith("http") else f"https://{u}" for u in dict.fromkeys(urls)][:5]

    emails = list(dict.fromkeys(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)))[:5]
    phones = list(dict.fromkeys(re.findall(r"(?:\+?\d[\d\s\-()]{7,16}\d)", text)))[:4]

    stop = {
        "the", "and", "for", "with", "that", "this", "from", "your", "have", "are",
        "was", "were", "will", "can", "not", "all", "but", "into", "out", "made",
        "india", "china", "size", "www", "http", "https", "com",
    }
    words = [
        tok for tok in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,18}", text)
        if tok.lower() not in stop
    ]
    keywords = list(dict.fromkeys(words))[:6]

    snippet = text[:800]
    encoded_translate = urllib.parse.quote_plus(snippet) if snippet else ""
    encoded_search = urllib.parse.quote_plus(" ".join(words[:14])) if words else ""

    return {
        "raw_text": text,
        "char_count": len(text),
        "word_count": len(re.findall(r"\S+", text)) if text else 0,
        "urls": urls,
        "emails": emails,
        "phones": [p.strip() for p in phones],
        "keywords": keywords,
        "translate_url": f"https://translate.google.com/?sl=auto&tl=en&text={encoded_translate}&op=translate" if encoded_translate else "",
        "search_text_url": f"https://www.google.com/search?q={encoded_search}" if encoded_search else "",
    }


def extract_exif_metadata(pil_image: Image.Image) -> dict:
    """Safely extracts camera & image EXIF metadata when present."""
    info = {
        "width": pil_image.width,
        "height": pil_image.height,
        "format": pil_image.format or "RGB",
        "mode": pil_image.mode,
        "aspect_ratio": f"{pil_image.width}:{pil_image.height}",
        "camera": None,
        "datetime": None,
        "iso": None,
        "focal_length": None,
    }
    try:
        from math import gcd
        g = gcd(pil_image.width, pil_image.height) or 1
        rw, rh = pil_image.width // g, pil_image.height // g
        if rw <= 50 and rh <= 50:
            info["aspect_ratio"] = f"{rw}:{rh}"
        else:
            info["aspect_ratio"] = f"{round(pil_image.width / max(1, pil_image.height), 2)}:1"

        exif_raw = pil_image.getexif()
        if exif_raw:
            exif_map = {ExifTags.TAGS.get(k, k): v for k, v in exif_raw.items()}
            make = str(exif_map.get("Make", "")).strip()
            model = str(exif_map.get("Model", "")).strip()
            if make or model:
                info["camera"] = f"{make} {model}".strip() if make.lower() not in model.lower() else model
            if exif_map.get("DateTimeOriginal") or exif_map.get("DateTime"):
                info["datetime"] = str(exif_map.get("DateTimeOriginal") or exif_map.get("DateTime"))
            if exif_map.get("ISOSpeedRatings"):
                info["iso"] = str(exif_map.get("ISOSpeedRatings"))
            if exif_map.get("FocalLength"):
                info["focal_length"] = f"{exif_map.get('FocalLength')}mm"
    except Exception:
        pass
    return info


def fetch_wikipedia_knowledge(query: str, extra_queries: list = None, limit: int = 5) -> list:
    """Fetches rich Wikipedia Knowledge Graph cards (title, summary, high-res thumbnail, URL)."""
    queries_to_try = [q.strip() for q in ([query] + (extra_queries or [])) if q and q.strip()]
    results = []
    seen_titles = set()

    for q_idx, q in enumerate(queries_to_try[:2]):
        encoded = urllib.parse.quote_plus(q)
        api_url = (
            "https://en.wikipedia.org/w/api.php?"
            f"action=query&generator=search&gsrsearch={encoded}&gsrlimit={limit}"
            "&prop=pageimages|extracts|info|description"
            "&exintro=1&explaintext=1&exsentences=3"
            "&piprop=thumbnail&pithumbsize=520&inprop=url&format=json"
        )
        raw = _curl_get(api_url, user_agent=WIKI_USER_AGENT, timeout=6)
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except Exception:
            continue

        pages = payload.get("query", {}).get("pages", {})
        sorted_pages = sorted(pages.values(), key=lambda p: p.get("index", 999))
        for page in sorted_pages:
            title = (page.get("title") or "").strip()
            if not title or title.lower() in seen_titles:
                continue
            extract = (page.get("extract") or "").strip()
            if not extract or "may refer to:" in extract[:80].lower():
                continue

            seen_titles.add(title.lower())
            thumb = page.get("thumbnail", {}).get("source", "")
            results.append({
                "id": f"wiki-{page.get('pageid', len(results))}",
                "title": title,
                "description": (page.get("description") or "").strip(),
                "summary": extract[:420],
                "image_url": thumb,
                "url": page.get("fullurl") or f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                "source": "Wikipedia",
                "is_primary": len(results) == 0 and q_idx == 0,
            })
            if len(results) >= limit:
                return results

    return results


def _classify_web_kind(domain: str) -> str:
    low_d = domain.lower()
    if any(k in low_d for k in ("wikipedia.org", "britannica.com", "merriam-webster", "nationalgeographic")):
        return "Encyclopedia"
    if any(k in low_d for k in ("youtube.com", "youtu.be", "vimeo.com")):
        return "Video"
    if any(k in low_d for k in ("reddit.com", "quora.com", "stackexchange", "stackoverflow")):
        return "Discussion"
    if any(k in low_d for k in ("amazon.", "flipkart.", "myntra.", "ebay.", "etsy.", "walmart.")):
        return "Store"
    return "Reference"


def _query_tokens(query: str) -> list:
    stop = {"the", "and", "for", "with", "from", "this", "that", "into", "about", "buy", "online", "india", "price"}
    return [t.lower() for t in re.findall(r"[A-Za-z0-9]{2,}", query or "") if t.lower() not in stop]


def _is_relevant_item(tokens: list, title: str, snippet: str, url: str) -> bool:
    if not tokens:
        return True
    haystack = f"{title} {snippet} {url}".lower()
    return any(tok in haystack for tok in tokens)


def fetch_general_web_results(query: str, domain_slug: str = "general", limit: int = 10) -> list:
    """Fetches broad live web discovery matches with strict relevance filtering + Wikipedia web fallback."""
    clean_q = (query or "").strip()
    if not clean_q:
        return []

    tokens = _query_tokens(clean_q)
    q_enc = urllib.parse.quote_plus(clean_q)
    items = []
    seen = set()

    # 1. Primary: Bing RSS XML with strict channel & token relevance validation
    rss_raw = _curl_get(f"https://www.bing.com/search?q={q_enc}&format=rss", user_agent="Mozilla/5.0", timeout=6)
    if rss_raw and "<item>" in rss_raw:
        try:
            root = ET.fromstring(rss_raw)
            ch_title = (root.findtext("./channel/title") or "").lower()
            channel_ok = not tokens or any(tok in ch_title for tok in tokens)
            if channel_ok:
                for idx, node in enumerate(root.findall(".//item")):
                    url = (node.findtext("link") or "").strip()
                    title = html.unescape((node.findtext("title") or "").strip())
                    snip = html.unescape((node.findtext("description") or "").strip())
                    if not url.startswith("http") or not title or url in seen:
                        continue
                    if not _is_relevant_item(tokens, title, snip, url):
                        continue
                    domain = urllib.parse.urlparse(url).netloc.replace("www.", "")
                    if not domain or "bing.com" in domain:
                        continue
                    seen.add(url)
                    items.append({
                        "id": f"web-{idx}",
                        "title": title[:96],
                        "domain": domain,
                        "kind": _classify_web_kind(domain),
                        "url": url,
                        "snippet": snip[:195] if snip else f"Explore {title} on {domain}",
                    })
                    if len(items) >= limit:
                        return items
        except Exception:
            pass

    # 2. Fallback: DuckDuckGo HTML with strict token relevance validation
    if len(items) < 4:
        raw = _curl_get(f"https://html.duckduckgo.com/html/?q={q_enc}", user_agent=WEB_USER_AGENT, timeout=6)
        if raw:
            links = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', raw, re.S)
            snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|div)>', raw, re.S)
            for idx, (href, raw_title) in enumerate(links):
                url = _unwrap_ddg_url(html.unescape(href))
                if not url.startswith("http") or url in seen:
                    continue
                domain = urllib.parse.urlparse(url).netloc.replace("www.", "")
                if not domain or "duckduckgo.com" in domain:
                    continue
                title = re.sub(r"<[^>]+>", "", html.unescape(raw_title)).strip()
                snip = ""
                if idx < len(snippets):
                    snip = re.sub(r"<[^>]+>", "", html.unescape(snippets[idx])).strip()
                if not title or not _is_relevant_item(tokens, title, snip, url):
                    continue
                seen.add(url)
                items.append({
                    "id": f"disc-{idx}",
                    "title": title[:96],
                    "domain": domain,
                    "kind": _classify_web_kind(domain),
                    "url": url,
                    "snippet": snip[:190] if snip else f"Explore {title} on {domain}",
                })
                if len(items) >= limit:
                    break

    # 3. Guaranteed High-Authority Reference Fallback: Wikipedia Search Articles
    if len(items) < 4:
        wiki_api = (
            f"https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={q_enc}&srlimit=6&format=json"
        )
        wraw = _curl_get(wiki_api, user_agent=WIKI_USER_AGENT, timeout=5)
        if wraw:
            try:
                wdata = json.loads(wraw)
                for idx, hit in enumerate(wdata.get("query", {}).get("search", [])):
                    wtitle = (hit.get("title") or "").strip()
                    wurl = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(wtitle.replace(' ', '_'))}"
                    if not wtitle or wurl in seen:
                        continue
                    wsnip = re.sub(r"<[^>]+>", "", html.unescape(hit.get("snippet") or "")).strip()
                    seen.add(wurl)
                    items.append({
                        "id": f"wref-{idx}",
                        "title": wtitle,
                        "domain": "en.wikipedia.org",
                        "kind": "Encyclopedia",
                        "url": wurl,
                        "snippet": (wsnip + "…")[:190] if wsnip else f"Encyclopedia reference for {wtitle}",
                    })
                    if len(items) >= limit:
                        break
            except Exception:
                pass

    return items


def build_universal_query(
    pil_image: Image.Image,
    predictions: list,
    text_intel: dict,
    domain: dict,
    fallback_title: str = "",
) -> dict:
    """Builds both a clean knowledge query (for Wikipedia/Web) and a shopping query."""
    color_name = detect_dominant_color_name(pil_image)
    top_label = clean_imagenet_label(predictions[0]["label"]) if predictions else ""
    secondary_label = clean_imagenet_label(predictions[1]["label"]) if len(predictions) > 1 else ""
    ocr_kw = (text_intel or {}).get("keywords", [])

    if domain.get("slug") == "document" and ocr_kw:
        knowledge_query = " ".join(ocr_kw[:5])
        shopping_query = " ".join(ocr_kw[:4])
    elif fallback_title:
        knowledge_query = fallback_title.strip()
        shopping_query = fallback_title.strip()
    else:
        # Knowledge query stays crisp & subject-pure (e.g. "Golden Retriever" rather than "Yellow Golden Retriever")
        if domain.get("slug") in ("animal", "nature", "landmark", "food"):
            knowledge_query = top_label or (" ".join(ocr_kw[:3])) or "Visual Object"
        else:
            parts = []
            if ocr_kw:
                parts.extend(ocr_kw[:2])
            if top_label:
                parts.append(top_label)
            knowledge_query = " ".join(parts).strip() or top_label or "Visual Object"

        # Shopping query includes color + OCR brand tokens + object label
        s_parts = []
        if color_name and domain.get("slug") in ("fashion", "tech", "object", "vehicle", "general"):
            s_parts.append(color_name)
        if ocr_kw:
            s_parts.extend(ocr_kw[:2])
        if top_label:
            s_parts.append(top_label)
        shopping_query = " ".join(s_parts).strip() or knowledge_query

    return {
        "knowledge_query": knowledge_query,
        "shopping_query": shopping_query,
        "detected_color": color_name,
        "detected_object": top_label or "Visual Subject",
        "secondary_object": secondary_label,
        "ocr_keywords": ocr_kw,
    }


def build_portal_links(query: str, text_intel: dict = None) -> dict:
    """Generates universal one-click reverse-search, knowledge, media, and shopping portal links."""
    clean_q = (query or "visual search").strip()
    enc = urllib.parse.quote_plus(clean_q)
    return {
        "google_search": f"https://www.google.com/search?q={enc}",
        "google_images": f"https://www.google.com/search?tbm=isch&q={enc}",
        "google_lens": "https://lens.google.com/",
        "bing_visual": f"https://www.bing.com/images/search?q={enc}",
        "yandex_images": f"https://yandex.com/images/search?text={enc}",
        "wikipedia": f"https://en.wikipedia.org/wiki/Special:Search?search={enc}",
        "youtube": f"https://www.youtube.com/results?search_query={enc}",
        "amazon": f"https://www.amazon.in/s?k={enc}",
        "flipkart": f"https://www.flipkart.com/search?q={enc}",
        "google_shopping": f"https://www.google.com/search?tbm=shop&q={enc}",
        "translate": (text_intel or {}).get("translate_url") or f"https://translate.google.com/?sl=auto&tl=en&text={enc}&op=translate",
    }


def run_universal_discovery(
    knowledge_query: str,
    shopping_query: str,
    domain_slug: str = "general",
    secondary_queries: list = None,
    text_intel: dict = None,
) -> dict:
    """Runs Wikipedia Knowledge, General Web Discovery, and Shopping searches concurrently."""
    t0 = time.perf_counter()
    k_q = (knowledge_query or shopping_query or "object").strip()
    s_q = (shopping_query or k_q).strip()

    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_wiki = pool.submit(fetch_wikipedia_knowledge, k_q, secondary_queries or [], 5)
        fut_web = pool.submit(fetch_general_web_results, k_q, domain_slug, 9)
        fut_shop = pool.submit(search_shopping_portals, s_q)

        wiki_cards = fut_wiki.result()
        web_results = fut_web.result()
        shopping = fut_shop.result()

    if not web_results and secondary_queries:
        web_results = fetch_general_web_results(secondary_queries[0], domain_slug, 8)

    portals = build_portal_links(k_q, text_intel=text_intel)
    # Keep shopping portal_links synchronized with universal portals
    shopping["portal_links"] = {**shopping.get("portal_links", {}), **portals}

    return {
        "query": k_q,
        "shopping_query": s_q,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "knowledge": wiki_cards,
        "web_results": web_results,
        "shopping": shopping,
        "portal_links": portals,
    }
