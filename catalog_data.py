"""Curated product catalog metadata and local image asset bootstrapper for VisualSearch."""

import os
import subprocess
from PIL import Image, ImageDraw

CATALOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "catalog")

CATEGORIES = ["All", "Footwear", "Horology", "Objects", "Hardware", "Apparel"]

CATALOG_ITEMS = [
    # --- FOOTWEAR ---
    {
        "id": "aerorunner-knit-v2",
        "probe_label": "AeroRunner",
        "is_sample_probe": True,
        "brand": "KINETIC LABS",
        "title": "AeroRunner Knit V2",
        "category": "Footwear",
        "price": 240,
        "default_roi": {"x": 0.14, "y": 0.22, "w": 0.72, "h": 0.56},
        "source_url": "https://images.unsplash.com/photo-1542291026-7eec264c27ff?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (185, 28, 28),
    },
    {
        "id": "velocity-carbon-trainer",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "ONWARD RUN",
        "title": "Velocity Carbon Trainer",
        "category": "Footwear",
        "price": 210,
        "default_roi": {"x": 0.12, "y": 0.24, "w": 0.76, "h": 0.52},
        "source_url": "https://images.unsplash.com/photo-1606107557195-0e29a4b5b4aa?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (163, 217, 45),
    },
    {
        "id": "court-low-leather",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "COMMON ATELIER",
        "title": "Court Low Leather Monochrome",
        "category": "Footwear",
        "price": 320,
        "default_roi": {"x": 0.14, "y": 0.18, "w": 0.72, "h": 0.64},
        "source_url": "https://images.unsplash.com/photo-1549298916-b41d501d3772?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (180, 126, 72),
    },
    {
        "id": "stride-mesh-pro",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "AETHER ATHLETICS",
        "title": "Stride Mesh Pro White",
        "category": "Footwear",
        "price": 195,
        "default_roi": {"x": 0.15, "y": 0.22, "w": 0.70, "h": 0.56},
        "source_url": "https://images.unsplash.com/photo-1595950653106-6c9ebd614d3a?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (225, 222, 214),
    },
    {
        "id": "apex-trail-runner",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "NORDIK LAB",
        "title": "Apex Trail Runner",
        "category": "Footwear",
        "price": 265,
        "default_roi": {"x": 0.14, "y": 0.20, "w": 0.72, "h": 0.58},
        "source_url": "https://images.unsplash.com/photo-1551107696-a4b0c5a0d9a2?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (58, 62, 68),
    },
    # --- HOROLOGY ---
    {
        "id": "chronograph-mk4",
        "probe_label": "Chronograph",
        "is_sample_probe": True,
        "brand": "MERIDIAN WORKS",
        "title": "Chronograph Mk.IV Steel",
        "category": "Horology",
        "price": 890,
        "default_roi": {"x": 0.20, "y": 0.16, "w": 0.60, "h": 0.68},
        "source_url": "https://images.unsplash.com/photo-1523275335684-37898b6baf30?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (235, 232, 222),
    },
    {
        "id": "diver-300m-auto",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "SOLIS HOROLOGY",
        "title": "Diver 300M Automatic",
        "category": "Horology",
        "price": 1240,
        "default_roi": {"x": 0.20, "y": 0.18, "w": 0.60, "h": 0.64},
        "source_url": "https://images.unsplash.com/photo-1524592094714-0f0654e20314?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (42, 48, 56),
    },
    {
        "id": "field-mechanical-38",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "TACTILE TIME",
        "title": "Field Mechanical 38mm",
        "category": "Horology",
        "price": 540,
        "default_roi": {"x": 0.18, "y": 0.18, "w": 0.64, "h": 0.64},
        "source_url": "https://images.unsplash.com/photo-1522312346375-d1a52e2b99b3?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (120, 96, 72),
    },
    {
        "id": "monolith-dress-watch",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "STUDIO KRONO",
        "title": "Monolith Quartz Minimal",
        "category": "Horology",
        "price": 420,
        "default_roi": {"x": 0.20, "y": 0.18, "w": 0.60, "h": 0.64},
        "source_url": "https://images.unsplash.com/photo-1508685096489-7aacd43bd3b1?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (68, 66, 62),
    },
    # --- OBJECTS ---
    {
        "id": "raw-matte-vessel",
        "probe_label": "Raw",
        "is_sample_probe": True,
        "brand": "ATELIER RAW",
        "title": "Raw Matte Ceramic Vessel",
        "category": "Objects",
        "price": 145,
        "default_roi": {"x": 0.22, "y": 0.18, "w": 0.56, "h": 0.66},
        "source_url": "https://images.unsplash.com/photo-1514228742587-6b1558fcca3d?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (232, 224, 206),
    },
    {
        "id": "cast-pourover-carafe",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "KINTO FORM",
        "title": "Cast Pour-Over Carafe",
        "category": "Objects",
        "price": 88,
        "default_roi": {"x": 0.20, "y": 0.16, "w": 0.60, "h": 0.68},
        "source_url": "https://images.unsplash.com/photo-1577937927133-66ef06acdf18?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (208, 198, 180),
    },
    {
        "id": "analog-rangefinder",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "OPTIK ARCHIVE",
        "title": "Analog Rangefinder M-Series",
        "category": "Objects",
        "price": 1850,
        "default_roi": {"x": 0.16, "y": 0.20, "w": 0.68, "h": 0.60},
        "source_url": "https://images.unsplash.com/photo-1526170375885-4d8ecf77b99f?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (82, 82, 84),
    },
    {
        "id": "architectural-desk-lamp",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "LUMINA OBJECT",
        "title": "Brushed Aluminum Desk Lamp",
        "category": "Objects",
        "price": 290,
        "default_roi": {"x": 0.20, "y": 0.15, "w": 0.60, "h": 0.70},
        "source_url": "https://images.unsplash.com/photo-1507473885765-e6ed057f782c?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (222, 212, 184),
    },
    # --- HARDWARE ---
    {
        "id": "keychron-q1-pro",
        "probe_label": "Keychron",
        "is_sample_probe": True,
        "brand": "KEYCHRON",
        "title": "Q1 Pro Mechanical Keyboard",
        "category": "Hardware",
        "price": 199,
        "default_roi": {"x": 0.10, "y": 0.20, "w": 0.80, "h": 0.60},
        "source_url": "https://images.unsplash.com/photo-1595225476474-87563907a212?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (168, 174, 182),
    },
    {
        "id": "minimal-alu-board",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "TYPELAB",
        "title": "Minimalist 65% Aluminum Board",
        "category": "Hardware",
        "price": 165,
        "default_roi": {"x": 0.10, "y": 0.22, "w": 0.80, "h": 0.56},
        "source_url": "https://images.unsplash.com/photo-1587829741301-dc798b83add3?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (232, 232, 230),
    },
    {
        "id": "studio-reference-cans",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "ACOUSTIC LAB",
        "title": "Studio Reference Headphones",
        "category": "Hardware",
        "price": 349,
        "default_roi": {"x": 0.18, "y": 0.16, "w": 0.64, "h": 0.68},
        "source_url": "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (235, 200, 62),
    },
    {
        "id": "precision-wireless-mouse",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "ERGOFORM",
        "title": "Precision Wireless Mouse",
        "category": "Hardware",
        "price": 119,
        "default_roi": {"x": 0.22, "y": 0.20, "w": 0.56, "h": 0.60},
        "source_url": "https://images.unsplash.com/photo-1527864550417-7fd91fc51a46?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (210, 210, 210),
    },
    # --- APPAREL ---
    {
        "id": "gore-tex-shell",
        "probe_label": "Gore-Tex",
        "is_sample_probe": True,
        "brand": "ALPINE LAB",
        "title": "Gore-Tex 3L Technical Shell",
        "category": "Apparel",
        "price": 480,
        "default_roi": {"x": 0.18, "y": 0.14, "w": 0.64, "h": 0.72},
        "source_url": "https://images.unsplash.com/photo-1591047139829-d91aecb6caea?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (166, 114, 88),
    },
    {
        "id": "heavyweight-bomber",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "FORME STUDIO",
        "title": "Heavyweight Flight Bomber",
        "category": "Apparel",
        "price": 310,
        "default_roi": {"x": 0.18, "y": 0.14, "w": 0.64, "h": 0.72},
        "source_url": "https://images.unsplash.com/photo-1551028719-00167b16eac5?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (64, 56, 52),
    },
    {
        "id": "merino-knit-crew",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "NORDIK WOOL",
        "title": "Merino Structure Crewneck",
        "category": "Apparel",
        "price": 225,
        "default_roi": {"x": 0.18, "y": 0.16, "w": 0.64, "h": 0.68},
        "source_url": "https://images.unsplash.com/photo-1620799140408-edc6dcb6d633?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (226, 219, 204),
    },
    {
        "id": "canvas-chore-coat",
        "probe_label": None,
        "is_sample_probe": False,
        "brand": "WORKWEAR CO.",
        "title": "Waxed Canvas Chore Coat",
        "category": "Apparel",
        "price": 275,
        "default_roi": {"x": 0.18, "y": 0.14, "w": 0.64, "h": 0.72},
        "source_url": "https://images.unsplash.com/photo-1544022613-e87ca75a784a?auto=format&fit=crop&w=800&q=85",
        "fallback_color": (92, 102, 86),
    },
]


def _create_fallback_image(path: str, color: tuple, title: str):
    """Generates a clean minimalist placeholder image if offline download fails."""
    img = Image.new("RGB", (800, 600), color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([120, 100, 680, 500], outline=(255, 255, 255), width=4)
    draw.text((150, 285), title, fill=(255, 255, 255))
    img.save(path, format="JPEG", quality=90)


def ensure_catalog_images(download: bool = True) -> list:
    """Ensures every catalog item has a valid local JPEG in static/catalog/."""
    os.makedirs(CATALOG_DIR, exist_ok=True)
    resolved = []
    for item in CATALOG_ITEMS:
        filename = f"{item['id']}.jpg"
        filepath = os.path.join(CATALOG_DIR, filename)

        if not os.path.exists(filepath) or os.path.getsize(filepath) < 2048:
            downloaded = False
            if download and item.get("source_url"):
                try:
                    proc = subprocess.run(
                        [
                            "curl",
                            "-fsSL",
                            "--max-time",
                            "12",
                            item["source_url"],
                            "-o",
                            filepath,
                        ],
                        capture_output=True,
                        timeout=15,
                    )
                    if proc.returncode == 0 and os.path.exists(filepath) and os.path.getsize(filepath) > 2048:
                        # Validate readable image
                        with Image.open(filepath) as im:
                            im.convert("RGB").save(filepath, format="JPEG", quality=88)
                        downloaded = True
                except Exception:
                    downloaded = False

            if not downloaded:
                _create_fallback_image(filepath, item["fallback_color"], item["title"])

        entry = dict(item)
        entry["filename"] = filename
        entry["filepath"] = filepath
        entry["image_url"] = f"/static/catalog/{filename}"
        resolved.append(entry)

    return resolved


if __name__ == "__main__":
    items = ensure_catalog_images(download=True)
    print(f"Prepared {len(items)} catalog items in {CATALOG_DIR}")
