import os
import sys
import json
import shutil
import random
import urllib.request
import urllib.parse
from PIL import Image, ImageEnhance, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REAL_DATASET_DIR = os.path.join(BASE_DIR, "dataset_real")
SAMPLES_DIR = os.path.join(BASE_DIR, "sample_test_images")

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36'
}

SEARCH_TERMS = {
    "Fresh": [
        "Momordica charantia",
        "Bitter melon fruit",
        "Karela vegetable",
        "Fresh green bitter gourd",
        "Carica papaya fruit",
        "Fresh papaya"
    ],
    "Semi-Ripe": [
        "Momordica charantia ripe",
        "Bitter gourd yellow",
        "Ripe bitter melon",
        "Ripening papaya",
        "Semi ripe fruit"
    ],
    "Defective": [
        "Anthracnose fruit rot",
        "Fruit rot disease",
        "Rotten papaya",
        "Fungal rot fruit",
        "Bitter gourd disease",
        "Bacterial soft rot fruit"
    ]
}

def get_wikimedia_urls(query, max_items=6):
    items = []
    try:
        q_enc = urllib.parse.quote(query)
        api_url = f"https://commons.wikimedia.org/w/api.php?action=query&format=json&list=search&srsearch={q_enc}&srnamespace=6&srlimit={max_items*2}"
        req = urllib.request.Request(api_url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            titles = [r['title'] for r in data.get('query', {}).get('search', []) if r['title'].lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for t in titles[:max_items]:
            t_enc = urllib.parse.quote(t)
            info_url = f"https://commons.wikimedia.org/w/api.php?action=query&format=json&titles={t_enc}&prop=imageinfo&iiprop=url"
            req2 = urllib.request.Request(info_url, headers=HEADERS)
            try:
                with urllib.request.urlopen(req2, timeout=6) as resp2:
                    d2 = json.loads(resp2.read().decode('utf-8'))
                    for p in d2.get('query', {}).get('pages', {}).values():
                        if 'imageinfo' in p and p['imageinfo']:
                            u = p['imageinfo'][0].get('url')
                            if u and u.lower().endswith(('.jpg', '.jpeg', '.png')):
                                items.append((t, u))
            except Exception:
                pass
    except Exception as e:
        print(f"Search error for '{query}': {e}")
    return items

def download_image(url, save_path):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=10) as resp, open(save_path, 'wb') as f:
        shutil.copyfileobj(resp, f)
    # Check valid image
    with Image.open(save_path) as im:
        im.verify()

def augment_real_image(img_path, output_dir, prefix, num_variations=8):
    try:
        base_img = Image.open(img_path).convert('RGB')
    except Exception as e:
        print(f"Cannot open {img_path}: {e}")
        return

    w, h = base_img.size
    for i in range(num_variations):
        im = base_img.copy()

        # Random horizontal flip
        if random.random() > 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        
        # Random subtle rotation (-20 to 20 deg)
        angle = random.uniform(-20, 20)
        im = im.rotate(angle, resample=Image.BICUBIC, fillcolor=(240, 240, 240))

        # Random crop (85% - 100%)
        crop_ratio = random.uniform(0.85, 1.0)
        cw, ch = int(w * crop_ratio), int(h * crop_ratio)
        left = random.randint(0, w - cw)
        top = random.randint(0, h - ch)
        im = im.crop((left, top, left + cw, top + ch))

        # Resize to standard size (256x256)
        im = im.resize((256, 256), Image.Resampling.LANCZOS)

        # Photometric jitter
        brightness = random.uniform(0.9, 1.15)
        contrast = random.uniform(0.9, 1.15)
        color = random.uniform(0.9, 1.1)

        im = ImageEnhance.Brightness(im).enhance(brightness)
        im = ImageEnhance.Contrast(im).enhance(contrast)
        im = ImageEnhance.Color(im).enhance(color)

        out_name = f"{prefix}_aug_{i:02d}.jpg"
        im.save(os.path.join(output_dir, out_name), "JPEG", quality=92)

def build_dataset():
    print("=" * 60)
    print("  Building Real Photographic Agricultural Dataset")
    print("=" * 60)

    for cat in ["Fresh", "Semi-Ripe", "Defective"]:
        os.makedirs(os.path.join(REAL_DATASET_DIR, cat), exist_ok=True)
    os.makedirs(SAMPLES_DIR, exist_ok=True)

    # 1. User Local Real Images
    downloads_dir = r"C:\Users\anand\Downloads"
    fresh_user = os.path.join(downloads_dir, "WhatsApp Image 2026-09-08 at 11.05.42 PM.jpeg")
    defective_user = os.path.join(downloads_dir, "defective.jpeg")

    real_base_images = {"Fresh": [], "Semi-Ripe": [], "Defective": []}

    if os.path.exists(fresh_user):
        t = os.path.join(REAL_DATASET_DIR, "Fresh", "user_fresh_papaya.jpg")
        shutil.copyfile(fresh_user, t)
        # Also copy as sample
        shutil.copyfile(fresh_user, os.path.join(SAMPLES_DIR, "sample_fresh_real.jpg"))
        real_base_images["Fresh"].append(t)
        print("[User Image] Added user fresh image:", os.path.basename(fresh_user))

    if os.path.exists(defective_user):
        t = os.path.join(REAL_DATASET_DIR, "Defective", "user_defective_papaya.jpg")
        shutil.copyfile(defective_user, t)
        # Also copy as sample
        shutil.copyfile(defective_user, os.path.join(SAMPLES_DIR, "sample_defective_real.jpg"))
        real_base_images["Defective"].append(t)
        print("[User Image] Added user defective image:", os.path.basename(defective_user))

    # Also check uploads folder for any real uploads
    uploads_dir = os.path.join(BASE_DIR, "uploads")
    if os.path.exists(uploads_dir):
        for f in os.listdir(uploads_dir):
            fp = os.path.join(uploads_dir, f)
            if f.endswith((".jpg", ".jpeg")) and os.path.getsize(fp) > 15000:
                pass

    # 2. Download from Wikimedia Commons
    for cat, queries in SEARCH_TERMS.items():
        cat_dir = os.path.join(REAL_DATASET_DIR, cat)
        print(f"\n--- Downloading Real '{cat}' Photographs ---")
        idx = 1
        for q in queries:
            print(f"Querying: {q}...")
            urls = get_wikimedia_urls(q, max_items=4)
            for title, u in urls:
                save_path = os.path.join(cat_dir, f"base_real_{cat.lower()}_{idx:02d}.jpg")
                try:
                    download_image(u, save_path)
                    print(f"  Downloaded: {os.path.basename(save_path)}")
                    real_base_images[cat].append(save_path)
                    idx += 1
                except Exception as e:
                    if os.path.exists(save_path):
                        os.remove(save_path)
                    print(f"  Failed: {e}")

    # 3. Augment Real Photographs to build a high volume training set
    print("\n--- Augmenting Real Photographs for Training ---")
    for cat in ["Fresh", "Semi-Ripe", "Defective"]:
        cat_dir = os.path.join(REAL_DATASET_DIR, cat)
        base_imgs = real_base_images[cat]
        print(f"Augmenting {len(base_imgs)} base real images for class '{cat}'...")
        for j, bpath in enumerate(base_imgs):
            augment_real_image(bpath, cat_dir, prefix=f"aug_{cat.lower()}_{j:02d}", num_variations=15)

    # 4. Update sample_test_images with real photographs
    for cat in ["Fresh", "Semi-Ripe", "Defective"]:
        cat_dir = os.path.join(REAL_DATASET_DIR, cat)
        files = [f for f in os.listdir(cat_dir) if f.endswith(('.jpg', '.jpeg'))]
        if files:
            sample_dest = os.path.join(SAMPLES_DIR, f"sample_{cat.lower()}_1.jpg")
            shutil.copyfile(os.path.join(cat_dir, files[0]), sample_dest)
            print(f"Updated real sample test image for {cat}: {files[0]}")

    print("\n" + "=" * 60)
    print("Real Photographic Dataset Built Successfully!")
    for cat in ["Fresh", "Semi-Ripe", "Defective"]:
        cat_dir = os.path.join(REAL_DATASET_DIR, cat)
        total = len([f for f in os.listdir(cat_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
        print(f"  - {cat}: {total} real images")
    print("=" * 60)

if __name__ == "__main__":
    build_dataset()
