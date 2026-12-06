import os
import sys
import json
import time
import shutil
import random
import urllib.request
import urllib.parse
from PIL import Image, ImageEnhance

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REAL_DATASET_DIR = os.path.join(BASE_DIR, "dataset_real")
SAMPLES_DIR = os.path.join(BASE_DIR, "sample_test_images")

HEADERS = {
    'User-Agent': 'AgroVisionAcademicBot/3.5 (contact: rnsit.agrovision@gmail.com; educational purpose)'
}

DOWNLOAD_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36'
}

SEARCH_QUERIES = {
    "Fresh": [
        "Momordica charantia",
        "Bitter melon fruit",
        "Carica papaya fruit",
        "Fresh green bitter gourd",
        "Momordica charantia fruit"
    ],
    "Semi-Ripe": [
        "Momordica charantia ripe",
        "Ripe bitter gourd",
        "Yellow bitter melon",
        "Ripening papaya",
        "Momordica charantia yellow"
    ],
    "Defective": [
        "Fruit rot anthracnose",
        "Rotten papaya",
        "Plant disease fruit rot",
        "Fungal rot fruit",
        "Vegetable rot disease",
        "Bitter gourd rot"
    ]
}

def search_wikimedia(query, max_items=4):
    items = []
    try:
        time.sleep(1.2)
        q_enc = urllib.parse.quote(query)
        api_url = f"https://commons.wikimedia.org/w/api.php?action=query&format=json&list=search&srsearch={q_enc}&srnamespace=6&srlimit={max_items*2}"
        req = urllib.request.Request(api_url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            titles = [r['title'] for r in data.get('query', {}).get('search', []) if r['title'].lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for t in titles[:max_items]:
            time.sleep(0.8)
            t_enc = urllib.parse.quote(t)
            info_url = f"https://commons.wikimedia.org/w/api.php?action=query&format=json&titles={t_enc}&prop=imageinfo&iiprop=url"
            req2 = urllib.request.Request(info_url, headers=HEADERS)
            try:
                with urllib.request.urlopen(req2, timeout=8) as resp2:
                    d2 = json.loads(resp2.read().decode('utf-8'))
                    pages = d2.get('query', {}).get('pages', {})
                    for p in pages.values():
                        if 'imageinfo' in p and p['imageinfo']:
                            u = p['imageinfo'][0].get('url')
                            if u and u.lower().endswith(('.jpg', '.jpeg', '.png')):
                                items.append((t, u))
            except Exception as e:
                pass
    except Exception as e:
        print(f"Error searching '{query}': {e}")
    return items

def download_and_verify(url, save_path):
    time.sleep(0.5)
    req = urllib.request.Request(url, headers=DOWNLOAD_HEADERS)
    with urllib.request.urlopen(req, timeout=12) as response, open(save_path, 'wb') as f:
        shutil.copyfileobj(response, f)
    with Image.open(save_path) as im:
        im.convert('RGB')
        return True

def augment_real_image(img_path, output_dir, prefix, num_variations=12):
    try:
        base_img = Image.open(img_path).convert('RGB')
    except Exception as e:
        return

    w, h = base_img.size
    for i in range(num_variations):
        im = base_img.copy()

        # Random horizontal flip
        if random.random() > 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        
        # Random rotation (-25 to 25 deg)
        angle = random.uniform(-25, 25)
        im = im.rotate(angle, resample=Image.BICUBIC, fillcolor=(245, 245, 245))

        # Random crop (80% - 100%)
        crop_ratio = random.uniform(0.80, 1.0)
        cw, ch = int(w * crop_ratio), int(h * crop_ratio)
        left = random.randint(0, max(0, w - cw))
        top = random.randint(0, max(0, h - ch))
        im = im.crop((left, top, left + cw, top + ch))

        im = im.resize((256, 256), Image.Resampling.LANCZOS)

        # Photometric variations
        b = random.uniform(0.88, 1.15)
        c = random.uniform(0.88, 1.15)
        s = random.uniform(0.90, 1.12)

        im = ImageEnhance.Brightness(im).enhance(b)
        im = ImageEnhance.Contrast(im).enhance(c)
        im = ImageEnhance.Color(im).enhance(s)

        out_name = f"{prefix}_aug_{i:02d}.jpg"
        im.save(os.path.join(output_dir, out_name), "JPEG", quality=92)

def main():
    print("=" * 65)
    print("  Downloading & Building Real Photographic Dataset")
    print("=" * 65)

    for cat in ["Fresh", "Semi-Ripe", "Defective"]:
        os.makedirs(os.path.join(REAL_DATASET_DIR, cat), exist_ok=True)
    os.makedirs(SAMPLES_DIR, exist_ok=True)

    base_images = {"Fresh": [], "Semi-Ripe": [], "Defective": []}

    # 1. Include user's local real images
    downloads_dir = r"C:\Users\anand\Downloads"
    user_fresh = os.path.join(downloads_dir, "WhatsApp Image 2026-09-08 at 11.05.42 PM.jpeg")
    user_defective = os.path.join(downloads_dir, "defective.jpeg")

    if os.path.exists(user_fresh):
        dest = os.path.join(REAL_DATASET_DIR, "Fresh", "user_fresh_01.jpg")
        shutil.copyfile(user_fresh, dest)
        base_images["Fresh"].append(dest)
        # Sample for quick test button
        shutil.copyfile(user_fresh, os.path.join(SAMPLES_DIR, "sample_fresh_1.jpg"))
        print("[User Image] Loaded real Fresh image:", os.path.basename(user_fresh))

    if os.path.exists(user_defective):
        dest = os.path.join(REAL_DATASET_DIR, "Defective", "user_defective_01.jpg")
        shutil.copyfile(user_defective, dest)
        base_images["Defective"].append(dest)
        # Sample for quick test button
        shutil.copyfile(user_defective, os.path.join(SAMPLES_DIR, "sample_defective_1.jpg"))
        print("[User Image] Loaded real Defective image:", os.path.basename(user_defective))

    # 2. Query Wikimedia Commons for real produce photographs
    for cat, queries in SEARCH_QUERIES.items():
        cat_dir = os.path.join(REAL_DATASET_DIR, cat)
        print(f"\n--- Fetching Real Photographs for '{cat}' ---")
        idx = len(base_images[cat]) + 1
        for q in queries:
            print(f"Searching: '{q}'...")
            items = search_wikimedia(q, max_items=3)
            for title, u in items:
                fname = f"real_{cat.lower()}_{idx:02d}.jpg"
                save_path = os.path.join(cat_dir, fname)
                try:
                    download_and_verify(u, save_path)
                    print(f"  Downloaded: {fname}")
                    base_images[cat].append(save_path)
                    idx += 1
                except Exception as e:
                    if os.path.exists(save_path):
                        os.remove(save_path)
                    print(f"  Download error: {e}")

    # Set sample_semi-ripe_1.jpg from downloaded real semi-ripe
    if base_images["Semi-Ripe"]:
        shutil.copyfile(base_images["Semi-Ripe"][0], os.path.join(SAMPLES_DIR, "sample_semi-ripe_1.jpg"))
        print("Updated sample_semi-ripe_1.jpg with real photograph")

    # 3. Augment real photographs
    print("\n--- Augmenting Real Photographs into Expanded Dataset ---")
    for cat in ["Fresh", "Semi-Ripe", "Defective"]:
        cat_dir = os.path.join(REAL_DATASET_DIR, cat)
        imgs = base_images[cat]
        print(f"Augmenting {len(imgs)} base photographs for '{cat}'...")
        for j, impath in enumerate(imgs):
            augment_real_image(impath, cat_dir, prefix=f"aug_{cat.lower()}_{j:02d}", num_variations=18)

    print("\n" + "=" * 65)
    print("Real Photographic Dataset Built Successfully!")
    for cat in ["Fresh", "Semi-Ripe", "Defective"]:
        count = len([f for f in os.listdir(os.path.join(REAL_DATASET_DIR, cat)) if f.endswith(('.jpg', '.jpeg', '.png'))])
        print(f"  - {cat}: {count} real images")
    print("=" * 65)

if __name__ == "__main__":
    main()
