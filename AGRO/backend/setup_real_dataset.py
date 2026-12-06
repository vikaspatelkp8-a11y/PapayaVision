import os
import shutil
import urllib.request
import random
from PIL import Image, ImageEnhance

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REAL_DIR = os.path.join(BASE_DIR, "dataset_real")
SAMPLES_DIR = os.path.join(BASE_DIR, "sample_test_images")

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36'
}

REAL_URLS = {
    "Fresh": [
        "https://upload.wikimedia.org/wikipedia/commons/9/9d/Taiwan_2009_Tainan_City_Organic_Farm_Bitter_Gourd_FRD_7956.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/9/9b/Momordica_charantia_22042014_%282%29.JPG",
        "https://upload.wikimedia.org/wikipedia/commons/b/b5/Momordica_charantia_22052014.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/3/30/Momordica_charantia_24042014_%282%29.jpg"
    ],
    "Semi-Ripe": [
        "https://upload.wikimedia.org/wikipedia/commons/5/5b/Momordica_charantia_01052014.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/0/01/Momordica_charantia_08052014.jpg"
    ],
    "Defective": [
        "https://upload.wikimedia.org/wikipedia/commons/1/1e/Papaya_%28Carica_papaya%29_Lasiodiplodia_fruit_rot_%2839219698451%29.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/0/0c/Peach-_Monilinia_fruit_rot_%28Brown_rot%29.jpg"
    ]
}

def augment_photo(src_path, dest_dir, prefix, count=25):
    try:
        base = Image.open(src_path).convert('RGB')
    except Exception as e:
        print(f"Error reading {src_path}: {e}")
        return

    w, h = base.size
    for i in range(count):
        im = base.copy()
        
        # Horizontal flip
        if random.random() > 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        
        # Slight rotation
        angle = random.uniform(-18, 18)
        im = im.rotate(angle, resample=Image.BICUBIC, fillcolor=(240, 240, 240))

        # Random crop (80% - 100%)
        cr = random.uniform(0.80, 1.0)
        cw, ch = int(w * cr), int(h * cr)
        left = random.randint(0, max(0, w - cw))
        top = random.randint(0, max(0, h - ch))
        im = im.crop((left, top, left + cw, top + ch))

        im = im.resize((256, 256), Image.Resampling.LANCZOS)

        # Photometric jitter
        b = random.uniform(0.88, 1.15)
        c = random.uniform(0.88, 1.15)
        s = random.uniform(0.90, 1.12)
        im = ImageEnhance.Brightness(im).enhance(b)
        im = ImageEnhance.Contrast(im).enhance(c)
        im = ImageEnhance.Color(im).enhance(s)

        out_name = f"{prefix}_var_{i:02d}.jpg"
        im.save(os.path.join(dest_dir, out_name), "JPEG", quality=93)

def main():
    print("Setting up real photographic dataset...")
    # Clean / create directories
    for cat in ["Fresh", "Semi-Ripe", "Defective"]:
        cat_dir = os.path.join(REAL_DIR, cat)
        if os.path.exists(cat_dir):
            shutil.rmtree(cat_dir)
        os.makedirs(cat_dir, exist_ok=True)
    os.makedirs(SAMPLES_DIR, exist_ok=True)

    base_imgs = {"Fresh": [], "Semi-Ripe": [], "Defective": []}

    # 1. User real images
    downloads_dir = r"C:\Users\anand\Downloads"
    u_fresh = os.path.join(downloads_dir, "WhatsApp Image 2026-09-08 at 11.05.42 PM.jpeg")
    u_def = os.path.join(downloads_dir, "defective.jpeg")

    if os.path.exists(u_fresh):
        target = os.path.join(REAL_DIR, "Fresh", "user_fresh_base.jpg")
        shutil.copyfile(u_fresh, target)
        base_imgs["Fresh"].append(target)
        # Put as primary sample test image
        shutil.copyfile(u_fresh, os.path.join(SAMPLES_DIR, "sample_fresh_1.jpg"))
        print("Loaded user fresh produce image.")

    if os.path.exists(u_def):
        target = os.path.join(REAL_DIR, "Defective", "user_defective_base.jpg")
        shutil.copyfile(u_def, target)
        base_imgs["Defective"].append(target)
        # Put as primary sample test image
        shutil.copyfile(u_def, os.path.join(SAMPLES_DIR, "sample_defective_1.jpg"))
        print("Loaded user defective produce image.")

    # 2. Download verified Wikimedia real photos
    for cat, urls in REAL_URLS.items():
        cat_dir = os.path.join(REAL_DIR, cat)
        for idx, u in enumerate(urls):
            dest = os.path.join(cat_dir, f"wiki_{cat.lower()}_{idx:02d}.jpg")
            try:
                req = urllib.request.Request(u, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=12) as resp, open(dest, 'wb') as f:
                    shutil.copyfileobj(resp, f)
                with Image.open(dest) as im:
                    im.verify()
                base_imgs[cat].append(dest)
                print(f"Downloaded real {cat} photo: {os.path.basename(dest)}")
            except Exception as e:
                if os.path.exists(dest):
                    os.remove(dest)
                print(f"Error downloading {u}: {e}")

    # Set sample_semi-ripe_1.jpg
    if base_imgs["Semi-Ripe"]:
        shutil.copyfile(base_imgs["Semi-Ripe"][0], os.path.join(SAMPLES_DIR, "sample_semi-ripe_1.jpg"))
        print("Set sample_semi-ripe_1.jpg from real photograph.")

    # 3. Augment real photographs
    for cat in ["Fresh", "Semi-Ripe", "Defective"]:
        cat_dir = os.path.join(REAL_DIR, cat)
        imgs = base_imgs[cat]
        # Calculate variations to balance dataset evenly (~60-80 images per class)
        vars_per_img = max(10, 75 // max(1, len(imgs)))
        print(f"Augmenting {len(imgs)} real photographs for {cat} ({vars_per_img} variations each)...")
        for k, p in enumerate(imgs):
            augment_photo(p, cat_dir, prefix=f"real_{cat.lower()}_{k:02d}", count=vars_per_img)

    print("\nDataset ready in:", REAL_DIR)
    for cat in ["Fresh", "Semi-Ripe", "Defective"]:
        files = [f for f in os.listdir(os.path.join(REAL_DIR, cat)) if f.endswith('.jpg')]
        print(f" - {cat}: {len(files)} real images")

if __name__ == "__main__":
    main()
