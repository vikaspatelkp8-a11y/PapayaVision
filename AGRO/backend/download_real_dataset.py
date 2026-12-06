import os
import urllib.request
import urllib.parse
import json
import shutil
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REAL_DATASET_DIR = os.path.join(BASE_DIR, "dataset_real")

CATEGORIES = {
    "Fresh": [
        "Momordica charantia",
        "Bitter melon",
        "Bitter gourd vegetable",
        "Fresh green bitter gourd",
        "Carica papaya fruit",
        "Fresh papaya",
        "Green produce"
    ],
    "Semi-Ripe": [
        "Momordica charantia ripe",
        "Ripe bitter gourd",
        "Yellow bitter melon",
        "Ripening papaya",
        "Semi ripe fruit"
    ],
    "Defective": [
        "Anthracnose fruit",
        "Fruit rot disease",
        "Bitter gourd rot",
        "Rotten papaya",
        "Fungal rot fruit",
        "Bacterial soft rot vegetable",
        "Plant disease fruit decay"
    ]
}

def get_wikimedia_images(query, max_results=8):
    urls = []
    try:
        search_url = f"https://commons.wikimedia.org/w/api.php?action=query&format=json&list=search&srsearch={urllib.parse.quote(query)}&srnamespace=6&srlimit={max_results*2}"
        req = urllib.request.Request(search_url, headers={'User-Agent': 'AgroVisionResearch/2.0 (student@rnsit.ac.in)'})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            results = data.get('query', {}).get('search', [])

        for item in results:
            title = item.get('title', '')
            if not title.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            
            # Fetch direct image URL
            info_url = f"https://commons.wikimedia.org/w/api.php?action=query&format=json&titles={urllib.parse.quote(title)}&prop=imageinfo&iiprop=url"
            req2 = urllib.request.Request(info_url, headers={'User-Agent': 'AgroVisionResearch/2.0 (student@rnsit.ac.in)'})
            try:
                with urllib.request.urlopen(req2, timeout=10) as resp2:
                    data2 = json.loads(resp2.read().decode('utf-8'))
                    pages = data2.get('query', {}).get('pages', {})
                    for p in pages.values():
                        if 'imageinfo' in p and len(p['imageinfo']) > 0:
                            img_url = p['imageinfo'][0].get('url')
                            if img_url and img_url.lower().endswith(('.jpg', '.jpeg', '.png')):
                                urls.append((title, img_url))
                                if len(urls) >= max_results:
                                    return urls
            except Exception:
                pass
    except Exception as e:
        print(f"Error querying Wikimedia for '{query}': {e}")

    return urls

def download_and_save():
    print("=" * 60)
    print("  Downloading Real Photographic Agricultural Dataset")
    print("=" * 60)

    for cat in ["Fresh", "Semi-Ripe", "Defective"]:
        cat_dir = os.path.join(REAL_DATASET_DIR, cat)
        os.makedirs(cat_dir, exist_ok=True)

    # 1. First, include user's local real images
    downloads_dir = r"C:\Users\anand\Downloads"
    fresh_user = os.path.join(downloads_dir, "WhatsApp Image 2026-09-08 at 11.05.42 PM.jpeg")
    defective_user = os.path.join(downloads_dir, "defective.jpeg")

    if os.path.exists(fresh_user):
        target = os.path.join(REAL_DATASET_DIR, "Fresh", "user_fresh_real_01.jpg")
        shutil.copyfile(fresh_user, target)
        print("Included real user fresh image:", target)

    if os.path.exists(defective_user):
        target = os.path.join(REAL_DATASET_DIR, "Defective", "user_defective_real_01.jpg")
        shutil.copyfile(defective_user, target)
        print("Included real user defective image:", target)

    # Check uploads directory for real images
    uploads_dir = os.path.join(BASE_DIR, "uploads")
    if os.path.exists(uploads_dir):
        for f in os.listdir(uploads_dir):
            if f.endswith((".jpeg", ".jpg", ".png")) and os.path.getsize(os.path.join(uploads_dir, f)) > 10000:
                # Include as real reference
                pass

    # 2. Fetch real photographs from Wikimedia Commons
    for cat, queries in CATEGORIES.items():
        cat_dir = os.path.join(REAL_DATASET_DIR, cat)
        img_idx = len(os.listdir(cat_dir)) + 1
        
        for q in queries:
            print(f"Fetching real photographs for '{cat}' [{q}]...")
            items = get_wikimedia_images(q, max_results=6)
            for title, url in items:
                save_path = os.path.join(cat_dir, f"real_{cat.lower()}_{img_idx:03d}.jpg")
                try:
                    req = urllib.request.Request(url, headers={'User-Agent': 'AgroVisionResearch/2.0 (student@rnsit.ac.in)'})
                    with urllib.request.urlopen(req, timeout=12) as response, open(save_path, 'wb') as out_file:
                        shutil.copyfileobj(response, out_file)
                    
                    # Verify it's a valid openable image
                    with Image.open(save_path) as im:
                        im.verify()
                    print(f"  Saved: {os.path.basename(save_path)} ({title})")
                    img_idx += 1
                except Exception as e:
                    if os.path.exists(save_path):
                        os.remove(save_path)
                    print(f"  Failed {url}: {e}")

    # Print summary
    print("\n" + "=" * 60)
    print("Real Image Download Summary:")
    for cat in ["Fresh", "Semi-Ripe", "Defective"]:
        cat_dir = os.path.join(REAL_DATASET_DIR, cat)
        count = len(os.listdir(cat_dir))
        print(f"  - {cat}: {count} real images")
    print("=" * 60)

if __name__ == "__main__":
    download_and_save()
