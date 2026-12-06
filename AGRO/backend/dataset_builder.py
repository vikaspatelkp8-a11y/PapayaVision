import os
import shutil
import glob
from collections import Counter
from PIL import Image, ImageEnhance
import random

def augment_image(img_path, save_path):
    img = Image.open(img_path).convert("RGB")
    
    # Random gentle rotations and flips to not break shape/texture features completely
    img = img.rotate(random.uniform(-15, 15))
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(random.uniform(0.8, 1.2))
    
    img.save(save_path)

def balance_dataset(data_dir="./dataset"):
    print("--- AgroVision strict dataset balancing ---")
    if not os.path.exists(data_dir):
        print(f"Error: Directory {data_dir} not found.")
        print("Please create the directory and subfolders: 'Fresh', 'Semi-Ripe', 'Defective'")
        return
        
    classes = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    
    counts = {}
    for c in classes:
        counts[c] = len(glob.glob(os.path.join(data_dir, c, "*.*")))
        
    print(f"Current class distributions: {counts}")
    
    if len(counts) == 0 or sum(counts.values()) == 0:
        print("Dataset is empty.")
        return
        
    max_count = max(counts.values())
    print(f"Target sample size per class: {max_count}")
    
    for c in classes:
        current_count = counts[c]
        if current_count < max_count:
            diff = max_count - current_count
            print(f"Oversampling '{c}' by generating {diff} synthetic augmentations...")
            
            existing_images = glob.glob(os.path.join(data_dir, c, "*.*"))
            for i in range(diff):
                src_img = random.choice(existing_images)
                ext = os.path.splitext(src_img)[1]
                save_path = os.path.join(data_dir, c, f"aug_{i}_{os.path.basename(src_img)}")
                try:
                    augment_image(src_img, save_path)
                except Exception as e:
                    print(f"Failed augmentation on {src_img}: {e}")
                    
    print("\nRe-evaluating distributions after balancing:")
    for c in classes:
        counts[c] = len(glob.glob(os.path.join(data_dir, c, "*.*")))
    print(f"Final distributions: {counts}")
    print("Dataset balanced successfully.")

if __name__ == "__main__":
    balance_dataset()
