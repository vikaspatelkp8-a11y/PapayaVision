import os
import random
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

# Set deterministic seed for reproducibility
random.seed(42)
np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset_curated")
SAMPLES_DIR = os.path.join(BASE_DIR, "sample_test_images")

CLASSES = ["Fresh", "Semi-Ripe", "Defective"]
COUNTS = {
    "Fresh": 160,       # High volume fresh
    "Semi-Ripe": 80,    # Good volume semi-ripe
    "Defective": 180    # Maximum volume defective
}

def create_bitter_gourd_base(category: str, img_size=(300, 300)):
    """
    Synthesize realistic bitter gourd morphology, texture, ridges, and color tones.
    """
    # 1. Background (realistic agricultural / table / neutral background)
    bg_types = ["white", "cream", "wood", "basket", "neutral"]
    bg_choice = random.choice(bg_types)
    
    if bg_choice == "white":
        base_color = (random.randint(240, 255), random.randint(240, 255), random.randint(240, 255))
        img = Image.new("RGB", img_size, base_color)
    elif bg_choice == "cream":
        base_color = (random.randint(230, 245), random.randint(225, 240), random.randint(215, 230))
        img = Image.new("RGB", img_size, base_color)
    elif bg_choice == "wood":
        img = Image.new("RGB", img_size, (random.randint(180, 210), random.randint(150, 180), random.randint(120, 150)))
    elif bg_choice == "basket":
        img = Image.new("RGB", img_size, (random.randint(210, 230), random.randint(190, 215), random.randint(160, 185)))
    else:
        img = Image.new("RGB", img_size, (random.randint(220, 235), random.randint(225, 240), random.randint(225, 240)))

    # Add gentle noise to background
    bg_arr = np.array(img, dtype=np.int16)
    noise = np.random.randint(-12, 12, bg_arr.shape, dtype=np.int16)
    bg_arr = np.clip(bg_arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(bg_arr)

    # 2. Fruit Geometry (elongated, tapering at both ends, characteristic curved spindle shape)
    cx, cy = img_size[0] // 2 + random.randint(-15, 15), img_size[1] // 2 + random.randint(-15, 15)
    length = random.randint(180, 240)
    width = random.randint(45, 75)
    angle = random.uniform(-40, 40)
    curvature = random.uniform(-25, 25)

    # Create fruit mask and surface
    mask = Image.new("L", img_size, 0)
    draw_mask = ImageDraw.Draw(mask)

    # Parametric curve for bitter gourd body
    points = []
    num_pts = 40
    rad_angle = math.radians(angle)
    cos_a, sin_a = math.cos(rad_angle), math.sin(rad_angle)

    # Top-to-bottom centerline
    spine_x, spine_y = [], []
    for i in range(num_pts):
        t = (i / (num_pts - 1)) - 0.5 # -0.5 to 0.5
        # Primary axis position
        dist = t * length
        # Curvature offset perpendicular to axis
        offset = (1.0 - 4.0 * (t ** 2)) * curvature
        x = cx + dist * cos_a - offset * sin_a
        y = cy + dist * sin_a + offset * cos_a
        spine_x.append(x)
        spine_y.append(y)

    # Generate outer boundary with width profile (tapered ends, thick middle)
    left_boundary = []
    right_boundary = []
    for i in range(num_pts):
        t = (i / (num_pts - 1)) - 0.5
        # Spindle radius profile
        r = width * math.sqrt(max(0.01, 1.0 - 4.0 * (t ** 2)))
        
        # Add natural bumpy undulations
        bump = math.sin(i * 1.5) * 4 + math.cos(i * 3.2) * 3
        r = max(6, r + bump)

        px, py = spine_x[i], spine_y[i]
        perp_x = -sin_a
        perp_y = cos_a

        left_boundary.append((px - perp_x * r, py - perp_y * r))
        right_boundary.append((px + perp_x * r, py + perp_y * r))

    polygon_pts = left_boundary + list(reversed(right_boundary))
    draw_mask.polygon(polygon_pts, fill=255)

    # Add small stem at one tip
    stem_tip = polygon_pts[0]
    stem_end = (stem_tip[0] - cos_a * random.randint(15, 25), stem_tip[1] - sin_a * random.randint(15, 25))
    draw_mask.line([stem_tip, stem_end], fill=255, width=random.randint(4, 7))

    # 3. Apply base color palette according to category
    fruit_layer = np.zeros((img_size[1], img_size[0], 3), dtype=np.float32)
    mask_arr = np.array(mask) > 120

    if category == "Fresh":
        # Vibrant deep emerald / forest green (Hue ~ 70-130 in RGB tones)
        base_g = random.uniform(110, 160)
        base_r = random.uniform(25, 60)
        base_b = random.uniform(20, 55)
    elif category == "Semi-Ripe":
        # Yellowish green / lime transitioning into pale yellow
        base_r = random.uniform(130, 175)
        base_g = random.uniform(155, 195)
        base_b = random.uniform(30, 70)
    else: # Defective
        # Defective can be:
        # Variant A: Rotten brown/black decay patches, fungal spots, mold
        # Variant B: Overripe yellow-orange breakdown with necrotic spots
        # Variant C: Shrivelled, darkened, damaged with cuts
        defective_type = random.choice(["rot", "decay", "overripe_breakdown", "spotted"])
        if defective_type == "rot" or defective_type == "decay":
            base_r = random.uniform(60, 105)
            base_g = random.uniform(65, 100)
            base_b = random.uniform(25, 45)
        elif defective_type == "overripe_breakdown":
            base_r = random.uniform(190, 225)
            base_g = random.uniform(130, 165)
            base_b = random.uniform(20, 50)
        else:
            base_r = random.uniform(80, 120)
            base_g = random.uniform(90, 130)
            base_b = random.uniform(35, 60)

    fruit_layer[:, :, 0] = base_r
    fruit_layer[:, :, 1] = base_g
    fruit_layer[:, :, 2] = base_b

    # 4. Bitter gourd longitudinal ridges & bumpy texture
    yy, xx = np.meshgrid(np.arange(img_size[1]), np.arange(img_size[0]), indexing='ij')
    # Distance from center line
    perp_dist = (-(xx - cx) * sin_a + (yy - cy) * cos_a)
    ridge_freq = random.uniform(0.35, 0.55)
    ridges = np.sin(perp_dist * ridge_freq) * 35.0
    bump_noise = np.random.normal(0, 18, (img_size[1], img_size[0]))

    # Cylindrical lighting shading across width
    shading = np.cos(np.clip(perp_dist / (width + 1e-5), -1.4, 1.4)) * 30.0

    # Add ridges & texture to fruit layer
    texture = ridges + bump_noise + shading
    fruit_layer[:, :, 0] += texture * 0.7
    fruit_layer[:, :, 1] += texture * 1.1
    fruit_layer[:, :, 2] += texture * 0.5

    # 5. Class-specific distinctive visual features:
    if category == "Fresh":
        # Crisp highlights on ridge tips, uniform healthy green
        tip_highlight = (ridges > 15).astype(np.float32) * random.uniform(15, 30)
        fruit_layer[:, :, 1] += tip_highlight # Extra green radiance
        fruit_layer[:, :, 0] -= tip_highlight * 0.2

    elif category == "Semi-Ripe":
        # Gradient yellowing (starting from middle or tip)
        gradient = (yy / float(img_size[1])) * random.uniform(40, 70)
        fruit_layer[:, :, 0] += gradient # More yellow/red
        fruit_layer[:, :, 1] += gradient * 0.8
        fruit_layer[:, :, 2] -= gradient * 0.3

    elif category == "Defective":
        # Add prominent rot lesions, necrotic brown/black patches, fungal spots
        num_defects = random.randint(4, 10)
        for _ in range(num_defects):
            spot_idx = random.randint(0, num_pts - 1)
            spot_cx = spine_x[spot_idx] + random.uniform(-width*0.6, width*0.6)
            spot_cy = spine_y[spot_idx] + random.uniform(-width*0.6, width*0.6)
            spot_radius = random.uniform(12, 35)

            dist_sq = (xx - spot_cx)**2 + (yy - spot_cy)**2
            soft_spot = np.exp(-dist_sq / (2 * (spot_radius * 0.6)**2))

            defect_kind = random.choice(["black_rot", "brown_lesion", "yellow_halo"])
            if defect_kind == "black_rot":
                # Dark sunken necrotic decay
                fruit_layer[:, :, 0] -= soft_spot * 140
                fruit_layer[:, :, 1] -= soft_spot * 150
                fruit_layer[:, :, 2] -= soft_spot * 120
            elif defect_kind == "brown_lesion":
                # Brown sunken blight patch
                fruit_layer[:, :, 0] += soft_spot * 60
                fruit_layer[:, :, 1] -= soft_spot * 70
                fruit_layer[:, :, 2] -= soft_spot * 50
            else:
                # Yellow halo surrounding decay
                fruit_layer[:, :, 0] += soft_spot * 80
                fruit_layer[:, :, 1] += soft_spot * 50
                fruit_layer[:, :, 2] -= soft_spot * 30

    # Clip values
    fruit_layer = np.clip(fruit_layer, 0, 255).astype(np.uint8)
    fruit_img = Image.fromarray(fruit_layer)

    # Soften mask edges for realistic blending
    smooth_mask = mask.filter(ImageFilter.GaussianBlur(1.2))

    # Composite fruit onto background
    img.paste(fruit_img, (0, 0), smooth_mask)

    # Subtle soft shadow under fruit
    shadow_mask = mask.filter(ImageFilter.GaussianBlur(8))
    shadow_arr = np.array(shadow_mask) > 10
    final_arr = np.array(img, dtype=np.int16)
    final_arr[shadow_arr & (~mask_arr)] -= 25
    final_arr = np.clip(final_arr, 0, 255).astype(np.uint8)

    result_img = Image.fromarray(final_arr)

    # 6. Photometric Augmentations
    if random.random() > 0.5:
        enhancer = ImageEnhance.Contrast(result_img)
        result_img = enhancer.enhance(random.uniform(0.9, 1.25))
    if random.random() > 0.5:
        enhancer = ImageEnhance.Brightness(result_img)
        result_img = enhancer.enhance(random.uniform(0.85, 1.15))

    return result_img

def generate_full_dataset():
    print("==================================================")
    print("  AgroVision Curated Dataset Generator")
    print("==================================================")
    
    # Keep existing datasets intact! Create dataset_curated/
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(SAMPLES_DIR, exist_ok=True)

    for cat in CLASSES:
        cat_dir = os.path.join(DATASET_DIR, cat)
        os.makedirs(cat_dir, exist_ok=True)
        count = COUNTS[cat]
        print(f"Generating {count} images for class '{cat}'...")
        
        for i in range(count):
            img = create_bitter_gourd_base(cat, img_size=(256, 256))
            filename = f"{cat.lower()}_{i+1:04d}.jpg"
            img.save(os.path.join(cat_dir, filename), "JPEG", quality=92)
            
            # Save the first 4 images of each class to sample_test_images
            if i < 4:
                sample_filename = f"sample_{cat.lower()}_{i+1}.jpg"
                img.save(os.path.join(SAMPLES_DIR, sample_filename), "JPEG", quality=95)

    print("\nDataset successfully generated in:", DATASET_DIR)
    print("Sample test images stored in:", SAMPLES_DIR)
    
    for cat in CLASSES:
        num = len(os.listdir(os.path.join(DATASET_DIR, cat)))
        print(f" - {cat}: {num} images")

if __name__ == "__main__":
    generate_full_dataset()
