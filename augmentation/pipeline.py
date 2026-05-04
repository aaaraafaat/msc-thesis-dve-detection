import os, glob, argparse
import cv2
import albumentations as A
from tqdm import tqdm

SEVERITY = {
    "fog": [
        {"fog_coef_range": (0.1, 0.15)},
        {"fog_coef_range": (0.2, 0.3)},
        {"fog_coef_range": (0.35, 0.45)},
        {"fog_coef_range": (0.5, 0.6)},
        {"fog_coef_range": (0.7, 0.8)},
    ],
    "rain": [
        {"drop_length": 10, "blur_value": 2},
        {"drop_length": 15, "blur_value": 3},
        {"drop_length": 20, "blur_value": 4},
        {"drop_length": 25, "blur_value": 5},
        {"drop_length": 30, "blur_value": 6},
    ],
    "lowlight": [
        {"brightness_limit": (-0.25, -0.15)},
        {"brightness_limit": (-0.4, -0.3)},
        {"brightness_limit": (-0.55, -0.45)},
        {"brightness_limit": (-0.7, -0.6)},
        {"brightness_limit": (-0.85, -0.75)},
    ],
}

def get_transform(deg_type, level):
    params = SEVERITY[deg_type][level - 1]
    if deg_type == "fog":
        return A.RandomFog(**params, alpha_coef=0.1, p=1.0)
    elif deg_type == "rain":
        return A.RandomRain(slant_lower=-10, slant_upper=10, drop_width=1, **params, p=1.0)
    elif deg_type == "lowlight":
        return A.RandomBrightnessContrast(**params, contrast_limit=(-0.2, -0.1), p=1.0)

def process_folder(input_dir, output_dir, deg_type, level):
    os.makedirs(output_dir, exist_ok=True)
    transform = get_transform(deg_type, level)
    images = glob.glob(os.path.join(input_dir, "*.jpg")) + glob.glob(os.path.join(input_dir, "*.png"))
    
    for img_path in tqdm(images, desc=f"{deg_type} L{level}"):
        img = cv2.imread(img_path)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        augmented = transform(image=img_rgb)["image"]
        augmented_bgr = cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)
        out_path = os.path.join(output_dir, os.path.basename(img_path))
        cv2.imwrite(out_path, augmented_bgr)
    
    print(f"Saved {len(images)} images to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--type", required=True, choices=["fog", "rain", "lowlight"])
    parser.add_argument("--level", required=True, type=int, choices=[1,2,3,4,5])
    args = parser.parse_args()
    process_folder(args.input, args.output, args.type, args.level)