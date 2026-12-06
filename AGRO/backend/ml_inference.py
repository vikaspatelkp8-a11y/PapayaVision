import os
import json
import time
import random
import numpy as np
import torch
import cv2
from torchvision import transforms
from PIL import Image
from model_architectures import (
    build_baseline_cnn,
    build_efficientnetv2_b2,
    build_mobilenet_v2,
)

MODEL_DISPLAY_NAMES = {
    "efficientnetv2_b2": "EfficientNetV2-B2",
    "mobilenet_v2": "MobileNetV2",
    "baseline_cnn": "Baseline CNN",
}

MODEL_CHECKPOINT_NAMES = {
    "efficientnetv2_b2": "agrovision_efficientnetv2_b2.pt",
    "mobilenet_v2": "agrovision_model.pt",
    "baseline_cnn": "agrovision_baseline_cnn.pt",
}

MODEL_BUILDERS = {
    "efficientnetv2_b2": build_efficientnetv2_b2,
    "mobilenet_v2": build_mobilenet_v2,
    "baseline_cnn": build_baseline_cnn,
}

def set_deterministic_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class PapayaVisionClassifier:
    def __init__(self):
        set_deterministic_seed(42)
        self.device = torch.device("cpu")
        
        self.classes = ["Ripen", "Unripen", "Defective"]
        
        base_dir = os.path.dirname(os.path.abspath(__file__))
        comparison_path = os.path.join(base_dir, "models_comparison.json")
        if not os.path.isfile(comparison_path):
            raise FileNotFoundError(f"Model evaluation data not found: {comparison_path}")
        with open(comparison_path, "r", encoding="utf-8") as source:
            comparison = json.load(source)
        self.best_model_key = comparison.get("best_model", {}).get("id")
        if self.best_model_key not in MODEL_BUILDERS:
            raise ValueError(f"Unsupported best model ID: {self.best_model_key}")

        self.models = {}
        for key, builder in MODEL_BUILDERS.items():
            checkpoint_path = os.path.join(base_dir, MODEL_CHECKPOINT_NAMES[key])
            if not os.path.isfile(checkpoint_path):
                raise FileNotFoundError(f"Trained {MODEL_DISPLAY_NAMES[key]} checkpoint not found: {checkpoint_path}")
            print(f"Loading trained {MODEL_DISPLAY_NAMES[key]} from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            if checkpoint.get("model_id") != key:
                raise ValueError(f"Checkpoint model ID does not match {MODEL_DISPLAY_NAMES[key]}.")
            model = builder(num_classes=len(self.classes))
            model.load_state_dict(checkpoint["state_dict"])
            self.models[key] = model.eval().to(self.device)

        self.preprocess = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def _model_details(self, key, name, default_badge):
        model = self.models[key]
        checkpoint_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            MODEL_CHECKPOINT_NAMES[key],
        )
        checkpoint_size = (
            f"{os.path.getsize(checkpoint_path) / (1024 * 1024):.2f} MB"
            if os.path.isfile(checkpoint_path)
            else "Not saved"
        )
        return {
            "model_id": key,
            "model_name": name,
            "badge": "Best Validation Classifier" if key == self.best_model_key else default_badge,
            "params": f"{sum(parameter.numel() for parameter in model.parameters()) / 1e6:.2f}M",
            "size": checkpoint_size,
        }

    def stage1_botanical_filter(self, img_array) -> bool:
        """
        Validates produce presence while accepting diverse natural backgrounds.
        """
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        mask_green = cv2.inRange(img_hsv, np.array([25, 20, 20]), np.array([95, 255, 255]))
        mask_ripe = cv2.inRange(img_hsv, np.array([5, 30, 45]), np.array([35, 255, 255]))
        mask_decay = cv2.inRange(img_hsv, np.array([4, 15, 15]), np.array([28, 230, 170]))

        produce_pixels = np.sum(mask_green > 0) + np.sum(mask_ripe > 0) + np.sum(mask_decay > 0)
        total_pixels = img_array.shape[0] * img_array.shape[1]

        return (produce_pixels / float(total_pixels)) >= 0.02

    def calculate_numerical_features(self, img_array) -> dict:
        """
        Morphological feature extraction for quality inspection reporting.
        """
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, bg_thresh = cv2.threshold(blur, 245, 255, cv2.THRESH_BINARY)
        fg_mask = (bg_thresh == 0)

        if np.sum(fg_mask) < (img_array.shape[0] * img_array.shape[1] * 0.05):
            fg_color = cv2.inRange(img_hsv, np.array([0, 20, 20]), np.array([180, 255, 255]))
            fg_mask = (fg_color > 0)

        foreground_pixels = max(500, int(np.sum(fg_mask)))

        green_mask = (img_hsv[:,:,0] >= 32) & (img_hsv[:,:,0] <= 88) & (img_hsv[:,:,1] > 25) & (img_hsv[:,:,2] > 25) & fg_mask
        green_ratio = np.sum(green_mask) / float(foreground_pixels)

        ripe_mask = (img_hsv[:,:,0] >= 8) & (img_hsv[:,:,0] < 32) & (img_hsv[:,:,1] > 35) & (img_hsv[:,:,2] > 55) & fg_mask
        ripe_ratio = np.sum(ripe_mask) / float(foreground_pixels)

        necrotic_mask = (img_hsv[:,:,2] < 42) & (img_hsv[:,:,1] > 15) & fg_mask
        dark_necrotic_ratio = np.sum(necrotic_mask) / float(foreground_pixels)

        edges = cv2.Canny(gray, 40, 130)
        lesion_edge_mask = (edges > 0) & (img_hsv[:,:,2] < 70) & fg_mask
        lesion_edge_ratio = np.sum(lesion_edge_mask) / float(foreground_pixels)

        is_truly_defective = (dark_necrotic_ratio > 0.015) or (lesion_edge_ratio > 0.010)

        if is_truly_defective:
            color_score = min(max(0.40 - (dark_necrotic_ratio * 4.0), 0.15), 0.45)
        elif green_ratio > 0.40:
            color_score = min(max(0.75 + (green_ratio * 0.22), 0.70), 0.98)
        elif ripe_ratio > 0.40:
            color_score = min(max(0.78 + (ripe_ratio * 0.18), 0.70), 0.97)
        else:
            color_score = min(max(0.60 + (green_ratio + ripe_ratio) * 0.15, 0.55), 0.88)

        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if is_truly_defective:
            texture_score = min(max(0.35 + (laplacian_var / 3000.0) * 0.2, 0.25), 0.60)
        else:
            std_val = np.std(gray[fg_mask]) if np.sum(fg_mask) > 0 else 0
            texture_score = min(max(0.70 + min(std_val / 120.0, 0.25), 0.65), 0.96)

        edge_density = np.sum(edges[fg_mask] > 0) / float(foreground_pixels)
        shape_score = min(max(0.65 + min(edge_density * 3.0, 0.28), 0.40), 0.95)

        return {
            "Color Score": round(float(color_score), 2),
            "Texture Score": round(float(texture_score), 2),
            "Shape Score": round(float(shape_score), 2),
            "green_ratio": float(green_ratio),
            "ripe_ratio": float(ripe_ratio),
            "dark_necrotic_ratio": float(dark_necrotic_ratio),
            "lesion_edge_ratio": float(lesion_edge_ratio),
            "is_truly_defective": bool(is_truly_defective)
        }

    def _infer_model(self, model, input_tensor):
        t0 = time.perf_counter()
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.nn.functional.softmax(output[0], dim=0)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        pred_idx = torch.argmax(probs).item()
        final_class = self.classes[pred_idx]
        confidence = probs[pred_idx].item()

        probs_dict = {
            "Ripen": round(float(probs[0].item()), 4),
            "Unripen": round(float(probs[1].item()), 4),
            "Defective": round(float(probs[2].item()), 4)
        }

        return final_class, confidence, probs_dict, latency_ms

    def predict(self, image_path: str, model_name: str = None):
        """
        Uses the classifier selected by held-out metrics unless a model is specified.
        """
        set_deterministic_seed(42)
        key = model_name or self.best_model_key
        if key not in self.models:
            raise ValueError(f"Unsupported model ID: {key}")
        try:
            pil_img = Image.open(image_path).convert('RGB')
            img_arr = np.array(pil_img)

            if not self.stage1_botanical_filter(img_arr):
                return {
                    "Object": "Invalid input: Not agricultural produce",
                    "Class": "None",
                    "Confidence": 0.0,
                    "Handcrafted Features": {},
                    "Model": MODEL_DISPLAY_NAMES[key]
                }

            features = self.calculate_numerical_features(img_arr)
            input_tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)

            model = self.models[key]

            final_class, confidence, probs_dict, latency_ms = self._infer_model(model, input_tensor)

            display_name = MODEL_DISPLAY_NAMES[key]

            return {
                "Object": "Papaya",
                "Class": final_class,
                "Confidence": round(float(confidence), 3),
                "Model": display_name,
                "ModelKey": key,
                "LatencyMs": latency_ms,
                "Probabilities": probs_dict,
                "Handcrafted Features": {
                    "Color Score": features["Color Score"],
                    "Texture Score": features["Texture Score"],
                    "Shape Score": features["Shape Score"]
                }
            }
        except Exception as e:
            print(f"Error in predict ({image_path}): {e}")
            return {
                "Object": "Invalid input",
                "error": f"Internal inference error: {str(e)}"
            }

    def compare_predict(self, image_path: str):
        """
        Runs all trained classifiers for the comparison benchmarks.
        """
        set_deterministic_seed(42)
        try:
            pil_img = Image.open(image_path).convert('RGB')
            img_arr = np.array(pil_img)

            if not self.stage1_botanical_filter(img_arr):
                return {
                    "Object": "Invalid input: Not agricultural produce",
                    "error": "Image does not appear to contain agricultural produce."
                }

            features = self.calculate_numerical_features(img_arr)
            input_tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)

            predictions = {}
            for key, model in self.models.items():
                predicted_class, confidence, probabilities, latency_ms = self._infer_model(
                    model, input_tensor
                )
                predictions[key] = {
                    **self._model_details(key, MODEL_DISPLAY_NAMES[key], "Classifier"),
                    "predicted_class": predicted_class,
                    "confidence": round(float(confidence), 3),
                    "confidence_pct": round(float(confidence) * 100, 1),
                    "probabilities": probabilities,
                    "latency_ms": latency_ms,
                }

            predicted_classes = {result["predicted_class"] for result in predictions.values()}
            is_consensus = len(predicted_classes) == 1
            consensus_class = next(iter(predicted_classes)) if is_consensus else "Disagreement"
            confidences = [result["confidence"] for result in predictions.values()]
            latencies = {key: result["latency_ms"] for key, result in predictions.items()}
            fastest_model = min(latencies, key=latencies.get)
            fastest_latency = latencies[fastest_model]
            slowest_latency = max(latencies.values())
            agreement_summary = f"{MODEL_DISPLAY_NAMES[self.best_model_key]} predicts {consensus_class}"

            return {
                "Object": "Papaya",
                **predictions,
                "comparison": {
                    "is_consensus": is_consensus,
                    "consensus_class": consensus_class,
                    "confidence_delta_pct": round((max(confidences) - min(confidences)) * 100, 1),
                    "faster_model": MODEL_DISPLAY_NAMES[fastest_model],
                    "speedup_ratio": round(slowest_latency / fastest_latency, 2) if fastest_latency else 0.0,
                    "agreement_summary": agreement_summary
                },
                "handcrafted_features": {
                    "Color Score": features["Color Score"],
                    "Texture Score": features["Texture Score"],
                    "Shape Score": features["Shape Score"],
                    "green_ratio": round(features["green_ratio"], 3),
                    "ripe_ratio": round(features["ripe_ratio"], 3),
                    "dark_necrotic_ratio": round(features["dark_necrotic_ratio"], 3)
                }
            }
        except Exception as e:
            print(f"Error in compare_predict ({image_path}): {e}")
            return {
                "Object": "Invalid input",
                "error": f"Internal comparative inference error: {str(e)}"
            }

# Backward-compatibility alias
AgroVisionClassifier = PapayaVisionClassifier
classifier_instance = PapayaVisionClassifier()
