import os

from ml_inference import classifier_instance


SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "sample_test_images")
SAMPLES = {
    "sample_ripen_1.jpg": "Ripen",
    "sample_unripen_1.jpg": "Unripen",
    "sample_defective_1.jpg": "Defective",
}
EXPECTED_CLASSES = set(SAMPLES.values())


for filename, expected_class in SAMPLES.items():
    image_path = os.path.join(SAMPLES_DIR, filename)
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Missing test image: {image_path}")

    prediction = classifier_instance.predict(image_path)
    predicted_class = prediction.get("Class")
    probabilities = prediction.get("Probabilities", {})
    if predicted_class not in EXPECTED_CLASSES:
        raise AssertionError(f"{filename} returned unexpected class: {predicted_class}")
    if predicted_class != expected_class:
        raise AssertionError(
            f"{filename} was expected to predict {expected_class}, got {predicted_class}"
        )
    if set(probabilities) != EXPECTED_CLASSES:
        raise AssertionError(f"{filename} returned unexpected probability classes: {probabilities}")

    print(
        f"{filename}: {predicted_class} "
        f"(confidence={prediction.get('Confidence', 0.0):.1%})"
    )
