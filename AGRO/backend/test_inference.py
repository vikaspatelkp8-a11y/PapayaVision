import os
from ml_inference import classifier_instance

samples_dir = os.path.join(os.path.dirname(__file__), "sample_test_images")
print("=" * 65)
print("       AgroVision Inference Verification Test")
print("=" * 65)

samples = {
    "sample_ripen_1.jpg": "Ripen",
    "sample_unripen_1.jpg": "Unripen",
    "sample_defective_1.jpg": "Defective",
}
results = []
for fname, expected_class in samples.items():
    fpath = os.path.join(samples_dir, fname)
    if not os.path.isfile(fpath):
        raise FileNotFoundError(f"Missing test image: {fpath}")
    prediction = classifier_instance.predict(fpath)
    predicted_class = prediction.get("Class")
    confidence = prediction.get("Confidence", 0.0)
    object_name = prediction.get("Object")
    print(f"File: {fname:<24} | Pred: {predicted_class:<10} | Conf: {confidence:.1%} | Object: {object_name}")
    results.append((fname, expected_class, predicted_class))

print("=" * 65)
correct = sum(expected == predicted for _, expected, predicted in results)

print(f"Sample smoke-test matches: {correct}/{len(results)} ({correct/len(results)*100:.1f}%)")
