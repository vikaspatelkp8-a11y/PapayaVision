import urllib.request
import json
import requests

def test_system():
    print("--- 1. Testing GET /api/models ---")
    res = requests.get('http://127.0.0.1:8000/api/models')
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    data = res.json()
    print("Response OK. Available models:", list(data['models'].keys()))
    for m_id, m_data in data['models'].items():
        print(f"  Model: {m_data['name']} ({m_data['badge']})")
        print(f"    - Accuracy: {m_data['accuracy_pct']}%")
        print(f"    - Macro F1: {m_data['macro_f1']}")
        print(f"    - Latency: {m_data['latency_ms']} ms")
        print(f"    - Parameters: {m_data['params_million']} M")
        print(f"    - Model Size: {m_data['model_size_mb']} MB")

    print("\n--- 2. Testing POST /api/compare ---")
    with open('sample_test_images/sample_ripen_1.jpg', 'rb') as f:
        res_comp = requests.post('http://127.0.0.1:8000/api/compare', files={'file': ('ripen.jpg', f, 'image/jpeg')})
    assert res_comp.status_code == 200, f"Expected 200, got {res_comp.status_code}"
    comp = res_comp.json()
    print("Compare Response OK:")
    print(f"  EfficientNetV2-B2: {comp['efficientnetv2_b2']['predicted_class']} ({comp['efficientnetv2_b2']['confidence_pct']}%) - {comp['efficientnetv2_b2']['latency_ms']}ms")
    print(f"  MobileNetV2: {comp['mobilenet_v2']['predicted_class']} ({comp['mobilenet_v2']['confidence_pct']}%) - {comp['mobilenet_v2']['latency_ms']}ms")
    print(f"  Baseline CNN: {comp['baseline_cnn']['predicted_class']} ({comp['baseline_cnn']['confidence_pct']}%) - {comp['baseline_cnn']['latency_ms']}ms")
    print(f"  Consensus: {comp['comparison']['is_consensus']} ({comp['comparison']['agreement_summary']})")

    print("\n--- 3. Testing POST /api/upload with model_name=efficientnetv2_b2 ---")
    with open('sample_test_images/sample_unripen_1.jpg', 'rb') as f:
        res_up = requests.post('http://127.0.0.1:8000/api/upload?model_name=efficientnetv2_b2', files={'file': ('unripen.jpg', f, 'image/jpeg')})
    assert res_up.status_code == 200, f"Expected 200, got {res_up.status_code}"
    up_data = res_up.json()
    print(f"Upload Response OK: Model={up_data.get('model_name')}, Class={up_data.get('predicted_class')}, Conf={up_data.get('confidence_score')}")

    print("\n--- 4. Testing Frontend HTTP Server ---")
    front_res = requests.get('http://localhost:5173/')
    assert front_res.status_code == 200, f"Frontend returned {front_res.status_code}"
    print("Frontend Vite dev server is responding with HTTP 200 OK.")

    print("\n>>> ALL SYSTEM VERIFICATIONS PASSED SUCCESSFULLY! <<<")

if __name__ == "__main__":
    test_system()
