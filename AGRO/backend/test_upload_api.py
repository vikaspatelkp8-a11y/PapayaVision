import requests

url = "http://localhost:8000/api/upload"

tests = [
    ("Fresh Produce (User Screenshot Image)", r"C:\Users\anand\Downloads\WhatsApp Image 2026-09-08 at 11.05.42 PM.jpeg"),
    ("Defective Produce (Rot Cavity Image)", r"C:\Users\anand\Downloads\defective.jpeg")
]

for label, p in tests:
    with open(p, "rb") as f:
        files = {"file": (p.split("\\")[-1], f, "image/jpeg")}
        resp = requests.post(url, files=files)
        print(f"--- {label} ---")
        if resp.status_code == 200:
            data = resp.json()
            print(f"Prediction: {data.get('predicted_class')}")
            print(f"Confidence: {data.get('confidence_score') * 100:.1f}%")
            print(f"Color: {data.get('color_score')}, Texture: {data.get('texture_score')}, Shape: {data.get('shape_score')}")
        else:
            print(f"Error {resp.status_code}: {resp.text}")
