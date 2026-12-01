import requests
import base64
import os

# Resolve project root from this file's location (tests/ -> ..)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
img_path = os.path.join(PROJECT_ROOT, "images", "images.jpg")

print(f"Loading image from: {img_path}")
print(f"Exists: {os.path.exists(img_path)}")

with open(img_path, "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode("utf-8")

response = requests.post(
    "https://tissue-click-services-notre.trycloudflare.com/api/generate",
    json={
        "model": "glm-ocr",
        "prompt": "Text Recognition:",
        "images": [img_b64],
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "num_ctx": 8192   # Critical: 4096 default is too small, causing crashes
        }
    },
)

print(response.json()["response"])