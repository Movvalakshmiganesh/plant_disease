"""PlantScan web app: upload a leaf photo, get a disease prediction.

Runs an ONNX image classifier with onnxruntime (small enough for Render's free plan).
The model lives in model/model.onnx + model/classes.json. To switch to the paper's
Multi-Scale RNN-Transformer model, export it to ONNX with the same input
(1x3x224x224, normalised with mean/std 0.5) and 38 outputs, then replace the files.
"""
import io
import json
import os

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")

app = Flask(__name__, static_folder="static", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB uploads

with open(os.path.join(MODEL_DIR, "classes.json"), encoding="utf-8") as f:
    CLASSES = json.load(f)["classes"]
with open(os.path.join(BASE, "advice.json"), encoding="utf-8") as f:
    ADVICE = json.load(f)
with open(os.path.join(MODEL_DIR, "model_info.json"), encoding="utf-8") as f:
    MODEL_INFO = json.load(f)

SESSION = ort.InferenceSession(
    os.path.join(MODEL_DIR, MODEL_INFO["file"]), providers=["CPUExecutionProvider"]
)
INPUT_NAME = SESSION.get_inputs()[0].name
LOW_CONFIDENCE = 0.60


def preprocess(raw: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    scale = 256 / min(w, h)
    img = img.resize((max(224, round(w * scale)), max(224, round(h * scale))), Image.BILINEAR)
    w, h = img.size
    left, top = (w - 224) // 2, (h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return np.transpose(x, (2, 0, 1))[None]  # 1x3x224x224


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def split_label(label: str):
    crop, _, disease = label.partition("___")
    clean = lambda s: s.replace("_", " ").replace(",", "").strip()
    crop = clean(crop)
    disease = clean(disease)
    return crop, disease[:1].upper() + disease[1:]


def describe(label: str) -> dict:
    crop, disease = split_label(label)
    healthy = disease.lower() == "healthy"
    info = ADVICE.get(label) or ADVICE["_default"]
    return {
        "label": label,
        "crop": crop,
        "disease": disease,
        "healthy": healthy,
        "about": info["about"],
        "actions": info["actions"],
    }


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/health")
def health():
    return jsonify(status="ok", model=MODEL_INFO["name"], classes=len(CLASSES))


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="No image was uploaded."), 400
    try:
        x = preprocess(file.read())
    except (UnidentifiedImageError, OSError):
        return jsonify(error="That file isn't a readable image. Use a JPG or PNG."), 400

    logits = SESSION.run(None, {INPUT_NAME: x})[0][0]
    probs = softmax(logits.astype(np.float64))
    top = np.argsort(probs)[::-1][:3]
    best = describe(CLASSES[int(top[0])])
    conf = float(probs[top[0]])
    return jsonify(
        prediction=best,
        confidence=conf,
        low_confidence=conf < LOW_CONFIDENCE,
        top3=[
            {
                "crop": split_label(CLASSES[int(i)])[0],
                "disease": split_label(CLASSES[int(i)])[1],
                "probability": float(probs[i]),
            }
            for i in top
        ],
        model=MODEL_INFO,
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is too large (limit 8 MB)."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
