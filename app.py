import os
import io
import uuid
import base64
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
import tensorflow as tf
import cv2
from PIL import Image

app = Flask(__name__)

# ─── Configuration ────────────────────────────────────────────────────────────
BASE_DIR             = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER        = os.path.join(BASE_DIR, "static", "uploads")
OUTPUT_FOLDER        = os.path.join(BASE_DIR, "static", "output")
MODEL_PATH           = os.path.join(BASE_DIR, "model", "densenet121_finetuned.keras")  # ← .keras format
ALLOWED_EXT          = {"png", "jpg", "jpeg", "bmp", "tiff"}
IMG_SIZE             = 224
CONFIDENCE_THRESHOLD = 50.0   # percent
LAST_CONV_LAYER      = "relu"

CLASS_NAMES = [
    "AML", "Basophil", "Eosinophil", "Erythroblast",
    "Immature_Granulocyte", "Lymphocyte", "Monocyte", "Neutrophil", "Platelet"
]

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ─── Load model ───────────────────────────────────────────────────────────────
print("[INFO] Loading model …")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("[INFO] Model ready.")


# ─── Helpers — exact replicas of inference.py ─────────────────────────────────

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def smart_crop_and_resize(img: np.ndarray, size: int = 224):
    """
    Exact replica of inference.py smart_crop_and_resize.
    Detects purple-stained nucleus via HSV masking, crops with padding,
    resizes to (size x size). Returns (cropped_roi, resized_roi).
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower_purple = np.array([120, 40, 40])
    upper_purple = np.array([170, 255, 255])
    mask = cv2.inRange(hsv, lower_purple, upper_purple)

    kernel = np.ones((5, 5), np.uint8)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c       = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        pad     = 20
        x       = max(0, x - pad)
        y       = max(0, y - pad)
        w       = min(img.shape[1] - x, w + 2 * pad)
        h       = min(img.shape[0] - y, h + 2 * pad)
        cropped = img[y:y+h, x:x+w]
    else:
        cropped = img

    resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_LANCZOS4)
    return cropped, resized


def generate_gradcam(img_array: np.ndarray, original: np.ndarray) -> np.ndarray:
    """
    Exact replica of inference.py generate_gradcam.
    - Uses COLORMAP_TURBO
    - Percentile-based heatmap normalisation (5–95%)
    - Heatmap resized to original image dimensions
    - Overlay on original image (not resized)
    Returns BGR uint8 overlay.
    """
    grad_model = tf.keras.models.Model(
        inputs  = model.input,
        outputs = [model.get_layer(LAST_CONV_LAYER).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        class_index = tf.argmax(predictions[0])
        loss        = predictions[:, class_index]

    grads   = tape.gradient(loss, conv_outputs)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out = conv_outputs[0]
    heatmap  = tf.reduce_sum(weights * conv_out, axis=-1)
    heatmap  = tf.nn.relu(heatmap).numpy()

    # Percentile normalisation — matches inference.py exactly
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    p_low, p_high = np.percentile(heatmap, (5, 95))
    heatmap = np.clip((heatmap - p_low) / (p_high - p_low + 1e-8), 0, 1)

    # Resize to original image dimensions (not IMG_SIZE)
    heatmap = cv2.resize(heatmap, (original.shape[1], original.shape[0]))

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_TURBO)  # ← TURBO, not JET

    overlay = cv2.addWeighted(original, 0.65, heatmap_color, 0.55, 0)
    return overlay   # BGR uint8


def bgr_to_base64(arr_bgr: np.ndarray) -> str:
    """Convert a BGR OpenCV image to a base64-encoded PNG data URI."""
    arr_rgb = cv2.cvtColor(arr_bgr, cv2.COLOR_BGR2RGB)
    pil     = Image.fromarray(arr_rgb)
    buf     = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded."}), 400

        file = request.files["file"]
        if file.filename == "" or not allowed_file(file.filename):
            return jsonify({"error": "Invalid or unsupported file."}), 400

        # Save upload
        uid      = uuid.uuid4().hex
        filename = f"{uid}_{secure_filename(file.filename)}"
        img_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(img_path)

        # 1. Load original BGR image
        original = cv2.imread(img_path)
        if original is None:
            return jsonify({"error": "Could not read image."}), 400

        # 2. Smart crop + resize (HSV purple nucleus detection)
        cropped_roi, resized_roi = smart_crop_and_resize(original, size=IMG_SIZE)

        # 3. Preprocess for model (matches inference.py: /255.0 only)
        img_array = resized_roi.astype("float32") / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # 4. Predict
        predictions     = model(img_array, training=False).numpy()
        predicted_index = int(np.argmax(predictions))
        predicted_class = CLASS_NAMES[predicted_index]
        confidence      = float(predictions[0][predicted_index]) * 100

        # 5. Determine verdict — matches inference.py logic exactly
        if confidence < CONFIDENCE_THRESHOLD:
            verdict  = "UNCERTAIN"
            is_aml   = False
            category = f"Confidence below {CONFIDENCE_THRESHOLD}% threshold"
        elif predicted_class == "AML":
            verdict  = "AML"
            is_aml   = True
            category = "Subclass of Leukemia (Malignant)"
        else:
            verdict  = predicted_class
            is_aml   = False
            category = "Normal Blood Cell"

        # 6. Full class probabilities
        probabilities = [
            {"label": CLASS_NAMES[i], "probability": round(float(predictions[0][i]) * 100, 2)}
            for i in range(len(CLASS_NAMES))
        ]
        probabilities_sorted = sorted(probabilities, key=lambda x: x["probability"], reverse=True)

        # 7. Grad-CAM — ONLY when AML + confidence ≥ threshold (matches inference.py)
        heatmap_b64  = None
        heatmap_file = None

        if is_aml:
            overlay_bgr  = generate_gradcam(img_array, original)
            out_filename = f"heatmap_{uid}.png"
            out_path     = os.path.join(OUTPUT_FOLDER, out_filename)
            cv2.imwrite(out_path, overlay_bgr)
            heatmap_b64  = bgr_to_base64(overlay_bgr)
            heatmap_file = out_filename

        return jsonify({
            "verdict":       verdict,
            "is_aml":        is_aml,
            "is_uncertain":  confidence < CONFIDENCE_THRESHOLD,
            "category":      category,
            "confidence":    round(confidence, 2),
            "probabilities": probabilities_sorted,
            "heatmap_b64":   heatmap_b64,
            "heatmap_file":  heatmap_file,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/download/<filename>")
def download(filename):
    return send_from_directory(OUTPUT_FOLDER, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
