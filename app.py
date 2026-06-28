import os
import uuid
import cv2
import numpy as np
import re
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from fast_plate_ocr import LicensePlateRecognizer

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static", "uploads")
RESULT_FOLDER = os.path.join("static", "results")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

print("[INFO] Loading YOLO license plate detection model...")
try:
    model = YOLO("license_plate_detector.pt")
    print("[INFO] License plate model loaded.")
except Exception:
    print("[WARN] Custom model not found. Falling back to YOLOv8n.")
    model = YOLO("yolov8n.pt")

print("[INFO] Loading plate OCR recognizer...")
recognizer = LicensePlateRecognizer("global-plates-mobile-vit-v2-model")
print("[INFO] Models ready.")


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def clean_plate_text(text: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9\s\-]", "", text.upper())
    return re.sub(r"\s+", " ", cleaned).strip()


def detect_and_extract(image_path: str, result_path: str) -> dict:
    img = cv2.imread(image_path)
    if img is None:
        return {"error": "Could not read image"}

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = model(img_rgb, conf=0.25, verbose=False)

    detections = []
    annotated = img.copy()

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id].lower()
            is_plate = "plate" in cls_name or "licence" in cls_name or "license" in cls_name
            is_vehicle = cls_name in ["car", "truck", "bus", "motorbike", "motorcycle"]

            if not (is_plate or is_vehicle):
                continue

            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            roi = img[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            predictions = recognizer.run(roi_gray)
            plate_text = clean_plate_text(predictions[0].plate) if predictions else ""

            label = f"{cls_name.upper()} | {plate_text}" if plate_text else cls_name.upper()
            color = (0, 255, 80) if is_plate else (255, 140, 0)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            cv2.rectangle(annotated, (x1, y1 - text_size[1] - 14), (x1 + text_size[0] + 8, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

            detections.append({
                "class": cls_name,
                "confidence": round(conf, 3),
                "bbox": [x1, y1, x2, y2],
                "plate_text": plate_text,
                "is_plate": is_plate,
            })

    cv2.imwrite(result_path, annotated)
    return {"detections": detections, "total": len(detections)}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return jsonify({"error": "No image file in request"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "File type not allowed"}), 400

    uid = uuid.uuid4().hex[:10]
    filename = secure_filename(f"{uid}_{file.filename}")
    upload_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    result_filename = f"result_{filename}"
    result_path = os.path.join(app.config["RESULT_FOLDER"], result_filename)

    file.save(upload_path)

    detection_data = detect_and_extract(upload_path, result_path)

    if "error" in detection_data:
        return jsonify(detection_data), 500

    return jsonify({
        "original_url": f"/static/uploads/{filename}",
        "result_url": f"/static/results/{result_filename}",
        **detection_data,
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
