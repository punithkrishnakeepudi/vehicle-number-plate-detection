# VechelScan — Vehicle Number Plate Detection System

A Flask web app that detects license plates in images using a dedicated YOLOv8 plate-detection model and reads the plate text using `fast-plate-ocr` — a purpose-built ONNX OCR model for license plates.

---

## Tech Stack

| Layer | Tool | Why |
|---|---|---|
| Web server | Flask | Lightweight Python HTTP server |
| Plate detection | YOLOv8 (Koushim/yolov8-license-plate-detection) | Fine-tuned YOLOv8 with a single `license_plate` class — far more accurate than general-purpose YOLOv8n |
| Plate OCR | fast-plate-ocr (global-plates-mobile-vit-v2-model) | ONNX MobileViT model trained specifically on license plate characters; replaces EasyOCR |
| Image processing | OpenCV | ROI crop, annotation drawing |
| Runtime | Python 3.10+ | — |

### How it works

```
Upload → YOLOv8 detects plate bounding boxes
       → Crop each ROI → Convert to grayscale
       → fast-plate-ocr reads characters
       → Annotate image → Return JSON + annotated image
```

The detection model (`license_plate_detector.pt`) runs YOLOv8 inference and outputs bounding boxes with confidence scores. Each cropped plate region is passed directly to `fast-plate-ocr`, which uses a MobileViT-V2 ONNX model trained on global license plates. No manual preprocessing (threshold, denoise, resize) is needed — the OCR model handles that internally.

---

## Project Structure

```
vechel/
├── app.py                  # Flask server + detection + OCR pipeline
├── download_model.py       # Downloads license_plate_detector.pt
├── requirements.txt
├── license_plate_detector.pt   # YOLOv8 LP detection weights (after download)
├── templates/
│   └── index.html          # Frontend UI
└── static/
    ├── uploads/            # Original uploaded images
    └── results/            # Annotated output images
```

---

## Setup

### 1. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

This installs Flask, PyTorch, Ultralytics YOLOv8, OpenCV, and `fast-plate-ocr[onnx]`. First install takes a few minutes due to PyTorch.

### 3. Download the license plate detection model

```bash
python download_model.py
```

This downloads `license_plate_detector.pt` (~6 MB) from Hugging Face (`Koushim/yolov8-license-plate-detection`). Run this once. The file is saved in the project root.

The `fast-plate-ocr` OCR model (`global_mobile_vit_v2_ocr.onnx`, ~5 MB) downloads automatically on first run and is cached in your home directory.

### 4. Start the server

```bash
python app.py
```

Open: **http://localhost:5000**

---

## API

### `POST /upload`

**Body**: `multipart/form-data`, field name `image` (PNG, JPG, JPEG, WEBP, BMP — max 16 MB)

**Response**:
```json
{
  "original_url": "/static/uploads/abc123_photo.jpg",
  "result_url": "/static/results/result_abc123_photo.jpg",
  "total": 1,
  "detections": [
    {
      "class": "license_plate",
      "confidence": 0.94,
      "bbox": [120, 200, 480, 350],
      "plate_text": "HR26 16686",
      "is_plate": true
    }
  ]
}
```

---

## Models

### Detection — `Koushim/yolov8-license-plate-detection`

- Architecture: YOLOv8 (fine-tuned from Ultralytics base)
- Classes: 1 (`license_plate`)
- Source: [Hugging Face](https://huggingface.co/Koushim/yolov8-license-plate-detection)
- Confidence threshold: 0.25 (configurable in `app.py`)

### OCR — `global-plates-mobile-vit-v2-model`

- Architecture: MobileViT-V2 (exported to ONNX)
- Trained on: Global license plates (multiple countries/formats)
- Input: Grayscale plate crop
- Source: [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr)
- Runtime: ONNX Runtime (CPU) — no GPU needed

---

## Troubleshooting

**`license_plate_detector.pt` not found** — Run `python download_model.py` first.

**`ModuleNotFoundError: onnxruntime`** — Install with `pip install "fast-plate-ocr[onnx]"`.

**Low detection confidence** — Try images with clear, well-lit plates. Heavily rotated or blurry plates may fall below the 0.25 threshold.
