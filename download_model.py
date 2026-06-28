#!/usr/bin/env python3
"""
Download a YOLOv8n model fine-tuned on license plates from Hugging Face.
Run this once before starting the Flask server.
Usage: python download_model.py
"""

import os
import urllib.request

# keremberke/yolov8n-license-plate-detection — trained specifically on license plates
MODEL_URL = "https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt"
MODEL_NAME = "license_plate_detector.pt"

def download():
    if os.path.exists(MODEL_NAME):
        print(f"[OK] '{MODEL_NAME}' already exists. Skipping download.")
        return

    print(f"[INFO] Downloading license plate YOLO model...")
    print("[NOTE] For best results, replace this with a plate-specific model.")
    print("       See: https://universe.roboflow.com/search?q=license+plate")

    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_NAME, reporthook=_progress)
        print(f"\n[OK] Saved as '{MODEL_NAME}'")
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")

def _progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    pct = min(100, downloaded * 100 / total_size) if total_size > 0 else 0
    bar = "█" * int(pct // 5) + "░" * (20 - int(pct // 5))
    print(f"\r  [{bar}] {pct:.1f}%", end="", flush=True)

if __name__ == "__main__":
    download()
