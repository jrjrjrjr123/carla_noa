#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CARLA NOA - TensorRT Engine Export Utility
Run this script ONCE before starting main.py to compile the YOLOv8 model into a TensorRT engine.
This will prevent the main simulation from freezing during startup.
"""

import sys
import os

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics package not found. Please install it first:")
    print("pip install ultralytics")
    sys.exit(1)

def main():
    print("=====================================================")
    print("  CARLA NOA - YOLOv8 TensorRT Export Utility         ")
    print("=====================================================")
    
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "weights", "best.pt")
    
    if not os.path.exists(model_path):
        # Fallback to yolov8n if best.pt doesn't exist
        print(f"Warning: {model_path} not found. Will attempt to use yolov8n.pt")
        model_path = "yolov8n.pt"

    print(f"Loading PyTorch model from: {model_path}")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Failed to load model: {e}")
        sys.exit(1)

    print("\n[1/2] Exporting to ONNX (for OpenCV DNN fallback)...")
    try:
        model.export(format="onnx", imgsz=640)
        print("ONNX Export Successful.")
    except Exception as e:
        print(f"ONNX Export Failed: {e}")

    print("\n[2/2] Exporting to TensorRT Engine (.engine)...")
    print("NOTE: This requires a CUDA GPU. It will take 1-5 minutes and may seem frozen.")
    try:
        # Export to TensorRT with FP16 precision for RTX 4050 max performance
        model.export(format="engine", device=0, half=True, workspace=4, imgsz=640)
        print("\n>>> TensorRT Export SUCCESSFUL! <<<")
        print("You can now run 'python main.py' with maximum FPS.")
    except Exception as e:
        print(f"\nTensorRT Export Failed: {e}")
        print("Troubleshooting: Make sure you have 'tensorrt' installed (pip install tensorrt)")
        print("And ensure CUDA toolkits match your PyTorch version.")

if __name__ == "__main__":
    main()
