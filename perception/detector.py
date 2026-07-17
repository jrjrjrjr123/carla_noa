# pyright: reportOptionalMemberAccess=false
# pyright: reportOptionalCall=false
"""CARLA NOA - Perception Subsystem: YOLO Object Detection"""

import numpy as np
import cv2


class ObjectDetector:
    """YOLO-based object detector with optional PyTorch backend and CPU fallback."""

    def __init__(self, config):
        self.conf_threshold = config.get('conf_threshold', 0.4)
        self.input_size = tuple(config.get('input_size', [640, 640]))
        self.device = config.get('device', 'cpu')
        self.model = None
        self._load_model(config.get('model_path', 'carla_noa/weights/yolov8n.pt'))
        self.class_names = {
            2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck', 0: 'pedestrian',
            1: 'bicycle', 6: 'train', 9: 'traffic_light'
        }
        self.last_inference_time = 0.0

    def _load_model(self, model_path):
        """Try TensorRT engine first, then auto-export if PyTorch YOLO is used, fall back to OpenCV DNN."""
        import os
        
        # Ensure model_path is absolute so it works regardless of CWD
        if not os.path.isabs(model_path):
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(base_dir, model_path)
            
        try:
            from ultralytics import YOLO  # type: ignore
            import torch
            
            # Auto-detect CUDA capabilities and handle cpu fallback safely
            if not torch.cuda.is_available():
                if self.device != 'cpu':
                    print("[Perception] CUDA is not available in PyTorch. Forcing device to 'cpu'.")
                    self.device = 'cpu'
            else:
                if self.device == 'cuda' or self.device == 'cpu':
                    self.device = 0
            
            engine_path = model_path.replace('.pt', '.engine')
            if os.path.exists(engine_path):
                print(f"[Perception] Loading TensorRT engine: {engine_path}")
                self.model = YOLO(engine_path, task='detect')
                self.backend = 'pytorch'
            else:
                print(f"[Perception] Loading PyTorch model: {model_path}")
                self.model = YOLO(model_path)
                
                # Auto-export to TensorRT if CUDA is available
                if self.device != 'cpu':
                    print(f"[Perception] GPU detected. Auto-exporting {model_path} to TensorRT (.engine)...")
                    print(f"[Perception] NOTE: This may take 1-3 minutes. Please wait.")
                    try:
                        self.model.export(format='engine', device=self.device, half=True, workspace=4)
                        if os.path.exists(engine_path):
                            print(f"[Perception] Export successful. Reloading TensorRT engine...")
                            self.model = YOLO(engine_path, task='detect')
                    except Exception as e:
                        print(f"[Perception] TensorRT export failed (will use PyTorch): {e}")
                
                self.backend = 'pytorch'
        except Exception as e:
            print(f"[Perception] Ultralytics loading failed: {e}")
            try:
                print(f"[Perception] Falling back to OpenCV DNN...")
                net = cv2.dnn.readNet(model_path.replace('.pt', '.onnx'))
                self.model = cv2.dnn_DetectionModel(net)
                self.model.setInputParams(size=self.input_size, scale=1/255, swapRB=True)
                self.backend = 'opencv'
            except Exception as e2:
                print(f"[Perception] OpenCV DNN fallback failed: {e2}")
                self.backend = 'none'

    def detect(self, image):
        """
        Run object detection on an RGB image.
        Returns: list of dicts with keys: bbox, class_name, confidence
        """
        if self.backend == 'none' or image is None:
            return []

        import time
        start_time = time.time()
        results = []

        if self.backend == 'pytorch':
            preds = self.model(image, verbose=False)
            for pred in preds:
                boxes = pred.boxes
                if boxes is None:
                    continue
                for i in range(len(boxes)):
                    conf = float(boxes.conf[i])
                    if conf < self.conf_threshold:
                        continue
                    cls_id = int(boxes.cls[i])
                    xyxy = boxes.xyxy[i].cpu().numpy()
                    results.append({
                        'bbox': [int(x) for x in xyxy],
                        'class_id': cls_id,
                        'class_name': self.class_names.get(cls_id, 'unknown'),
                        'confidence': round(conf, 3)
                    })
        elif self.backend == 'opencv':
            classes, confs, boxes = self.model.detect(image, self.conf_threshold, 0.4)
            if boxes is not None:
                for cls_id, conf, box in zip(classes, confs, boxes):
                    results.append({
                        'bbox': [int(box[0]), int(box[1]), int(box[0]+box[2]), int(box[1]+box[3])],
                        'class_id': int(cls_id),
                        'class_name': self.class_names.get(int(cls_id), 'unknown'),
                        'confidence': round(float(conf), 3)
                    })

        self.last_inference_time = (time.time() - start_time) * 1000.0
        return results