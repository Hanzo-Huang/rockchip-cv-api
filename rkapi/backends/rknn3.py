"""RKNN3 v1.1.0 YOLO26 detection backend for RK3572."""
import ctypes as ct
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2

from .base import BaseBackend

INPUT_SIZE = 640
CLASS_COUNT = 80


class Box(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("left", "top", "right", "bottom")]


class Detection(ct.Structure):
    _fields_ = [("box", Box), ("confidence", ct.c_float), ("class_id", ct.c_int)]


class Detections(ct.Structure):
    _fields_ = [("id", ct.c_int), ("count", ct.c_int), ("items", Detection * 128)]


class Backend(BaseBackend):
    def __init__(self, package):
        super().__init__()
        self.labels = Path(os.getenv("RK_CLASSES", package["labels"])).read_text(
            encoding="utf-8"
        ).splitlines()
        self.labels = [label.strip() for label in self.labels if label.strip()]
        if len(self.labels) != CLASS_COUNT:
            raise ValueError("class file must contain 80 nonempty labels")
        self.description = {
            "chip": "rk3572", "runtime": "rknn3", "runtime_version": "1.1.0",
            "device": "/dev/rknpu3", "input_transform": "letterbox",
            "input_width": INPUT_SIZE, "input_height": INPUT_SIZE,
            "classes": CLASS_COUNT, "nms": True,
        }
        self.prediction_metadata = {
            "model_input": {"width": INPUT_SIZE, "height": INPUT_SIZE},
            "class_count": CLASS_COUNT,
            "labels": self.labels,
            "output": {"field": "predictions", "coordinate_space": "source_image_pixels"},
        }
        self.lock = Lock()
        self.lib = ct.CDLL("/opt/rockchip/rknn3/librk3572_detector.so")
        self.lib.rk3572_open.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_size_t]
        self.lib.rk3572_open.restype = ct.c_void_p
        self.lib.rk3572_predict.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_float, ct.c_float, ct.POINTER(Detections),
            ct.POINTER(ct.c_double), ct.c_char_p, ct.c_size_t,
        ]
        self.lib.rk3572_predict.restype = ct.c_int
        self.lib.rk3572_close.argtypes = [ct.c_void_p]
        self.lib.rk3572_close.restype = None
        error = ct.create_string_buffer(512)
        self.detector = self.lib.rk3572_open(
            os.fsencode(package["file"]), os.fsencode(package["weights"]), error, len(error)
        )
        if not self.detector:
            raise RuntimeError(error.value.decode(errors="replace"))

    def image(self, image, conf, iou, source):
        started = perf_counter()
        height, width = image.shape[:2]
        scale = min(INPUT_SIZE / width, INPUT_SIZE / height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        left = (INPUT_SIZE - resized_width) // 2
        top = (INPUT_SIZE - resized_height) // 2
        resized = cv2.resize(image, (resized_width, resized_height))
        padded = cv2.copyMakeBorder(
            resized, top, INPUT_SIZE - resized_height - top,
            left, INPUT_SIZE - resized_width - left, cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        preprocess_ms = (perf_counter() - started) * 1000

        result = Detections()
        timing = (ct.c_double * 4)()
        error = ct.create_string_buffer(512)
        waiting = perf_counter()
        with self.lock:
            context_wait_ms = (perf_counter() - waiting) * 1000
            status = self.lib.rk3572_predict(
                self.detector, rgb.ctypes.data, conf, iou, ct.byref(result), timing, error, len(error)
            )
        if status:
            raise RuntimeError(error.value.decode(errors="replace"))

        predictions = []
        scale_x, scale_y = width / resized_width, height / resized_height
        for entry in result.items[:result.count]:
            box = {
                "x1": min(width, max(0, round((entry.box.left - left) * scale_x))),
                "x2": min(width, max(0, round((entry.box.right - left) * scale_x))),
                "y1": min(height, max(0, round((entry.box.top - top) * scale_y))),
                "y2": min(height, max(0, round((entry.box.bottom - top) * scale_y))),
            }
            if box["x1"] < box["x2"] and box["y1"] < box["y2"]:
                predictions.append({
                    "class": self.labels[entry.class_id], "class_id": entry.class_id,
                    "confidence": entry.confidence, "box": box,
                })
        return {
            "success": True, "source": source, "image": {"width": width, "height": height},
            "predictions": predictions,
            "timing": {
                "context_wait_ms": context_wait_ms, "preprocess_ms": preprocess_ms,
                **dict(zip(("dma_upload_ms", "rknn_run_ms", "output_get_ms", "postprocess_ms"), timing)),
            },
        }

    def close(self):
        self.lib.rk3572_close(self.detector)
