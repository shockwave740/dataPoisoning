"""
adversary.py - the "surveillance side" of the test harness.

A modern, open face pipeline used to grade the Scrubber:
  * SCRFD-500M   face detector   (InsightFace, det_500m.onnx)
  * ArcFace MBF  face recognizer (InsightFace, w600k_mbf.onnx, 512-d embeddings)

Both run through onnxruntime on CPU, fully offline once the models are on disk.
Fetch them once with:  python get_models.py

This is deliberately NOT what the Scrubber uses to find faces (that is the
AI-free Haar cascade). Using a stronger, different model as the judge is what
makes the measurement honest: we grade the cheap tool with the expensive one.

Model license note: InsightFace pretrained models are released for
non-commercial research use. Fine for coursework; check before shipping.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
DET_PATH = os.path.join(MODEL_DIR, "det_500m.onnx")
REC_PATH = os.path.join(MODEL_DIR, "w600k_mbf.onnx")

# ArcFace canonical 5-point template for a 112x112 aligned crop
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


@dataclass
class Face:
    box: np.ndarray        # x1, y1, x2, y2 (float, image pixels)
    score: float
    kps: np.ndarray        # 5x2 landmarks (eyes, nose, mouth corners)
    emb: np.ndarray | None = None


def _session(path: str):
    import onnxruntime as ort
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing model {path}. Run:  python get_models.py")
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def _nms(dets: np.ndarray, thresh: float) -> list[int]:
    x1, y1, x2, y2, s = dets.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = s.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class SCRFD:
    """Minimal SCRFD decoder (same math as insightface/model_zoo/scrfd.py)."""

    def __init__(self, path: str = DET_PATH, input_size=(640, 640),
                 det_thresh: float = 0.5, nms_thresh: float = 0.4):
        self.sess = _session(path)
        self.input_name = self.sess.get_inputs()[0].name
        self.input_size = input_size
        self.det_thresh = det_thresh
        self.nms_thresh = nms_thresh
        n_out = len(self.sess.get_outputs())
        self.fmc = 3 if n_out in (6, 9) else 5
        self.strides = [8, 16, 32] if self.fmc == 3 else [8, 16, 32, 64, 128]
        self.use_kps = n_out in (9, 15)
        self.num_anchors = 2
        self._centers = {}

    def detect(self, img_bgr: np.ndarray) -> list[Face]:
        iw, ih = self.input_size
        h, w = img_bgr.shape[:2]
        scale = min(iw / w, ih / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        canvas = np.zeros((ih, iw, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(img_bgr, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (iw, ih),
                                     (127.5, 127.5, 127.5), swapRB=True)
        outs = self.sess.run(None, {self.input_name: blob})

        scores_all, boxes_all, kps_all = [], [], []
        for idx, stride in enumerate(self.strides):
            scores = outs[idx].reshape(-1)
            bbox = outs[idx + self.fmc].reshape(-1, 4) * stride
            fh, fw = ih // stride, iw // stride
            key = (fh, fw, stride)
            if key not in self._centers:
                c = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32)
                c = (c * stride).reshape(-1, 2)
                c = np.stack([c] * self.num_anchors, axis=1).reshape(-1, 2)
                self._centers[key] = c
            centers = self._centers[key]
            pos = np.where(scores >= self.det_thresh)[0]
            b = np.stack([centers[:, 0] - bbox[:, 0], centers[:, 1] - bbox[:, 1],
                          centers[:, 0] + bbox[:, 2], centers[:, 1] + bbox[:, 3]],
                         axis=-1)
            scores_all.append(scores[pos])
            boxes_all.append(b[pos])
            if self.use_kps:
                k = outs[idx + self.fmc * 2].reshape(-1, 10) * stride
                k = k.reshape(-1, 5, 2) + centers[:, None, :]
                kps_all.append(k[pos])

        scores = np.concatenate(scores_all)
        if scores.size == 0:
            return []
        boxes = np.concatenate(boxes_all) / scale
        kps = (np.concatenate(kps_all) / scale) if self.use_kps else \
            np.zeros((len(scores), 5, 2), np.float32)
        dets = np.hstack([boxes, scores[:, None]]).astype(np.float32)
        keep = _nms(dets, self.nms_thresh)
        return [Face(box=boxes[i], score=float(scores[i]), kps=kps[i]) for i in keep]


class ArcFace:
    def __init__(self, path: str = REC_PATH):
        self.sess = _session(path)
        self.input_name = self.sess.get_inputs()[0].name

    @staticmethod
    def align(img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST,
                                           method=cv2.LMEDS)
        return cv2.warpAffine(img_bgr, M, (112, 112), borderValue=0)

    def embed(self, img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        crop = self.align(img_bgr, kps)
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112),
                                     (127.5, 127.5, 127.5), swapRB=True)
        e = self.sess.run(None, {self.input_name: blob})[0].reshape(-1)
        return e / (np.linalg.norm(e) + 1e-9)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
