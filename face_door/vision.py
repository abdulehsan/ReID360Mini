"""InsightFace buffalo_l detection and recognition through ONNX Runtime."""

from dataclasses import dataclass
from threading import Lock

import cv2
import numpy as np

from .storage import Match, unit


@dataclass(frozen=True)
class Face:
    box: tuple[int, int, int, int]
    confidence: float
    vector: np.ndarray | None


@dataclass(frozen=True)
class Result:
    decision: str
    count: int
    score: float | None = None
    match: Match | None = None


class Engine:
    def __init__(self, models):
        from onnxruntime import SessionOptions
        from insightface.model_zoo import get_model

        required = ("det_10g.onnx", "w600k_r50.onnx")
        if not all((models / name).is_file() for name in required):
            raise FileNotFoundError(f"Place both buffalo_l ONNX files in {models}")
        options = SessionOptions()
        options.intra_op_num_threads = 4
        self.detector, self.encoder = [
            get_model(str(models / name), providers=["CPUExecutionProvider"], sess_options=options)
            for name in required
        ]
        self.detector.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=0.55)
        self.encoder.prepare(ctx_id=-1)
        self.lock = Lock()

    def faces(self, frame):
        from insightface.utils.face_align import norm_crop

        with self.lock:
            boxes, landmarks = self.detector.detect(frame)
            if len(boxes) != 1:
                return [Face(tuple(int(x) for x in box[:4]), float(box[4]), None) for box in boxes]
            box = boxes[0]
            aligned = norm_crop(frame, landmark=landmarks[0], image_size=self.encoder.input_size[0])
            vector = self.encoder.get_feat(aligned).reshape(-1)
            return [Face(tuple(int(x) for x in box[:4]), float(box[4]), unit(vector))]


def recognize(faces, store, threshold):
    if not faces:
        return Result("NO_FACE", 0)
    if len(faces) != 1:
        return Result("MULTIPLE_FACES", len(faces))
    best = store.match(faces[0].vector)
    if best and best.score >= threshold:
        return Result("KNOWN", 1, best.score, best)
    return Result("UNKNOWN", 1, best.score if best else None)


def good_sample(frame, faces):
    if len(faces) != 1:
        raise ValueError("Each enrollment frame must contain exactly one face")
    face = faces[0]
    left, top, right, bottom = face.box
    height, width = frame.shape[:2]
    crop = frame[max(0, top):min(height, bottom), max(0, left):min(width, right)]
    if face.confidence < 0.65 or min(crop.shape[:2]) < 60:
        raise ValueError("Move closer and face the camera")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 35:
        raise ValueError("Enrollment image is too blurry")
    return face.vector
