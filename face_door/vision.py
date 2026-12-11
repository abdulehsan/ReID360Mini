"""InsightFace buffalo_l detection and recognition through ONNX Runtime."""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import sys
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
    def __init__(self, models, device="auto", profile_dir=None):
        gpu_path = Path(__file__).resolve().parents[1] / ".tools" / "gpu"
        isolated_gpu = device != "cpu" and (gpu_path / "onnxruntime").is_dir()
        if isolated_gpu:
            sys.path.insert(0, str(gpu_path))
        try:
            import onnxruntime as ort
        finally:
            if isolated_gpu:
                sys.path.pop(0)
        from insightface.model_zoo import get_model

        required = ("det_10g.onnx", "w600k_r50.onnx")
        if not all((models / name).is_file() for name in required):
            raise FileNotFoundError(f"Place both buffalo_l ONNX files in {models}")
        cpu = "CPUExecutionProvider"
        cuda = "CUDAExecutionProvider"

        def load(provider):
            providers = [cpu] if provider == cpu else [provider, cpu]
            sessions = []
            for name in required:
                options = ort.SessionOptions()
                options.intra_op_num_threads = 4
                if profile_dir is not None:
                    options.enable_profiling = True
                    options.profile_file_prefix = str(profile_dir / Path(name).stem)
                sessions.append(get_model(str(models / name), providers=providers, sess_options=options))
            detector, encoder = sessions
            ctx_id = 0 if provider == cuda else -1
            detection_size = (640, 640)
            detector.prepare(ctx_id=ctx_id, input_size=detection_size, det_thresh=0.55)
            encoder.prepare(ctx_id=ctx_id)
            detector.detect(np.zeros((640, 640, 3), dtype=np.uint8))
            detection_session = detector.resolution_sessions.get(detection_size, detector.session)
            for session in (detection_session, encoder.session):
                if session.get_providers()[0] != provider:
                    raise RuntimeError(f"ONNX Runtime could not activate {provider} for both face models")
                session.disable_fallback()
            width, height = encoder.input_size
            encoder.get_feat(np.zeros((height, width, 3), dtype=np.uint8))
            return detector, encoder

        self.provider = cpu
        if device != "cpu":
            try:
                if cuda not in ort.get_available_providers():
                    raise RuntimeError("CUDA runtime is unavailable. Run scripts/setup-gpu.ps1 first.")
                # cuDNN loads additional DLLs by name at inference time on Windows.
                if isolated_gpu and sys.platform == "win32":
                    bins = sorted(gpu_path.glob("nvidia/*/bin"))
                    os.environ["PATH"] = os.pathsep.join(
                        [*(str(path) for path in bins), os.environ.get("PATH", "")]
                    )
                    self._dll_dirs = [os.add_dll_directory(str(path)) for path in bins]
                ort.preload_dlls(directory="" if isolated_gpu else None)
                self.detector, self.encoder = load(cuda)
                self.provider = cuda
            except (OSError, RuntimeError, ValueError, ort.capi.onnxruntime_pybind11_state.Fail,
                    ort.capi.onnxruntime_pybind11_state.EPFail) as exc:
                if device == "cuda":
                    raise RuntimeError(f"CUDA initialization failed: {str(exc).splitlines()[0]}") from exc
                logging.warning("CUDA unavailable; using CPU (%s)", str(exc).splitlines()[0])
        if self.provider == cpu:
            self.detector, self.encoder = load(cpu)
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
