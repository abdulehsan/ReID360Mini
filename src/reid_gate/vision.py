"""YOLO detection, OSNet embeddings and FAISS enrollment matching."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import cv2
import numpy as np

from reid_gate.rules import Recognition


@dataclass(frozen=True)
class Person:
    box: tuple[int, int, int, int]
    confidence: float
    recognition: Recognition


class Vision:
    def __init__(self, detector: Path, encoder: Path, gallery: Path | None = None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.detector = ort.InferenceSession(str(detector), options, providers=["CPUExecutionProvider"])
        self.encoder = ort.InferenceSession(str(encoder), options, providers=["CPUExecutionProvider"])
        self.detector_input = self.detector.get_inputs()[0]
        self.encoder_input = self.encoder.get_inputs()[0]
        with encoder.open("rb") as file:
            self.encoder_digest = file_digest(file, "sha256").hexdigest()
        size = self.detector_input.shape[-2:]
        if self.detector_input.shape[:2] != [1, 3] or not all(
            isinstance(value, int) and value > 0 for value in size
        ):
            raise ValueError("Export the YOLO detector with fixed image dimensions")
        if self.encoder_input.shape[1:] != [3, 256, 128]:
            raise ValueError("Export OSNet with RGB crops of height 256 and width 128")
        self.names: list[str] = []
        self.index = None
        if gallery is not None:
            with np.load(gallery, allow_pickle=False) as data:
                if "encoder_digest" in data and data["encoder_digest"].item() != self.encoder_digest:
                    raise ValueError("The enrollment gallery was built with a different OSNet model")
                self.names = data["names"].tolist()
                vectors = np.ascontiguousarray(data["vectors"], dtype=np.float32)
            if vectors.ndim != 2 or len(vectors) != len(self.names) or not len(vectors):
                raise ValueError("The enrollment gallery has invalid dimensions")
            if not np.isfinite(vectors).all() or not np.allclose(
                np.linalg.norm(vectors, axis=1), 1, atol=0.001
            ):
                raise ValueError("Enrollment vectors must have unit length")
            import faiss

            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)

    def boxes(self, frame: np.ndarray) -> list[tuple[tuple[int, int, int, int], float]]:
        height, width = frame.shape[:2]
        target_height, target_width = self.detector_input.shape[-2:]
        scale = min(target_height / height, target_width / width)
        resized_width, resized_height = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (target_width - resized_width) // 2, (target_height - resized_height) // 2
        canvas = np.full((target_height, target_width, 3), 114, dtype=np.uint8)
        canvas[top:top + resized_height, left:left + resized_width] = cv2.resize(
            frame, (resized_width, resized_height)
        )
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255
        output, = self.detector.run(None, {self.detector_input.name: tensor})
        if output.ndim != 3 or output.shape[0] != 1:
            raise ValueError("Expected a single-image YOLO detection output")
        if output.shape[2] == 6:
            rows = output[0]
            boxes = rows[(rows[:, 4] >= 0.35) & (rows[:, 5] == 0), :5]
            needs_nms = False
        elif output.shape[1] == 84:
            rows = output[0].T
            boxes = rows[rows[:, 4] >= 0.35, :5].copy()
            centers = boxes[:, :2].copy()
            sizes = boxes[:, 2:4] / 2
            boxes[:, :2] = centers - sizes
            boxes[:, 2:4] = centers + sizes
            needs_nms = True
        else:
            raise ValueError("Unsupported YOLO detection layout, expected COCO scores or xyxy detections")

        candidates, confidence = [], []
        for xmin, ymin, xmax, ymax, score in boxes:
            x1 = max(0, round((xmin - left) / scale))
            y1 = max(0, round((ymin - top) / scale))
            x2 = min(width, round((xmax - left) / scale))
            y2 = min(height, round((ymax - top) / scale))
            if x2 > x1 and y2 > y1:
                candidates.append([x1, y1, x2 - x1, y2 - y1])
                confidence.append(float(score))
        indices = (
            cv2.dnn.NMSBoxes(candidates, confidence, 0.35, 0.45)
            if needs_nms else range(len(candidates))
        )
        detections = []
        for index in np.asarray(indices, dtype=int).ravel():
            x, y, w, h = candidates[index]
            detections.append(((x, y, x + w, y + h), confidence[index]))
        return detections

    def embedding(self, crop: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(crop, (128, 256)), cv2.COLOR_BGR2RGB)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = (rgb.astype(np.float32) / 255 - mean) / std
        tensor = image.transpose(2, 0, 1)[None]
        batch = self.encoder_input.shape[0]
        if isinstance(batch, int) and batch > 1:
            tensor = np.repeat(tensor, batch, axis=0)
        output, = self.encoder.run(None, {self.encoder_input.name: tensor})
        vector = np.asarray(output[0], dtype=np.float32).reshape(-1)
        length = np.linalg.norm(vector)
        if not np.isfinite(length) or length <= 0:
            raise ValueError("OSNet produced an invalid embedding")
        return vector / length

    def people(self, frame: np.ndarray) -> list[Person]:
        people = []
        for box, confidence in self.boxes(frame):
            recognition = Recognition(None, None)
            if self.index is not None:
                x1, y1, x2, y2 = box
                vector = self.embedding(frame[y1:y2, x1:x2])
                scores, indices = self.index.search(vector[None], 1)
                recognition = Recognition(
                    self.names[int(indices[0, 0])], float(np.clip(scores[0, 0], -1, 1))
                )
            people.append(Person(box, confidence, recognition))
        return people


def annotate(frame: np.ndarray, people: list[Person], threshold: float) -> np.ndarray:
    frame = frame.copy()
    for person in people:
        x1, y1, x2, y2 = person.box
        match = person.recognition
        name = match.person if match.score is not None and match.score > threshold else "Unknown"
        label = name or "Unknown"
        if match.score is not None:
            label += f" {match.score:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (92, 217, 143), 2)
        cv2.putText(frame, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (92, 217, 143), 2, cv2.LINE_AA)
    return frame
