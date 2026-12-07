"""Build a gallery from participant photos organized in named folders."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from reid_gate.vision import Vision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path)
    parser.add_argument("--detector", type=Path, default=Path("models/yolov8n.onnx"))
    parser.add_argument("--encoder", type=Path, default=Path("models/osnet.onnx"))
    parser.add_argument("--output", type=Path, default=Path("models/gallery.npz"))
    args = parser.parse_args()
    vision = Vision(args.detector, args.encoder)
    names, vectors = [], []
    for folder in sorted(args.photos.iterdir()):
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            boxes = [] if frame is None else vision.boxes(frame)
            if len(boxes) != 1:
                parser.exit(1, f"{path} must contain exactly one detected person\n")
            (x1, y1, x2, y2), _ = boxes[0]
            names.append(folder.name)
            vectors.append(vision.embedding(frame[y1:y2, x1:x2]))

    if not vectors:
        parser.exit(1, "No enrollment photos found\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.savez_compressed(output, names=names, vectors=np.stack(vectors),
                            encoder_digest=vision.encoder_digest)
    print(f"Enrolled {len(set(names))} people from {len(vectors)} photos")


if __name__ == "__main__":
    main()
