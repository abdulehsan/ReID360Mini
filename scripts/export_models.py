"""Export YOLOv8n and a trusted Torchreid OSNet x0.25 checkpoint to ONNX."""

import argparse
from pathlib import Path
import shutil


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("osnet_weights", type=Path)
    parser.add_argument("--yolo", default="yolov8n.pt")
    parser.add_argument("--output", type=Path, default=Path("models"))
    args = parser.parse_args()

    import torch
    from torchreid.models import build_model
    from ultralytics import YOLO

    checkpoint = torch.load(args.osnet_weights, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    state = {key.removeprefix("module."): tensor for key, tensor in state.items()}
    osnet = build_model("osnet_x0_25", num_classes=1, pretrained=False)
    feature_keys = {key for key in osnet.state_dict() if not key.startswith("classifier.")}
    missing = feature_keys - state.keys()
    if missing:
        parser.exit(1, f"OSNet checkpoint missing required feature weights: {sorted(missing)}\n")
    osnet.load_state_dict({key: state[key] for key in feature_keys}, strict=False)
    osnet.eval()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(osnet, torch.zeros((1, 3, 256, 128)), args.output / "osnet.onnx",
                      input_names=["crop"], output_names=["embedding"], opset_version=17,
                      dynamo=False)
    yolo_onnx = Path(YOLO(args.yolo).export(format="onnx", imgsz=640, opset=17,
                                           dynamic=False, simplify=False, nms=False))
    target = args.output / "yolov8n.onnx"
    if yolo_onnx.resolve() != target.resolve():
        shutil.copy2(yolo_onnx, target)
    print(f"Models exported to {args.output}")


if __name__ == "__main__":
    main()
