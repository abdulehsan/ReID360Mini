"""Export a YOLO detector and a trusted Torchreid OSNet checkpoint to ONNX."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


OSNET_FILES = {
    "osnet_x0_25": "osnet.py",
    "osnet_ibn_x1_0": "osnet.py",
    "osnet_ain_x1_0": "osnet_ain.py",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("osnet_weights", type=Path)
    parser.add_argument("--yolo", default="yolov8n.pt")
    parser.add_argument("--osnet-variant", choices=OSNET_FILES, default="osnet_x0_25")
    parser.add_argument("--torchreid-models", type=Path, help="Use a local Torchreid models directory")
    parser.add_argument("--output", type=Path, default=Path("models"))
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO

    if args.torchreid_models:
        model_file = args.torchreid_models / OSNET_FILES[args.osnet_variant]
        spec = spec_from_file_location("local_osnet", model_file)
        if spec is None or spec.loader is None:
            parser.error(f"Could not load the model definition at {model_file}")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        osnet = getattr(module, args.osnet_variant)(num_classes=1, pretrained=False)
    else:
        from torchreid.models import build_model

        osnet = build_model(args.osnet_variant, num_classes=1, pretrained=False)

    checkpoint = torch.load(args.osnet_weights, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    state = {key.removeprefix("module."): tensor for key, tensor in state.items()}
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
    target = args.output / f"{Path(args.yolo).stem}.onnx"
    with TemporaryDirectory(dir=args.output) as temporary:
        staged = Path(temporary) / Path(args.yolo).name
        source = Path(args.yolo)
        if source.is_file():
            try:
                staged.hardlink_to(source.resolve())
            except OSError:
                shutil.copy2(source, staged)
        yolo_onnx = Path(YOLO(str(staged)).export(
            format="onnx", imgsz=640, opset=17, dynamic=False, simplify=False,
            nms=False, device="cpu",
        ))
        shutil.copy2(yolo_onnx, target)
    print(f"Models exported to {args.output}")


if __name__ == "__main__":
    main()
