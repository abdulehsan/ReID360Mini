"""Run the Face Door dashboard or API."""

import argparse
import os
from pathlib import Path
import sys

from .controller import Door, Webcam
from .serial_link import Board, find_uno_port
from .storage import Store
from .vision import Engine


def main(default=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if default is None:
        parser.add_argument("mode", choices=("dashboard", "api"))
    else:
        parser.set_defaults(mode=default)
    parser.add_argument("--models", type=Path, default=Path("models/buffalo_l"))
    parser.add_argument("--database", type=Path, default=Path("data/face-door.sqlite3"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--port", type=int)
    parser.add_argument("--com-port", help="COM port (e.g. COM3), 'auto' to detect Arduino, or omit for simulation")
    parser.add_argument("--webcam", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"),
                        default="cpu" if getattr(sys, "frozen", False) else "auto")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("Threshold must be greater than 0 and at most 1")
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    for variable, location in (
        ("GRADIO_TEMP_DIR", ".tools/gradio-cache"),
        ("MPLCONFIGDIR", ".tools/matplotlib"),
        ("HF_HOME", ".tools/huggingface"),
    ):
        os.environ.setdefault(variable, str(Path(location).resolve()))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    engine = Engine(args.models, args.device)
    print(f"Face inference: {engine.provider}", flush=True)
    store = Store(args.database)
    if args.mode == "api":
        import uvicorn
        from .api import create_app

        app = create_app(engine, store, args.threshold)
        uvicorn.run(app, host="127.0.0.1", port=args.port or 8000,
                    loop="asyncio", http="h11", ws="none")
    else:
        from .dashboard import run

        com_port = args.com_port
        if com_port and com_port.lower() == "auto":
            try:
                com_port = find_uno_port()
            except ValueError as exc:
                parser.error(str(exc))
            print(f"Arduino COM port: {com_port}", flush=True)
        pin = os.environ.get("FACE_DOOR_ADMIN_PIN")
        if not pin:
            print("Warning: FACE_DOOR_ADMIN_PIN is not set; enrollment and deletion are disabled.", flush=True)
        board = Board(com_port) if com_port else None
        door = Door(engine, store, args.threshold, Webcam(args.webcam), board, pin)
        run(door, args.port or 7860)


if __name__ == "__main__":
    main()
