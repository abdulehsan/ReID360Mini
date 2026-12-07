"""Local FastAPI server for the ReID-Gate prototype."""

import argparse
from contextlib import asynccontextmanager
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from threading import Event as StopEvent, Thread
from time import time
from typing import Literal

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from reid_gate.demo import SCENARIOS
from reid_gate.monitor import Monitor
from reid_gate.rules import EventLog, Gate, Recognition, Settings
from reid_gate.vision import Vision


class DecisionRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    distance_cm: float | None
    detected: bool = True
    person: str | None = None
    score: float | None = Field(default=None, ge=-1, le=1)
    last_camera: Literal[1, 2, 3] | None = None
    seconds_since_last_seen: float | None = Field(default=None, ge=0)
    fault: str | None = None

    @model_validator(mode="after")
    def check_sighting(self):
        if (self.last_camera is None) != (self.seconds_since_last_seen is None):
            raise ValueError("Provide both last_camera and seconds_since_last_seen")
        return self


def create_app(monitor: Monitor, live: tuple | None = None, dashboard: bool = False) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        stop = StopEvent()
        worker = None
        if live is not None:
            monitor.mode = "live"
            worker = Thread(target=monitor.run_live, args=(*live, stop), daemon=True)
            worker.start()
        try:
            yield
        finally:
            stop.set()
            if worker:
                worker.join(timeout=5)

    app = FastAPI(title="ReID-Gate", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def index():
        return RedirectResponse("/dashboard/" if dashboard else "/docs")

    @app.get("/status")
    def status():
        return monitor.snapshot()[0]

    @app.get("/events")
    def events():
        return monitor.log.recent()

    @app.post("/simulate/{scenario}")
    def simulate(scenario: str):
        if live is not None:
            raise HTTPException(409, "Simulation is disabled in live mode")
        if scenario not in SCENARIOS:
            raise HTTPException(404, "Unknown simulation scenario")
        return monitor.simulate(scenario).as_dict()

    @app.post("/decide")
    def decide(request: DecisionRequest):
        gate = Gate(set(monitor.gate.enrolled), monitor.gate.settings)
        now = time()
        recognition = Recognition(request.person, request.score) if request.detected else None
        if recognition and request.last_camera and request.seconds_since_last_seen is not None:
            gate.record_sighting(request.last_camera, now - request.seconds_since_last_seen, recognition)
        event = gate.decide(now, request.distance_cm, recognition, fault=request.fault)
        return event.as_dict() if event else {"decision": "idle"}

    @app.post("/reid")
    def reid(image: UploadFile = File(...)):
        if monitor.vision is None:
            raise HTTPException(503, "Start with --vision and supply the ONNX model files")
        content = image.file.read(8 * 1024 * 1024 + 1)
        if len(content) > 8 * 1024 * 1024:
            raise HTTPException(413, "Image exceeds 8 MiB")
        if not content:
            raise HTTPException(422, "Image is empty")
        try:
            frame = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            frame = None
        if frame is None:
            raise HTTPException(422, "Could not decode the uploaded image")
        people = monitor.analyze(frame)
        matches = []
        for detection in people:
            match = asdict(detection.recognition)
            if match["score"] is None or match["score"] <= monitor.gate.settings.match_threshold:
                match["person"] = None
            matches.append(match | {"box": detection.box, "confidence": detection.confidence})
        return {"people": matches}

    if dashboard:
        import gradio as gr
        from reid_gate.dashboard import build_dashboard

        app = gr.mount_gradio_app(app, build_dashboard(monitor, live is None), path="/dashboard")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", type=Path, default=Path("data/events.sqlite3"))
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--vision", action="store_true", help="Load vision models for /reid")
    parser.add_argument("--serial-port", help="Enable live monitoring on this serial port")
    parser.add_argument("--webcam", type=int, default=0)
    parser.add_argument("--corridor", type=Path)
    parser.add_argument("--room2", type=Path)
    defaults = Settings()
    parser.add_argument("--door-threshold", type=float, default=defaults.door_threshold_cm)
    parser.add_argument("--match-threshold", type=float, default=defaults.match_threshold)
    parser.add_argument("--corridor-window", type=float, default=defaults.corridor_window_seconds)
    parser.add_argument("--detector", type=Path, default=Path("models/yolov8n.onnx"))
    parser.add_argument("--encoder", type=Path, default=Path("models/osnet.onnx"))
    parser.add_argument("--gallery", type=Path, default=Path("models/gallery.npz"))
    args = parser.parse_args()
    if args.dashboard and find_spec("gradio") is None:
        parser.error("Run with uv run --extra dashboard to enable --dashboard")
    if args.serial_port and find_spec("serial") is None:
        parser.error("Run with uv run --extra hardware to enable --serial-port")
    if not defaults.sensor_min_cm < args.door_threshold <= defaults.sensor_max_cm - 5:
        parser.error("--door-threshold must be above the minimum and leave 5 cm for rearming")
    if not -1 <= args.match_threshold < 1 or not 0 <= args.corridor_window < float("inf"):
        parser.error("Provide a match threshold from -1 to below 1 and a finite nonnegative corridor window")
    settings = Settings(args.door_threshold, args.match_threshold, args.corridor_window)
    live = None
    vision = None
    if args.serial_port:
        if args.corridor is None or args.room2 is None:
            parser.error("--serial-port requires --corridor and --room2")
        live = (args.serial_port, args.webcam, args.corridor, args.room2)
        if args.db == Path("data/events.sqlite3"):
            args.db = Path("data/live.sqlite3")
    if args.vision or live:
        try:
            gallery = args.gallery if live or args.gallery.exists() else None
            vision = Vision(args.detector, args.encoder, gallery)
        except ModuleNotFoundError as exc:
            parser.exit(1, f"Could not load {exc.name}. Run with uv run --extra vision.\n")
        except Exception as exc:
            parser.exit(1, f"Could not load the vision pipeline: {exc}\n")
    app = create_app(Monitor(EventLog(args.db), vision, settings), live, args.dashboard)
    uvicorn.run(app, host="127.0.0.1", port=args.port, loop="asyncio", http="h11",
                ws="none", lifespan="on")


if __name__ == "__main__":
    main()
