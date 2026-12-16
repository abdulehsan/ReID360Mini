"""Local stateless face-recognition API. Requests do not operate Arduino outputs."""

from dataclasses import asdict

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .controller import NEAR_CM, valid_distance
from .vision import recognize


MAX_UPLOAD = 8 * 1024 * 1024


def decode(image):
    content = image.file.read(MAX_UPLOAD + 1)
    if len(content) > MAX_UPLOAD:
        raise HTTPException(413, "Image must be at most 8 MiB")
    try:
        frame = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        frame = None
    if frame is None or frame.shape[0] * frame.shape[1] > 16_000_000:
        raise HTTPException(422, "Supply a readable image up to 16 megapixels")
    return frame


def create_app(engine, store, threshold):
    app = FastAPI(title="Face Door API", version="0.1.0")

    @app.get("/health")
    def health():
        return {
            "status": "ready",
            "model": "buffalo_l",
            "threshold": threshold,
            "provider": getattr(engine, "provider", "unknown"),
            "enrolled": len(store.people()),
        }

    def check(image, distance=None):
        result = recognize(engine.faces(decode(image)), store, threshold)
        store.log(result.decision, "api", match=result.match, score=result.score, distance=distance)
        return asdict(result)

    @app.post("/recognize")
    def recognition(image: UploadFile = File(...)):
        return check(image)

    @app.post("/decide")
    def decision(distance: float = Form(...), image: UploadFile | None = File(None)):
        if not valid_distance(distance):
            return {"decision": "SENSOR_ERROR"}
        if distance >= NEAR_CM:
            return {"decision": "READY"}
        if image is None:
            return {"decision": "LOOK_AT_CAMERA"}
        return check(image, distance)

    return app
