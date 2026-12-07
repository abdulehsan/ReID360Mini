import unittest
from io import BytesIO
from math import isnan
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from reid_gate.demo import SCENARIOS
from reid_gate.hardware import read_distance, send_actuators
from reid_gate.monitor import Monitor
from reid_gate.rules import CORRIDOR, ROOM_2, Actuators, Decision, EventLog, Gate, Recognition
from reid_gate.server import create_app
from reid_gate.vision import Vision


class GateTests(unittest.TestCase):
    def test_thresholds_and_out_of_order_sighting(self):
        gate = Gate({"alice"})
        alice = Recognition("alice", 0.91)
        gate.record_sighting(CORRIDOR, 80, alice)
        gate.record_sighting(ROOM_2, 79, alice)
        self.assertEqual(gate.decide(100, 49, alice).decision, Decision.AUTHORIZED)
        self.assertEqual(gate.decide(100.001, 49, alice).decision, Decision.ALERT)
        self.assertEqual(gate.decide(100, 49, Recognition("alice", 0.70)).decision, Decision.DENIED)
        self.assertIsNone(gate.decide(100, 50, alice))
        self.assertEqual(gate.decide(100, float("nan"), alice).decision, Decision.SAFE_STATE)

    def test_serial_messages(self):
        port = BytesIO(b"DIST,29.5\r\nDIST,nan\n")
        self.assertEqual(read_distance(port), 29.5)
        self.assertTrue(isnan(read_distance(port)))
        self.assertIsNone(read_distance(port))
        output = BytesIO()
        send_actuators(output, Actuators(red_led=True, buzzer=True))
        self.assertEqual(output.getvalue(), b"SET,0,1,1\n")

    def test_simulated_api_and_event_log(self):
        with TemporaryDirectory() as folder:
            monitor = Monitor(EventLog(Path(folder) / "events.sqlite3"))
            with TestClient(create_app(monitor)) as client:
                for scenario, (_, _, _, _, expected) in SCENARIOS.items():
                    with self.subTest(scenario=scenario):
                        response = client.post(f"/simulate/{scenario}")
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.json()["decision"], expected)
                self.assertEqual(len(client.get("/events").json()), len(SCENARIOS))
                self.assertTrue(client.get("/status").json()["actuators"]["buzzer"])
                payload = {
                    "person": "alice", "score": 0.91, "distance_cm": 32,
                    "last_camera": 1, "seconds_since_last_seen": 5,
                }
                self.assertEqual(client.post("/decide", json=payload).json()["decision"], "authorized")
                self.assertEqual(client.post("/decide", json={"distance_cm": 32, "last_camera": 2}).status_code, 422)
                self.assertEqual(client.post("/reid", files={"image": ("frame.jpg", b"x")}).status_code, 503)

    def test_yolo_export_layouts(self):
        detector = Vision.__new__(Vision)
        detector.detector_input = SimpleNamespace(name="image", shape=[1, 3, 100, 100])
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        raw = np.zeros((1, 84, 2), dtype=np.float32)
        raw[0, :5, 0] = [30, 35, 20, 30, 0.9]
        compact = np.array([[[20, 20, 40, 50, 0.9, 0], [0, 0, 90, 90, 0.99, 2]]])
        for layout in (raw, compact):
            detector.detector = SimpleNamespace(run=lambda *_: [layout])
            boxes = detector.boxes(frame)
            self.assertEqual(len(boxes), 1)
            self.assertEqual(boxes[0][0], (20, 20, 40, 50))


if __name__ == "__main__":
    unittest.main()
