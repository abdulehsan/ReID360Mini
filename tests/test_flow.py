import secrets
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from fastapi.testclient import TestClient

from face_door import api
from face_door.controller import Door
from face_door.serial_link import Board
from face_door.storage import Store
from face_door.vision import Face


class Camera:
    def __init__(self):
        self.open = False
        self.broken = False

    def read(self):
        if self.broken:
            raise OSError("Camera missing")
        self.open = True
        return self.frame

    def close(self):
        self.open = False


class TestEngine:
    def faces(self, frame):
        identity = int(frame[0, 0, 0])
        if identity == 0:
            return []
        return [Face((15, 15, 90, 90), .99, np.eye(3)[identity % 3])] * (2 if identity == 3 else 1)


class BoardStub:
    def __init__(self):
        self.error = None
        self.commands = []
        self.sample = None

    def poll(self, _now):
        sample, self.sample = self.sample, None
        return sample

    def send(self, _now, output, beep):
        self.commands.append((output, beep))

    def close(self):
        pass


class FaceDoorTests(unittest.TestCase):
    def setUp(self):
        base = Path(".tools/temp")
        base.mkdir(exist_ok=True, parents=True)
        temp = TemporaryDirectory(dir=base)
        self.addCleanup(temp.cleanup)
        self.store = Store(Path(temp.name) / "test.sqlite3")
        self.pin = secrets.token_hex(6)
        self.camera = Camera()
        self.camera.frame = self.frame(1)
        self.now = 0.0
        self.door = Door(TestEngine(), self.store, .5, self.camera, pin=self.pin, clock=lambda: self.now)

    def frame(self, identity, variation=0):
        frame = np.indices((100, 100)).sum(axis=0) % 2 * 255
        frame = np.repeat(frame[:, :, None], 3, axis=2).astype(np.uint8)
        frame[0, 0, 0] = identity
        frame[-1, -1, 0] = variation
        return frame

    def approach(self):
        self.door.simulate(distance=30)
        self.door.step()

    def leave(self):
        self.door.simulate(distance=100)
        self.door.step()

    def test_unknown_enrollment_known_then_leave(self):
        self.door.step()
        self.assertFalse(self.camera.open)
        self.approach()
        self.assertEqual(self.door.output(), ("UNKNOWN PERSON", "", "R"))
        with self.assertRaisesRegex(ValueError, "admin PIN"):
            self.door.begin_enrollment("wrong", "Test", 5)
        self.door.begin_enrollment(self.pin, "Test", 5)
        self.door.capture(self.pin, self.frame(1, 0))
        with self.assertRaisesRegex(ValueError, "new frame"):
            self.door.capture(self.pin, self.frame(1, 0))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.door.capture(self.pin, self.frame(3))
        for variation in range(1, 5):
            result = self.door.capture(self.pin, self.frame(1, variation))
        self.assertIn("ID 1", result)
        self.assertEqual(self.store.people(), [(1, "Test")])
        self.leave()
        self.assertFalse(self.camera.open)
        self.approach()
        self.assertEqual(self.door.output(), ("WELCOME", "Test", "G"))
        with self.assertRaisesRegex(ValueError, "already enrolled"):
            self.store.enroll("Duplicate", [np.eye(3)[1]] * 5, .5)
        self.door.delete(self.pin, 1)
        self.assertEqual(self.store.people(), [])
        self.assertEqual(self.store.report()[2], [])

    def test_distance_and_timeout_boundary(self):
        self.camera.frame = self.frame(0)
        self.door.simulate(distance=60)
        self.door.step()
        self.assertFalse(self.camera.open)
        self.approach()
        self.assertEqual(self.door.state, "LOOK")
        self.now = 5.0
        self.door.step()
        self.assertEqual(self.door.state, "NO_FACE")
        self.assertEqual(self.door.elapsed_ms, 5000)
        self.leave()
        self.assertEqual(self.door.output()[0], "SYSTEM READY")

    def test_missing_camera_and_unplug(self):
        from face_door.serial_link import Reading

        board = BoardStub()
        self.door.board = board
        self.camera.broken = True
        board.sample = Reading(30)
        self.door.step()
        self.assertEqual([beep for _, beep in board.commands], ["S", "N"])
        self.assertEqual(self.door.state, "CAMERA_ERROR")
        board.sample = Reading(None)
        self.door.step()
        self.assertEqual(self.door.state, "SENSOR_ERROR")
        board.error = "Disconnected"
        board.sample = Reading(None)
        self.door.step()
        self.assertEqual(self.door.state, "OFFLINE")
        self.assertFalse(self.camera.open)

    def test_endpoints(self):
        with TestClient(api.create_app(TestEngine(), self.store, .5)) as client:
            self.assertEqual(client.post("/decide", data={"distance": 0}).json()["decision"], "SENSOR_ERROR")
            self.assertEqual(client.post("/decide", data={"distance": 60}).json()["decision"], "READY")
            self.assertEqual(client.post("/decide", data={"distance": 30}).json()["decision"], "LOOK_AT_CAMERA")
            self.assertEqual(client.post("/recognize", files={"image": b"invalid"}).status_code, 422)
            payload = cv2.imencode(".png", self.frame(1))[1].tobytes()
            self.assertEqual(client.post("/recognize", files={"image": payload}).json()["decision"], "UNKNOWN")
            self.store.enroll("Test", [np.eye(3)[1]] * 5, .5)
            result = client.post("/decide", data={"distance": 30}, files={"image": payload}).json()
            self.assertEqual((result["decision"], result["match"]["id"]), ("KNOWN", 1))

    def test_serial_loopback(self):
        import serial

        with serial.serial_for_url("loop://", timeout=0) as wire:
            board = Board("TEST", connect=lambda *args, **kwargs: wire)
            wire.write(b"D 5")
            self.assertIsNone(board.poll(0))
            wire.write(b"9.5\n")
            reading = board.poll(.1)
            self.assertEqual((reading.distance, reading.packet), (59.5, "D 59.5"))
            board.send(.1, ("WELCOME", "Test", "G"), "D")
            self.assertEqual(wire.read(wire.in_waiting), b"S|WELCOME|Test|G|D\n")
            wire.write(b"D ERR\r\n")
            reading = board.poll(.2)
            self.assertEqual((reading.distance, reading.packet), (None, "D ERR"))
            reading = board.poll(2.8)
            self.assertIsNone(reading.packet)
            self.assertEqual(board.error, "Arduino stopped reporting distance")

    def test_ultrasonic_readout(self):
        from face_door.dashboard import sensor_panel

        reading = sensor_panel("COM3", 47.1, None, "D 47.1", .2)
        self.assertIn("47.1 cm", reading)
        self.assertIn("D 47.1", reading)
        self.assertIn("COM3", reading)
        error = sensor_panel("COM3", None, None, "D ERR", .2)
        self.assertIn("No valid distance", error)
        self.assertIn("D ERR", error)
        disconnected = sensor_panel("COM3", None, "Arduino stopped reporting distance", "D ERR", 3)
        self.assertIn("Readings interrupted", disconnected)
        self.assertIn("3 s ago", disconnected)
        self.assertIn("Simulated distance", sensor_panel(None, 100, None, None, 0))
