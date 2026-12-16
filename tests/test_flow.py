import secrets
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from face_door import api
from face_door.controller import Door
from face_door.serial_link import Board, Reading, find_uno_port, open_uno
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
        self.now = 5.2
        self.camera.frame = self.frame(1)
        self.door.step()
        self.assertIs(self.door.frame, self.camera.frame)
        self.assertEqual(self.door.state, "NO_FACE")
        self.leave()
        self.assertEqual(self.door.output()[0], "SYSTEM READY")

    def test_missing_camera_and_unplug(self):
        board = BoardStub()
        self.door.board = board
        self.camera.broken = True
        board.sample = Reading(30)
        self.door.step()
        self.assertEqual([beep for _, beep in board.commands], ["S", "N"])
        self.assertEqual(self.door.state, "CAMERA_ERROR")
        board.sample = Reading(None)
        self.door.step()
        self.assertEqual(self.door.state, "CAMERA_ERROR")
        self.now = 1
        self.door.step()
        self.assertEqual(self.door.state, "SENSOR_ERROR")
        board.error = "Disconnected"
        board.sample = Reading(None)
        self.door.step()
        self.assertEqual(self.door.state, "OFFLINE")
        self.assertFalse(self.camera.open)

    def test_camera_stays_open_during_bad_echo_and_distance_spike(self):
        board = BoardStub()
        self.door.board = board

        def feed(at, cm):
            self.now = at
            board.sample = Reading(cm, f"D {cm}" if cm is not None else "D ERR")
            self.door.step()

        feed(0, 35)
        self.door.begin_enrollment(self.pin, "Test", 5)
        feed(.1, None)
        self.assertEqual(self.door.sensor_packet, "D ERR")
        self.assertEqual(self.door.state, "UNKNOWN")
        self.assertTrue(self.camera.open)
        feed(.2, 96)
        self.assertTrue(self.camera.open)
        feed(.3, 36)
        self.assertTrue(self.camera.open)
        self.assertIsNotNone(self.door.enrollment)

        feed(.4, 100)
        self.now = 1
        self.door.step()
        self.assertTrue(self.camera.open, "One far measurement must not close the camera")
        for now in (1.1, 1.2, 1.3, 1.4, 1.5):
            feed(now, 100)
            self.assertTrue(self.camera.open)
        feed(1.6, 100)
        self.assertFalse(self.camera.open)
        self.assertEqual(self.door.state, "READY")

        feed(1.7, 40)
        self.assertTrue(self.camera.open)
        feed(2.6, None)
        self.assertFalse(self.camera.open)
        self.assertEqual(self.door.state, "SENSOR_ERROR")
        feed(2.7, 40)
        self.assertTrue(self.camera.open)
        self.assertEqual(self.door.state, "UNKNOWN")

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

    def test_uno_port_opens_with_reset_lines_disabled(self):
        with patch("serial.Serial") as serial_class:
            port = serial_class.return_value

            def check_on_open():
                self.assertIs(port.dtr, False)
                self.assertIs(port.rts, False)
                self.assertEqual(port.port, "COM3")

            port.open.side_effect = check_on_open
            self.assertIs(open_uno("COM3", 115200, timeout=0, write_timeout=.2), port)
            serial_class.assert_called_once_with(baudrate=115200, timeout=0, write_timeout=.2)
            port.open.assert_called_once_with()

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

    def test_valid_face_at_timeout_boundary_and_last_view(self):
        class SlowEngine(TestEngine):
            def __init__(self, test):
                self.test = test

            def faces(self, frame):
                self.test.now = 5.05
                return super().faces(frame)

        door = Door(SlowEngine(self), self.store, .5, self.camera, pin=self.pin, clock=lambda: self.now)
        self.now = 0.0
        door.simulate(distance=30)
        door.step()
        self.assertEqual(door.state, "UNKNOWN")
        self.assertEqual(door.last_view[1], "UNKNOWN")
        self.assertEqual(len(door.last_view[11]), 1)

    def test_resimulate_replaces_photo_and_unset_pin_warns(self):
        self.store.enroll("Alice", [np.eye(3)[1]] * 5, .5)
        self.door.simulate(30, self.frame(1))
        self.door.step()
        self.assertEqual(self.door.state, "KNOWN")
        self.door.simulate(30, self.frame(2))
        self.door.step()
        self.assertEqual(self.door.state, "UNKNOWN")
        self.door.simulate(30, clear_frame=True)
        self.assertIsNone(self.door.sim_frame)

        unlocked_door = Door(TestEngine(), self.store, .5, self.camera, pin=None, clock=lambda: self.now)
        unlocked_door.simulate(30, self.frame(2))
        unlocked_door.step()
        with self.assertRaisesRegex(ValueError, "not configured"):
            unlocked_door.begin_enrollment("1234", "Bob", 5)

    def test_find_uno_port_and_dashboard_helpers(self):
        from types import SimpleNamespace
        from face_door.dashboard import annotate_preview, build, figures, format_events, theme

        uno = SimpleNamespace(device="COM4", vid=0x2341, description="Arduino Uno", manufacturer="Arduino")
        bt = SimpleNamespace(device="COM7", vid=None, description="Standard Serial over Bluetooth", manufacturer="")
        self.assertEqual(find_uno_port([bt, uno]), "COM4")
        self.assertEqual(find_uno_port([bt]), "COM7")
        with self.assertRaisesRegex(ValueError, "No serial COM ports"):
            find_uno_port([])
        with self.assertRaisesRegex(ValueError, "COM4"):
            find_uno_port([uno, SimpleNamespace(device="COM5", vid=0x1A86, description="USB-SERIAL CH340", manufacturer="")])

        src = self.frame(1)
        before = src.copy()
        annotated = annotate_preview(src, "UNKNOWN", None, [Face((10, 10, 80, 80), .99, None)])
        self.assertTrue(np.array_equal(src, before))
        self.assertFalse(np.array_equal(annotated, before))

        rows = format_events([("2026-12-16T14:00:00+00:00", "KNOWN", 1, "Alice", 0.74281, 34.74, 22.4, "simulation")])
        self.assertEqual(rows, [["2026-12-16 14:00:00", "KNOWN", 1, "Alice", "0.743", "34.7", "22", "simulation"]])
        self.assertIsNotNone(build(self.door))
        self.assertIsNotNone(theme())
        self.assertEqual(len(figures([("2026-12-16 14:00", "KNOWN", 2)], [("Alice (#1)", 0.78)]).axes), 2)

    def test_health_reports_provider_and_enrolled_count(self):
        self.store.enroll("Alice", [np.eye(3)[1]] * 5, .5)
        with TestClient(api.create_app(TestEngine(), self.store, .5)) as client:
            health = client.get("/health").json()
            self.assertEqual(health["status"], "ready")
            self.assertEqual(health["enrolled"], 1)
            self.assertIn("provider", health)
