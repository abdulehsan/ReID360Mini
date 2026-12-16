"""The proximity-triggered face-door state machine and operator actions."""

from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
from threading import RLock
from time import perf_counter

import cv2

from .vision import Result, good_sample, recognize


NEAR_CM = 60
LEAVE_CM = 65
LEAVE_SECONDS = 0.45
INVALID_READING_GRACE = 0.8
FACE_SECONDS = 5


def valid_distance(distance):
    return distance is not None and 2 <= distance <= 400


def admin_required(actual, expected):
    if not expected:
        raise ValueError("Admin PIN is not configured. Set FACE_DOOR_ADMIN_PIN before starting.")
    if not compare_digest(actual.encode(), expected.encode()):
        raise ValueError("A valid admin PIN is required")


class Webcam:
    def __init__(self, index):
        self.index = index
        self.device = None

    def read(self):
        if self.device is None:
            self.device = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
            if not self.device.isOpened():
                self.device.release()
                self.device = cv2.VideoCapture(self.index)
        if not self.device.isOpened():
            self.close()
            raise OSError("Webcam is unavailable")
        ok, frame = self.device.read()
        return frame if ok else None

    def close(self):
        if self.device is not None:
            self.device.release()
            self.device = None


@dataclass
class Enrollment:
    name: str
    required: int
    vectors: list
    fingerprints: set


class Door:
    def __init__(self, engine, store, threshold, webcam, board=None, pin=None, clock=perf_counter):
        self.engine, self.store, self.threshold = engine, store, threshold
        self.webcam, self.board, self.pin, self.clock = webcam, board, pin, clock
        self.lock = RLock()
        self.sim_distance = 100.0
        self.sim_frame = None
        self.distance = None
        self.sensor_packet = None
        self.sensor_received_at = None
        self.last_valid_at = None
        self.far_since = None
        self.state = "READY"
        self.started = None
        self.frame = None
        self.faces = ()
        self.face_frame = None
        self.result = None
        self.enrollment = None
        self.elapsed_ms = None
        self.beep = "N"
        self.next_send = 0
        self.last_output = None
        self.next_frame = 0
        self.ready_for_person = True
        self.last_view = self._read_view()

    def _read_view(self):
        return (self.frame, self.state, self.distance, self.output(), self.result, self.elapsed_ms,
                self.board.error if self.board else None,
                len(self.enrollment.vectors) if self.enrollment else 0,
                self.enrollment.required if self.enrollment else 0,
                self.sensor_packet, self.sensor_received_at,
                self.faces if self.face_frame is self.frame else ())

    def view(self):
        if not self.lock.acquire(blocking=False):
            return self.last_view
        try:
            return self._read_view()
        finally:
            self.lock.release()

    def output(self):
        text = {
            "READY": ("SYSTEM READY", "", "-"),
            "LOOK": ("LOOK AT CAMERA", "", "-"),
            "MULTIPLE": ("ONE FACE ONLY", "", "-"),
            "UNKNOWN": ("UNKNOWN PERSON", "", "R"),
            "NO_FACE": ("NO FACE FOUND", "", "R"),
            "CAMERA_ERROR": ("CAMERA MISSING", "", "R"),
            "SENSOR_ERROR": ("SENSOR ERROR", "", "R"),
            "OFFLINE": ("ARDUINO OFFLINE", "", "R"),
        }
        if self.state == "KNOWN":
            return "WELCOME", self.result.match.name, "G"
        return text[self.state]

    def reset(self):
        self.webcam.close()
        self.state = "READY"
        self.faces = ()
        self.face_frame = None
        self.started = self.frame = self.result = self.enrollment = self.elapsed_ms = None

    def finish(self, state, result=None, beep="N"):
        self.state, self.result, self.beep = state, result, beep
        self.elapsed_ms = ((self.clock() - self.started) * 1000 if self.started is not None else None)
        self.store.log(state, "arduino" if self.board else "simulation",
                       match=result.match if result else None, score=result.score if result else None,
                       distance=self.distance, elapsed_ms=self.elapsed_ms)

    def send(self, now):
        if self.board:
            output = self.output()
            if output != self.last_output or self.beep != "N" or now >= self.next_send:
                self.board.send(now, output, self.beep)
                self.last_output, self.next_send = output, now + 0.5
        self.beep = "N"

    def measure(self, now):
        reading = None
        if not self.board:
            self.distance = self.sim_distance
        else:
            reading = self.board.poll(now)
            if self.board.error:
                self.distance = None
                self.last_valid_at = None
            elif reading is not None:
                self.distance = reading.distance
                if reading.packet is not None:
                    self.sensor_packet, self.sensor_received_at = reading.packet, now
                if valid_distance(self.distance):
                    if self.last_valid_at is not None and now - self.last_valid_at >= LEAVE_SECONDS:
                        self.far_since = None
                    self.last_valid_at = now
        if not valid_distance(self.distance):
            self.far_since = None
            if self.last_valid_at is not None and now - self.last_valid_at < INVALID_READING_GRACE:
                return
            fault = "OFFLINE" if self.board and self.board.error else "SENSOR_ERROR"
            if fault != self.state:
                self.reset()
                self.ready_for_person = True
                self.finish(fault)
            return
        if self.distance >= LEAVE_CM:
            if self.board and not self.ready_for_person:
                if reading is None:
                    return
                if self.far_since is None:
                    self.far_since = now
                if now - self.far_since < LEAVE_SECONDS:
                    return
            self.far_since = None
            self.ready_for_person = True
            if self.state != "READY":
                self.reset()
            return
        self.far_since = None
        if self.state in ("OFFLINE", "SENSOR_ERROR"):
            self.reset()
        if self.distance < NEAR_CM and self.state == "READY" and self.ready_for_person:
            self.state, self.started, self.beep = "LOOK", now, "S"
            self.ready_for_person = False
            self.next_frame = now

    def step(self):
        with self.lock:
            try:
                now = self.clock()
                self.measure(now)
                self.send(now)
                # Publish the new LCD state before a cold camera or inference can block.
                self.last_view = self._read_view()
                if self.state not in ("LOOK", "MULTIPLE", "KNOWN", "UNKNOWN", "NO_FACE"):
                    return
                if self.state in ("LOOK", "MULTIPLE") and now - self.started >= FACE_SECONDS:
                    if self.frame is None:
                        self.finish("CAMERA_ERROR")
                        self.webcam.close()
                    else:
                        self.finish("NO_FACE", Result("NO_FACE", 0))
                    self.send(self.clock())
                    return
                if now < self.next_frame:
                    return
                self.next_frame = now + 0.15
                try:
                    frame = (self.sim_frame if not self.board and self.sim_frame is not None
                             else self.webcam.read())
                except (OSError, cv2.error):
                    self.finish("CAMERA_ERROR")
                    self.webcam.close()
                    self.send(self.clock())
                    return
                if frame is not None:
                    self.frame = frame
                if frame is None or self.state not in ("LOOK", "MULTIPLE"):
                    return
                faces = tuple(self.engine.faces(frame))
                self.faces, self.face_frame = faces, frame
                result = recognize(faces, self.store, self.threshold)
                if result.decision in ("KNOWN", "UNKNOWN"):
                    self.finish(result.decision, result, "D" if result.match else "L")
                    self.send(self.clock())
                elif self.clock() - self.started >= FACE_SECONDS:
                    self.finish("NO_FACE", Result("NO_FACE", 0))
                    self.send(self.clock())
                elif result.decision == "NO_FACE":
                    self.state = "LOOK"
                elif result.decision == "MULTIPLE_FACES":
                    self.state = "MULTIPLE"
            finally:
                self.last_view = self._read_view()

    def simulate(self, distance=None, frame=None, *, clear_frame=False):
        with self.lock:
            if self.board:
                raise ValueError("Simulation is available only without an Arduino port")
            if distance is not None:
                if distance < NEAR_CM and not self.ready_for_person:
                    self.reset()
                    self.ready_for_person = True
                self.sim_distance = distance
                if distance >= LEAVE_CM:
                    self.sim_frame = None
            if clear_frame:
                self.sim_frame = None
            elif frame is not None:
                self.sim_frame = frame

    def begin_enrollment(self, pin, name, required):
        with self.lock:
            admin_required(pin, self.pin)
            if self.state != "UNKNOWN":
                raise ValueError("Enrollment is available after an unknown face is seen")
            name = name.strip()
            if not name or not 5 <= required <= 10:
                raise ValueError("Enter a name and select 5–10 frames")
            self.enrollment = Enrollment(name, required, [], set())

    def capture(self, pin, frame=None):
        with self.lock:
            admin_required(pin, self.pin)
            if self.enrollment is None or self.state != "UNKNOWN":
                raise ValueError("Start enrollment first")
            if frame is not None and self.board:
                raise ValueError("Use the live webcam in Arduino mode")
            frame = self.frame if frame is None else frame
            if frame is None:
                raise ValueError("No frame is available")
            item = self.enrollment
            key = sha256(frame.tobytes()).digest()
            if key in item.fingerprints:
                raise ValueError("Use a new frame or turn your face slightly")
            vector = good_sample(frame, self.engine.faces(frame))
            match = self.store.match(vector)
            if match and match.score >= self.threshold:
                self.enrollment = None
                raise ValueError("This face is already enrolled")
            item.fingerprints.add(key)
            item.vectors.append(vector)
            if len(item.vectors) < item.required:
                return f"Captured {len(item.vectors)} of {item.required} frames"
            try:
                pid = self.store.enroll(item.name, item.vectors, self.threshold)
            finally:
                self.enrollment = None
            return f"Enrolled {item.name} as ID {pid}. Step away and approach again to check."

    def delete(self, pin, pid):
        with self.lock:
            admin_required(pin, self.pin)
            self.store.delete(pid)
            if self.result and self.result.match and self.result.match.id == pid:
                self.reset()

    def close(self):
        self.webcam.close()
        if self.board:
            self.board.close()
