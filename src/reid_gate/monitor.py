"""Shared monitoring state and live or simulated input handling."""

import logging
from math import isfinite
from pathlib import Path
from threading import Event as StopEvent, Lock
from time import monotonic, time

import cv2
import numpy as np

from reid_gate.demo import DEMO_MATCH, SCENARIOS
from reid_gate.hardware import read_distance, send_actuators
from reid_gate.rules import (
    ACTUATORS, CORRIDOR, ROOM_1, ROOM_2, Actuators, Decision, Event, EventLog, Gate, Settings,
)
from reid_gate.vision import Person, Vision, annotate


class Monitor:
    def __init__(self, log: EventLog, vision: Vision | None = None, settings: Settings = Settings()):
        self.log = log
        self.vision = vision
        self.gate = Gate(set(vision.names) if vision else {"alice", "bob", "carol"}, settings)
        self.state_lock = Lock()
        self.vision_lock = Lock()
        self.frames: dict[int, np.ndarray] = {}
        self.latest: Event | None = None
        self.distance: float | None = None
        self.status = "Waiting for input"
        self.mode = "simulation"
        self.outputs = Actuators()

    def analyze(self, frame: np.ndarray) -> list[Person]:
        if self.vision is None:
            raise RuntimeError("Vision models are not loaded")
        with self.vision_lock:
            return self.vision.people(frame)

    def save(self, event: Event) -> None:
        self.log.record(event)
        with self.state_lock:
            self.latest = event

    def snapshot(self) -> tuple[dict, dict]:
        with self.state_lock:
            data = {
                "mode": self.mode,
                "status": self.status,
                "distance_cm": self.distance,
                "actuators": {
                    "green_led": self.outputs.green_led,
                    "red_led": self.outputs.red_led,
                    "buzzer": self.outputs.buzzer,
                },
                "event": self.latest.as_dict() if self.latest else None,
            }
            return data, self.frames.copy()

    def simulate(self, scenario: str) -> Event:
        sightings, distance, recognition, fault, _ = SCENARIOS[scenario]
        gate = Gate({"alice", "bob", "carol"})
        now = time()
        frames = {}
        for camera, label in ((CORRIDOR, "Corridor"), (ROOM_1, "Room 1"), (ROOM_2, "Room 2")):
            frame = np.full((270, 480, 3), (42, 34, 25), dtype=np.uint8)
            cv2.putText(frame, f"{label} / Simulation", (18, 34), cv2.FONT_HERSHEY_SIMPLEX,
                        0.68, (237, 229, 216), 1, cv2.LINE_AA)
            match = recognition if camera == ROOM_1 else None
            for sighting_camera, age in sightings:
                if camera == sighting_camera:
                    match = DEMO_MATCH
                    gate.record_sighting(camera, now - age, match)
            people = [Person((185, 66, 290, 244), 1.0, match)] if match else []
            frames[camera] = annotate(frame, people, gate.settings.match_threshold)
        event = gate.decide(now, distance, recognition, fault=fault)
        assert event is not None
        self.log.record(event)
        with self.state_lock:
            self.status = scenario
            self.distance = distance
            self.latest = event
            self.frames = frames
            self.outputs = event.actuators
        return event

    def run_live(self, serial_port: str, webcam: int, corridor: Path, room2: Path,
                 stop: StopEvent) -> None:
        import serial

        last_fault = None

        def safe(reason: str, distance: float | None = None) -> Actuators:
            nonlocal last_fault
            if reason != last_fault:
                event = self.gate.decide(time(), distance, fault=reason)
                assert event is not None
                self.save(event)
                last_fault = reason
            with self.state_lock:
                self.status = reason.replace("_", " ")
                self.distance = distance
                self.outputs = ACTUATORS[Decision.SAFE_STATE]
            return ACTUATORS[Decision.SAFE_STATE]

        while not stop.is_set():
            captures = {}
            try:
                with serial.Serial(serial_port, 115200, timeout=0.12, write_timeout=0.3) as port:
                    for camera, source in ((CORRIDOR, str(corridor)), (ROOM_1, webcam),
                                           (ROOM_2, str(room2))):
                        captures[camera] = cv2.VideoCapture(source)
                    started = monotonic()
                    last_reading = started
                    next_replay = started
                    next_send = started
                    keep_overlay_until = started
                    triggered = False
                    near_samples = 0
                    replay_fault = None
                    outputs = ACTUATORS[Decision.SAFE_STATE]
                    while not stop.is_set():
                        distance = read_distance(port)
                        now = monotonic()
                        if distance is not None:
                            last_reading = now
                        camera_fault = next(
                            (f"camera_{key}_unavailable" for key, cap in captures.items()
                             if not cap.isOpened()), None
                        )
                        ok, room_frame = captures[ROOM_1].read() if not camera_fault else (False, None)
                        if not ok and not camera_fault:
                            camera_fault = "camera_2_read_failed"
                        if ok and now >= keep_overlay_until:
                            with self.state_lock:
                                self.frames[ROOM_1] = room_frame
                        if not camera_fault and now >= next_replay:
                            next_replay = now + 0.75
                            replay_fault = None
                            for key in (CORRIDOR, ROOM_2):
                                cap = captures[key]
                                cap.set(cv2.CAP_PROP_POS_MSEC, (now - started) * 1000)
                                valid, frame = cap.read()
                                if not valid:
                                    replay_fault = f"camera_{key}_replay_ended_or_unreadable"
                                    with self.state_lock:
                                        self.frames.pop(key, None)
                                    break
                                people = self.analyze(frame)
                                sampled_at = time() - (monotonic() - now)
                                for person in people:
                                    self.gate.record_sighting(key, sampled_at, person.recognition)
                                with self.state_lock:
                                    self.frames[key] = annotate(
                                        frame, people, self.gate.settings.match_threshold
                                    )
                        settings = self.gate.settings
                        fault = camera_fault or replay_fault
                        if now - last_reading > 1:
                            fault = "sensor_timeout"
                        elif distance is not None and not (
                            isfinite(distance) and settings.sensor_min_cm <= distance <= settings.sensor_max_cm
                        ):
                            fault = "invalid_sensor_reading"

                        if fault:
                            outputs = safe(fault, distance if distance is not None and isfinite(distance) else None)
                            triggered = False
                            near_samples = 0
                            self.gate.clear_sightings()
                        elif distance is not None:
                            if last_fault:
                                last_fault = None
                                outputs = Actuators()
                            with self.state_lock:
                                self.status = "Monitoring"
                                self.distance = distance
                            near_samples = near_samples + 1 if distance < settings.door_threshold_cm else 0
                            if not triggered and near_samples >= 2:
                                timestamp = time()
                                people = self.analyze(room_frame)
                                match = people[0].recognition if len(people) == 1 else None
                                if len(people) > 1:
                                    event = Event(timestamp, Decision.ALERT, "multiple_people", distance)
                                else:
                                    event = self.gate.decide(timestamp, distance, match)
                                assert event is not None
                                outputs = event.actuators
                                send_actuators(port, outputs)
                                self.save(event)
                                if match is not None:
                                    self.gate.record_sighting(ROOM_1, timestamp, match)
                                with self.state_lock:
                                    self.frames[ROOM_1] = annotate(room_frame, people, settings.match_threshold)
                                keep_overlay_until = monotonic() + 1.5
                                triggered = True
                            elif triggered and distance >= settings.door_threshold_cm + 5:
                                triggered = False
                                outputs = Actuators()
                        if now >= next_send:
                            send_actuators(port, outputs)
                            next_send = monotonic() + 0.35
                        with self.state_lock:
                            self.outputs = outputs
            except (serial.SerialException, OSError):
                safe("arduino_disconnected")
            except Exception:
                logging.exception("Live monitoring failed")
                safe("monitoring_failure")
            finally:
                self.gate.clear_sightings()
                with self.state_lock:
                    self.frames.clear()
                for cap in captures.values():
                    cap.release()
            stop.wait(1)
