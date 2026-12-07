"""Decision rules and event storage for the ReID-Gate prototype."""

import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from enum import StrEnum
from math import isfinite
from pathlib import Path


class Decision(StrEnum):
    AUTHORIZED = "authorized"
    DENIED = "denied"
    ALERT = "alert"
    SENSOR_ONLY = "sensor_only"
    SAFE_STATE = "safe_state"


@dataclass(frozen=True)
class Actuators:
    green_led: bool = False
    red_led: bool = False
    buzzer: bool = False


ACTUATORS = {
    Decision.AUTHORIZED: Actuators(green_led=True),
    Decision.DENIED: Actuators(red_led=True, buzzer=True),
    Decision.ALERT: Actuators(red_led=True, buzzer=True),
    Decision.SENSOR_ONLY: Actuators(buzzer=True),
    Decision.SAFE_STATE: Actuators(red_led=True, buzzer=True),
}

CORRIDOR = 1
ROOM_1 = 2
ROOM_2 = 3
CAMERA_NEIGHBORS = {
    CORRIDOR: {ROOM_1, ROOM_2},
    ROOM_1: {CORRIDOR},
    ROOM_2: {CORRIDOR},
}


@dataclass(frozen=True)
class Settings:
    # Provisional values for the simulator. Calibrate with the real inputs.
    door_threshold_cm: float = 50.0
    match_threshold: float = 0.70
    corridor_window_seconds: float = 20.0
    sensor_min_cm: float = 2.0
    sensor_max_cm: float = 400.0


@dataclass(frozen=True)
class Recognition:
    """A detected person and their best enrollment match, if one exists."""

    person: str | None
    score: float | None


@dataclass(frozen=True)
class Sighting:
    camera: int
    timestamp: float


@dataclass(frozen=True)
class Event:
    timestamp: float
    decision: Decision
    reason: str
    distance_cm: float | None
    person: str | None = None
    score: float | None = None
    last_camera: int | None = None

    @property
    def actuators(self) -> Actuators:
        return ACTUATORS[self.decision]

    def as_dict(self) -> dict:
        return asdict(self) | {"actuators": asdict(self.actuators)}


class Gate:
    def __init__(self, enrolled: set[str], settings: Settings = Settings()):
        self.enrolled = frozenset(enrolled)
        self.settings = settings
        self._sightings: dict[str, Sighting] = {}

    def clear_sightings(self) -> None:
        self._sightings.clear()

    def _matched(self, recognition: Recognition) -> bool:
        return (
            recognition.person in self.enrolled
            and recognition.score is not None
            and isfinite(recognition.score)
            and recognition.score > self.settings.match_threshold
        )

    def record_sighting(
        self, camera: int, timestamp: float, recognition: Recognition
    ) -> None:
        if camera not in CAMERA_NEIGHBORS or not isfinite(timestamp):
            raise ValueError("Sighting requires a known camera and a finite timestamp")
        if recognition.person is None or not self._matched(recognition):
            return
        previous = self._sightings.get(recognition.person)
        if previous is None or timestamp >= previous.timestamp:
            self._sightings[recognition.person] = Sighting(camera, timestamp)

    def decide(
        self,
        timestamp: float,
        distance_cm: float | None,
        recognition: Recognition | None = None,
        *,
        fault: str | None = None,
    ) -> Event | None:
        """Evaluate Room 1. Use the same clock for events and sightings."""
        if not isfinite(timestamp):
            raise ValueError("Door event requires a finite timestamp")
        if distance_cm is not None and not isfinite(distance_cm):
            distance_cm = None
        if fault is not None:
            return Event(timestamp, Decision.SAFE_STATE, fault, distance_cm)
        if distance_cm is None or not (
            self.settings.sensor_min_cm <= distance_cm <= self.settings.sensor_max_cm
        ):
            return Event(timestamp, Decision.SAFE_STATE, "invalid_distance", distance_cm)
        if distance_cm >= self.settings.door_threshold_cm:
            return None
        if recognition is None:
            return Event(timestamp, Decision.SENSOR_ONLY, "no_person_detected", distance_cm)
        score = recognition.score
        if score is not None and not isfinite(score):
            score = None
        if not self._matched(recognition) or recognition.person is None:
            return Event(
                timestamp, Decision.DENIED, "no_confident_enrollment_match",
                distance_cm, score=score,
            )

        sighting = self._sightings.get(recognition.person)
        if sighting is not None and sighting.timestamp > timestamp:
            sighting = None
        if sighting is None:
            decision, reason = Decision.ALERT, "no_prior_sighting"
        elif sighting.camera not in CAMERA_NEIGHBORS[ROOM_1]:
            decision, reason = Decision.ALERT, "invalid_camera_path"
        elif timestamp - sighting.timestamp > self.settings.corridor_window_seconds:
            decision, reason = Decision.ALERT, "corridor_sighting_expired"
        else:
            decision, reason = Decision.AUTHORIZED, "valid_corridor_path"
        return Event(
            timestamp, decision, reason, distance_cm, recognition.person,
            score, sighting.camera if sighting else None,
        )


class EventLog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("""
                    CREATE TABLE IF NOT EXISTS events (
                        id INTEGER PRIMARY KEY,
                        timestamp REAL NOT NULL,
                        person TEXT,
                        score REAL,
                        last_camera INTEGER,
                        distance_cm REAL,
                        decision TEXT NOT NULL,
                        reason TEXT NOT NULL
                    )
            """)

    def record(self, event: Event) -> None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("""
                    INSERT INTO events
                    (timestamp, person, score, last_camera, distance_cm, decision, reason)
                    VALUES
                    (:timestamp, :person, :score, :last_camera, :distance_cm, :decision, :reason)
            """, asdict(event))

    def recent(self, limit: int = 25) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as connection:
            connection.row_factory = sqlite3.Row
            return [
                dict(row) for row in connection.execute(
                    "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
                )
            ]

    def analytics(self) -> tuple[list, list]:
        with closing(sqlite3.connect(self.path)) as connection:
            hourly = connection.execute("""
                SELECT strftime('%Y-%m-%d %H:00', timestamp, 'unixepoch') AS hour,
                       decision, COUNT(*)
                FROM events WHERE timestamp >= strftime('%s', 'now', '-24 hours') + 0
                GROUP BY hour, decision ORDER BY hour
            """).fetchall()
            scores = connection.execute("""
                SELECT person, AVG(score), COUNT(*) FROM events
                WHERE person IS NOT NULL AND score IS NOT NULL
                GROUP BY person ORDER BY person
            """).fetchall()
        return hourly, scores
