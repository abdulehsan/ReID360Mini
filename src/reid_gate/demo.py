"""Run scripted ReID-Gate scenarios without cameras or an Arduino."""

import argparse
import json
from pathlib import Path
from time import time

from reid_gate.rules import CORRIDOR, ROOM_2, Decision, EventLog, Gate, Recognition

DEMO_MATCH = Recognition("alice", 0.91)
SCENARIOS = {
    "Valid corridor entry": ([(CORRIDOR, 5)], 32, DEMO_MATCH, None, Decision.AUTHORIZED),
    "Unknown entrant": ([], 32, Recognition(None, 0.33), None, Decision.DENIED),
    "Arrival from Room 2": ([(CORRIDOR, 8), (ROOM_2, 3)], 32, DEMO_MATCH, None, Decision.ALERT),
    "Expired corridor sighting": ([(CORRIDOR, 21)], 32, DEMO_MATCH, None, Decision.ALERT),
    "Empty room frame": ([], 32, None, None, Decision.SENSOR_ONLY),
    "Arduino disconnected": ([], None, None, "arduino_disconnected", Decision.SAFE_STATE),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="Append the simulated events to a SQLite file")
    args = parser.parse_args()
    log = EventLog(args.db) if args.db else None

    now = time()
    for scenario, (sightings, distance, recognition, fault, expected) in SCENARIOS.items():
        gate = Gate({"alice", "bob", "carol"})
        for camera, seconds_ago in sightings:
            gate.record_sighting(camera, now - seconds_ago, DEMO_MATCH)
        event = gate.decide(now, distance, recognition, fault=fault)
        if event is None or event.decision != expected:
            raise RuntimeError(f"{scenario}: expected {expected}, got {event}")
        if log:
            log.record(event)
        print(json.dumps({"scenario": scenario} | event.as_dict()))


if __name__ == "__main__":
    main()
