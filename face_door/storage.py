"""Local biometric enrollment and event storage. Frames are never stored here."""

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import numpy as np


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid face embedding")
    return vector / norm


@dataclass(frozen=True)
class Match:
    id: int
    name: str
    score: float


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS people (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS embeddings (
                    person_id INTEGER PRIMARY KEY REFERENCES people(id) ON DELETE CASCADE,
                    vector BLOB NOT NULL, sample_count INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, time TEXT NOT NULL,
                    decision TEXT NOT NULL, person_id INTEGER, name TEXT,
                    score REAL, distance REAL, elapsed_ms REAL, source TEXT NOT NULL
                );
            """)

    def connect(self):
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @staticmethod
    def best(db, vector):
        rows = db.execute("""
            SELECT p.id, p.name, e.vector FROM people p
            JOIN embeddings e ON e.person_id = p.id
        """)
        candidates = []
        for pid, name, blob in rows:
            template = np.frombuffer(blob, dtype=np.float32)
            if template.shape == vector.shape:
                candidates.append(Match(pid, name, float(np.clip(template @ vector, -1, 1))))
        return max(candidates, key=lambda item: item.score, default=None)

    def match(self, vector):
        with closing(self.connect()) as db:
            return self.best(db, unit(vector))

    def enroll(self, name, samples, threshold):
        name = name.strip()
        if not name or len(name) > 80 or not name.isprintable():
            raise ValueError("Enter a printable name of 1–80 characters")
        if not 5 <= len(samples) <= 10:
            raise ValueError("Enrollment requires 5–10 good frames")
        vectors = np.stack([unit(sample) for sample in samples])
        template = unit(vectors.mean(axis=0))
        if np.min(vectors @ template) < 0.45:
            raise ValueError("The enrollment frames do not appear to show the same person")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for vector in [template, *vectors]:
                existing = self.best(db, vector)
                if existing and existing.score >= threshold:
                    raise ValueError("This face is already enrolled")
            person = db.execute("INSERT INTO people(name) VALUES(?)", (name,))
            db.execute("INSERT INTO embeddings VALUES (?, ?, ?)",
                       (person.lastrowid, template.tobytes(), len(samples)))
            return person.lastrowid

    def delete(self, person_id):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            removed = db.execute("DELETE FROM people WHERE id=?", (person_id,)).rowcount
            if not removed:
                raise ValueError("Person ID does not exist")
            db.execute("UPDATE events SET person_id=NULL, name=NULL, score=NULL WHERE person_id=?",
                       (person_id,))

    def people(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT id, name FROM people ORDER BY id").fetchall()

    def log(self, decision, source, *, match=None, score=None, distance=None, elapsed_ms=None):
        when = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO events(time, decision, person_id, name, score, distance, elapsed_ms, source)"
                       " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (when, decision, match.id if match else None, match.name if match else None,
                        score, distance, elapsed_ms, source))

    def report(self):
        with closing(self.connect()) as db:
            events = db.execute("""
                SELECT time,decision,person_id,name,score,distance,elapsed_ms,source
                FROM events ORDER BY id DESC LIMIT 50
            """).fetchall()
            hourly = db.execute("""
                SELECT strftime('%Y-%m-%d %H:00', time),decision,COUNT(*) FROM events
                WHERE julianday(time) >= julianday('now','-24 hours')
                GROUP BY 1,2 ORDER BY 1,2
            """).fetchall()
            scores = db.execute("""
                SELECT name || ' (#' || person_id || ')', AVG(score) FROM events
                WHERE decision='KNOWN' AND person_id IS NOT NULL GROUP BY person_id,name
            """).fetchall()
        return events, hourly, scores
