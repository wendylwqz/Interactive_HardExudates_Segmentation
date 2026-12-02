"""Durable originals, prediction branches, and accepted annotations for one Mac."""

from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

import numpy as np
from PIL import Image


SIZE = (1024, 1024)
DEFAULT_ARCHIVE = Path.home() / "Library/Application Support/HardExudates/annotations.sqlite3"


def png(image):
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class StaleRevision(Exception):
    pass


class Archive:
    def __init__(self, path):
        path = Path(path).expanduser()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS images (
                id TEXT PRIMARY KEY, name TEXT, mime TEXT NOT NULL, original BLOB NOT NULL,
                width INTEGER NOT NULL, height INTEGER NOT NULL, revision INTEGER NOT NULL DEFAULT 0,
                head INTEGER, threshold REAL, ground_truth BLOB
            );
            CREATE TABLE IF NOT EXISTS predictions (
                image_id TEXT NOT NULL REFERENCES images(id), version INTEGER NOT NULL, parent INTEGER,
                clicks TEXT NOT NULL, probability BLOB NOT NULL, PRIMARY KEY (image_id, version)
            );
        """)

    def add_image(self, original, mime, size, name):
        key = str(uuid4())
        with self.db:
            self.db.execute("INSERT INTO images(id,name,mime,original,width,height) VALUES (?,?,?,?,?,?)",
                            (key, name, mime, original, *size))
        return key

    def metadata(self, key):
        row = self.db.execute("""
            SELECT i.id, name, mime, width, height, revision, head, threshold, p.clicks
            FROM images i LEFT JOIN predictions p ON p.image_id=i.id AND p.version=i.head
            WHERE i.id=?
        """, (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        clicks = json.loads(row["clicks"]) if row["clicks"] else []
        head = row["head"]
        status = "unprocessed" if head is None else "in_progress"
        if row["threshold"] is not None:
            status = "complete"
        return {"id": key, "name": row["name"], "revision": row["revision"], "status": status,
                "original_size": {"width": row["width"], "height": row["height"]},
                "working_size": {"width": SIZE[0], "height": SIZE[1]}, "has_mask": head is not None,
                "click_count": len(clicks), "prediction_revision": head,
                "clicks": [{"x": x, "y": y, "positive": sign} for x, y, sign in clicks],
                "prediction_source": ("ritm" if clicks else "vgg") if head is not None else None,
                "accepted_threshold": row["threshold"]}

    def list_images(self, limit, offset):
        keys = self.db.execute("SELECT id FROM images ORDER BY rowid DESC LIMIT ? OFFSET ?", (limit, offset))
        with closing(keys):
            return [self.metadata(row["id"]) for row in keys]

    def original(self, key):
        row = self.db.execute("SELECT original, mime FROM images WHERE id=?", (key,)).fetchone()
        return row["original"], row["mime"]

    def prediction(self, key, version):
        row = self.db.execute("SELECT probability, clicks FROM predictions WHERE image_id=? AND version=?",
                              (key, version)).fetchone()
        if row is None:
            raise KeyError(version)
        plane = np.frombuffer(row["probability"], dtype="<f4").reshape(SIZE)
        return plane, json.loads(row["clicks"])

    def save_prediction(self, state, plane, clicks, *, reset=False):
        if plane.shape != SIZE or not np.isfinite(plane).all() or plane.min() < 0 or plane.max() > 1:
            raise RuntimeError("Model returned invalid probabilities.")
        key, version = state["id"], state["revision"] + 1
        parent = None if reset else state["prediction_revision"]
        with self.db:
            self._advance(state, version)
            self.db.execute("INSERT INTO predictions(image_id,version,parent,clicks,probability) VALUES (?,?,?,?,?)",
                            (key, version, parent, json.dumps(clicks), plane.astype("<f4", copy=False).tobytes()))

    def _advance(self, state, head):
        changed = self.db.execute("UPDATE images SET head=?,revision=revision+1 WHERE id=? AND revision=?",
                                  (head, state["id"], state["revision"]))
        if changed.rowcount != 1:
            raise StaleRevision("Revision changed. Refresh the image and retry.")

    def undo(self, state):
        parent = self.db.execute("SELECT parent FROM predictions WHERE image_id=? AND version=?",
                                 (state["id"], state["prediction_revision"])).fetchone()["parent"]
        with self.db:
            self._advance(state, parent)

    def complete(self, state, threshold):
        plane, _ = self.prediction(state["id"], state["prediction_revision"])
        size = state["original_size"]
        labels = Image.fromarray((plane > threshold).astype(np.uint8) * 255)
        ground_truth = png(labels.resize((size["width"], size["height"]), Image.Resampling.NEAREST))
        with self.db:
            self._advance(state, state["prediction_revision"])
            self.db.execute("UPDATE images SET ground_truth=?, threshold=? WHERE id=?",
                            (ground_truth, threshold, state["id"]))

    def delete_image(self, state):
        # Older archives have a foreign key without ON DELETE CASCADE.
        key = state["id"]
        with self.db:
            self.db.execute("DELETE FROM predictions WHERE image_id=?", (key,))
            deleted = self.db.execute("DELETE FROM images WHERE id=? AND revision=?",
                                      (key, state["revision"]))
            if deleted.rowcount != 1:
                raise StaleRevision("Revision changed. Refresh the image and retry.")

    def ground_truth(self, key):
        return self.db.execute("SELECT ground_truth FROM images WHERE id=?", (key,)).fetchone()[0]
