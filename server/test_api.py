"""Exercise the persistent API with a deterministic network substitute."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
import sqlite3
import tempfile
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from server.app import create_app
from server.client import center_map, image_bytes


class StubSession:
    original_size = (480, 320)

    def automatic(self):
        return np.full((1024, 1024), 0.125001, np.float32)

    def refine(self, previous, clicks):
        result = previous.copy()
        # This pixel records the exact input prior and the cumulative number of centers.
        result[0, 0] = previous[0, 0] + len(clicks) / 32
        for x, y, positive in clicks:
            result[y, x] = 0.75 if positive else 0
        return result


class StubEngine:
    device = "cpu"

    def open(self, image):
        return StubSession()


class ApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "images.sqlite3"
        self.clients = ExitStack()
        self.addCleanup(self.clients.close)
        self.connect()
        self.data, self.mime = image_bytes(None)
        self.blank = center_map([])

    def connect(self, **kwargs):
        self.app = create_app(StubEngine, database=self.db, max_sessions=1, max_clicks=3, **kwargs)
        self.client = self.clients.enter_context(TestClient(self.app))

    def upload(self):
        response = self.client.post("/v1/sessions?name=test", content=self.data, headers={"Content-Type": self.mime})
        self.assertEqual(response.status_code, 201)
        return "/v1/sessions/" + response.json()["id"]

    def edit(self, path, revision, **fields):
        response = self.client.post(path, json={"revision": revision, **fields})
        response.raise_for_status()
        return response.json()

    def test_resume_feedback_undo_and_complete_across_restarts(self):
        image = self.upload()
        self.assertEqual(self.client.get(image).json()["status"], "unprocessed")
        self.assertEqual(self.client.get(image + "/ground-truth").status_code, 409)
        self.assertEqual(self.client.get(image + "/prediction").status_code, 409)
        self.edit(image + "/automatic", 0)
        self.edit(image + "/feedback", 1, positive=center_map([(17, 20)]), negative=self.blank)
        first = self.client.get(image + "/prediction").content
        self.upload()  # evicts the only hot session
        self.clients.close()
        self.connect()
        self.assertEqual(self.client.get(image + "/original").content, self.data)
        self.assertEqual(self.client.get(image + "/prediction").content, first)
        both = dict(positive=center_map([(19, 25)]), negative=center_map([(90, 2)]))
        self.edit(image + "/feedback", 2, **both)
        second = self.client.get(image + "/prediction").content
        with Image.open(BytesIO(second)) as preview:
            self.assertEqual(preview.mode, "I;16")
            self.assertEqual(preview.getpixel((0, 0)), round((0.125001 + 4/32) * 65535))
            self.assertEqual(preview.getpixel((19, 25)), round(0.75 * 65535))
            self.assertEqual(preview.getpixel((90, 2)), 0)
        self.assertEqual(self.edit(image + "/undo", 3)["click_count"], 1)
        self.assertEqual(self.client.get(image + "/prediction").content, first)
        self.edit(image + "/feedback", 4, **both)
        self.assertEqual(self.client.get(image + "/prediction").content, second)
        archived = self.client.get(image + "/prediction?version=2")
        self.assertEqual(archived.content, first)
        self.assertEqual(archived.headers["X-Prediction-Revision"], "2")
        self.assertEqual(self.client.get(image + "/prediction?version=4").status_code, 404)
        self.assertEqual(self.client.get(image + "/prediction?revision=3").status_code, 409)
        state = self.edit(image + "/complete", 5, threshold=0.1250005)
        self.assertEqual(state["status"], "complete")
        self.clients.close()
        self.connect()
        mask = self.client.get(image + "/mask?threshold=0.1250005").content
        with Image.open(BytesIO(mask)) as label:
            expected = label.resize((480, 320), Image.Resampling.NEAREST)
        ground_truth = self.client.get(image + "/ground-truth").content
        with Image.open(BytesIO(ground_truth)) as saved:
            self.assertEqual(saved.mode, "L")
            self.assertEqual(saved.size, expected.size)
            self.assertEqual(saved.tobytes(), expected.tobytes())
            self.assertEqual(saved.getpixel((250, 250)), 255)
        self.assertEqual(self.client.get(image + "/original").content, self.data)
        for route in ("automatic", "undo", "complete"):
            self.assertEqual(self.client.post(image + "/" + route, json={"revision": 6}).status_code, 409)
        library = self.client.get("/v1/sessions").json()
        self.assertEqual([item["status"] for item in library], ["unprocessed", "complete"])

    def test_concurrent_edits_fail_cleanly_and_images_are_isolated(self):
        first, other = self.upload(), self.upload()
        self.edit(first + "/automatic", 0)
        edit = {"revision": 1, "positive": center_map([(19, 47)]), "negative": self.blank}
        with ThreadPoolExecutor(max_workers=2) as workers:
            attempts = [workers.submit(self.client.post, first + "/feedback", json=edit) for _ in range(2)]
            self.assertEqual(sorted(job.result().status_code for job in attempts), [200, 409])
        self.assertEqual(self.client.get(other).json()["revision"], 0)
        self.assertIsNone(Image.open(BytesIO(self.client.get(first + "/mask?threshold=0.75").content)).getbbox())
        self.assertEqual(self.client.delete(first).status_code, 204)
        self.assertEqual(self.client.get(first).json()["click_count"], 1)
        self.assertEqual(self.edit(first + "/automatic", 2)["click_count"], 0)
        self.assertEqual(self.client.post(first + "/undo", json={"revision": 3}).status_code, 409)

    def test_invalid_feedback_is_atomic(self):
        image = self.upload()
        self.edit(image + "/automatic", 0)
        point = center_map([(10, 10)])
        for pos, neg in [(point, point), (self.blank, self.blank), ("invalid", self.blank),
                         (center_map([(i, 0) for i in range(4)]), self.blank)]:
            response = self.client.post(image + "/feedback", json={"revision": 1, "positive": pos, "negative": neg})
            self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get(image).json()["revision"], 1)
        self.edit(image + "/feedback", 1, positive=center_map([(0, 0), (2, 2), (6, 1)]), negative=self.blank)
        self.assertEqual(self.client.post(image + "/feedback", json={"revision": 2, "positive": point,
                                                                    "negative": self.blank}).status_code, 409)

    def test_failed_snapshot_write_rolls_back_revision_and_prior(self):
        image = self.upload()
        self.edit(image + "/automatic", 0)
        first = self.client.get(image + "/prediction").content
        db = self.app.state.sessions.archive.db
        db.execute("""CREATE TRIGGER simulate_disk_failure BEFORE INSERT ON predictions
                      BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.client.post(image + "/feedback", json={"revision": 1, "positive": center_map([(9, 14)]),
                                                       "negative": self.blank})
        self.assertEqual(self.client.get(image).json()["revision"], 1)
        self.assertEqual(self.client.get(image + "/prediction").content, first)
        db.execute("DROP TRIGGER simulate_disk_failure")
        self.edit(image + "/feedback", 1, positive=center_map([(9, 14)]), negative=self.blank)

    def test_permanent_deletion_removes_only_the_confirmed_revision(self):
        other, image = self.upload(), self.upload()
        self.edit(image + "/automatic", 0)
        self.edit(image + "/feedback", 1, positive=center_map([(12, 80)]), negative=self.blank)
        self.edit(image + "/undo", 2)
        self.edit(image + "/complete", 3)
        self.assertEqual(self.client.delete(image + "/image").status_code, 422)
        self.assertEqual(self.client.delete(image + "/image?revision=3").status_code, 409)
        self.client.get(image + "/ground-truth").raise_for_status()
        self.assertEqual(self.client.delete(image + "/image?revision=4").status_code, 204)
        key = image.split("/")[-1]
        self.assertNotIn(key, self.app.state.sessions.cache)
        db = self.app.state.sessions.archive.db
        self.assertEqual(db.execute("SELECT COUNT(*) FROM predictions WHERE image_id=?", (key,)).fetchone()[0], 0)
        self.clients.close()
        self.connect()
        for suffix in ("", "/original", "/prediction?version=1", "/mask", "/ground-truth"):
            self.assertEqual(self.client.get(image + suffix).status_code, 404)
        self.assertEqual([s["id"] for s in self.client.get("/v1/sessions").json()], [other.split("/")[-1]])
        self.assertEqual(self.client.get(other + "/original").content, self.data)
        self.assertEqual(self.client.delete(other + "/image?revision=0").status_code, 204)

    def test_failed_deletion_preserves_predictions_and_cached_session(self):
        image = self.upload()
        self.edit(image + "/automatic", 0)
        previous = self.client.get(image + "/prediction").content
        db = self.app.state.sessions.archive.db
        db.execute("""CREATE TRIGGER abort_removal BEFORE DELETE ON images
                      BEGIN SELECT RAISE(ABORT, 'simulated failed delete'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.client.delete(image + "/image?revision=1")
        self.assertEqual(self.client.get(image + "/prediction?version=1").content, previous)
        self.assertIn(image.split("/")[-1], self.app.state.sessions.cache)
        self.assertEqual(self.client.get(image).json()["revision"], 1)

    def test_validation_auth_and_idle_eviction(self):
        headers = {"Content-Type": self.mime}
        self.assertEqual(self.client.post("/v1/sessions", json={}).status_code, 415)
        self.assertEqual(self.client.post("/v1/sessions", content=b"bad", headers=headers).status_code, 422)
        with patch("server.app.MAX_UPLOAD", 1):
            self.assertEqual(self.client.post("/v1/sessions", content=self.data, headers=headers).status_code, 413)
        with patch("server.app.MAX_PIXELS", 1):
            self.assertEqual(self.client.post("/v1/sessions", content=self.data, headers=headers).status_code, 413)
        self.clients.close()
        self.connect(token="example", idle_seconds=0.05)
        self.assertEqual(self.client.get("/health").status_code, 401)
        self.client.headers["Authorization"] = "Bearer example"
        image = self.upload()
        deadline = monotonic() + 3
        while self.app.state.sessions.cache and monotonic() < deadline:
            sleep(0.02)
        self.assertFalse(self.app.state.sessions.cache)
        self.assertEqual(self.client.get(image + "/original").content, self.data)


if __name__ == "__main__":
    unittest.main()
