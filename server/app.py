"""One resident pair of networks with a durable, revisioned image library."""

import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager, contextmanager, suppress
from io import BytesIO
from secrets import compare_digest
from threading import Lock
from time import monotonic
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from .archive import Archive, DEFAULT_ARCHIVE, StaleRevision, png
from .feedback import feedback_points


MAX_UPLOAD = 24 * 1024 * 1024
MAX_PIXELS = 32_000_000


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=0, strict=True)


class Feedback(Edit):
    positive: str = Field(min_length=1, max_length=256 * 1024)
    negative: str = Field(min_length=1, max_length=256 * 1024)


class Complete(Edit):
    threshold: float = Field(default=0.5, ge=0, le=1)


class Sessions:
    def __init__(self, engine, archive, capacity, ttl):
        self.engine = engine
        self.archive = archive
        self.capacity = capacity
        self.ttl = ttl
        self.cache = OrderedDict()
        self.lock = Lock()

    def expire_idle(self):
        cutoff = monotonic() - self.ttl
        with self.lock:
            for key in [k for k, (_, last) in self.cache.items() if last <= cutoff]:
                del self.cache[key]

    def remember(self, key, session):
        self.cache[key] = (session, monotonic())
        self.cache.move_to_end(key)
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

    def model_session(self, key):
        cached = self.cache.get(key)
        session = cached[0] if cached else self.engine.open(self.archive.original(key)[0])
        self.remember(key, session)
        return session

    def create(self, data, mime, name):
        try:
            with Image.open(BytesIO(data)) as image:
                if image.format not in ("PNG", "JPEG") or Image.MIME.get(image.format) != mime:
                    raise HTTPException(415, "Image format does not match Content-Type.")
                if image.width * image.height > MAX_PIXELS:
                    raise HTTPException(413, "Image exceeds the decoded pixel limit.")
                image.verify()
            with self.lock:
                session = self.engine.open(data)
                key = self.archive.add_image(data, mime, session.original_size, name)
                self.remember(key, session)
                return self.archive.metadata(key)
        except Image.DecompressionBombError:
            raise HTTPException(413, "Image exceeds the decoded pixel limit.") from None
        except (OSError, ValueError, SyntaxError) as exc:
            raise HTTPException(422, f"Invalid or unreadable image. {exc}") from exc

    @contextmanager
    def use(self, session_id, revision=None, *, edit=False, predicted=False):
        with self.lock:
            try:
                state = self.archive.metadata(str(session_id))
            except KeyError:
                raise HTTPException(404, "Unknown image.") from None
            if revision is not None and revision != state["revision"]:
                raise HTTPException(409, {"message": "Stale revision.", "revision": state["revision"]})
            if edit and state["status"] == "complete":
                raise HTTPException(409, "This annotation is complete.")
            if predicted and not state["has_mask"]:
                raise HTTPException(409, "Run automatic segmentation first.")
            try:
                yield state
            except StaleRevision as exc:
                raise HTTPException(409, str(exc)) from exc


def create_app(load_engine, *, database=DEFAULT_ARCHIVE, max_sessions=4, max_clicks=32,
               idle_seconds=1800, token=None):
    if min(max_sessions, max_clicks, idle_seconds) <= 0:
        raise ValueError("Session, click and idle limits must be positive.")

    @asynccontextmanager
    async def lifespan(app):
        engine = load_engine()
        archive = Archive(database)
        sessions = Sessions(engine, archive, max_sessions, idle_seconds)
        app.state.sessions = sessions

        async def expire():
            while True:
                await asyncio.sleep(min(30, idle_seconds))
                await run_in_threadpool(sessions.expire_idle)

        reaper = asyncio.create_task(expire())
        try:
            yield
        finally:
            reaper.cancel()
            with suppress(asyncio.CancelledError):
                await reaper
            archive.db.close()
            del app.state.sessions

    def authorize(authorization: str = Header(default="")):
        if token and not compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "Invalid bearer token.", headers={"WWW-Authenticate": "Bearer"})

    app = FastAPI(title="Hard Exudate Inference", lifespan=lifespan, dependencies=[Depends(authorize)])

    def binary(data, mime, state):
        return Response(data, media_type=mime, headers={"X-Revision": str(state["revision"]),
                                                      "Cache-Control": "no-store"})

    @app.get("/health")
    def health():
        return {"status": "ready", "device": str(app.state.sessions.engine.device), "pipeline": "whole-frame-v1",
                "features": ["delete_image"]}

    @app.post("/v1/sessions", status_code=201)
    async def open_image(request: Request, name: str | None = Query(None, max_length=255)):
        mime = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if mime not in {"image/png", "image/jpeg"}:
            raise HTTPException(415, "Send raw image/png or image/jpeg bytes.")
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_UPLOAD:
                raise HTTPException(413, "Image exceeds the upload limit.")
            data.extend(chunk)
        return await run_in_threadpool(app.state.sessions.create, bytes(data), mime, name)

    @app.get("/v1/sessions")
    def library(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
        sessions = app.state.sessions
        with sessions.lock:
            return sessions.archive.list_images(limit, offset)

    @app.get("/v1/sessions/{session_id}")
    def status(session_id: UUID):
        with app.state.sessions.use(session_id) as state:
            return state

    @app.get("/v1/sessions/{session_id}/original")
    def original(session_id: UUID):
        sessions = app.state.sessions
        with sessions.use(session_id) as state:
            data, mime = sessions.archive.original(state["id"])
            return binary(data, mime, state)

    @app.post("/v1/sessions/{session_id}/automatic")
    def automatic(session_id: UUID, edit: Edit):
        sessions = app.state.sessions
        with sessions.use(session_id, edit.revision, edit=True) as state:
            plane = sessions.model_session(state["id"]).automatic()
            sessions.archive.save_prediction(state, plane, [], reset=True)
            return sessions.archive.metadata(state["id"])

    @app.post("/v1/sessions/{session_id}/feedback")
    def feedback(session_id: UUID, edit: Feedback):
        sessions = app.state.sessions
        with sessions.use(session_id, edit.revision, edit=True, predicted=True) as state:
            remaining = max_clicks - state["click_count"]
            if remaining <= 0:
                raise HTTPException(409, f"Click limit is {max_clicks}. Undo or rerun automatic.")
            try:
                points = feedback_points(edit.positive, edit.negative, remaining)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            plane, previous_clicks = sessions.archive.prediction(state["id"], state["prediction_revision"])
            clicks = previous_clicks + points
            result = sessions.model_session(state["id"]).refine(plane, clicks)
            sessions.archive.save_prediction(state, result, clicks)
            return sessions.archive.metadata(state["id"])

    @app.post("/v1/sessions/{session_id}/undo")
    def undo(session_id: UUID, edit: Edit):
        sessions = app.state.sessions
        with sessions.use(session_id, edit.revision, edit=True) as state:
            if not state["click_count"]:
                raise HTTPException(409, "There is no feedback step to undo.")
            sessions.archive.undo(state)
            return sessions.archive.metadata(state["id"])

    @app.get("/v1/sessions/{session_id}/prediction")
    def prediction(session_id: UUID, revision: int | None = Query(None, ge=0),
                   version: int | None = Query(None, ge=1)):
        sessions = app.state.sessions
        with sessions.use(session_id, revision, predicted=True) as state:
            selected = state["prediction_revision"] if version is None else version
            try:
                plane, _ = sessions.archive.prediction(state["id"], selected)
            except KeyError:
                raise HTTPException(404, "Unknown prediction version for this image.") from None
            preview = Image.fromarray(np.rint(plane * 65535).astype(np.uint16))
            response = binary(png(preview), "image/png", state)
            response.headers["X-Prediction-Revision"] = str(selected)
            return response

    @app.get("/v1/sessions/{session_id}/mask")
    def mask(session_id: UUID, revision: int | None = Query(None, ge=0),
             threshold: float = Query(0.5, ge=0, le=1)):
        sessions = app.state.sessions
        with sessions.use(session_id, revision, predicted=True) as state:
            plane, _ = sessions.archive.prediction(state["id"], state["prediction_revision"])
            labels = Image.fromarray((plane > threshold).astype(np.uint8) * 255)
            return binary(png(labels), "image/png", state)

    @app.post("/v1/sessions/{session_id}/complete")
    def complete(session_id: UUID, edit: Complete):
        sessions = app.state.sessions
        with sessions.use(session_id, edit.revision, edit=True, predicted=True) as state:
            sessions.archive.complete(state, edit.threshold)
            return sessions.archive.metadata(state["id"])

    @app.get("/v1/sessions/{session_id}/ground-truth")
    def ground_truth(session_id: UUID):
        sessions = app.state.sessions
        with sessions.use(session_id) as state:
            if state["status"] != "complete":
                raise HTTPException(409, "This annotation has not been completed.")
            return binary(sessions.archive.ground_truth(state["id"]), "image/png", state)

    @app.delete("/v1/sessions/{session_id}/image", status_code=204)
    def delete_image(session_id: UUID, revision: int = Query(..., ge=0)):
        sessions = app.state.sessions
        with sessions.use(session_id, revision) as state:
            sessions.archive.delete_image(state)
            sessions.cache.pop(state["id"], None)
        return Response(status_code=204)

    @app.delete("/v1/sessions/{session_id}", status_code=204)
    def close(session_id: UUID):
        sessions = app.state.sessions
        with sessions.use(session_id) as state:
            sessions.cache.pop(state["id"], None)
        return Response(status_code=204)

    return app
