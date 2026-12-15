"""Optional HTTP interface for a single resident Overtone model."""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, Literal

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .api_audio import FRAME_BYTES, WAV_HEADER_BYTES, InvalidAudio, iter_pcm, wav_header
from .inference import DEFAULT_REPO, VARIANTS, Overtone
from .spectral import SAMPLE_RATE

_LOG = logging.getLogger(__name__)
_MAX_PENDING = 8
_MAX_SECONDS = 3600
_MAX_RESULTS = 8
_RESULT_TTL = 3600
_BINARY = {"type": "string", "format": "binary"}
_FORM = {"type": "object", "required": ["file"], "properties": {"file": _BINARY}}
_UPLOAD = {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": _FORM}}}}
_WAV = {200: {"content": {"audio/wav": {"schema": _BINARY}}}}
_State = Literal["queued", "running", "completed", "failed"]


async def _upload(request: Request, limit: int) -> BinaryIO:
    """Parse only after admission. The worker takes ownership of the spooled file."""
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "multipart/form-data":
        raise HTTPException(415, "Use multipart/form-data with a file field.")

    # Bound chunked uploads too, including a small allowance for multipart headers.
    budget = limit + 64 * 1024
    too_large = HTTPException(413, "Upload exceeds the configured size limit.")
    try:
        length = int(request.headers.get("content-length", 0))
    except ValueError as exc:
        raise HTTPException(400, "Invalid Content-Length.") from exc
    if length > budget:
        raise too_large

    async def chunks():
        nonlocal budget
        async for chunk in request.stream():
            budget -= len(chunk)
            if budget < 0:
                raise MultiPartException("Upload too large")
            yield chunk

    try:
        form = await MultiPartParser(request.headers, chunks(), max_files=1, max_fields=0).parse()
    except (MultiPartException, MultipartParseError) as exc:
        if budget < 0:
            raise too_large from exc
        raise HTTPException(400, "Invalid multipart upload.") from exc
    upload = form.get("file")
    if not isinstance(upload, UploadFile) or not upload.size:
        await form.close()
        raise HTTPException(422, "Supply one nonempty audio file in the file field.")
    if upload.size > limit:
        await form.close()
        raise too_large
    return upload.file


@dataclass
class JobStatus:
    """Progress is a fraction of the estimated duration, or null if unknown."""

    id: str
    status: _State
    progress: float | None
    processed_seconds: float
    duration_seconds: float | None
    result_url: str | None
    error: str | None


@dataclass(eq=False)
class _Job:
    path: Path
    status: _State = "queued"
    frames: int = 0
    duration: float | None = None
    error: tuple[int, str] | None = None
    expiry: asyncio.TimerHandle | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    changed: asyncio.Event = field(default_factory=asyncio.Event)

    def info(self) -> JobStatus:
        seconds = self.frames / SAMPLE_RATE
        job_id = self.path.stem
        done = self.status == "completed"
        progress = min(seconds / self.duration, 1.0) if self.duration else None
        return JobStatus(
            id=job_id,
            status=self.status,
            progress=1.0 if done else progress,
            processed_seconds=seconds,
            duration_seconds=seconds if done else self.duration,
            result_url=f"/v1/jobs/{job_id}/result" if done else None,
            error=self.error[1] if self.error else None,
        )

    def update(self, frames: int, duration: float | None) -> None:
        self.status = "running"
        self.frames, self.duration = frames, duration
        self.changed.set()

    def render(self, model: Overtone, source: BinaryIO, loop: asyncio.AbstractEventLoop) -> None:
        with source:
            if self.cancelled.is_set():
                return
            loop.call_soon_threadsafe(self.update, 0, None)
            with self.path.open("wb") as out:
                out.write(wav_header())
                frames = 0
                for pcm, duration in iter_pcm(model, source, max_seconds=_MAX_SECONDS):
                    if self.cancelled.is_set():
                        return
                    out.write(pcm)
                    out.flush()
                    frames += len(pcm) // FRAME_BYTES
                    loop.call_soon_threadsafe(self.update, frames, duration)
                out.seek(0)
                out.write(wav_header(frames))

    async def wait(self, request: Request, *, first_block: bool = False) -> None:
        while self.status in ("queued", "running") and not (first_block and self.frames):
            self.changed.clear()
            # Uvicorn may keep the request task alive after the client leaves.
            if await request.is_disconnected():
                raise HTTPException(499, "Client closed the request.")
            try:
                await asyncio.wait_for(self.changed.wait(), timeout=1)
            except asyncio.TimeoutError:
                continue
        if self.error:
            raise HTTPException(*self.error)

    async def stream(self):
        # Tail the flushed PCM so a slow client cannot hold up the MLX worker.
        with self.path.open("rb") as audio:
            audio.seek(WAV_HEADER_BYTES)
            yield wav_header()
            sent = 0
            while True:
                available = self.frames * FRAME_BYTES - sent
                if self.error:
                    raise RuntimeError("Audio restoration interrupted")
                if available:
                    block = await asyncio.to_thread(audio.read, min(available, 96 * 1024))
                    if not block:
                        raise RuntimeError("Unexpected end of restored audio")
                    sent += len(block)
                    yield block
                elif self.status == "completed":
                    break
                else:
                    self.changed.clear()
                    await self.changed.wait()

    def discard(self) -> None:
        if self.expiry:
            self.expiry.cancel()
        self.cancelled.set()
        self.path.unlink(missing_ok=True)


def create_app(
    *,
    model: str = "small",
    repo: str = DEFAULT_REPO,
    device: str = "auto",
    fp16: bool = True,
    api_key: str | None = None,
    max_upload_mb: int = 256,
) -> FastAPI:
    """Load the selected checkpoint once at startup and serve it on a single MLX thread."""
    if max_upload_mb <= 0:
        raise ValueError("max_upload_mb must be positive")
    pending = 0
    active: set[_Job] = set()
    jobs: dict[str, _Job] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load = partial(
            Overtone.from_pretrained, repo_id=repo, variant=model, device=device,
            fp16=fp16, token=os.environ.get("HF_TOKEN"),
        )
        with TemporaryDirectory(prefix="overtone-") as directory, ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="overtone"
        ) as pool:
            app.state.directory = Path(directory)
            app.state.pool = pool
            app.state.model = await asyncio.get_running_loop().run_in_executor(pool, load)
            try:
                yield
            finally:
                for job in active:
                    job.cancelled.set()
                for job in jobs.values():
                    job.discard()
                jobs.clear()
                del app.state.model

    try:
        release = version("overtone-mlx")
    except PackageNotFoundError:
        release = "dev"
    app = FastAPI(title="Overtone MLX", version=release, lifespan=lifespan)

    key = (api_key or "").encode()
    bearer = Depends(HTTPBearer(auto_error=False))

    async def authenticate(credentials: HTTPAuthorizationCredentials | None = bearer):
        if credentials is None or not secrets.compare_digest(credentials.credentials.encode(), key):
            raise HTTPException(401, "Invalid API key", headers={"WWW-Authenticate": "Bearer"})

    api = APIRouter(prefix="/v1", dependencies=[Depends(authenticate)] if key else [])

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @api.get("/models")
    async def models():
        """List supported variants and the checkpoint currently serving requests."""
        return {"models": list(VARIANTS), "loaded": model}

    def expire(job_id: str) -> None:
        job = jobs.pop(job_id, None)
        if job:
            job.discard()

    async def submit(request: Request) -> _Job:
        nonlocal pending
        if pending >= _MAX_PENDING:
            raise HTTPException(429, "Inference queue is full.", headers={"Retry-After": "5"})
        pending += 1
        try:
            source = await _upload(request, max_upload_mb * 1024**2)
        except BaseException:
            pending -= 1
            raise

        job = _Job(app.state.directory / (secrets.token_hex(16) + ".wav"))
        active.add(job)
        loop = asyncio.get_running_loop()
        result = loop.run_in_executor(app.state.pool, job.render, app.state.model, source, loop)

        def finish(future: asyncio.Future):
            nonlocal pending
            pending -= 1
            active.remove(job)
            exc = future.exception()
            if isinstance(exc, InvalidAudio):
                job.error = (422, str(exc))
            elif exc is not None:
                _LOG.error("Audio restoration failed", exc_info=exc)
                job.error = (500, "Audio restoration failed.")
            if job.error or job.cancelled.is_set():
                job.path.unlink(missing_ok=True)
            job.status = "failed" if job.error else "completed"
            job.changed.set()
            if job.path.stem in jobs:
                job.expiry = loop.call_later(_RESULT_TTL, expire, job.path.stem)
                completed = [key for key, item in jobs.items() if item not in active]
                for key in completed[:-_MAX_RESULTS]:
                    expire(key)

        result.add_done_callback(finish)
        return job

    async def temporary_job(request: Request):
        job = await submit(request)
        try:
            yield job
        finally:
            job.discard()

    request_job = Depends(temporary_job)

    @api.post("/enhance", openapi_extra=_UPLOAD, responses=_WAV, response_class=FileResponse)
    async def enhance(request: Request, job: _Job = request_job):
        """Restore one audio upload and download a 48 kHz stereo 24-bit WAV."""
        await job.wait(request)
        return FileResponse(job.path, media_type="audio/wav", filename="enhanced.wav")

    @api.post("/enhance/stream", openapi_extra=_UPLOAD, responses=_WAV, response_class=StreamingResponse)
    async def stream(request: Request, job: _Job = request_job):
        """Return a WAV with unknown length as soon as the first PCM block is ready."""
        await job.wait(request, first_block=True)
        return StreamingResponse(job.stream(), media_type="audio/wav")

    @api.post("/jobs", status_code=202, openapi_extra=_UPLOAD)
    async def enqueue(request: Request, response: Response) -> JobStatus:
        """Queue an upload for restoration without waiting for the result."""
        job = await submit(request)
        jobs[job.path.stem] = job
        response.headers["Location"] = f"/v1/jobs/{job.path.stem}"
        return job.info()

    def lookup(job_id: str) -> _Job:
        if job_id not in jobs:
            raise HTTPException(404, "Unknown or expired job.")
        return jobs[job_id]

    @api.get("/jobs/{job_id}")
    async def status(job_id: str) -> JobStatus:
        """Poll a job for progress and its download URL."""
        return lookup(job_id).info()

    @api.get("/jobs/{job_id}/result", responses=_WAV, response_class=FileResponse)
    async def download(job_id: str):
        """Download a completed job as a stereo 24-bit WAV."""
        job = lookup(job_id)
        if job.error:
            raise HTTPException(*job.error)
        if job.status != "completed":
            raise HTTPException(409, "Result is not ready.")
        return FileResponse(job.path, media_type="audio/wav", filename="enhanced.wav")

    app.include_router(api)
    return app


def run_server(*, host: str, port: int, api_key: str | None, **options) -> None:
    if host not in ("127.0.0.1", "::1", "localhost") and not (api_key and api_key.strip()):
        raise SystemExit("Set OVERTONE_API_KEY or --api-key before listening outside loopback.")
    uvicorn.run(create_app(api_key=api_key, **options), host=host, port=port, workers=1)
