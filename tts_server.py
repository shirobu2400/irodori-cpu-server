import asyncio
import base64
from contextlib import asynccontextmanager
import io
import json
import os
import shutil
import time
import uuid
import wave
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict
import pathlib


START_TIME = time.time()


def get_add_voices(path: str):
    add_voices: list[str] = []
    root = pathlib.Path(path)
    for gguf_path in list(root.rglob("*.wav.gguf")):
        tag: str = str(gguf_path.name).replace(".wav.gguf", "")
        add_voices.append(f"{tag}={gguf_path}")
    return ",".join(add_voices)


TTS_COMMAND = os.getenv("IRODORI_TTS_CMD", "/usr/local/bin/irodori-cpu")
IRODORI_MODEL = os.getenv("IRODORI_MODEL") or os.getenv("IRODORI_CHECKPOINT", "")
IRODORI_VOICE_MAP = os.getenv("IRODORI_ADD_VOICE", get_add_voices("/models"))
IRODORI_WORKER_REQ_TYPE = os.getenv("IRODORI_WORKER_REQ_TYPE", "synthesize")
TTS_TIMEOUT_SEC = float(os.getenv("IRODORI_TIMEOUT_SEC", "120"))
STREAM_LIMIT_BYTES = int(os.getenv("IRODORI_STREAM_LIMIT_BYTES", str(32 * 1024 * 1024)))
DEFAULT_VOICE = os.getenv("IRODORI_VOICE", "none") or "none"

_raw_workers = os.getenv("IRODORI_WORKERS", "1")
IRODORI_WORKERS = int(_raw_workers) if _raw_workers.strip().isdigit() and int(_raw_workers) > 0 else 1

_total_cpus = os.cpu_count() or 1
_raw_threads = os.getenv("IRODORI_THREADS")
if _raw_threads is not None and _raw_threads.strip().isdigit() and int(_raw_threads) > 0:
    IRODORI_THREADS = int(_raw_threads)
else:
    IRODORI_THREADS = max(1, _total_cpus // IRODORI_WORKERS)

DEFAULT_MODELS = [
    {
        "id": "Irodori-TTS-v5-Small",
        "object": "model",
        "created": 1735689600,
        "owned_by": "irodori-tts",
    },
    {
        "id": "irodori-cpu",
        "object": "model",
        "created": 1735689600,
        "owned_by": "irodori-tts",
    },
]

class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = str(os.getenv("IRODORI_CHECKPOINT", "irodori"))
    input: str|None = None
    text: str|None = None
    voice: str|None = str(os.getenv("IRODORI_VOICE", "none"))
    response_format: str = "wav"
    speed: float = 1.0


class SimpleTextRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str|None = None
    input: str|None = None
    voice: str|None = str(os.getenv("IRODORI_VOICE", "none"))
    model: str|None = None


def _resolve_voice(voice: str|None) -> str:
    if isinstance(voice, str) and voice.strip():
        return voice.strip()
    return DEFAULT_VOICE


def resolve_command_path(cmd: str) -> str|None:
    if os.path.isfile(cmd) and os.access(cmd, os.X_OK):
        return cmd
    return shutil.which(cmd)


def _build_worker_env(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    t_str = str(threads)
    env["OMP_NUM_THREADS"] = t_str
    env["OPENBLAS_NUM_THREADS"] = t_str
    env["MKL_NUM_THREADS"] = t_str
    env["GGML_NUM_THREADS"] = t_str
    return env


async def _read_line_safe(
    stream: asyncio.StreamReader,
    max_line_bytes: int = 128 * 1024 * 1024,
) -> bytes:
    """改行区切りで 1 行読み込む。"""
    chunks: list[bytes] = []
    total = 0
    while True:
        try:
            chunk = await stream.readuntil(b"\n")
            chunks.append(chunk)
            total += len(chunk)
            if total > max_line_bytes:
                raise RuntimeError(f"Line exceeded max_line_bytes ({max_line_bytes}).")
            return b"".join(chunks)
        except asyncio.LimitOverrunError as e:
            consumed = await stream.read(e.consumed)
            chunks.append(consumed)
            total += len(consumed)
            if total > max_line_bytes:
                raise RuntimeError(f"Line exceeded max_line_bytes ({max_line_bytes}).")
        except asyncio.IncompleteReadError as e:
            if e.partial:
                chunks.append(e.partial)
            return b"".join(chunks)


def _pcm_to_wav_bytes(
    pcm_bytes: bytes,
    sample_rate: int = 48000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """16-bit PCM バイト列から WAV ファイル（RIFF/WAVE）バイナリを生成する。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class ResidentIrodoriWorker:
    """単一の常駐 `irodori-cpu worker` プロセスを管理する。"""
    def __init__(
        self,
        worker_id: int,
        cmd: str,
        model_path: str,
        threads: int,
        timeout_sec: float = 120.0,
        stream_limit: int = 32 * 1024 * 1024,
    ):
        self.worker_id = worker_id
        self.cmd = cmd
        self.model_path = model_path
        self.threads = threads
        self.timeout_sec = timeout_sec
        self.stream_limit = stream_limit
        self.proc: asyncio.subprocess.Process|None = None
        self._io_lock = asyncio.Lock()
        self.ready_info: dict|None = None
        self.requests_processed = 0
        self.restarts = 0

    @property
    def is_running(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    def _get_sample_rate(self) -> int:
        if isinstance(self.ready_info, dict):
            model_info = self.ready_info.get("model")
            if isinstance(model_info, dict):
                sr = model_info.get("sample_rate")
                if isinstance(sr, int) and sr > 0:
                    return sr
        return 48000

    def _build_worker_args(self, resolved_cmd: str) -> list[str]:
        args = [resolved_cmd, "worker"]
        if self.model_path:
            args.append(self.model_path)

        if self.threads > 0:
            args.extend(["--threads", str(self.threads)])

        precision = os.getenv("IRODORI_PRECISION")
        if precision:
            args.extend(["--precision", precision])

        if IRODORI_VOICE_MAP:
            for pair in IRODORI_VOICE_MAP.split(","):
                pair = pair.strip()
                if pair:
                    args.extend(["--add-voice", pair])

        return args

    async def _wait_for_ready(self) -> dict:
        assert self.proc is not None and self.proc.stdout is not None
        while True:
            raw_line = await asyncio.wait_for(
                _read_line_safe(self.proc.stdout),
                timeout=self.timeout_sec,
            )
            if not raw_line:
                stderr_tail = ""
                if self.proc.stderr:
                    err_bytes = await self.proc.stderr.read()
                    stderr_tail = err_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"Worker {self.worker_id} exited before sending 'ready'. stderr: {stderr_tail}"
                )

            line_str = raw_line.decode("utf-8", errors="replace").strip()
            if not line_str:
                continue

            try:
                msg = json.loads(line_str)
            except json.JSONDecodeError:
                continue

            if msg.get("type") == "ready":
                return msg

    async def start(self):
        resolved_cmd = resolve_command_path(self.cmd)
        if not resolved_cmd:
            raise RuntimeError(f"Command '{self.cmd}' not found or not executable.")

        env = _build_worker_env(self.threads)
        args = self._build_worker_args(resolved_cmd)
        self.ready_info = None
        self.proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=self.stream_limit,
            env=env,
        )
        self.ready_info = await self._wait_for_ready()
        print("start ::", *args)

    async def stop(self):
        if self.proc and self.proc.returncode is None:
            if self.proc.stdin:
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        self.proc = None
        self.ready_info = None

    async def ensure_running(self):
        if not self.is_running or self.ready_info is None:
            await self.stop()
            await self.start()
            self.restarts += 1

    async def synthesize_wav(
        self,
        text: str,
        voice: str,
    ) -> bytes:
        async with self._io_lock:
            await self.ensure_running()
            assert self.proc is not None
            assert self.proc.stdin is not None
            assert self.proc.stdout is not None

            req_id = uuid.uuid4().hex
            payload: dict[str, object] = {
                "id": req_id,
                "type": IRODORI_WORKER_REQ_TYPE,
                "text": text,
                "voice": voice,
            }

            line = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")

            chunks_by_seq: dict[int, bytes] = {}
            unordered_chunks: list[bytes] = []
            sample_rate = self._get_sample_rate()
            channels = 1
            sample_width = 2

            try:
                self.proc.stdin.write(line)
                await self.proc.stdin.drain()

                while True:
                    raw_line = await asyncio.wait_for(
                        _read_line_safe(self.proc.stdout),
                        timeout=self.timeout_sec,
                    )
                    if not raw_line:
                        stderr_tail = ""
                        if self.proc.stderr:
                            err_bytes = await self.proc.stderr.read()
                            stderr_tail = err_bytes.decode("utf-8", errors="replace").strip()
                        await self.stop()
                        raise HTTPException(
                            status_code=500,
                            detail=f"irodori-cpu worker {self.worker_id} exited unexpectedly. stderr: {stderr_tail}",
                        )

                    line_str = raw_line.decode("utf-8", errors="replace").strip()
                    if not line_str:
                        continue

                    resp = json.loads(line_str)
                    if not isinstance(resp, dict):
                        continue

                    msg_type = resp.get("type")

                    if msg_type == "ready":
                        self.ready_info = resp
                        sample_rate = self._get_sample_rate()
                        continue

                    if msg_type == "error":
                        raise HTTPException(
                            status_code=400,
                            detail={"worker_error": resp.get("error", resp)},
                        )

                    if isinstance(resp.get("sample_rate"), int) and resp["sample_rate"] > 0:
                        sample_rate = resp["sample_rate"]
                    if isinstance(resp.get("channels"), int) and resp["channels"] > 0:
                        channels = resp["channels"]

                    if msg_type == "chunk":
                        pcm_b64 = resp.get("pcm")
                        if isinstance(pcm_b64, str) and pcm_b64:
                            pcm_part = base64.b64decode(pcm_b64)
                            seq = resp.get("seq")
                            if isinstance(seq, int):
                                chunks_by_seq[seq] = pcm_part
                            else:
                                unordered_chunks.append(pcm_part)
                        continue

                    if (
                        msg_type in {"done", "end", "complete", "finished", "result"}
                        or resp.get("done") is True
                        or resp.get("final") is True
                    ):
                        break

            except asyncio.TimeoutError:
                await self.stop()
                raise HTTPException(
                    status_code=504,
                    detail=f"irodori-cpu worker {self.worker_id} timed out after {self.timeout_sec}s.",
                )

            ordered_pcm = [chunks_by_seq[k] for k in sorted(chunks_by_seq.keys())] + unordered_chunks
            all_pcm = b"".join(ordered_pcm)
            if not all_pcm:
                raise HTTPException(
                    status_code=500,
                    detail="Worker finished without returning PCM audio chunks.",
                )

            wav_bytes = _pcm_to_wav_bytes(
                all_pcm,
                sample_rate=sample_rate,
                channels=channels,
                sample_width=sample_width,
            )
            self.requests_processed += 1
            return wav_bytes

    def status_dict(self) -> dict:
        return {
            "worker_id": self.worker_id,
            "running": self.is_running and self.ready_info is not None,
            "pid": self.proc.pid if self.proc else None,
            "threads": self.threads,
            "requests_processed": self.requests_processed,
            "restarts": self.restarts,
        }


class WorkerPool:
    """複数ワーカーを常駐させ、空きワーカーへリクエストを割り振るプール。"""
    def __init__(self, workers: list[ResidentIrodoriWorker]):
        self.workers = workers
        self._available: asyncio.Queue[ResidentIrodoriWorker] = asyncio.Queue()
        self._started = False

    async def start(self):
        self._available = asyncio.Queue()
        results = await asyncio.gather(
            *(w.start() for w in self.workers),
            return_exceptions=True,
        )
        for w, res in zip(self.workers, results):
            if isinstance(res, Exception):
                print(f"[WARN] Failed to start worker {w.worker_id}: {res}")
            await self._available.put(w)
        self._started = True

    async def stop(self):
        await asyncio.gather(*(w.stop() for w in self.workers), return_exceptions=True)
        self._started = False

    async def synthesize_wav(
        self,
        text: str,
        voice: str,
    ) -> bytes:
        if not text.strip():
            raise HTTPException(status_code=400, detail="Input text is empty.")

        worker = await self._available.get()
        try:
            return await worker.synthesize_wav(text=text, voice=voice)
        finally:
            await self._available.put(worker)

    def alive_count(self) -> int:
        return sum(1 for w in self.workers if w.is_running and w.ready_info is not None)

    def total_requests(self) -> int:
        return sum(w.requests_processed for w in self.workers)

    def first_ready_info(self) -> dict|None:
        for w in self.workers:
            if w.ready_info:
                return w.ready_info
        return None


worker_pool = WorkerPool(
    [
        ResidentIrodoriWorker(
            worker_id=i,
            cmd=TTS_COMMAND,
            model_path=IRODORI_MODEL,
            threads=IRODORI_THREADS,
            timeout_sec=TTS_TIMEOUT_SEC,
            stream_limit=STREAM_LIMIT_BYTES,
        )
        for i in range(IRODORI_WORKERS)
    ]
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await worker_pool.start()
    try:
        yield
    finally:
        await worker_pool.stop()


""" /* **** API **** */ """
app = FastAPI(title="Irodori-TTS-Server", lifespan=lifespan)


@app.get("/health")
async def health_check():
    resolved_cmd = resolve_command_path(TTS_COMMAND)
    alive = worker_pool.alive_count()
    return {
        "status": "ok" if (resolved_cmd and alive > 0) else "degraded",
        "tts_command": TTS_COMMAND,
        "resolved_path": resolved_cmd,
        "workers_configured": IRODORI_WORKERS,
        "workers_alive": alive,
        "threads_per_worker": IRODORI_THREADS,
        "cpu_count": _total_cpus,
        "ready": worker_pool.first_ready_info(),
        "workers": [w.status_dict() for w in worker_pool.workers],
        "requests_processed": worker_pool.total_requests(),
        "uptime_seconds": round(time.time() - START_TIME, 2),
    }


@app.get("/v1/models")
async def list_models():
    models = list(DEFAULT_MODELS)
    ready_info = worker_pool.first_ready_info()
    ready_model_name = (
        ready_info.get("model", {}).get("name")
        if isinstance(ready_info, dict)
        else None
    )
    if ready_model_name and all(m["id"] != ready_model_name for m in models):
        models.insert(
            0,
            {
                "id": ready_model_name,
                "object": "model",
                "created": 1735689600,
                "owned_by": "irodori-tts",
            },
        )
    return {
        "object": "list",
        "data": models,
    }


@app.get("/v1/models/{model_id}")
async def retrieve_model(model_id: str):
    data = (await list_models())["data"]
    for model in data:
        if model["id"] == model_id:
            return model
    raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")


def _extract_text(text: str|None, raw_input: str|None) -> str:
    for val in (raw_input, text):
        if isinstance(val, str) and val.strip():
            return val
    return ""


@app.post("/v1/audio/speech")
async def create_speech(req: SpeechRequest):
    content_text = _extract_text(req.text, req.input)
    voice_val = _resolve_voice(req.voice)
    wav_bytes = await worker_pool.synthesize_wav(text=content_text, voice=voice_val)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.post("/v1")
async def create_speech_direct(req: SimpleTextRequest):
    content_text = _extract_text(req.text, req.input)
    voice_val = _resolve_voice(req.voice)
    wav_bytes = await worker_pool.synthesize_wav(text=content_text, voice=voice_val)
    return Response(content=wav_bytes, media_type="audio/wav")


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("IRODORI_HOST", "0.0.0.0")
    port = int(os.getenv("IRODORI_PORT", "8080"))
    uvicorn.run(app, host=host, port=port)
