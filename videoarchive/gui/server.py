"""Local web interface for VideoArchive (stdlib only).

``videoarchive gui`` starts an HTTP server on 127.0.0.1 and opens the browser.
Files are uploaded to a work directory (default ``~/VideoArchive``), zipped,
encoded or decoded by a single background worker (one job at a time: both are
CPU-heavy), and progress is polled by the page.

Security: the server only binds to loopback, rejects requests whose Host
header is not localhost (DNS rebinding) and requires a per-run token on every
API call, so other web pages open in the browser cannot drive it.
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import queue
import re
import secrets
import shutil
import threading
import time
import traceback
import urllib.parse
import zipfile
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..profiles import DEFAULT_PROFILE, PROFILES, get_profile

STATIC = Path(__file__).parent / "static"
CHUNK = 1 << 20

PROFILE_INFO = {
    "youtube-safe": ("Seguro para YouTube (padrão)",
                     "Células de 12 px em preto e branco, cada quadro 2×. Testado de verdade no YouTube (E10): zero erros."),
    "balanced": ("Equilibrado",
                 "Células de 12 px com 4 tons de cinza: ~1,8× mais dados por quadro, menos margem. Ainda não testado no YouTube real."),
    "maximum-reliability": ("Máxima confiabilidade",
                            "Células de 18 px e muita redundância: sobrevive até a 480p a 0,7 Mbps. Vídeo bem mais longo."),
    "maximum-density": ("Máxima densidade (não usar no YouTube)",
                        "Células de 2 px: só para arquivo local ou plataformas que não recomprimem. NÃO sobrevive ao YouTube."),
}

# YouTube: unverified accounts may upload at most 15 min; verified ones 12 h / 256 GB.
YT_UNVERIFIED_S = 15 * 60
YT_MAX_S = 12 * 3600


def safe_name(name: str, default: str = "arquivo") -> str:
    name = os.path.basename(name.replace("\\", "/")).strip().strip(".")
    name = re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", name)
    return name[:200] or default


def safe_relpath(rel: str) -> str:
    parts = [safe_name(p, "_") for p in rel.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    return "/".join(parts) or "arquivo"


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def profile_of(params: dict) -> str | None:
    """Name of the predefined profile whose parameters match a stored params dict."""
    keys = ("width", "height", "fps", "cell", "level_bits", "hold", "inner_nsym", "outer_ratio")
    for name, p in PROFILES.items():
        d = p.to_dict()
        if all(params.get(k) == d[k] for k in keys):
            return name
    return None


def estimate(size: int, profile: str) -> dict:
    """Exact frame plan for a file of ``size`` bytes (container header overhead included)."""
    from ..encoder import FrameBuilder
    from ..pipeline import plan_groups
    p = get_profile(profile)
    payload = FrameBuilder(p, 0).payload_size
    stream_len = size + 512  # container header (name, mime, sha256, params) — upper bound
    D, NG, NP = plan_groups(stream_len, payload, p)
    lead = int(round(p.lead_seconds * p.fps))
    frames = 2 * lead + (D + NG * NP) * max(1, p.hold)
    return {"profile": profile, "payload_per_frame": payload, "data_frames": D, "parity_frames": NG * NP,
            "video_frames": frames, "duration_s": frames / p.fps,
            "throughput_Bps": size / max(1e-9, frames / p.fps)}


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
class Cancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    kind: str                      # "encode" | "decode"
    dir: Path
    created: float = field(default_factory=time.time)
    state: str = "uploading"       # uploading | queued | running | done | failed | cancelled
    phase: str = ""
    done: float = 0
    total: float = 0
    started: float = 0
    finished: float = 0
    message: str = ""
    error: str = ""
    params: dict = field(default_factory=dict)
    result: dict = field(default_factory=dict)
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def public(self) -> dict:
        now = time.time()
        elapsed = (self.finished or now) - self.started if self.started else 0
        frac = self.done / self.total if self.total else 0
        eta = None
        if self.state == "running" and self.phase in ("render", "read") and 0.02 < frac < 1 and elapsed > 2:
            phase_elapsed = now - self.result.get("_phase_t0", self.started)
            eta = phase_elapsed * (1 - frac) / frac
        return {"id": self.id, "kind": self.kind, "state": self.state, "phase": self.phase, "done": self.done,
                "total": self.total, "fraction": frac, "elapsed": elapsed, "eta": eta, "message": self.message,
                "error": self.error, "created": self.created, "params": self.params,
                "result": {k: v for k, v in self.result.items() if not k.startswith("_")}}

    def save(self) -> None:
        d = self.public()
        d["dir"] = str(self.dir)
        tmp = self.dir / "job.json.tmp"
        tmp.write_text(json.dumps(d, indent=2, ensure_ascii=False))
        tmp.replace(self.dir / "job.json")


class App:
    def __init__(self, workdir: Path, workers: int):
        self.workdir = workdir
        self.jobs_dir = workdir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.token = secrets.token_urlsafe(24)
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.q: queue.Queue[Job] = queue.Queue()
        self._load_history()
        threading.Thread(target=self._worker, daemon=True, name="va-worker").start()

    # -- persistence ---------------------------------------------------------
    def _load_history(self) -> None:
        for d in sorted(self.jobs_dir.iterdir()):
            f = d / "job.json"
            if not f.is_file():
                continue
            try:
                j = json.loads(f.read_text())
            except ValueError:
                continue
            job = Job(id=j["id"], kind=j["kind"], dir=d, created=j.get("created", 0), state=j["state"],
                      phase=j.get("phase", ""), done=j.get("done", 0), total=j.get("total", 0),
                      message=j.get("message", ""), error=j.get("error", ""), params=j.get("params", {}),
                      result=j.get("result", {}))
            if job.state in ("uploading", "queued", "running"):
                job.state, job.error = "failed", "interrompido (o servidor foi reiniciado)"
            job.started = job.created
            job.finished = job.created + j.get("elapsed", 0)
            self.jobs[job.id] = job

    def new_job(self, kind: str, params: dict) -> Job:
        jid = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        d = self.jobs_dir / jid
        (d / "input").mkdir(parents=True)
        job = Job(id=jid, kind=kind, dir=d, params=params)
        with self.lock:
            self.jobs[jid] = job
        job.save()
        return job

    def delete_job(self, job: Job) -> None:
        if job.state in ("queued", "running"):
            raise ValueError("cancele o trabalho antes de apagá-lo")
        shutil.rmtree(job.dir, ignore_errors=True)
        with self.lock:
            self.jobs.pop(job.id, None)

    # -- worker --------------------------------------------------------------
    def submit(self, job: Job) -> None:
        job.state, job.message = "queued", "na fila"
        job.save()
        self.q.put(job)

    def _worker(self) -> None:
        while True:
            job = self.q.get()
            if job.cancel.is_set():
                continue
            job.state, job.started = "running", time.time()
            try:
                (self._run_encode if job.kind == "encode" else self._run_decode)(job)
                job.state = "done"
            except Cancelled:
                job.state, job.message = "cancelled", "cancelado"
            except RuntimeError as e:  # expected failures (unreadable video, lost data)
                job.state, job.error = "failed", _translate(str(e))
            except Exception as e:  # noqa: BLE001 - reported to the page
                job.state, job.error = "failed", f"{type(e).__name__}: {e}"
                traceback.print_exc()
            job.finished = time.time()
            job.save()

    def _set_phase(self, job: Job, phase: str, message: str, total: float = 0) -> None:
        job.phase, job.message, job.done, job.total = phase, message, 0, total
        job.result["_phase_t0"] = time.time()

    def _run_encode(self, job: Job) -> None:
        from ..pipeline import EncodePlan, encode_file
        inp = job.dir / "input"
        files = sorted(p for p in inp.rglob("*") if p.is_file())
        if not files:
            raise ValueError("nenhum arquivo enviado")
        zip_name = job.params["zip_name"]
        zpath = job.dir / zip_name
        total_in = sum(p.stat().st_size for p in files)
        self._set_phase(job, "zip", "compactando", total_in)
        compress = zipfile.ZIP_DEFLATED if job.params.get("compress", True) else zipfile.ZIP_STORED
        with zipfile.ZipFile(zpath, "w", compress, compresslevel=6) as zf:
            for p in files:
                if job.cancel.is_set():
                    raise Cancelled
                zf.write(p, p.relative_to(inp).as_posix())
                job.done += p.stat().st_size
        shutil.rmtree(inp, ignore_errors=True)
        zsize = zpath.stat().st_size
        job.result.update(zip_name=zip_name, zip_size=zsize, zip_sha256=sha256_file(zpath),
                          n_files=len(files), input_size=total_in)

        prof = get_profile(job.params["profile"])
        self._set_phase(job, "plan", "calculando correção de erros")
        plan = EncodePlan(str(zpath), prof)
        out = job.dir / (Path(zip_name).stem + f".{job.params['profile']}.mp4")
        self._set_phase(job, "render", "gerando o vídeo")

        def progress(done, total):
            if job.cancel.is_set():
                raise Cancelled
            job.done, job.total = done, total

        try:
            st = encode_file(str(zpath), str(out), prof, plan=plan, progress=progress)
        except BaseException:
            out.unlink(missing_ok=True)
            raise
        m = st.metrics(prof)
        job.message = "pronto"
        job.result.update(video_name=out.name, video_path=str(out), video_size=st.video_size,
                          video_frames=st.video_frames, duration_s=st.duration_s, data_frames=st.data_frames,
                          parity_frames=st.parity_frames, payload_per_frame=st.payload_per_frame,
                          throughput_Bps=m["throughput_Bps"], expansion=m["expansion"],
                          encode_seconds=st.seconds, stream_id=f"{plan.sid:08x}",
                          resolution=f"{prof.width}x{prof.height}", fps=prof.fps)

    def _run_decode(self, job: Job) -> None:
        from ..decoder import DecodeOptions, decode_video
        from ..video import probe
        src = Path(job.params["video_path"])
        self._set_phase(job, "probe", "analisando o vídeo")
        info = probe(str(src))
        fmt = _probe_bitrate(str(src))
        job.result["video"] = {**info, **fmt, "name": job.params.get("video_name", src.name)}

        def progress(phase, done, total):
            if job.cancel.is_set():
                raise Cancelled
            if phase != job.phase:
                self._set_phase(job, phase, "lendo e demodulando quadros" if phase == "read"
                                else "corrigindo erros e verificando SHA-256")
            job.done, job.total = done, total

        data, st = decode_video(str(src), DecodeOptions(analyze=True), workers=self.workers, progress=progress)
        chdr = st.extra.get("container")
        stats = {
            "video_frames": st.video_frames, "synced_frames": st.synced_frames,
            "payload_frames_seen": st.unique_seqs, "payload_frames_expected": st.expected_seqs,
            "data_frames_missing": st.data_frames_missing, "codewords": st.codewords,
            "codewords_corrected": st.codewords_corrected, "codewords_erasure": st.codewords_erasure_assisted,
            "codewords_failed": st.codewords_failed, "bytes_corrected": st.bytes_corrected,
            "raw_bytes_checked": st.raw_bytes_checked, "raw_ber": st.raw_ber, "raw_byte_er": st.raw_byte_er,
            "segments_outer_recovered": st.segments_outer_recovered,
            "segments_unrecoverable": st.segments_unrecoverable, "decode_seconds": st.seconds,
        }
        job.result["stats"] = stats
        if chdr is not None:
            job.result["container"] = {"filename": chdr.filename, "file_size": chdr.file_size, "mime": chdr.mime,
                                       "sha256": chdr.sha256.hex(), "created": chdr.created,
                                       "params": chdr.params, "profile": profile_of(chdr.params or {})}
        if job.params.get("uploaded"):
            shutil.rmtree(job.dir / "input", ignore_errors=True)
        if data is None:
            raise RuntimeError(st.error or "falha na decodificação")
        name = safe_name(st.filename or "recuperado.bin", "recuperado.bin")
        out = job.dir / name
        out.write_bytes(data)
        job.message = "arquivo recuperado, SHA-256 conferido"
        sha = hashlib.sha256(data).hexdigest()
        job.result.update(output_name=name, output_path=str(out), output_size=len(data), sha256=sha,
                          sha256_ok=st.sha256_ok)
        with self.lock:
            twin = [j.id for j in self.jobs.values() if j.kind == "encode" and j.result.get("zip_sha256") == sha]
        job.result["matches_encode_job"] = twin[0] if twin else None
        if zipfile.is_zipfile(out):
            with zipfile.ZipFile(out) as zf:
                job.result["zip_entries"] = [{"index": i, "name": zi.filename, "size": zi.file_size}
                                             for i, zi in enumerate(zf.infolist()) if not zi.is_dir()]


ERRORS_PT = {
    "no valid VideoArchive frames found": "nenhum quadro do VideoArchive foi encontrado neste vídeo",
    "SHA-256 mismatch": "o arquivo reconstruído não confere com o SHA-256 original (dados corrompidos)",
    "ffmpeg encoding failed": "o ffmpeg falhou ao gerar o vídeo",
}


def _translate(msg: str) -> str:
    msg = re.sub(r"^(\d+) payload segments unrecoverable$", r"\1 segmento(s) de dados irrecuperáveis: o canal destruiu dados demais", msg)
    for en, pt in ERRORS_PT.items():
        if en in msg:
            return msg.replace(en, pt)
    return msg


def _probe_bitrate(path: str) -> dict:
    import subprocess
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=bit_rate,profile:format=bit_rate,format_name", "-of", "json", path],
                             capture_output=True, text=True, timeout=30).stdout
        j = json.loads(out)
        s = (j.get("streams") or [{}])[0]
        br = s.get("bit_rate") or j.get("format", {}).get("bit_rate")
        return {"bit_rate": int(br) if br else None, "codec_profile": s.get("profile")}
    except Exception:  # noqa: BLE001 - informational only
        return {}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "VideoArchiveGUI/1.0"
    app: App = None  # set by serve()

    def log_message(self, fmt, *args):  # quieter console: only errors
        if args and isinstance(args[1], str) and args[1][:1] in "45":
            super().log_message(fmt, *args)

    # -- helpers -------------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def err(self, code: int, msg: str) -> None:
        self.json({"error": msg}, code)

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        return host in ("127.0.0.1", "localhost", "::1")

    def _auth(self, query: dict) -> bool:
        tok = self.headers.get("X-VA-Token") or (query.get("token") or [""])[0]
        return secrets.compare_digest(tok, self.app.token)

    def _body_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1 << 20:
            raise ValueError("corpo grande demais")
        return json.loads(self.rfile.read(n) or b"{}")

    def _job(self, jid: str) -> Job | None:
        return self.app.jobs.get(jid)

    def _send_file(self, path: Path, name: str) -> None:
        if not path.is_file():
            return self.err(404, "arquivo não encontrado")
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + urllib.parse.quote(name))
        self.end_headers()
        with open(path, "rb") as f:
            shutil.copyfileobj(f, self.wfile, CHUNK)

    # -- routing -------------------------------------------------------------
    def _route(self, method: str) -> None:
        if not self._host_ok():
            return self.err(403, "host não permitido")
        url = urllib.parse.urlsplit(self.path)
        path, query = url.path, urllib.parse.parse_qs(url.query)
        if method in ("GET", "HEAD") and not path.startswith("/api/"):
            return self._static(path)
        if not self._auth(query):
            return self.err(403, "token inválido; recarregue a página")
        parts = path.strip("/").split("/")[1:]  # drop "api"
        try:
            return self._api(method, parts, query)
        except (ValueError, KeyError) as e:
            return self.err(400, str(e))
        except BrokenPipeError:
            return None

    def do_GET(self):
        self._route("GET")

    def do_HEAD(self):
        self._route("HEAD")

    def do_POST(self):
        self._route("POST")

    def do_PUT(self):
        self._route("PUT")

    def do_DELETE(self):
        self._route("DELETE")

    def _static(self, path: str) -> None:
        if path in ("/", "/index.html"):
            html = (STATIC / "index.html").read_text(encoding="utf-8").replace("__TOKEN__", self.app.token)
            return self._send(200, html.encode(), "text/html; charset=utf-8",
                              {"Content-Security-Policy": "default-src 'self'; style-src 'self'; img-src 'self' data:"})
        name = path.lstrip("/")
        f = (STATIC / name).resolve()
        if STATIC.resolve() not in f.parents or not f.is_file():
            return self.err(404, "não encontrado")
        self._send(200, f.read_bytes(), (mimetypes.guess_type(f.name)[0] or "application/octet-stream")
                   + ("; charset=utf-8" if f.suffix in (".js", ".css") else ""))

    def _api(self, method: str, parts: list[str], query: dict) -> None:
        app = self.app
        match method, parts:
            case "GET", ["profiles"]:
                return self.json({"default": DEFAULT_PROFILE, "workdir": str(app.workdir), "profiles": [
                    {"name": n, "label": PROFILE_INFO.get(n, (n, ""))[0], "description": PROFILE_INFO.get(n, ("", ""))[1],
                     "cell": p.cell, "levels": 1 << p.level_bits, "hold": p.hold, "inner_nsym": p.inner_nsym,
                     "outer_ratio": p.outer_ratio, "resolution": f"{p.width}x{p.height}", "fps": p.fps}
                    for n, p in PROFILES.items()],
                    "youtube_unverified_s": YT_UNVERIFIED_S, "youtube_max_s": YT_MAX_S})
            case "GET", ["estimate"]:
                size = int(query["size"][0])
                return self.json([estimate(size, n) for n in PROFILES])
            case "GET", ["jobs"]:
                with app.lock:
                    jobs = sorted(app.jobs.values(), key=lambda j: j.created, reverse=True)
                return self.json([j.public() for j in jobs])
            case "POST", ["jobs"]:
                body = self._body_json()
                kind = body.get("kind")
                if kind == "encode":
                    prof = body.get("profile") or DEFAULT_PROFILE
                    if prof not in PROFILES:
                        raise ValueError(f"perfil desconhecido: {prof}")
                    zip_name = safe_name(body.get("zip_name") or "arquivos.zip", "arquivos.zip")
                    if not zip_name.lower().endswith(".zip"):
                        zip_name += ".zip"
                    job = app.new_job("encode", {"profile": prof, "zip_name": zip_name,
                                                 "compress": bool(body.get("compress", True))})
                elif kind == "decode":
                    local = (body.get("local_path") or "").strip()
                    if local:
                        p = Path(os.path.expanduser(local))
                        if not p.is_file():
                            raise ValueError(f"arquivo não encontrado: {p}")
                        job = app.new_job("decode", {"video_path": str(p), "video_name": p.name, "uploaded": False})
                        app.submit(job)
                    else:
                        job = app.new_job("decode", {"uploaded": True})
                else:
                    raise ValueError("kind deve ser encode ou decode")
                return self.json(job.public(), 201)
            case "PUT", ["jobs", jid, "files"]:
                return self._upload(jid, query)
            case "POST", ["jobs", jid, "start"]:
                job = self._job(jid)
                if not job or job.state != "uploading":
                    raise ValueError("trabalho inexistente ou já iniciado")
                if job.kind == "decode":
                    vids = [p for p in (job.dir / "input").iterdir() if p.is_file()]
                    if len(vids) != 1:
                        raise ValueError("envie exatamente um vídeo")
                    job.params.update(video_path=str(vids[0]), video_name=vids[0].name)
                app.submit(job)
                return self.json(job.public())
            case "GET", ["jobs", jid]:
                job = self._job(jid)
                return self.json(job.public()) if job else self.err(404, "trabalho não encontrado")
            case "POST", ["jobs", jid, "cancel"]:
                job = self._job(jid)
                if not job:
                    return self.err(404, "trabalho não encontrado")
                job.cancel.set()
                if job.state in ("uploading", "queued"):
                    job.state, job.message, job.finished = "cancelled", "cancelado", time.time()
                    shutil.rmtree(job.dir / "input", ignore_errors=True)
                    job.save()
                return self.json(job.public())
            case "DELETE", ["jobs", jid]:
                job = self._job(jid)
                if not job:
                    return self.err(404, "trabalho não encontrado")
                app.delete_job(job)
                return self.json({"ok": True})
            case ("GET" | "HEAD"), ["jobs", jid, "download", what]:
                job = self._job(jid)
                if not job:
                    return self.err(404, "trabalho não encontrado")
                r = job.result
                files = {"video": r.get("video_name"), "zip": r.get("zip_name"), "output": r.get("output_name")}
                name = files.get(what)
                if not name:
                    return self.err(404, "nada para baixar")
                return self._send_file(job.dir / name, name)
            case "GET", ["jobs", jid, "entry", idx]:
                job = self._job(jid)
                if not job or not job.result.get("output_name"):
                    return self.err(404, "trabalho não encontrado")
                with zipfile.ZipFile(job.dir / job.result["output_name"]) as zf:
                    zi = zf.infolist()[int(idx)]
                    name = safe_name(zi.filename)
                    self.send_response(200)
                    self.send_header("Content-Type", mimetypes.guess_type(name)[0] or "application/octet-stream")
                    self.send_header("Content-Length", str(zi.file_size))
                    disp = "attachment" if query.get("dl") else "inline"
                    self.send_header("Content-Disposition", f"{disp}; filename*=UTF-8''" + urllib.parse.quote(name))
                    self.send_header("Content-Security-Policy", "sandbox")
                    self.end_headers()
                    with zf.open(zi) as f:
                        shutil.copyfileobj(f, self.wfile, CHUNK)
                return None
            case "POST", ["jobs", jid, "reveal"]:
                job = self._job(jid)
                if not job:
                    return self.err(404, "trabalho não encontrado")
                _open_folder(job.dir)
                return self.json({"ok": True, "dir": str(job.dir)})
        return self.err(404, "rota desconhecida")

    def _upload(self, jid: str, query: dict) -> None:
        job = self._job(jid)
        if not job or job.state != "uploading":
            raise ValueError("trabalho inexistente ou não está recebendo arquivos")
        rel = safe_relpath(query.get("name", ["arquivo"])[0])
        if job.kind == "decode":
            rel = safe_name(rel, "video.mp4")
        dest = (job.dir / "input" / rel).resolve()
        if (job.dir / "input").resolve() not in dest.parents:
            raise ValueError("caminho inválido")
        dest.parent.mkdir(parents=True, exist_ok=True)
        n = int(self.headers.get("Content-Length") or 0)
        left = n
        with open(dest, "wb") as f:
            while left > 0:
                b = self.rfile.read(min(CHUNK, left))
                if not b:
                    break
                f.write(b)
                left -= len(b)
        if left:
            dest.unlink(missing_ok=True)
            raise ValueError("upload interrompido")
        return self.json({"ok": True, "name": rel, "size": n})


def _open_folder(path: Path) -> None:
    import subprocess
    import sys
    opener = {"darwin": "open", "win32": "explorer"}.get(sys.platform, "xdg-open")
    try:
        subprocess.Popen([opener, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def serve(host: str = "127.0.0.1", port: int = 8765, workdir: str | None = None, workers: int | None = None,
          open_browser: bool = True) -> None:
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("por segurança, a interface só escuta em 127.0.0.1/localhost")
    wd = Path(os.path.expanduser(workdir or "~/VideoArchive")).resolve()
    nworkers = workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    Handler.app = App(wd, nworkers)
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    url = f"http://{'localhost' if host != '::1' else '[::1]'}:{httpd.server_address[1]}/"
    print(f"VideoArchive GUI em {url}")
    print(f"  pasta de trabalho: {wd}")
    print("  Ctrl+C para encerrar")
    if open_browser:
        import webbrowser
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nencerrando")
    finally:
        httpd.server_close()
