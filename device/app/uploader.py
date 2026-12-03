"""Uploads completed sessions to the ingest server over HTTPS.

Protocol (resumable, every request is small so proxy timeouts never matter):
  PUT  {url}/api/v1/sessions/{sid}/files/{relpath}   body = file, header X-Sha256
  POST {url}/api/v1/sessions/{sid}/commit            json  = {"device_id", "files": {relpath: sha256}}
The server verifies the manifest, then atomically moves the session into its archive.
Progress is kept in <session>/.upload_progress so an interrupted upload resumes where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from urllib.parse import quote

import httpx

from .config import ConfigStore
from .controller import COMPLETE, UPLOADED

log = logging.getLogger(__name__)
PROGRESS = ".upload_progress"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Uploader:
    def __init__(self, store: ConfigStore, controller):
        self.store = store
        self.controller = controller
        self.status = "idle"
        self.last_error: str | None = None
        self.last_upload: dict | None = None
        self.uploaded_total = 0
        self.pending = 0
        self.current: str | None = None
        self.bytes_sent = 0
        self._wake = threading.Event()

    def kick(self) -> None:
        self._wake.set()

    def start(self) -> None:
        threading.Thread(target=self._loop, name="uploader", daemon=True).start()

    def pending_sessions(self) -> list[Path]:
        root = Path(self.store.config.storage.root)
        if not root.exists():
            return []
        return sorted(d for d in root.iterdir()
                      if (d / COMPLETE).exists() and not (d / UPLOADED).exists())

    def _loop(self) -> None:
        while True:
            cfg = self.store.config.upload
            todo = self.pending_sessions()
            self.pending = len(todo)
            ok = True
            if not cfg.enabled or not cfg.url:
                self.status = "disabled"
            else:
                for d in todo:
                    if not self.store.config.upload.enabled:
                        break
                    if not self._upload(d):
                        ok = False
                        break
                    self.pending -= 1
            try:
                self.controller.housekeeping()
            except Exception:
                log.exception("housekeeping failed")
            self._wake.wait(timeout=5 if ok else cfg.retry_interval_s)
            self._wake.clear()

    def _upload(self, d: Path) -> bool:
        cfg = self.store.config.upload
        device_id = self.store.config.device_id
        self.status, self.current, self.bytes_sent = "uploading", d.name, 0
        t0 = time.monotonic()
        progress_file = d / PROGRESS
        try:
            done: dict[str, str] = json.loads(progress_file.read_text()) if progress_file.exists() else {}
        except Exception:
            done = {}
        # dotfiles (.complete, .uploaded, .upload_progress) are local bookkeeping, not session data
        files = sorted(p for p in d.rglob("*") if p.is_file() and not p.name.startswith("."))
        base = f"{cfg.url.rstrip('/')}/api/v1/sessions/{quote(d.name)}"
        headers = {"Authorization": f"Bearer {cfg.token}", "X-Device-Id": device_id}
        manifest: dict[str, str] = {}
        total = 0
        try:
            with httpx.Client(timeout=cfg.timeout_s, verify=cfg.verify_tls, headers=headers,
                              http2=False) as client:
                for p in files:
                    rel = p.relative_to(d).as_posix()
                    sha = done.get(rel) or _sha256(p)
                    manifest[rel] = sha
                    size = p.stat().st_size
                    total += size
                    if rel in done:
                        continue
                    with open(p, "rb") as f:
                        r = client.put(f"{base}/files/{quote(rel)}", content=f,
                                       headers={"X-Sha256": sha, "Content-Length": str(size)})
                    r.raise_for_status()
                    done[rel] = sha
                    self.bytes_sent += size
                    if len(done) % 20 == 0:
                        progress_file.write_text(json.dumps(done))
                progress_file.write_text(json.dumps(done))
                r = client.post(f"{base}/commit", json={"device_id": device_id, "files": manifest})
                if r.status_code == 409:  # server lost staged files -> start over next time
                    progress_file.unlink(missing_ok=True)
                r.raise_for_status()
        except Exception as e:
            msg = str(e)
            if isinstance(e, httpx.HTTPStatusError):
                msg = f"HTTP {e.response.status_code}: {e.response.text[:200]}"
            self.status, self.last_error, self.current = "error", f"{d.name}: {msg}", None
            log.warning("upload of %s failed: %s", d.name, msg)
            return False
        dt = time.monotonic() - t0
        (d / UPLOADED).write_text(json.dumps({"at": time.time(), "files": len(manifest), "bytes": total}))
        progress_file.unlink(missing_ok=True)
        self.last_upload = {"session_id": d.name, "bytes": total, "seconds": round(dt, 2),
                            "mbps": round(self.bytes_sent * 8 / 1e6 / max(dt, 1e-6), 1), "at": time.time()}
        self.uploaded_total += 1
        self.status, self.last_error, self.current = "idle", None, None
        log.info("uploaded %s (%d files, %.1f MB in %.1fs)", d.name, len(manifest), total / 1e6, dt)
        return True
