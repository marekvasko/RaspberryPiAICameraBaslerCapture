"""Ingest server: receives capture sessions from Pi devices over HTTPS.

  PUT  /api/v1/sessions/{sid}/files/{relpath}   (X-Sha256 header)  -> staged in DATA/.incoming/{sid}/
  POST /api/v1/sessions/{sid}/commit            {"device_id", "files": {relpath: sha256}}
       -> verified, then atomically moved to DATA/{device_id}/{YYYY-MM-DD}/{sid}/
  GET  /api/v1/sessions                          list archived sessions
  GET  /healthz
Auth: `Authorization: Bearer <token>`; tokens in INGEST_TOKENS (comma separated, optionally `device:token`).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

from browse import router as browse_router

DATA = Path(os.environ.get("DATA_DIR", "/data"))
INCOMING = DATA / ".incoming"
SID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
DEVICE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")


def _tokens() -> dict[str, str | None]:
    """token -> allowed device id (None = any device)."""
    out: dict[str, str | None] = {}
    for item in filter(None, (t.strip() for t in os.environ.get("INGEST_TOKENS", "").split(","))):
        dev, _, tok = item.rpartition(":")
        out[tok] = dev or None
    return out


TOKENS = _tokens()
app = FastAPI(title="Pi capture ingest")
app.include_router(browse_router)


def auth(authorization: str = Header(""), x_device_id: str = Header("")) -> str:
    tok = authorization.removeprefix("Bearer ").strip()
    if not tok or tok not in TOKENS:
        raise HTTPException(401, "invalid token")
    allowed = TOKENS[tok]
    if allowed and x_device_id != allowed:
        raise HTTPException(403, "token not valid for this device")
    if not DEVICE_RE.match(x_device_id or ""):
        raise HTTPException(400, "missing/invalid X-Device-Id")
    return x_device_id


def _check_sid(sid: str) -> None:
    if not SID_RE.match(sid):
        raise HTTPException(400, "invalid session id")


def _safe_rel(rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or not rel or len(rel) > 512 or rel.startswith("."):
        raise HTTPException(400, "invalid file path")
    return p


def _archive_dir(device: str, sid: str) -> Path:
    # session ids look like <device>_<YYYYmmddTHHMMSS>_<ms>; fall back to today's date
    m = re.search(r"_(\d{4})(\d{2})(\d{2})T", sid)
    day = "-".join(m.groups()) if m else datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return DATA / device / day / sid


@app.get("/healthz")
def healthz():
    return {"ok": True, "free_gb": round(shutil.disk_usage(DATA).free / 1e9, 1)}


@app.put("/api/v1/sessions/{sid}/files/{rel:path}")
async def put_file(sid: str, rel: str, request: Request, device: str = Depends(auth),
                   x_sha256: str = Header("")):
    _check_sid(sid)
    relp = _safe_rel(rel)
    dest = INCOMING / device / sid / relp
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.part")
    h = hashlib.sha256()
    size = 0
    with open(tmp, "wb") as f:
        async for chunk in request.stream():
            h.update(chunk)
            f.write(chunk)
            size += len(chunk)
    digest = h.hexdigest()
    if x_sha256 and x_sha256 != digest:
        tmp.unlink(missing_ok=True)
        raise HTTPException(422, f"sha256 mismatch: got {digest}")
    os.replace(tmp, dest)
    return {"path": rel, "bytes": size, "sha256": digest}


class Commit(BaseModel):
    device_id: str
    files: dict[str, str]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@app.post("/api/v1/sessions/{sid}/commit")
def commit(sid: str, body: Commit, device: str = Depends(auth)):
    _check_sid(sid)
    final = _archive_dir(device, sid)
    manifest_path = final / ".manifest.json"
    if final.exists() and manifest_path.exists():  # idempotent re-commit
        if json.loads(manifest_path.read_text())["files"] == body.files:
            return {"status": "already_committed", "path": str(final.relative_to(DATA))}
        raise HTTPException(409, "session already committed with a different manifest")
    staging = INCOMING / device / sid
    missing, bad = [], []
    for rel, sha in body.files.items():
        p = staging / _safe_rel(rel)
        if not p.exists():
            missing.append(rel)
        elif _sha(p) != sha:
            bad.append(rel)
    if missing or bad:
        for rel in bad:
            (staging / rel).unlink(missing_ok=True)
        raise HTTPException(409, {"missing": missing[:20], "corrupt": bad[:20],
                                  "n_missing": len(missing), "n_corrupt": len(bad)})
    total = sum((staging / r).stat().st_size for r in body.files)
    (staging / ".manifest.json").write_text(json.dumps({
        "session_id": sid, "device_id": device, "received_utc": datetime.now(timezone.utc).isoformat(),
        "bytes": total, "files": body.files}, indent=1))
    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, final)
    return {"status": "committed", "path": str(final.relative_to(DATA)), "files": len(body.files),
            "bytes": total}


@app.get("/api/v1/sessions")
def list_sessions(device: str = Depends(auth), limit: int = 100):
    items = []
    for m in DATA.glob("*/*/*/.manifest.json"):
        items.append((m.stat().st_mtime, m))
    items.sort(reverse=True)
    out = []
    for _, m in items[:limit]:
        d = json.loads(m.read_text())
        out.append({k: d[k] for k in ("session_id", "device_id", "received_utc", "bytes")} |
                   {"files": len(d["files"]), "path": str(m.parent.relative_to(DATA))})
    return out


@app.on_event("startup")
def _startup() -> None:
    INCOMING.mkdir(parents=True, exist_ok=True)
    # drop stale partial uploads older than 7 days
    cutoff = time.time() - 7 * 86400
    for d in INCOMING.glob("*/*"):
        if d.is_dir() and d.stat().st_mtime < cutoff:
            shutil.rmtree(d, ignore_errors=True)
