"""Read-only web UI for browsing archived capture sessions.

Routes (protected by Traefik basic auth, see compose.yaml):
  GET /                              session list (filter by device / day)
  GET /s/{device}/{day}/{sid}        session detail: metadata, trigger image + boxes, score timeline,
                                     frame gallery, configuration used
  GET /files/{path}                  raw archived file
  GET /thumb/{path}?w=360            cached JPEG thumbnail
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

DATA = Path(os.environ.get("DATA_DIR", "/data"))
THUMBS = DATA / ".thumbs"
SUMMARY = ".summary.json"
SUMMARY_VERSION = 2
router = APIRouter()
e = html.escape


# ---------------------------------------------------------------------------- data
def _resolve(rel: str) -> Path:
    p = (DATA / rel).resolve()
    if DATA.resolve() not in p.parents or any(part.startswith(".") for part in Path(rel).parts):
        raise HTTPException(404)
    if not p.is_file():
        raise HTTPException(404)
    return p


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def _session_dirs() -> list[Path]:
    return sorted(DATA.glob("*/*/*/.manifest.json"), key=lambda m: m.parent.name, reverse=True)


def summarize(d: Path) -> dict:
    """Per-session summary, cached next to the session (sessions are immutable once committed)."""
    cache = d / SUMMARY
    if cache.exists():
        try:
            s = json.loads(cache.read_text())
            if s.get("v") == SUMMARY_VERSION:
                return s
        except ValueError:
            pass
    manifest = json.loads((d / ".manifest.json").read_text())
    meta = json.loads((d / "session.json").read_text()) if (d / "session.json").exists() else {}
    cfg = meta.get("config", {})
    det_cfg = cfg.get("detector", {})
    trig_labels = set(det_cfg.get("trigger_labels", ["left_hand", "right_hand"]))
    conf = det_cfg.get("confidence", 0.5)
    dets = _jsonl(d / "detections.jsonl")
    frames = _jsonl(d / "frames.jsonl")
    max_score: dict[str, float] = {}
    hand_inferences = 0
    for r in dets:
        hit = False
        for x in r.get("detections", []):
            max_score[x["label"]] = max(max_score.get(x["label"], 0.0), x["score"])
            hit |= x["label"] in trig_labels and x["score"] >= conf
        hand_inferences += hit
    eff_fps = None
    if len(frames) > 1:
        span = frames[-1]["t_wall"] - frames[0]["t_wall"]
        eff_fps = round((len(frames) - 1) / span, 2) if span > 0 else None
    frame_files = sorted(f for f in manifest["files"] if f.startswith("frames/"))
    s = {
        "v": SUMMARY_VERSION,
        "rel": d.relative_to(DATA).as_posix(),
        "session_id": d.name, "device_id": manifest["device_id"],
        "received_utc": manifest.get("received_utc"),
        "started_utc": meta.get("started_utc"), "duration_s": meta.get("duration_s"),
        "reason": meta.get("reason"), "error": meta.get("error"),
        "frames": meta.get("frames", len(frame_files)), "skipped": meta.get("basler", {}).get("skipped"),
        "eff_fps": eff_fps, "bytes": manifest.get("bytes", 0),
        "inferences": len(dets), "hand_inferences": hand_inferences,
        "max_score": {k: round(v, 3) for k, v in sorted(max_score.items())},
        "trigger_mode": cfg.get("trigger", {}).get("mode"), "confidence": conf,
        "basler_fps": cfg.get("basler", {}).get("fps"),
        "save_format": cfg.get("basler", {}).get("save_format"),
        "trigger_img": "aicam_trigger.jpg" if "aicam_trigger.jpg" in manifest["files"] else None,
        "mid_frame": frame_files[len(frame_files) // 2] if frame_files else None,
    }
    try:
        cache.write_text(json.dumps(s))
    except OSError:
        pass
    return s


# ---------------------------------------------------------------------------- files
@router.get("/files/{rel:path}")
def files(rel: str):
    return FileResponse(_resolve(rel), headers={"Cache-Control": "private, max-age=86400"})


@router.get("/thumb/{rel:path}")
def thumb(rel: str, w: int = Query(360, ge=64, le=1600)):
    src = _resolve(rel)
    out = THUMBS / f"{w}" / rel
    out = out.with_suffix(".jpg")
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        from PIL import Image

        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im.draft("RGB", (w, w))  # fast JPEG downscale on decode
            im = im.convert("RGB")
            im.thumbnail((w, w * 4))
            im.save(out, "JPEG", quality=82)
    return FileResponse(out, headers={"Cache-Control": "private, max-age=86400"})


# ---------------------------------------------------------------------------- layout
CSS = """
:root{--bg:#f4f4f2;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e3e2de;--acc:#2a78d6;
 --s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--crit:#d03b3b;--good:#0ca30c}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#121211;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;
 --line:#383835;--acc:#3987e5;--s1:#3987e5;--s2:#d95926;--s3:#199e70}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
header{display:flex;gap:16px;align-items:center;padding:12px 20px;background:var(--surface);border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:16px;margin:0}header .crumb{color:var(--ink2)}
main{max-width:1400px;margin:auto;padding:16px 20px 40px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px;margin-bottom:16px;min-width:0}
.card h2{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--ink2);margin:0 0 10px}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fill,minmax(300px,1fr))}
.sess{display:block;color:inherit;background:var(--surface);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.sess:hover{border-color:var(--acc);text-decoration:none}
.thumbs{display:grid;grid-template-columns:1fr 1fr;gap:2px;background:var(--line)}
.thumbs img{width:100%;aspect-ratio:4/3;object-fit:cover;display:block;background:#000}
.sess .body{padding:10px 12px}.sess .title{font-weight:600;font-size:13px}.mut{color:var(--ink2)}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}.chip{font-size:11px;padding:1px 7px;border-radius:999px;border:1px solid var(--line);color:var(--ink2)}
.chip.err{border-color:var(--crit);color:var(--crit)}
.tiles{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(130px,1fr))}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.tile .v{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}.tile .k{font-size:12px;color:var(--ink2)}
.two{display:grid;gap:16px;grid-template-columns:minmax(0,1fr) minmax(0,1.3fr)}@media(max-width:900px){.two{grid-template-columns:1fr}}
dl{display:grid;grid-template-columns:max-content 1fr;gap:3px 14px;margin:0;font-size:13px}dt{color:var(--ink2)}dd{margin:0;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
.cfg{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}.cfg h3{font-size:13px;margin:0 0 6px}
.gallery{display:grid;gap:6px;grid-template-columns:repeat(auto-fill,minmax(150px,1fr))}
.gallery a{position:relative;display:block}.gallery img{width:100%;aspect-ratio:6/5;object-fit:cover;border-radius:4px;background:#000;display:block}
.gallery .roi{position:absolute;border:1.5px dashed #22c55e;pointer-events:auto}
.gallery span{position:absolute;left:4px;bottom:4px;font-size:11px;background:rgba(0,0,0,.6);color:#fff;padding:0 5px;border-radius:3px}
.trig{position:relative}.trig img{width:100%;display:block;border-radius:6px}.trig svg{position:absolute;inset:0;width:100%;height:100%}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:4px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--ink2);font-weight:500}.scroll{max-height:340px;overflow:auto}
form.filters{display:flex;gap:8px;flex-wrap:wrap;align-items:center}select,input,button{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--ink)}
.legend{display:flex;gap:14px;font-size:12px;color:var(--ink2);margin-bottom:6px;flex-wrap:wrap}.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:5px}
.chart{position:relative}.chart svg{width:100%;height:260px;display:block}.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;white-space:nowrap}
details summary{cursor:pointer;color:var(--ink2)}pre{font-size:11px;overflow:auto;max-height:400px}
"""


def page(title: str, crumb: str, body: str, script: str = "") -> HTMLResponse:
    return HTMLResponse(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(title)}</title><style>{CSS}</style></head>
<body><header><h1><a href="/" style="color:inherit">Capture sessions</a></h1><span class="crumb">{crumb}</span></header>
<main>{body}</main>
<script>
document.querySelectorAll('time[data-utc]').forEach(t=>{{const d=new Date(t.dataset.utc);if(!isNaN(d))t.textContent=d.toLocaleString();t.title=t.dataset.utc}});
{script}
</script></body></html>""")


def _mb(b: int) -> str:
    return f"{b / 1e9:.2f} GB" if b >= 1e9 else f"{b / 1e6:.1f} MB"


def _fmt(v, nd=2) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))
    return str(v)


# ---------------------------------------------------------------------------- index
@router.get("/", response_class=HTMLResponse)
def index(device: str = "", day: str = "", limit: int = Query(120, ge=1, le=2000)):
    manifests = _session_dirs()
    devices = sorted({m.parent.parent.parent.name for m in manifests})
    days = sorted({m.parent.parent.name for m in manifests}, reverse=True)
    sel = [m.parent for m in manifests
           if (not device or m.parent.parent.parent.name == device) and (not day or m.parent.parent.name == day)]
    total_bytes = 0
    cards = []
    for d in sel[:limit]:
        s = summarize(d)
        total_bytes += s["bytes"]
        thumbs = "".join(
            f'<img loading="lazy" src="/thumb/{e(s["rel"])}/{e(f)}?w=360" alt="{e(alt)}">' if f else '<img alt="">'
            for f, alt in ((s["trigger_img"], "AI camera at trigger"), (s["mid_frame"], "Basler frame")))
        hand = max((v for k, v in s["max_score"].items() if "hand" in k), default=None)
        chips = [f'{e(s["reason"] or "?")}', f'{e(s["trigger_mode"] or "?")}',
                 f'conf ≥ {_fmt(s["confidence"])}', f'{_fmt(s["basler_fps"])} fps {e(s["save_format"] or "")}']
        chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
        if s["error"]:
            chip_html += '<span class="chip err">error</span>'
        if s.get("skipped"):
            chip_html += f'<span class="chip err">{s["skipped"]} skipped</span>'
        cards.append(f"""<a class="sess" href="/s/{e(s['rel'])}"><div class="thumbs">{thumbs}</div><div class="body">
<div class="title"><time data-utc="{e(s['started_utc'] or '')}">{e(s['session_id'])}</time></div>
<div class="mut">{e(s['device_id'])} · {s['frames']} frames · {_fmt(s['duration_s'])} s · {_mb(s['bytes'])}
 · best hand {_fmt(hand, 2)}</div><div class="chips">{chip_html}</div></div></a>""")
    opts = lambda items, cur: "".join(  # noqa: E731
        f'<option value="{e(i)}"{" selected" if i == cur else ""}>{e(i) or "all"}</option>' for i in ["", *items])
    body = f"""<div class="card"><form class="filters" method="get">
<label>Device <select name="device" onchange="this.form.submit()">{opts(devices, device)}</select></label>
<label>Day <select name="day" onchange="this.form.submit()">{opts(days, day)}</select></label>
<span class="mut">{len(sel)} session(s){f", showing {limit}" if len(sel) > limit else ""} · {_mb(total_bytes)} shown</span>
</form></div>
<div class="grid">{''.join(cards) or '<p class="mut">No sessions yet.</p>'}</div>"""
    return page("Capture sessions", "", body)


# ---------------------------------------------------------------------------- detail
def _dl(d: dict, keys: list[str] | None = None) -> str:
    items = d.items() if keys is None else ((k, d.get(k)) for k in keys)
    return "<dl>" + "".join(
        f"<dt>{e(str(k))}</dt><dd>{e(', '.join(map(str, v)) if isinstance(v, list) else _fmt(v, 3))}</dd>"
        for k, v in items) + "</dl>"


@router.get("/s/{device}/{day}/{sid}", response_class=HTMLResponse)
def session_page(device: str, day: str, sid: str):
    d = DATA / device / day / sid
    if any(p.startswith(".") for p in (device, day, sid)) or not (d / ".manifest.json").exists():
        raise HTTPException(404)
    s = summarize(d)
    rel = s["rel"]
    meta = json.loads((d / "session.json").read_text()) if (d / "session.json").exists() else {}
    cfg = meta.get("config", {})
    bas = meta.get("basler", {})
    dets = _jsonl(d / "detections.jsonl")
    frames = _jsonl(d / "frames.jsonl")
    manifest = json.loads((d / ".manifest.json").read_text())

    tiles = [("frames", s["frames"]), ("duration s", _fmt(s["duration_s"])),
             ("effective fps", _fmt(s["eff_fps"])), ("skipped frames", _fmt(s["skipped"])),
             ("size", _mb(s["bytes"])), ("inferences with hand", f'{s["hand_inferences"]} / {s["inferences"]}')]
    tiles += [(f"max {k}", _fmt(v)) for k, v in s["max_score"].items()]
    tiles_html = "".join(f'<div class="tile"><div class="v">{e(str(v))}</div><div class="k">{e(k)}</div></div>'
                         for k, v in tiles)

    # trigger image + the detections that were live at that moment (first record = trigger snapshot)
    trig = ""
    if s["trigger_img"]:
        conf = s["confidence"]
        labels = set(cfg.get("detector", {}).get("trigger_labels", []))
        rects = []
        placed: list[tuple[float, float]] = []  # label anchors, to stack labels of near-identical boxes
        for x in sorted(dets[0]["detections"] if dets else [], key=lambda x: -x["score"]):
            x0, y0, x1, y1 = x["box"]
            ly = max(y0 * 100 - 1, 3)
            while any(abs(px - x0 * 100) < 25 and abs(py - ly) < 3.4 for px, py in placed):
                ly += 3.6
            placed.append((x0 * 100, ly))
            col = {"left_hand": "var(--s1)", "right_hand": "var(--s2)", "face": "var(--s3)"}.get(x["label"], "#999")
            dash = "" if x["label"] in labels and x["score"] >= conf else ' stroke-dasharray="1.2 0.8"'
            rects.append(f'<rect x="{x0*100:.2f}" y="{y0*100:.2f}" width="{(x1-x0)*100:.2f}" height="{(y1-y0)*100:.2f}" '
                         f'fill="none" stroke="{col}" stroke-width="0.5"{dash} rx="0.6"><title>{e(x["label"])} '
                         f'{x["score"]:.2f}</title></rect>'
                         f'<text x="{x0*100+0.6:.2f}" y="{ly:.2f}" font-size="3" fill="#fff" '
                         f'stroke="#000" stroke-width="0.4" paint-order="stroke">{e(x["label"])} {x["score"]:.2f}</text>')
        trig = f"""<div class="card"><h2>AI camera at trigger</h2><div class="trig">
<img src="/files/{e(rel)}/aicam_trigger.jpg" alt="AI camera frame at the trigger moment">
<svg viewBox="0 0 100 100" preserveAspectRatio="none">{''.join(rects)}</svg></div>
<p class="mut" style="margin:6px 0 0;font-size:12px">Solid box = counted toward the trigger; dotted = below threshold or not a trigger class.</p></div>"""

    # timeline data for the chart
    t0 = frames[0]["t_wall"] if frames else (dets[0]["t_wall"] if dets else 0)
    label_set = sorted({x["label"] for r in dets for x in r["detections"]} | {"left_hand", "right_hand"})
    series = {lab: [] for lab in label_set}
    for r in dets:
        best: dict[str, float] = {}
        for x in r["detections"]:
            best[x["label"]] = max(best.get(x["label"], 0.0), x["score"])
        for lab in label_set:
            series[lab].append([round(r["t_wall"] - t0, 3), round(best.get(lab, 0.0), 3)])
    chart_data = {"series": series, "frames": [round(f["t_wall"] - t0, 3) for f in frames],
                  "threshold": s["confidence"]}

    det_rows = "".join(
        f"<tr><td>{r['t_wall'] - t0:+.2f}</td><td>{e(', '.join(f'{x['label']} {x['score']:.2f}' for x in r['detections']))}</td></tr>"
        for r in dets if r["detections"])

    frame_files = sorted(f for f in manifest["files"] if f.startswith("frames/"))
    by_file = {f.get("file"): f for f in frames}
    roi_div = ""
    if bas.get("auto_roi_enabled") and bas.get("auto_roi_norm"):
        rx, ry, rw, rh = bas["auto_roi_norm"]
        roi_div = (f'<i class="roi" style="left:{rx*100:.2f}%;top:{ry*100:.2f}%;width:{rw*100:.2f}%;height:{rh*100:.2f}%" '
                   f'title="auto exposure / white balance ROI"></i>')
    gallery = "".join(
        f'<a href="/files/{e(rel)}/{e(f)}" target="_blank"><img loading="lazy" src="/thumb/{e(rel)}/{e(f)}?w=300" '
        f'alt="{e(f)}">{roi_div}<span>#{i} {(by_file.get(Path(f).name, {}).get("t_wall", t0) - t0):+.2f}s</span></a>'
        for i, f in enumerate(frame_files))

    used = {k: bas.get(k) for k in ("model", "serial", "width", "height", "pixel_format", "exposure_us", "gain_db",
                                    "exposure_us_end", "gain_db_end", "fps_requested", "fps_resulting",
                                    "auto_roi_enabled", "auto_roi_px", "warmup_frames", "temperature_c", "frames",
                                    "skipped") if k in bas}
    roi_cfg = cfg.get("basler", {}).get("auto_roi")
    cfg_html = "".join(f"<div><h3>{e(title)}</h3>{_dl(block)}</div>" for title, block in (
        ("Trigger", cfg.get("trigger", {})), ("Detector", cfg.get("detector", {})),
        ("Basler (configured)", {k: v for k, v in cfg.get("basler", {}).items() if k != "auto_roi"}),
        ("Basler auto ROI (configured)", roi_cfg or {}), ("Basler (actually used)", used),
        ("Storage", cfg.get("storage", {}))) if block)
    info = {"session": sid, "device": s["device_id"], "hostname": meta.get("hostname"), "reason": s["reason"],
            "started": meta.get("started_utc"), "ended": meta.get("ended_utc"), "received": s["received_utc"],
            "error": s["error"] or "none", "files": len(manifest["files"]), "path": rel}

    body = f"""<div class="tiles" style="margin-bottom:16px">{tiles_html}</div>
<div class="two">{trig or '<div></div>'}
<div class="card"><h2>Detection scores during the session</h2>
<div class="legend" id="legend"></div><div class="chart" id="chart"></div>
<p class="mut" style="margin:6px 0 0;font-size:12px">Best score per class for each on-sensor inference. Dashed line = trigger
threshold. Ticks along the bottom = Basler frames.</p></div></div>
<div class="card"><h2>Session</h2>{_dl(info)}</div>
<div class="card"><h2>Basler frames ({len(frame_files)})</h2>{'<p class="mut" style="margin:0 0 8px;font-size:12px">Dashed green box = auto exposure / white balance ROI.</p>' if roi_div else ''}<div class="gallery">{gallery}</div></div>
<div class="card"><h2>Configuration at capture time</h2><div class="cfg">{cfg_html}</div></div>
<div class="card"><h2>Detections ({sum(1 for r in dets if r['detections'])} inferences with detections)</h2>
<div class="scroll"><table><thead><tr><th>t (s)</th><th>detections</th></tr></thead><tbody>{det_rows}</tbody></table></div></div>
<div class="card"><details><summary>Raw session.json</summary><pre>{e(json.dumps(meta, indent=2))}</pre></details></div>"""
    script = "const DATA=" + json.dumps(chart_data) + ";\n" + CHART_JS
    crumb = f'› {e(s["device_id"])} › <time data-utc="{e(s["started_utc"] or "")}">{e(sid)}</time>'
    return page(sid, crumb, body, script)


CHART_JS = r"""
(function(){
 const el=document.getElementById('chart'),leg=document.getElementById('legend');
 const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
 const colors={left_hand:'--s1',right_hand:'--s2',face:'--s3'};
 const names=Object.keys(DATA.series).sort((a,b)=>(a in colors?0:1)-(b in colors?0:1));
 leg.innerHTML=names.map(n=>`<span><i style="background:var(${colors[n]||'--ink2'})"></i>${n.replace('_',' ')}</span>`).join('')
   +`<span><i style="background:none;border-top:2px dashed var(--ink2);height:0"></i>threshold ${DATA.threshold}</span>`;
 const all=names.flatMap(n=>DATA.series[n].map(p=>p[0])).concat(DATA.frames);
 if(!all.length){el.innerHTML='<p class="mut">No detection data.</p>';return}
 const W=el.clientWidth||700,H=260,m={l:36,r:12,t:10,b:34};
 const xmin=Math.min(0,...all),xmax=Math.max(...all,xmin+0.1);
 const X=t=>m.l+(t-xmin)/(xmax-xmin)*(W-m.l-m.r),Y=v=>m.t+(1-v)*(H-m.t-m.b-12);
 const ns='http://www.w3.org/2000/svg';let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Detection score over time">`;
 for(const v of [0,.25,.5,.75,1]){s+=`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)" stroke-width="1"/>`
   +`<text x="${m.l-6}" y="${Y(v)+4}" font-size="11" text-anchor="end" fill="var(--ink2)">${v}</text>`}
 const step=Math.max(0.5,Math.ceil((xmax-xmin)/8*2)/2);
 for(let t=Math.ceil(xmin/step)*step;t<=xmax;t+=step){s+=`<text x="${X(t)}" y="${H-6}" font-size="11" text-anchor="middle" fill="var(--ink2)">${+t.toFixed(1)}s</text>`}
 s+=`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(DATA.threshold)}" y2="${Y(DATA.threshold)}" stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="5 4"/>`;
 const fy=H-m.b+2;for(const t of DATA.frames)s+=`<line x1="${X(t)}" x2="${X(t)}" y1="${fy}" y2="${fy+8}" stroke="var(--ink2)" stroke-width="1"/>`;
 s+=`<text x="${W-m.r}" y="${fy-3}" font-size="10" text-anchor="end" fill="var(--ink2)">Basler frames</text>`;
 for(const n of names){const pts=DATA.series[n];if(!pts.length)continue;
   s+=`<path d="${pts.map((p,i)=>(i?'L':'M')+X(p[0]).toFixed(1)+','+Y(p[1]).toFixed(1)).join('')}" fill="none" stroke="var(${colors[n]||'--ink2'})" stroke-width="2" stroke-linejoin="round"/>`}
 s+=`<line id="xh" y1="${m.t}" y2="${H-m.b}" stroke="var(--ink2)" stroke-width="1" visibility="hidden"/>`;
 s+=`<rect x="${m.l}" y="0" width="${W-m.l-m.r}" height="${H}" fill="transparent" id="hit"/></svg><div class="tip" id="tip"></div>`;
 el.innerHTML=s;const tip=el.querySelector('#tip'),xh=el.querySelector('#xh'),svg=el.querySelector('svg');
 const ref=DATA.series[names[0]]||[];
 el.querySelector('#hit').addEventListener('mousemove',ev=>{const r=svg.getBoundingClientRect();const px=(ev.clientX-r.left)*W/r.width;
   const t=xmin+(px-m.l)/(W-m.l-m.r)*(xmax-xmin);if(!ref.length)return;let i=0,b=1e9;ref.forEach((p,j)=>{const d=Math.abs(p[0]-t);if(d<b){b=d;i=j}});
   const tt=ref[i][0];xh.setAttribute('x1',X(tt));xh.setAttribute('x2',X(tt));xh.setAttribute('visibility','visible');
   tip.innerHTML=`<b>${tt.toFixed(2)} s</b><br>`+names.map(n=>`<i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:var(${colors[n]||'--ink2'});margin-right:5px"></i>${n.replace('_',' ')}: ${(DATA.series[n][i]||[0,0])[1].toFixed(2)}`).join('<br>');
   tip.style.display='block';const lx=X(tt)*r.width/W;tip.style.left=Math.min(lx+12,r.width-tip.offsetWidth-4)+'px';tip.style.top='10px'});
 el.querySelector('#hit').addEventListener('mouseleave',()=>{tip.style.display='none';xh.setAttribute('visibility','hidden')});
})();
"""
