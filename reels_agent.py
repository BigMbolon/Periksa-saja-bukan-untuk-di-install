#!/usr/bin/env python3
"""
reels_agent.py - edit, (re)generate and auto-post Reels, built to be driven by an AI agent.

Principles
  * Real footage is the base. Generative AI (Kling) is optional, only for B-roll clips.
  * Every command prints ONE JSON document on stdout ({"ok": true, ...} or {"ok": false, "error": ...});
    logs go to stderr. An agent can parse the result and decide the next step.
  * Declarative project spec (JSON) -> `render` creates version N, `regenerate` re-renders with
    overrides (--set a.b=value). Expensive stages are cached, so only what changed is recomputed.
  * Posting is gated: nothing is published without --confirm, and there is a local daily cap.

Agent playbook
  1. python reels_agent.py doctor                          # what is available?
  2. python reels_agent.py init-spec > spec.json           # edit the spec (input, sections you want)
  3. python reels_agent.py render spec.json                # -> projects/<name>/v001/final.mp4
  4. (inspect result / ask human) then tweak:
     python reels_agent.py regenerate <name> --set captions.font_size=90 --set text.headline="New hook"
  5. python reels_agent.py post --project <name> --confirm # publish to a Facebook Page as a Reel

Tools (each also usable on its own): probe, transcribe, suggest-meta, clean-audio, remove-voice,
mute, remove-bg, remove-object, voiceover, broll, render, regenerate, versions, post.

Cloud keys are all optional (see .env.example in --help of `doctor`). Free/local path:
FFmpeg + faster-whisper + rembg + OpenCV + demucs + Ollama (for titles).
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

# --------------------------------------------------------------------------- basics


class AgentError(Exception):
    def __init__(self, msg: str, hint: str | None = None):
        super().__init__(msg)
        self.hint = hint


def log(*a):
    print("[reels-agent]", *a, file=sys.stderr, flush=True)


def load_env():
    for p in (Path.cwd() / ".env", Path(__file__).resolve().with_name(".env")):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def env(name, default=None, required=False, hint=None):
    v = os.environ.get(name, default)
    if required and not v:
        raise AgentError(f"Missing environment variable {name}", hint or f"Set {name} in .env")
    return v


def run(cmd, cwd=None):
    cmd = [str(c) for c in cmd]
    log("$", " ".join(cmd)[:300])
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    except FileNotFoundError:
        raise AgentError(f"Command not found: {cmd[0]}", "Install it and make sure it is on PATH (FFmpeg: https://ffmpeg.org)")
    if p.returncode != 0:
        raise AgentError(f"{cmd[0]} failed (exit {p.returncode}): {p.stderr.strip()[-800:]}")
    return p.stdout


def ffmpeg(*args, cwd=None):
    return run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], cwd=cwd)


def probe(path) -> dict:
    path = str(path)
    if not Path(path).exists():
        raise AgentError(f"File not found: {path}")
    d = json.loads(run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path]))
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), None)
    if not v:
        raise AgentError(f"No video stream in {path}")
    num, _, den = (v.get("r_frame_rate") or "30/1").partition("/")
    try:
        fps = float(num) / float(den or 1)
    except ZeroDivisionError:
        fps = 30.0
    return {
        "width": v["width"], "height": v["height"], "fps": round(fps, 3),
        "duration": round(float(d["format"].get("duration") or v.get("duration") or 0), 3),
        "has_audio": any(s["codec_type"] == "audio" for s in d["streams"]),
        "codec": v.get("codec_name"),
    }


def fkey(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, (str, Path)) and len(str(p)) < 1000 and Path(str(p)).exists():
            rp = Path(str(p))
            st = rp.stat()
            h.update(f"{rp.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode())
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:12]


def ff_path(p) -> str:
    """Escape a path for use inside single quotes in an ffmpeg filter option."""
    return str(p).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def find_font(custom=None) -> str:
    cands = [custom] if custom else []
    cands += [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for c in cands:
        if c and Path(c).exists():
            return str(c)
    raise AgentError("No font file found for text overlay", "Set text.font_file to a .ttf path")


def require(module: str, pip: str | None = None):
    try:
        return __import__(module)
    except ImportError:
        raise AgentError(f"Python package '{module}' is not installed", f"pip install {pip or module}")


def http():
    return require("requests")


# --------------------------------------------------------------------------- frame pipe (bg removal, inpaint)


def process_frames(src, dst, fn, max_seconds=None):
    """Decode src to raw RGB frames, apply fn(frame, idx, t) -> frame, re-encode, keep original audio."""
    np = require("numpy")
    info = probe(src)
    w, h, fps = info["width"], info["height"], info["fps"]
    tmp = Path(str(dst) + ".video.mp4")
    dec_cmd = ["ffmpeg", "-v", "error", "-i", str(src)]
    if max_seconds:
        dec_cmd += ["-t", str(max_seconds)]
    dec_cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    enc_cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
               "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", str(tmp)]
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size, idx = w * h * 3, 0
    try:
        while True:
            buf = dec.stdout.read(size)
            if not buf or len(buf) < size:
                break
            frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            out = fn(frame, idx, idx / fps)
            enc.stdin.write(np.ascontiguousarray(out, dtype=np.uint8).tobytes())
            idx += 1
            if idx % 60 == 0:
                log(f"processed {idx} frames")
    finally:
        enc.stdin.close()
        enc.wait()
        dec.stdout.close()
        dec.wait()
    if enc.returncode != 0 or idx == 0:
        raise AgentError("Frame processing failed (no frames written)")
    ffmpeg("-i", tmp, "-i", src, "-map", "0:v", "-map", "1:a?", "-c", "copy", "-shortest", dst)
    tmp.unlink(missing_ok=True)


def hex_rgb(c: str):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def make_bg_fn(w, h, cfg):
    np = require("numpy")
    rembg = require("rembg")
    from PIL import Image, ImageFilter, ImageOps
    session = rembg.new_session(cfg["model"])
    static = None
    if cfg["mode"] == "color":
        static = np.full((h, w, 3), hex_rgb(cfg["color"]), np.uint8)
    elif cfg["mode"] == "image":
        static = np.asarray(ImageOps.fit(Image.open(cfg["image"]).convert("RGB"), (w, h)))
    elif cfg["mode"] != "blur":
        raise AgentError(f"background.mode must be blur|color|image, got {cfg['mode']}")
    state = {"prev": None}
    smooth = float(cfg.get("smooth", 0.5))

    def fn(frame, idx, t):
        img = Image.fromarray(frame)
        m = np.asarray(rembg.remove(img, session=session, only_mask=True), dtype=np.float32) / 255.0
        if state["prev"] is not None and smooth > 0:  # temporal smoothing reduces mask flicker
            m = (1 - smooth) * m + smooth * state["prev"]
        state["prev"] = m
        bg = static if static is not None else np.asarray(img.filter(ImageFilter.GaussianBlur(35)))
        m3 = m[..., None]
        return (frame * m3 + bg * (1 - m3)).astype(np.uint8)
    return fn


def abs_box(b, w, h):
    x, y, bw, bh = (b[k] for k in ("x", "y", "w", "h"))
    if all(isinstance(v, float) and v <= 1 for v in (x, y, bw, bh)):  # fractions of the frame
        x, y, bw, bh = int(x * w), int(y * h), int(bw * w), int(bh * h)
    x, y = max(1, int(x)), max(1, int(y))
    bw, bh = min(int(bw), w - x - 1), min(int(bh), h - y - 1)
    if bw < 2 or bh < 2:
        raise AgentError(f"Invalid object box {b}")
    return x, y, bw, bh


def make_inpaint_fn(w, h, boxes):
    np = require("numpy")
    cv2 = require("cv2", "opencv-python-headless")
    masks = []
    for b in boxes:
        x, y, bw, bh = abs_box(b, w, h)
        m = np.zeros((h, w), np.uint8)
        m[y:y + bh, x:x + bw] = 255
        masks.append((b.get("start"), b.get("end"), m))

    def fn(frame, idx, t):
        out = frame
        for s, e, m in masks:
            if (s is None or t >= s) and (e is None or t <= e):
                bgr = cv2.cvtColor(np.ascontiguousarray(out), cv2.COLOR_RGB2BGR)
                out = cv2.cvtColor(cv2.inpaint(bgr, m, 5, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB)
        return out
    return fn


# --------------------------------------------------------------------------- video stages


def stage_normalize(src, dst, fmt, trim):
    W, H, fps = fmt["width"], fmt["height"], fmt["fps"]
    info = probe(src)
    if fmt.get("fit", "crop") == "blur":
        fc = (f"[0:v]split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=30:5[bg];"
              f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,fps={fps}[v]")
    else:
        fc = f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,fps={fps}[v]"
    args = ["-i", src]
    amap = "0:a"
    if not info["has_audio"]:  # always give downstream stages an audio track
        args += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        amap = "1:a"
    args += ["-filter_complex", fc, "-map", "[v]", "-map", amap]
    if trim:
        if trim.get("start") is not None:
            args += ["-ss", str(trim["start"])]
        if trim.get("end") is not None:
            args += ["-to", str(trim["end"])]
    args += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000",
             "-ac", "2", "-b:a", "192k", "-shortest", dst]
    ffmpeg(*args)


def stage_delogo(src, dst, boxes):
    info = probe(src)
    fl = []
    for b in boxes:
        x, y, w, h = abs_box(b, info["width"], info["height"])
        f = f"delogo=x={x}:y={y}:w={w}:h={h}"
        if b.get("start") is not None or b.get("end") is not None:
            f += f":enable='between(t,{b.get('start') or 0},{b.get('end') if b.get('end') is not None else 1e9})'"
        fl.append(f)
    ffmpeg("-i", src, "-vf", ",".join(fl), "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy", dst)


def piecewise(points, var, ease="linear"):
    """Build an ffmpeg expression that interpolates [(t, value), ...] over variable `var`."""
    points = sorted(points)
    if len(points) == 1:
        return f"{points[0][1]}"
    expr = f"{points[-1][1]}"
    for (t0, v0), (t1, v1) in reversed(list(zip(points, points[1:]))):
        if t1 == t0:
            continue
        u = f"(({var}-{t0})/({t1}-{t0}))"
        if ease == "smooth":
            u = f"({u}*{u}*(3-2*{u}))"
        expr = f"if(lt({var},{t1}),{v0}+({v1}-{v0})*{u},{expr})"
    return f"if(lt({var},{points[0][0]}),{points[0][1]},{expr})"


def keyframe_points(cfg, duration):
    if cfg.get("points"):
        return [(float(p["t"]), float(p.get("zoom", 1)), float(p.get("cx", .5)), float(p.get("cy", .5))) for p in cfg["points"]]
    s = float(cfg.get("strength", 0.15))
    d = max(duration, 0.1)
    presets = {
        "push_in": [(0, 1, .5, .5), (d, 1 + s, .5, .5)],
        "pull_out": [(0, 1 + s, .5, .5), (d, 1, .5, .5)],
        "pan_right": [(0, 1 + s, .5 - s / 2, .5), (d, 1 + s, .5 + s / 2, .5)],
        "pan_left": [(0, 1 + s, .5 + s / 2, .5), (d, 1 + s, .5 - s / 2, .5)],
    }
    if cfg.get("preset") not in presets:
        raise AgentError("keyframes needs 'points' or preset in " + "|".join(presets))
    return presets[cfg["preset"]]


def stage_keyframes(src, dst, cfg, fmt):
    info = probe(src)
    W, H, fps = info["width"], info["height"], fmt["fps"]
    pts = keyframe_points(cfg, info["duration"])
    ease = cfg.get("ease", "smooth")
    T = f"(on/{fps})"
    z = piecewise([(t, zm) for t, zm, _, _ in pts], T, ease)
    cx = piecewise([(t, c) for t, _, c, _ in pts], T, ease)
    cy = piecewise([(t, c) for t, _, _, c in pts], T, ease)
    x = f"max(0,min(iw-iw/zoom,({cx})*iw-iw/zoom/2))"
    y = f"max(0,min(ih-ih/zoom,({cy})*ih-ih/zoom/2))"
    vf = f"scale={W * 2}:{H * 2}:flags=bicubic,zoompan=z='{z}':x='{x}':y='{y}':d=1:s={W}x{H}:fps={fps},setsar=1"
    ffmpeg("-i", src, "-vf", vf, "-map", "0:v", "-map", "0:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-c:a", "copy", dst)


# --------------------------------------------------------------------------- audio stages


def remux_audio(video, audio, dst):
    ffmpeg("-i", video, "-i", audio, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", dst)


def extract_audio(video, dst, rate=44100):
    ffmpeg("-i", video, "-vn", "-ac", "2", "-ar", str(rate), dst)


CLEAN_CHAIN = ("highpass=f=80,lowpass=f=14000,afftdn=nf=-28:nr=12,"
               "acompressor=threshold=-18dB:ratio=3:attack=5:release=80,loudnorm=I=-14:TP=-1.5:LRA=11")


def elevenlabs_isolate(audio_in, audio_out):
    r = http().post("https://api.elevenlabs.io/v1/audio-isolation",
                    headers={"xi-api-key": env("ELEVENLABS_API_KEY", required=True)},
                    files={"audio": open(audio_in, "rb")}, timeout=600)
    if r.status_code != 200:
        raise AgentError(f"ElevenLabs audio isolation failed: {r.status_code} {r.text[:300]}")
    Path(audio_out).write_bytes(r.content)


def stage_clean_audio(src, dst, cloud=False):
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        out = Path(td) / "clean.m4a"
        extract_audio(src, wav)
        source = wav
        if cloud:
            iso = Path(td) / "iso.mp3"
            elevenlabs_isolate(wav, iso)
            source = iso
        ffmpeg("-i", source, "-af", CLEAN_CHAIN, "-c:a", "aac", "-b:a", "192k", "-ar", "48000", out)
        remux_audio(src, out, dst)


def stage_remove_voice(src, dst, keep="music"):
    """Separate stems with demucs. keep='music' removes the voice; keep='voice' removes the music."""
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "mix.wav"
        extract_audio(src, wav)
        run([sys.executable, "-m", "demucs", "--two-stems=vocals", "--mp3", "-o", td, wav])
        stems = list(Path(td).glob("*/mix/"))
        if not stems:
            raise AgentError("demucs produced no output", "pip install demucs")
        pick = stems[0] / ("no_vocals.mp3" if keep == "music" else "vocals.mp3")
        remux_audio(src, pick, dst)


def stage_mute(src, dst):
    ffmpeg("-i", src, "-c:v", "copy", "-an", dst)


def stage_volume_keys(src, dst, points):
    expr = piecewise([(float(p["t"]), float(p["v"])) for p in points], "t", "linear")
    ffmpeg("-i", src, "-af", f"volume='{expr}':eval=frame", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", dst)


def tts_elevenlabs(text, out_mp3, voice_id=None, model=None, settings=None):
    voice_id = voice_id or env("ELEVENLABS_VOICE_ID", required=True, hint="Set ELEVENLABS_VOICE_ID or voiceover.voice_id")
    r = http().post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128",
        headers={"xi-api-key": env("ELEVENLABS_API_KEY", required=True), "Content-Type": "application/json"},
        json={"text": text, "model_id": model or env("ELEVENLABS_MODEL", "eleven_multilingual_v2"),
              "voice_settings": settings or {"stability": 0.5, "similarity_boost": 0.75}},
        timeout=300)
    if r.status_code != 200:
        raise AgentError(f"ElevenLabs TTS failed: {r.status_code} {r.text[:300]}")
    Path(out_mp3).write_bytes(r.content)


def stage_voiceover(src, dst, mp3, mode="mix", duck=True, vo_volume=1.0):
    vd, ad = probe(src)["duration"], float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp3]).strip() or 0)
    if ad > vd + 0.3:
        log(f"WARNING: voiceover ({ad:.1f}s) is longer than the video ({vd:.1f}s); it will be cut")
    if mode == "replace":
        fc = f"[1:a]volume={vo_volume}[a]"
    elif duck:
        fc = (f"[1:a]volume={vo_volume},asplit[vo][sc];[0:a][sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=300[d];"
              f"[d][vo]amix=inputs=2:duration=longest:dropout_transition=0,volume=2[a]")
    else:
        fc = f"[0:a]volume=0.3[b];[1:a]volume={vo_volume}[v];[b][v]amix=inputs=2:duration=longest,volume=2[a]"
    ffmpeg("-i", src, "-i", mp3, "-filter_complex", fc, "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac",
           "-b:a", "192k", "-ar", "48000", "-shortest", dst)


# --------------------------------------------------------------------------- Kling (optional generative B-roll)


def b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def kling_token() -> str:
    ak = env("KLING_ACCESS_KEY", required=True, hint="Create keys at the Kling developer console")
    sk = env("KLING_SECRET_KEY", required=True)
    now = int(time.time())
    head = b64u(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    body = b64u(json.dumps({"iss": ak, "exp": now + 1800, "nbf": now - 5}, separators=(",", ":")).encode())
    sig = hmac.new(sk.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest()
    return f"{head}.{body}.{b64u(sig)}"


def kling_text2video(prompt, out_path, duration=5, aspect="9:16", mode="std", model=None, timeout=900):
    base = env("KLING_API_BASE", "https://api.klingai.com")
    req = http()
    hdr = lambda: {"Authorization": f"Bearer {kling_token()}", "Content-Type": "application/json"}
    r = req.post(f"{base}/v1/videos/text2video", headers=hdr(), timeout=60, json={
        "model_name": model or env("KLING_MODEL", "kling-v2-5-turbo"), "prompt": prompt,
        "duration": str(duration), "aspect_ratio": aspect, "mode": mode})
    d = r.json()
    if r.status_code != 200 or d.get("code") not in (0, None):
        raise AgentError(f"Kling create failed: {r.status_code} {str(d)[:300]}",
                         "Check KLING_API_BASE (region), keys and account credits")
    task = d["data"]["task_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(10)
        q = req.get(f"{base}/v1/videos/text2video/{task}", headers=hdr(), timeout=60).json()
        st = q.get("data", {}).get("task_status")
        log(f"kling task {task}: {st}")
        if st == "succeed":
            url = q["data"]["task_result"]["videos"][0]["url"]
            Path(out_path).write_bytes(req.get(url, timeout=300).content)  # URLs are short-lived: download now
            return task
        if st == "failed":
            raise AgentError(f"Kling task failed: {q.get('data', {}).get('task_status_msg', q)}")
    raise AgentError("Kling task timed out", f"task_id={task}")


def normalize_clip_file(src, dst, fmt):
    stage_normalize(src, dst, fmt, None)


def concat_clips(clips, dst):
    args, parts = [], []
    for i, c in enumerate(clips):
        args += ["-i", c]
        parts.append(f"[{i}:v][{i}:a]")
    fc = "".join(parts) + f"concat=n={len(clips)}:v=1:a=1[v][a]"
    ffmpeg(*args, "-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", dst)


# --------------------------------------------------------------------------- transcription, captions, text


def do_transcribe(video, model="small", language=None, cache_dir: Path | None = None) -> dict:
    cpath = (cache_dir / f"transcript_{fkey(str(video), model, language)}.json") if cache_dir else None
    if cpath and cpath.exists():
        return json.loads(cpath.read_text(encoding="utf-8"))
    fw = require("faster_whisper", "faster-whisper")
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        ffmpeg("-i", video, "-vn", "-ac", "1", "-ar", "16000", wav)
        m = fw.WhisperModel(model, device="auto", compute_type="auto")
        segs, info = m.transcribe(str(wav), word_timestamps=True, language=language, vad_filter=True)
        words, texts = [], []
        for s in segs:
            texts.append(s.text.strip())
            for w in (s.words or []):
                words.append({"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word.strip()})
    res = {"language": info.language, "text": " ".join(texts).strip(), "words": words}
    if cpath:
        cpath.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


def hex_to_ass(c, alpha=0):
    c = c.lstrip("#")
    return f"&H{alpha:02X}{c[4:6]}{c[2:4]}{c[0:2]}".upper()


def ass_time(t):
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def build_ass(words, W, H, cfg) -> str:
    chunks, cur = [], []
    for w in words:
        if cur and (len(cur) >= cfg["max_words"] or w["start"] - cur[-1]["end"] > 0.7 or re.search(r"[.!?]$", cur[-1]["word"])):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    marg_v = int(H * cfg["margin_bottom_pct"])  # keep captions above the Reels UI zone (bottom ~35%)
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 2", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, "
        "StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{cfg['font']},{cfg['font_size']},{hex_to_ass(cfg['primary'])},{hex_to_ass(cfg['secondary'])},"
        f"{hex_to_ass(cfg['outline'])},&H64000000,-1,0,0,0,100,100,0,0,1,6,2,2,60,60,{marg_v},1", "",
        "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for ch in chunks:
        parts = []
        for i, w in enumerate(ch):
            nxt = ch[i + 1]["start"] if i + 1 < len(ch) else w["end"]
            txt = re.sub(r"[{}]", "", w["word"])
            txt = txt.upper() if cfg.get("uppercase") else txt
            parts.append(f"{{\\k{max(1, int(round((nxt - w['start']) * 100)))}}}{txt}")
        lines.append(f"Dialogue: 0,{ass_time(ch[0]['start'])},{ass_time(ch[-1]['end'] + 0.15)},Default,,0,0,0,,{' '.join(parts)}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- auto title / description


def llm_json(prompt: str) -> dict:
    """Claude API if ANTHROPIC_API_KEY is set, else local Ollama, else raise."""
    errors = []
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            r = http().post("https://api.anthropic.com/v1/messages", timeout=120,
                            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01", "content-type": "application/json"},
                            json={"model": env("CLAUDE_MODEL", "claude-sonnet-4-6"), "max_tokens": 600, "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            return extract_json(r.json()["content"][0]["text"])
        except Exception as e:  # fall through to the next provider
            errors.append(f"anthropic: {e}")
    try:
        r = http().post(env("OLLAMA_URL", "http://localhost:11434") + "/api/generate", timeout=180,
                        json={"model": env("OLLAMA_MODEL", "llama3"), "prompt": prompt, "stream": False, "format": "json"})
        r.raise_for_status()
        return extract_json(r.json()["response"])
    except Exception as e:
        errors.append(f"ollama: {e}")
    raise AgentError("No LLM available: " + "; ".join(errors))


def extract_json(text: str) -> dict:
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < 0:
        raise ValueError("no JSON in LLM output")
    return json.loads(text[a:b + 1])


def suggest_meta(transcript: str, hints: str = "") -> dict:
    prompt = (
        "You write metadata for a short vertical video (Facebook/Instagram Reel). Reply with ONLY a JSON object: "
        '{"title": string <=60 chars, "hook": string <=40 chars shown as on-screen text, "description": string <=280 chars, '
        '"hashtags": array of at most 5 strings without #}. Use the same language as the transcript. '
        "Be accurate to the transcript; no clickbait that the video does not deliver.\n"
        f"Extra instructions: {hints or 'none'}\nTranscript:\n{transcript[:6000] or '(no speech)'}")
    try:
        m = llm_json(prompt)
        return {"title": str(m.get("title", ""))[:100], "hook": str(m.get("hook", ""))[:60],
                "description": str(m.get("description", ""))[:400],
                "hashtags": [str(h).lstrip("#").replace(" ", "") for h in m.get("hashtags", [])][:5], "source": "llm"}
    except AgentError as e:
        log("WARNING:", e, "- using heuristic metadata")
        first = re.split(r"(?<=[.!?])\s", transcript.strip() or "My new reel")[0]
        return {"title": first[:60], "hook": first[:40], "description": transcript[:280], "hashtags": [], "source": "heuristic"}


# --------------------------------------------------------------------------- Facebook Reels


def graph_json(r):
    try:
        d = r.json()
    except ValueError:
        raise AgentError(f"Facebook returned non-JSON ({r.status_code}): {r.text[:200]}")
    if r.status_code >= 400 or "error" in d:
        e = d.get("error", d)
        raise AgentError(f"Facebook API error: {e.get('message', e)}", "Check token permissions/expiry and that the ID is a Page")
    return d


def fb_wait(video_id, token, phase, timeout, graph):
    t0, last = time.time(), None
    while time.time() - t0 < timeout:
        d = graph_json(http().get(f"{graph}/{video_id}", params={"fields": "status", "access_token": token}, timeout=60))
        st = d.get("status", {})
        last = st
        ph = (st.get(phase) or {}).get("status")
        if ph == "complete":
            return st
        if st.get("video_status") in ("error", "expired") or ph in ("error", "expired"):
            raise AgentError(f"Facebook reported failure in {phase}: {json.dumps(st)[:400]}")
        time.sleep(5)
    log(f"WARNING: timed out waiting for {phase}")
    return last


def fb_check_video(path):
    i = probe(path)
    problems = []
    if min(i["width"], i["height"]) < 540:
        problems.append("resolution below 540p (Facebook rejects it)")
    if i["duration"] < 3:
        problems.append("shorter than 3 seconds")
    if abs(i["width"] / i["height"] - 9 / 16) > 0.02:
        problems.append("not 9:16 (will be letterboxed)")
    return i, problems


def posts_log_path(root: Path):
    return root / "_posts.jsonl"


def posts_last_24h(root: Path) -> int:
    p = posts_log_path(root)
    if not p.exists():
        return 0
    cutoff = time.time() - 86400
    return sum(1 for ln in p.read_text().splitlines() if ln.strip() and json.loads(ln).get("ts", 0) > cutoff)


def fb_post_reel(video, description, title, root: Path, confirm: bool) -> dict:
    info, problems = fb_check_video(video)
    limit = int(env("FB_MAX_POSTS_PER_DAY", "5"))
    used = posts_last_24h(root)
    plan = {"video": str(video), "title": title, "description": description[:2000], "video_info": info, "problems": problems,
            "posts_last_24h": used, "local_daily_cap": limit}
    if not confirm:
        return {"status": "pending_approval", "message": "Nothing was published. Re-run with --confirm after human approval.", **plan}
    if any("540p" in p or "3 seconds" in p for p in problems):
        raise AgentError("Video does not meet Facebook Reels requirements: " + "; ".join(problems))
    if used >= limit:
        raise AgentError(f"Local daily cap reached ({used}/{limit}); raise FB_MAX_POSTS_PER_DAY if intended")
    page, token = env("FACEBOOK_PAGE_ID", required=True), env("FACEBOOK_PAGE_TOKEN", required=True,
                                                                hint="Page access token with permission to create content")
    graph = f"https://graph.facebook.com/{env('FACEBOOK_GRAPH_VERSION', 'v25.0')}"
    req = http()
    start = graph_json(req.post(f"{graph}/{page}/video_reels", json={"upload_phase": "start", "access_token": token}, timeout=60))
    vid, up_url = start["video_id"], start["upload_url"]
    size = Path(video).stat().st_size
    log(f"uploading {size / 1e6:.1f} MB to Facebook (video_id={vid})")
    with open(video, "rb") as fh:
        up = req.post(up_url, headers={"Authorization": f"OAuth {token}", "offset": "0", "file_size": str(size)}, data=fh, timeout=1800)
    graph_json(up)
    fb_wait(vid, token, "uploading_phase", 300, graph)
    fin = graph_json(req.post(f"{graph}/{page}/video_reels", timeout=120, data={
        "access_token": token, "video_id": vid, "upload_phase": "finish", "video_state": "PUBLISHED",
        "description": description[:2000], "title": (title or "")[:100]}))
    status = fb_wait(vid, token, "publishing_phase", 300, graph)
    with open(posts_log_path(root), "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), "video_id": vid, "page": page}) + "\n")
    return {"status": "published", "video_id": vid, "finish_response": fin, "facebook_status": status, **plan}


# --------------------------------------------------------------------------- project / spec


DEFAULTS = {
    "format": {"width": 1080, "height": 1920, "fps": 30, "fit": "crop"},
    "background": {"mode": "blur", "color": "#00b140", "image": None, "model": "u2net_human_seg", "max_seconds": None, "smooth": 0.5},
    "remove_objects": {"method": "delogo", "boxes": []},
    "keyframes": {"preset": "push_in", "strength": 0.15, "ease": "smooth"},
    "audio": {"mute": False, "remove_voice": False, "clean": False, "cloud_clean": False, "volume_keyframes": []},
    "voiceover": {"text": "", "text_file": None, "voice_id": None, "model": None, "mode": "mix", "duck": True, "volume": 1.0},
    "captions": {"model": "small", "language": None, "max_words": 3, "uppercase": False, "font": "Arial", "font_size": 78,
                 "primary": "#FFE600", "secondary": "#FFFFFF", "outline": "#000000", "margin_bottom_pct": 0.36},
    "meta": {"hints": ""},
    "text": {"headline": None, "start": 0.0, "duration": 3.0, "size": 64, "font_file": None, "overlays": []},
    "post": {"caption_template": "{title}\n\n{description}\n\n{hashtags}"},
}

EXAMPLE_SPEC = {
    "name": "demo-reel",
    "input": "input.mp4",
    "format": {"fit": "crop"},
    "trim": {"start": 0, "end": 30},
    "remove_objects": {"method": "delogo", "boxes": [{"x": 0.82, "y": 0.05, "w": 0.15, "h": 0.06}]},
    "background": {"mode": "blur", "model": "u2net_human_seg"},
    "keyframes": {"preset": "push_in", "strength": 0.12},
    "audio": {"clean": True},
    "voiceover": {"text": "", "mode": "mix"},
    "broll": [],
    "captions": {"model": "small", "language": None},
    "meta": {"hints": "friendly tone"},
    "text": {"headline": "auto"},
    "post": {"caption_template": "{title}\n\n{description}\n\n{hashtags}"},
    "_notes": "Sections are OFF unless present. Remove sections you do not want. Boxes are fractions or pixels of the 1080x1920 frame.",
}


def section(spec, key):
    """Return merged config for a section, or None when the section is absent/false."""
    v = spec.get(key)
    if v in (None, False):
        return None
    cfg = copy.deepcopy(DEFAULTS.get(key, {}))
    if isinstance(v, dict):
        cfg.update(v)
    return cfg


def set_path(d, path, value):
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        if isinstance(cur, list):
            cur = cur[int(k)]
        else:
            cur = cur.setdefault(k, {})
    last = keys[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def apply_sets(spec, sets):
    for s in sets or []:
        if "=" not in s:
            raise AgentError(f"--set expects key=value, got '{s}'")
        k, v = s.split("=", 1)
        try:
            v = json.loads(v)
        except ValueError:
            pass
        set_path(spec, k.strip(), v)
    return spec


def load_manifest(pdir: Path) -> dict:
    p = pdir / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"versions": []}


def save_manifest(pdir: Path, m: dict):
    (pdir / "manifest.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")


def render(spec: dict, root: Path, force: set) -> dict:
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", spec.get("name") or "reel")
    pdir = root / name
    cache = pdir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(pdir)
    ver = len(manifest["versions"]) + 1
    vdir = pdir / f"v{ver:03d}"
    vdir.mkdir(parents=True, exist_ok=True)
    fmt = {**DEFAULTS["format"], **(spec.get("format") or {})}
    stages = []

    def stage(sname, key_parts, ext, producer):
        out = cache / f"{sname}_{fkey(*key_parts)}{ext}"
        hit = out.exists() and "all" not in force and sname not in force
        if not hit:
            tmp = out.with_name(out.stem + ".tmp" + ext)
            producer(tmp)
            tmp.replace(out)
        stages.append({"stage": sname, "cached": hit, "output": str(out)})
        return out

    src = Path(spec.get("input", ""))
    if not src.exists():
        raise AgentError(f"Input video not found: {src}")
    cur = stage("normalize", [src, fmt, spec.get("trim")], ".mp4", lambda o: stage_normalize(src, o, fmt, spec.get("trim")))

    ro = section(spec, "remove_objects")
    if ro and ro["boxes"]:
        if ro["method"] == "inpaint":
            i = probe(cur)
            cur = stage("remove_objects", [cur, ro], ".mp4",
                        lambda o, c=cur: process_frames(c, o, make_inpaint_fn(i["width"], i["height"], ro["boxes"])))
        else:
            cur = stage("remove_objects", [cur, ro], ".mp4", lambda o, c=cur: stage_delogo(c, o, ro["boxes"]))

    bg = section(spec, "background")
    if bg:
        i = probe(cur)
        cur = stage("background", [cur, bg], ".mp4",
                    lambda o, c=cur: process_frames(c, o, make_bg_fn(i["width"], i["height"], bg), bg.get("max_seconds")))

    kf = section(spec, "keyframes")
    if kf:
        cur = stage("keyframes", [cur, kf, fmt["fps"]], ".mp4", lambda o, c=cur: stage_keyframes(c, o, kf, fmt))

    au = section(spec, "audio")
    if au:
        if au["mute"]:
            cur = stage("mute", [cur], ".mp4", lambda o, c=cur: stage_mute(c, o))
        else:
            if au["remove_voice"]:
                keep = "voice" if au["remove_voice"] == "music" else "music"  # remove_voice:"music" strips the music
                cur = stage("remove_voice", [cur, keep], ".mp4", lambda o, c=cur: stage_remove_voice(c, o, keep))
            if au["clean"] or au["cloud_clean"]:
                cur = stage("clean_audio", [cur, au["cloud_clean"]], ".mp4", lambda o, c=cur: stage_clean_audio(c, o, au["cloud_clean"]))
            if au["volume_keyframes"]:
                cur = stage("volume", [cur, au["volume_keyframes"]], ".mp4", lambda o, c=cur: stage_volume_keys(c, o, au["volume_keyframes"]))

    vo = section(spec, "voiceover")
    if vo:
        text = Path(vo["text_file"]).read_text(encoding="utf-8") if vo.get("text_file") else vo.get("text", "")
        if text.strip():
            mp3 = stage("tts", [text, vo["voice_id"], vo["model"]], ".mp3",
                        lambda o: tts_elevenlabs(text, o, vo["voice_id"], vo["model"]))
            cur = stage("voiceover", [cur, mp3, vo["mode"], vo["duck"], vo["volume"]], ".mp4",
                        lambda o, c=cur: stage_voiceover(c, o, mp3, vo["mode"], vo["duck"], vo["volume"]))

    broll = spec.get("broll") or []
    if broll:
        pre, post = [], []
        for b in broll:
            if b.get("path"):
                raw = Path(b["path"])
            else:
                raw = stage("kling", [b["prompt"], b.get("duration", 5), b.get("mode", "std")], ".mp4",
                            lambda o, b=b: kling_text2video(b["prompt"], o, b.get("duration", 5), "9:16", b.get("mode", "std")))
            clip = stage("broll_norm", [raw, fmt], ".mp4", lambda o, r=raw: normalize_clip_file(r, o, fmt))
            (pre if b.get("position", "end") == "start" else post).append(clip)
        parts = pre + [cur] + post
        cur = stage("concat", [str(p) for p in parts], ".mp4", lambda o, p=parts: concat_clips(p, o))

    # ---- transcript / metadata (needed for captions, auto headline, post caption)
    cap = section(spec, "captions")
    txt = section(spec, "text")
    meta_cfg = section(spec, "meta") or {}
    want_meta = bool(section(spec, "meta")) or (txt and txt.get("headline") == "auto") or bool(section(spec, "post"))
    transcript = None
    if cap or want_meta:
        tm = (cap or DEFAULTS["captions"])["model"]
        tl = (cap or DEFAULTS["captions"])["language"]
        transcript = do_transcribe(cur, tm, tl, cache)
        stages.append({"stage": "transcribe", "cached": None, "words": len(transcript["words"]), "language": transcript["language"]})
    meta = None
    if want_meta:
        mkey = cache / f"meta_{fkey(transcript['text'], meta_cfg.get('hints'))}.json"
        if mkey.exists() and "meta" not in force and "all" not in force:
            meta = json.loads(mkey.read_text(encoding="utf-8"))
        else:
            meta = suggest_meta(transcript["text"], meta_cfg.get("hints", ""))
            mkey.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        stages.append({"stage": "meta", "source": meta.get("source")})
        if (spec.get("meta") or {}).get("override"):
            meta.update(spec["meta"]["override"])

    # ---- final pass: captions + text overlays + faststart export
    cur = Path(cur).resolve()  # ffmpeg below runs with cwd=vdir, so paths must be absolute
    i = probe(cur)
    W, H = i["width"], i["height"]
    final = (vdir / "final.mp4").resolve()
    filters = []
    if cap and transcript and transcript["words"]:
        (vdir / "captions.ass").write_text(build_ass(transcript["words"], W, H, cap), encoding="utf-8")
        filters.append("ass='captions.ass'")
    if txt:
        font = ff_path(find_font(txt.get("font_file")))
        items = []
        if txt.get("headline"):
            head = meta["hook"] if txt["headline"] == "auto" and meta else txt["headline"]
            items.append({"text": head, "start": txt["start"], "end": txt["start"] + txt["duration"], "y_pct": 0.17, "size": txt["size"]})
        items += txt.get("overlays") or []
        for n, it in enumerate(items):
            fn = f"text_{n}.txt"
            wrapped = "\n".join(textwrap.wrap(str(it["text"]), width=max(10, int(W / (it.get("size", 64) * 0.62)))))
            (vdir / fn).write_text(wrapped, encoding="utf-8")
            en = f":enable='between(t,{it.get('start', 0)},{it['end']})'" if it.get("end") is not None else ""
            filters.append(
                f"drawtext=fontfile='{font}':textfile='{fn}':fontsize={it.get('size', 64)}:fontcolor=white:borderw=3:bordercolor=black"
                f":box=1:boxcolor=black@0.45:boxborderw=22:line_spacing=10:x=(w-text_w)/2:y=h*{it.get('y_pct', 0.17)}{en}")
    if filters:
        ffmpeg("-i", cur, "-vf", ",".join(filters), "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
               "-c:a", "copy", "-movflags", "+faststart", final, cwd=str(vdir))
    else:
        ffmpeg("-i", cur, "-c", "copy", "-movflags", "+faststart", final)

    post_caption = None
    ps = section(spec, "post")
    if ps and meta:
        tags = " ".join("#" + h for h in meta["hashtags"])
        post_caption = ps["caption_template"].format(title=meta["title"], description=meta["description"], hashtags=tags).strip()
    entry = {"version": ver, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "output": str(final), "spec": spec,
             "meta": meta, "post_caption": post_caption, "stages": stages, "video": probe(final), "posted": None}
    manifest["versions"].append(entry)
    save_manifest(pdir, manifest)
    (pdir / "spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"project": name, "version": ver, "output": str(final), "video": entry["video"], "meta": meta,
            "post_caption": post_caption, "stages": stages}


# --------------------------------------------------------------------------- CLI


def out(obj):
    print(json.dumps({"ok": True, **obj}, indent=2, ensure_ascii=False))


def cmd_doctor(a):
    mods = {}
    for m, pipn in [("requests", "requests"), ("numpy", "numpy"), ("PIL", "pillow"), ("faster_whisper", "faster-whisper"),
                    ("rembg", "rembg onnxruntime"), ("cv2", "opencv-python-headless"), ("demucs", "demucs")]:
        try:
            __import__(m)
            mods[m] = True
        except ImportError:
            mods[m] = f"missing -> pip install {pipn}"
    keys = {k: bool(os.environ.get(k)) for k in ["ELEVENLABS_API_KEY", "ELEVENLABS_VOICE_ID", "KLING_ACCESS_KEY", "KLING_SECRET_KEY",
                                                  "ANTHROPIC_API_KEY", "FACEBOOK_PAGE_ID", "FACEBOOK_PAGE_TOKEN"]}
    out({"ffmpeg": bool(shutil.which("ffmpeg")), "ffprobe": bool(shutil.which("ffprobe")), "python_packages": mods,
         "env_keys_present": keys, "ollama_url": env("OLLAMA_URL", "http://localhost:11434"),
         "capabilities": {
             "edit/keyframes/clean-audio/mute": bool(shutil.which("ffmpeg")),
             "auto-captions": mods["faster_whisper"] is True,
             "remove-background": mods["rembg"] is True,
             "remove-object (inpaint)": mods["cv2"] is True, "remove-object (delogo)": bool(shutil.which("ffmpeg")),
             "remove-voice": mods["demucs"] is True,
             "tts/cloud-clean (ElevenLabs)": keys["ELEVENLABS_API_KEY"], "ai-broll (Kling)": keys["KLING_ACCESS_KEY"] and keys["KLING_SECRET_KEY"],
             "post-to-facebook": keys["FACEBOOK_PAGE_ID"] and keys["FACEBOOK_PAGE_TOKEN"]}})


def cmd_render(a):
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    apply_sets(spec, a.set)
    res = render(spec, Path(a.projects), set(filter(None, (a.force or "").split(","))))
    finish_render(a, res)


def cmd_regenerate(a):
    pdir = Path(a.projects) / a.project
    m = load_manifest(pdir)
    if not m["versions"]:
        raise AgentError(f"No versions for project '{a.project}'")
    base = m["versions"][-1] if a.base is None else next((v for v in m["versions"] if v["version"] == a.base), None)
    if not base:
        raise AgentError(f"Version {a.base} not found")
    spec = apply_sets(copy.deepcopy(base["spec"]), a.set)
    res = render(spec, Path(a.projects), set(filter(None, (a.force or "").split(","))))
    res["based_on_version"] = base["version"]
    finish_render(a, res)


def finish_render(a, res):
    if a.post:
        res["post"] = do_post_project(Path(a.projects), res["project"], res["version"], a.confirm)
    out(res)


def cmd_versions(a):
    m = load_manifest(Path(a.projects) / a.project)
    out({"project": a.project, "versions": [{"version": v["version"], "created": v["created"], "output": v["output"],
                                             "title": (v.get("meta") or {}).get("title"), "posted": v.get("posted")} for v in m["versions"]]})


def do_post_project(root, project, version, confirm):
    pdir = root / project
    m = load_manifest(pdir)
    v = m["versions"][-1] if version is None else next((x for x in m["versions"] if x["version"] == version), None)
    if not v:
        raise AgentError("Version not found")
    caption = v.get("post_caption") or ((v.get("meta") or {}).get("description")) or ""
    res = fb_post_reel(v["output"], caption, (v.get("meta") or {}).get("title"), root, confirm)
    if res["status"] == "published":
        v["posted"] = {"video_id": res["video_id"], "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        save_manifest(pdir, m)
    return res


def cmd_post(a):
    root = Path(a.projects)
    root.mkdir(parents=True, exist_ok=True)
    if a.project:
        out(do_post_project(root, a.project, a.version, a.confirm))
    else:
        if not a.video:
            raise AgentError("Give --project or --video")
        out(fb_post_reel(a.video, a.caption or "", a.title, root, a.confirm))


def cmd_probe(a):
    out(probe(a.video))


def cmd_transcribe(a):
    out(do_transcribe(a.video, a.model, a.lang))


def cmd_suggest_meta(a):
    text = Path(a.transcript).read_text(encoding="utf-8") if a.transcript else do_transcribe(a.video, a.model, a.lang)["text"]
    out(suggest_meta(text, a.hints))


def cmd_clean_audio(a):
    stage_clean_audio(a.input, a.output, a.cloud)
    out({"output": a.output})


def cmd_remove_voice(a):
    stage_remove_voice(a.input, a.output, a.keep)
    out({"output": a.output})


def cmd_mute(a):
    stage_mute(a.input, a.output)
    out({"output": a.output})


def cmd_remove_bg(a):
    cfg = {**DEFAULTS["background"], "mode": a.mode, "color": a.color, "image": a.image, "model": a.model}
    i = probe(a.input)
    process_frames(a.input, a.output, make_bg_fn(i["width"], i["height"], cfg), a.max_seconds)
    out({"output": a.output})


def cmd_remove_object(a):
    boxes = []
    for b in a.box:
        p = [float(x) for x in b.split(",")]
        if len(p) not in (4, 6):
            raise AgentError("--box expects x,y,w,h[,start,end]")
        d = dict(zip(("x", "y", "w", "h"), p[:4]))
        if len(p) == 6:
            d["start"], d["end"] = p[4], p[5]
        boxes.append(d)
    if a.method == "inpaint":
        i = probe(a.input)
        process_frames(a.input, a.output, make_inpaint_fn(i["width"], i["height"], boxes))
    else:
        stage_delogo(a.input, a.output, boxes)
    out({"output": a.output, "note": "Static boxes only. For moving objects use a tracking/video-inpainting model (SAM2 + ProPainter)."})


def cmd_voiceover(a):
    text = Path(a.text_file).read_text(encoding="utf-8") if a.text_file else a.text
    if not text:
        raise AgentError("Give --text or --text-file")
    with tempfile.TemporaryDirectory() as td:
        mp3 = Path(td) / "vo.mp3"
        tts_elevenlabs(text, mp3, a.voice_id)
        stage_voiceover(a.input, a.output, mp3, a.mode, True, 1.0)
    out({"output": a.output})


def cmd_broll(a):
    task = kling_text2video(a.prompt, a.output, a.duration, "9:16", a.mode)
    out({"output": a.output, "kling_task_id": task, "note": "AI-generated footage: label it as AI content when posting."})


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--projects", default="projects", help="projects root directory (default: ./projects)")
    sp = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        s = sp.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        return s

    add("doctor", cmd_doctor, "check tools, packages and which keys are configured")
    add("init-spec", lambda a: print(json.dumps(EXAMPLE_SPEC, indent=2)), "print an example project spec")

    s = add("render", cmd_render, "render a spec as a new project version")
    s.add_argument("spec")
    s.add_argument("--set", action="append", help="override, e.g. captions.font_size=90 (repeatable)")
    s.add_argument("--force", help="comma list of stages to recompute (or 'all')")
    s.add_argument("--post", action="store_true", help="post to Facebook after rendering")
    s.add_argument("--confirm", action="store_true", help="really publish (required with --post)")

    s = add("regenerate", cmd_regenerate, "re-render an existing project with overrides (new version)")
    s.add_argument("project")
    s.add_argument("--base", type=int, help="version to start from (default: latest)")
    s.add_argument("--set", action="append")
    s.add_argument("--force")
    s.add_argument("--post", action="store_true")
    s.add_argument("--confirm", action="store_true")

    s = add("versions", cmd_versions, "list project versions")
    s.add_argument("project")

    s = add("post", cmd_post, "publish a Reel to a Facebook Page (dry run unless --confirm)")
    s.add_argument("--project")
    s.add_argument("--version", type=int)
    s.add_argument("--video")
    s.add_argument("--caption")
    s.add_argument("--title")
    s.add_argument("--confirm", action="store_true")

    s = add("probe", cmd_probe, "video info")
    s.add_argument("video")
    s = add("transcribe", cmd_transcribe, "speech to text with word timestamps (faster-whisper)")
    s.add_argument("video")
    s.add_argument("--model", default="small")
    s.add_argument("--lang")
    s = add("suggest-meta", cmd_suggest_meta, "auto title, hook text, description, hashtags")
    s.add_argument("--video")
    s.add_argument("--transcript", help="text file instead of --video")
    s.add_argument("--model", default="small")
    s.add_argument("--lang")
    s.add_argument("--hints", default="")
    for n, fn, h in [("clean-audio", cmd_clean_audio, "denoise + loudness normalize"), ("remove-voice", cmd_remove_voice, "separate stems with demucs"),
                     ("mute", cmd_mute, "drop the audio track")]:
        s = add(n, fn, h)
        s.add_argument("input")
        s.add_argument("output")
        if n == "clean-audio":
            s.add_argument("--cloud", action="store_true", help="use ElevenLabs audio isolation first")
        if n == "remove-voice":
            s.add_argument("--keep", choices=["music", "voice"], default="music", help="what to keep (default: music, voice removed)")
    s = add("remove-bg", cmd_remove_bg, "remove/replace background (rembg, frame by frame)")
    s.add_argument("input")
    s.add_argument("output")
    s.add_argument("--mode", choices=["blur", "color", "image"], default="blur")
    s.add_argument("--color", default="#00b140")
    s.add_argument("--image")
    s.add_argument("--model", default="u2net_human_seg")
    s.add_argument("--max-seconds", type=float)
    s = add("remove-object", cmd_remove_object, "erase a static region/logo")
    s.add_argument("input")
    s.add_argument("output")
    s.add_argument("--box", action="append", required=True, help="x,y,w,h[,start,end] (fractions 0-1 or pixels)")
    s.add_argument("--method", choices=["delogo", "inpaint"], default="delogo")
    s = add("voiceover", cmd_voiceover, "ElevenLabs narration mixed over the video")
    s.add_argument("input")
    s.add_argument("output")
    s.add_argument("--text")
    s.add_argument("--text-file")
    s.add_argument("--voice-id")
    s.add_argument("--mode", choices=["mix", "replace"], default="mix")
    s = add("broll", cmd_broll, "generate a short AI B-roll clip with Kling")
    s.add_argument("prompt")
    s.add_argument("output")
    s.add_argument("--duration", type=int, default=5, choices=[5, 10])
    s.add_argument("--mode", default="std", choices=["std", "pro"])
    return p


def main():
    load_env()
    args = build_parser().parse_args()
    try:
        args.fn(args)
    except AgentError as e:
        print(json.dumps({"ok": False, "error": str(e), "hint": e.hint}, indent=2, ensure_ascii=False))
        sys.exit(1)
    except KeyboardInterrupt:
        print(json.dumps({"ok": False, "error": "interrupted"}))
        sys.exit(130)


if __name__ == "__main__":
    main()
