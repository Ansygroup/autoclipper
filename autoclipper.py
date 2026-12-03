#!/usr/bin/env python3
"""AutoClipper: long video in, vertical captioned highlight clips out.

Everything runs on your machine. No uploads, no API keys.
Needs: ffmpeg (with libass), Python 3.9+, numpy, faster-whisper.

  python autoclipper.py talk.mp4 --clips 5 --out clips/
"""
import argparse, json, math, os, re, subprocess, sys, tempfile
import numpy as np

HOOK_WORDS = {
    "never", "always", "secret", "mistake", "why", "how", "because", "important",
    "need", "must", "best", "worst", "first", "biggest", "truth", "reason", "learn",
    "choose", "decided", "believe", "future", "change", "problem", "answer", "free",
    "million", "billion", "percent", "impossible", "hard", "easy", "win", "fail",
}


def run(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        sys.exit("command failed: " + " ".join(cmd[:4]) + "...\n" + r.stderr[-800:])
    return r.stdout


def probe_duration(path):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "default=nw=1:nk=1", path]).strip())


def extract_audio(video, wav):
    run(["ffmpeg", "-y", "-v", "error", "-i", video, "-ac", "1", "-ar", "16000", "-vn", wav])


def transcribe(wav, model_name, cache):
    if os.path.exists(cache):
        return json.load(open(cache))
    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segs, _ = model.transcribe(wav, word_timestamps=True, vad_filter=True, language="en")
    out = []
    for s in segs:
        words = [{"w": w.word.strip(), "s": round(w.start, 2), "e": round(w.end, 2)}
                 for w in (s.words or []) if w.word.strip()]
        out.append({"s": round(s.start, 2), "e": round(s.end, 2), "text": s.text.strip(), "words": words})
        print(f"  transcribed to {s.end:6.0f}s", end="\r", file=sys.stderr)
    print(file=sys.stderr)
    json.dump(out, open(cache, "w"))
    return out


def rms_per_second(wav):
    import wave
    with wave.open(wav) as w:
        n = w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    sr = 16000
    secs = len(data) // sr
    return np.sqrt((data[: secs * sr].reshape(secs, sr) ** 2).mean(axis=1) + 1e-9)


def score_window(segs, rms, a, b):
    """Higher is better. Mixes loudness variation, speech pace, hook words, questions."""
    ws = [w for s in segs for w in s["words"] if w["s"] >= a and w["e"] <= b]
    if len(ws) < 20:
        return -1, {}
    dur = b - a
    pace = len(ws) / dur
    pace_score = 1 - min(abs(pace - 2.8) / 2.8, 1)          # about 2.8 words per second is lively
    seg_rms = rms[int(a):int(b)]
    energy = float(np.mean(seg_rms)) if len(seg_rms) else 0
    dyn = float(np.std(seg_rms) / (np.mean(seg_rms) + 1e-6)) if len(seg_rms) else 0
    text = " ".join(w["w"] for w in ws).lower()
    toks = re.findall(r"[a-z']+", text)
    hooks = sum(1 for t in toks if t in HOOK_WORDS) / max(len(toks), 1)
    nums = len(re.findall(r"\d+", text)) / max(len(toks), 1)
    q = text.count("?") * 0.02
    first = " ".join(toks[:12])
    opener = 0.15 if re.search(r"\b(why|how|what|the (reason|truth|secret)|we choose|let me|here's|imagine)\b", first) else 0
    score = 1.2 * pace_score + 3.0 * hooks + 1.0 * min(dyn, 1.0) + 0.8 * min(energy * 8, 1) + nums * 2 + q + opener
    return score, {"pace": round(pace, 2), "hooks": round(hooks, 3), "dyn": round(dyn, 2), "energy": round(energy, 3)}


def pick_clips(segs, rms, total, n, min_len, max_len):
    # candidate windows start at sentence starts and end at sentence ends
    starts = [s["s"] for s in segs]
    ends = [s["e"] for s in segs]
    cands = []
    for i, a in enumerate(starts):
        for j in range(i, len(ends)):
            L = ends[j] - a
            if L < min_len:
                continue
            if L > max_len:
                break
            sc, info = score_window(segs, rms, a, ends[j])
            if sc > 0:
                cands.append((sc, a, ends[j], info))
    cands.sort(reverse=True)
    chosen = []
    for sc, a, b, info in cands:
        if all(b + 5 < c[1] or a - 5 > c[2] for c in chosen):
            chosen.append((sc, a, b, info))
        if len(chosen) == n:
            break
    return sorted(chosen, key=lambda c: c[1])


def ass_time(t):
    h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


STYLES = {
    # name: (primary, highlight, outline, border style, outline px)  colours are ASS &HAABBGGRR
    "yellow": ("&H00FFFFFF", "&H0000D7FF", "&H00000000", 1, 6),
    "green": ("&H00FFFFFF", "&H0050D050", "&H00000000", 1, 6),
    "pink": ("&H00FFFFFF", "&H00B469FF", "&H00000000", 1, 6),
    "box": ("&H00FFFFFF", "&H0000D7FF", "&HC8000000", 3, 14),
}


def build_ass(words, start, end, path, font="DejaVu Sans", style="yellow"):
    """Karaoke style captions, 3 to 4 words per line, current word highlighted."""
    ws = [w for w in words if w["s"] >= start - 0.05 and w["e"] <= end + 0.05]
    lines = []
    cur = []
    for w in ws:
        cur.append(w)
        if len(cur) >= 4 or w["w"].endswith((".", "?", "!", ",")) and len(cur) >= 2:
            lines.append(cur); cur = []
    if cur:
        lines.append(cur)
    pc, hc, oc, bs, ow = STYLES[style]
    head = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 2\n\n"
        "[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,"
        "Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,"
        "MarginL,MarginR,MarginV,Encoding\n"
        f"Style: Cap,{font},74,{hc},{pc},{oc},&H64000000,1,0,0,0,100,100,0,0,{bs},{ow},2,2,60,60,520,1\n\n"
        "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
    )
    ev = []
    for line in lines:
        l0 = max(line[0]["s"] - start, 0)
        l1 = line[-1]["e"] - start
        parts = []
        for k, w in enumerate(line):
            nxt = line[k + 1]["s"] if k + 1 < len(line) else line[-1]["e"]
            dur = max(int(round((nxt - w["s"]) * 100)), 5)
            parts.append(f"{{\\k{dur}}}{w['w'].upper()}")
        ev.append(f"Dialogue: 0,{ass_time(l0)},{ass_time(l1 + 0.15)},Cap,,0,0,0,,{' '.join(parts)}")
    open(path, "w").write(head + "\n".join(ev) + "\n")


def render(video, a, b, ass, out, layout="blur"):
    # blur: blurred full-bleed background + sharp centered video (keeps the whole frame)
    # crop: center crop to fill 9:16 (tighter, best for a single speaker in the middle)
    if layout == "crop":
        vf = f"[0:v]scale=-2:1920:flags=lanczos,crop=1080:1920[v];[v]ass={ass}[o]"
    else:
        vf = (
            "[0:v]split=2[bg][fg];"
            "[bg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,gblur=sigma=40[b];"
            "[fg]scale=1080:-2:flags=lanczos[f];"
            "[b][f]overlay=(W-w)/2:(H-h)/2-120[v];"
            f"[v]ass={ass}[o]"
        )
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{a:.2f}", "-t", f"{b - a:.2f}", "-i", video,
         "-filter_complex", vf, "-map", "[o]", "-map", "0:a:0", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", out])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--clips", type=int, default=5)
    ap.add_argument("--min", type=float, default=20, help="min clip seconds")
    ap.add_argument("--max", type=float, default=45, help="max clip seconds")
    ap.add_argument("--model", default="tiny.en", help="faster-whisper model: tiny.en, base.en, small.en...")
    ap.add_argument("--layout", choices=["blur", "crop"], default="blur")
    ap.add_argument("--style", choices=sorted(STYLES), default="yellow")
    ap.add_argument("--out", default="clips")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    total = probe_duration(a.video)
    print(f"video {total/60:.1f} min")
    wav = os.path.join(a.out, "audio.wav")
    extract_audio(a.video, wav)
    segs = transcribe(wav, a.model, os.path.join(a.out, "transcript.json"))
    rms = rms_per_second(wav)
    picks = pick_clips(segs, rms, total, a.clips, a.min, a.max)
    words = [w for s in segs for w in s["words"]]
    report = []
    for i, (sc, s, e, info) in enumerate(picks, 1):
        ass = os.path.join(a.out, f"clip{i}.ass")
        out = os.path.join(a.out, f"clip{i}.mp4")
        build_ass(words, s, e, ass, style=a.style)
        render(a.video, s, e, ass, out, a.layout)
        text = " ".join(w["w"] for w in words if w["s"] >= s and w["e"] <= e)
        report.append({"clip": out, "start": round(s, 1), "end": round(e, 1), "len": round(e - s, 1),
                       "score": round(sc, 2), **info, "text": text})
        print(f"clip{i}: {s:6.1f}-{e:6.1f}s score {sc:.2f}")
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=2)
    os.remove(wav)
    print("done ->", a.out)


if __name__ == "__main__":
    main()
