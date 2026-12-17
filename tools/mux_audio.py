# -*- coding: utf-8 -*-
import subprocess, sys, os

BASE = r"D:\portfolio project files\drone_detection_tracking_cv"
FFMPEG = os.path.join(BASE, "tools", "ffmpeg", "bin", "ffmpeg.exe")
IN_DIR = os.path.join(BASE, "real test video")
AUD_DIR = os.path.join(BASE, "assets", "demo_audio")
OUT_DIR = os.path.join(IN_DIR, "with_audio")

os.makedirs(OUT_DIR, exist_ok=True)

tasks = [
    ("드론소리O + 드론(+새).mp4", "drone.m4a", "드론소리O + 드론(+새)_audio.mp4"),
    ("드론소리O + 새.mp4",        "drone.m4a", "드론소리O + 새_audio.mp4"),
    ("드론소리X + 드론.mp4",      "bird.m4a",  "드론소리X + 드론_audio.mp4"),
]

for vid, aud, out in tasks:
    src_v = os.path.join(IN_DIR, vid)
    src_a = os.path.join(AUD_DIR, aud)
    dst   = os.path.join(OUT_DIR, out)
    print(f"\n{'='*60}")
    print(f"[INPUT]  {vid}")
    print(f"[AUDIO]  {aud}")
    print(f"[OUTPUT] {out}")
    cmd = [
        FFMPEG, "-y",
        "-i", src_v,
        "-stream_loop", "-1", "-i", src_a,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-ac", "2",
        "-shortest",
        "-af", "afade=t=in:st=0:d=0.5",
        dst,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode == 0:
        size = os.path.getsize(dst) / (1024*1024)
        print(f"[OK] {size:.1f} MB -> {dst}")
    else:
        print(f"[FAIL] returncode={result.returncode}")
        print(result.stderr[-2000:])
        sys.exit(1)

print("\n모든 먹싱 완료!")
