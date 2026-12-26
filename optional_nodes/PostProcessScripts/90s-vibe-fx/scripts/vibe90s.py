"""90s Vibe FX by VRGameDevGirl: give any finished video a 90s music video film look.

    python vibe90s.py VIDEO.mp4 [more videos] [--sharpen 20] [--mtv 0.5] [--no-beyond] [--frames N]

1. Beyond Control: softer contrast, sharpening and colored film grain.
2. The 90s MTV film look mixed in at 50 %: deep blacks, green shadows, warm lights, glow, grain,
   slow orange light leaks, dust, flicker and a vignette.

Saves VIDEO_90sVibeFX.mp4 next to the original, which is never changed. Needs PyTorch and ffmpeg.
An NVIDIA card makes it fast; without one it still works on the processor, only much slower.
"""
import argparse
import json
import math
import os
import queue
import shutil
import subprocess as sp
import sys
import threading
import time

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    sys.exit("PyTorch is missing. Run this with the Python that runs ComfyUI, or install PyTorch from https://pytorch.org")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RATES = ("24000/1001", "24/1", "25/1", "30000/1001", "30/1", "50/1", "60000/1001", "60/1")
# The Beyond Control preset; sharpness comes from --sharpen.
EXPOSURE, CONTRAST, HIGHLIGHTS, SHADOWS, WHITES, BLACKS, GRAIN = -10, -20, -16, 6, -27, -15, 21
SHARPEN_UNIT, GRAIN_UNIT, GRAIN_MIX, SEED = .05, .001, .5, 12345


def rgb(*v):
    return torch.tensor(v, device=DEV, dtype=torch.float32).view(3, 1, 1)


class Look:
    """Both effects for one picture size. Pictures are RGB, 3 x H x W, 0..1."""

    def __init__(self, h, w, fps):
        self.h, self.w, self.fps = h, w, fps
        self.g, self.gm = torch.Generator(DEV), torch.Generator(DEV)
        self.yy, self.xx = torch.meshgrid(torch.linspace(-1, 1, h, device=DEV), torch.linspace(-1, 1, w, device=DEV), indexing="ij")
        self.vignette = 1 - .38 * ((self.xx ** 2 + self.yy ** 2) / 2) ** 1.3

    # ---- Beyond Control: tone, sharpen, grain, in this order ----
    def beyond(self, x, i, sharpen):
        x = x * 2.0 ** (EXPOSURE / 50)
        x = (x - .5) * (1 + CONTRAST / 100) + .5
        lum = (x * rgb(.2126, .7152, .0722)).sum(0, keepdim=True)
        for mask, amount in (((lum - .55) / .45, HIGHLIGHTS / 220), ((.45 - lum) / .45, SHADOWS / 220),
                             ((lum - .75) / .25, WHITES / 240), ((.25 - lum) / .25, BLACKS / 240)):
            x = x + mask.clamp(0, 1) * amount
        x = x.clamp(0, 1)
        soft = F.avg_pool2d(F.pad(x[None], (1, 1, 1, 1), mode="replicate"), 3, 1)[0]
        x = (x + (x - soft) * sharpen * SHARPEN_UNIT).clamp(0, 1)
        self.g.manual_seed(SEED + i)
        n = torch.randn(3, self.h, self.w, generator=self.g, device=DEV) * rgb(2., 1., 3.)
        x = x + (n * GRAIN_MIX + n[1:2] * (1 - GRAIN_MIX)) * GRAIN * GRAIN_UNIT
        return (x.clamp(0, 1) * 255).round() / 255

    # ---- 90s MTV film look, without the shake ----
    def size(self, x, h, w, mode="bilinear"):
        k = {} if mode == "area" else {"align_corners": False}
        return F.interpolate(x[None], (h, w), mode=mode, **k)[0]

    def noise(self, h, w):
        return self.size(torch.randn(1, h, w, generator=self.gm, device=DEV), self.h, self.w)

    def rnd(self):
        return float(torch.rand(1, generator=self.gm, device=DEV))

    def mtv(self, x, i):
        h, w = self.h, self.w
        self.gm.manual_seed(9000 + i)
        x = self.size(self.size(x, h * 5 // 6, w * 5 // 6, "area"), h, w, "bicubic").clamp(0, 1)      # a bit softer
        glow = self.size(self.size(x.mean(0, keepdim=True), max(h // 18, 2), max(w // 18, 2), "area"), h, w, "bicubic")
        x = x + (glow - .55).clamp(0) * rgb(.55, .20, .05)
        lum = x.mean(0, keepdim=True)
        x = (lum + (x - lum) * .80).clamp(0, 1)
        x = x * .55 + .45 * (x * x * (3 - 2 * x))
        x = ((x - .035) / .965).clamp(0, 1) ** .93                                                     # deep blacks
        lu = x.mean(0, keepdim=True)
        x = x + (1 - lu) ** 2 * rgb(-.012, .020, .004) + lu ** 1.5 * rgb(.035, .022, -.075)            # green shadows, warm lights
        g = self.noise(h * 2 // 3, w * 2 // 3) * .7 + self.noise(h // 3, w // 3) * .4
        x = x + g * .062 * (.35 + 1.3 * (lu * (1 - lu)).clamp(0).sqrt())
        t = i / self.fps                                                                              # slow orange light leaks
        leak = max(0., math.sin(t * .85 + .4)) ** 3 + .7 * max(0., math.sin(t * .6 + 3.6)) ** 4
        side = torch.exp(-((self.xx - (1.15 - .25 * math.sin(t))) / .42) ** 2) * (.75 + .25 * torch.sin(self.yy * 2 + t))
        x = 1 - (1 - x.clamp(0, 1)) * (1 - (side * leak * .55)[None] * rgb(1., .42, .10))
        for _ in range(int(self.rnd() * 2.6)):                                                        # dust
            a, b, r = int(self.rnd() * (w - 20)), int(self.rnd() * (h - 20)), int(2 + self.rnd() * 4)
            x[:, b:b + r, a:a + r] += .35 if self.rnd() > .4 else -.35
        return (x * (1 - .012 + .024 * self.rnd()) * self.vignette).clamp(0, 1)


def probe(path, entries, stream="v:0", extra=()):
    r = sp.run(["ffprobe", "-v", "error", "-select_streams", stream, *extra, "-show_entries", entries, "-of", "json", path],
               capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise SystemExit(f"ffprobe cannot read {path}\n{r.stderr}")
    d = json.loads(r.stdout)
    return (d.get("streams") or [{}])[0], d.get("format") or {}


def count(path):
    n = probe(path, "stream=nb_frames")[0].get("nb_frames")
    return int(n if n and n != "N/A" else probe(path, "stream=nb_read_packets", extra=["-count_packets"])[0]["nb_read_packets"])


def ffmpeg_ok(*args):
    """True when this ffmpeg (and graphics card) can do it."""
    return sp.run(["ffmpeg", "-v", "error", *args, "-f", "null", "-"], capture_output=True, stdin=sp.DEVNULL).returncode == 0


def value(rate):
    a, b = rate.split("/")
    return int(a) / max(int(b), 1)


def new_name(src):
    base, k = os.path.splitext(src)[0] + "_90sVibeFX", 1
    while os.path.exists(dst := base + (f"_v{k}" if k > 1 else "") + ".mp4"):
        k += 1
    return dst


class Source:
    """What we need to know about the video, including phone videos (rotated, uneven frame rate)."""

    def __init__(self, path):
        self.path = path
        i, f = probe(path, "stream=width,height,r_frame_rate,avg_frame_rate,start_time,color_space,color_transfer,sample_aspect_ratio"
                           ":stream_side_data=rotation:stream_tags=rotate:format=start_time")
        if not i.get("width"):
            raise SystemExit("no video in " + path)
        if i.get("color_transfer") in ("smpte2084", "arib-std-b67"):
            raise SystemExit(f"{path}: this is an HDR video. Export it as a normal (SDR) video first.")
        w, h = i["width"], i["height"]
        turn = next((s["rotation"] for s in i.get("side_data_list", []) if "rotation" in s), i.get("tags", {}).get("rotate", 0))
        sar = i.get("sample_aspect_ratio", "1:1").replace(":", "/")
        self.sar = sar if sar not in ("0/1", "N/A") else "1/1"
        if round(abs(float(turn))) % 180 == 90:
            w, h, self.sar = h, w, "/".join(reversed(self.sar.split("/")))
        self.w, self.h = w // 2 * 2, h // 2 * 2
        self.filters = [f"crop={self.w}:{self.h}:0:0"] if (self.w, self.h) != (w, h) else []
        self.rate, avg = i["r_frame_rate"], value(i["avg_frame_rate"])
        off = abs(value(self.rate) - avg) / avg if avg else 0
        if off > .02:                                            # uneven frame rate: use the closest normal one
            self.rate = min(RATES, key=lambda x: abs(value(x) - avg))
        if off > .0001:
            self.filters.append("fps=" + self.rate)
        self.fps, self.even = value(self.rate), off <= .0001
        self.matrix = "bt601" if i.get("color_space") in ("smpte170m", "bt470bg") or (i.get("color_space", "unknown") == "unknown" and h < 720 and w < 1280) else "bt709"
        num = lambda x: float(x) if x not in (None, "N/A") else 0.
        self.late = max(0., num(i.get("start_time")) - num(f.get("start_time")))     # picture starts after the sound
        self.sound = probe(path, "stream=codec_name", "a:0")[0].get("codec_name")


def read_frames(s, limit, q, stop):
    size = s.w * s.h * 3
    keep = [["-fps_mode", "passthrough"], ["-vsync", "0"]]       # new and old ffmpeg
    keep = keep[0] if ffmpeg_ok("-f", "lavfi", "-i", "color=s=64x64", "-frames:v", "1", *keep[0]) else keep[1]
    p = sp.Popen(["ffmpeg", "-v", "error", "-i", s.path, "-map", "0:v:0", "-vf", ",".join([*s.filters, f"scale=in_color_matrix={s.matrix},format=rgb24"]),
                  *keep, *(["-frames:v", str(limit)] if limit else []), "-f", "rawvideo", "-"], stdin=sp.DEVNULL, stdout=sp.PIPE, bufsize=0)
    k = 0
    while not stop.is_set():
        b, k = bytearray(size), 0
        v = memoryview(b)
        while k < size and (r := p.stdout.readinto(v[k:])):
            k += r
        if k < size:
            break
        q.put(b)
    if stop.is_set():
        p.kill()
    q.put(None if p.wait() == 0 and not k else RuntimeError("could not read " + s.path))


def run(src, sharpen=20, mtv=.5, beyond=True, limit=None):
    s = Source(src)
    dst = new_name(src)
    tmp, look, t0, n = dst[:-4] + ".tmp.mp4", Look(s.h, s.w, s.fps), time.time(), 0
    codec = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "8", "-b:v", "0", "-maxrate", "400M", "-bufsize", "800M"]
    if not ffmpeg_ok("-f", "lavfi", "-i", f"color=s={s.w}x{s.h}", "-frames:v", "3", "-pix_fmt", "yuv420p", *codec):
        codec = ["-c:v", "libx264", "-preset", "medium", "-crf", "15"]
    sound = ["-c:a", "copy"] if s.sound in (None, "aac", "mp3", "ac3") and s.late < .01 else ["-c:a", "aac", "-b:a", "320k"]
    if s.late >= .01:
        sound += ["-af", f"atrim=start={s.late},asetpts=PTS-STARTPTS"]
    print(f"[90s Vibe FX] {src}: {s.w}x{s.h}, {s.fps:.3f} fps, effects on {DEV}, saving with {codec[1]}", flush=True)
    if DEV == "cpu":
        print("[90s Vibe FX] No NVIDIA card found by PyTorch, so this will be slow. Try --frames 48 first.", flush=True)
    enc = sp.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{s.w}x{s.h}", "-r", s.rate, "-i", "-",
                    *(["-t", str(limit / s.fps + s.late)] if limit else []), "-i", src, "-map", "0:v", "-map", "1:a:0?",
                    "-vf", f"scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar={s.sar}", "-colorspace", "bt709", "-color_primaries", "bt709",
                    "-color_trc", "bt709", "-color_range", "tv", *codec, *sound, "-movflags", "+faststart", tmp], stdin=sp.PIPE)
    q, out, stop, bad = queue.Queue(12), queue.Queue(12), threading.Event(), []

    def writer():
        while (b := out.get()) is not None:
            if not bad:
                try:
                    enc.stdin.write(b)
                except OSError as e:
                    bad.append(e)
        try:
            enc.stdin.close()
        except OSError as e:
            bad.append(e)

    threading.Thread(target=read_frames, args=(s, limit, q, stop), daemon=True).start()
    wt = threading.Thread(target=writer)
    wt.start()
    try:
        with torch.inference_mode():
            while (b := q.get()) is not None:
                if isinstance(b, Exception):
                    raise b
                if bad:
                    raise RuntimeError("could not save the video") from bad[0]
                x = torch.frombuffer(b, dtype=torch.uint8).view(s.h, s.w, 3).to(DEV).permute(2, 0, 1).float() / 255
                if beyond:
                    x = look.beyond(x, n, sharpen)
                if mtv > 0:
                    x = (look.mtv(x, n) * mtv + x * (1 - mtv)).clamp(0, 1)
                out.put((x * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy().tobytes())
                n += 1
                if n % 960 == 0:
                    print("[90s Vibe FX]", n, "frames", round(time.time() - t0), "s", flush=True)
    finally:
        stop.set()
        out.put(None)
        wt.join()
        code = enc.wait()
    if code or bad or not n or n != count(tmp):
        raise SystemExit(f"[90s Vibe FX] FAILED after {n} frames, unfinished file: {tmp}")
    want = count(src)
    if s.even and not limit and n != want:
        print(f"[90s Vibe FX] NOTE: the original lists {want} frames, {n} could be read. Check the end of the video.", flush=True)
    os.rename(tmp, dst)
    print("[90s Vibe FX] DONE", dst, n, "frames", round(time.time() - t0), "s", round(os.path.getsize(dst) / 1e6), "MB", flush=True)
    return dst


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", nargs="+")
    p.add_argument("--sharpen", type=float, default=20, help="Beyond Control sharpness (default 20)")
    p.add_argument("--mtv", type=float, default=.5, help="strength of the 90s MTV look, 0 to 1 (default 0.5)")
    p.add_argument("--no-beyond", action="store_true", help="90s MTV look only")
    p.add_argument("--frames", type=int, help="only the first N frames, for a quick test")
    a = p.parse_args()
    for path in a.videos:
        if not os.path.isfile(path):
            raise SystemExit("not found: " + path)
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} is missing. Install ffmpeg (https://ffmpeg.org/download.html) and add it to PATH.")
    for path in a.videos:
        run(path.replace("\\", "/"), a.sharpen, a.mtv, not a.no_beyond, a.frames)
