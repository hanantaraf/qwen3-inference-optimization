#!/usr/bin/env python3
"""
Build the 5-minute demo video: terminal-style scenes rendered from the project's
REAL outputs, narrated with macOS `say`, assembled into 1080p mp4 via ffmpeg.
"""
import os, glob, subprocess, textwrap, json
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "video_build")
NARR_DIR = os.path.join(HERE, "narration_scripts")
AUDIO_EXTS = (".mp3", ".m4a", ".wav", ".aac", ".aiff", ".ogg", ".flac")


def find_custom_audio(idx):
    """Return path to a user-recorded/HeyGen voice file for scene idx, or None.

    Drop a file named like 01_hook.mp3 (any audio extension) into
    narration_scripts/ and it replaces the `say` robot voice for that scene.
    """
    for p in sorted(glob.glob(os.path.join(NARR_DIR, f"{idx:02d}_*"))):
        if os.path.splitext(p)[1].lower() in AUDIO_EXTS:
            return p
    return None
os.makedirs(WORK, exist_ok=True)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FFPROBE = FFMPEG.replace("ffmpeg", "ffprobe") if "ffmpeg" in FFMPEG else None

W, H = 1920, 1080
FPS_NOTE = 0.08  # typing frame duration

BG = (18, 20, 28)
PANEL = (26, 29, 40)
FG = (205, 214, 244)
GREEN = (166, 227, 161)
YELLOW = (249, 226, 175)
BLUE = (137, 180, 250)
GRAY = (127, 132, 156)
RED = (243, 139, 168)

FONT_PATH = "/System/Library/Fonts/Menlo.ttc"
def font(sz): return ImageFont.truetype(FONT_PATH, sz, index=0)
F_TERM, F_TERM_B, F_TITLE, F_SUB = font(30), font(30), font(72), font(38)


def terminal_frame(lines, title="hanan@a100 ~"):
    """Render a macOS-style terminal window with given (text,color) lines."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([120, 90, W-120, H-90], radius=18, fill=PANEL)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([150+i*38, 115, 172+i*38, 137], fill=c)
    d.text((W//2 - d.textlength(title, font=F_TERM)//2, 110), title, font=F_TERM, fill=GRAY)
    y = 175
    for text, color in lines:
        d.text((155, y), text, font=F_TERM, fill=color)
        y += 46
    return img


def card_frame(title, subtitle, small=""):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text(((W - d.textlength(title, font=F_TITLE))//2, H//2 - 130), title, font=F_TITLE, fill=BLUE)
    d.text(((W - d.textlength(subtitle, font=F_SUB))//2, H//2 - 20), subtitle, font=F_SUB, fill=FG)
    if small:
        d.text(((W - d.textlength(small, font=F_TERM))//2, H//2 + 60), small, font=F_TERM, fill=GRAY)
    return img


def dur_audio(path):
    out = subprocess.run([FFMPEG, "-i", path, "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    for line in out.splitlines():
        if "Duration" in line:
            t = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = t.split(":")
            return int(h)*3600 + int(m)*60 + float(s)
    return 5.0


class Scene:
    def __init__(self, name, narration):
        self.name = name
        self.narration = narration
        self.events = []  # (frame, duration)

    def type_cmd(self, cmd):
        lines = []
        for i in range(0, len(cmd)+1, 4):
            frame = terminal_frame([("$ " + cmd[:i] + "▌", GREEN)])
            self.events.append((frame, FPS_NOTE))

    def show(self, lines, per_line=0.22, hold=1.6, title="hanan@a100 ~"):
        shown = []
        for text, color in lines:
            shown.append((text, color))
            self.events.append((terminal_frame(shown, title), per_line))
        self.events.append((terminal_frame(shown, title), hold))

    def card(self, title, subtitle, small="", hold=2.0):
        self.events.append((card_frame(title, subtitle, small), hold))

    def build(self, idx):
        custom = find_custom_audio(idx + 1)  # scripts are numbered 01..07, scenes 0..6
        if custom:
            audio = custom
            print(f"  scene {idx}: using custom voice {os.path.basename(custom)}")
        else:
            audio = os.path.join(WORK, f"s{idx}.aiff")
            subprocess.run(["say", "-v", "Samantha", "-r", "200", "-o", audio,
                            self.narration], check=True)
        adur = dur_audio(audio)
        target = adur + 0.6
        # Fit the event timeline to the narration: extend the last frame if
        # short, trim (sentinel holds) if long — never rely on -shortest.
        acc, trimmed = 0.0, []
        for frame, dur in self.events:
            if acc + dur >= target:
                trimmed.append((frame, max(0.3, target - acc)))
                acc = target
                break
            trimmed.append((frame, dur))
            acc += dur
        if acc < target:
            f, d = trimmed[-1]
            trimmed[-1] = (f, d + (target - acc))
        self.events = trimmed
        lst = os.path.join(WORK, f"s{idx}_frames.txt")
        with open(lst, "w") as f:
            for i, (frame, dur) in enumerate(self.events):
                p = os.path.join(WORK, f"s{idx}_{i:04d}.png")
                frame.save(p)
                f.write(f"file '{p}'\nduration {dur}\n")
            f.write(f"file '{p}'\n")
        out = os.path.join(WORK, f"scene{idx}.mp4")
        subprocess.run([FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", lst,
                        "-i", audio, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-r", "30", "-c:a", "aac", "-shortest", out],
                       check=True, capture_output=True)
        # cleanup scene frames
        for i in range(len(self.events)):
            os.remove(os.path.join(WORK, f"s{idx}_{i:04d}.png"))
        return out


# ---------------------------------------------------------------- scenes
scenes = []

s = Scene("hook",
    "In four weeks, with thirteen dollars of rented GPU time, I benchmarked how to serve "
    "Alibaba's Qwen three models the way production inference teams do it. Every number you're "
    "about to see is reproducible with three commands. And the best one: a hand-written GPU "
    "kernel that runs almost seven times faster than PyTorch's own operations. Let me show you.")
s.card("Qwen3 Inference Optimization", "Four weeks. One rented A100. $13.",
       "every claim = one reproducible CSV", hold=0.01)
scenes.append(s)

s = Scene("setup",
    "The whole project runs on a rented A100, eighty seven cents an hour, no special hardware. "
    "One script rents the machine, installs vLLM, and serves Qwen three 8B. When the work is "
    "done, one more command destroys the machine, so it stops billing.")
s.type_cmd("./setup.sh")
s.show([("== 1/5 Searching cheapest verified 1x A100 80GB ==", FG),
        ("  offer 63390857 | A100 PCIE | 80GB | $0.913/hr | Ontario", YELLOW),
        ("== 3/5 Booting ... nvidia-smi:", FG),
        ("  NVIDIA A100 80GB PCIe, 81920 MiB  ✓", GREEN),
        ("== 5/5 Serving Qwen/Qwen3-8B ... startup complete ✓", GREEN)],
       per_line=0.5, hold=0.01)
scenes.append(s)

s = Scene("baseline",
    "First question every inference interview asks: how fast? My harness measures time to "
    "first token, tokens per second, and QPS, from one to thirty two simultaneous users. "
    "One user: eighty six tokens per second, first token in twenty milliseconds. Thirty two "
    "users: nearly two thousand five hundred tokens per second. Continuous batching trades a "
    "little per-user speed for twenty eight times total throughput. Every row lands in a CSV, "
    "tagged with its full configuration, so no claim floats free of its setup.")
s.type_cmd("python3 benchmark.py")
s.show([("concurrency    QPS      tok/s    TTFT p50", BLUE),
        ("1              0.67     86       0.021s", FG),
        ("4              2.64     338      0.038s", FG),
        ("8              5.19     664      0.055s", FG),
        ("16             9.99     1,278    0.082s", FG),
        ("32             18.84    2,412    0.113s", YELLOW),
        ("28x throughput. 12% per-user cost. Measured.", GREEN)],
       per_line=0.35, hold=0.01)
scenes.append(s)

s = Scene("quant",
    "Week two: INT4 quantization, A W Q and GPTQ. Weights shrink two point six times, and the "
    "model gets faster, not just smaller. Why? Every token means reading every weight from "
    "memory; four times less data, twice the speed. But the rule of this project: never shrink "
    "silently. Every quantized model first passed a twenty question quiz and a perplexity "
    "check. Twenty out of twenty. And my favorite finding: a quantized fourteen B model "
    "matched full precision eight B quality, at thirty eight percent less memory.")
s.show([("config          weights   quiz    tok/s@1   tok/s@32", BLUE),
        ("8B  FP16        15.44GB   20/20   86        2,447", FG),
        ("8B  AWQ         5.91GB    20/20   173       3,948", YELLOW),
        ("8B  GPTQ        5.91GB    20/20   172       3,966", FG),
        ("14B AWQ         9.64GB    20/20   122       2,558", GREEN),
        ("smaller + faster. quality proven first, always.", GREEN)],
       per_line=0.45, hold=99, title="week 2 — quantization matrix")
scenes.append(s)

s = Scene("kernel",
    "Week three, the part most juniors never touch: a custom Triton kernel. Every transformer "
    "layer does a residual add followed by R M S Norm. Eager PyTorch: eleven kernel launches. "
    "Mine: one. Correct to two point four e minus six, and yes, my first test failed, because "
    "the test was wrong about bfloat16 rounding. That story is in the repo too. Result: six "
    "point nine times faster, at seventy three percent of the A100's peak memory bandwidth.")
s.type_cmd("python3 test_triton.py")
s.show([("[1] float32, strict 1e-5 contract      PASS", GREEN),
        ("[2] bfloat16, 1-ulp tolerance          PASS", GREEN),
        ("[3] edge shapes                        PASS", GREEN),
        ("ALL CHECKS PASSED", GREEN)], per_line=0.3, hold=1.0)
s.show([("tokens   eager       fused     speedup", BLUE),
        ("1        39.2us      7.5us     5.2x", FG),
        ("512      95.0us      17.9us    5.3x", FG),
        ("4096     617.7us     89.8us    6.9x", YELLOW),
        ("profiler: 11 kernel launches -> 1   | 1,495 GB/s", GREEN)],
       per_line=0.35, hold=99, title="week 3 — fused add + rmsnorm")
scenes.append(s)

s = Scene("week4",
    "Final week: vLLM versus SG Lang, same machine, same harness. Dead heat at scale, within "
    "one percent, but vLLM wins single user latency. Speculative decoding helps one user by "
    "five percent, and costs forty two percent of throughput at thirty two. And my favorite: "
    "prefix caching first measured as useless, because my prompts shared nothing. With a "
    "realistic shared system prompt: five to seven times faster first tokens. The negative "
    "result stayed in the repo, because it proves when the feature works.")
s.show([("engine race (same A100, same harness):", BLUE),
        ("vLLM     85 tok/s@1   2,427 tok/s@32   TTFT 0.099s", YELLOW),
        ("SGLang   64 tok/s@1   2,405 tok/s@32   TTFT 0.110s", FG),
        ("spec-decode: +5% @1 user ... -42% @32 users", RED)], per_line=0.4, hold=1.2)
s.show([("prefix caching, 500-token shared system prompt:", BLUE),
        ("conc    TTFT on   TTFT off   speedup", BLUE),
        ("1       0.024s    0.065s     2.7x", FG),
        ("8       0.046s    0.272s     5.9x", FG),
        ("32      0.088s    0.445s     5.1x", YELLOW)],
       per_line=0.35, hold=99, title="week 4 — measured, not assumed")
scenes.append(s)

s = Scene("close",
    "Four weeks, four measured milestones, under thirteen dollars. Harness, kernel, data, lab "
    "notebook, all reproducible with three commands. If your team serves large language "
    "models, I would love to talk. Link below.")
s.card("github.com/hanantaraf", "qwen3-inference-optimization",
       "harness · kernel · data · lab notebook — reproducible in 3 commands", hold=0.01)
scenes.append(s)

# ---------------------------------------------------------------- build
outs = [sc.build(i) for i, sc in enumerate(scenes)]
final = os.path.join(HERE, "demo_video.mp4")
with open(os.path.join(WORK, "all.txt"), "w") as f:
    for o in outs:
        f.write(f"file '{o}'\n")
subprocess.run([FFMPEG, "-y", "-f", "concat", "-safe", "0",
                "-i", os.path.join(WORK, "all.txt"), "-c", "copy", final],
               check=True, capture_output=True)
print("saved:", final)
print(subprocess.run([FFMPEG, "-i", final], capture_output=True, text=True).stderr.split("Duration:")[1].split(",")[0])
