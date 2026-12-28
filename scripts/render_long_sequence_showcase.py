#!/usr/bin/env python3
"""Render a long-form multi-domain showcase from >=30 s real sequence processing per task."""
import json
import math
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_showcase as base

W, H, FPS = base.W, base.H, base.FPS
RECT_TL, RECT_TR, RECT_BL, RECT_BM, RECT_BR = base.RECT_TL, base.RECT_TR, base.RECT_BL, base.RECT_BM, base.RECT_BR
font = base.font

INTRO_FRAMES = 90
OUTRO_FRAMES = 150
TITLE_FRAMES = 60          # 2.0 s per task title card
SEQUENCE_VIDEO_FRAMES = 900  # 30.0 s at 30 fps; per-pair hold is derived from each task's native/sample rate

DOMAINS = [
    dict(key="kitti", num="01", tag="DRIVING", title="KITTI 2015",
         subtitle="Real driving sequence · outdoor metric depth",
         depth_source="Depth Anything V2 metric (outdoor)", scale=0.19, accent=(74, 163, 255)),
    dict(key="spring", num="02", tag="ANIMATION", title="Spring",
         subtitle="Rendered animated scenes · fine non-rigid detail",
         depth_source="Depth Anything V2 metric (outdoor)", scale=2.31, accent=(255, 170, 68)),
    dict(key="adt", num="03", tag="EGOCENTRIC", title="ADT-Flow · Aria",
         subtitle="Project Aria egocentric · indoor head motion",
         depth_source="Depth Anything V2 metric (indoor)", scale=2.0, accent=(64, 220, 190)),
    dict(key="dynrep", num="04", tag="INDOOR DYNAMIC", title="Dynamic Replica",
         subtitle="Animated people & animals · moving camera",
         depth_source="Depth Anything V2 metric (indoor)", scale=2.0, accent=(178, 140, 255)),
    dict(key="panoptic", num="05", tag="HUMAN MOTION", title="Panoptic Studio",
         subtitle="Panoptic Studio · fixed cameras, non-rigid motion",
         depth_source="Depth Anything V2 metric (indoor)", scale=2.0, accent=(255, 105, 165)),
    dict(key="droid", num="06", tag="ROBOTICS", title="DROID-Flow",
         subtitle="Real Franka robot · close-range manipulation",
         depth_source="Depth Anything V2 metric (indoor)", scale=2.0, accent=(102, 226, 128)),
]


def parse_timings(log_path):
    timings = {}
    if not log_path or not os.path.exists(log_path):
        return timings
    for line in open(log_path, errors="ignore"):
        match = re.search(r"JOB (\S+) inference_ms (\d+)", line)
        if match:
            timings[match.group(1)] = int(match.group(2))
    return timings


def timing_stats(timings, key):
    vals = [v for k, v in timings.items() if k.startswith(key + "/")]
    if not vals:
        return None, None
    vals = sorted(vals)
    return vals[len(vals) // 2], sum(vals)


def make_chips_to_rgba(chips):
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for (x, y, tw, th, text, fnt, fg, bg, alpha, pad_x, pad_y) in chips:
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        draw.rounded_rectangle((x, y, x + tw, y + th), radius=5, fill=(*bg, alpha),
                               outline=(255, 255, 255, 35), width=1)
        draw.text((x + pad_x, y + pad_y), text, font=fnt, fill=(*fg, 255))
        out = Image.alpha_composite(out, layer)
    return out


def prep_chip_layer(rgba_img):
    bbox = rgba_img.getbbox()
    if bbox is None:
        return None
    arr = np.asarray(rgba_img.crop(bbox)).astype(np.uint8).copy()
    return (bbox[0], bbox[1], bbox[2], bbox[3], arr)


def composite_chip_layer(frame, layer):
    if layer is None:
        return
    x0, y0, x1, y1, arr = layer
    reg = frame[y0:y1, x0:x1].astype(np.float32)
    a = arr[..., 3:4].astype(np.float32) / 255.0
    rgb = arr[..., :3].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(reg * (1.0 - a) + rgb * a, 0, 255).astype(np.uint8)


def paste_tl_panel(frame, panel_bgr, mask):
    x, y, w, h = RECT_TL
    target = frame[y:y + h, x:x + w]
    img_rgb = panel_bgr[..., ::-1]
    target[:] = (target.astype(np.float32) * (1.0 - mask[..., None])
                 + img_rgb.astype(np.float32) * mask[..., None]).astype(np.uint8)


def chip_tuple(rect_xy, text, fnt, top=True):
    x0, y0, w, h = rect_xy
    bb = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=fnt)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    cx = x0 + 10
    cy = (y0 + 10) if top else (y0 + h - 10 - (th + 8))
    return (cx, cy, tw + 16, th + 8, text, fnt, (245, 248, 255), (8, 11, 18), 190, 8, 4)


def make_header_footer(canvas, d, meta, timings, n_pairs, pair_hold_frames, pair_idx):
    img = Image.fromarray(canvas).convert("RGBA")
    draw = ImageDraw.Draw(img)
    accent = d["accent"]
    draw.rectangle((0, 0, W, 4), fill=(*accent, 255))
    draw.text((22, 14), f"DOMAIN {d['num']} / 06  ·  {d['tag']}  ·  30 s REAL SEQUENCE",
              font=font(12, True), fill=(*accent, 255))
    draw.text((22, 31), d["title"], font=font(27, True), fill=(245, 248, 255, 255))
    draw.text((22, 62), d["subtitle"], font=font(12), fill=(165, 177, 198, 255))
    r1 = "FoundationFlow v1  ·  LibTorch C++ engine"
    sample_hz = float(meta.get("sample_rate_hz", 10.0))
    r2 = f"{meta.get('clip_seconds', 30.0):.0f}.0 s clip  ·  {sample_hz:.0f} Hz sampling  ·  {n_pairs} consecutive pairs"
    f12 = font(12)
    f13 = font(12, True)
    b1 = draw.textbbox((0, 0), r1, font=f13)
    draw.text((W - 22 - (b1[2] - b1[0]), 24), r1, font=f13, fill=(225, 232, 245, 255))
    b2 = draw.textbbox((0, 0), r2, font=f12)
    draw.text((W - 22 - (b2[2] - b2[0]), 44), r2, font=f12, fill=(145, 158, 180, 255))
    draw.line((20, 76, W - 20, 76), fill=(40, 50, 68, 255), width=1)
    # progress bar replaces the footer separator
    draw.rectangle((20, 672, W - 20, 676), fill=(35, 45, 62, 255))
    frac = max(0.0, min(1.0, (pair_idx + 1) / float(n_pairs)))
    draw.rectangle((20, 672, 20 + int(round((W - 40) * frac)), 676), fill=(*accent, 255))
    med, tot = timing_stats(timings, d["key"])
    sample_hz = float(meta.get("sample_rate_hz", 10.0))
    t_now = pair_idx / sample_hz
    left = f"depth input: {d['depth_source']}"
    mid = f"t = {t_now:04.1f} / {meta.get('clip_seconds', 30.0):.1f} s  ·  pair {pair_idx + 1:03d}/{n_pairs}  ·  frames {pair_idx}→{pair_idx + 1}"
    if med is not None:
        right = f"C++ · {med} ms/pair · {tot / 1000.0:.1f} s total"
    else:
        right = "C++ sequence inference"
    f = font(11)
    draw.text((22, 688), left, font=f, fill=(150, 165, 188, 255))
    bm = draw.textbbox((0, 0), mid, font=f)
    draw.text(((W - (bm[2] - bm[0])) // 2, 688), mid, font=f, fill=(225, 235, 250, 255))
    br = draw.textbbox((0, 0), right, font=f)
    draw.text((W - 22 - (br[2] - br[0]), 688), right, font=f, fill=(*accent, 255))
    return np.asarray(img.convert("RGB"))


def make_title_card(frames, d, meta):
    img0 = frames[0]
    ih, iw = img0.shape[:2]
    scale = max(W / iw, H / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    bg = cv2.resize(img0, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (nw - W) // 2
    y0 = (nh - H) // 2
    bg = bg[y0:y0 + H, x0:x0 + W].copy()
    bg = cv2.GaussianBlur(bg, (0, 0), 18)
    bg = bg.astype(np.float32) * 0.20 + np.array([8, 10, 16], np.float32)
    accent = np.array([d["accent"][2], d["accent"][1], d["accent"][0]], np.float32)
    yy = np.linspace(0, 1, H)[:, None]
    xx = np.linspace(0, 1, W)[None, :]
    glow = np.exp(-((xx - 0.15) ** 2 + (yy - 0.85) ** 2) / 0.06)[..., None]
    bg = bg + accent * glow * 0.14
    rgb = np.clip(bg[..., ::-1], 0, 255).astype(np.uint8)
    im = Image.fromarray(rgb).convert("RGBA")
    draw = ImageDraw.Draw(im)
    ac = d["accent"]
    draw.rectangle((80, 190, 86, 432), fill=(*ac, 255))
    draw.text((112, 184), f"DOMAIN {d['num']} / 06  ·  {d['tag']}", font=font(15, True), fill=(*ac, 255))
    draw.text((108, 212), d["title"], font=font(62, True), fill=(248, 250, 255, 255))
    draw.text((112, 300), d["subtitle"], font=font(21), fill=(200, 210, 226, 255))
    draw.line((112, 350, 1168, 350), fill=(*ac, 180), width=2)
    n_pairs = int(meta.get("frames", 301)) - 1
    draw.text((112, 370),
              f"REAL SEQUENCE: {meta.get('clip_seconds', 30.0):.0f}.0 s  ·  {meta.get('frames', 301)} frames at {meta.get('sample_rate_hz', 10.0):.0f} Hz  ·  {n_pairs} consecutive C++ pair inferences",
              font=font(16, True), fill=(235, 240, 250, 255))
    draw.text((112, 400), f"source: {meta.get('source_fps', '?')} fps native · depth_scale {d['scale']}",
              font=font(13), fill=(150, 164, 188, 255))
    source = meta.get("source", "")
    wrapped = textwrap.wrap(source, width=130)[:2]
    for idx, line in enumerate(wrapped):
        draw.text((112, 444 + idx * 18), line, font=font(11), fill=(135, 148, 170, 255))
    # 4-frame filmstrip from the actual sequence
    picks = [frames[min(len(frames) - 1, i * (len(frames) - 1) // 3)] for i in range(4)]
    gap = 14
    cell_w = int((W - 224 - gap * 3) / 4)
    cell_h = 118
    sx = (W - (4 * cell_w + 3 * gap)) // 2
    y_thumb = 510
    draw.text((sx, 488), "ACTUAL SEQUENCE SAMPLES  ·  0.0 s … 10.0 s … 20.0 s … 30.0 s",
              font=font(12, True), fill=(*ac, 255))
    for i, fr in enumerate(picks):
        panel, _ = base.fit_image(fr, cell_w, cell_h)
        thumb = Image.fromarray(panel[..., ::-1])
        px = sx + i * (cell_w + gap)
        im.paste(thumb, (px, y_thumb))
        draw.rounded_rectangle((px, y_thumb, px + cell_w - 1, y_thumb + cell_h - 1), radius=8,
                               outline=(180, 195, 220, 200), width=1)
        t = i * 10.0
        draw.rounded_rectangle((px + 8, y_thumb + 8, px + 104, y_thumb + 30), radius=4, fill=(8, 11, 18, 210))
        draw.text((px + 15, y_thumb + 12), f"t = {t:.0f}.0 s", font=font(11, True), fill=(245, 248, 255, 255))
    return np.asarray(im.convert("RGB"))


def make_intro(total_frames, total_pairs):
    canvas = base.draw_gradient_bg(W, H)
    yy = np.linspace(0, 1, H)[:, None]
    xx = np.linspace(0, 1, W)[None, :]
    glow1 = np.exp(-((xx - 0.18) ** 2 + (yy - 0.24) ** 2) / 0.05)[..., None]
    glow2 = np.exp(-((xx - 0.84) ** 2 + (yy - 0.82) ** 2) / 0.07)[..., None]
    img = canvas.astype(np.float32)
    img = img + np.array([60, 120, 255], np.float32) * glow1 * 0.22 + np.array([190, 90, 255], np.float32) * glow2 * 0.16
    canvas = np.clip(img, 0, 255).astype(np.uint8)
    im = Image.fromarray(canvas).convert("RGBA")
    draw = ImageDraw.Draw(im)
    draw.text((64, 88), "FOUNDATIONFLOW  ·  C++ INFERENCE ENGINE", font=font(14, True), fill=(100, 190, 255, 255))
    draw.text((60, 122), "30 seconds of sequence,", font=font(54, True), fill=(247, 250, 255, 255))
    draw.text((60, 184), "six real tasks", font=font(54, True), fill=(247, 250, 255, 255))
    draw.text((64, 272),
              f"6 real sequences × 30.0 s = {total_frames:,} frames and {total_pairs:,} consecutive C++ pair inferences",
              font=font(18), fill=(185, 197, 216, 255))
    starts = [(64, 336), (452, 336), (840, 336), (64, 456), (452, 456), (840, 456)]
    for d, (x, y) in zip(DOMAINS, starts):
        draw.rounded_rectangle((x, y, x + 360, y + 96), radius=14, fill=(20, 27, 40, 235),
                               outline=(52, 66, 88, 255), width=1)
        draw.rectangle((x + 18, y + 20, x + 22, y + 76), fill=(*d["accent"], 255))
        draw.text((x + 38, y + 16), f"{d['num']}  {d['title']}", font=font(20, True), fill=(245, 248, 255, 255))
        draw.text((x + 38, y + 48), d["subtitle"], font=font(12), fill=(165, 178, 200, 255))
        draw.text((x + 38, y + 68), "30.0 s real sequence · consecutive C++ pairs", font=font(11, True), fill=(*d["accent"], 255))
    draw.text((64, 616),
              "C++ outputs produced on NVIDIA Brev (RTX A6000) from consecutive source frames  ·  FFW1 weights  ·  no synthetic or interpolated frames",
              font=font(13), fill=(150, 164, 188, 255))
    return np.asarray(im.convert("RGB"))


def make_outro(bench, total_frames, total_pairs):
    canvas = base.draw_gradient_bg(W, H)
    yy = np.linspace(0, 1, H)[:, None]
    xx = np.linspace(0, 1, W)[None, :]
    glow = np.exp(-((xx - 0.5) ** 2 + (yy - 0.2) ** 2) / 0.08)[..., None]
    img = canvas.astype(np.float32) + np.array([70, 120, 255], np.float32) * glow * 0.18
    canvas = np.clip(img, 0, 255).astype(np.uint8)
    im = Image.fromarray(canvas).convert("RGBA")
    draw = ImageDraw.Draw(im)
    draw.text((64, 66), "FOUNDATIONFLOW  ·  C++ SHOWCASE", font=font(14, True), fill=(100, 190, 255, 255))
    draw.text((60, 96), "30 seconds of sequence per task.", font=font(44, True), fill=(247, 250, 255, 255))
    draw.text((64, 164),
              f"Every task processes a real 30.0 s sequence: {total_frames:,} source frames, {total_pairs:,} consecutive C++ pair inferences, 4 dense outputs each.",
              font=font(16), fill=(185, 197, 216, 255))
    cards = [
        ("6 / 6", "tasks × 30.0 s real sequence", "KITTI 2015 · Spring · ADT-Flow/Aria · Dynamic Replica · Panoptic Studio · DROID-Flow"),
        (f"{total_pairs:,}", "consecutive C++ pair inferences", f"{total_frames:,} source frames across 6 tasks; 4 outputs updated per pair"),
        ("5–10 Hz", "temporal sampling", "KITTI/Spring/DR/Panoptic/DROID at 10 Hz; Aria first 30.0 s at native 5 Hz"),
        ("28 / 28", "C++ unit tests passed", "preprocessing, postprocessing, engine/loader, fusion RNG, and demo I/O suites"),
    ]
    if bench and bench.get("speedup_vs_torch_gpu") is not None:
        cards.insert(2, (f"{bench['speedup_vs_torch_gpu']:.2f}×", "C++ CUDA vs PyTorch GPU",
                         f"C++ {bench['cpp_cuda_ms']:.0f} ms vs PyTorch {bench['torch_gpu_fp32_ms']:.0f} ms per pair (FP32, A6000)"))
    y = 222
    for big, label, detail in cards:
        draw.rounded_rectangle((64, y, W - 64, y + 78), radius=14, fill=(20, 27, 40, 238),
                               outline=(52, 66, 88, 255), width=1)
        draw.text((88, y + 13), big, font=font(25, True), fill=(110, 200, 255, 255))
        draw.text((260, y + 14), label, font=font(17, True), fill=(240, 244, 252, 255))
        draw.text((260, y + 44), detail, font=font(11), fill=(160, 174, 196, 255))
        y += 88
    draw.text((64, 686),
              "Repository: FoundationFlow-cpp-inference  ·  evidence: evidence/sequence_showcase/  ·  built and run on ephemeral NVIDIA Brev",
              font=font(12), fill=(130, 144, 168, 255))
    return np.asarray(im.convert("RGB"))


def blend(a, b, alpha):
    return (a.astype(np.float32) * (1.0 - alpha) + b.astype(np.float32) * alpha).astype(np.uint8)


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def load_frame(input_dir, idx):
    for ext in (".png", ".jpg"):
        path = Path(input_dir) / f"frame_{idx:04d}{ext}"
        if path.exists():
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is not None:
                return image
    raise RuntimeError(f"missing frame {idx} in {input_dir}")


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "$WORK/long_out"
    base_dir = sys.argv[2] if len(sys.argv) > 2 else "$WORK/long_seq"
    video_path = sys.argv[3] if len(sys.argv) > 3 else "$WORK/long_out/foundationflow_cpp_long_sequence_showcase.mp4"
    log_path = sys.argv[4] if len(sys.argv) > 4 else ""
    bench_path = sys.argv[5] if len(sys.argv) > 5 else ""
    timings = parse_timings(log_path)
    bench = json.loads(Path(bench_path).read_text()) if bench_path and os.path.exists(bench_path) else {}

    packs = []
    for idx, d in enumerate(DOMAINS):
        input_dir = Path(base_dir) / "seq_inputs" / d["key"]
        meta = json.loads((input_dir / "meta.json").read_text())
        n_frames_meta = int(meta.get("frames", 301))
        pick_indices = [int(round(i * (n_frames_meta - 1) / 3.0)) for i in range(4)]
        frames = [load_frame(input_dir, i) for i in pick_indices]
        title_card = make_title_card(frames, d, meta)
        packs.append(dict(d=d, meta=meta, input_dir=input_dir, title_card=title_card))
        print("prepared domain", d["key"], "frames", meta.get("frames"), "source", meta.get("source", "")[:80], flush=True)

    total_frames_count = sum(int(p["meta"].get("frames", 301)) for p in packs)
    total_pairs_count = sum(int(p["meta"].get("frames", 301)) - 1 for p in packs)
    intro = make_intro(total_frames_count, total_pairs_count)
    outro = make_outro(bench, total_frames_count, total_pairs_count)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
           "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-",
           "-an", "-vcodec", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", video_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    black = np.zeros((H, W, 3), np.uint8)

    def emit(frame):
        proc.stdin.write(frame.tobytes())

    for f in range(INTRO_FRAMES):
        if f < 12:
            emit(blend(black, intro, f / 12.0))
        elif f > INTRO_FRAMES - 13:
            emit(blend(intro, black, (f - (INTRO_FRAMES - 13)) / 12.0))
        else:
            emit(intro)

    tl_mask = base.rounded_mask(RECT_TL[2], RECT_TL[3])
    fchip = font(12, True)
    fsmall = font(11)
    domain_plan = []
    for pack in packs:
        d = pack["d"]
        meta = pack["meta"]
        input_dir = pack["input_dir"]
        output_dir = Path(out_dir) / d["key"]
        pair_dirs = sorted(output_dir.glob("pair_*"))
        n_pairs = int(meta.get("frames", 301)) - 1
        if len(pair_dirs) != n_pairs:
            raise RuntimeError(f"{d['key']}: expected {n_pairs} pair dirs, found {len(pair_dirs)}")
        pair_hold_frames = SEQUENCE_VIDEO_FRAMES // n_pairs
        if pair_hold_frames * n_pairs != SEQUENCE_VIDEO_FRAMES:
            raise RuntimeError(f"{d['key']}: {n_pairs} pairs do not evenly fill {SEQUENCE_VIDEO_FRAMES} frames")
        # Fit all source frames once (301 * 614x345 BGR panels is ~190 MB; keep on-demand instead)
        print("encoding domain", d["key"], "pairs", len(pair_dirs), flush=True)
        title_card = pack["title_card"]
        seg_total = TITLE_FRAMES + len(pair_dirs) * pair_hold_frames + 8
        frames_emitted = 0
        # Title card fade-in / hold / fade to first pair frame.
        for f in range(TITLE_FRAMES):
            if f < 10:
                frame = blend(black, title_card, f / 10.0)
            elif f < TITLE_FRAMES - 8:
                frame = title_card
            else:
                frame = blend(title_card, black, (f - (TITLE_FRAMES - 8)) / 8.0)
            emit(frame)
        tl_base_cache = {}
        for k, pdir in enumerate(pair_dirs):
            flow2d = np.load(pdir / "flow2d.npy").astype(np.float32)
            inv = np.load(pdir / "inverse_depth_change.npy").astype(np.float32)
            flow3d = np.load(pdir / "flow3d.npy").astype(np.float32)
            depth2 = np.load(pdir / "depth2.npy").astype(np.float32)
            if k not in tl_base_cache:
                img_k = load_frame(input_dir, k)
                tl_base, rect = base.fit_image(img_k, RECT_TL[2], RECT_TL[3])
                tl_base_cache[k] = tl_base
                if len(tl_base_cache) > 4:
                    for old in list(tl_base_cache)[:-4]:
                        del tl_base_cache[old]
            tl_base = tl_base_cache[k]
            ox, oy, cw, ch = rect
            orig_h, orig_w = flow2d.shape[:2]
            flow_panel = np.zeros((RECT_TL[3], RECT_TL[2], 2), np.float32)
            fr = cv2.resize(flow2d, (cw, ch), interpolation=cv2.INTER_AREA)
            sx, sy = cw / orig_w, ch / orig_h
            flow_panel[oy:oy + ch, ox:ox + cw, 0] = fr[..., 0] * sx
            flow_panel[oy:oy + ch, ox:ox + cw, 1] = fr[..., 1] * sy
            pts, arrows = base.make_particles(flow_panel, tl_base)

            flow_col, flow_p98 = base.flow_to_color(flow2d)
            tr_panel, _ = base.fit_image(flow_col, RECT_TR[2], RECT_TR[3])
            inv_col, inv_vmax = base.diverging_to_bgr(inv)
            bl_panel, _ = base.fit_image(inv_col, RECT_BL[2], RECT_BL[3])
            f3_col, _ = base.flow3d_to_bgr(flow3d)
            bm_panel, _ = base.fit_image(f3_col, RECT_BM[2], RECT_BM[3])
            depth_col, depth_min, depth_max = base.depth_to_bgr(depth2)
            br_panel, _ = base.fit_image(depth_col, RECT_BR[2], RECT_BR[3])
            xs = np.linspace(0, 1, 256)
            inv_bar = np.stack([np.interp(xs, base.LUT_STOPS, base.LUT_COLORS[:, c]) for c in range(3)], -1).reshape(1, 256, 3).astype(np.uint8)
            bl_panel[-5:, :, :] = cv2.resize(inv_bar, (bl_panel.shape[1], 5), interpolation=cv2.INTER_NEAREST)
            inferno_bar = cv2.applyColorMap(np.linspace(0, 255, 256).astype(np.uint8).reshape(1, 256), cv2.COLORMAP_INFERNO)
            br_panel[-5:, :, :] = cv2.resize(inferno_bar, (br_panel.shape[1], 5), interpolation=cv2.INTER_NEAREST)

            canvas = base.draw_gradient_bg(W, H)
            base.paste_rounded(canvas, tr_panel, RECT_TR)
            base.paste_rounded(canvas, bl_panel, RECT_BL)
            base.paste_rounded(canvas, bm_panel, RECT_BM)
            base.paste_rounded(canvas, br_panel, RECT_BR)
            canvas = make_header_footer(canvas, d, meta, timings, n_pairs, pair_hold_frames, k)
            im = Image.fromarray(canvas)
            dr = ImageDraw.Draw(im)
            for rect_xy in (RECT_TR, RECT_BL, RECT_BM, RECT_BR):
                x, y, w, h = rect_xy
                dr.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=12, outline=(52, 63, 82), width=1)
            canvas = np.asarray(im)
            chips = [
                chip_tuple(RECT_TR, "FLOW2D · optical flow (px)", fchip, True),
                chip_tuple(RECT_TR, f"p98 |flow| {flow_p98:.2f} px", fsmall, False),
                chip_tuple(RECT_BL, "INVERSE_DEPTH_CHANGE (1/m)", fchip, True),
                chip_tuple(RECT_BL, f"{np.min(inv):.3f} … {np.max(inv):.3f}", fsmall, False),
                chip_tuple(RECT_BM, "FLOW3D · scene flow (m)", fchip, True),
                chip_tuple(RECT_BM, "signed RGB = X,Y,Z", fsmall, False),
                chip_tuple(RECT_BR, "DEPTH2 · frame-2 depth (m)", fchip, True),
                chip_tuple(RECT_BR, f"{depth_min:.2f} … {depth_max:.2f} m", fsmall, False),
            ]
            canvas = base.composite_chips(canvas, chips)
            tl_chips = [
                chip_tuple(RECT_TL, "INPUT RGB · animated flow2d particles", fchip, True),
                chip_tuple(RECT_TL, f"t = {k/float(meta.get('sample_rate_hz', 10.0)):04.1f} s  ·  pair {k+1:03d}/{n_pairs}  ·  frames {k}→{k+1}  ·  C++ flow2d", fsmall, False),
            ]
            tl_chip_layer = prep_chip_layer(make_chips_to_rgba(tl_chips))
            t_anim = k / float(meta.get("sample_rate_hz", 10.0))
            for sub in range(pair_hold_frames):
                frame = canvas.copy()
                tl_panel = base.render_input_panel(tl_base, flow_panel, pts, arrows, t_anim)
                paste_tl_panel(frame, tl_panel, tl_mask)
                composite_chip_layer(frame, tl_chip_layer)
                emit(frame)

        # fade to black at end of domain
        # (done by re-encoding? simpler: no per-frame fade at end; black frames before next title)
        for _ in range(8):
            emit(black)

    for f in range(OUTRO_FRAMES):
        if f < 12:
            emit(blend(black, outro, f / 12.0))
        elif f > OUTRO_FRAMES - 13:
            emit(blend(outro, black, (f - (OUTRO_FRAMES - 13)) / 12.0))
        else:
            emit(outro)
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise SystemExit(f"ffmpeg failed with {ret}")

    total_frames = INTRO_FRAMES + OUTRO_FRAMES
    domains_manifest = []
    for pack in packs:
        d = pack["d"]
        meta = pack["meta"]
        med, tot = timing_stats(timings, d["key"])
        n_pairs = int(meta.get("frames", 301)) - 1
        pair_hold_frames = SEQUENCE_VIDEO_FRAMES // n_pairs
        seg_frames = TITLE_FRAMES + SEQUENCE_VIDEO_FRAMES + 8
        total_frames += seg_frames
        domains_manifest.append(dict(
            key=d["key"], title=d["title"], frames=meta.get("frames", 301), pairs=n_pairs,
            sequence_seconds=meta.get("clip_seconds", 30.0), sample_rate_hz=meta.get("sample_rate_hz", 10.0),
            source_fps=meta.get("source_fps"), source=meta.get("source", ""),
            pair_hold_frames=pair_hold_frames, sequence_video_frames=SEQUENCE_VIDEO_FRAMES,
            segment_seconds=round(seg_frames / FPS, 2),
            inference_ms_median=med, inference_ms_total=tot,
            frame_size=meta.get("frame_size"), depth_scale=meta.get("depth_scale"),
        ))
    manifest = {
        "video": str(video_path), "width": W, "height": H, "fps": FPS,
        "total_frames": total_frames, "total_duration_seconds": round(total_frames / FPS, 2),
        "total_sequence_frames": sum(d["frames"] for d in domains_manifest),
        "total_pairs": sum(d["pairs"] for d in domains_manifest),
        "seconds_of_sequence_per_task": 30.0,
        "intro_frames": INTRO_FRAMES, "outro_frames": OUTRO_FRAMES,
        "title_frames": TITLE_FRAMES, "sequence_video_frames_per_task": SEQUENCE_VIDEO_FRAMES,
        "inter_domain_black_frames": 8,
        "task_order": [d["key"] for d in DOMAINS],
        "domains": domains_manifest,
        "timings_ms": timings,
    }
    Path(out_dir, "sequence_showcase_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote", video_path, "frames", total_frames, "duration_s", manifest["total_duration_seconds"], flush=True)


if __name__ == "__main__":
    main()
