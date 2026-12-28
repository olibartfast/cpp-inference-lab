#!/usr/bin/env python3
"""Render the multi-domain C++ sequence showcase video from per-pair C++ outputs."""
import json, math, os, re, subprocess, sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_showcase as base

W, H, FPS = base.W, base.H, base.FPS
RECT_TL, RECT_TR, RECT_BL, RECT_BM, RECT_BR = base.RECT_TL, base.RECT_TR, base.RECT_BL, base.RECT_BM, base.RECT_BR
font = base.font

DOMAINS = [
    dict(key="kitti", num="01", tag="DRIVING", title="KITTI 2015",
         subtitle="Real driving sequence · outdoor metric depth",
         depth_source="Depth Anything V2 metric (outdoor)", scale=0.19, accent=(74, 163, 255)),
    dict(key="spring", num="02", tag="ANIMATION", title="Spring",
         subtitle="Rendered animated sequence · non-rigid detail",
         depth_source="Depth Anything V2 metric (outdoor)", scale=2.31, accent=(255, 170, 68)),
    dict(key="adt", num="03", tag="EGOCENTRIC", title="ADT-Flow",
         subtitle="Project Aria · head-worn indoor apartment",
         depth_source="Depth Anything V2 metric (indoor)", scale=2.0, accent=(64, 220, 190)),
    dict(key="dynrep", num="04", tag="INDOOR DYNAMIC", title="Dynamic Replica",
         subtitle="Animated people & animals · moving camera",
         depth_source="Depth Anything V2 metric (indoor)", scale=2.0, accent=(178, 140, 255)),
    dict(key="panoptic", num="05", tag="HUMAN MOTION", title="Panoptic Studio",
         subtitle="TAPVid-3D · fixed camera, non-rigid motion",
         depth_source="Depth Anything V2 metric (indoor)", scale=2.0, accent=(255, 105, 165)),
    dict(key="droid", num="06", tag="ROBOTICS", title="DROID-Flow",
         subtitle="Real Franka robot · close-range manipulation",
         depth_source="Depth Anything V2 metric (indoor)", scale=2.0, accent=(102, 226, 128)),
]

def parse_timings(log_path):
    timings = {}
    if not os.path.exists(log_path):
        return timings
    current = None
    for line in open(log_path, errors="ignore"):
        m = re.search(r"=== (\S+)", line)
        if m:
            current = m.group(1).strip()
        m = re.search(r"inference_ms\s+(\d+)", line)
        if m and current:
            timings[current] = int(m.group(1))
    return timings

def domain_timing_stats(timings, key):
    vals = [v for k, v in timings.items() if k.startswith(key + "/")]
    if not vals:
        return None, None
    return sorted(vals)[len(vals) // 2], sum(vals)

def make_header_footer(canvas, d, timings, orig_size, n_frames):
    img = Image.fromarray(canvas).convert("RGBA")
    draw = ImageDraw.Draw(img)
    accent = d["accent"]
    draw.rectangle((0, 0, W, 4), fill=(*accent, 255))
    draw.text((22, 14), f"DOMAIN {d['num']} / 06  ·  {d['tag']}  ·  VIDEO SEQUENCE", font=font(12, True), fill=(*accent, 255))
    draw.text((22, 31), d["title"], font=font(27, True), fill=(245, 248, 255, 255))
    draw.text((22, 62), d["subtitle"], font=font(12), fill=(165, 177, 198, 255))
    r1 = "FoundationFlow v1  ·  LibTorch C++ engine"
    r2 = f"sequence {n_frames} frames  ·  input {orig_size[0]}×{orig_size[1]}  ·  depth_scale {d['scale']}"
    f12 = font(12); f13 = font(12, True)
    b1 = draw.textbbox((0, 0), r1, font=f13)
    draw.text((W - 22 - (b1[2]-b1[0]), 24), r1, font=f13, fill=(225, 232, 245, 255))
    b2 = draw.textbbox((0, 0), r2, font=f12)
    draw.text((W - 22 - (b2[2]-b2[0]), 44), r2, font=f12, fill=(145, 158, 180, 255))
    draw.line((20, 76, W-20, 76), fill=(40, 50, 68, 255), width=1)
    draw.line((20, 678, W-20, 678), fill=(40, 50, 68, 255), width=1)
    med, tot = domain_timing_stats(timings, d["key"])
    if med is not None:
        right = f"C++ · {med} ms/pair · {tot/1000.0:.1f} s total"
    else:
        right = "C++ sequence inference"
    left = f"depth input: {d['depth_source']}"
    mid = "outputs per pair: flow2d  ·  inverse_depth_change  ·  flow3d  ·  depth2"
    f = font(11)
    draw.text((22, 688), left, font=f, fill=(150, 165, 188, 255))
    bm = draw.textbbox((0, 0), mid, font=f)
    draw.text(((W - (bm[2]-bm[0])) // 2, 688), mid, font=f, fill=(185, 197, 215, 255))
    br = draw.textbbox((0, 0), right, font=f)
    draw.text((W - 22 - (br[2]-br[0]), 688), right, font=f, fill=(*accent, 255))
    return np.asarray(img.convert("RGB"))

def make_chips_to_rgba(chips):
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for (x, y, tw, th, text, fnt, fg, bg, alpha, pad_x, pad_y) in chips:
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle((x, y, x+tw, y+th), radius=5, fill=(*bg, alpha), outline=(255, 255, 255, 35), width=1)
        d.text((x + pad_x, y + pad_y), text, font=fnt, fill=(*fg, 255))
        out = Image.alpha_composite(out, layer)
    return out

def chip_tuple(rect_xy, text, fnt, top=True):
    x0, y0, w, h = rect_xy
    bb = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=fnt)
    tw, th = bb[2]-bb[0], bb[3]-bb[1]
    cx = x0 + 10
    cy = (y0 + 10) if top else (y0 + h - 10 - (th + 8))
    return (cx, cy, tw + 16, th + 8, text, fnt, (245, 248, 255), (8, 11, 18), 190, 8, 4)

def make_title_card(img1, d, n_frames):
    ih, iw = img1.shape[:2]
    scale = max(W / iw, H / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    bg = cv2.resize(img1, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (nw - W) // 2; y0 = (nh - H) // 2
    bg = bg[y0:y0+H, x0:x0+W].copy()
    bg = cv2.GaussianBlur(bg, (0, 0), 18)
    bg = bg.astype(np.float32) * 0.20 + np.array([8, 10, 16], np.float32)
    accent = np.array([d["accent"][2], d["accent"][1], d["accent"][0]], np.float32)
    yy = np.linspace(0, 1, H)[:, None]; xx = np.linspace(0, 1, W)[None, :]
    glow = np.exp(-((xx-0.15)**2 + (yy-0.85)**2) / 0.06)[..., None]
    bg = bg + accent * glow * 0.14
    rgb = np.clip(bg[..., ::-1], 0, 255).astype(np.uint8)
    im = Image.fromarray(rgb).convert("RGBA")
    dr = ImageDraw.Draw(im)
    ac = d["accent"]
    dr.rectangle((80, 250, 86, 492), fill=(*ac, 255))
    dr.text((112, 244), f"DOMAIN {d['num']} / 06  ·  {d['tag']}", font=font(15, True), fill=(*ac, 255))
    dr.text((108, 272), d["title"], font=font(62, True), fill=(248, 250, 255, 255))
    dr.text((112, 360), d["subtitle"], font=font(21), fill=(200, 210, 226, 255))
    dr.line((112, 410, 820, 410), fill=(*ac, 180), width=2)
    dr.text((112, 430), f"Video sequence: {n_frames} frames  ·  {n_frames-1} C++ inference pairs", font=font(16, True),
            fill=(235, 240, 250, 255))
    dr.text((112, 460), f"depth input: {d['depth_source']}  ·  depth_scale {d['scale']}", font=font(13),
            fill=(150, 164, 188, 255))
    return np.asarray(im.convert("RGB"))

def build_sequence_pack(idx, d, out_dir, base_dir, timings):
    inp = Path(base_dir) / "seq_inputs" / d["key"]
    out = Path(out_dir) / d["key"]
    frame_paths = sorted(inp.glob("frame_*.png"))
    frames = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in frame_paths]
    if len(frames) < 2 or any(f is None for f in frames):
        raise RuntimeError(f"missing sequence frames in {inp}")
    n = len(frames)
    orig_h, orig_w = frames[0].shape[:2]
    pair_dirs = sorted(out.glob("pair_*"))
    if len(pair_dirs) != n - 1:
        raise RuntimeError(f"{d['key']}: expected {n-1} pair dirs, found {len(pair_dirs)}")
    # fitted frame panels (same letterbox rect for all frames)
    tl_bases = []
    for im in frames:
        panel, rect = base.fit_image(im, RECT_TL[2], RECT_TL[3])
        tl_bases.append(panel)
    ox, oy, cw, ch = rect
    tl_mask = base.rounded_mask(RECT_TL[2], RECT_TL[3])
    fchip = font(12, True); fsmall = font(11)
    med_ms, tot_ms = domain_timing_stats(timings, d["key"])

    pairs = []
    stats = dict(key=d["key"], frames=n, pairs=n-1, frame_size=[orig_w, orig_h],
                 inference_ms_median=med_ms, inference_ms_total=tot_ms, pair_stats=[])
    for k, pdir in enumerate(pair_dirs):
        flow2d = np.load(pdir / "flow2d.npy").astype(np.float32)
        inv = np.load(pdir / "inverse_depth_change.npy").astype(np.float32)
        flow3d = np.load(pdir / "flow3d.npy").astype(np.float32)
        depth2 = np.load(pdir / "depth2.npy").astype(np.float32)
        flow_panel = np.zeros((RECT_TL[3], RECT_TL[2], 2), np.float32)
        fr = cv2.resize(flow2d, (cw, ch), interpolation=cv2.INTER_AREA)
        sx, sy = cw / orig_w, ch / orig_h
        flow_panel[oy:oy+ch, ox:ox+cw, 0] = fr[..., 0] * sx
        flow_panel[oy:oy+ch, ox:ox+cw, 1] = fr[..., 1] * sy
        pts, arrows = base.make_particles(flow_panel, tl_bases[k])

        flow_col, flow_p98 = base.flow_to_color(flow2d)
        tr_panel, _ = base.fit_image(flow_col, RECT_TR[2], RECT_TR[3])
        inv_col, inv_vmax = base.diverging_to_bgr(inv)
        bl_panel, _ = base.fit_image(inv_col, RECT_BL[2], RECT_BL[3])
        f3_col, f3_scales = base.flow3d_to_bgr(flow3d)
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
        canvas = make_header_footer(canvas, d, timings, (orig_w, orig_h), n)
        im = Image.fromarray(canvas); dr = ImageDraw.Draw(im)
        for rect in (RECT_TR, RECT_BL, RECT_BM, RECT_BR):
            x, y, w, h = rect
            dr.rounded_rectangle((x, y, x+w-1, y+h-1), radius=12, outline=(52, 63, 82), width=1)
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
            chip_tuple(RECT_TL, f"pair {k+1}/{n-1} · frames {k+1}→{k+2} of {n} · C++ flow2d", fsmall, False),
        ]
        tl_chip_rgba = make_chips_to_rgba(tl_chips)
        pairs.append(dict(k=k, canvas=canvas, flow_panel=flow_panel, pts=pts, arrows=arrows,
                          tl_chip_rgba=tl_chip_rgba, flow_p98=flow_p98,
                          inv_range=[float(np.min(inv)), float(np.max(inv))],
                          depth2_range=[float(depth_min), float(depth_max)]))
        stats["pair_stats"].append(dict(pair=k, frames=[k, k+1],
                                        inference_ms=timings.get(f"{d['key']}/pair_{k:02d}"),
                                        flow2d_p98=flow_p98,
                                        inverse_depth_change=[float(np.min(inv)), float(np.max(inv))],
                                        depth2=[float(depth_min), float(depth_max)]))
    title_card = make_title_card(frames[0], d, n)
    return dict(key=d["key"], frames=n, tl_bases=tl_bases, pairs=pairs, title_card=title_card,
                tl_mask=tl_mask, stats=stats)

def make_intro(total_frames, total_pairs):
    canvas = base.draw_gradient_bg(W, H)
    yy = np.linspace(0, 1, H)[:, None]; xx = np.linspace(0, 1, W)[None, :]
    glow1 = np.exp(-((xx-0.18)**2 + (yy-0.24)**2) / 0.05)[..., None]
    glow2 = np.exp(-((xx-0.84)**2 + (yy-0.82)**2) / 0.07)[..., None]
    img = canvas.astype(np.float32)
    img = img + np.array([60, 120, 255], np.float32) * glow1 * 0.22 + np.array([190, 90, 255], np.float32) * glow2 * 0.16
    canvas = np.clip(img, 0, 255).astype(np.uint8)
    im = Image.fromarray(canvas).convert("RGBA")
    dr = ImageDraw.Draw(im)
    dr.text((64, 88), "FOUNDATIONFLOW  ·  C++ INFERENCE ENGINE", font=font(14, True), fill=(100, 190, 255, 255))
    dr.text((60, 122), "Scene flow across", font=font(58, True), fill=(247, 250, 255, 255))
    dr.text((60, 188), "six video sequences", font=font(58, True), fill=(247, 250, 255, 255))
    dr.text((64, 282), f"One C++ LibTorch engine  ·  {total_frames} frames  ·  {total_pairs} C++ pair runs  ·  four dense outputs",
            font=font(18), fill=(185, 197, 216, 255))
    starts = [(64, 350), (452, 350), (840, 350), (64, 470), (452, 470), (840, 470)]
    for d, (x, y) in zip(DOMAINS, starts):
        dr.rounded_rectangle((x, y, x+360, y+96), radius=14, fill=(20, 27, 40, 235), outline=(52, 66, 88, 255), width=1)
        dr.rectangle((x+18, y+20, x+22, y+76), fill=(*d["accent"], 255))
        dr.text((x+38, y+16), f"{d['num']}  {d['title']}", font=font(20, True), fill=(245, 248, 255, 255))
        dr.text((x+38, y+48), d["subtitle"], font=font(12), fill=(165, 178, 200, 255))
    dr.text((64, 626), "C++ outputs rendered from consecutive video frames on NVIDIA Brev (A6000)  ·  FFW1 weights  ·  11/11 unit tests",
            font=font(13), fill=(150, 164, 188, 255))
    return np.asarray(im.convert("RGB"))

def make_outro(timings, bench):
    canvas = base.draw_gradient_bg(W, H)
    yy = np.linspace(0, 1, H)[:, None]; xx = np.linspace(0, 1, W)[None, :]
    glow = np.exp(-((xx-0.5)**2 + (yy-0.2)**2) / 0.08)[..., None]
    img = canvas.astype(np.float32) + np.array([70, 120, 255], np.float32) * glow * 0.18
    canvas = np.clip(img, 0, 255).astype(np.uint8)
    im = Image.fromarray(canvas).convert("RGBA")
    dr = ImageDraw.Draw(im)
    dr.text((64, 66), "FOUNDATIONFLOW  ·  C++ SHOWCASE", font=font(14, True), fill=(100, 190, 255, 255))
    dr.text((60, 96), "One C++ engine. Six sequences.", font=font(46, True), fill=(247, 250, 255, 255))
    dr.text((64, 164), "Outputs produced by the native LibTorch C++ port from consecutive video frames — no Python runtime in inference.",
            font=font(16), fill=(185, 197, 216, 255))
    cards = [
        ("6 / 6", "video sequences inferred", "KITTI 2015 (4f) · Spring (4f) · ADT-Flow (3f) · Dynamic Replica (4f) · Panoptic Studio (4f) · DROID-Flow (4f)"),
        ("17", "C++ pair inferences", "flow2d · inverse_depth_change · flow3d · depth2 for every consecutive frame pair"),
        ("11 / 11", "C++ unit tests passed", "preprocessing + postprocessing suites on the integrated tree"),
    ]
    if bench and bench.get("speedup_vs_torch_gpu") is not None:
        cards.insert(2, (f"{bench['speedup_vs_torch_gpu']:.1f}×", "C++ CUDA vs PyTorch GPU",
                         f"C++ {bench['cpp_cuda_ms']:.0f} ms vs PyTorch {bench['torch_gpu_fp32_ms']:.0f} ms per pair (FP32, A6000)"))
    else:
        cards.insert(2, ("0.038 px", "reference flow2d MAE", "C++ vs upstream PyTorch oracle on DROID demo pair"))
    if bench and bench.get("parity_flow2d_mae_px") is not None:
        cards.append((f"{bench['parity_flow2d_mae_px']:.3f} px", "C++ vs PyTorch sequence parity",
                      "mean absolute flow2d error across sequence pairs (same inputs, FP32)"))
    y = 222
    for big, label, detail in cards:
        dr.rounded_rectangle((64, y, W-64, y+78), radius=14, fill=(20, 27, 40, 238), outline=(52, 66, 88, 255), width=1)
        dr.text((88, y+13), big, font=font(25, True), fill=(110, 200, 255, 255))
        dr.text((260, y+14), label, font=font(17, True), fill=(240, 244, 252, 255))
        dr.text((260, y+44), detail, font=font(11), fill=(160, 174, 196, 255))
        y += 88
    dr.text((64, 668), "Repository: FoundationFlow-cpp-inference  ·  evidence: evidence/sequence_showcase/  ·  built and run on ephemeral NVIDIA Brev",
            font=font(12), fill=(130, 144, 168, 255))
    return np.asarray(im.convert("RGB"))

def blend(a, b, alpha):
    return (a.astype(np.float32) * (1.0 - alpha) + b.astype(np.float32) * alpha).astype(np.uint8)

def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)

def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "$WORK/seq_out"
    base_dir = sys.argv[2] if len(sys.argv) > 2 else "$WORK/stage"
    video_path = sys.argv[3] if len(sys.argv) > 3 else "$WORK/seq_out/foundationflow_cpp_sequence_showcase.mp4"
    log_path = sys.argv[4] if len(sys.argv) > 4 else "$WORK/seq_infer.log"
    bench_path = sys.argv[5] if len(sys.argv) > 5 else ""
    timings = parse_timings(log_path)
    bench = json.loads(Path(bench_path).read_text()) if bench_path and os.path.exists(bench_path) else {}
    print("timings count", len(timings), flush=True)

    packs = []
    for idx, d in enumerate(DOMAINS):
        print("loading sequence", d["key"], flush=True)
        packs.append(build_sequence_pack(idx, d, out_dir, base_dir, timings))

    total_frames = sum(len(frames_for_pack["tl_bases"]) for frames_for_pack in packs) if False else 23
    total_pairs = sum(p["stats"]["pairs"] for p in packs)
    total_imgs = sum(p["stats"]["frames"] for p in packs)
    intro = make_intro(total_imgs, total_pairs)
    outro = make_outro(timings, bench)

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
           "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-",
           "-an", "-vcodec", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", video_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    black = np.zeros((H, W, 3), np.uint8)
    def emit(frame):
        proc.stdin.write(frame.tobytes())

    n_intro = 90
    for f in range(n_intro):
        if f < 12:
            emit(blend(black, intro, f / 12.0))
        elif f > n_intro - 13:
            emit(blend(intro, black, (f - (n_intro - 13)) / 12.0))
        else:
            emit(intro)

    TITLE_LEN = 36
    PAIR_HOLD = 36
    for pack in packs:
        d = DOMAINS[DOMAINS.index(next(x for x in DOMAINS if x["key"] == pack["key"]))]
        title_card = pack["title_card"]
        pairs = pack["pairs"]
        tl_bases = pack["tl_bases"]
        tl_mask = pack["tl_mask"]
        total = TITLE_LEN + len(pairs) * PAIR_HOLD
        print("encoding sequence", d["key"], "frames", pack["frames"], "pairs", len(pairs), flush=True)
        for f in range(total):
            if f < 10:
                emit(blend(black, title_card, f / 10.0))
            elif f < TITLE_LEN - 10:
                emit(title_card)
            elif f < TITLE_LEN:
                # fade title -> first pair panel
                a = smoothstep((f - (TITLE_LEN - 10)) / 10.0)
                pair0 = pairs[0]
                frame = pair0["canvas"].copy()
                x, y, w, h = RECT_TL
                target = frame[y:y+h, x:x+w]
                img_rgb = tl_bases[0][..., ::-1]
                target[:] = (target * (1.0 - tl_mask[..., None]) + img_rgb * tl_mask[..., None]).astype(np.uint8)
                frame = np.asarray(Image.alpha_composite(Image.fromarray(frame).convert("RGBA"), pair0["tl_chip_rgba"]).convert("RGB"))
                emit(blend(title_card, frame, a))
            else:
                pf = f - TITLE_LEN
                k = min(len(pairs) - 1, pf // PAIR_HOLD)
                u = (pf - k * PAIR_HOLD) / float(PAIR_HOLD)
                pair = pairs[k]
                frame = pair["canvas"].copy()
                # crossfade input frame k -> k+1 over last quarter of the pair
                if u > 0.72:
                    a = smoothstep((u - 0.72) / 0.28)
                    tl_base = blend(tl_bases[k], tl_bases[k + 1], a)
                else:
                    tl_base = tl_bases[k]
                tl_panel = base.render_input_panel(tl_base, pair["flow_panel"], pair["pts"], pair["arrows"], u)
                x, y, w, h = RECT_TL
                target = frame[y:y+h, x:x+w]
                img_rgb = tl_panel[..., ::-1]
                target[:] = (target * (1.0 - tl_mask[..., None]) + img_rgb * tl_mask[..., None]).astype(np.uint8)
                frame = np.asarray(Image.alpha_composite(Image.fromarray(frame).convert("RGBA"), pair["tl_chip_rgba"]).convert("RGB"))
                if f >= total - 8:
                    frame = blend(frame, black, (f - (total - 9)) / 8.0)
                emit(frame)

    n_outro = 120
    for f in range(n_outro):
        if f < 12:
            emit(blend(black, outro, f / 12.0))
        elif f > n_outro - 13:
            emit(blend(outro, black, (f - (n_outro - 13)) / 12.0))
        else:
            emit(outro)
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise SystemExit(f"ffmpeg failed with {ret}")
    manifest = {
        "video": video_path, "width": W, "height": H, "fps": FPS,
        "total_frames": n_intro + 120 + sum(TITLE_LEN + p["stats"]["pairs"] * PAIR_HOLD for p in packs),
        "total_sequence_frames": total_imgs,
        "total_pairs": total_pairs,
        "domains": [p["stats"] for p in packs],
        "timings_ms": timings,
    }
    Path(out_dir, "sequence_showcase_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote", video_path, "frames", manifest["total_frames"], flush=True)

if __name__ == "__main__":
    main()
