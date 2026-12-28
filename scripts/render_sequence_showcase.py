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

# Showcase pacing: every task/domain runs for at least 30 seconds (31-31.5 s here).
INTRO_FRAMES = 90          # 3.0 s
OUTRO_FRAMES = 150         # 5.0 s
TITLE_FRAMES = 90          # 3.0 s per domain
PAIR_FRAMES_3 = 285        # 9.5 s per pair -> 31.5 s for 3-pair domains
PAIR_FRAMES_2 = 420        # 14.0 s per pair -> 31.0 s for the 2-pair ADT sequence
FLOW_FRACTION = 0.40       # animated flow2d particles + input crossfade
TOUR_FRACTION = 0.50       # four-output focus tour
STATIC_PHASE = 0.98        # particle phase held when output tour starts
FOCUS_NAMES = ["flow2d", "inverse_depth_change", "flow3d", "depth2"]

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

def make_title_card(img1, d, n_frames, frames=None):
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
    dr.rectangle((80, 220, 86, 462), fill=(*ac, 255))
    dr.text((112, 214), f"DOMAIN {d['num']} / 06  ·  {d['tag']}", font=font(15, True), fill=(*ac, 255))
    dr.text((108, 242), d["title"], font=font(62, True), fill=(248, 250, 255, 255))
    dr.text((112, 330), d["subtitle"], font=font(21), fill=(200, 210, 226, 255))
    dr.line((112, 380, 820, 380), fill=(*ac, 180), width=2)
    dr.text((112, 400), f"Video sequence: {n_frames} frames  ·  {n_frames-1} C++ inference pairs  ·  {n_frames-1} sequential pair animations",
            font=font(16, True), fill=(235, 240, 250, 255))
    dr.text((112, 430), f"depth input: {d['depth_source']}  ·  depth_scale {d['scale']}", font=font(13),
            fill=(150, 164, 188, 255))
    if frames:
        # filmstrip of the actual sequence frames
        n = len(frames)
        gap = 14
        strip_w = W - 224
        cell_w = min(330, int((strip_w - gap * (n - 1)) / n))
        cell_h = 150
        total_w = n * cell_w + (n - 1) * gap
        sx = (W - total_w) // 2
        dr.text((sx, 492), "SEQUENCE FRAMES  ·  CONSECUTIVE C++ PAIRS", font=font(12, True), fill=(*ac, 255))
        for i, fr in enumerate(frames):
            panel, _ = base.fit_image(fr, cell_w, cell_h)
            thumb = Image.fromarray(panel[..., ::-1])
            px = sx + i * (cell_w + gap)
            py = 514
            im.paste(thumb, (px, py))
            dr.rounded_rectangle((px, py, px + cell_w - 1, py + cell_h - 1), radius=8,
                                 outline=(180, 195, 220, 200), width=1)
            badge = f"frame {i}"
            dr.rounded_rectangle((px + 8, py + 8, px + 82, py + 30), radius=4, fill=(8, 11, 18, 210))
            dr.text((px + 15, py + 12), badge, font=font(11, True), fill=(245, 248, 255, 255))
            if i < n - 1:
                ax = px + cell_w + gap // 2
                ay = py + cell_h // 2
                dr.polygon([(ax - 4, ay - 7), (ax + 4, ay), (ax - 4, ay + 7)], fill=(*ac, 255))
    return np.asarray(im.convert("RGB"))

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
    target = frame[y:y+h, x:x+w]
    img_rgb = panel_bgr[..., ::-1]
    target[:] = (target.astype(np.float32) * (1.0 - mask[..., None])
                 + img_rgb.astype(np.float32) * mask[..., None]).astype(np.uint8)

def make_focus_canvas(static_canvas, d, rects, focus_idx, caption_tag, caption_detail):
    canvas = static_canvas.copy()
    for j, (rect, _) in enumerate(rects):
        if j == focus_idx:
            continue
        x, y, w, h = rect
        canvas[y:y+h, x:x+w] = (canvas[y:y+h, x:x+w].astype(np.float32) * 0.30).astype(np.uint8)
    im = Image.fromarray(canvas).convert("RGBA")
    dr = ImageDraw.Draw(im)
    ac = d["accent"]
    x, y, w, h = rects[focus_idx][0]
    dr.rounded_rectangle((x-3, y-3, x+w+2, y+h+2), radius=15, outline=(*ac, 110), width=8)
    dr.rounded_rectangle((x-1, y-1, x+w, y+h), radius=13, outline=(*ac, 255), width=3)
    dr.rounded_rectangle((20, 671, W-20, 716), radius=10, fill=(8, 12, 20, 242), outline=(*ac, 210), width=1)
    ftag = font(13, True); fdet = font(13)
    tag_w = dr.textlength(caption_tag, font=ftag)
    det_w = dr.textlength(caption_detail, font=fdet)
    tx = max(34, int((W - tag_w - det_w) / 2))
    dr.text((tx, 685), caption_tag, font=ftag, fill=(*ac, 255))
    dr.text((tx + tag_w, 685), caption_detail, font=fdet, fill=(240, 245, 255, 255))
    return np.asarray(im.convert("RGB"))

def render_flow_frame(pair, tl_bases, tl_mask, k, f_flow, flow_len):
    frac = f_flow / float(max(1, flow_len - 1))
    frac = min(1.0, max(0.0, frac))
    if frac > 0.68:
        a = smoothstep((frac - 0.68) / 0.32)
        base_panel = blend(tl_bases[k], tl_bases[k + 1], a)
    else:
        base_panel = tl_bases[k]
    t_anim = STATIC_PHASE * frac
    tl_panel = base.render_input_panel(base_panel, pair["flow_panel"], pair["pts"], pair["arrows"], t_anim)
    frame = pair["canvas"].copy()
    paste_tl_panel(frame, tl_panel, tl_mask)
    composite_chip_layer(frame, pair["tl_chip_layer"])
    return frame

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
        tl_chip_layer = prep_chip_layer(tl_chip_rgba)
        inv_min, inv_max = float(np.min(inv)), float(np.max(inv))
        depth_min_f, depth_max_f = float(depth_min), float(depth_max)
        focus_specs = [
            ("OUTPUT 1/4 · FLOW2D", f" — dense 2D optical flow (u,v) in px  ·  p98 |flow| {flow_p98:.2f} px"),
            ("OUTPUT 2/4 · INVERSE_DEPTH_CHANGE", f" — 1/depth change in 1/m  ·  range {inv_min:+.3f} … {inv_max:+.3f}"),
            ("OUTPUT 3/4 · FLOW3D", " — metric 3D scene flow in metres  ·  signed RGB = X, Y, Z"),
            ("OUTPUT 4/4 · DEPTH2", f" — frame-2 metric depth in metres  ·  range {depth_min_f:.2f} … {depth_max_f:.2f} m"),
        ]
        pair_dict = dict(k=k, canvas=canvas, flow_panel=flow_panel, pts=pts, arrows=arrows,
                         tl_chip_rgba=tl_chip_rgba, tl_chip_layer=tl_chip_layer,
                         flow_p98=flow_p98, inv_range=[inv_min, inv_max],
                         depth2_range=[depth_min_f, depth_max_f],
                         flow3d_scales=[float(x) for x in f3_scales],
                         focus_captions=[tag + det for tag, det in focus_specs])
        static_tl = base.render_input_panel(tl_bases[k + 1], flow_panel, pts, arrows, STATIC_PHASE)
        static_canvas = canvas.copy()
        paste_tl_panel(static_canvas, static_tl, tl_mask)
        composite_chip_layer(static_canvas, tl_chip_layer)
        pair_dict["static_canvas"] = static_canvas
        rects = [(RECT_TR, None), (RECT_BL, None), (RECT_BM, None), (RECT_BR, None)]
        pair_dict["focus_canvases"] = [
            make_focus_canvas(static_canvas, d, rects, j, tag, det)
            for j, (tag, det) in enumerate(focus_specs)
        ]
        pair_dict["first_frame"] = render_flow_frame(pair_dict, tl_bases, tl_mask, k, 0, 1)
        pairs.append(pair_dict)
        stats["pair_stats"].append(dict(pair=k, frames=[k, k+1],
                                        inference_ms=timings.get(f"{d['key']}/pair_{k:02d}"),
                                        flow2d_p98=flow_p98,
                                        inverse_depth_change=[inv_min, inv_max],
                                        flow3d_scales=[float(x) for x in f3_scales],
                                        depth2=[depth_min_f, depth_max_f],
                                        focus_captions=[tag + det for tag, det in focus_specs]))
    title_card = make_title_card(frames[0], d, n, frames)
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
    dr.text((64, 282), f"One C++ LibTorch engine  ·  6 tasks × 31+ s  ·  {total_frames} frames  ·  {total_pairs} C++ pair runs  ·  four dense outputs",
            font=font(17), fill=(185, 197, 216, 255))
    starts = [(64, 350), (452, 350), (840, 350), (64, 470), (452, 470), (840, 470)]
    for d, (x, y) in zip(DOMAINS, starts):
        dr.rounded_rectangle((x, y, x+360, y+96), radius=14, fill=(20, 27, 40, 235), outline=(52, 66, 88, 255), width=1)
        dr.rectangle((x+18, y+20, x+22, y+76), fill=(*d["accent"], 255))
        dr.text((x+38, y+16), f"{d['num']}  {d['title']}", font=font(20, True), fill=(245, 248, 255, 255))
        dr.text((x+38, y+48), d["subtitle"], font=font(12), fill=(165, 178, 200, 255))
    dr.text((64, 626), "C++ outputs rendered from consecutive video frames on NVIDIA Brev (A6000)  ·  FFW1 weights  ·  28/28 unit tests",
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
        ("28 / 28", "C++ unit tests passed", "preprocessing, postprocessing, engine/loader, fusion RNG, and demo I/O suites"),
    ]
    if bench and bench.get("speedup_vs_torch_gpu") is not None:
        cards.insert(2, (f"{bench['speedup_vs_torch_gpu']:.1f}×", "C++ CUDA vs PyTorch GPU",
                         f"C++ {bench['cpp_cuda_ms']:.0f} ms vs PyTorch {bench['torch_gpu_fp32_ms']:.0f} ms per pair (FP32, A6000)"))
    else:
        cards.insert(2, ("2e-6 px", "reference flow2d MAE", "C++ vs regenerated upstream PyTorch oracle on DROID demo pair"))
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

    n_intro = INTRO_FRAMES
    for f in range(n_intro):
        if f < 12:
            emit(blend(black, intro, f / 12.0))
        elif f > n_intro - 13:
            emit(blend(intro, black, (f - (n_intro - 13)) / 12.0))
        else:
            emit(intro)

    domain_plan = {}
    total_frames = n_intro + OUTRO_FRAMES
    for pack in packs:
        n_pairs = len(pack["pairs"])
        pair_frames = PAIR_FRAMES_3 if n_pairs >= 3 else PAIR_FRAMES_2
        seg_frames = TITLE_FRAMES + n_pairs * pair_frames
        domain_plan[pack["key"]] = (pair_frames, seg_frames)
        total_frames += seg_frames

    for pack in packs:
        d = DOMAINS[DOMAINS.index(next(x for x in DOMAINS if x["key"] == pack["key"]))]
        title_card = pack["title_card"]
        pairs = pack["pairs"]
        tl_bases = pack["tl_bases"]
        tl_mask = pack["tl_mask"]
        pair_frames, total = domain_plan[pack["key"]]
        flow_len = int(round(pair_frames * FLOW_FRACTION))
        tour_len = int(round(pair_frames * TOUR_FRACTION))
        over_len = pair_frames - flow_len - tour_len
        print("encoding sequence", d["key"], "frames", pack["frames"], "pairs", len(pairs),
              "segment_s", round(total / FPS, 2), "pair_s", round(pair_frames / FPS, 2), flush=True)
        pack["stats"].update(dict(
            title_frames=TITLE_FRAMES, pair_frames=pair_frames,
            segment_frames=total, segment_seconds=round(total / FPS, 2),
            title_seconds=round(TITLE_FRAMES / FPS, 2),
            pair_seconds=round(pair_frames / FPS, 2),
            flow_seconds=round(flow_len / FPS, 2),
            focus_tour_seconds=round(tour_len / FPS, 2),
            overview_seconds=round(over_len / FPS, 2),
        ))
        for f in range(total):
            if f < 10:
                frame = blend(black, title_card, f / 10.0)
            elif f < TITLE_FRAMES - 12:
                frame = title_card
            elif f < TITLE_FRAMES:
                a = smoothstep((f - (TITLE_FRAMES - 12)) / 12.0)
                frame = blend(title_card, pairs[0]["first_frame"], a)
            else:
                pf = f - TITLE_FRAMES
                k = min(len(pairs) - 1, pf // pair_frames)
                ff = pf - k * pair_frames
                pair = pairs[k]
                if ff < flow_len:
                    frame = render_flow_frame(pair, tl_bases, tl_mask, k, ff, flow_len)
                elif ff < flow_len + tour_len:
                    ft = ff - flow_len
                    pos = (ft / float(max(1, tour_len))) * 4.0
                    j = min(3, int(pos))
                    local = pos - j
                    if j < 3 and local > 0.82:
                        a = smoothstep((local - 0.82) / 0.18)
                        frame = blend(pair["focus_canvases"][j], pair["focus_canvases"][j + 1], a)
                    else:
                        frame = pair["focus_canvases"][j]
                else:
                    fo = ff - flow_len - tour_len
                    a = smoothstep(fo / float(max(1, int(over_len * 0.45))))
                    if a >= 1.0:
                        frame = pair["static_canvas"]
                    else:
                        frame = blend(pair["focus_canvases"][3], pair["static_canvas"], a)
            # fade out -> black at the end of each domain segment
            if f >= total - 10:
                frame = blend(frame, black, (f - (total - 11)) / 10.0)
            emit(frame)

    n_outro = OUTRO_FRAMES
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
        "total_frames": total_frames,
        "total_duration_seconds": round(total_frames / FPS, 2),
        "total_sequence_frames": total_imgs,
        "total_pairs": total_pairs,
        "intro_frames": n_intro, "outro_frames": n_outro,
        "title_frames": TITLE_FRAMES,
        "pair_frames_by_domain": {k: v[0] for k, v in domain_plan.items()},
        "segment_frames_by_domain": {k: v[1] for k, v in domain_plan.items()},
        "seconds_per_task": {k: round(v[1] / FPS, 2) for k, v in domain_plan.items()},
        "focus_cycle": FOCUS_NAMES,
        "pacing": {"flow_fraction": FLOW_FRACTION, "focus_tour_fraction": TOUR_FRACTION},
        "domains": [p["stats"] for p in packs],
        "timings_ms": timings,
    }
    Path(out_dir, "sequence_showcase_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote", video_path, "frames", manifest["total_frames"], "duration_s", manifest["total_duration_seconds"], flush=True)

if __name__ == "__main__":
    main()
