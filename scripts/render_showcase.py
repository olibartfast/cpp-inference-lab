#!/usr/bin/env python3
"""Assemble the FoundationFlow C++ multi-domain showcase video from actual C++ outputs."""
import json, math, os, re, subprocess, sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
FPS = 30
BG = (12, 16, 24)

DOMAINS = [
    dict(key="kitti_000000", num="01", tag="DRIVING", title="KITTI 2015", subtitle="Real driving scenes · outdoor metric depth",
         depth_source="Depth Anything V2 metric (outdoor)", scale=0.19, accent=(74, 163, 255)),
    dict(key="spring", num="02", tag="ANIMATION", title="Spring", subtitle="Rendered animated film · fine non-rigid detail",
         depth_source="Depth Anything V2 metric (outdoor)", scale=2.31, accent=(255, 170, 68)),
    dict(key="adt", num="03", tag="EGOCENTRIC", title="ADT-Flow", subtitle="Project Aria · head-worn indoor apartment",
         depth_source="Depth Anything V2 metric (indoor)", scale=2.0, accent=(64, 220, 190)),
    dict(key="dynrep", num="04", tag="INDOOR DYNAMIC", title="Dynamic Replica", subtitle="Animated people & animals · moving camera",
         depth_source="Depth Anything V2 metric (indoor)", scale=2.0, accent=(178, 140, 255)),
    dict(key="panoptic", num="05", tag="HUMAN MOTION", title="Panoptic Studio", subtitle="TAPVid-3D · fixed camera, non-rigid motion",
         depth_source="Depth Anything V2 metric (indoor)", scale=2.0, accent=(255, 105, 165)),
    dict(key="droid", num="06", tag="ROBOTICS", title="DROID-Flow", subtitle="Real Franka robot · close-range manipulation",
         depth_source="DROID demo · FoundationStereo depth", scale=2.0, accent=(102, 226, 128)),
]

FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
if not os.path.exists(FONT_REG):
    FONT_REG = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
    FONT_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"

def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)
    except Exception:
        return ImageFont.load_default()

# Panel rectangles: x, y, w, h
RECT_TL = (20, 82, 614, 345)
RECT_TR = (646, 82, 614, 345)
RECT_BL = (20, 439, 406, 228)
RECT_BM = (437, 439, 406, 228)
RECT_BR = (854, 439, 406, 228)

def fit_image(img, w, h, interp=cv2.INTER_AREA):
    """Letterbox a BGR image into (w,h), returning BGR panel and content rect (x,y,cw,ch)."""
    ih, iw = img.shape[:2]
    scale = min(w / iw, h / ih)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.zeros((h, w, 3), np.uint8)
    canvas[:] = (9, 12, 18)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas[oy:oy+nh, ox:ox+nw] = resized
    return canvas, (ox, oy, nw, nh)

def flow_to_color(flow):
    u = flow[..., 0].astype(np.float32)
    v = flow[..., 1].astype(np.float32)
    mag = np.sqrt(u*u + v*v)
    p98 = float(np.percentile(mag, 98)) if mag.size else 1.0
    max_mag = max(p98, 0.5)
    ang = np.arctan2(v, u)
    hue = ((ang + np.pi) / (2*np.pi) * 179.0).astype(np.uint8)
    val = np.clip(mag / max_mag, 0.0, 1.0) ** 0.72
    hsv = np.zeros((*flow.shape[:2], 3), np.uint8)
    hsv[..., 0] = hue
    hsv[..., 1] = 255
    hsv[..., 2] = (25 + 230 * val).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr, p98

LUT_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0], np.float32)
# Stored directly in BGR channel order for OpenCV panels.
LUT_COLORS = np.array([
    [255, 90, 30],    # strong negative: blue
    [120, 45, 20],
    [30, 20, 16],     # zero: dark
    [40, 140, 255],   # warm orange
    [80, 225, 255],   # strong positive: warm yellow
], np.float32)

def diverging_lut(n=256):
    xs = np.linspace(0, 1, n)
    out = np.zeros((n, 3), np.float32)
    for c in range(3):
        out[:, c] = np.interp(xs, LUT_STOPS, LUT_COLORS[:, c])
    return out.astype(np.uint8)

DIV_LUT = diverging_lut()

def diverging_to_bgr(arr):
    vmax = float(np.percentile(np.abs(arr), 99)) if arr.size else 1.0
    vmax = max(vmax, 1e-6)
    t = np.clip(arr / vmax, -1.0, 1.0)
    idx = np.clip(((t + 1.0) * 0.5 * 255.0).astype(np.int32), 0, 255)
    bgr = DIV_LUT[idx]  # stored as BGR channels? values defined as BGR order
    return bgr, vmax

def flow3d_to_bgr(flow3d):
    f = flow3d.astype(np.float32)
    out = np.zeros((*f.shape[:2], 3), np.float32)
    scales = []
    for c in range(3):
        vmax = float(np.percentile(np.abs(f[..., c]), 99))
        vmax = max(vmax, 1e-6)
        scales.append(vmax)
        out[..., c] = 0.5 + 0.5 * np.clip(f[..., c] / vmax, -1.0, 1.0)  # R=X G=Y B=Z in RGB space
    # convert RGB [0,1] to BGR uint8
    rgb = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    # boost contrast around mid-gray a little
    rgb = np.clip((rgb.astype(np.float32) - 128.0) * 1.25 + 128.0, 0, 255).astype(np.uint8)
    return rgb[..., ::-1].copy(), scales

def depth_to_bgr(depth):
    d = np.maximum(depth.astype(np.float32), 1e-4)
    lo = float(np.percentile(d, 2)); hi = float(np.percentile(d, 98))
    if hi <= lo + 1e-5:
        hi = lo + 1.0
    lo = max(lo, 1e-3)
    t = (np.log(d) - math.log(lo)) / (math.log(hi) - math.log(lo))
    t = np.clip(t, 0.0, 1.0)
    u8 = (t * 255.0).astype(np.uint8)
    col = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    return col, float(np.min(depth)), float(np.max(depth))

def load_npy(path):
    return np.load(path).astype(np.float32)

def parse_timings(log_path):
    timings = {}
    if not os.path.exists(log_path):
        return timings
    current = None
    for line in open(log_path, errors="ignore"):
        m = re.search(r"=== (\S+)", line)
        if m:
            current = m.group(1)
        m = re.search(r"inference_ms\s+(\d+)", line)
        if m and current:
            timings[current] = int(m.group(1))
    return timings

def rounded_mask(w, h, r=12):
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w-1, h-1), radius=r, fill=255)
    return np.asarray(m, dtype=np.float32) / 255.0

def paste_rounded(canvas, img_bgr, rect, mask=None):
    x, y, w, h = rect
    if mask is None:
        mask = rounded_mask(w, h)
    target = canvas[y:y+h, x:x+w]
    img_rgb = img_bgr[..., ::-1]
    target[:] = (target * (1.0 - mask[..., None]) + img_rgb * mask[..., None]).astype(np.uint8)

def make_particles(content_flow, content_bgr):
    h, w = content_bgr.shape[:2]
    # sample a jittered grid inside the content area
    gy, gx = 12, 20
    rng = np.random.default_rng(7)
    ys = (np.arange(gy) + 0.5) * h / gy
    xs = (np.arange(gx) + 0.5) * w / gx
    pts = []
    for yy in ys:
        for xx in xs:
            px = xx + rng.uniform(-0.35, 0.35) * w / gx
            py = yy + rng.uniform(-0.35, 0.35) * h / gy
            ix = int(np.clip(px, 0, w-1)); iy = int(np.clip(py, 0, h-1))
            u = float(content_flow[iy, ix, 0]); v = float(content_flow[iy, ix, 1])
            if not (np.isfinite(u) and np.isfinite(v)):
                u = v = 0.0
            # clamp display displacement for readability
            mag = math.hypot(u, v)
            if mag > 55.0:
                u *= 55.0 / mag; v *= 55.0 / mag
            pts.append((px, py, u, v))
    # arrows on a coarser grid
    arrows = []
    ay, ax = 6, 10
    for j in range(ay):
        for i in range(ax):
            px = (i + 0.5) * w / ax; py = (j + 0.5) * h / ay
            ix = int(np.clip(px, 0, w-1)); iy = int(np.clip(py, 0, h-1))
            u = float(content_flow[iy, ix, 0]); v = float(content_flow[iy, ix, 1])
            if not (np.isfinite(u) and np.isfinite(v)):
                continue
            mag = math.hypot(u, v)
            if mag < 0.15:
                continue
            s = min(1.0, 38.0 / max(mag, 1e-6))
            arrows.append((px, py, u*s, v*s))
    return pts, arrows

def render_input_panel(base_bgr, flow_image, pts, arrows, t):
    """base_bgr: panel with image1 letterboxed; flow_image: flow in panel coords; t in [0,1]."""
    out = base_bgr.copy()
    h, w = out.shape[:2]
    overlay = out.copy()
    # arrows colored by direction
    for (px, py, du, dv) in arrows:
        ang = math.atan2(dv, du)
        hue = int(((ang + math.pi) / (2 * math.pi)) * 179) % 180
        hsv_col = np.uint8([[[hue, 210, 255]]])
        col = tuple(int(c) for c in cv2.cvtColor(hsv_col, cv2.COLOR_HSV2BGR)[0, 0])
        p0 = (int(round(px)), int(round(py)))
        p1 = (int(round(px + du)), int(round(py + dv)))
        if p0 != p1:
            cv2.arrowedLine(overlay, p0, p1, col, 1, cv2.LINE_AA, tipLength=0.28)
    out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
    # animated particles: loop motion with a fresh cycle
    phase = (t * 1.0) % 1.0
    trail_len = 0.28
    for (px, py, u, v) in pts:
        # particle moves from p0 at phase 0 to p1 at phase 1
        def pos(tt):
            return int(round(px + u * tt)), int(round(py + v * tt))
        p1 = pos(phase)
        p0 = pos(max(0.0, phase - trail_len))
        if 0 <= p1[0] < w and 0 <= p1[1] < h and 0 <= p0[0] < w and 0 <= p0[1] < h:
            alpha = math.sin(math.pi * min(1.0, phase / 0.9)) if phase < 0.9 else math.sin(math.pi * (1.0 - phase) / 0.1)
            if alpha > 0.05:
                # draw trail few segments
                cv2.line(out, p0, p1, (80, 235, 255), 1, cv2.LINE_AA)
                cv2.circle(out, p1, 2, (255, 255, 255), -1, cv2.LINE_AA)
    return out

def draw_chip(draw, x, y, text, fnt, fg=(240, 245, 255), bg=(8, 11, 18), alpha=185, pad_x=8, pad_y=4):
    bbox = draw.textbbox((0, 0), text, font=fnt)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    # draw translucent rounded rect on RGBA layer later; here draw solid-ish fill on RGBA overlay
    return (x, y, tw + 2*pad_x, th + 2*pad_y, text, fnt, fg, bg, alpha, pad_x, pad_y)

def composite_chips(rgb_img, chips):
    base = Image.fromarray(rgb_img).convert("RGBA")
    for (x, y, tw, th, text, fnt, fg, bg, alpha, pad_x, pad_y) in chips:
        layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle((x, y, x+tw, y+th), radius=5, fill=(*bg, alpha), outline=(255, 255, 255, 35), width=1)
        d.text((x + pad_x, y + pad_y - (0)), text, font=fnt, fill=(*fg, 255))
        base = Image.alpha_composite(base, layer)
    return np.asarray(base.convert("RGB"))

def draw_gradient_bg(w, h):
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    # dark navy gradient with subtle glow
    r = 10 + 10 * (1 - y) + 4 * (1 - x)
    g = 14 + 15 * (1 - y) + 5 * (1 - x)
    b = 23 + 24 * (1 - y) + 10 * (1 - x)
    img = np.stack([r + 0*x, g + 0*x, b + 0*x], -1)
    return np.clip(img, 0, 255).astype(np.uint8)

def make_header_footer(canvas, d, idx, timings, orig_size):
    img = Image.fromarray(canvas).convert("RGBA")
    draw = ImageDraw.Draw(img)
    accent = d["accent"]
    # top accent bar
    draw.rectangle((0, 0, W, 4), fill=(*accent, 255))
    draw.text((22, 14), f"DOMAIN {d['num']} / 06  ·  {d['tag']}", font=font(12, True), fill=(*accent, 255))
    draw.text((22, 31), d["title"], font=font(27, True), fill=(245, 248, 255, 255))
    draw.text((22, 62), d["subtitle"], font=font(12), fill=(165, 177, 198, 255))
    # right header
    r1 = "FoundationFlow v1  ·  LibTorch C++ engine"
    r2 = f"input {orig_size[0]}×{orig_size[1]}  ·  depth_scale {d['scale']}"
    f12 = font(12); f13 = font(12, True)
    b1 = draw.textbbox((0, 0), r1, font=f13)
    draw.text((W - 22 - (b1[2]-b1[0]), 24), r1, font=f13, fill=(225, 232, 245, 255))
    b2 = draw.textbbox((0, 0), r2, font=f12)
    draw.text((W - 22 - (b2[2]-b2[0]), 44), r2, font=f12, fill=(145, 158, 180, 255))
    # separator
    draw.line((20, 76, W-20, 76), fill=(40, 50, 68, 255), width=1)
    # footer
    draw.line((20, 678, W-20, 678), fill=(40, 50, 68, 255), width=1)
    ms = timings.get(d["key"])
    ms_txt = f"{ms / 1000.0:.1f} s" if ms is not None else "C++ inference"
    left = f"depth input: {d['depth_source']}"
    mid = "outputs: flow2d  ·  inverse_depth_change  ·  flow3d  ·  depth2"
    right = f"ff_demo · {ms_txt} · camera-motion fusion ON"
    f = font(11)
    draw.text((22, 688), left, font=f, fill=(150, 165, 188, 255))
    bm = draw.textbbox((0, 0), mid, font=f)
    draw.text(((W - (bm[2]-bm[0])) // 2, 688), mid, font=f, fill=(185, 197, 215, 255))
    br = draw.textbbox((0, 0), right, font=f)
    draw.text((W - 22 - (br[2]-br[0]), 688), right, font=f, fill=(*accent, 255))
    return np.asarray(img.convert("RGB"))

def build_domain_clip_inputs(idx, key, out_dir, base_dir, timings):
    inp = Path(base_dir) / "showcase_inputs" / key
    out = Path(out_dir) / key
    img1 = cv2.imread(str(inp / "image1.png"), cv2.IMREAD_COLOR)
    if img1 is None:
        raise RuntimeError(f"missing image {inp}")
    orig_h, orig_w = img1.shape[:2]
    flow2d = load_npy(out / "flow2d.npy")
    inv = load_npy(out / "inverse_depth_change.npy")
    flow3d = load_npy(out / "flow3d.npy")
    depth2 = load_npy(out / "depth2.npy")
    # TOP-LEFT input panel
    tl_base, tl_rect = fit_image(img1, RECT_TL[2], RECT_TL[3])
    ox, oy, cw, ch = tl_rect
    # flow resized to content coords placed into panel-size array
    flow_panel = np.zeros((RECT_TL[3], RECT_TL[2], 2), np.float32)
    flow_resized = cv2.resize(flow2d, (cw, ch), interpolation=cv2.INTER_AREA)
    # scale flow from original pixel units to panel content pixel units
    sx, sy = cw / orig_w, ch / orig_h
    flow_panel[oy:oy+ch, ox:ox+cw, 0] = flow_resized[..., 0] * sx
    flow_panel[oy:oy+ch, ox:ox+cw, 1] = flow_resized[..., 1] * sy
    pts, arrows = make_particles(flow_panel, tl_base)

    # TOP-RIGHT flow2d color map
    flow_col, flow_p98 = flow_to_color(flow2d)
    tr_panel, _ = fit_image(flow_col, RECT_TR[2], RECT_TR[3])
    # BOTTOM-LEFT inverse depth change
    inv_col, inv_vmax = diverging_to_bgr(inv)
    bl_panel, _ = fit_image(inv_col, RECT_BL[2], RECT_BL[3])
    # BOTTOM-MIDDLE flow3d
    f3_col, f3_scales = flow3d_to_bgr(flow3d)
    bm_panel, _ = fit_image(f3_col, RECT_BM[2], RECT_BM[3])
    # BOTTOM-RIGHT depth2
    depth_col, depth_min, depth_max = depth_to_bgr(depth2)
    br_panel, _ = fit_image(depth_col, RECT_BR[2], RECT_BR[3])

    # colorbar strips
    def add_bar(panel, lut_bgr):
        strip = cv2.resize(lut_bgr.reshape(1, -1, 3), (panel.shape[1], 5), interpolation=cv2.INTER_NEAREST)
        panel[-5:, :, :] = strip

    # inverse LUT in BGR order for strip
    xs = np.linspace(0, 1, 256)
    inv_bar = np.stack([np.interp(xs, LUT_STOPS, LUT_COLORS[:, c]) for c in range(3)], -1).reshape(1, 256, 3).astype(np.uint8)
    add_bar(bl_panel, inv_bar)
    inferno_bar = cv2.applyColorMap(np.linspace(0, 255, 256).astype(np.uint8).reshape(1, 256), cv2.COLORMAP_INFERNO)
    add_bar(br_panel, inferno_bar)

    # base canvas
    canvas = draw_gradient_bg(W, H)
    # paste static panels
    paste_rounded(canvas, tr_panel, RECT_TR)
    paste_rounded(canvas, bl_panel, RECT_BL)
    paste_rounded(canvas, bm_panel, RECT_BM)
    paste_rounded(canvas, br_panel, RECT_BR)
    # header/footer
    canvas = make_header_footer(canvas, DOMAINS[idx], idx, timings, (orig_w, orig_h))
    # outline for static panels drawn via PIL onto overlay? simple borders via PIL
    im = Image.fromarray(canvas); dr = ImageDraw.Draw(im)
    for rect in (RECT_TR, RECT_BL, RECT_BM, RECT_BR):
        x, y, w, h = rect
        dr.rounded_rectangle((x, y, x+w-1, y+h-1), radius=12, outline=(52, 63, 82), width=1)
    canvas = np.asarray(im)

    # chips for static panels
    chips = []
    fchip = font(12, True)
    fsmall = font(11)
    def chip_at(rect_xy, text, fnt=fchip, top=True):
        x0, y0, w, h = rect_xy
        bb = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=fnt)
        tw, th = bb[2]-bb[0], bb[3]-bb[1]
        cx = x0 + 10
        cy = (y0 + 10) if top else (y0 + h - 10 - (th + 8))
        return (cx, cy, tw + 16, th + 8, text, fnt, (245, 248, 255), (8, 11, 18), 190, 8, 4)
    chips.append(chip_at(RECT_TR, "FLOW2D · optical flow (px)", top=True))
    chips.append(chip_at(RECT_TR, f"p98 |flow| {flow_p98:.2f} px", fsmall, top=False))
    chips.append(chip_at(RECT_BL, "INVERSE_DEPTH_CHANGE (1/m)", top=True))
    chips.append(chip_at(RECT_BL, f"{np.min(inv):.3f} … {np.max(inv):.3f}", fsmall, top=False))
    chips.append(chip_at(RECT_BM, "FLOW3D · scene flow (m)", top=True))
    chips.append(chip_at(RECT_BM, "signed RGB = X,Y,Z", fsmall, top=False))
    chips.append(chip_at(RECT_BR, "DEPTH2 · frame-2 depth (m)", top=True))
    chips.append(chip_at(RECT_BR, f"{depth_min:.2f} … {depth_max:.2f} m", fsmall, top=False))
    canvas = composite_chips(canvas, chips)

    # TL chip made separately to composite after animated panel paste
    tl_chips = [chip_at(RECT_TL, "INPUT RGB · animated flow2d particles", top=True),
                chip_at(RECT_TL, f"arrows + particles = C++ flow2d · {orig_w}×{orig_h}", fsmall, top=False)]
    def chips_to_rgba(chips):
        base = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        for (x, y, tw, th, text, fnt, fg, bg, alpha, pad_x, pad_y) in chips:
            layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(layer)
            d.rounded_rectangle((x, y, x+tw, y+th), radius=5, fill=(*bg, alpha), outline=(255, 255, 255, 35), width=1)
            d.text((x + pad_x, y + pad_y), text, font=fnt, fill=(*fg, 255))
            base = Image.alpha_composite(base, layer)
        return base
    tl_chip_rgba = chips_to_rgba(tl_chips)
    tl_mask = rounded_mask(RECT_TL[2], RECT_TL[3])
    # static TL base placeholder for crossfade/title card
    tl_panel_static = render_input_panel(tl_base, flow_panel, pts, arrows, 0.55)
    # title card
    title_card = make_title_card(img1, DOMAINS[idx])

    stats = dict(key=key, image_size=[orig_w, orig_h], flow2d_p98=flow_p98,
                 inverse_depth_change=[float(np.min(inv)), float(np.max(inv))],
                 depth2=[float(np.min(depth2)), float(np.max(depth2))],
                 flow3d_max_abs=[float(np.max(np.abs(flow3d[..., i]))) for i in range(3)],
                 inference_ms=timings.get(key))
    pack = dict(canvas=canvas, tl_base=tl_base, flow_panel=flow_panel, pts=pts, arrows=arrows,
                tl_mask=tl_mask, tl_chip_rgba=tl_chip_rgba, title_card=title_card,
                tl_panel_static=tl_panel_static, stats=stats)
    return pack

def make_title_card(img1, d):
    # dimmed blurred cover image as background
    ih, iw = img1.shape[:2]
    scale = max(W / iw, H / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    bg = cv2.resize(img1, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (nw - W) // 2; y0 = (nh - H) // 2
    bg = bg[y0:y0+H, x0:x0+W].copy()
    bg = cv2.GaussianBlur(bg, (0, 0), 18)
    # darken and tint with accent
    bg = bg.astype(np.float32)
    bg = bg * 0.20 + np.array([8, 10, 16], np.float32)
    accent = np.array([d["accent"][2], d["accent"][1], d["accent"][0]], np.float32)  # BGR
    # add subtle glow bottom-left
    yy = np.linspace(0, 1, H)[:, None]; xx = np.linspace(0, 1, W)[None, :]
    glow = np.exp(-((xx-0.15)**2 + (yy-0.85)**2) / 0.06)[..., None]
    bg = bg + accent * glow * 0.14
    rgb = np.clip(bg[..., ::-1], 0, 255).astype(np.uint8)
    im = Image.fromarray(rgb).convert("RGBA")
    dr = ImageDraw.Draw(im)
    ac = d["accent"]
    dr.rectangle((80, 250, 86, 470), fill=(*ac, 255))
    dr.text((112, 244), f"DOMAIN {d['num']} / 06  ·  {d['tag']}", font=font(15, True), fill=(*ac, 255))
    dr.text((108, 272), d["title"], font=font(62, True), fill=(248, 250, 255, 255))
    dr.text((112, 360), d["subtitle"], font=font(21), fill=(200, 210, 226, 255))
    dr.line((112, 410, 760, 410), fill=(*ac, 180), width=2)
    dr.text((112, 430), "FoundationFlow C++ inference  ·  LibTorch engine", font=font(14), fill=(170, 184, 205, 255))
    dr.text((112, 454), f"depth input: {d['depth_source']}  ·  depth_scale {d['scale']}", font=font(13), fill=(140, 154, 178, 255))
    return np.asarray(im.convert("RGB"))

def make_intro():
    canvas = draw_gradient_bg(W, H)
    # accent glows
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
    dr.text((60, 188), "six output domains", font=font(58, True), fill=(247, 250, 255, 255))
    dr.text((64, 282), "One C++ LibTorch engine  ·  one checkpoint  ·  dense 2D flow, inverse depth change, 3D scene flow, depth₂",
            font=font(18), fill=(185, 197, 216, 255))
    # domain tiles 2x3
    starts = [(64, 350), (452, 350), (840, 350), (64, 470), (452, 470), (840, 470)]
    for d, (x, y) in zip(DOMAINS, starts):
        dr.rounded_rectangle((x, y, x+360, y+96), radius=14, fill=(20, 27, 40, 235), outline=(52, 66, 88, 255), width=1)
        dr.rectangle((x+18, y+20, x+22, y+76), fill=(*d["accent"], 255))
        dr.text((x+38, y+16), f"{d['num']}  {d['title']}", font=font(20, True), fill=(245, 248, 255, 255))
        dr.text((x+38, y+48), d["subtitle"], font=font(12), fill=(165, 178, 200, 255))
    dr.text((64, 626), "C++ outputs rendered from actual inference runs on NVIDIA Brev (A6000)  ·  FFW1 weights  ·  28/28 unit tests",
            font=font(13), fill=(150, 164, 188, 255))
    return np.asarray(im.convert("RGB"))

def make_outro(timings):
    canvas = draw_gradient_bg(W, H)
    yy = np.linspace(0, 1, H)[:, None]; xx = np.linspace(0, 1, W)[None, :]
    glow = np.exp(-((xx-0.5)**2 + (yy-0.2)**2) / 0.08)[..., None]
    img = canvas.astype(np.float32) + np.array([70, 120, 255], np.float32) * glow * 0.18
    canvas = np.clip(img, 0, 255).astype(np.uint8)
    im = Image.fromarray(canvas).convert("RGBA")
    dr = ImageDraw.Draw(im)
    dr.text((64, 80), "FOUNDATIONFLOW  ·  C++ SHOWCASE", font=font(14, True), fill=(100, 190, 255, 255))
    dr.text((60, 112), "One C++ engine. Six domains.", font=font(50, True), fill=(247, 250, 255, 255))
    dr.text((64, 190), "Outputs produced by the native LibTorch C++ port — no Python runtime in inference.",
            font=font(18), fill=(185, 197, 216, 255))
    cards = [
        ("6 / 6", "domains inferred", "KITTI 2015 · Spring · ADT-Flow · Dynamic Replica · Panoptic Studio · DROID-Flow"),
        ("4", "output modalities", "flow2d (px) · inverse_depth_change (1/m) · flow3d (m) · depth2 (m)"),
        ("28 / 28", "C++ unit tests passed", "preprocessing, postprocessing, engine/loader, fusion RNG, and demo I/O suites"),
        ("2e-6 px", "reference flow2d MAE", "C++ vs regenerated upstream PyTorch oracle (DROID demo, 640×352 FP32; max 1.5e-3 px)"),
    ]
    y = 260
    for big, label, detail in cards:
        dr.rounded_rectangle((64, y, W-64, y+82), radius=14, fill=(20, 27, 40, 238), outline=(52, 66, 88, 255), width=1)
        dr.text((88, y+14), big, font=font(28, True), fill=(110, 200, 255, 255))
        dr.text((248, y+16), label, font=font(18, True), fill=(240, 244, 252, 255))
        dr.text((248, y+46), detail, font=font(12), fill=(160, 174, 196, 255))
        y += 94
    times = [v for v in timings.values() if v]
    if times:
        note = f"ff_demo wall time per domain: {min(times)/1000:.1f}–{max(times)/1000:.1f} s on 12 vCPU · NVIDIA RTX A6000 host · artifact generation completed on Brev"
    else:
        note = "ff_demo inference completed on ephemeral NVIDIA Brev GPU host"
    dr.text((64, 660), note, font=font(12), fill=(140, 154, 178, 255))
    dr.text((64, 682), "Repository: FoundationFlow-cpp-inference  ·  evidence: evidence/showcase/ (manifest, panels, outputs, validation log)",
            font=font(12), fill=(120, 134, 158, 255))
    return np.asarray(im.convert("RGB"))

def blend(a, b, alpha):
    return (a.astype(np.float32) * (1.0 - alpha) + b.astype(np.float32) * alpha).astype(np.uint8)

def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "$WORK/showcase_out"
    base_dir = sys.argv[2] if len(sys.argv) > 2 else "$WORK/stage"
    video_path = sys.argv[3] if len(sys.argv) > 3 else "$WORK/showcase_out/foundationflow_cpp_showcase.mp4"
    log_path = sys.argv[4] if len(sys.argv) > 4 else "$WORK/showcase_infer.log"
    timings = parse_timings(log_path)
    print("timings", timings, flush=True)

    packs = []
    for idx, d in enumerate(DOMAINS):
        print("loading", d["key"], flush=True)
        packs.append(build_domain_clip_inputs(idx, d["key"], out_dir, base_dir, timings))

    intro = make_intro()
    outro = make_outro(timings)

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
           "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-",
           "-an", "-vcodec", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", video_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    black = np.zeros((H, W, 3), np.uint8)
    prev_tail = None

    def emit(frame):
        proc.stdin.write(frame.tobytes())

    # intro 90 frames
    n_intro = 90
    for f in range(n_intro):
        if f < 12:
            emit(blend(black, intro, f / 12.0))
        elif f > n_intro - 13:
            emit(blend(intro, black, (f - (n_intro - 13)) / 12.0))
        else:
            emit(intro)

    # domains
    TITLE_LEN = 36
    PANEL_LEN = 189
    for idx, (d, pack) in enumerate(zip(DOMAINS, packs)):
        canvas = pack["canvas"]
        title_card = pack["title_card"]
        tl_base = pack["tl_base"]; flow_panel = pack["flow_panel"]; pts = pack["pts"]; arrows = pack["arrows"]
        tl_mask = pack["tl_mask"]; tl_chip_rgba = pack["tl_chip_rgba"]
        total = TITLE_LEN + PANEL_LEN
        print("encoding", d["key"], flush=True)
        for f in range(total):
            if f < 10:
                # fade from black into title card
                emit(blend(black, title_card, f / 10.0))
            elif f < TITLE_LEN - 10:
                emit(title_card)
            elif f < TITLE_LEN:
                # crossfade title card -> canvas (with static TL)
                a = (f - (TITLE_LEN - 10)) / 10.0
                base = canvas.copy()
                # paste static TL panel into base for preview during fade
                x, y, w, h = RECT_TL
                target = base[y:y+h, x:x+w]
                img_rgb = pack["tl_panel_static"][..., ::-1]
                target[:] = (target * (1.0 - tl_mask[..., None]) + img_rgb * tl_mask[..., None]).astype(np.uint8)
                base_img = Image.fromarray(base).convert("RGBA")
                base = np.asarray(Image.alpha_composite(base_img, tl_chip_rgba).convert("RGB"))
                emit(blend(title_card, base, a))
            else:
                pf = f - TITLE_LEN
                t = pf / FPS
                frame = canvas.copy()
                # render animated top-left panel
                tl_t = (t * 0.55) % 1.0
                tl_panel = render_input_panel(tl_base, flow_panel, pts, arrows, tl_t)
                x, y, w, h = RECT_TL
                target = frame[y:y+h, x:x+w]
                img_rgb = tl_panel[..., ::-1]
                target[:] = (target * (1.0 - tl_mask[..., None]) + img_rgb * tl_mask[..., None]).astype(np.uint8)
                # paste TL chips on top
                frame_img = Image.fromarray(frame).convert("RGBA")
                frame = np.asarray(Image.alpha_composite(frame_img, tl_chip_rgba).convert("RGB"))
                # fade out last 8 frames
                if pf >= PANEL_LEN - 8:
                    frame = blend(frame, black, (pf - (PANEL_LEN - 9)) / 8.0)
                emit(frame)

    # outro 120 frames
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
        "video": video_path,
        "width": W, "height": H, "fps": FPS,
        "total_frames": n_intro + len(DOMAINS) * (TITLE_LEN + PANEL_LEN) + n_outro,
        "domains": [p["stats"] for p in packs],
        "timings_ms": timings,
    }
    Path(out_dir, "showcase_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote", video_path, "frames", manifest["total_frames"], flush=True)

if __name__ == "__main__":
    main()
