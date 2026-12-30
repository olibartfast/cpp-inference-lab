#!/usr/bin/env python3
"""Extract a contact sheet and per-pair panels from the sequence showcase video/manifest."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np

KEYS = ["kitti", "spring", "adt", "dynrep", "panoptic", "droid"]
TITLES = {
    "kitti": "KITTI 2015",
    "spring": "Spring",
    "adt": "ADT-Flow",
    "dynrep": "Dynamic Replica",
    "panoptic": "Panoptic Studio",
    "droid": "DROID-Flow",
}


def label_tile(frame, text):
    tile = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (480, 28), (8, 10, 16), -1)
    cv2.putText(tile, text, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 248, 255), 1, cv2.LINE_AA)
    return tile


def main():
    video = sys.argv[1]
    manifest_path = sys.argv[2]
    contact_path = sys.argv[3]
    panels_dir = sys.argv[4] if len(sys.argv) > 4 else ""
    m = json.loads(Path(manifest_path).read_text())
    fps = float(m["fps"])
    intro = int(m.get("intro_frames", 90))
    title_frames = int(m.get("title_frames", 90))
    pair_frames = m.get("pair_frames_by_domain", {})
    seg_frames = m.get("segment_frames_by_domain", {})
    seg_starts = {}
    t = intro
    for k in KEYS:
        seg_starts[k] = t
        t += int(seg_frames[k])
    outro_start = t
    cap = cv2.VideoCapture(video)

    def frame_at(seconds):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(seconds * fps)))
        ok, fr = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read frame at {seconds:.2f}s")
        return fr

    def frame_idx(frame_number):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
        ok, fr = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {frame_number}")
        return fr

    tiles = []
    # intro
    tiles.append(label_tile(frame_idx(intro // 2), "INTRO"))
    # title cards
    for k in KEYS:
        tiles.append(label_tile(frame_idx(seg_starts[k] + title_frames // 2), f"{k.upper()} - TITLE"))
    # overview frames (pair 0)
    for k in KEYS:
        pf = int(pair_frames[k])
        ov = seg_starts[k] + title_frames + int(round(pf * 0.95))
        tiles.append(label_tile(frame_idx(ov), f"{k.upper()} - OVERVIEW (all 4 outputs)"))
    # focus frames (vary focused output across domains)
    for i, k in enumerate(KEYS):
        pf = int(pair_frames[k])
        flow_len = int(round(pf * 0.40))
        tour_len = int(round(pf * 0.50))
        focus_idx = [0, 1, 2, 3, 0, 1][i]
        focus_off = flow_len + int(round((focus_idx + 0.5) / 4.0 * tour_len))
        fr = frame_idx(seg_starts[k] + title_frames + focus_off)
        names = ["FLOW2D", "INVERSE_DEPTH_CHANGE", "FLOW3D", "DEPTH2"]
        tiles.append(label_tile(fr, f"{k.upper()} - FOCUS {names[focus_idx]}"))
    # outro
    tiles.append(label_tile(frame_idx(outro_start + int(m.get("outro_frames", 150)) // 2), "OUTRO"))
    while len(tiles) < 20:
        tiles.append(np.zeros((270, 480, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 20, 4)])
    cv2.imwrite(contact_path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print("wrote contact sheet", contact_path, sheet.shape)

    if panels_dir:
        pdir = Path(panels_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        for k in KEYS:
            pf = int(pair_frames[k])
            drec = [d for d in m["domains"] if d["key"] == k][0]
            npairs = int(drec["pairs"])
            for p in range(npairs):
                fi = seg_starts[k] + title_frames + p * pf + int(round(pf * 0.95))
                fr = frame_idx(fi)
                path = pdir / f"{k}_pair_{p:02d}.jpg"
                cv2.imwrite(str(path), fr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print("wrote panels", pdir)


if __name__ == "__main__":
    main()
