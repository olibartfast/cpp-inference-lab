#!/usr/bin/env python3
"""Extract contact sheet and time-stamped panels from the long sequence showcase."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

W_TILE, H_TILE = 480, 270


def label_tile(frame, text):
    tile = cv2.resize(frame, (W_TILE, H_TILE), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (W_TILE, 28), (8, 10, 16), -1)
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
    title = int(m.get("title_frames", 60))
    black = int(m.get("inter_domain_black_frames", 8))
    domains = m["domains"]
    seg_starts = {}
    t_frames = intro
    for d in domains:
        seg_frames = title + int(d.get("sequence_video_frames", 900)) + black
        seg_starts[d["key"]] = t_frames
        t_frames += seg_frames
    outro_start = t_frames
    cap = cv2.VideoCapture(video)

    def frame_idx(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n))
        ok, fr = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {n}")
        return fr

    titles = {d["key"]: d["title"] for d in domains}
    tiles = [label_tile(frame_idx(intro // 2), "INTRO")]
    for d in domains:
        tiles.append(label_tile(frame_idx(seg_starts[d["key"]] + title // 2), f"{d['key'].upper()} - TITLE"))
    for seconds in (5.0, 15.0, 25.0):
        for d in domains:
            fi = seg_starts[d["key"]] + title + int(round(seconds * fps))
            tiles.append(label_tile(frame_idx(fi), f"{d['key'].upper()} - t = {seconds:.0f}.0 s"))
    tiles.append(label_tile(frame_idx(outro_start + int(m.get("outro_frames", 150)) // 2), "OUTRO"))
    while len(tiles) % 4 != 0:
        tiles.append(np.zeros((H_TILE, W_TILE, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(contact_path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print("wrote contact sheet", contact_path, sheet.shape)

    if panels_dir:
        pdir = Path(panels_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        for d in domains:
            k = d["key"]
            for seconds in (0, 6, 12, 18, 24, 30):
                fi = seg_starts[k] + title + int(round(min(seconds, 29.9) * fps))
                fr = frame_idx(fi)
                cv2.imwrite(str(pdir / f"{k}_t{seconds:02d}.jpg"), fr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print("wrote panels", pdir)


if __name__ == "__main__":
    main()
