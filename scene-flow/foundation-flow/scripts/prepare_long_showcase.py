#!/usr/bin/env python3
"""Prepare >=30 s real video sequences per FoundationFlow task (offline, on a cloud GPU host).

Each task is represented by consecutive source frames over 30.0 s, mostly sampled at 10 Hz
(301 frames -> 300 consecutive C++ pair inferences per task); Project Aria's public sample
stream is native 5 Hz (151 frames -> 150 pairs over 30.0 s). Sources are public data:
KITTI raw drive 0014, Spring benchmark scenes, Project Aria MPS sample VRS, Dynamic
Replica valid left-camera sequences, Panoptic Studio (Dynamic 3D Gaussians release), and
DROID raw.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import shutil
import struct
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

SAMPLES = 301
SAMPLE_HZ = 10.0
CLIP_SECONDS = 30.0

KITTI_INTRINSICS = np.array(
    [[371.80686634460545, 0.0, 314.10463123993554],
     [0.0, 371.7753572881356, 47.84341694915255],
     [0.0, 0.0, 1.0]], dtype=np.float64)
DYNREP_SEQUENCES = ["06dcf6-3_obj_source_left", "0cde48-3_obj_source_left", "151c87-3_obj_source_left"]


def download(url: str, path: Path, label: str = "") -> Path:
    if path.exists() and path.stat().st_size > 0:
        print(f"using cached {path} ({path.stat().st_size} bytes)", flush=True)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"downloading {label or url} -> {path}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
        total = 0
        while True:
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
            if total % (64 * 1024 * 1024) < len(chunk):
                print(f"  {path.name}: {total / (1024*1024):.0f} MiB", flush=True)
    tmp.rename(path)
    print(f"downloaded {path} ({path.stat().st_size / (1024*1024):.1f} MiB)", flush=True)
    return path


def write_intrinsics(path: Path, k: np.ndarray) -> None:
    np.savetxt(path, k, fmt="%.8f")


def write_meta(out: Path, meta: dict) -> None:
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def prepare_kitti(stage: Path, out: Path) -> None:
    if out.exists() and (out / "frame_0300.png").exists():
        print("kitti already prepared", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    remote_url = ("https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/"
                  "2011_09_26_drive_0014/2011_09_26_drive_0014_sync.zip")
    rz = RemoteZip(remote_url)
    prefix = "2011_09_26/2011_09_26_drive_0014_sync/image_02/data"
    names = [f"{prefix}/{i:010d}.png" for i in range(SAMPLES)]
    missing = [n for n in names if n not in rz.infos]
    if missing:
        raise RuntimeError(f"KITTI missing members: {missing[:3]}")
    index_by_name = {n: i for i, n in enumerate(names)}
    done = [0]
    def handle(name: str, raw_bytes: bytes) -> None:
        i = index_by_name[name]
        raw = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
        cropped = raw[80:, :, :]
        resized = cv2.resize(cropped, (640, 152), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"frame_{i:04d}.png"), resized)
        done[0] += 1
        if done[0] % 50 == 0 or done[0] == 1:
            print(f"kitti frame {i}/{SAMPLES} raw={raw.shape} -> {resized.shape}", flush=True)
    print(f"kitti remote zip: fetching {len(names)} frames in parallel from {rz.range_file.size/1e6:.0f} MB archive", flush=True)
    rz.extract_parallel(names, handle, workers=10)
    write_intrinsics(out / "intrinsics.txt", KITTI_INTRINSICS)
    for i in range(SAMPLES):
        write_intrinsics(out / f"intrinsics_{i:04d}.txt", KITTI_INTRINSICS)
    write_meta(out, {
        "domain": "kitti", "frames": SAMPLES, "sample_rate_hz": SAMPLE_HZ, "clip_seconds": CLIP_SECONDS,
        "source_fps": 10.0, "source": "KITTI raw 2011_09_26_drive_0014 sync image_02 frames 0..300 (cvlibs.net); crop top 80 rows, resize 640x152",
        "frame_size": [640, 152], "depth_scale": 0.19, "depth_model": "Outdoor",
    })


class HTTPRangeFile(io.RawIOBase):
    """Read random byte ranges from a remote zip without downloading the whole archive."""
    def __init__(self, url: str):
        super().__init__()
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            self.url = response.geturl()
            content_range = response.headers["Content-Range"]
            self.size = int(content_range.rsplit("/", 1)[1])
        self.pos = 0
        self.cache_start = -1
        self.cache = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new = offset
        elif whence == io.SEEK_CUR:
            new = self.pos + offset
        elif whence == io.SEEK_END:
            new = self.size + offset
        else:
            raise ValueError("invalid whence")
        if new < 0:
            raise ValueError("negative seek")
        self.pos = min(new, self.size)
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.pos
        if size <= 0 or self.pos >= self.size:
            return b""
        size = min(size, self.size - self.pos)
        start = self.pos
        end = start + size - 1
        if self.cache_start <= start and end < self.cache_start + len(self.cache):
            rel = start - self.cache_start
            data = self.cache[rel:rel + size]
            self.pos += size
            return data
        block = max(size, 16 * 1024 * 1024)
        block = min(block, self.size - start)
        request = urllib.request.Request(self.url, headers={
            "Range": f"bytes={start}-{start + block - 1}", "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=180) as response:
            self.cache = response.read()
        self.cache_start = start
        data = self.cache[:size]
        self.pos += len(data)
        return data


class RemoteZip:
    """Parallel HTTP-range zip member extractor for large remote archives."""
    def __init__(self, url: str):
        self.range_file = HTTPRangeFile(url)
        self.url = self.range_file.url
        with zipfile.ZipFile(self.range_file) as archive:
            self.infos = {info.filename: info for info in archive.infolist()}

    def fetch_range(self, start: int, end: int) -> bytes:
        last_error = None
        for _ in range(4):
            try:
                request = urllib.request.Request(self.url, headers={
                    "Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(request, timeout=180) as response:
                    data = response.read()
                expected = end - start + 1
                if len(data) != expected:
                    raise RuntimeError(f"short range read {start}-{end}: {len(data)} != {expected}")
                return data
            except Exception as error:  # noqa: BLE001
                last_error = error
        raise RuntimeError(f"range request failed {start}-{end}: {last_error}")

    def member_bytes(self, name: str) -> bytes:
        info = self.infos[name]
        header_offset = info.header_offset
        first = self.fetch_range(header_offset, min(self.range_file.size - 1, header_offset + 1024 + info.compress_size - 1))
        if len(first) < 30:
            raise RuntimeError(f"short local header for {name}")
        sig, _ver, _flags, _method, _time, _date, _crc, _csize, _usize, fname_len, extra_len = (
            struct.unpack_from("<IHHHHHIIIHH", first, 0))
        if sig != 0x04034B50:
            raise RuntimeError(f"bad local header signature for {name}")
        data_offset = header_offset + 30 + fname_len + extra_len
        rel = data_offset - header_offset
        if rel + info.compress_size > len(first):
            extra = self.fetch_range(data_offset, data_offset + info.compress_size - 1)
            compressed = extra
        else:
            compressed = first[rel:rel + info.compress_size]
        if info.compress_type == 0:
            raw = compressed
        elif info.compress_type == 8:
            raw = zlib.decompress(compressed, -15)
        else:
            raise RuntimeError(f"unsupported zip compression {info.compress_type} for {name}")
        if len(raw) != info.file_size:
            raise RuntimeError(f"unexpected member size for {name}: {len(raw)} != {info.file_size}")
        if zlib.crc32(raw) & 0xFFFFFFFF != info.CRC:
            raise RuntimeError(f"CRC mismatch for {name}")
        return raw

    def extract_parallel(self, names, handler, workers: int = 8):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.member_bytes, name): name for name in names}
            for future in as_completed(futures):
                name = futures[future]
                handler(name, future.result())


SPRING_SCENES = [("0012", 266), ("0015", 263), ("0032", 73), ("0039", 77), ("0017", 48)]


def prepare_spring(stage: Path, out: Path) -> None:
    if out.exists() and (out / "frame_0300.png").exists():
        print("spring already prepared", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    cam_zip = stage / "spring_cam_data.zip"
    total_frames = sum(n for _, n in SPRING_SCENES)
    max_global = int(round((SAMPLES - 1) / SAMPLE_HZ * 24.0))
    if max_global >= total_frames:
        raise RuntimeError("Spring scene list too short")
    starts = []
    acc = 0
    for scene, n in SPRING_SCENES:
        starts.append((acc, acc + n, scene))
        acc += n
    rz = RemoteZip("https://darus.uni-stuttgart.de/api/access/datafile/199097")
    # Cache cam_data intrinsics lines per scene.
    cam_lines = {}
    with zipfile.ZipFile(cam_zip) as archive:
        for scene, _ in SPRING_SCENES:
            cam_lines[scene] = archive.read(f"spring/train/{scene}/cam_data/intrinsics.txt").decode("utf-8").splitlines()
    members = {}
    for i in range(SAMPLES):
        global_index = min(max_global, int(round(i / SAMPLE_HZ * 24.0)))
        scene_start, scene_end, scene = next((a, b, s) for a, b, s in starts if a <= global_index < b)
        local = global_index - scene_start + 1
        member = f"spring/train/{scene}/frame_left/frame_left_{local:04d}.png"
        if member not in rz.infos:
            raise RuntimeError(f"missing Spring member {member}")
        members.setdefault(member, []).append((i, scene, local))
    done = [0]
    def handle(name: str, raw_bytes: bytes) -> None:
        for i, scene, local in members[name]:
            raw = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
            resized = cv2.resize(raw, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / f"frame_{i:04d}.png"), resized)
            line = cam_lines[scene][min(local - 1, len(cam_lines[scene]) - 1)].replace(",", " ").split()
            fx, fy, cx, cy = (float(v) / 3.0 for v in line[:4])
            k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            write_intrinsics(out / f"intrinsics_{i:04d}.txt", k)
            if i == 0:
                write_intrinsics(out / "intrinsics.txt", k)
        done[0] += len(members[name])
        if done[0] % 25 < len(members[name]) or done[0] == SAMPLES:
            print(f"spring frames {done[0]}/{SAMPLES} (last {name})", flush=True)
    print(f"spring remote zip: fetching {len(members)} unique frames for {SAMPLES} samples in parallel", flush=True)
    rz.extract_parallel(list(members), handle, workers=10)
    write_meta(out, {
        "domain": "spring", "frames": SAMPLES, "sample_rate_hz": SAMPLE_HZ, "clip_seconds": CLIP_SECONDS,
        "source_fps": 24.0,
        "source": "Spring train scenes 0012, 0015, 0032, 0039, 0017 left camera concatenated (DaRUS doi:10.18419/darus-3376), 30.0 s at 10 Hz; resize 640x360",
        "frame_size": [640, 360], "depth_scale": 2.31, "depth_model": "Outdoor",
    })


def prepare_aria(stage: Path, out: Path) -> None:
    if out.exists() and (out / "meta.json").exists():
        meta_now = json.loads((out / "meta.json").read_text())
        if meta_now.get("frames") == int(round(CLIP_SECONDS * meta_now.get("sample_rate_hz", 10.0))) + 1:
            print("aria already prepared", flush=True)
            return
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    vrs = download(
        "https://www.projectaria.com/async/sample/download/?bucket=mps&filename=sample.vrs",
        stage / "downloads" / "aria_sample.vrs", "Project Aria MPS sample.vrs")
    from projectaria_tools.core import data_provider
    from projectaria_tools.core.stream_id import StreamId
    provider = data_provider.create_vrs_data_provider(str(vrs))
    if provider is None:
        raise RuntimeError("failed to open Aria VRS")
    sid = StreamId("214-1")
    n = provider.get_num_data(sid)
    img0, rec0 = provider.get_image_data_by_index(sid, 0)
    img_last, rec_last = provider.get_image_data_by_index(sid, n - 1)
    t0 = int(rec0.capture_timestamp_ns)
    t_last = int(rec_last.capture_timestamp_ns)
    duration = (t_last - t0) * 1e-9
    fps = (n - 1) / duration if duration > 0 else 20.0
    print(f"aria stream 214-1: {n} records, duration {duration:.2f}s, fps ~{fps:.2f}", flush=True)
    if duration < CLIP_SECONDS:
        raise RuntimeError(f"Aria sample duration {duration:.2f}s < {CLIP_SECONDS}s")
    # Process at up to 10 Hz; if the source stream is slower (this sample is 5 Hz), use every native frame.
    sample_hz = float(min(SAMPLE_HZ, round(fps * 100.0) / 100.0))
    samples = int(round(CLIP_SECONDS * sample_hz)) + 1
    calib = provider.get_device_calibration().get_camera_calib("camera-rgb")
    focal = np.array(calib.get_focal_lengths(), dtype=np.float64)
    principal = np.array(calib.get_principal_point(), dtype=np.float64)
    array0 = img0.to_numpy_array()
    orig_w, orig_h = array0.shape[1], array0.shape[0]
    scale = 512.0 / orig_w
    # Camera-RGB is stored rotated 90 degrees; rotate clockwise to upright, then resize to 512x512.
    cx_rot = (orig_h - 1.0 - principal[1] + 0.5) * scale - 0.5
    cy_rot = (principal[0] + 0.5) * scale - 0.5
    k = np.array([[focal[0] * scale, 0.0, cx_rot], [0.0, focal[1] * scale, cy_rot], [0.0, 0.0, 1.0]])
    print("aria calib", focal, principal, "rotated K", k.tolist(), flush=True)
    last_index = -1
    last_image = None
    for i in range(samples):
        t = i / sample_hz
        index = min(n - 1, int(round(t * fps)))
        if index != last_index:
            image_data, _ = provider.get_image_data_by_index(sid, index)
            rgb = image_data.to_numpy_array()
            rotated = np.rot90(rgb, k=-1)
            bgr = cv2.cvtColor(rotated, cv2.COLOR_RGB2BGR)
            last_image = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_AREA)
            last_index = index
        cv2.imwrite(str(out / f"frame_{i:04d}.png"), last_image)
        write_intrinsics(out / f"intrinsics_{i:04d}.txt", k)
        if i == 0:
            write_intrinsics(out / "intrinsics.txt", k)
        if i % 30 == 0:
            print(f"aria frame {i}/{samples} source record {index}", flush=True)
    write_meta(out, {
        "domain": "adt", "frames": samples, "sample_rate_hz": sample_hz, "clip_seconds": CLIP_SECONDS,
        "source_fps": round(fps, 3),
        "source": f"Project Aria MPS public sample.vrs, camera-rgb stream (214-1), first 30.0 s at native {sample_hz:.0f} Hz, rotated 90 deg CW upright, resize 512x512",
        "frame_size": [512, 512], "depth_scale": 2.0, "depth_model": "Indoor",
    })


def prepare_dynrep(stage: Path, out: Path) -> None:
    if out.exists() and (out / "frame_0300.png").exists():
        meta_path = out / "meta.json"
        if meta_path.exists():
            meta_now = json.loads(meta_path.read_text())
            if meta_now.get("sequences") == DYNREP_SEQUENCES:
                print("dynrep already prepared", flush=True)
                return
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    ann_zip = download(
        "https://dl.fbaipublicfiles.com/dynamic_replica_v2/valid/valid_000.zip",
        stage / "downloads" / "dynrep_valid_000.zip",
        "Dynamic Replica valid annotations (valid_000.zip, 2 MB)")
    with zipfile.ZipFile(ann_zip) as archive:
        annotations = json.loads(gzip.decompress(archive.read("frame_annotations_valid.jgz")))
    by_sequence: dict[str, dict[int, dict]] = {seq: {} for seq in DYNREP_SEQUENCES}
    for item in annotations:
        if item.get("camera_name") != "left" or not item.get("trajectories"):
            continue
        for seq in DYNREP_SEQUENCES:
            if item["trajectories"]["path"].startswith(seq + "/"):
                by_sequence[seq][int(item["frame_number"])] = item
                break
    for seq in DYNREP_SEQUENCES:
        if len(by_sequence[seq]) != 300:
            raise RuntimeError(f"Dynamic Replica sequence {seq}: expected 300 frames, found {len(by_sequence[seq])}")

    def intrinsics_for(seq: str, local_index: int) -> np.ndarray:
        item = by_sequence[seq][local_index]
        height, width = item["image"]["size"]
        viewpoint = item["viewpoint"]
        if viewpoint.get("intrinsics_format") != "ndc_isotropic":
            raise RuntimeError(f"unexpected Dynamic Replica intrinsics format: {viewpoint.get('intrinsics_format')}")
        scale = float(min(height, width))
        fx_ndc, fy_ndc = viewpoint["focal_length"]
        px_ndc, py_ndc = viewpoint["principal_point"]
        native_w, native_h = 640.0, 360.0
        fx = fx_ndc * scale / 2.0 * (native_w / width)
        fy = fy_ndc * scale / 2.0 * (native_h / height)
        cx = (-px_ndc * scale / 2.0 + width / 2.0 - 0.5) * (native_w / width)
        cy = (-py_ndc * scale / 2.0 + height / 2.0 - 0.5) * (native_h / height)
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    frames_per_sequence = 300
    fps = 30.0
    total_frames = len(DYNREP_SEQUENCES) * frames_per_sequence
    members: dict[str, list[tuple[int, str, int]]] = {}
    for i in range(SAMPLES):
        global_index = min(total_frames - 1, int(round(i / SAMPLE_HZ * fps)))
        seq_index = global_index // frames_per_sequence
        local_index = global_index % frames_per_sequence
        seq = DYNREP_SEQUENCES[seq_index]
        member = f"{seq}/images/{seq}-{local_index:04d}.png"
        members.setdefault(member, []).append((i, seq, local_index))
    rz = RemoteZip("https://dl.fbaipublicfiles.com/dynamic_replica_v2/valid/valid_001.zip")
    missing = [m for m in members if m not in rz.infos]
    if missing:
        raise RuntimeError(f"Dynamic Replica archive missing members: {missing[:3]}")
    done = [0]

    def handle(name: str, raw_bytes: bytes) -> None:
        for i, seq, local_index in members[name]:
            raw = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
            if raw is None:
                raise RuntimeError(f"failed to decode {name}")
            resized = cv2.resize(raw, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / f"frame_{i:04d}.png"), resized)
            k = intrinsics_for(seq, local_index)
            write_intrinsics(out / f"intrinsics_{i:04d}.txt", k)
            if i == 0:
                write_intrinsics(out / "intrinsics.txt", k)
        done[0] += len(members[name])
        if done[0] % 25 < len(members[name]) or done[0] == SAMPLES:
            print(f"dynrep frames {done[0]}/{SAMPLES} (last {name})", flush=True)

    print(f"dynrep valid_001.zip: fetching {len(members)} unique frames for {SAMPLES} samples in parallel", flush=True)
    rz.extract_parallel(list(members), handle, workers=10)
    write_meta(out, {
        "domain": "dynrep", "frames": SAMPLES, "sample_rate_hz": SAMPLE_HZ, "clip_seconds": CLIP_SECONDS,
        "source_fps": fps,
        "source": "Dynamic Replica valid left camera (dynamic-stereo.github.io; CC BY-NC 4.0), 3 sequences x 300 frames at 30 fps concatenated = 900 frames / 30.0 s: " +
                  ", ".join(DYNREP_SEQUENCES) + "; 10 Hz sampling, resize 640x360, exact per-frame intrinsics scaled 0.5",
        "sequences": [{"name": seq, "frames": frames_per_sequence, "duration_s": frames_per_sequence / fps}
                      for seq in DYNREP_SEQUENCES],
        "frame_size": [640, 360], "depth_scale": 2.0, "depth_model": "Indoor",
    })


def prepare_panoptic(stage: Path, out: Path) -> None:
    if out.exists() and (out / "frame_0300.jpg").exists():
        print("panoptic already prepared", flush=True)
        return
    shutil.copytree(stage / "panoptic", out)


def prepare_droid(stage: Path, out: Path) -> None:
    if out.exists() and (out / "frame_0300.png").exists():
        print("droid already prepared", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    episodes = json.loads((stage / "droid_episodes.json").read_text())
    episodes = sorted(episodes, key=lambda e: -int(e["trajectory_length"]))[:3]
    bucket = "https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1"
    frames_by_episode = []
    intr_by_episode = []
    episode_infos = []
    for ep in episodes:
        name = ep["episode"]
        rel = ep["relative_path"].replace(" ", "%20")
        meta_path = download(f"{bucket}/{rel}/metadata_{name}.json",
                             stage / "downloads" / f"droid_{name}_metadata.json", f"DROID metadata {name}")
        metadata = json.loads(meta_path.read_text())
        left_path = metadata.get("left_mp4_path")
        if not left_path:
            raise RuntimeError(f"no left_mp4_path in {name}")
        serial = Path(left_path).stem
        mp4_url = f"{bucket}/{rel}/recordings/MP4/{serial}-stereo.mp4"
        mp4_path = download(mp4_url, stage / "downloads" / f"droid_{name}_{serial}-stereo.mp4",
                            f"DROID stereo MP4 {name} {serial}")
        cams = ep["cameras"]
        if serial not in cams:
            serial = sorted(cams)[0]
        fx, fy, cx, cy = cams[serial]["intrinsics"]
        k = np.array([[fx * 0.5, 0.0, cx * 0.5], [0.0, fy * 0.5, cy * 0.5], [0.0, 0.0, 1.0]])
        cap = cv2.VideoCapture(str(mp4_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"droid episode {name} serial {serial} fps={fps} frames={count} dur={count/fps:.2f}s", flush=True)
        episode_frames = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            left = frame[:, :frame.shape[1] // 2]
            resized = cv2.resize(left, (640, 360), interpolation=cv2.INTER_AREA)
            episode_frames.append(resized)
            idx += 1
        cap.release()
        frames_by_episode.append(episode_frames)
        intr_by_episode.append(k)
        episode_infos.append({"episode": name, "serial": serial, "fps": fps, "frames": len(episode_frames),
                              "duration_s": round(len(episode_frames) / fps, 3)})
    # Concatenate episodes at their native 60 fps.
    flat = []
    for frames in frames_by_episode:
        flat.extend(frames)
    fps = 60.0
    total_duration = len(flat) / fps
    print(f"droid total concatenated frames {len(flat)} duration {total_duration:.2f}s", flush=True)
    if total_duration < CLIP_SECONDS:
        raise RuntimeError(f"DROID concatenation too short: {total_duration:.2f}s")
    for i in range(SAMPLES):
        source_index = min(len(flat) - 1, int(round(i / SAMPLE_HZ * fps)))
        # Determine which episode owns source_index.
        acc = 0
        ep_idx = 0
        for j, frames in enumerate(frames_by_episode):
            if source_index < acc + len(frames):
                ep_idx = j
                local_idx = source_index - acc
                break
            acc += len(frames)
        else:
            ep_idx = len(frames_by_episode) - 1
            local_idx = len(frames_by_episode[-1]) - 1
        cv2.imwrite(str(out / f"frame_{i:04d}.png"), frames_by_episode[ep_idx][local_idx])
        write_intrinsics(out / f"intrinsics_{i:04d}.txt", intr_by_episode[ep_idx])
        if i == 0:
            write_intrinsics(out / "intrinsics.txt", intr_by_episode[ep_idx])
        if i % 50 == 0:
            print(f"droid frame {i}/{SAMPLES} source {source_index} episode {episode_infos[ep_idx]['episode']}", flush=True)
    write_meta(out, {
        "domain": "droid", "frames": SAMPLES, "sample_rate_hz": SAMPLE_HZ, "clip_seconds": CLIP_SECONDS,
        "source_fps": fps,
        "source": "DROID raw 1.0.1 concatenated left-eye stereo clips from 3 episodes (30.0 s): " +
                  ", ".join(e["episode"] for e in episode_infos) + "; resize 640x360",
        "episodes": episode_infos,
        "frame_size": [640, 360], "depth_scale": 2.0, "depth_model": "Indoor",
    })


PREPARERS = {
    "kitti": prepare_kitti,
    "spring": prepare_spring,
    "adt": prepare_aria,
    "dynrep": prepare_dynrep,
    "panoptic": prepare_panoptic,
    "droid": prepare_droid,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--domains", nargs="+", default=list(PREPARERS))
    args = parser.parse_args()
    for domain in args.domains:
        print(f"=== preparing {domain} ===", flush=True)
        PREPARERS[domain](args.stage_dir, args.out_root / domain)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
