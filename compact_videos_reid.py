#!/usr/bin/env python3
"""
GPU-Accelerated Video Processing Pipeline + Cross-Video ReID
=============================================================================
Uses torchcodec for GPU decoding, Batched Inference, TensorRT export,
and PyTorch native motion masking to filter out parked cars.
Adds optional object ReID using SQLite persistence.
"""

import argparse
import csv
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

try:
    from torchcodec.decoders import VideoDecoder
except ImportError:
    print("Error: torchcodec not found. Install it in the uv environment.")
    import sys

    sys.exit(1)

from ultralytics import RTDETR, YOLO

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

TARGET_CLASSES = {0: "person", 2: "car", 5: "bus", 7: "truck"}

# Some classes should be required to move to be valid (e.g. cars).
REQUIRE_MOTION_CLASSES = {"car", "bus", "truck"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compact videos using GPU decoding and YOLO26/RTDETR + ReID"
    )
    parser.add_argument(
        "--input", required=True, help="Input video file or directory path"
    )
    parser.add_argument(
        "--output-dir",
        help="Directory to save the compacted video (defaults to input file's directory)",
    )
    parser.add_argument(
        "--model", type=str, default="yolo26n.pt", help="Model path/name"
    )
    parser.add_argument(
        "--model-type",
        choices=["yolo", "rtdetr"],
        default="yolo",
        help="Architecture of the model",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument(
        "--frame-skip", type=int, default=4, help="Process every Nth frame"
    )
    parser.add_argument(
        "--downscale", type=int, default=640, help="Downscale width for processing"
    )
    parser.add_argument(
        "--buffer-sec",
        type=float,
        default=2.0,
        help="Seconds to include before detection",
    )
    parser.add_argument(
        "--post-roll-sec",
        type=float,
        default=2.0,
        help="Seconds to include after detection ends",
    )
    parser.add_argument(
        "--batch-size", type=int, default=16, help="Batch size for YOLO inference"
    )
    parser.add_argument(
        "--tensorrt", action="store_true", help="Enable automatic TensorRT export"
    )
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=0.02,
        help="Fraction of bbox that must be moving",
    )
    parser.add_argument(
        "--motion-diff",
        type=float,
        default=0.08,
        help="Pixel difference threshold for motion",
    )
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=0.005,
        help="Minimum bbox area vs frame area",
    )
    parser.add_argument(
        "--max-files", type=int, default=0, help="Maximum number of files to process"
    )
    parser.add_argument(
        "--older-than-days",
        type=float,
        default=0,
        help="Only process files older than X days",
    )
    parser.add_argument(
        "--delete", action="store_true", help="Delete the original file if success"
    )
    parser.add_argument("--dry-run", action="store_true", help="Dry run mode")
    parser.add_argument(
        "--stats-file", help="Path to CSV file to log detection statistics"
    )
    parser.add_argument(
        "--jsonl-file", help="Path to JSONL file to log detailed detection statistics"
    )

    # ReID Specific
    parser.add_argument(
        "--reid", action="store_true", help="Enable Cross-Video Object ReID"
    )
    parser.add_argument(
        "--reid-db", default="detection_index.db", help="SQLite database path"
    )
    parser.add_argument(
        "--reid-threshold",
        type=float,
        default=0.85,
        help="Cosine similarity threshold for matching",
    )

    # External Motion Logs Integration
    parser.add_argument(
        "--motion-logs",
        help="Path to directory containing ONVIF log files (*.jsonl)",
    )
    parser.add_argument(
        "--inferred-cameras",
        help="Comma-separated list of camera aliases that require 'inferred_stopped' events (e.g. Hill,Kroof)",
    )
    parser.add_argument(
        "--motion-log-timeout",
        type=float,
        default=10.0,
        help="Global timeout for closing an event if neither 'false' nor 'inferred_stopped' is found",
    )
    parser.add_argument(
        "--continue-until-silence",
        action="store_true",
        help="Once an event is triggered by a log, follow it with YOLO until it's gone, even after the log interval ends",
    )

    return parser.parse_args()


class SQLiteStorage:
    def __init__(self, db_path):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS objects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    first_seen TEXT,
                    last_seen TEXT,
                    total_detections INTEGER,
                    primary_class TEXT,
                    best_signature BLOB
                )
            """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signatures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    object_id INTEGER,
                    embedding_blob BLOB,
                    video_file TEXT,
                    timestamp TEXT,
                    FOREIGN KEY(object_id) REFERENCES objects(id)
                )
            """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_signatures_obj ON signatures(object_id)"
            )

    def find_match(self, embedding, threshold=0.85):
        """Compare embedding against all stored object 'best signatures'"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT id, best_signature FROM objects")
            best_match_id = None
            max_sim = -1.0

            for obj_id, sig_blob in cursor:
                if not sig_blob:
                    continue
                stored_sig = np.frombuffer(sig_blob, dtype=np.float32)
                # Cosine Similarity
                sim = np.dot(embedding, stored_sig) / (
                    np.linalg.norm(embedding) * np.linalg.norm(stored_sig) + 1e-6
                )
                if sim > max_sim:
                    max_sim = sim
                    best_match_id = obj_id

            if max_sim >= threshold:
                return best_match_id, max_sim
        return None, 0.0

    def add_object(self, class_name, embedding, timestamp, video_file):
        ts_str = (
            timestamp.isoformat() if hasattr(timestamp, "isoformat") else str(timestamp)
        )
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO objects (first_seen, last_seen, total_detections, primary_class, best_signature)
                VALUES (?, ?, ?, ?, ?)
            """,
                (ts_str, ts_str, 1, class_name, embedding.tobytes()),
            )
            obj_id = cursor.lastrowid

            conn.execute(
                """
                INSERT INTO signatures (object_id, embedding_blob, video_file, timestamp)
                VALUES (?, ?, ?, ?)
            """,
                (obj_id, embedding.tobytes(), video_file, ts_str),
            )
            return obj_id

    def update_object(self, obj_id, embedding, timestamp, video_file):
        ts_str = (
            timestamp.isoformat() if hasattr(timestamp, "isoformat") else str(timestamp)
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE objects SET last_seen = ?, total_detections = total_detections + 1 WHERE id = ?
            """,
                (ts_str, obj_id),
            )
            conn.execute(
                """
                INSERT INTO signatures (object_id, embedding_blob, video_file, timestamp)
                VALUES (?, ?, ?, ?)
            """,
                (obj_id, embedding.tobytes(), video_file, ts_str),
            )


class ReIDManager:
    def __init__(self, device="cuda"):
        import torchvision.transforms as T
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        self.device = device
        # Using MobileNetV3 Small as a fast feature extractor
        weights = MobileNet_V3_Small_Weights.DEFAULT
        full_model = mobilenet_v3_small(weights=weights).to(device).eval()
        self.extractor = full_model.features
        self.avgpool = full_model.avgpool

        self.transform = T.Compose(
            [
                T.Resize((224, 224)),
                T.ConvertImageDtype(torch.float32),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @torch.no_grad()
    def get_embedding(self, crop):
        """crop: (3, H, W) unit8 tensor. Returns L2-normalized embedding."""
        t_crop = self.transform(crop.float() / 255.0).unsqueeze(0).to(self.device)
        features = self.extractor(t_crop)
        pooled = self.avgpool(features).flatten(1)  # (1, 576)
        norm_emb = F.normalize(pooled, p=2, dim=1).squeeze(0)
        return norm_emb.cpu().numpy()


class ModelWrapper:
    def __init__(
        self,
        model_path,
        model_type,
        conf,
        min_area_ratio,
        device="cuda",
        use_tensorrt=False,
        batch_size=16,
    ):
        self.device = device
        self.conf = conf
        self.min_area_ratio = min_area_ratio

        # Check if TensorRT engine exists or needs export
        base_name, _ = os.path.splitext(model_path)
        engine_path = f"{base_name}_b{batch_size}.engine"

        if use_tensorrt:
            if os.path.exists(engine_path):
                log.info(f"Found TensorRT engine: {engine_path}")
                model_to_load = engine_path
            else:
                log.info(
                    f"TensorRT engine not found. Exporting {model_path} to TensorRT with batch size {batch_size} (this takes a few minutes)..."
                )
                temp_model = (
                    YOLO(model_path, task="detect")
                    if model_type == "yolo"
                    else RTDETR(model_path, task="detect")
                )
                # Export to engine formats, ensure dynamic batching is enabled up to batch_size
                exported_path = temp_model.export(
                    format="engine",
                    half=True,
                    device=device,
                    dynamic=True,
                    batch=batch_size,
                )

                # Rename the exported engine to include the batch size so we don't mix them up
                if os.path.exists(exported_path) and exported_path != engine_path:
                    os.rename(exported_path, engine_path)

                model_to_load = engine_path

                # Clear PyTorch memory holding the temporary model used for export
                del temp_model
                import gc

                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()

                log.info(f"Export complete: {model_to_load}")
        else:
            model_to_load = model_path

        log.info(
            f"Loading {model_type.upper()} model '{model_to_load}' on {self.device}"
        )
        if model_type == "rtdetr":
            self.model = RTDETR(model_to_load, task="detect")
        else:
            self.model = YOLO(model_to_load, task="detect")

        if not use_tensorrt:
            dummy = torch.zeros((1, 3, 320, 320), device=device)
            self.model(dummy, verbose=False)
            self.model.to(self.device)
            if hasattr(self.model, "model"):
                self.model.model.half()

    def detect_batch_with_motion(self, tensor_batch_fp16, motion_masks):
        """
        tensor_batch_fp16: (B, 3, H, W) float16 tensor
        motion_masks: (B, H, W) boolean tensor where True means moving pixel
        Returns list of dicts with verified classes, max_conf, max_area, and count per frame.
        """
        results = self.model(tensor_batch_fp16, conf=self.conf, verbose=False)

        batch_detected = []
        for i, r in enumerate(results):
            found_classes = set()
            max_conf = 0.0
            max_area = 0.0
            valid_obj_count = 0
            valid_boxes = []
            mask = motion_masks[i]  # (H, W) boolean
            if r.boxes:
                classes = r.boxes.cls.cpu().numpy()
                boxes = r.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                confs = r.boxes.conf.cpu().numpy()

                # Full frame dimensions for area ratio check
                frame_h, frame_w = mask.shape
                frame_area = frame_h * frame_w

                for c, box, conf in zip(classes, boxes, confs):
                    cls_id = int(c)
                    if cls_id in TARGET_CLASSES:
                        class_name = TARGET_CLASSES[cls_id]

                        x1, y1, x2, y2 = map(int, box)
                        x1, x2 = max(0, x1), min(frame_w, x2)
                        y1, y2 = max(0, y1), min(frame_h, y2)

                        box_area = (x2 - x1) * (y2 - y1)
                        area_ratio = box_area / frame_area if frame_area > 0 else 0

                        # Apply minimum area constraint
                        if area_ratio < self.min_area_ratio:
                            continue

                        # Apply motion filter
                        if box_area > 0:
                            box_mask = mask[y1:y2, x1:x2]
                            moving_pixels = box_mask.sum().item()
                            motion_ratio = moving_pixels / box_area

                            # Only accept if moving pixels exceed the threshold
                            if motion_ratio > 0.02:
                                found_classes.add(class_name)
                                valid_boxes.append(
                                    {
                                        "class": class_name,
                                        "box": (x1, y1, x2, y2),
                                        "conf": float(conf),
                                    }
                                )
                                max_conf = max(max_conf, float(conf))
                                max_area = max(max_area, float(area_ratio))
                                valid_obj_count += 1

            batch_detected.append(
                {
                    "classes": found_classes,
                    "max_conf": max_conf,
                    "max_area": max_area,
                    "count": valid_obj_count,
                    "valid_boxes": valid_boxes,
                }
            )

        return batch_detected


def extract_with_ffmpeg(events, video_path, output_path, fps):
    log.info(f"Extracting {len(events)} segments via stream copy...")
    start_time = time.time()

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        list_path = f.name
        for start_frame, end_frame in events:
            start_sec = max(0, start_frame / fps)
            end_sec = end_frame / fps
            f.write(f"file '{os.path.abspath(video_path)}'\n")
            f.write(f"inpoint {start_sec:.3f}\n")
            f.write(f"outpoint {end_sec:.3f}\n")

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        list_path,
        "-c",
        "copy",
        output_path,
    ]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        log.error(f"FFmpeg extraction failed: {e}")
    finally:
        if os.path.exists(list_path):
            os.remove(list_path)

    log.info(f"Extraction completed in {time.time() - start_time:.2f}s")


def rgb_to_grayscale(tensor):
    """Convert (B, 3, H, W) RGB tensor to (B, H, W) grayscale"""
    # Weights for RGB to Luma
    weights = torch.tensor(
        [0.2989, 0.5870, 0.1140], device=tensor.device, dtype=tensor.dtype
    )
    weights = weights.view(1, 3, 1, 1)
    return (tensor * weights).sum(dim=1)


def parse_video_metadata(filename):
    """
    Extracts camera name and base timestamp from filename.
    Expected format: CamName-YYYY-MM-DD_HH-MM.mkv
    Returns (cam_name, base_ts_local) where local has TZ if possible.
    """
    basename = os.path.basename(filename)
    # Regex to match CamName-YYYY-MM-DD_HH-MM
    match = re.match(r"^(.+)-(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})", basename)
    if match:
        cam_name = match.group(1)
        ts_str = match.group(2)
        try:
            # Parse as local time. We DON'T convert to UTC yet as log comparison should be timezone-consistent.
            base_ts = datetime.strptime(ts_str, "%Y-%m-%d_%H-%M")
            # Assume computer's local timezone
            base_ts = base_ts.astimezone()
            return cam_name, base_ts
        except ValueError:
            pass

    # Fallback: use directory name as cam name if possible
    parent_dir = os.path.basename(os.path.dirname(filename))
    return parent_dir if parent_dir else "unknown", None


def load_motion_intervals(
    log_dir,
    cam_name,
    base_ts,
    duration_sec,
    inferred_cam_list=None,
    gap_tolerance_sec=10.0,
    timeout_sec=10.0,
):
    """
    Find relevant .jsonl files and extract [start_offset, end_offset] intervals.
    Includes a gap_tolerance to merge segments that are very close (reduces seeking).
    """
    if not base_ts:
        return None

    import json
    from datetime import timedelta

    video_end_ts = base_ts + timedelta(seconds=duration_sec)
    inferred_set = set(inferred_cam_list or [])

    # Find relevant log files.
    relevant_logs = []
    if os.path.isdir(log_dir):
        for f in os.listdir(log_dir):
            if f.startswith(f"{cam_name}-") and f.endswith(".jsonl"):
                relevant_logs.append(os.path.join(log_dir, f))

    if not relevant_logs:
        return None

    intervals = []
    active_motion = {}

    for log_path in sorted(relevant_logs):
        try:
            with open(log_path, "r") as f:
                for line in f:
                    try:
                        data = json.loads(line)
                    except:
                        continue
                    if data.get("event") != "motion_detected":
                        continue
                    ts_str = data.get("ts")
                    if not ts_str:
                        continue
                    try:
                        # Use a more robust parsing for UTC and local mixed
                        if ts_str.endswith("Z"):
                            ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                        else:
                            ts = datetime.fromisoformat(ts_str)
                    except:
                        continue

                    if ts < (base_ts - timedelta(minutes=5)) or ts > (
                        video_end_ts + timedelta(minutes=5)
                    ):
                        continue

                    source = (
                        data.get("src_Rule") or data.get("src_Source") or "unknown_src"
                    )
                    obj_id = data.get("ObjectId")
                    key = (data.get("topic"), source, obj_id)

                    # Find the state in various possible fields
                    state_val = None
                    for field in ["data_State", "data_IsMotion", "data_IsInside"]:
                        if field in data:
                            state_val = data[field]
                            break

                    state_str = str(state_val).lower() if state_val is not None else ""

                    if state_str == "true":
                        if key in active_motion:
                            # If we see another 'true' while already active, check if it's a re-pulse
                            prev_ts = active_motion[key]
                            if (ts - prev_ts).total_seconds() > timeout_sec:
                                # Previous one timed out. Close it and start new.
                                si = max(0, (prev_ts - base_ts).total_seconds())
                                ei = min(duration_sec, (prev_ts - base_ts).total_seconds() + timeout_sec)
                                if ei > si:
                                    intervals.append((si, ei))
                                active_motion[key] = ts
                            else:
                                # Within heartbeat range, just keep it alive
                                pass
                        else:
                            active_motion[key] = ts
                    elif state_str == "false":
                        if data.get("inferred_stopped", False) and (
                            cam_name not in inferred_set
                        ):
                            continue
                        if key in active_motion:
                            start_ts = active_motion.pop(key)
                            si = max(0, (start_ts - base_ts).total_seconds())
                            ei = min(duration_sec, (ts - base_ts).total_seconds())
                            if ei > si:
                                intervals.append((si, ei))

        except Exception as e:
            log.warning(f"Error reading log {log_path}: {e}")

    # Close any still-active motions using the timeout or the end of the video
    for key, start_ts in active_motion.items():
        si = max(0, (start_ts - base_ts).total_seconds())
        # For pulsed events, we only use the timeout. For state events, we could go to end.
        # But to be safe and AI-driven, we just create a small trigger window.
        ei = min(duration_sec, (start_ts - base_ts).total_seconds() + timeout_sec)
        if ei > si:
            intervals.append((si, ei))

    if not intervals:
        return []

    intervals.sort()
    merged = []
    if intervals:
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e + gap_tolerance_sec:
                cur_e = max(cur_e, e)
            else:
                merged.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((cur_s, cur_e))
    return merged


def process_video(
    input_file, output_dir_base, args, model, device, reid_mgr=None, db=None
):
    """
    Process a single video file:
    1. Open with torchcodec
    2. Lazy-load models if needed
    3. Detect objects in batches
    4. Extract segments
    5. ReID objects
    6. Log to CSV/JSONL
    """
    # Determine output directory
    if output_dir_base is None:
        output_dir = os.path.dirname(os.path.abspath(input_file))
        if (
            not output_dir
        ):  # Handles case where input is just a filename in the current directory
            output_dir = "."
    else:
        output_dir = output_dir_base

    os.makedirs(output_dir, exist_ok=True)

    log.info(f"Opening video {input_file} with torchcodec (device={device})")

    try:
        decoder = VideoDecoder(input_file, device=device)
    except Exception as e:
        log.warning(
            f"Failed to open video with device={device}: {e}. Retrying with cpu..."
        )
        try:
            decoder = VideoDecoder(input_file, device="cpu")
        except Exception as e2:
            log.error(f"Cannot open video {input_file}: {e2}")
            return

    fps = decoder.metadata.average_fps
    if fps <= 0:
        fps = 25.0

    total_frames = len(decoder)
    if total_frames <= 0:
        log.error("Video has 0 frames or length could not be determined.")
        return

    log.info(f"Video FPS: {fps:.2f}, Frames: {total_frames}")

    buffer_frames = int(args.buffer_sec * fps)
    post_roll_frames = int(args.post_roll_sec * fps)

    candidate_events = []
    current_start = None
    last_detected = None
    current_event_classes = set()
    current_max_conf = 0.0
    current_max_area = 0.0
    current_max_count = 0
    current_best_frame_idx = None
    current_best_boxes = []
    current_best_frame_crops = []

    frames_processed = 0

    log.info(
        f"Processing every {args.frame_skip} frames. Downscale w={args.downscale}, Batch size={args.batch_size}"
    )

    # State for motion detection
    prev_gray = None
    last_logged_percent = 0
    proc_start_time = time.time()

    # Batch collection
    batch_tensors = []
    batch_indices = []

    def process_batch():
        nonlocal prev_gray, current_start, last_detected, current_event_classes, current_max_conf, current_max_area, current_max_count
        nonlocal current_best_frame_idx, current_best_boxes, current_best_frame_crops, frames_processed, last_logged_percent

        if not batch_tensors:
            return

        # Stack into (B, 3, H, W)
        t_batch = torch.stack(batch_tensors)
        B, C, H, W = t_batch.shape

        # 1. Motion Mask Generation
        gray_batch = rgb_to_grayscale(t_batch)  # (B, H, W)

        # Blur the gray_batch specifically to neutralize high-frequency snow/noise
        blurred_gray = TF.gaussian_blur(
            gray_batch.unsqueeze(1), kernel_size=[5, 5], sigma=[1.5, 1.5]
        ).squeeze(1)

        # Create a shifted previous tensor to compute diffs
        shifted_prev = torch.empty_like(blurred_gray)
        if prev_gray is not None:
            shifted_prev[0] = prev_gray
        else:
            shifted_prev[0] = blurred_gray[0]  # No motion for first frame

        if B > 1:
            shifted_prev[1:] = blurred_gray[:-1]

        # Save last frame of batch for next iteration
        prev_gray = blurred_gray[-1].clone()

        # Diff and threshold
        diff = torch.abs(blurred_gray - shifted_prev)
        motion_masks = diff > args.motion_diff  # True for moving pixels

        # 2. YOLO Inference + Motion Filtering
        detected_batch = model.detect_batch_with_motion(t_batch, motion_masks)

        # 3. Process results sequentially
        for i, res in enumerate(detected_batch):
            idx = batch_indices[i]
            frames_processed += 1

            detected_classes = res["classes"]
            if res["classes"]:
                current_event_classes.update(res["classes"])
                # We update the "best frame" if we see more objects, or the same number with higher confidence
                if (res["count"] > current_max_count) or (
                    res["count"] == current_max_count
                    and res["max_conf"] > current_max_conf
                ):
                    current_max_conf = res["max_conf"]
                    current_max_count = res["count"]
                    current_best_frame_idx = idx
                    current_best_boxes = res["valid_boxes"]
                    # Store crops for ReID to avoid re-decoding later
                    current_best_frame_crops = []
                    for b in res["valid_boxes"]:
                        x1, y1, x2, y2 = b["box"]
                        crop_t = t_batch[i, :, y1:y2, x1:x2]
                        # Cache as uint8 in main memory
                        crop_u8 = (crop_t * 255.0).clamp(0, 255).to(torch.uint8).cpu()
                        current_best_frame_crops.append(crop_u8)

                current_max_area = max(current_max_area, res["max_area"])
                if current_start is None:
                    current_start = max(0, idx - buffer_frames)
                last_detected = idx

            if current_start is not None and last_detected is not None:
                if (idx - last_detected) > post_roll_frames:
                    event_end = min(total_frames, idx)
                    candidate_events.append(
                        (
                            current_start,
                            event_end,
                            current_event_classes.copy(),
                            current_max_conf,
                            current_max_area,
                            current_max_count,
                            current_best_frame_idx,
                            current_best_boxes.copy(),
                            current_best_frame_crops,
                        )
                    )
                    classes_str = ", ".join(current_event_classes)
                    log.info(
                        f"Event found: frames {current_start}-{event_end} | Tracking: [{classes_str}]"
                    )
                    current_start = None
                    last_detected = None
                    current_event_classes.clear()
                    current_max_conf = 0.0
                    current_max_area = 0.0
                    current_max_count = 0
                    current_best_frame_idx = None
                    current_best_boxes = []
                    current_best_frame_crops = []

        # Log progress percentage
        last_idx = batch_indices[-1] if batch_indices else 0
        percent_done = int((last_idx / total_frames) * 100)
        if percent_done >= last_logged_percent + 10:
            log.info(f"Progress: {percent_done}% (Frame {last_idx}/{total_frames})")
            last_logged_percent = (percent_done // 10) * 10

        # Clear batch
        batch_tensors.clear()
        batch_indices.clear()

    # Determine frame indices to process
    active_intervals = None
    if args.motion_logs:
        cam_name, base_ts = parse_video_metadata(input_file)
        if base_ts:
            duration_sec = total_frames / fps
            inferred_list = (
                args.inferred_cameras.split(",") if args.inferred_cameras else []
            )
            raw_intervals = load_motion_intervals(
                args.motion_logs,
                cam_name,
                base_ts,
                duration_sec,
                inferred_list,
                timeout_sec=args.motion_log_timeout,
            )
            if raw_intervals is not None:
                log.info(
                    f"External motion logs found {len(raw_intervals)} intervals for {cam_name}"
                )
                # Map to frame indices + add local buffers
                active_intervals = []
                for s_off, e_off in raw_intervals:
                    start_f = max(0, int((s_off - args.buffer_sec) * fps))
                    end_f = min(total_frames, int((e_off + args.post_roll_sec) * fps))
                    active_intervals.append((start_f, end_f))

    # Pre-calculate shape targets
    probe_frame = decoder[0].data if total_frames > 0 else None
    if probe_frame is not None:
        _, h, w = probe_frame.shape
        new_w = max(32, round(args.downscale / 32) * 32)
        new_h = max(32, round(h * (new_w / w) / 32) * 32)
    else:
        new_h, new_w = args.downscale, args.downscale

    def frame_generator():
        if active_intervals:
            for start_f, end_f in active_intervals:
                for f_idx in range(start_f, end_f, args.frame_skip):
                    yield f_idx
        else:
            for f_idx in range(0, total_frames, args.frame_skip):
                yield f_idx

    raw_total_to_decode = len(list(frame_generator()))
    log.info(f"Filtered scan: Analyzing {raw_total_to_decode} frames (Skipping {total_frames - raw_total_to_decode} frames)")
    
    last_loop_idx = -9999
    gen_obj = frame_generator()
    idx = next(gen_obj, None)

    while idx is not None or (current_start is not None and last_detected is not None):
        # 1. Determine work_idx (the frame to process)
        if idx is not None:
            if last_loop_idx == -9999 or idx <= last_loop_idx + args.frame_skip:
                work_idx = idx
                idx = next(gen_obj, None)
            elif args.continue_until_silence and current_start is not None and last_detected is not None and (last_loop_idx - last_detected) <= post_roll_frames:
                # Gap in logs encountered, but we are in an event. Keep following it with YOLO!
                work_idx = last_loop_idx + args.frame_skip
            else:
                # Log-driven jump!
                work_idx = idx
                idx = next(gen_obj, None)
        else:
            # Logs ended, but we check if we should continue for the "tail" of an active event
            if args.continue_until_silence and current_start is not None and last_detected is not None and (last_loop_idx - last_detected) <= post_roll_frames:
                work_idx = last_loop_idx + args.frame_skip
            else:
                work_idx = None

        if work_idx is None or work_idx >= total_frames:
            break

        # If we "filled the gap" manually, advance the real generator to avoid double-processing
        while idx is not None and idx <= work_idx:
            idx = next(gen_obj, None)

        # 2. Segment Jump Handling
        if work_idx > last_loop_idx + args.frame_skip:
            # Flush batch and close event if jumping across non-continuous segments
            process_batch()
            if current_start is not None and last_detected is not None:
                event_end = min(total_frames, last_detected + post_roll_frames)
                candidate_events.append((current_start, event_end, current_event_classes.copy(),
                                       current_max_conf, current_max_area, current_max_count,
                                       current_best_frame_idx, current_best_boxes.copy(),
                                       current_best_frame_crops))
                current_start, last_detected = None, None
                current_event_classes.clear()
                current_max_conf, current_max_area, current_max_count = 0.0, 0.0, 0
                current_best_frame_idx, current_best_boxes, current_best_frame_crops = None, [], []
            prev_gray = None

        last_loop_idx = work_idx
        try:
            tensor = decoder[work_idx].data
        except:
            break

        # Downscale and norm
        tensor_resized = TF.resize(tensor, [new_h, new_w], antialias=True)
        tensor_fp16 = tensor_resized.to(device).half() / 255.0

        batch_tensors.append(tensor_fp16)
        batch_indices.append(idx)

        if len(batch_tensors) == args.batch_size:
            process_batch()

    # Process remaining
    process_batch()

    # Close open event
    if current_start is not None and last_detected is not None:
        event_end = min(total_frames, last_detected + post_roll_frames)
        candidate_events.append(
            (
                current_start,
                event_end,
                current_event_classes.copy(),
                current_max_conf,
                current_max_area,
                current_max_count,
                current_best_frame_idx,
                current_best_boxes.copy(),
                current_best_frame_crops,
            )
        )
        classes_str = ", ".join(current_event_classes)
        log.info(
            f"Event found: frames {current_start}-{event_end} | Tracking: [{classes_str}]"
        )

    log.info(f"Processing logic finished in {time.time() - proc_start_time:.2f}s")

    # Merge overlapping
    merged_events = []
    if candidate_events:
        candidate_events.sort(key=lambda x: x[0])
        (
            curr_start,
            curr_end,
            curr_classes,
            curr_max_conf,
            curr_max_area,
            curr_max_count,
            curr_best_idx,
            curr_best_boxes,
            curr_best_crops,
        ) = candidate_events[0]
        for (
            start,
            end,
            classes,
            m_conf,
            m_area,
            m_count,
            b_idx,
            b_boxes,
            b_crops,
        ) in candidate_events[1:]:
            if start <= curr_end:
                curr_end = max(curr_end, end)
                curr_classes.update(classes)
                if (m_count > curr_max_count) or (
                    m_count == curr_max_count and m_conf > curr_max_conf
                ):
                    curr_max_conf, curr_max_count, curr_best_idx, curr_best_boxes, curr_best_crops = (
                        m_conf,
                        m_count,
                        b_idx,
                        b_boxes,
                        b_crops,
                    )
                curr_max_area = max(curr_max_area, m_area)
            else:
                merged_events.append(
                    (
                        curr_start,
                        curr_end,
                        curr_classes,
                        curr_max_conf,
                        curr_max_area,
                        curr_max_count,
                        curr_best_idx,
                        curr_best_boxes,
                        curr_best_crops,
                    )
                )
                (
                    curr_start,
                    curr_end,
                    curr_classes,
                    curr_max_conf,
                    curr_max_area,
                    curr_max_count,
                    curr_best_idx,
                    curr_best_boxes,
                    curr_best_crops,
                ) = (start, end, classes, m_conf, m_area, m_count, b_idx, b_boxes, b_crops)
        merged_events.append(
            (
                curr_start,
                curr_end,
                curr_classes,
                curr_max_conf,
                curr_max_area,
                curr_max_count,
                curr_best_idx,
                curr_best_boxes,
                curr_best_crops,
            )
        )

    stats = {
        "input_file": input_file,
        "input_size": os.path.getsize(input_file),
        "output_size": 0,
        "input_frames": total_frames,
        "output_frames": 0,
        "processing_time": time.time() - proc_start_time,
        "segments": 0,
        "success": True,
    }

    if not merged_events:
        log.info("No relevant objects found. Exiting.")
        if args.delete:
            log.info(f"Deleting original video {input_file} (--delete enabled)")
            try:
                os.remove(input_file)
            except Exception as e:
                log.error(f"Failed to delete {input_file}: {e}")
        return stats

    # ReID Logic
    reid_results = []  # List of tuples [(ids_str, is_new_str)]
    if args.reid and db and reid_mgr:
        cam_name, base_ts = parse_video_metadata(input_file)
        for ev in merged_events:
            best_idx, boxes, best_crops = ev[6], ev[7], ev[8]
            if best_idx is not None and boxes and best_crops:
                try:
                    event_obj_ids = []
                    event_is_new = []
                    for i, b_info in enumerate(boxes):
                        crop = best_crops[i]
                        embedding = reid_mgr.get_embedding(crop)
                        ts = (
                            (base_ts + timedelta(seconds=best_idx / fps))
                            if base_ts
                            else datetime.now(timezone.utc)
                        )

                        obj_id, sim = db.find_match(
                            embedding, threshold=args.reid_threshold
                        )
                        if obj_id:
                            db.update_object(obj_id, embedding, ts, input_file)
                            log.info(f"Matched object ID {obj_id} (sim={sim:.2f})")
                            event_obj_ids.append(str(obj_id))
                            event_is_new.append("0")
                        else:
                            obj_id = db.add_object(
                                b_info["class"], embedding, ts, input_file
                            )
                            log.info(f"New object identified, assigned ID {obj_id}")
                            event_obj_ids.append(str(obj_id))
                            event_is_new.append("1")
                    reid_results.append(
                        ("|".join(event_obj_ids), "|".join(event_is_new))
                    )
                except Exception as e:
                    log.error(f"ReID failed: {e}")
                    reid_results.append((None, None))
            else:
                reid_results.append((None, None))
    else:
        reid_results = [(None, None)] * len(merged_events)

    out_name = os.path.basename(input_file).rsplit(".", 1)[0] + "_compact.mkv"
    out_path = os.path.join(output_dir, out_name)

    extract_with_ffmpeg(
        [(s, e) for s, e, c, mcf, ma, mct, bidx, bboxes, bcrops in merged_events],
        input_file,
        out_path,
        fps,
    )

    # Log to CSV if requested
    if args.stats_file:
        cam_name, base_ts = parse_video_metadata(input_file)
        file_exists = os.path.exists(args.stats_file)
        try:
            with open(args.stats_file, mode="a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(
                        [
                            "timestamp",
                            "duration",
                            "source_video_file",
                            "cam_name",
                            "object_list",
                            "max_conf",
                            "max_area",
                            "obj_count",
                            "start_frame",
                            "end_frame",
                            "object_id",
                            "is_new_object",
                        ]
                    )

                for idx, (
                    ev_start,
                    ev_end,
                    ev_classes,
                    ev_conf,
                    ev_area,
                    ev_count,
                    bidx,
                    bboxes,
                    bcrops,
                ) in enumerate(merged_events):
                    dur_sec = (ev_end - ev_start) / fps
                    if base_ts:
                        event_ts = base_ts + timedelta(seconds=(ev_start / fps))
                        ts_str = event_ts.strftime("%Y-%m-%d %H:%M:%S") + "Z"
                    else:
                        ts_str = f"offset_{ev_start/fps:.1f}s"

                    obj_list = "|".join(sorted(list(ev_classes)))
                    obj_ids_str, is_new_str = reid_results[idx]
                    writer.writerow(
                        [
                            ts_str,
                            f"{dur_sec:.2f}",
                            os.path.basename(input_file),
                            cam_name,
                            obj_list,
                            f"{ev_conf:.3f}",
                            f"{ev_area:.4f}",
                            ev_count,
                            ev_start,
                            ev_end,
                            obj_ids_str,
                            is_new_str,
                        ]
                    )
            log.info(f"Logged {len(merged_events)} events to {args.stats_file}")
        except Exception as e:
            log.error(f"Failed to write to stats file: {e}")

    # Log to JSONL if requested
    if args.jsonl_file:
        cam_name, base_ts = parse_video_metadata(input_file)
        try:
            with open(args.jsonl_file, mode="a") as f:
                for idx, (
                    ev_start,
                    ev_end,
                    ev_classes,
                    ev_conf,
                    ev_area,
                    ev_count,
                    bidx,
                    bboxes,
                    bcrops,
                ) in enumerate(merged_events):
                    dur_sec = (ev_end - ev_start) / fps
                    if base_ts:
                        event_ts = base_ts + timedelta(seconds=(ev_start / fps))
                        ts_iso = event_ts.isoformat()
                    else:
                        ts_iso = None

                    # Structured ReID data
                    detections = []
                    obj_ids_str, is_new_str = reid_results[idx]
                    if obj_ids_str:
                        ids = obj_ids_str.split("|")
                        news = is_new_str.split("|")
                        for i in range(len(ids)):
                            # Attempt to match with class if possible (bboxes has the class)
                            cls = (
                                bboxes[i]["class"]
                                if bboxes and i < len(bboxes)
                                else "unknown"
                            )
                            detections.append(
                                {
                                    "object_id": (
                                        int(ids[i]) if ids[i] != "None" else None
                                    ),
                                    "is_new": news[i] == "1",
                                    "class": cls,
                                }
                            )

                    entry = {
                        "timestamp": ts_iso,
                        "offset_sec": round(ev_start / fps, 2),
                        "duration_sec": round(dur_sec, 2),
                        "source_video": os.path.basename(input_file),
                        "cam_name": cam_name,
                        "summary": {
                            "classes": sorted(list(ev_classes)),
                            "max_conf": round(ev_conf, 3),
                            "max_area": round(ev_area, 4),
                            "obj_count": ev_count,
                        },
                        "frames": {"start": ev_start, "end": ev_end, "best_idx": bidx},
                        "detections": detections,
                    }
                    f.write(json.dumps(entry) + "\n")
            log.info(f"Logged {len(merged_events)} events to {args.jsonl_file}")
        except Exception as e:
            log.error(f"Failed to write to JSONL file: {e}")

    # Stats
    total_time = time.time() - proc_start_time
    total_frames_extracted = sum(
        [end - start for start, end, c, mcf, ma, mct, bidx, bboxes, bcrops in merged_events]
    )
    effective_fps = total_frames / total_time if total_time > 0 else 0
    input_size = stats["input_size"]
    output_size = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    compression_rate = (1.0 - (output_size / input_size)) * 100 if input_size > 0 else 0

    stats.update(
        {
            "output_size": output_size,
            "output_frames": total_frames_extracted,
            "processing_time": total_time,
            "segments": len(merged_events),
        }
    )

    log.info("-" * 40)
    log.info("Processing Summary:")
    log.info(f"  Total processing time: {total_time:.2f}s")
    log.info(f"  Effective processing FPS: {effective_fps:.2f}")
    log.info(f"  Frames analyzed by DNN: {frames_processed}")
    log.info(
        f"  Total video length processed: {total_frames} frames ({(total_frames/fps)/60:.2f} mins)"
    )
    log.info(f"  Segments detected: {len(merged_events)}")
    log.info(
        f"  Segments total length: {total_frames_extracted} frames ({(total_frames_extracted/fps):.2f} sec)"
    )

    if os.path.exists(out_path):
        size_mb = output_size / (1024 * 1024)
        log.info(f"  Final output saved to {out_path} ({size_mb:.2f} MB)")
        log.info(f"  Compression rate: {compression_rate:.2f}%")
        try:
            stat = os.stat(input_file)
            os.utime(out_path, (stat.st_atime, stat.st_mtime))
        except:
            pass

    log.info("-" * 40)
    if args.delete and os.path.exists(out_path):
        log.info(f"Deleting original video {input_file} (--delete enabled)")
        try:
            os.remove(input_file)
            # Also delete corresponding motion log if it exists in the log directory
            if args.motion_logs:
                v_base = os.path.splitext(os.path.basename(input_file))[0]
                possible_log = os.path.join(args.motion_logs, f"{v_base}.jsonl")
                if os.path.exists(possible_log):
                    log.info(f"Deleting corresponding motion log {possible_log}")
                    os.remove(possible_log)
        except Exception as e:
            log.warning(f"Failed to delete original files: {e}")

    return stats


def main():
    args = parse_args()
    if args.stats_file:
        args.stats_file = os.path.abspath(args.stats_file)
    if args.jsonl_file:
        args.jsonl_file = os.path.abspath(args.jsonl_file)
    if args.reid_db:
        args.reid_db = os.path.abspath(args.reid_db)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        log.warning("CUDA not available. Processing will be very slow.")

    input_path = os.path.abspath(args.input)
    files_to_process = []
    if os.path.isdir(input_path):
        import glob

        for ext in ("*.mkv", "*.mp4", "*.avi", "*.mov"):
            files_to_process.extend(glob.glob(os.path.join(input_path, ext)))
        files_to_process = list(set(files_to_process))
    else:
        files_to_process.append(input_path)

    now = time.time()
    valid_files = []
    for f in files_to_process:
        if not os.path.isfile(f) or f.endswith("_compact.mkv"):
            continue
        mtime = os.path.getmtime(f)
        if (
            args.older_than_days > 0
            and (now - mtime) / (24 * 3600) < args.older_than_days
        ):
            continue
        valid_files.append((mtime, f))
    valid_files.sort(key=lambda x: x[0])
    if args.max_files > 0:
        valid_files = valid_files[: args.max_files]
    if not valid_files:
        log.info("No valid video files found.")
        return

    if args.dry_run:
        log.info(f"--- Dry Run: Found {len(valid_files)} files ---")
        for idx, (mtime, f) in enumerate(valid_files):
            age = (now - mtime) / (24 * 3600)
            log.info(
                f"  [{idx+1}] {os.path.basename(f)} | Age: {age:.2f} days | Read: {'OK' if os.access(f, os.R_OK) else 'FAIL'}"
            )
        return

    all_stats = []
    interrupted = False

    # Warm up CUDA context early. This is CRITICAL for fast torchcodec opening on network mounts.
    # Without an existing context, torchcodec indexing can be 10-20x slower.
    dummy = torch.zeros(1, device=device)

    # Initialize models early as in _gpu.py
    model = ModelWrapper(
        args.model,
        args.model_type,
        args.conf,
        args.min_area_ratio,
        device,
        use_tensorrt=args.tensorrt,
        batch_size=args.batch_size,
    )

    reid_mgr = None
    if args.reid:
        log.info("Cross-Video ReID enabled. Initializing components...")
        reid_mgr = ReIDManager(device)

    db = SQLiteStorage(args.reid_db) if args.reid else None

    try:
        for idx, (mt, f) in enumerate(valid_files):
            log.info(
                f"--- Processing file {idx+1}/{len(valid_files)}: {os.path.basename(f)} ---"
            )

            st = process_video(f, args.output_dir, args, model, device, reid_mgr, db)
            if st:
                all_stats.append(st)
    except KeyboardInterrupt:
        log.warning("\nInterrupted.")
        interrupted = True

    if all_stats:
        total_in = sum(s["input_size"] for s in all_stats)
        total_out = sum(s["output_size"] for s in all_stats)
        total_f_in = sum(s["input_frames"] for s in all_stats)
        total_f_out = sum(s["output_frames"] for s in all_stats)
        total_time_p = sum(s["processing_time"] for s in all_stats)

        avg_comp = (1.0 - (total_out / total_in)) * 100 if total_in > 0 else 0
        log.info("=" * 50)
        log.info("GLOBAL BATCH SUMMARY" + (" (INTERRUPTED)" if interrupted else ""))
        log.info(f"  Input path: {args.input}")
        log.info(f"  Files processed: {len(all_stats)}")
        log.info(f"  Total input size: {total_in / (1024**3):.2f} GB")
        log.info(f"  Total output size: {total_out / (1024**3):.2f} GB")
        log.info(f"  Total saved size: {(total_in - total_out) / (1024**3):.2f} GB")
        log.info(f"  Overall compression rate: {avg_comp:.2f}%")
        log.info(f"  Total processing time: {total_time_p / 60:.2f} mins")
        log.info(f"  Global effective FPS: {total_f_in / total_time_p:.2f}")
        log.info(f"  Total events detected: {sum(s['segments'] for s in all_stats)}")
        log.info(
            f"  Saved duration: {(total_f_in - total_f_out) / 25 / 3600:.2f} hours"
        )
        log.info("=" * 50)


if __name__ == "__main__":
    main()
