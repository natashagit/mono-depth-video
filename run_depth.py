"""Run Depth Anything V2 on a video. Saves per-frame depth maps (.npy)
and a side-by-side visualisation video.

Usage: python run_depth.py --input data/sample.mp4 --output outputs/depth
"""

import argparse
import os
import time

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import pipeline


MODEL_IDS = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Large-hf",
}


def load_model(model_size="small", device=None):
    model_id = MODEL_IDS[model_size]

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    print(f"Loading {model_id} on {device}...")
    return pipeline("depth-estimation", model=model_id, device=device)


def process_video(input_path, output_dir, pipe, max_frames=None):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if max_frames is not None:
        total_frames = min(total_frames, max_frames)

    print(f"Video: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")

    depth_dir = os.path.join(output_dir, "depth_maps")
    os.makedirs(depth_dir, exist_ok=True)

    out_path = os.path.join(output_dir, "video_depth.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_video = cv2.VideoWriter(out_path, fourcc, fps, (width * 2, height))

    frame_times = []

    for i in tqdm(range(total_frames), desc="Estimating depth"):
        ret, frame_bgr = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        t0 = time.perf_counter()
        result = pipe(pil_image)
        t1 = time.perf_counter()
        frame_times.append(t1 - t0)

        depth_map = np.array(result["depth"])
        depth_resized = cv2.resize(depth_map, (width, height))
        np.save(os.path.join(depth_dir, f"{i:05d}.npy"), depth_resized)

        depth_norm = cv2.normalize(depth_resized, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO)

        combined = np.hstack([frame_bgr, depth_color])
        out_video.write(combined)

    cap.release()
    out_video.release()

    stats = {
        "total_frames": len(frame_times),
        "avg_latency_ms": np.mean(frame_times) * 1000,
        "median_latency_ms": np.median(frame_times) * 1000,
        "avg_fps": 1.0 / np.mean(frame_times) if frame_times else 0,
    }

    print(f"\nResults saved to {output_dir}/")
    print(f"  Avg latency : {stats['avg_latency_ms']:.1f} ms/frame")
    print(f"  Avg FPS     : {stats['avg_fps']:.1f}")

    return stats


def main():
    parser = argparse.ArgumentParser(description="Monocular depth estimation on video")
    parser.add_argument("--input", required=True, help="Path to input video")
    parser.add_argument("--output", default="outputs/depth", help="Output directory")
    parser.add_argument("--model-size", choices=["small", "base", "large"], default="small")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit frames processed")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    pipe = load_model(model_size=args.model_size)
    stats = process_video(args.input, args.output, pipe, max_frames=args.max_frames)

    np.save(os.path.join(args.output, "stats.npy"), stats)


if __name__ == "__main__":
    main()
