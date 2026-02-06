"""Export Depth Anything V2 to ONNX and benchmark against PyTorch inference.

Usage: python run_benchmark.py --input data/sample.mp4 --model-size small
"""

import argparse
import os
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, pipeline as hf_pipeline
from tqdm import tqdm


MODEL_IDS = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Large-hf",
}

INPUT_SIZE = 518  # default for Depth Anything V2

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def export_to_onnx(model_size, output_path):
    model_id = MODEL_IDS[model_size]
    print(f"Loading {model_id} for ONNX export...")

    processor = AutoImageProcessor.from_pretrained(model_id, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model.eval()

    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)

    print(f"Exporting to {output_path}...")
    torch.onnx.export(
        model, dummy, output_path,
        input_names=["pixel_values"],
        output_names=["predicted_depth"],
        dynamic_axes={
            "pixel_values": {0: "batch_size"},
            "predicted_depth": {0: "batch_size"},
        },
        opset_version=18,
    )

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Exported: {size_mb:.1f} MB")
    return output_path, processor


def extract_frames(video_path, num_frames):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total - 1, num_frames, dtype=int)

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def benchmark_pytorch(video_path, model_size, num_frames=50):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = hf_pipeline("depth-estimation", model=MODEL_IDS[model_size], device=device)

    frames = extract_frames(video_path, num_frames)
    pil_frames = [Image.fromarray(f) for f in frames]

    for img in pil_frames[:3]:  # warmup
        pipe(img)

    times = []
    for img in tqdm(pil_frames, desc="PyTorch"):
        t0 = time.perf_counter()
        pipe(img)
        times.append(time.perf_counter() - t0)

    return _summarise("PyTorch", device, times)


def benchmark_onnx(video_path, onnx_path, num_frames=50):
    available = ort.get_available_providers()
    providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in available]
    session = ort.InferenceSession(os.path.abspath(onnx_path), providers=providers)
    active_provider = session.get_providers()[0]

    frames = extract_frames(video_path, num_frames)

    # Manual preprocessing — resize, normalise, HWC→NCHW
    inputs_list = []
    for frame in frames:
        img = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE)).astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        inputs_list.append(np.transpose(img, (2, 0, 1))[np.newaxis, ...])

    for inp in inputs_list[:3]:  # warmup
        session.run(None, {"pixel_values": inp})

    times = []
    for inp in tqdm(inputs_list, desc="ONNX"):
        t0 = time.perf_counter()
        session.run(None, {"pixel_values": inp})
        times.append(time.perf_counter() - t0)

    return _summarise("ONNX Runtime", active_provider, times)


def _summarise(backend, device, times):
    return {
        "backend": backend,
        "device": device,
        "avg_ms": np.mean(times) * 1000,
        "median_ms": np.median(times) * 1000,
        "std_ms": np.std(times) * 1000,
        "fps": 1.0 / np.mean(times),
    }


def print_comparison(pt, onnx, onnx_size_mb):
    speedup = pt["avg_ms"] / onnx["avg_ms"]

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(f"{'Metric':<25} {'PyTorch':>15} {'ONNX':>15}")
    print("-" * 60)
    print(f"{'Avg latency (ms)':<25} {pt['avg_ms']:>14.1f} {onnx['avg_ms']:>14.1f}")
    print(f"{'Median latency (ms)':<25} {pt['median_ms']:>14.1f} {onnx['median_ms']:>14.1f}")
    print(f"{'Std dev (ms)':<25} {pt['std_ms']:>14.1f} {onnx['std_ms']:>14.1f}")
    print(f"{'Throughput (FPS)':<25} {pt['fps']:>14.1f} {onnx['fps']:>14.1f}")
    print("-" * 60)
    print(f"{'ONNX model size':<25} {'':>15} {onnx_size_mb:>13.1f}M")
    print(f"{'Speedup (ONNX/PyTorch)':<25} {'':>15} {speedup:>13.2f}x")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX depth estimation")
    parser.add_argument("--input", required=True, help="Path to input video")
    parser.add_argument("--model-size", choices=["small", "base", "large"], default="small")
    parser.add_argument("--num-frames", type=int, default=50)
    parser.add_argument("--output", default="outputs/benchmark")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    onnx_path = os.path.join(args.output, f"depth_anything_{args.model_size}.onnx")
    onnx_path, processor = export_to_onnx(args.model_size, onnx_path)
    onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    pt_stats = benchmark_pytorch(args.input, args.model_size, args.num_frames)
    onnx_stats = benchmark_onnx(args.input, onnx_path, args.num_frames)

    print_comparison(pt_stats, onnx_stats, onnx_size_mb)

    results = {"pytorch": pt_stats, "onnx": onnx_stats, "onnx_size_mb": onnx_size_mb}
    np.save(os.path.join(args.output, "benchmark_results.npy"), results)


if __name__ == "__main__":
    main()
