# Monocular Depth Estimation and 3D Point Cloud Pipeline

Monocular depth estimation on video using [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), with 3D point cloud reconstruction and PyTorch vs ONNX benchmarking.

**Per-frame depth estimation (RGB | predicted depth):**

![Side-by-side RGB and depth estimation](assets/depth_sidebyside.gif)

**3D point cloud reconstructed from depth maps:**

![3D Point Cloud](assets/pointcloud.png)

## Benchmark (Depth Anything V2-Small)

| Metric | PyTorch | ONNX Runtime |
|--------|---------|--------------|
| Avg latency | 605.3 ms | 531.9 ms |
| Median latency | 591.5 ms | 495.1 ms |
| Throughput | 1.7 FPS | 1.9 FPS |
| Model size | — | 1.9 MB |
| Speedup | — | 1.14x |

Benchmarked on Apple M-series CPU, 50 frames.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

**Depth estimation** — runs per-frame inference, saves depth maps and a side-by-side video:
```bash
python run_depth.py --input data/sample.mp4 --output outputs/depth --model-size small
```

**Point cloud** — back-projects depth maps to 3D and saves a `.ply` file:
```bash
python run_pointcloud.py --depth-dir outputs/depth/depth_maps --video data/sample.mp4 --visualize
```

**Benchmark** — exports to ONNX and compares inference speed:
```bash
python run_benchmark.py --input data/sample.mp4 --model-size small
```

## How it works

1. **Depth estimation**: Depth Anything V2 predicts relative depth per frame. Outputs are saved as `.npy` arrays and visualised with an Inferno colourmap.

2. **3D reconstruction**: Each pixel `(u, v)` with depth `d` is back-projected using pinhole camera intrinsics: `X = (u - cx) * d / fx`. When intrinsics are unknown, focal length is estimated as image width (a standard heuristic). Selected frames are combined into a single coloured point cloud.

3. **ONNX benchmarking**: The model is exported to ONNX with opset 18. Preprocessing is done manually (resize, ImageNet normalisation, HWC→NCHW) to simulate a deployment-realistic pipeline without HuggingFace dependencies.

## References

- [Depth Anything V2](https://arxiv.org/abs/2406.09414) (Yang et al., 2024)
- [Open3D](http://www.open3d.org/)
- [ONNX Runtime](https://onnxruntime.ai/)
