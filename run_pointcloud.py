"""Convert depth maps from run_depth.py into a coloured 3D point cloud (.ply).

Back-projection math: pixel (u, v) with depth d maps to
    X = (u - cx) * d / fx,  Y = (v - cy) * d / fy,  Z = d

Usage: python run_pointcloud.py --depth-dir outputs/depth/depth_maps --video data/sample.mp4
"""

import argparse
import os

import cv2
import numpy as np
import open3d as o3d
from tqdm import tqdm


def depth_to_pointcloud(depth_map, color_image, fx, fy, cx, cy, stride=2):
    h, w = depth_map.shape
    u = np.arange(0, w, stride)
    v = np.arange(0, h, stride)
    u, v = np.meshgrid(u, v)

    d = depth_map[v, u].astype(np.float64)
    rgb = color_image[v, u].astype(np.float64) / 255.0

    valid = d > 0
    u, v, d, rgb = u[valid], v[valid], d[valid], rgb[valid]

    # back-project to 3D
    x = (u.astype(np.float64) - cx) * d / fx
    y = (v.astype(np.float64) - cy) * d / fy
    z = d

    return np.stack([x, y, z], axis=-1), rgb


def estimate_intrinsics(width, height):
    """Heuristic: focal length = image width, principal point at centre."""
    fx = fy = float(width)
    cx, cy = width / 2.0, height / 2.0
    return fx, fy, cx, cy


def build_combined_cloud(depth_dir, video_path, frame_indices=None, stride=2):
    depth_files = sorted(f for f in os.listdir(depth_dir) if f.endswith(".npy"))
    if not depth_files:
        raise FileNotFoundError(f"No .npy files found in {depth_dir}")

    if frame_indices is None:
        frame_indices = list(range(0, len(depth_files), 10))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fx, fy, cx, cy = estimate_intrinsics(width, height)

    all_points, all_colors = [], []

    for idx in tqdm(frame_indices, desc="Building point cloud"):
        if idx >= len(depth_files):
            break

        depth_map = np.load(os.path.join(depth_dir, depth_files[idx]))

        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame_bgr = cap.read()
        if not ret:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        points, colors = depth_to_pointcloud(depth_map, frame_rgb, fx, fy, cx, cy, stride=stride)
        all_points.append(points)
        all_colors.append(colors)

    cap.release()

    all_points = np.concatenate(all_points, axis=0)
    all_colors = np.concatenate(all_colors, axis=0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    pcd.colors = o3d.utility.Vector3dVector(all_colors)

    print(f"Total points: {len(all_points):,}")
    return pcd


def main():
    parser = argparse.ArgumentParser(description="Depth maps to 3D point cloud")
    parser.add_argument("--depth-dir", default="outputs/depth/depth_maps")
    parser.add_argument("--video", required=True, help="Original video (for RGB colours)")
    parser.add_argument("--output", default="outputs/pointcloud")
    parser.add_argument("--stride", type=int, default=2, help="Pixel subsampling stride")
    parser.add_argument("--every-n", type=int, default=10, help="Use every N-th frame")
    parser.add_argument("--visualize", action="store_true", help="Open 3D viewer")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    depth_files = sorted(f for f in os.listdir(args.depth_dir) if f.endswith(".npy"))
    frame_indices = list(range(0, len(depth_files), args.every_n))

    pcd = build_combined_cloud(args.depth_dir, args.video, frame_indices=frame_indices, stride=args.stride)

    ply_path = os.path.join(args.output, "scene.ply")
    o3d.io.write_point_cloud(ply_path, pcd)
    print(f"Saved to {ply_path}")

    if args.visualize:
        o3d.visualization.draw_geometries([pcd], window_name="Point Cloud", width=1280, height=720)


if __name__ == "__main__":
    main()
