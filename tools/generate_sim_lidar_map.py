#!/usr/bin/env python3
"""Generate a reproducible PCD and Scan Context keyframe database from MuJoCo.

This is a simulation fallback for machines without a recorded Livox bag. It
uses MuJoCo ray intersections against static scene geometry. The output is in
the same metre-based map frame as the scene XML.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def write_pcd(path, points):
    points = np.asarray(points, dtype=np.float32).reshape((-1, 3))
    with open(path, "w", encoding="ascii") as f:
        f.write("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n")
        f.write("FIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n")
        f.write(f"WIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(points)}\nDATA ascii\n")
        for p in points:
            f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} 1.0\n")


def scan_pose(mujoco, model, data, pose, height, rays, max_range):
    x, y, yaw = pose
    origin = np.array([x, y, height], dtype=np.float64)
    # Sample synthetic elevations for this low course, not a calibrated MID-360.
    a, e = np.meshgrid(yaw + np.arange(rays) * (2 * math.pi / rays),
                       np.deg2rad([-34., -26., -20., -16., -13., -10., -8., -6., -4., -3., -2., 0.]))
    directions = np.stack((np.cos(e) * np.cos(a), np.cos(e) * np.sin(a),
                           np.sin(e)), axis=-1).reshape(-1, 3)
    ids = np.empty(len(directions), dtype=np.int32)
    distances = np.empty(len(directions), dtype=np.float64)
    # Course plane and visual geometry. Ignore duplicate collision hulls and robot.
    groups = np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8)
    mujoco.mj_multiRay(model, data, origin, directions.ravel(), groups, 1, -1,
                       ids, distances, len(ids), max_range)
    valid = (ids >= 0) & (distances > 0) & (distances <= max_range)
    return (origin + distances[valid, None] * directions[valid]).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, help="MuJoCo scene XML")
    parser.add_argument("--output", required=True, help="global PCD path")
    parser.add_argument("--database", required=True, help="relocalization database directory")
    parser.add_argument("--step", type=float, default=1.0)
    parser.add_argument("--rays", type=int, default=720)
    parser.add_argument("--height", type=float, default=0.55)
    parser.add_argument("--max-range", type=float, default=20.0)
    args = parser.parse_args()
    try:
        import mujoco
    except ImportError as exc:
        raise SystemExit("MuJoCo Python package is required. Install mujoco in the simulation environment.") from exc
    model = mujoco.MjModel.from_xml_path(str(Path(args.scene).resolve()))
    data = mujoco.MjData(model)
    if not (args.step > 0 and args.height > 0 and args.max_range > 0 and args.rays > 0):
        parser.error("step, height, max-range and rays must be positive")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    model.geom_group[model.geom_bodyid != 0] = 5
    mujoco.mj_forward(model, data)
    poses = []
    for x in np.arange(-1.5, 11.5, args.step):
        for y in np.arange(-4.5, 1.5, args.step):
            poses.append((float(x), float(y), 0.0))
    database = Path(args.database)
    (database / "pcd").mkdir(parents=True, exist_ok=True)
    all_points, pose_lines = [], []
    for index, pose in enumerate(poses):
        cloud = scan_pose(mujoco, model, data, pose, args.height, args.rays, args.max_range)
        if len(cloud) < 20:
            continue
        local = cloud - np.array([pose[0], pose[1], args.height], dtype=np.float32)
        write_pcd(database / "pcd" / f"{len(pose_lines)}.pcd", local)
        all_points.append(cloud)
        pose_lines.append([pose[0], pose[1], args.height, math.cos(pose[2] / 2.0), 0.0, 0.0, math.sin(pose[2] / 2.0)])
    if not all_points:
        raise SystemExit("No static geometry was hit. Check scene path and MuJoCo ray API.")
    # Downsample the prior to avoid a large duplicate ground plane.
    prior = np.concatenate(all_points, axis=0)
    _, indices = np.unique(np.floor(prior / 0.05).astype(np.int32), axis=0, return_index=True)
    write_pcd(args.output, prior[indices])
    with open(database / "pose.json", "w", encoding="ascii") as f:
        for line in pose_lines:
            f.write(" ".join(f"{v:.8f}" for v in line) + "\n")
    with open(database / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"scene": str(Path(args.scene).resolve()), "frame": "map", "units": "m", "keyframes": len(pose_lines)}, f, indent=2)
    print(f"wrote {args.output} and {len(pose_lines)} keyframes to {database}")


if __name__ == "__main__":
    main()
