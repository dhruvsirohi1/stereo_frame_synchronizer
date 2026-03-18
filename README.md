# Coding Challenge — Exercise G: Stereo Stream Simulation

## Overview

A multi-threaded C++17 pipeline that synchronizes two asynchronous camera streams, performs parallelized downsampling on matched pairs, and outputs results in strict chronological order.

```
CameraSource(left)  ──┐
                       ├──> FrameSynchronizer ──> ProcessingStage ──> Aggregator
CameraSource(right) ──┘
```

Each arrow is a `ThreadSafeQueue<T>`. Every component runs on its own thread(s).

---

## Architecture

| Component | Threads | Role |
|---|---|---|
| `CameraSource` (×2) | 1 each | Reads PNGs from disk in timestamp order, pushes `Frame`s |
| `FrameSynchronizer` | 1 | Matches left/right pairs within ±15 ms; evicts stale frames |
| `ProcessingStage` | N (default 4) | Downsamples each matched pair to `width/2 × height/2` in parallel |
| `Aggregator` | 1 | Reorders processed pairs by `sequence_id`; writes output PNGs |

### Downsampling
Custom 2×2 block-averaging (no `cv::resize`). Each image is split into horizontal strips processed concurrently via `std::async`. Left and right images of a pair are downsampled simultaneously.

### Synchronization policy
- Match tolerance: **15 ms**
- Stale eviction: frames discarded when they lag the newest opposing frame by **500 ms**
- Best-match selection when multiple candidates are within tolerance

### Chronological output
The synchronizer assigns a monotonic `sequence_id` to each match. The aggregator holds a `std::map` buffer and flushes pairs in `sequence_id` order.

---

## File naming

**Input:**
```
utc-1755048523093_width-942_height-489_camera-left.png
```

**Output:**
```
matched-1755048523093+1755048523101_camera-left_width-471_height-244.png
matched-1755048523093+1755048523101_camera-right_width-471_height-244.png
```

---

## Build & Run (Docker — recommended)

```bash
# Build
docker build -t stereo_pipeline .

# Run (mount your dataset and an output directory)
docker run --rm \
  -v /path/to/Dataset-Main:/data/input \
  -v /path/to/output:/data/output \
  stereo_pipeline /data/input /data/output

# Optional: override worker/strip counts
docker run --rm \
  -v /path/to/Dataset-Main:/data/input \
  -v /path/to/output:/data/output \
  stereo_pipeline /data/input /data/output 8 8
```

## Build & Run (local)

```bash
# Prerequisites: cmake >= 3.16, g++ with C++17, OpenCV
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

./build/stereo_pipeline /path/to/Dataset-Main /path/to/output
```

---

## Bonus A — ROS2 Stereo Publisher

Publishes downsampled stereo pairs on:
- `/stereo/left/image_raw`  (`sensor_msgs/msg/Image`)
- `/stereo/right/image_raw` (`sensor_msgs/msg/Image`)

```bash
# Inside a colcon workspace
cp -r bonus_a <ws>/src/stereo_publisher
colcon build --packages-select stereo_publisher

ros2 run stereo_publisher stereo_publisher_node \
  --ros-args -p input_dir:=/path/to/Dataset-Main \
             -p output_dir:=/path/to/output
```

Visualize in Foxglove Studio or RViz2 by subscribing to the topics above.

---

## Bonus B — Point Cloud Projector

Loads `Color3D_SGBM_example.pcd` and `calibration.txt`, projects 3D color points onto a 2D image plane (pinhole model), and publishes:
- `/projected/image_color` (`sensor_msgs/msg/Image`)
- `/projected/camera_info` (`sensor_msgs/msg/CameraInfo`)

```bash
cp -r bonus_b <ws>/src/pointcloud_projector
colcon build --packages-select pointcloud_projector

ros2 run pointcloud_projector pointcloud_projector_node \
  --ros-args -p pcd_file:=/path/to/Color3D_SGBM_example.pcd \
             -p calib_file:=/path/to/calibration.txt
```

Projection model: `u = fx·X/Z + cx`,  `v = fy·Y/Z + cy`
Occlusion resolved by depth buffer (nearest point wins per pixel).

---

## Dependencies

| Library | Purpose |
|---|---|
| OpenCV | PNG read (`imread`) / write (`imwrite`) |
| C++17 stdlib | Threading, atomics, futures, filesystem |
| ROS2 Humble (Bonus A/B) | Node, publishers, `sensor_msgs` |
| PCL (Bonus B) | `.pcd` file loading |
