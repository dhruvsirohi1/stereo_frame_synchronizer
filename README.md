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
| `ProcessingStage` | 1 dispatcher + N strip workers | Downsamples each matched pair to `width/2 × height/2` |
| `Aggregator` | 1 | Writes processed pairs to disk in arrival (chronological) order |

### Downsampling

Custom 2×2 block-averaging (no `cv::resize`). Each pair is split into N horizontal strips processed in parallel by a persistent thread pool. SIMD path selected at compile time:

| Macro | ISA | Output pixels / iteration |
|---|---|---|
| `HAVE_AVX2` | AVX2 | 16 |
| `HAVE_SSE2` | SSE2 | 8 |
| `HAVE_NEON` | AArch64 NEON | 8 |
| _(none)_ | scalar | 1 |

### Synchronization policy

- Match tolerance: **15 ms**
- Stale eviction: frames discarded when they lag the newest opposing frame by **800 ms**
- Best-match selection when multiple candidates are within tolerance

### Chronological output

`FrameSynchronizer` always pops the oldest left frame first, emitting pairs in ascending left-timestamp order. `ProcessingStage` processes one pair at a time (strips in parallel), preserving that order. `Aggregator` writes pairs immediately as they arrive with a monotonicity guard.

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

## Build & Run

### Docker (recommended)

```bash
# Quickstart — builds image and runs in one command
./run.sh --input /path/to/Dataset-Main --output /path/to/output

# Optional: set number of strip-parallel workers (default: hardware_concurrency)
./run.sh --input /path/to/Dataset-Main --output /path/to/output --workers 8
```

### Local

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

Includes a [Foxglove](https://foxglove.dev) WebSocket bridge for live visualization.

### Docker (recommended)

```bash
# Builds image and runs with Foxglove bridge on port 8765
./run.sh --ros --input /path/to/Dataset-Main --output /path/to/output
```

Then open **Foxglove Studio → Open connection → `ws://localhost:8765`** and subscribe to `/stereo/left/image_raw` and `/stereo/right/image_raw`.

### Local (colcon)

```bash
cp -r bonus_a <ws>/src/stereo_publisher
colcon build --packages-select stereo_publisher

ros2 run stereo_publisher stereo_publisher_node \
  --ros-args -p input_dir:=/path/to/Dataset-Main \
             -p output_dir:=/path/to/output
```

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
| C++17 stdlib | Threading, atomics, condition variables, filesystem |
| ROS2 Humble (Bonus A/B) | Node, publishers, `sensor_msgs` |
| PCL (Bonus B) | `.pcd` file loading |
