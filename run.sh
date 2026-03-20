#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# run.sh — build and run the stereo pipeline
#
# Usage:
#   ./run.sh [options]
#
# Options:
#   --ros_a            Run Bonus A: ROS_A2 stereo publisher + Foxglove bridge (port 8765)
#   --ros_b        Run Bonus B: point cloud projector + Foxglove bridge (port 8765)
#   --workers N      Strip-parallel worker threads (default: hardware_concurrency)
#   --input  DIR     Host path to input dataset   (default: ./data/input)
#   --output DIR     Host path to output directory (default: ./data/output)
#   --data   DIR     Host path to data dir for Bonus B (pcd + calibration files)
#   --quiet          Suppress per-frame component messages; show only summary lines
#   --no-profile     Hide the profiler latency table at the end
#   --no-simd        Build with scalar-only downsampling (no AVX2/SSE2/NEON)
# ---------------------------------------------------------------------------

ROS_A=0
ROS_B=0
WORKERS=0
INPUT_DIR="$(pwd)/data/input"
OUTPUT_DIR="$(pwd)/data/output"
DATA_DIR="$(pwd)"           # for Bonus B: directory containing .pcd and calibration.txt
QUIET=0
SHOW_PROFILE=1
SIMD_ENABLED=1

while [[ $# -gt 0 ]]; do
    case $1 in
        --ros_a)          ROS_A=1;           shift ;;
        --ros_b)          ROS_B=1;       shift ;;
        --workers)      WORKERS="$2";    shift 2 ;;
        --input)        INPUT_DIR="$2";  shift 2 ;;
        --output)       OUTPUT_DIR="$2"; shift 2 ;;
        --data)         DATA_DIR="$2";   shift 2 ;;
        --quiet)        QUIET=1;         shift ;;
        --no-profile)   SHOW_PROFILE=0;  shift ;;
        --no-simd)      SIMD_ENABLED=0;  shift ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

mkdir -p "$OUTPUT_DIR"

# ---------------------------------------------------------------------------
# Output filtering
#
# --quiet      strips noisy per-frame component lines (prefixed with [Name])
# --no-profile stops output at "Pipeline complete" before the profiler table
#
# Filters are applied by piping docker output through shell commands so the
# binary itself needs no changes.
# ---------------------------------------------------------------------------
apply_filters() {
    local input_cmd=("$@")

    if   [[ $QUIET -eq 1 && $SHOW_PROFILE -eq 0 ]]; then
        "${input_cmd[@]}" \
            | grep -Ev "^\[(CameraSource|FrameSynchronizer|Aggregator|ProcessingStage)\]" \
            | sed '/Pipeline complete/q'
    elif [[ $QUIET -eq 1 ]]; then
        "${input_cmd[@]}" \
            | grep -Ev "^\[(CameraSource|FrameSynchronizer|Aggregator|ProcessingStage)\]"
    elif [[ $SHOW_PROFILE -eq 0 ]]; then
        "${input_cmd[@]}" \
            | sed '/Pipeline complete/q'
    else
        "${input_cmd[@]}"
    fi
}

# ---------------------------------------------------------------------------
# Bonus B — point cloud projector
# ---------------------------------------------------------------------------
if [[ $ROS_B -eq 1 ]]; then
    echo "=== Building stereo_pipeline_bonus_b (Bonus B — Point Cloud Projector) ==="
    docker build -f Dockerfile.bonus_b -t stereo_pipeline_bonus_b .

    echo ""
    echo "=== Running stereo_pipeline_bonus_b ==="
    echo "    data   : $DATA_DIR"
    echo "    Foxglove WebSocket → ws://localhost:8765"
    echo "    Topics : /projected/image_color  /projected/camera_info"
    echo ""

    apply_filters docker run --rm \
        -v "$DATA_DIR":/data \
        -p 8765:8765 \
        stereo_pipeline_bonus_b

# ---------------------------------------------------------------------------
# Bonus A — ROS_A stereo publisher
# ---------------------------------------------------------------------------
elif [[ $ROS_A -eq 1 ]]; then
    echo "=== Building stereo_pipeline_ros (Bonus A — ROS_A2 + Foxglove) ==="
    docker build -f Dockerfile.ros -t stereo_pipeline_ros .

    echo ""
    echo "=== Running stereo_pipeline_ros ==="
    echo "    input  : $INPUT_DIR"
    echo "    output : $OUTPUT_DIR"
    echo "    Foxglove WebSocket → ws://localhost:8765"
    echo ""

    apply_filters docker run --rm \
        -v "$INPUT_DIR":/data/input \
        -v "$OUTPUT_DIR":/data/output \
        -p 8765:8765 \
        stereo_pipeline_ros

# ---------------------------------------------------------------------------
# Standard pipeline
# ---------------------------------------------------------------------------
else
    echo "=== Building stereo_pipeline (SIMD_ENABLED=$SIMD_ENABLED) ==="
    docker build \
        --build-arg SIMD_ENABLED="$SIMD_ENABLED" \
        -t stereo_pipeline .

    echo ""
    echo "=== Running stereo_pipeline ==="
    echo "    input   : $INPUT_DIR"
    echo "    output  : $OUTPUT_DIR"
    echo "    workers : ${WORKERS:-hardware_concurrency}"
    echo "    quiet   : $([[ $QUIET -eq 1 ]] && echo yes || echo no)"
    echo "    profile : $([[ $SHOW_PROFILE -eq 1 ]] && echo yes || echo no)"
    echo "    simd    : $([[ $SIMD_ENABLED -eq 1 ]] && echo yes || echo no)"
    echo ""

    apply_filters docker run --rm \
        -v "$INPUT_DIR":/data/input \
        -v "$OUTPUT_DIR":/data/output \
        stereo_pipeline /data/input /data/output "$WORKERS"
fi
