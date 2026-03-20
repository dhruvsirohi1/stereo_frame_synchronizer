#!/bin/bash
set -e

source /opt/ros/humble/setup.bash
source /ros2_ws/install/setup.bash

# Start Foxglove bridge (WebSocket on port 8765) in the background.
# Foxglove Studio → Open connection → ws://localhost:8765
# Subscribe to /projected/image_color and /projected/camera_info
ros2 run foxglove_bridge foxglove_bridge \
    --ros-args -p port:=8765 &

sleep 1

exec ros2 run pointcloud_projector pointcloud_projector_node "$@"
