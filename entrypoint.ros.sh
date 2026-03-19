#!/bin/bash
set -e

source /opt/ros/humble/setup.bash
source /ros2_ws/install/setup.bash

# Start Foxglove bridge (WebSocket on port 8765) in the background.
# Foxglove Studio → Open connection → ws://localhost:8765
ros2 run foxglove_bridge foxglove_bridge \
    --ros-args -p port:=8765 &

# Give the bridge a moment to bind the port before the node starts publishing.
sleep 1

# Run the stereo publisher node; forward any arguments from CMD / docker run.
exec ros2 run stereo_publisher stereo_publisher_node "$@"
