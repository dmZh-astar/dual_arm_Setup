#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Add wall1, move to transit.yml, remove wall1, move to target.yml (same steps as the MoveIt
# sequence). Needs planner_server.py running. Stops at the first failed step; wall1 is always
# removed on exit so it does not stay in the planner's scene.
#
#   ./run_wall_sequence.sh
#   PYTHON=/path/to/python ./run_wall_sequence.sh     # use another interpreter
set -euo pipefail

cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
if [[ -z "${ROS_DISTRO:-}" ]]; then
    source /opt/ros/humble/setup.bash
fi

# wall1 in right_base: centre x, z and size; y is the right target's y + 0.1.
WALL_X=-0.4
WALL_Z=0.5
WALL_DX=0.2
WALL_DY=0.01
WALL_DZ=0.8
WALL_Y=$("$PYTHON" -c "import yaml; print(yaml.safe_load(open('target.yml'))[0]['right_tcp'][1] + 0.1)")

remove_wall() {
    echo "== remove wall1"
    "$PYTHON" send_goal.py --remove-box wall1 || true
}

echo "== add wall1 at x=$WALL_X y=$WALL_Y z=$WALL_Z (right_base)"
"$PYTHON" send_goal.py --add-box wall1 "$WALL_X" "$WALL_Y" "$WALL_Z" "$WALL_DX" "$WALL_DY" "$WALL_DZ"
trap remove_wall EXIT
sleep 1

echo "== move to transit"
"$PYTHON" send_goal.py --goal-poses transit.yml

trap - EXIT
remove_wall
sleep 1

echo "== move to target"
"$PYTHON" send_goal.py --goal-poses target.yml
echo "== sequence done"
