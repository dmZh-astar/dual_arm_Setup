<!-- SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->


#visual the sphere collision model
conda activate curobo_ros
cd /home/rosi/ZD/curobo
python - <<'EOF'
import time
from curobo.types import ContentPath
from curobo.viewer import ViserVisualizer

viz = ViserVisualizer(
    content_path=ContentPath(robot_config_file="dual_arm.yml"),
    connect_port=8080,
    add_control_frames=False,
    visualize_robot_spheres=True,   # shows the collision spheres
)
print("open http://localhost:8080  (Ctrl+C to stop)")
while True:
    time.sleep(0.1)
EOF

#run the planner 
python scripts/dual_arm_10e/planner_server.py

#run the 
