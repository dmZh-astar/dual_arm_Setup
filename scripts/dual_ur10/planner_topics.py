# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Topic names and request tags shared by the planner server and its clients.

Kept free of torch and cuRobo imports so that clients such as ``move_to_goal.py`` start fast.
"""
from typing import Union

from geometry_msgs.msg import PoseArray
from moveit_msgs.msg import CollisionObject

GOAL_TOPIC: str = "/curobo_planner/goal_poses"
STATUS_TOPIC: str = "/curobo_planner/status"
OBSTACLE_TOPIC: str = "/curobo_planner/collision_object"


def goal_tag(msg: Union[PoseArray, CollisionObject]) -> str:
    """Identify a request by its header stamp, e.g. ``[1700000000.000000123]``."""
    return f"[{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}]"
