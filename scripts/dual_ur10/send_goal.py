# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Publish one goal to the planner server and print its status until the motion ends.

Goal poses are given in ``right_base`` (the right arm's UR Base frame) and converted to the
cuRobo ``world`` frame before sending. Leave a tool frame out of a goal (or set it to
``null``) to hold that TCP at its current pose, read from TF. On success, the reached TCP
poses are printed in ``right_base``.

Obstacles are added and removed with separate runs, like MoveIt's add/remove box; they stay in
the server's scene until removed:

    python send_goal.py --add-box wall1 -0.4 -0.5 0.5 0.2 0.01 0.8   # x y z dx dy dz, right_base
    python send_goal.py --goal-poses transit.yml
    python send_goal.py --remove-box wall1                           # or: --remove-box all

    python scripts/send_goal.py                       # goals.yml next to this script
    python scripts/send_goal.py --goal-poses goals.yml
"""
import argparse
import math
import time
from pathlib import Path
from typing import List, Optional, Union

import rclpy
from geometry_msgs.msg import Pose, PoseArray
from moveit_msgs.msg import CollisionObject
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from dual_arm_planning import load_goals
from planner_server import GOAL_TOPIC, OBSTACLE_TOPIC, STATUS_TOPIC, goal_tag

# Tool frames in the order the server expects (planner.tool_frames for dual_arm.yml).
_TOOL_FRAMES = ["left_tcp", "right_tcp"]
_FINAL_STATUSES = ("succeeded", "failed", "rejected")


def right_base_to_world(pose: List[float]) -> List[float]:
    """Convert ``[x, y, z, qw, qx, qy, qz]`` from right_base to world.

    right_base sits at (0.6, -0.15, 0.8) in world, rotated -90 deg about Z (from the URDF).
    """
    x, y, z, qw, qx, qy, qz = pose
    c = math.sqrt(0.5)
    return [
        0.6 + y, -0.15 - x, 0.8 + z,
        c * (qw + qz), c * (qx + qy), c * (qy - qx), c * (qz - qw),
    ]


def world_to_right_base(pose: List[float]) -> List[float]:
    """Convert ``[x, y, z, qw, qx, qy, qz]`` from world to right_base (inverse of the above).

    The quaternion is returned with qw >= 0: q and -q are the same rotation, and TF may give
    either sign.
    """
    x, y, z, qw, qx, qy, qz = pose
    c = math.sqrt(0.5)
    q = [c * (qw - qz), c * (qx - qy), c * (qy + qx), c * (qz + qw)]
    if q[0] < 0:
        q = [-v for v in q]
    return [-0.15 - y, x - 0.6, z - 0.8] + q


def current_world_pose(node: Node, tf_buffer: Buffer, frame: str) -> List[float]:
    """Read the live ``[x, y, z, qw, qx, qy, qz]`` of *frame* in world from TF."""
    deadline = time.monotonic() + 5.0
    while not tf_buffer.can_transform("world", frame, rclpy.time.Time()):
        if time.monotonic() > deadline:
            raise SystemExit(f"No TF from world to {frame}; is robot_state_publisher running?")
        rclpy.spin_once(node, timeout_sec=0.1)
    t = tf_buffer.lookup_transform("world", frame, rclpy.time.Time()).transform
    p, q = t.translation, t.rotation
    return [p.x, p.y, p.z, q.w, q.x, q.y, q.z]


def publish_and_wait(
    node: Node,
    topic: str,
    msg: Union[PoseArray, CollisionObject],
    timeout: float,
) -> Optional[str]:
    """Publish *msg* to the server and print its statuses; return the final one, or None."""
    final = []

    def on_status(status: String) -> None:
        tag = goal_tag(msg)
        if not status.data.startswith(tag):
            return  # another sender's request
        text = status.data[len(tag):].strip()
        print(f"status: {text}")
        if text.startswith(_FINAL_STATUSES):
            final.append(text)

    sub = node.create_subscription(String, STATUS_TOPIC, on_status, 10)
    pub = node.create_publisher(type(msg), topic, 10)

    # Wait for the server to subscribe so the message is not dropped.
    deadline = time.monotonic() + 10.0
    while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    if pub.get_subscription_count() == 0:
        print(f"No subscriber on {topic}; is planner_server.py running?")
        return None

    msg.header.stamp = node.get_clock().now().to_msg()
    pub.publish(msg)
    deadline = time.monotonic() + timeout
    while not final and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)
    node.destroy_publisher(pub)
    return final[0] if final else None


def box_message(name: str, values: List[float]) -> CollisionObject:
    """ADD message for a box at ``x y z`` with size ``dx dy dz``, all in right_base.

    The box edges are aligned with the right_base axes. The message is in world.
    """
    x, y, z, dx, dy, dz = values
    wx, wy, wz, qw, qx, qy, qz = right_base_to_world([x, y, z, 1.0, 0.0, 0.0, 0.0])
    msg = CollisionObject()
    msg.header.frame_id = "world"
    msg.id = name
    msg.operation = CollisionObject.ADD
    msg.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[dx, dy, dz])]
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = wx, wy, wz
    pose.orientation.w, pose.orientation.x = qw, qx
    pose.orientation.y, pose.orientation.z = qy, qz
    msg.primitive_poses = [pose]
    return msg


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Send goals to the cuRobo planner server")
    parser.add_argument(
        "--goal-poses",
        type=Path,
        default=Path(__file__).parent / "goals.yml",
        help="YAML list of goals in right_base (default: goals.yml next to this script)",
    )
    parser.add_argument(
        "--add-box",
        nargs=7,
        metavar=("NAME", "X", "Y", "Z", "DX", "DY", "DZ"),
        help="Add (or move) a box obstacle: centre X Y Z and size DX DY DZ in metres, in "
        "right_base. Sends no goals.",
    )
    parser.add_argument(
        "--remove-box",
        metavar="NAME",
        help="Remove a box obstacle by name ('all' removes every box). Sends no goals.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Seconds to wait for a final status (default: 120)",
    )
    args = parser.parse_args()
    if args.add_box and args.remove_box:
        parser.error("use --add-box or --remove-box, not both")

    rclpy.init()
    node = Node("curobo_goal_sender")

    if args.add_box or args.remove_box:
        if args.add_box:
            try:
                values = [float(v) for v in args.add_box[1:]]
            except ValueError:
                parser.error("--add-box needs NAME followed by 6 numbers")
            msg = box_message(args.add_box[0], values)
        else:
            msg = CollisionObject()
            msg.header.frame_id = "world"
            msg.id = "" if args.remove_box == "all" else args.remove_box
            msg.operation = CollisionObject.REMOVE
        final = publish_and_wait(node, OBSTACLE_TOPIC, msg, args.timeout)
        node.destroy_node()
        rclpy.shutdown()
        raise SystemExit(0 if final and final.startswith("succeeded") else 1)

    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)

    # A goal that leaves out a tool frame holds that TCP at its current pose.
    goals = load_goals(args.goal_poses)
    held = {}
    for frame in _TOOL_FRAMES:
        if any(goal.get(frame) is None for goal in goals):
            held[frame] = current_world_pose(node, tf_buffer, frame)
            print(f"holding {frame} at its current pose")

    msg = PoseArray()
    msg.header.frame_id = "world"
    for goal in goals:
        for frame in _TOOL_FRAMES:
            if goal.get(frame) is None:
                x, y, z, qw, qx, qy, qz = held[frame]
            else:
                x, y, z, qw, qx, qy, qz = right_base_to_world(goal[frame])
            # x, y, z, qw, qx, qy, qz = goal[frame]
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = x, y, z
            pose.orientation.w, pose.orientation.x = qw, qx
            pose.orientation.y, pose.orientation.z = qy, qz
            msg.poses.append(pose)

    print(f"Sending {len(msg.poses) // len(_TOOL_FRAMES)} goals")
    final = publish_and_wait(node, GOAL_TOPIC, msg, args.timeout)

    succeeded = final == "succeeded"
    if succeeded:
        # Spin briefly so TF holds the final robot state, then print the reached poses.
        settle = time.monotonic() + 0.5
        while time.monotonic() < settle:
            rclpy.spin_once(node, timeout_sec=0.1)
        for frame in _TOOL_FRAMES:
            t = tf_buffer.lookup_transform("world", frame, rclpy.time.Time()).transform
            p, q = t.translation, t.rotation
            values = world_to_right_base([p.x, p.y, p.z, q.w, q.x, q.y, q.z])
            # values = [p.x, p.y, p.z, q.w, q.x, q.y, q.z]
            print(f"reached {frame} in right_base: {[round(v, 4) for v in values]}")

    node.destroy_node()
    rclpy.shutdown()
    raise SystemExit(0 if succeeded else 1)


if __name__ == "__main__":
    main()
