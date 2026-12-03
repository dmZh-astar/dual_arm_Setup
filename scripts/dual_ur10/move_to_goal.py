# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Move the right TCP to a target pose, optionally through a transit point.

The target pose is given on the command line in ``right_base`` (the right arm's UR Base frame)
and converted to the cuRobo ``world`` frame before sending. With ``--set-transition`` (the
default) the right TCP first goes to the target plus ``--transit-offset``, then to the target.
The left TCP holds its current pose, read from TF. On success, the reached TCP poses are
printed in ``right_base``.

Without ``--auto-execute`` the goals are only printed. Use ``send_goal.py`` to add or remove
box obstacles.

    python move_to_goal.py                                   # dry run with the default target
    python move_to_goal.py --auto-execute                    # transit, then target
    python move_to_goal.py --x -0.3 --y -0.65 --no-set-transition --auto-execute
"""
import argparse
import math
import sys
import time
from typing import List, Optional, Union

import rclpy
from geometry_msgs.msg import Pose, PoseArray
from moveit_msgs.msg import CollisionObject
from rclpy.node import Node
from sensor_msgs.msg import JointState as RosJointState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from planner_server import GOAL_TOPIC, STATUS_TOPIC, goal_tag
from ros_trajectory_executor import ARM_CONTROLLERS, JOINT_STATE_TOPIC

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


def qnear_orientation(robot_file: str, right_joints: List[float]) -> List[float]:
    """Return the right_tcp quaternion ``[qw, qx, qy, qz]`` in right_base at *right_joints*.

    Runs cuRobo FK on the robot model. Other joints keep their default values; they do not
    affect right_tcp. *right_joints* follow ``ARM_CONTROLLERS["right_arm_controller"]``.
    """
    import torch
    from curobo.kinematics import Kinematics, KinematicsCfg
    from curobo.types import JointState

    kin = Kinematics(KinematicsCfg.from_robot_yaml_file(robot_file))
    q = kin.default_joint_state.position.clone().view(1, -1)
    names = kin.joint_names
    for name, value in zip(ARM_CONTROLLERS["right_arm_controller"], right_joints):
        if name not in names:
            raise SystemExit(f"{robot_file} has no joint named {name}")
        q[0, names.index(name)] = value
    state = kin.compute_kinematics(JointState.from_position(q, joint_names=names))
    pose = state.tool_poses.get_link_pose("right_tcp")
    world = pose.position.view(-1).tolist() + pose.quaternion.view(-1).tolist()
    torch.cuda.synchronize()
    return world_to_right_base(world)[3:]


def joint_positions(node: Node, names: List[str], timeout: float = 5.0) -> Optional[List[float]]:
    """Read the latest ``/joint_states`` positions of *names*, or None on timeout."""
    latest = {}
    sub = node.create_subscription(
        RosJointState,
        JOINT_STATE_TOPIC,
        lambda msg: latest.update(zip(msg.name, msg.position)),
        10,
    )
    deadline = time.monotonic() + timeout
    while any(n not in latest for n in names) and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)
    if any(n not in latest for n in names):
        return None
    return [latest[n] for n in names]


def main() -> bool:
    """Build the transit/target goals from the command line and optionally send them.

    Returns:
        True when the goals were printed (dry run) or the server reported success.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--x",  type=float, default=-0.350)
    parser.add_argument("--y",  type=float, default=-0.708)
    parser.add_argument("--z",  type=float, default=0.367)
    parser.add_argument("--rw", type=float, default=-0.220, help="Target quaternion w")
    parser.add_argument("--rx", type=float, default=0.090, help="Target quaternion x")
    parser.add_argument("--ry", type=float, default=0.674, help="Target quaternion y")
    parser.add_argument("--rz", type=float, default=-0.699, help="Target quaternion z")
    parser.add_argument("--r1-joints", type=float, nargs=6, default=None,
                        help="Robot1 median joint angles (rad); accepted but not used yet")
    parser.add_argument("--right-robot-ip", default="192.168.1.20",
                        help="Right robot IP; accepted but not used yet")
    parser.add_argument(
        "--transit-offset",
        type=float,
        nargs=3,
        default=[0.15, 0.10, 0.0],
        metavar=("DX", "DY", "DZ"),
        help="Transit point offset from the target in right_base (default: 0.15 0.10 0.0, "
        "as in transit.yml)",
    )
    parser.add_argument(
        "--set-transition",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Approach the target via the transit point (default). Use --no-set-transition "
        "to plan a single motion straight to the target.",
    )
    parser.add_argument(
        "--r2-joints",
        type=float,
        nargs=6,
        default=None,
        metavar="Q",
        help="Right arm joint angles (rad), shoulder_pan to wrist_3. Adds a last goal at the "
        "target position with the right_tcp orientation of these joints (from FK).",
    )
    parser.add_argument(
        "--joint-tol",
        type=float,
        default=0.1,
        help="Max per-joint difference (rad) between the reached right arm joints and "
        "--r2-joints before the run is reported as failed (default: 0.1)",
    )
    parser.add_argument(
        "--robot",
        default="dual_arm.yml",
        help="cuRobo robot config used for FK of --r2-joints (default: dual_arm.yml)",
    )
    parser.add_argument(
        "--auto-execute",
        action="store_true",
        help="Send the goals to the planner server, which moves the robot. Without this flag "
        "the goals are only printed.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Seconds to wait for a final status (default: 120)",
    )
    args = parser.parse_args()

    quat = [args.rw, args.rx, args.ry, args.rz] if args.set_transition else [
        -0.035, -0.062, 0.749, -0.659]
    norm = math.sqrt(sum(v * v for v in quat))
    if norm < 1e-6:
        parser.error("target quaternion has zero norm")
    quat = [v / norm for v in quat]

    target = [args.x, args.y, args.z] + quat  # [x, y, z, qw, qx, qy, qz] in right_base
    dx, dy, dz = args.transit_offset
    transit = [args.x + dx, args.y + dy, args.z + dz] + quat
    goals = [{"right_tcp": transit}, {"right_tcp": target}] if args.set_transition else [
        {"right_tcp": target}
    ]
    if args.r2_joints is not None:
        # Same position as the target, turned to the orientation the arm has at --r2-joints.
        aligned = [args.x, args.y, args.z] + qnear_orientation(args.robot, args.r2_joints)
        goals.append({"right_tcp": aligned})

    for i, goal in enumerate(goals):
        print(f"goal {i + 1} right_tcp in right_base: {[round(v, 4) for v in goal['right_tcp']]}")
    if not args.auto_execute:
        print("Dry run: pass --auto-execute to send these goals to the planner server.")
        return True

    rclpy.init()
    node = Node("curobo_move_to_goal")
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)

    # A goal that leaves out a tool frame holds that TCP at its current pose.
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
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = x, y, z
            pose.orientation.w, pose.orientation.x = qw, qx
            pose.orientation.y, pose.orientation.z = qy, qz
            msg.poses.append(pose)

    print(f"Sending {len(goals)} goals")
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
            print(f"reached {frame} in right_base: {[round(v, 4) for v in values]}")

        if args.r2_joints is not None:
            # The planner picks its own IK solution for the aligned pose; check it is the one
            # near --r2-joints and not another arm configuration with the same TCP pose.
            reached = joint_positions(node, ARM_CONTROLLERS["right_arm_controller"])
            if reached is None:
                print(f"No {JOINT_STATE_TOPIC} for the right arm; cannot check --r2-joints")
                succeeded = False
            else:
                diff = [abs(r - q) for r, q in zip(reached, args.r2_joints)]
                print(f"right joints reached:   {[round(v, 4) for v in reached]}")
                print(f"difference to r2-joints: {[round(v, 4) for v in diff]} rad")
                if max(diff) > args.joint_tol:
                    print(f"max difference {max(diff):.3f} rad exceeds --joint-tol {args.joint_tol}")
                    succeeded = False

    node.destroy_node()
    rclpy.shutdown()
    return succeeded


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
