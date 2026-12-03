# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Long-running cuRobo planning server for the dual-arm robot.

Warms up cuRobo once, then waits on the goal topic. Each goal message triggers one
plan-and-execute: read ``/joint_states``, plan through the goals, and send one
``FollowJointTrajectory`` goal per arm controller.

Goal topic (``geometry_msgs/PoseArray``): poses for every tool frame of every goal, goal by
goal in tool-frame order, i.e. ``[goal1 left_tcp, goal1 right_tcp, goal2 left_tcp, ...]``,
in the cuRobo world frame. Keep an arm still by repeating its pose. Goals that arrive while a
motion is running are rejected. Progress is published on the status topic
(``std_msgs/String``): ``ready``, ``planning``, ``executing``, ``succeeded``, ``failed: ...``,
``rejected: ...``, and ``Jlen ...`` (joint path length of the planned trajectory per arm, in
radians). Statuses about a goal start with that goal's ``header.stamp`` as
``[sec.nanosec]`` so senders can tell their goal apart from others.

Obstacle topic (``moveit_msgs/CollisionObject``): ``ADD`` a box (one ``BOX`` primitive, its
pose in ``primitive_poses[0]``, in the world frame) or ``REMOVE`` one by ``id`` (an empty ``id``
removes all). Boxes stay until removed. Updates are applied between motions, and the result
is reported on the status topic as ``succeeded: ...`` or ``failed: ...``, tagged like goals.

With ``--viser`` the server also shows a Viser web viewer (http://localhost:8080): the robot
at the live ``/joint_states``, the box obstacles, the goal TCP frames and the TCP paths of the
last plan. With ``--dry-run`` each plan is also replayed on the robot model.

    python scripts/planner_server.py --speed 0.1
    python scripts/planner_server.py --dry-run --viser
    python scripts/send_goal.py                      # publish the built-in goals
"""
import argparse
import queue
import threading
import time
from typing import Dict, List, Optional, Union

import numpy as np
import rclpy
import torch
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import Cuboid, Scene
from curobo.types import ContentPath, JointState, Pose
from curobo.viewer import ViserVisualizer
from geometry_msgs.msg import PoseArray
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String

from dual_arm_planning import (
    DEFAULT_SPEED,
    goals_to_goal_tool_pose,
    joint_path_length,
    multi_phase_planning,
)
from ros_trajectory_executor import ARM_CONTROLLERS, JOINT_STATE_TOPIC, CuRoboPlanner

GOAL_TOPIC: str = "/curobo_planner/goal_poses"
STATUS_TOPIC: str = "/curobo_planner/status"
OBSTACLE_TOPIC: str = "/curobo_planner/collision_object"
# Collision storage is allocated once, before warmup; at most this many boxes at a time.
MAX_BOXES: int = 10
# cuRobo plans in the robot config's base_link frame ("world" for dual_arm.yml).
_PLANNING_FRAME: str = "world"
# Viser colours (RGB 0-255): TCP path per tool frame, and obstacles (RGBA).
_PATH_COLORS: Dict[str, tuple] = {"left_tcp": (40, 120, 255), "right_tcp": (255, 80, 40)}
_BOX_COLOR = (200, 60, 60, 160)


def goal_tag(msg: Union[PoseArray, CollisionObject]) -> str:
    """Identify a request by its header stamp, e.g. ``[1700000000.000000123]``."""
    return f"[{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}]"


def pose_array_to_goals(msg: PoseArray, tool_frames: List[str]) -> List[Dict[str, List[float]]]:
    """Convert a goal PoseArray into goals of ``{tool_frame: [x, y, z, qw, qx, qy, qz]}``."""
    n_frames = len(tool_frames)
    if not msg.poses or len(msg.poses) % n_frames != 0:
        raise ValueError(
            f"expected a multiple of {n_frames} poses ({', '.join(tool_frames)} per goal), "
            f"got {len(msg.poses)}"
        )
    if msg.header.frame_id not in ("", _PLANNING_FRAME):
        raise ValueError(f"poses must be in '{_PLANNING_FRAME}', got '{msg.header.frame_id}'")

    goals = []
    for g in range(len(msg.poses) // n_frames):
        goal = {}
        for f, frame in enumerate(tool_frames):
            p = msg.poses[g * n_frames + f]
            # ROS quaternions are xyzw; cuRobo uses wxyz.
            goal[frame] = [
                p.position.x, p.position.y, p.position.z,
                p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z,
            ]
        goals.append(goal)
    return goals


class PlannerView:
    """Viser view of the server: live robot, obstacles, goals and the last plan.

    Every method uses the GPU, so callers hold the server's GPU lock: viewer updates must not
    run while the planning thread solves or captures CUDA graphs.
    """

    def __init__(self, robot_file: str, port: int):
        self._viz = ViserVisualizer(
            content_path=ContentPath(robot_config_file=robot_file),
            connect_port=port,
            add_control_frames=False,
            visualize_robot_spheres=False,
        )
        self._boxes: Dict[str, object] = {}
        self._goals: List[object] = []
        # (positions (n, dof), dt, start time) while a dry-run plan is replayed.
        self._replay: Optional[tuple] = None

    def show_state(self, planner: MotionPlanner, live: Dict[str, float]) -> None:
        """Show the replayed plan if one is running, otherwise the live joint state."""
        q = planner.default_joint_state.position.clone().view(1, -1)
        if self._replay is not None:
            positions, dt, start = self._replay
            k = int((time.monotonic() - start) / dt)
            if k < positions.shape[0] + int(1.0 / dt):  # hold the last pose for 1 s
                q = q.new_tensor(positions[min(k, positions.shape[0] - 1)]).view(1, -1)
            else:
                self._replay = None
        if self._replay is None:
            for i, name in enumerate(planner.joint_names):
                if name in live:
                    q[0, i] = live[name]
        self._viz.set_joint_state(JointState.from_position(q, joint_names=planner.joint_names))

    def show_boxes(self, boxes: Dict[str, Cuboid]) -> None:
        """Draw exactly the given boxes."""
        for handle in self._boxes.values():
            handle.remove()
        self._boxes = {}
        for name, box in boxes.items():
            mesh = box.get_trimesh_mesh(transform_with_pose=True)
            mesh.visual.face_colors = _BOX_COLOR
            self._boxes[name] = self._viz.add_mesh(mesh, name=f"/obstacles/{name}")

    def show_plan(
        self,
        planner: MotionPlanner,
        goals: List[Dict[str, List[float]]],
        positions: np.ndarray,
        dt: float,
        replay: bool,
    ) -> None:
        """Draw the goal frames and TCP paths of a plan, shape ``(n_waypoints, dof)``."""
        for handle in self._goals:
            handle.remove()
        self._goals = [
            self._viz.add_frame(f"/goals/{g + 1}_{frame}", Pose.from_list(pose), scale=0.08)
            for g, goal in enumerate(goals)
            for frame, pose in goal.items()
        ]
        q = torch.as_tensor(positions, device=planner.default_joint_state.position.device,
                            dtype=torch.float32)
        state = planner.kinematics.compute_kinematics(
            JointState.from_position(q, joint_names=planner.joint_names)
        )
        segments, colors = [], []
        for frame, pose in state.tool_poses.to_dict().items():
            pts = pose.position.view(-1, 3).cpu().numpy()
            segments.append(np.stack([pts[:-1], pts[1:]], axis=1))
            color = np.array(_PATH_COLORS.get(frame, (0, 200, 0)), dtype=np.uint8)
            colors.append(np.tile(color, (len(pts) - 1, 2, 1)))
        self._viz.add_line_segments(np.concatenate(segments), np.concatenate(colors))
        if replay:
            self._replay = (positions, dt, time.monotonic())


class PlannerServer:
    """Runs planning and execution on a worker thread while the main thread spins ROS."""

    def __init__(
        self,
        node: CuRoboPlanner,
        robot_file: str,
        speed: float,
        dry_run: bool,
        viser_port: Optional[int] = None,
    ):
        self._node = node
        self._robot_file = robot_file
        self._speed = speed
        self._dry_run = dry_run
        self._planner = None
        # Work for the planning thread, in arrival order: at most one goal (goals arriving
        # while busy are rejected) and any number of obstacle updates.
        self._work: "queue.Queue[Union[PoseArray, CollisionObject]]" = queue.Queue()
        self._busy = threading.Lock()
        self._boxes: Dict[str, Cuboid] = {}
        # Held for all GPU work: planning, obstacle updates and viewer updates.
        self._gpu = threading.Lock()
        self._status_pub = node.create_publisher(String, STATUS_TOPIC, 10)
        node.create_subscription(PoseArray, GOAL_TOPIC, self._on_goal, 1)
        node.create_subscription(CollisionObject, OBSTACLE_TOPIC, self._on_obstacle, 10)
        # Load the viewer's robot model before the planner thread loads its own: loading two
        # models from the same URDF at once is not thread-safe.
        self._view = PlannerView(robot_file, viser_port) if viser_port is not None else None
        if self._view is not None:
            node.create_timer(0.1, self._update_view)
            node.get_logger().info(f"Viser viewer at http://localhost:{viser_port}")
        threading.Thread(target=self._worker, daemon=True).start()

    def _update_view(self) -> None:
        # Skip a frame rather than wait while the planning thread uses the GPU.
        if self._planner is None or not self._gpu.acquire(blocking=False):
            return
        try:
            self._view.show_state(self._planner, self._node.latest_positions)
        finally:
            self._gpu.release()

    def _publish_status(
        self, status: str, goal: Optional[Union[PoseArray, CollisionObject]] = None
    ) -> None:
        if goal is not None:
            status = f"{goal_tag(goal)} {status}"
        self._node.get_logger().info(f"Status: {status}")
        self._status_pub.publish(String(data=status))

    def _on_goal(self, msg: PoseArray) -> None:
        if self._planner is None:
            self._publish_status("rejected: planner still warming up", msg)
            return
        if not self._busy.acquire(blocking=False):
            self._publish_status("rejected: busy with previous goal", msg)
            return
        self._work.put(msg)

    def _on_obstacle(self, msg: CollisionObject) -> None:
        if self._planner is None:
            self._publish_status("rejected: planner still warming up", msg)
            return
        self._work.put(msg)  # applied on the planning thread, never during a solve

    def _update_obstacle(self, msg: CollisionObject) -> str:
        """Apply one ADD or REMOVE to the planner's world; returns a short description."""
        if msg.header.frame_id not in ("", _PLANNING_FRAME):
            raise ValueError(f"obstacle must be in '{_PLANNING_FRAME}', got '{msg.header.frame_id}'")
        if msg.operation == CollisionObject.ADD:
            if len(msg.primitives) != 1 or msg.primitives[0].type != SolidPrimitive.BOX:
                raise ValueError("ADD needs exactly one BOX primitive")
            if not msg.id:
                raise ValueError("ADD needs an id")
            if msg.id not in self._boxes and len(self._boxes) >= MAX_BOXES:
                raise ValueError(f"at most {MAX_BOXES} boxes; remove one first")
            p = msg.primitive_poses[0]
            self._boxes[msg.id] = Cuboid(
                name=msg.id,
                dims=[float(d) for d in msg.primitives[0].dimensions[:3]],
                pose=[p.position.x, p.position.y, p.position.z,
                      p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z],
            )
            done = f"{msg.id} added"
        elif msg.operation == CollisionObject.REMOVE:
            if msg.id and msg.id not in self._boxes:
                raise ValueError(f"no obstacle named '{msg.id}'")
            if msg.id:
                del self._boxes[msg.id]
            else:
                self._boxes.clear()
            done = f"{msg.id or 'all obstacles'} removed"
        else:
            raise ValueError("only ADD and REMOVE are supported")

        # Rebuild the whole world from the remaining boxes, then drop stale seeds.
        self._planner.clear_scene_cache()
        if self._boxes:
            self._planner.update_world(Scene(cuboid=list(self._boxes.values())))
        self._planner.reset_seed()
        if self._view is not None:
            self._view.show_boxes(self._boxes)
        return f"{done} ({len(self._boxes)} in scene)"

    def _worker(self) -> None:
        # Warm up on this thread so planning reuses the CUDA graphs captured here.
        with self._gpu:
            planner = MotionPlanner(
                MotionPlannerCfg.create(
                    robot=self._robot_file, scene_model=None,
                    collision_cache={"cuboid": MAX_BOXES},
                )
            )
            self._node.get_logger().info("Warming up motion planner...")
            planner.warmup(enable_graph=True, num_warmup_iterations=5)
        arm_joints = [j for joints in ARM_CONTROLLERS.values() for j in joints]
        missing = [j for j in arm_joints if j not in planner.joint_names]
        if missing:
            self._publish_status(f"failed: {self._robot_file} has no joints named {missing}")
            return
        self._planner = planner
        self._publish_status("ready")
        self._node.get_logger().info(
            f"Waiting for goals on {GOAL_TOPIC} and obstacles on {OBSTACLE_TOPIC}"
        )

        while True:
            msg = self._work.get()
            if isinstance(msg, CollisionObject):
                try:
                    with self._gpu:
                        done = self._update_obstacle(msg)
                    self._publish_status(f"succeeded: {done}", msg)
                except Exception as e:
                    self._publish_status(f"failed: {e}", msg)
                continue
            try:
                success, reason = self._plan_and_execute(msg, arm_joints)
                self._publish_status("succeeded" if success else f"failed: {reason}", msg)
            except Exception as e:  # keep the server alive for the next goal
                self._publish_status(f"failed: {e}", msg)
            finally:
                self._busy.release()

    def _plan_and_execute(self, msg: PoseArray, arm_joints: List[str]) -> "tuple[bool, str]":
        planner = self._planner
        goals = pose_array_to_goals(msg, planner.tool_frames)

        live = self._node.wait_for_joint_positions(arm_joints)
        if live is None:
            return False, f"no {JOINT_STATE_TOPIC}"

        # Joints not reported on /joint_states (e.g. grippers) keep their default value.
        start = planner.default_joint_state.position.clone().view(1, -1)
        for i, name in enumerate(planner.joint_names):
            if name in live:
                start[0, i] = live[name]
        start_state = JointState.from_position(start, joint_names=planner.joint_names)

        self._publish_status("planning", msg)
        with self._gpu:
            goal_poses = goals_to_goal_tool_pose(goals, planner.tool_frames, start.device)
            out = multi_phase_planning(planner, start_state, goal_poses, speed=self._speed)
            if out is None:
                return False, "planning failed"
            positions, velocities, dt = out
            if self._view is not None:
                self._view.show_plan(planner, goals, positions, dt, replay=self._dry_run)

        jlen = joint_path_length(planner.joint_names, positions)
        self._publish_status(
            "Jlen " + ", ".join(f"{arm} {value:.3f} rad" for arm, value in jlen.items()), msg
        )

        if self._dry_run:
            return True, ""
        self._publish_status("executing", msg)
        if not self._node.execute(positions, velocities, dt, planner.joint_names):
            return False, "execution failed"
        return True, ""


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="cuRobo dual-arm planning server")
    parser.add_argument(
        "--robot",
        type=str,
        default="dual_arm.yml",
        help="Robot config file (default: dual_arm.yml)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=DEFAULT_SPEED,
        help=f"Fraction of planned speed, in (0, 1] (default: {DEFAULT_SPEED})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan for each goal but do not send trajectories to the controllers",
    )
    parser.add_argument(
        "--viser",
        action="store_true",
        help="Show the robot, obstacles, goals and plans in a Viser web viewer",
    )
    parser.add_argument(
        "--viser-port",
        type=int,
        default=8080,
        help="Viser web port (default: 8080)",
    )
    args = parser.parse_args()
    if not 0.0 < args.speed <= 1.0:
        parser.error(f"--speed must be in (0, 1], got {args.speed}")

    rclpy.init()
    node = CuRoboPlanner()
    PlannerServer(
        node,
        robot_file=args.robot,
        speed=args.speed,
        dry_run=args.dry_run,
        viser_port=args.viser_port if args.viser else None,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
