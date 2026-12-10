# Dual UR10e planning with cuRobo

Commands for planning and moving the dual-arm robot with the cuRobo planner server.
All scripts are in this folder (`scripts/dual_ur10`).

## Before you start

Run this in every terminal:

```bash
conda activate curobo_ros
source /opt/ros/humble/setup.bash
cd /home/rosi/ZD/curobo/scripts/dual_ur10
```

All terminals must use the same `ROS_DOMAIN_ID`.

## Terminal 1: the robot side

Start the usual robot launch (controllers, `robot_state_publisher`, RViz). Check that it is up:

```bash
ros2 topic info /joint_states                # Publisher count: 1 or more
ros2 run tf2_ros tf2_echo world left_tcp     # prints a Translation
```

## Terminal 2: the planner server

Keep it running. Wait for `Status: ready` (about 20 s). Restart it after any code change.

```bash
python planner_server.py --speed 0.1            # real motion at 10% speed
python planner_server.py --speed 0.1 --viser    # same, plus a viewer at http://localhost:8080
python planner_server.py --dry-run --viser      # plan only; the robot does not move
```

| Option | Meaning |
|---|---|
| `--speed` | Fraction of the planned speed, in (0, 1] |
| `--dry-run` | Plan each goal but do not send it to the controllers |
| `--viser` | Show the robot, obstacles, goals and TCP paths in a web viewer |
| `--viser-port` | Viewer port (default 8080) |
| `--robot` | Robot config (default `dual_arm.yml`) |

With `--dry-run --viser`, each plan is replayed once on the robot model in the viewer.

## Terminal 3: send motions

### Goals from a file

```bash
python send_goal.py                           # uses goals.yml
python send_goal.py --goal-poses transit.yml
```

Each goal is one pose per tool frame, `[x, y, z, qw, qx, qy, qz]`, in `right_base`:

```yaml
- left_tcp:  [-0.3618, -0.7124, 0.4479, 0.595, -0.8004, -0.0115, 0.072]
  right_tcp: [-0.17, -0.6, 0.32, -0.220, 0.090, 0.674, -0.699]

# Leave left_tcp out to hold the left arm at its current pose.
- right_tcp: [-0.32, -0.7, 0.32, -0.220, 0.090, 0.674, -0.699]
```

All goals in one file are planned first and run as one trajectory. The arm stops briefly at
each goal. The script prints the status, `Jlen` (joint path length per arm, in rad) and the
reached TCP poses in `right_base`.

### Obstacles

Boxes are given by their centre and size in `right_base`. They stay in the planner's scene
until removed (at most 10 at a time).

```bash
python send_goal.py --add-box wall1 -0.4 -0.6 0.5 0.2 0.01 0.8    # x y z dx dy dz
python send_goal.py --remove-box wall1                            # or: --remove-box all
```

RViz does not show these boxes; use `--viser` on the server to see them.

### Wall sequence in one command

Adds `wall1`, moves to `transit.yml`, removes `wall1`, moves to `target.yml`. It stops at the
first failed step and always removes `wall1` on exit.

```bash
./run_wall_sequence.sh
```

The wall's `y` is the target's `y` + 0.1 (read from `target.yml`). Edit the `WALL_*` values at
the top of the script to change its position and size.

### Target from arguments

`move_to_goal.py` takes the right TCP target on the command line (in `right_base`, quaternion
as `--rx --ry --rz --rw`). The transit point and the target are sent as one request. The left
arm holds its pose.

```bash
python move_to_goal.py                        # prints the goals only
python move_to_goal.py --x -0.35 --y -0.708 --z 0.367 \
    --rx 0.315 --ry 0.603 --rz -0.582 --rw -0.446 --auto-execute
python move_to_goal.py --no-set-transition --auto-execute          # straight to the target
python move_to_goal.py --transit-offset 0.15 0.10 0.0 --auto-execute
python move_to_goal.py --r2-joints -1.473 -2.0651 -2.0917 1.2457 -5.9344 -0.3906 --auto-execute
```

| Option | Meaning |
|---|---|
| `--auto-execute` | Send the goals to the server. Without it, the goals are only printed |
| `--set-transition` / `--no-set-transition` | Go through the transit point first (default), or straight to the target |
| `--transit-offset DX DY DZ` | Transit point offset from the target |
| `--r2-joints Q×6` | Adds a last goal at the target position with the orientation of these joints (rad) |
| `--joint-tol` | Allowed difference (rad) between the reached joints and `--r2-joints` |

Run `python move_to_goal.py --help` for all options.

## Checks

```bash
ros2 run tf2_ros tf2_echo right_base right_tcp    # live TCP pose
ros2 topic echo /curobo_planner/status            # server status messages
```

## View the collision spheres

Shows the robot with its collision spheres at the default joint position. It changes no files.

```bash
cd /home/rosi/ZD/curobo
python - <<'EOF'
import time
from curobo.types import ContentPath
from curobo.viewer import ViserVisualizer
viz = ViserVisualizer(content_path=ContentPath(robot_config_file="dual_arm.yml"),
                      connect_port=8081, add_control_frames=False, visualize_robot_spheres=True)
print("open http://localhost:8081  (Ctrl+C to stop)")
while True:
    time.sleep(0.1)
EOF
```

## Test without the real robot

Use four terminals. In each one, run the setup lines above and then `export ROS_DOMAIN_ID=77`,
so nothing can reach the real robot.

```bash
# T1: fake robot (/joint_states and trajectory controllers)
python mock_robot.py

# T2: TF (needed to hold the left arm)
python -c "import yaml; yaml.safe_dump({'robot_state_publisher': {'ros__parameters': {'robot_description': open('/home/rosi/ZD/curobo/curobo/content/assets/robot/dual_arm_description/dual_arm.urdf').read()}}}, open('/tmp/rsp.yaml','w'))"
ros2 run robot_state_publisher robot_state_publisher --ros-args --params-file /tmp/rsp.yaml

# T3: planner server
python planner_server.py --speed 0.5 --viser

# T4: any command from "Terminal 3" above
python send_goal.py --goal-poses transit.yml
```

## Frames and quaternion order

- Poses in the goal files and arguments are in `right_base` (the right arm's UR Base frame).
  The scripts convert them to cuRobo's `world` frame. `right_base` sits at (0.6, -0.15, 0.8)
  in `world`, rotated -90° about Z.
- Goal files and the scripts' printouts use **wxyz** (`qw, qx, qy, qz`).
- `tf2_echo` and `--rx --ry --rz --rw` use **xyzw**. When copying from `tf2_echo` into a goal
  file, move the last number to the front.
- A quaternion with all four signs flipped is the same orientation.

## Notes

- For the first run on the real robot, use `--speed 0.1` and keep the emergency stop within
  reach.
- The first server start after a reboot is slow, because PyTorch's compile cache is in `/tmp`.
  To keep it, add `export TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor` to `~/.bashrc`.
- The topics are `/curobo_planner/goal_poses`, `/curobo_planner/collision_object` and
  `/curobo_planner/status`. Run only one planner server at a time.
