# Lab 6 / Final: follow the signs through the maze

The robot drives forward until the wall in front is close, reads the sign on that wall,
and turns the way the sign says. It stops when it reaches the goal sign.

| Machine | Runs |
|---|---|
| Robot (`loki`, ROS 2 Humble) | bringup + camera, `vlio_node`, `free_space`, `maze_driver` |
| Mac (conda env `ros_humble`) | `classify_sign` (the sign classifier) |

All commands below run from the repo root (`~/cs7785-turtlebot`).

## 1. Install dependencies (once)

**Mac.** ROS comes from the RoboStack conda env `ros_humble`. The classifier needs
scikit-learn at exactly the version the model was saved with (1.9.1), plus joblib. The
Cyclone DDS middleware must be installed so the Mac can talk to the robot:

```bash
conda install -n ros_humble -c conda-forge scikit-learn=1.9.1 joblib
conda install -n ros_humble -c robostack-humble ros-humble-rmw-cyclonedds-cpp
```

OpenCV, numpy, rclpy and the message packages are already part of the env.

**Robot.** Nothing extra is needed for the maze nodes (they use only numpy and standard
ROS messages). Only if you want to run the classifier on the robot instead of the Mac:

```bash
pip install scikit-learn==1.9.1 joblib
```

(apt's `python3-sklearn` is too old to load the model.)

## 2. Build

**Robot** (after every `git pull`):

```bash
git pull
colcon build --packages-skip turtlebot3_gazebo
source install/setup.bash
```

Keep building the same way every time. Switching between `colcon build` and
`colcon build --symlink-install` fails with `failed to create symbolic link ... Is a
directory`; fix that with `rm -rf build install log` and a full rebuild.

**Mac** (only the classifier; the full `src/` has hardware packages that do not build
on macOS):

```bash
conda activate ros_humble
colcon build --packages-select loki_sign_classifier
source install/setup.zsh
```

## 3. Environment (every terminal, both machines)

The Mac and the robot only see each other's topics with the same middleware and domain:

```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=57
```

`ROS_LOCALHOST_ONLY` must be unset. Robot terminals also need
`export TURTLEBOT3_MODEL=burger`.

## 4. Run the maze

**Robot, terminal 1: bringup and camera**

```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=57
export TURTLEBOT3_MODEL=burger
source install/setup.bash
ros2 launch turtlebot3_bringup camera_robot.launch.py
```

**Mac, terminal 1: sign classifier**

```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=57
conda activate ros_humble
source install/setup.zsh
ros2 launch loki_sign_classifier classify_sign.launch.py
```

Wait until it prints `Sign: ...` lines (images are arriving) before starting the robot.

**Robot, terminal 2: local map, free space and controller**

```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=57
export TURTLEBOT3_MODEL=burger
source install/setup.bash
ros2 launch loki_navigate_to_goal maze.launch.py radius:=0.5 max_linear:=0.1
```

The robot starts driving immediately if the front is free. Stop it with Ctrl-C (the
driver sends a stop command on exit). At the goal the controller and the classifier exit
by themselves; restart the classifier before the next run.

### Drive with teleop instead of the controller

Use this to check free space or the classifier without the robot driving itself. It
replaces robot terminal 2 above:

```bash
# Robot, terminal 2 (same exports and source as above)
ros2 launch loki_navigate_to_goal local_map.launch.py radius:=0.5

# Robot, terminal 3 (same exports and source as above)
ros2 run turtlebot3_teleop teleop_keyboard
```

Never run teleop together with `maze.launch.py`: teleop keeps publishing zero commands on
`/cmd_vel`, which override the controller.

## 5. What the robot does

1. **Drive**: forward at `max_linear`, a P controller on yaw holding the heading, until
   `/free_space/front` is false.
2. **Wait**: stop for `sign_wait` (2 s) so the classifier's vote fills with frames of the
   sign.
3. **Turn** by the `/sign_label` vote, with a P controller on yaw (free space is ignored
   while turning):

   | Label | Sign | Action |
   |---|---|---|
   | 0 | empty wall (no votes) | turn right 90° |
   | 1 | left | turn left 90° |
   | 2 | right | turn right 90° |
   | 3 | do not enter | turn 180° |
   | 4 | stop | turn 180° |
   | 5 | goal | stop; `maze_driver` and `classify_sign` exit |

4. After every turn the driver publishes `/sign_reset`, which clears the classifier's
   votes, so each wall is judged only from frames taken after the last turn. Then it
   drives again.

**Classifier vote**: `/sign_label` is the majority of the last 10 sign predictions.
Empty-wall predictions are never votes; they leave the current votes unchanged.

**Free space**: `vlio_node` keeps its last 10 keyframe scans (one per 0.2 m driven or 10°
turned) as a local map on `/local_map`. `free_space` splits the map into four 90° sectors
around the robot (front, left, back, right). A sector is free when
`mean(max(radius - p, 0)) < threshold` over its points, with `p` each point's distance
from the robot centre.

## 6. Parameters

| Launch argument | Default | Meaning |
|---|---|---|
| `radius` | 0.10 | free-space radius (m). Larger stops farther from the wall; 0.10 stops touching it |
| `threshold` | 0.01 | free-space threshold (m) |
| `max_linear` | 0.2 | top forward speed (m/s) |
| `sign_wait` | 2.0 | seconds stopped at a wall before reading the vote |
| `icp` | true | `false` uses wheel odometry only |
| `window_keyframes` | 10 | keyframe scans in the local map |

`maze_driver` also has `kp_angular` (1.5), `max_angular` (1.0 rad/s), `turn_tolerance`
(2°) and `empty_wall_turn` (-90°, negative = right), settable with
`ros2 run loki_navigate_to_goal maze_driver --ros-args -p <name>:=<value>`.
`classify_sign` has `max_rate` (5 Hz) and `vote_window` (10).

## 7. Topics

| Topic | Type | From → to |
|---|---|---|
| `/image_raw/compressed` | `sensor_msgs/CompressedImage` | camera → `classify_sign` |
| `/sign_label` | `std_msgs/Int32` (majority vote) | `classify_sign` → `maze_driver` |
| `/sign_label_raw` | `std_msgs/Int32` (single frame) | `classify_sign` |
| `/vlio_odom` | `nav_msgs/Odometry` (~5 Hz) | `vlio_node` → `free_space`, `maze_driver` |
| `/local_map` | `sensor_msgs/PointCloud2`, `odom` frame, latched | `vlio_node` → `free_space` |
| `/free_space/{front,back,left,right}` | `std_msgs/Bool` | `free_space` → `maze_driver` |
| `/cmd_vel` | `geometry_msgs/Twist` | `maze_driver` → bringup |
| `/sign_reset` | `std_msgs/Empty` | `maze_driver` → `classify_sign` |
| `/maze_done` | `std_msgs/Bool`, latched | `maze_driver` → `classify_sign` |

## 8. Troubleshooting

`maze_driver` logs every state change, and warns every 2 s while it is stopped for a
reason:

| Message | Cause | Check |
|---|---|---|
| `No recent pose; stopped` | no `/vlio_odom` for 1 s: `vlio_node` died or gets no `/scan` / `/odom` | `ros2 node list`, `ros2 topic hz /vlio_odom /scan /odom` |
| `No recent /free_space/front; stopped` | `free_space` not publishing | look for a `[free_space-2]` traceback |
| `No recent /sign_label; waiting for the classifier` | classifier not running or not reaching the robot | `ros2 topic echo /sign_label` on the robot; exports match on both machines |
| `/cmd_vel` all zeros, no warning | another `/cmd_vel` publisher (teleop) | `ros2 topic info /cmd_vel` should show 1 publisher |
| `Package 'loki_sign_classifier' not found` (Mac) | not built, or the terminal was sourced before the build | build, then `source install/setup.zsh` again |

To see the local map, open RViz on `/local_map` (PointCloud2) with fixed frame `odom`.

## 9. Classifier grader (Lab 6 part 1)

From `src/loki_sign_classifier`, in the `ros_humble` env:

```bash
python model_grader.py --data_path <image folder with labels.txt>
```

Labels: 0 empty wall, 1 left, 2 right, 3 do not enter, 4 stop, 5 goal.
