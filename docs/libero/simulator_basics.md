# LIBERO basics: what the robot sees and what an action is

Checked by running LIBERO on its own with random actions:

```bash
source env.sh && source configs/libero/environments/libero_client.env
python scripts/libero/random_action_rollout.py --suite libero_spatial --tasks 0 1 --steps 60
```

It writes camera frames, two videos and a JSON summary to `results/libero_basics/`.

## Running it
- LIBERO comes from OpenPI's git submodule (`third_party/openpi/third_party/libero`) and runs in a Python 3.8
  environment (`scripts/setup/install_libero_client.sh`).
- It runs headless with `MUJOCO_GL=egl`, so no screen is needed. With rendering it does 28 to 33 simulator
  steps per second.
- On first import LIBERO asks where to keep its files. The install script writes `.libero/config.yaml`, and
  `env.sh` points `LIBERO_CONFIG_PATH` at it, so the question never comes up.

## The benchmark
- A **suite** has 10 tasks. In `libero_spatial`, the objects are the same in every task; the bowl to pick must
  be found by its *position* ("pick up the black bowl between the plate and the ramekin and place it on the
  plate"). The other suites: `libero_object` (which object), `libero_goal` (which goal), `libero_10` (long,
  two-step tasks).
- Each task has **50 fixed initial states** (object positions). Trial *i* starts from state *i*, so every
  model sees the same 500 starting scenes.
- An episode ends on **success** (`done=True`) or after the **step limit**: 220 for `libero_spatial` (the
  longest human demonstration takes 193), 280 for object, 300 for goal, 520 for `libero_10`. Before that come
  10 "wait" steps in which the robot does nothing while the objects settle.

## Observation
- `agentview_image`: third-person camera, 256 x 256 x 3.
- `robot0_eye_in_hand_image`: wrist camera, 256 x 256 x 3.
- **The images come out upside down** (left). Both OpenVLA and OpenPI rotate them by 180 degrees (`img[::-1, ::-1]`,
  right) because the training data was stored that way.

  ![Raw camera image](../images/libero_agentview_raw.png) ![Rotated camera image](../images/libero_agentview_rotated.png)

- Robot state: end-effector position (3), orientation as a quaternion (4), gripper finger positions (2), and
  joint angles and speeds (7 each). π0.5 uses an 8-number state: position, orientation as axis-angle (3),
  gripper (2). OpenVLA uses no state, only the third-person image.

## Action
- **7 numbers, each in [-1, 1]**: change in end-effector position (x, y, z), change in orientation (3), and
  the gripper (-1 open, +1 close).
- The controller runs at **20 Hz**, so one action is 50 ms of motion and 220 steps are 11 s.
- The no-op action is `[0, 0, 0, 0, 0, 0, -1]` (stay still, gripper open).
- Random actions do not succeed (0 of 2 episodes).
