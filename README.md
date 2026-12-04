# BlinkMimic 2 for Agibot X2 Ultra

Single-GPU whole-body motion tracking for the Agibot X2 Ultra. This branch replaces the G1 robot configuration with `mjlab_x2_ultra`; old G1 checkpoints have incompatible state and action dimensions.

## Robot and version boundary

- Official model: `AgibotTech/agibot_x2_urdf@575cc6b988f976c23550e0db85aa1e5475d3652d`, `X2_URDF-v1.3.0`.
- Control profile: standalone/BMIMIC 29-body-joint RL configuration selected for the old-X2 target, not FOUNDATIONPLUS or the incomplete 25-joint ONNX branch. The vendor files do not define a formal OLD/NEW 25/29 switch.
- Simulation policy: 31 joints = 29 body joints + head yaw/pitch. Head scale 0.25 follows the reference SuperMimic X2 integration.
- AimDK compatibility: v0.8.2 is the reference SDK. Its head-pitch control is disabled, so this 31-action simulation policy is not directly deployable as a 31-action SDK policy.

The robot adapter is `src/blinkmimic2/mjlab_x2_ultra/mjlab_x2_ultra_constants.py`. It reads the official XML and `control.json` from `STORAGE_ROOT`, keeps the source assets unchanged, and adapts the MJCF in memory:

1. create named mjlab torque motors; compute PD followed by the calibrated torque delay and lag at each physics step;
2. preserve each motor's `ctrlrange` as its effort limit;
3. move the head subtree before the arms so qpos follows the canonical action/NPZ order;
4. name the 24 foot collision spheres for friction randomization.

## Calibrated torque response

Each 1 ms physics step computes PD torque, transforms waist pitch/roll into the two motor coordinates,
then applies each drive's measured delay and mixed direct/first-order response before applying joint torque.
Training and evaluation use the same response. Head joints retain immediate PD.
The calibrated configuration is `src/blinkmimic2/mjlab_x2_ultra/torque_response.json`.
Equations, source references, initialization, numerical choices and validation are in
[docs/torque_response.md](docs/torque_response.md).

## Parameter provenance

| Parameter | Value or behavior | Source |
|---|---|---|
| Model, joint limits, inertia, armature, frictionloss, collisions | Official X2 Ultra v1.3.0 | `$STORAGE_ROOT/assets/agibot-x2/official/x2-ultra-v1.3.0/x2_ultra.xml` |
| Root initial position | `(0, 0, 0.68)` m | Official XML `worldbody/pelvis` |
| Body nominal positions, kp/kd, scale | 29-body RL profile; scale 0.25 | `aimdk-extra-x2_rl_deploy-v1.1/.../x2_rl_deploy_controller/config/motion_control.yaml:104-170`; SHA256 `07fa8a0151d14c2b0b9f8659302f96dec21fe3b3921f9dbcaab1150dc1c2e400` |
| Action semantics | `target = nominal + 0.25 * action`; zero target velocity/feedforward effort | `motion_control_node.cc:361-378` |
| Effort limits | Original XML motor `ctrlrange` upper bound | `x2_ultra.xml:277-309`; URDF effort values agree |
| Head kp/kd | yaw/pitch both 20/2 | AimDK 0.8.2 `src/py_examples/py_examples/motocontrol.py:134-139` |
| Head action scale | 0.25 | `SuperMimic-Reproduced@a0763bb`; integration convention, not a vendor 31-action parameter |
| Control/physics period | 20 ms / 1 ms; 20 substeps | Vendor RL policy `dt=0.02`; official XML `timestep=0.001`; `SuperMimic-Reproduced@a0763bb` |
| Flat-foot contact height | ankle-roll origin 0.073 m | Derived from official XML foot spheres: `-min(geom_pos.z - radius) = -(-0.068 - 0.005)`; heuristic for near-flat feet |
| Tracked bodies | 15-body subset including wrist-roll and head-pitch links | `SuperMimic-Reproduced@a0763bb`; not a vendor-defined subset |
| Domain randomization | SuperMimic ranges; friction restricted to named X2 foot geoms | `SuperMimic-Reproduced@a0763bb`, `tracking_env_cfg.py:155-193` |
| Solver capacity | `njmax=1024`, `nconmax=128` | Reference X2 contact probe; integration capacity, not a vendor limit |

At the XML zero configuration, the ankle-roll origins are 0.07805 m high and the lowest sphere bottoms are 0.00505 m above ground. That configuration is slightly above the ground and is not used as the contact threshold.

Reference integration commit:
https://github.com/JamesBridgewater51/SuperMimic-Reproduced/commit/a0763bb0e7193dce0ff660c06d5e3d6f253a2bac

## Setup

Linux x86_64, an NVIDIA GPU with a CUDA 12.8 driver, `uv`, and Git are required.

```bash
uv sync
export STORAGE_ROOT=${STORAGE_ROOT:-/data/liuminghao}
```

The default model and motion paths are:

```text
$STORAGE_ROOT/assets/agibot-x2/official/x2-ultra-v1.3.0/
$STORAGE_ROOT/datasets/bones-seed/converted/agibot-x2ultra/npz-50hz/
```

Each motion NPZ contains `fps`, `joint_pos`, `joint_names`, `body_pos_w`, `body_quat_w`, and `body_names`. The loader reads pelvis position/quaternion (wxyz) and the canonical 31-joint array. No G1 retarget is accepted.

The directory contains 142,220 clips, one NPZ per source CSV. Every row of `manifest.csv` records `input_fps=120.0` and `fps=50.0`. The directory is not physically filtered: `manifest_filtered.csv` marks 129,305 clips `keep=1` and 12,915 `keep=0`. Default training and `eval_full.sh` load all 142,220 clips unless an explicit list is supplied.

## Train and evaluate

```bash
RUN=$STORAGE_ROOT/logs/blinkmimic2/x2-ultra/run_s1
bash scripts/train.sh "$RUN" --seed 1
bash scripts/eval_full.sh "$RUN/policy"
```

Use `--bones_list LIST.txt` to train on a subset. `--bones_lib` accepts either the default per-clip NPZ directory or a packed `lib_all.npz` produced by `tools/prepare_bones.py`.

To convert an X2-retargeted BONES CSV archive instead:

```bash
DATA=$STORAGE_ROOT/datasets/bones-seed/converted/agibot-x2ultra/packed
uv run python tools/prepare_bones.py convert --archive /path/to/x2_retarget.tar.gz --out "$DATA/shards" --workers 12
uv run python tools/prepare_bones.py pack --shards "$DATA/shards" --out "$DATA"
bash scripts/train.sh "$RUN" --bones_lib "$DATA/lib_all.npz" --bones_list "$DATA/keep.txt"
```

The converter resolves joints by name, accepting both `<joint>_dof` and bare joint columns. Missing joints raise an error instead of silently reusing a different robot's columns.

Record and render an existing motion:

```bash
ART=$STORAGE_ROOT/artifacts/blinkmimic2/x2-ultra
mkdir -p "$ART"
uv run python tools/record_clips.py --ckpt "$RUN/policy/ckpt_006500.pt" --clips Idle_Left_001__A017 --out "$ART/traj.npz"
uv run python tools/render_gif.py "$ART/traj.npz" "$ART/idle.gif" --clip Idle_Left_001__A017
```

## Attribution

The learner and original BlinkMimic 2 implementation are by their respective authors. See `CITATION.cff` and `THIRD_PARTY_NOTICES.md` for the SuperMimic, BlinkMimic, InstantTrack, and supermimic_vibed attributions. The X2 integration follows the reference commit above and the official Agibot assets listed in this README.
