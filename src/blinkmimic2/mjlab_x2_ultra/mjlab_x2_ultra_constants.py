"""Agibot X2 Ultra v1.3.0 (standalone/BMIMIC profile, extended to 31 simulated joints).

Official model: AgibotTech/agibot_x2_urdf@575cc6b, X2_URDF-v1.3.0. The XML and
meshes stay unchanged under STORAGE_ROOT. Nominal pose, Kd and action scale come from
the vendor RL motion_control.yaml (SHA256 07fa8a01...); head Kd=2 comes
from AimDK 0.8.2 py_examples/motocontrol.py JointArea.HEAD. Head action scale
0.25 follows SuperMimic-Reproduced@a0763bb, not a vendor 31-action profile.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from mjlab.actuator import BuiltinMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from blinkmimic2.dr import DomainRandCfg
from blinkmimic2.robot import MotionArrays, RobotSpec
from .torque_response import TorqueResponse

STORAGE_ROOT = Path(os.environ.get("STORAGE_ROOT", "/data/liuminghao"))
ASSET_DIR = STORAGE_ROOT / "assets/agibot-x2/official/x2-ultra-v1.3.0"
MJCF_PATH = str(ASSET_DIR / "x2_ultra.xml")
MOTION_DIR = str(STORAGE_ROOT / "datasets/bones-seed/converted/agibot-x2ultra/npz-50hz")

# Canonical action/NPZ order: vendor actuator order, with head before arms.
X2_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
    "head_yaw_joint", "head_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_yaw_joint", "left_wrist_pitch_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_roll_joint",
)

# SuperMimic-Reproduced@a0763bb tracking subset; the vendor does not define one.
TRACKED_BODIES = (
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_link", "head_pitch_link",
)
FOOT_GEOM_REGEX = r"^(left|right)_foot[0-9]+_collision$"

PD_CONFIG = json.loads(Path(__file__).with_name("pd_config.json").read_text())
CONTROL = json.loads((ASSET_DIR / "control.json").read_text())["joints"]
for pattern, kp in PD_CONFIG["kp_override"].items():
    for name, control in CONTROL.items():
        if re.fullmatch(pattern, name):
            control["kp"] = kp
SOURCE = ET.parse(MJCF_PATH).getroot()
# Original XML motor ctrlrange is ±effort limit; URDF effort values agree.
EFFORT = {m.get("joint"): float(m.get("ctrlrange").split()[1]) for m in SOURCE.findall("actuator/motor")}
assert set(CONTROL) == set(EFFORT) == set(X2_JOINT_NAMES)

X2_ACTUATORS = tuple(
    BuiltinMotorActuatorCfg(
        target_names_expr=(name,),
        effort_limit=EFFORT[name],
    )
    for name in X2_JOINT_NAMES
)


def get_torque_response(num_envs, device, dt):
    return TorqueResponse(X2_JOINT_NAMES, CONTROL,
                          Path(__file__).with_name("torque_response.json"),
                          num_envs, device, dt)


def get_spec() -> mujoco.MjSpec:
    """Adapt the official XML in memory; preserve its geometry and joint physics."""
    root = ET.parse(MJCF_PATH).getroot()
    root.find("compiler").set("meshdir", str(ASSET_DIR / "meshes"))
    root.remove(root.find("actuator"))
    # Original worldbody puts head after arms; actuator/NPZ order puts it before arms.
    torso = next(b for b in root.iter("body") if b.get("name") == "torso_link")
    head = next(b for b in torso.findall("body") if b.get("name") == "head_yaw_link")
    torso.remove(head)
    torso.insert(0, head)
    for body in root.iter("body"):
        name = body.get("name")
        foot_index = 0
        for index, geom in enumerate(body.findall("geom")):
            if geom.get("class") == "collision":
                if name in ("left_ankle_roll_link", "right_ankle_roll_link"):
                    foot_index += 1
                    geom.set("name", f"{name.split('_')[0]}_foot{foot_index}_collision")
                else:
                    geom.set("name", f"{name}_{index}_collision")
            elif geom.get("name") is None:
                geom.set("name", f"{name}_{index}_visual")
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


def get_robot_cfg() -> EntityCfg:
    pelvis = SOURCE.find("worldbody/body")
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=tuple(float(v) for v in pelvis.get("pos").split()),
            joint_pos={n: CONTROL[n]["position"] for n in X2_JOINT_NAMES},
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(actuators=X2_ACTUATORS),
    )


def load_motion(path: str) -> MotionArrays:
    """X2 50 Hz NPZ: root pelvis pose (quaternion wxyz) and canonical 31 joints."""
    with np.load(path) as z:
        assert tuple(z["joint_names"].tolist()) == X2_JOINT_NAMES
        assert z["body_names"][0] == "pelvis"
        return (z["body_pos_w"][:, 0].copy(), z["body_quat_w"][:, 0].copy(),
                z["joint_pos"].copy(), float(z["fps"][0]))


SPEC = RobotSpec(
    name="mjlab_x2_ultra",
    mjcf_path=MJCF_PATH,
    joint_names=X2_JOINT_NAMES,
    tracked_bodies=TRACKED_BODIES,
    default_joint_pos={n: CONTROL[n]["position"] for n in X2_JOINT_NAMES},
    action_scale={n: CONTROL[n]["scale"] for n in X2_JOINT_NAMES},
    com_body="torso_link",
    com_range=((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)),
    robot_cfg=get_robot_cfg,
    torque_response=get_torque_response,
    motion_dir=MOTION_DIR,
    motion_glob="*.npz",
    load_motion=load_motion,
    dr=DomainRandCfg(
        friction_geoms=FOOT_GEOM_REGEX,
        pd_gain_scale=((tuple(range(len(X2_JOINT_NAMES))),
                        tuple(PD_CONFIG["kp_scale_range"]), tuple(PD_CONFIG["kd_scale_range"])),),
    ),
    njmax=1024,
    nconmax=128,
)
