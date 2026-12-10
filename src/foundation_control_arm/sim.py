"""A MuJoCo stand-in for the real arm: same tools, simulated physics and cameras.

The scene is built from the same URDF the inverse kinematics uses, so a move_gripper_to
target lands in the same place in the simulation as in the IK model.
"""

import math
import time
from typing import Any

import mujoco
import numpy as np

from . import JOINTS, Arm
from .cartesian import URDF_PATH

TIMESTEP_S = 0.002  # physics step; 500 steps make one simulated second
IMAGE_SIZE = (640, 480)  # same as the real cameras

# Rough stand-ins for an STS3215 servo. They decide how fast and how hard the simulated arm
# moves, and are not measured from the real motors.
MOTOR_KP = 50.0  # N·m of push per radian of position error
MOTOR_MAX_TORQUE = 3.0  # N·m
JOINT_DAMPING = 0.6
JOINT_ARMATURE = 0.028  # inertia of the motor's own rotor and gears
JOINT_FRICTION = 0.05

CUBE_HALF_M = 0.0125  # 2.5 cm cubes
CUBES = {  # name: (colour, x, y) in metres, in the URDF base frame
    "red_cube": ((0.85, 0.15, 0.15, 1), 0.22, 0.08),
    "green_cube": ((0.15, 0.65, 0.25, 1), 0.26, -0.02),
    "blue_cube": ((0.15, 0.35, 0.85, 1), 0.20, -0.10),
}
TARGET_XY_M = (0.14, 0.16)  # a flat yellow square to drop things on
GRIP_FRICTION = [1.5, 0.01, 0.0001]

# The two printed parts that carry the jaws, and where (metres along the gripper link's z axis)
# each one's finger starts. See _split_jaw_collisions.
JAW_MESHES = ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1")
FINGER_START_Z_M = -0.045


def build_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(URDF_PATH))
    spec.compiler.discardvisual = False
    spec.option.timestep = TIMESTEP_S
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # Friction settings that keep a pinched object from creeping out of the jaws.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    # The base is fused into the world, and its collision shape overlaps the shoulder's.
    spec.add_exclude(bodyname1="world", bodyname2="shoulder_link")
    _split_jaw_collisions(spec)

    for joint in spec.joints:
        joint.damping = [JOINT_DAMPING, 0, 0]  # MuJoCo 4 takes polynomial terms; first is linear
        joint.armature = JOINT_ARMATURE
        joint.frictionloss = JOINT_FRICTION
        # A position actuator behaves like a servo: it pushes the joint towards a target angle.
        actuator = spec.add_actuator(name=joint.name, target=joint.name)
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        actuator.set_to_position(kp=MOTOR_KP)
        actuator.ctrlrange = joint.range  # setting a range also switches the limit on
        actuator.forcerange = [-MOTOR_MAX_TORQUE, MOTOR_MAX_TORQUE]

    world = spec.worldbody
    world.add_light(pos=[0.2, 0, 1.0], dir=[0, 0, -1], diffuse=[0.5, 0.5, 0.5])
    world.add_light(pos=[-0.3, 0.4, 0.6], dir=[0.4, -0.5, -0.7], diffuse=[0.2, 0.2, 0.2])
    world.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[1, 1, 0.01],
        rgba=[0.55, 0.52, 0.48, 1],
        friction=[1.0, 0.005, 0.0001],
    )
    world.add_geom(
        name="target",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.04, 0.04, 0.0005],
        pos=[*TARGET_XY_M, 0.0005],
        rgba=[0.95, 0.8, 0.1, 1],
        contype=0,  # visual only: nothing collides with it
        conaffinity=0,
    )
    for name, (colour, x, y) in CUBES.items():
        cube = world.add_body(name=name, pos=[x, y, CUBE_HALF_M])
        cube.add_freejoint()
        cube.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[CUBE_HALF_M] * 3,
            rgba=colour,
            mass=0.02,
            friction=GRIP_FRICTION,
            condim=4,  # also resist twisting, so a pinched cube does not spin out
        )

    # A MuJoCo camera looks along its own -z axis, with +y up in the image.
    world.add_camera(name="top", pos=[0.2, 0, 0.65], fovy=60)  # straight down on the workspace
    gripper = spec.body("gripper_link")
    gripper.add_camera(name="wrist", pos=[0.0, 0.0, 0.0], fovy=75)  # placed in _aim_wrist_camera
    _aim_wrist_camera(gripper.cameras[-1])
    return spec.compile()


def _split_jaw_collisions(spec: mujoco.MjSpec) -> None:
    """Give each jaw part two collision shapes, body and finger, instead of one.

    MuJoCo collides with the convex hull of a mesh: the shape you get by shrink-wrapping it.
    Wrapped as one piece, the gripper body plus its finger becomes a wedge that fills the gap
    between the jaws, so nothing can be grasped. Wrapped separately, the gap stays open.
    """
    jaw_geoms = [geom for geom in spec.geoms if geom.meshname in JAW_MESHES]
    for geom in jaw_geoms:
        geom.name = f"{geom.meshname}_visual"  # URDF geoms are unnamed; we look them up below
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # all joints at 0, where the two fingers are parallel
    gripper = data.body("gripper_link")
    for geom in jaw_geoms:
        compiled = model.geom(geom.name)
        mesh = model.mesh(geom.meshname)
        start = mesh.vertadr[0]
        vertices = model.mesh_vert[start : start + mesh.vertnum[0]]
        in_world = data.geom_xpos[compiled.id] + vertices @ data.geom_xmat[compiled.id].reshape(3, 3).T
        height = (in_world - gripper.xpos) @ gripper.xmat.reshape(3, 3)[:, 2]
        body = data.body(compiled.bodyid[0])
        in_body = (in_world - body.xpos) @ body.xmat.reshape(3, 3)
        for part, keep in (("body", height >= FINGER_START_Z_M), ("finger", height < FINGER_START_Z_M)):
            name = f"{geom.meshname}_{part}"
            spec.add_mesh(name=name, uservert=in_body[keep].flatten())
            geom.parent.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=name,
                group=3,  # collision only: the renderer does not draw this group
                friction=GRIP_FRICTION,
                condim=4,
            )
        geom.contype = 0  # the original mesh is now for looks only
        geom.conaffinity = 0


def _aim_wrist_camera(camera: Any) -> None:
    """Mount the camera behind the jaws, looking past them at what the gripper is about to grab.

    In the gripper link's frame the jaws point along -z. The real camera's exact mount is not
    in the URDF, so this placement is an estimate.
    """
    position = np.array([0.0, -0.06, 0.0])
    look_at = np.array([0.0, 0.0, -0.11])
    backward = (position - look_at) / np.linalg.norm(position - look_at)  # camera +z
    right = np.cross([0.0, -1.0, 0.0], backward)
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([right, up, backward]).flatten())
    camera.pos = position
    camera.quat = quat


class SimArm(Arm):
    """The arm in MuJoCo. Moving, waiting and observing come from Arm: this class only
    provides the hardware methods, backed by the simulator instead of real motors."""

    def __init__(self, viewer: bool = False):
        super().__init__(["top", "wrist"])
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=IMAGE_SIZE[1], width=IMAGE_SIZE[0])
        # Where each joint's angle lives in the simulator's state, and its range in radians.
        self.qpos_index = {j: self.model.joint(j).qposadr[0] for j in JOINTS}
        self.actuator_index = {j: self.model.actuator(j).id for j in JOINTS}
        self.joint_range = {j: tuple(self.model.joint(j).range) for j in JOINTS}

        self.viewer = None
        if viewer:
            from mujoco import viewer as mujoco_viewer  # a window; macOS needs `mjpython`

            self.viewer = mujoco_viewer.launch_passive(self.model, self.data)
        # Start folded up like a resting arm, gripper open, and let everything settle.
        rest = {"shoulder_pan": 0, "shoulder_lift": -90, "elbow_flex": 90, "wrist_flex": 30,
                "wrist_roll": 0, "gripper": 50}  # fmt: skip
        for joint, value in rest.items():
            self.data.qpos[self.qpos_index[joint]] = self._to_sim(joint, value)
        self.send(rest)
        self.wait(0.5)

    # The tools speak degrees (gripper: 0 to 100); MuJoCo speaks radians.
    def _to_sim(self, joint: str, value: float) -> float:
        low, high = self.joint_range[joint]
        if joint == "gripper":
            return low + (high - low) * min(max(value, 0.0), 100.0) / 100
        return min(max(math.radians(value), low), high)

    def _from_sim(self, joint: str, radians: float) -> float:
        if joint == "gripper":
            low, high = self.joint_range[joint]
            return (radians - low) / (high - low) * 100
        return math.degrees(radians)

    def now(self) -> float:
        return self.data.time  # simulated seconds, not the wall clock

    def wait(self, seconds: float) -> None:
        """Advance the physics by `seconds` of simulated time."""
        start = time.monotonic()
        for _ in range(round(seconds / TIMESTEP_S)):
            mujoco.mj_step(self.model, self.data)
        if self.viewer is not None:
            self.viewer.sync()
            time.sleep(max(0.0, seconds - (time.monotonic() - start)))  # play at real speed

    def positions(self) -> dict[str, float]:
        return {j: float(self._from_sim(j, self.data.qpos[i])) for j, i in self.qpos_index.items()}

    def joint_range_deg(self, joint: str) -> tuple[float, float]:
        low, high = self.joint_range[joint]
        return math.degrees(low), math.degrees(high)

    def send(self, waypoint: dict[str, float]) -> None:
        for joint, value in waypoint.items():
            self.data.ctrl[self.actuator_index[joint]] = self._to_sim(joint, value)

    def read(self) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        self.wait(0.2)  # let the arm and any released object come to rest before the photo
        frames = {}
        for name in self.camera_names:
            self.renderer.update_scene(self.data, camera=name)
            frames[name] = self.renderer.render()
        return self.positions(), frames

    def close(self) -> None:
        self.renderer.close()
        if self.viewer is not None:
            self.viewer.close()
