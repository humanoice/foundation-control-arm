"""Cartesian control for the SO-101: gripper-tip position <-> joint angles.

Coordinates are in centimetres, in a frame fixed to the arm's base:
  origin  on the table plane, directly below the shoulder-pan rotation axis
  +x      forward (the way the arm points when shoulder_pan is 0)
  +y      to the arm's left
  +z      up
Pitch is how far the gripper points below horizontal: 0 = level, 90 = straight down.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lerobot.model.kinematics import RobotKinematics

URDF_PATH = Path(__file__).parent / "so101" / "so101_new_calib.urdf"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

PAN_AXIS_X_M = 0.0388353  # the pan axis sits this far in front of the URDF base origin
GOOD_ERROR_CM = 0.3  # stop searching once a solution is this close in position...
GOOD_PITCH_ERROR_DEG = 3.0  # ...and in pitch
PITCH_DEG_PER_CM = 10.0  # trade-off when both cannot be met: this much pitch error = 1 cm
MAX_ERROR_CM = 1.5  # a target every solution misses by more than this counts as unreachable
REACH_CM = 35  # roughly how far the gripper tip gets from the origin with the arm stretched out
SOLVE_ROUNDS = 30  # each round is a handful of Newton steps inside LeRobot's solver


class UnreachableError(ValueError):
    pass


@dataclass
class Pose:
    x: float
    y: float
    z: float
    pitch: float

    def __str__(self) -> str:
        return f"x={self.x:.1f}, y={self.y:.1f}, z={self.z:.1f} cm, pitch={self.pitch:.0f} deg"


class Cartesian:
    def __init__(self) -> None:
        self.kinematics = RobotKinematics(str(URDF_PATH), "gripper_frame_link", ARM_JOINTS)

    def pose(self, joints: dict[str, float]) -> Pose:
        """Where the gripper tip is for the given joint angles (degrees)."""
        transform = self.kinematics.forward_kinematics(np.array([joints[j] for j in ARM_JOINTS]))
        approach = transform[:3, 2]  # the gripper frame's z axis points out of the gripper
        return Pose(
            x=(transform[0, 3] - PAN_AXIS_X_M) * 100,
            y=transform[1, 3] * 100,
            z=transform[2, 3] * 100,
            pitch=math.degrees(math.asin(max(-1.0, min(1.0, -approach[2])))),
        )

    def solve(
        self, current: dict[str, float], x: float, y: float, z: float, pitch: float | None = None
    ) -> dict[str, float]:
        """Joint angles (degrees) that put the gripper tip at (x, y, z) cm.

        `pitch` defaults to the current pitch. It is a soft preference: position wins when the
        arm cannot reach the point at that angle. wrist_roll is passed through unchanged.
        """
        if pitch is None:
            pitch = self.pose(current).pitch
        target = self._target_transform(x, y, z, pitch, current["wrist_roll"])

        pan = -math.degrees(math.atan2(y, x))
        roll = current["wrist_roll"]
        seeds = [
            np.array([current[j] for j in ARM_JOINTS]),
            # Fallback starting poses facing the target, for when the current pose is a bad start.
            np.array([pan, -45.0, 45.0, pitch, roll]),  # elbow up
            np.array([pan, 0.0, 0.0, pitch, roll]),  # stretched out
            np.array([pan, -90.0, 90.0, pitch, roll]),  # folded back
        ]
        # Search start poses and pitch strengths; stop early on a solution that is on target in
        # both position and pitch. Otherwise keep every solution that reaches the position and
        # return the best trade-off, counting 10 degrees of pitch error like 1 cm of miss.
        reaching: list[tuple[float, dict[str, float]]] = []
        for orientation_weight in (0.1, 0.01, 0.0):
            for seed in seeds:
                joints = seed
                for _ in range(SOLVE_ROUNDS):
                    joints = self.kinematics.inverse_kinematics(
                        joints, target, orientation_weight=orientation_weight
                    )
                solution = dict(zip(ARM_JOINTS, (float(v) for v in joints), strict=True))
                solution["wrist_roll"] = roll
                reached = self.pose(solution)
                error = math.dist((reached.x, reached.y, reached.z), (x, y, z))
                pitch_error = abs(reached.pitch - pitch)
                if error <= GOOD_ERROR_CM and pitch_error <= GOOD_PITCH_ERROR_DEG:
                    return solution
                if error <= MAX_ERROR_CM:
                    reaching.append((error + pitch_error / PITCH_DEG_PER_CM, solution))

        if reaching:
            return min(reaching, key=lambda candidate: candidate[0])[1]
        raise UnreachableError(
            f"({x:.1f}, {y:.1f}, {z:.1f}) cm is out of reach. The gripper tip reaches about "
            f"{REACH_CM} cm from the origin when the arm is stretched out, less when it must "
            f"point steeply down."
        )

    def _target_transform(self, x: float, y: float, z: float, pitch: float, roll: float) -> np.ndarray:
        yaw = math.atan2(y, x)
        p = math.radians(pitch)
        approach = np.array([math.cos(p) * math.cos(yaw), math.cos(p) * math.sin(yaw), -math.sin(p)])
        left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        down = np.cross(left, approach)
        # A positive wrist_roll joint angle turns the gripper frame the negative way about its z.
        r = -math.radians(roll)
        x_axis = math.cos(r) * down + math.sin(r) * left
        y_axis = -math.sin(r) * down + math.cos(r) * left
        transform = np.eye(4)
        transform[:3, 0] = x_axis
        transform[:3, 1] = y_axis
        transform[:3, 2] = approach
        transform[:3, 3] = [x / 100 + PAN_AXIS_X_M, y / 100, z / 100]
        return transform
