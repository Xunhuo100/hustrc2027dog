import math

import torch


DECK_Z = 0.10
PLATFORM_WIDTH = 1.0
START_X = -0.65
PHYSICS_DT = 0.002
SUBSTEPS = 10
EPISODE_STEPS = 600
WHEEL_SPEED = 12.0
TURN_SPEED = 10.2
TRIM_SPEED = 1.2
DIFFERENTIAL_WHEEL_MAPPING = "differential"
TURN_PRIORITY_WHEEL_MAPPING = "turn_priority"
SUPPORTED_WHEEL_MAPPINGS = (DIFFERENTIAL_WHEEL_MAPPING, TURN_PRIORITY_WHEEL_MAPPING)
WHEEL_DIRECTIONS = (-1.0, 1.0, -1.0, 1.0)
LEG_RANGE = 0.22

# Reference pose fitted to four wheel contacts in the supplied preview model.
# Values are hip, thigh and crank angles. The XML constraints drive shank and rod.
STANCE = {
    "right_3": (-0.990902, 0.923339, -0.404686),
    "left_3": (0.990464, -1.297010, 0.371642),
    "right_4": (-0.990903, 1.296925, -0.371347),
    "left_4": (0.990464, -0.923534, 0.404971),
}
LEGS = ("right_3", "left_3", "right_4", "left_4")
LEG_JOINTS = tuple(prefix + "_" + joint + "_joint" for prefix in LEGS
                   for joint in ("hip", "thigh", "crank"))
WHEEL_JOINTS = tuple(prefix + "_wheel_joint" for prefix in LEGS)
INITIAL_POLICY_STD = (0.12,) * len(LEG_JOINTS) + (0.18, 0.20, 0.08, 0.08)


def validate_hip_inward_offset(offset):
    if not math.isfinite(offset) or offset < 0.:
        raise ValueError("hip inward offset must be finite and nonnegative")


def hip_inward_offset_from_checkpoint(checkpoint):
    offset = float(checkpoint.get("hip_inward_offset_rad", 0.))
    validate_hip_inward_offset(offset)
    return offset


def apply_hip_inward_offset(leg: torch.Tensor, offset: float) -> torch.Tensor:
    """Apply the mirrored post-tanh hip bias in radians using the shared joint limits."""
    if offset == 0.:
        return leg
    adjusted = leg.clone()
    adjusted[..., 0:12:6] = (leg[..., 0:12:6] - offset).clamp(-1.32645023, 0.)
    adjusted[..., 3:12:6] = (leg[..., 3:12:6] + offset).clamp(0., 1.32645023)
    return adjusted


def wheel_settings_from_checkpoint(checkpoint):
    mapping = checkpoint.get("wheel_mapping")
    if mapping is not None and mapping not in SUPPORTED_WHEEL_MAPPINGS:
        raise ValueError(f"unsupported wheel mapping in checkpoint: {mapping}")
    speed = float(checkpoint.get("max_wheel_speed_rad_s", WHEEL_SPEED))
    validate_wheel_speed(speed, turn_priority=mapping == TURN_PRIORITY_WHEEL_MAPPING)
    return mapping, speed


def validate_wheel_speed(speed, *, turn_priority=False):
    minimum = TRIM_SPEED if turn_priority else 0.
    if not math.isfinite(speed) or speed <= minimum:
        raise ValueError(f"wheel speed must be finite and greater than {minimum} rad/s")


def wheel_speeds_from_actions(wheel_actions, *, legacy=False, max_wheel_speed=WHEEL_SPEED,
                              turn_priority=False):
    """Map tanh-squashed wheel actions [..., 4] to wheel angular velocity targets."""
    scale = 1. if turn_priority else max_wheel_speed
    direction = wheel_actions.new_tensor([scale * sign for sign in WHEEL_DIRECTIONS])
    return map_wheel_speeds(wheel_actions, direction, legacy, max_wheel_speed, turn_priority,
                            TURN_SPEED, TRIM_SPEED)


def map_wheel_speeds(wheel_actions: torch.Tensor, direction: torch.Tensor, legacy: bool,
                     max_wheel_speed: float, turn_priority: bool, turn_limit: float,
                     trim_limit: float) -> torch.Tensor:
    if turn_priority:
        fwd, turn, trim_right, trim_left = wheel_actions.unbind(-1)
        fwd = (0.5 + 0.5 * fwd) * (max_wheel_speed - trim_limit)
        turn = turn_limit * turn
        trim_right = trim_limit * trim_right
        trim_left = trim_limit * trim_left
        trim_max = torch.maximum(trim_right.abs(), trim_left.abs())
        fwd_cap = (max_wheel_speed - turn.abs() - trim_max).clamp_min(0.)
        fwd = torch.minimum(fwd, fwd_cap)
        right, left = fwd + turn, fwd - turn
        speeds = torch.stack((right + trim_right, left + trim_left,
                              right - trim_right, left - trim_left), dim=-1)
        return speeds.clamp(-max_wheel_speed, max_wheel_speed) * direction
    if not legacy:
        fwd, turn, trim_right, trim_left = wheel_actions.unbind(-1)
        fwd = 0.45 + 0.45 * fwd
        turn = 0.85 * turn
        trim_right = 0.10 * trim_right
        trim_left = 0.10 * trim_left
        right, left = fwd + turn, fwd - turn
        wheel_actions = torch.stack(
            (right + trim_right, left + trim_left, right - trim_right, left - trim_left),
            dim=-1,
        )
    return wheel_actions.clamp(-1.0, 1.0) * direction
