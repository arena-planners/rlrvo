"""rl_rvo_nav wrapper for the arena_planners bridge."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import torch
import torch.nn as nn
from arena_planners.sdk import load_manifest, main_loop
from gymnasium.spaces import Box

from policy_rnn_ac import rnn_ac

_WEIGHTS = pathlib.Path(__file__).parent / "model" / "pre_train_check_point_1000.pt"

_NM: int = 5
_STATE_DIM: int = 6
_RNN_INPUT_DIM: int = 8
_RNN_HIDDEN_DIM: int = 256
_HIDDEN_SIZES_AC: tuple[int, int] = (256, 256)
_HIDDEN_SIZES_V: tuple[int, int] = (256, 256)
_RNN_MODE: str = "biGRU"
_V_MAX: float = 1.5
_W_MAX: float = 1.5
_RADIUS: float = 0.4
_PED_RADIUS: float = 0.2
_NEIGHBOR_REGION: float = 4.0
_GOAL_THRESHOLD: float = 0.2
_CTIME_THRESHOLD: float = 5.0
_ACCELER_VEL: float = 1.0
_TURN_TIME: float = 0.2
_TURN_TOLERANCE: float = 0.1
_MIN_SPEED: float = 0.02

_policy: rnn_ac | None = None
_prev_action: tuple[float, float] = (0.0, 0.0)


def _get_policy() -> rnn_ac:
    global _policy
    if _policy is None:
        obs_space = Box(-np.inf, np.inf, shape=(5,), dtype=np.float32)
        act_space = Box(low=np.array([-1.0, -1.0]), high=np.array([1.0, 1.0]), dtype=np.float32)
        model = rnn_ac(
            obs_space,
            act_space,
            state_dim=_STATE_DIM,
            rnn_input_dim=_RNN_INPUT_DIM,
            rnn_hidden_dim=_RNN_HIDDEN_DIM,
            hidden_sizes_ac=_HIDDEN_SIZES_AC,
            hidden_sizes_v=_HIDDEN_SIZES_V,
            activation=nn.ReLU,
            output_activation=nn.Tanh,
            output_activation_v=nn.Identity,
            use_gpu=False,
            rnn_mode=_RNN_MODE,
        )
        ckpt = torch.load(str(_WEIGHTS), map_location="cpu")
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()
        _policy = model
    return _policy


def _wraptopi(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _collision_time(rel_x: float, rel_y: float, rel_vx: float, rel_vy: float, r: float) -> float:
    a = rel_vx * rel_vx + rel_vy * rel_vy
    b = 2.0 * (rel_x * rel_vx + rel_y * rel_vy)
    c = rel_x * rel_x + rel_y * rel_y - r * r
    if c <= 0.0:
        return 0.0
    disc = b * b - 4.0 * a * c
    if disc <= 0.0:
        return math.inf
    root = math.sqrt(disc)
    return min((t for t in ((-b + root) / (2.0 * a), (-b - root) / (2.0 * a)) if t >= 0.0), default=math.inf)


def _vo_entry(
    x: float,
    y: float,
    vx: float,
    vy: float,
    r: float,
    mx: float,
    my: float,
    mvx: float,
    mvy: float,
    action: tuple[float, float],
    mr: float = _PED_RADIUS,
    ctime_threshold: float = _CTIME_THRESHOLD,
) -> list[float]:
    """Velocity obstacle of one pedestrian for the velocity `action`, a plain VO for one who stands still."""
    rel_x = x - mx
    rel_y = y - my
    dis = math.hypot(rel_x, rel_y)
    angle_mr = math.atan2(my - y, mx - x)
    half_angle = math.asin((r + mr) / max(dis, r + mr))
    left_ori = _wraptopi(angle_mr + half_angle)
    right_ori = _wraptopi(angle_mr - half_angle)
    left = (math.cos(left_ori), math.sin(left_ori))
    right = (math.cos(right_ori), math.sin(right_ori))
    if mvx == 0.0 and mvy == 0.0:
        apex = (mvx, mvy)
        rel_vel = (action[0] - mvx, action[1] - mvy)
    else:
        apex = ((vx + mvx) / 2.0, (vy + mvy) / 2.0)
        rel_vel = (2.0 * action[0] - mvx - vx, 2.0 * action[1] - mvy - vy)
    dx, dy = action[0] - apex[0], action[1] - apex[1]
    exp_time = math.inf
    if left[0] * dy - dx * left[1] <= 0.0 <= right[0] * dy - dx * right[1]:
        exp_time = _collision_time(rel_x, rel_y, *rel_vel, r + mr)
        if exp_time >= ctime_threshold:
            exp_time = math.inf
    return [*apex, *left, *right, dis - mr, 1.0 / (exp_time + 0.2)]


def _to_diff_drive(vx: float, vy: float, theta: float) -> list[float]:
    """The unicycle command the policy's training robot derives from a world-frame velocity."""
    speed = min(math.hypot(vx, vy), _V_MAX)
    if speed <= _MIN_SPEED:
        return [0.0, 0.0]
    err = _wraptopi(math.atan2(vy, vx) - theta)
    omega = 0.0 if abs(err) < _TURN_TOLERANCE else min(err / _TURN_TIME, _W_MAX)
    return [max(speed * math.cos(err), 0.0), omega]


def step(features: dict) -> list[float]:
    global _prev_action
    policy = _get_policy()

    robot_pose = features.get("robot_pose")
    robot_state = features.get("robot_state")
    if robot_pose is None or robot_state is None:
        return [0.0, 0.0]

    px = float(robot_pose[0])
    py = float(robot_pose[1])
    theta = float(robot_pose[2])
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    vx = float(robot_state[2]) * cos_t - float(robot_state[3]) * sin_t
    vy = float(robot_state[2]) * sin_t + float(robot_state[3]) * cos_t

    goal_pose = features.get("goal_pose")
    target: tuple[float, float] | None = None
    if goal_pose is not None and len(goal_pose) >= 2:
        target = (float(goal_pose[0]), float(goal_pose[1]))
    if target is None:
        return [0.0, 0.0]
    gx, gy = target

    dist = math.hypot(gx - px, gy - py)
    des_vx, des_vy = 0.0, 0.0
    if dist > _GOAL_THRESHOLD:
        des_vx = _V_MAX * (gx - px) / dist
        des_vy = _V_MAX * (gy - py) / dist

    propri_obs = np.array([vx, vy, des_vx, des_vy, theta, _RADIUS], dtype=np.float32)

    peds = features.get("pedestrians")
    if peds is None:
        peds = []
    vo_entries: list[list[float]] = []
    for ped in peds:
        mx = float(ped[1])
        my = float(ped[2])
        if not 0.0 < math.hypot(mx - px, my - py) <= _NEIGHBOR_REGION:
            continue
        mvx = float(ped[3]) if len(ped) > 3 else 0.0
        mvy = float(ped[4]) if len(ped) > 4 else 0.0
        vo_entries.append(_vo_entry(px, py, vx, vy, _RADIUS, mx, my, mvx, mvy, _prev_action))

    vo_entries.sort(key=lambda e: (-e[-1], e[-2]), reverse=True)
    vo_entries = vo_entries[-_NM:]

    if not vo_entries:
        exter_obs = np.zeros(_RNN_INPUT_DIM, dtype=np.float32)
    else:
        exter_obs = np.array(vo_entries, dtype=np.float32).flatten()

    obs = np.round(np.concatenate([propri_obs, exter_obs]), 2).astype(np.float32)
    obs_tensor = torch.as_tensor(obs, dtype=torch.float32)

    with torch.no_grad():
        a_inc = np.round(policy.act(obs_tensor, std_factor=1e-5), 2)

    _prev_action = (vx + _ACCELER_VEL * float(a_inc[0]), vy + _ACCELER_VEL * float(a_inc[1]))
    cmd_vx, cmd_vy = (max(-_V_MAX, min(_V_MAX, c)) for c in _prev_action)
    return _to_diff_drive(cmd_vx, cmd_vy, theta)


def on_reset(episode_id: str, initial_state: dict | None) -> None:
    global _prev_action
    _prev_action = (0.0, 0.0)


if __name__ == "__main__":
    manifest = load_manifest(pathlib.Path(__file__).parent / "planner.yaml")
    main_loop(step, manifest=manifest, on_reset=on_reset)
