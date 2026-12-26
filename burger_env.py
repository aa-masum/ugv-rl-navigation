import numpy as np
import gymnasium as gym
from gymnasium import spaces

DT, MAX_V, MAX_W = 0.2, 0.22, 1.5        # s, m/s, rad/s
ROBOT_R, OBST_R, RANGE, HALF = 0.11, 0.15, 3.5, 2.0

def sectors(ranges):
    """Ranges over 360 deg (index 0 = front) -> 8 minimum distances, scaled 0..1."""
    r = np.nan_to_num(np.array(ranges, dtype=float), nan=RANGE, posinf=RANGE)
    r[r <= 0] = RANGE
    n = len(r) // 8
    r = np.roll(r, n // 2)
    return np.array([p.min() for p in np.array_split(r, 8)]).clip(0, RANGE) / RANGE

def make_obs(ranges, pos, yaw, goal, last_turn):
    d = goal - pos
    err = np.arctan2(d[1], d[0]) - yaw
    extra = [min(np.linalg.norm(d) / 4, 1.0), np.sin(err), np.cos(err), last_turn]
    return np.concatenate([sectors(ranges), extra]).astype(np.float32)

class BurgerEnv(gym.Env):
    def __init__(self):
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-1.0, 1.0, (12,), np.float32)

    def _free_point(self, others, gap):
        while True:
            p = self.np_random.uniform(-HALF + 0.3, HALF - 0.3, size=2)
            if all(np.linalg.norm(p - o) > gap for o in others):
                return p

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.obstacles = []
        for _ in range(8):
            self.obstacles.append(self._free_point(self.obstacles, 0.7))
        self.obstacles = np.array(self.obstacles)
        self.pos = self._free_point(self.obstacles, 0.45)
        while True:
            self.goal = self._free_point(self.obstacles, 0.45)
            if np.linalg.norm(self.goal - self.pos) > 1.5:
                break
        self.yaw = self.np_random.uniform(-np.pi, np.pi)
        self.last_turn, self.steps = 0.0, 0
        return self._obs(), {}

    def _scan(self):
        a = self.yaw + np.linspace(0, 2 * np.pi, 360, endpoint=False)
        d = np.stack([np.cos(a), np.sin(a)], axis=1)
        safe_d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        walls = ((np.sign(safe_d) * HALF - self.pos) / safe_d).min(axis=1)
        oc = self.obstacles - self.pos
        proj = d @ oc.T
        inside = OBST_R**2 - ((oc**2).sum(axis=1) - proj**2)
        hit = (inside > 0) & (proj > 0)
        t = np.where(hit, proj - np.sqrt(np.maximum(inside, 0)), RANGE)
        return np.minimum(walls, t.min(axis=1)).clip(0.12, RANGE)

    def _obs(self):
        return make_obs(self._scan(), self.pos, self.yaw, self.goal, self.last_turn)

    def step(self, action):
        v = (float(action[0]) + 1) / 2 * MAX_V
        turn = float(action[1])
        change = abs(turn - self.last_turn)
        self.last_turn = turn
        old = np.linalg.norm(self.goal - self.pos)
        self.yaw += turn * MAX_W * DT
        self.pos = self.pos + v * DT * np.array([np.cos(self.yaw), np.sin(self.yaw)])
        new = np.linalg.norm(self.goal - self.pos)
        self.steps += 1

        clearance = np.linalg.norm(self.obstacles - self.pos, axis=1).min() - OBST_R - ROBOT_R
        clearance = min(clearance, HALF - np.abs(self.pos).max() - ROBOT_R)
        crash = bool(clearance < 0)
        reached = bool(new < 0.2) and not crash

        reward = 5 * (old - new) - 0.02 - 0.05 * change
        if clearance < 0.15:
            reward -= 0.5 * (0.15 - clearance)
        reward += 10 * reached - 10 * crash
        truncated = self.steps >= 400
        return self._obs(), float(reward), crash or reached, truncated, {"crash": crash, "reached": reached}