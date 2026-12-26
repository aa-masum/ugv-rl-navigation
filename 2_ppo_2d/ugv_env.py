import numpy as np
import gymnasium as gym
from gymnasium import spaces

class UGVEnv(gym.Env):
    def __init__(self, penalty=0.2):
        self.penalty = penalty
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)       # speed, turn
        self.observation_space = spaces.Box(-1.0, 1.0, (11,), np.float32)
        self.goal = np.array([9.0, 9.0])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.pos = np.array([1.0, 1.0])
        self.heading = self.np_random.uniform(-np.pi, np.pi)
        self.steps = 0
        self.obstacles = []
        while len(self.obstacles) < 4:
            c = self.np_random.uniform(2.0, 8.0, size=2)
            if np.linalg.norm(c - self.pos) > 1.5 and np.linalg.norm(c - self.goal) > 1.5:
                self.obstacles.append(c)
        return self._obs(), {}

    def _lidar(self):
        angles = self.heading + np.linspace(-np.pi, np.pi, 8, endpoint=False)
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        dist = np.linspace(0.1, 4.0, 40)
        points = self.pos + dirs[:, None, :] * dist[None, :, None]
        hit = ((points < 0) | (points > 10)).any(axis=2)
        for c in self.obstacles:
            hit |= np.linalg.norm(points - c, axis=2) < 0.6
        return np.where(hit.any(axis=1), dist[hit.argmax(axis=1)], 4.0) / 4.0

    def _obs(self):
        d = self.goal - self.pos
        error = np.arctan2(d[1], d[0]) - self.heading
        extra = [min(np.linalg.norm(d) / 15, 1.0), np.sin(error), np.cos(error)]
        return np.concatenate([self._lidar(), extra]).astype(np.float32)

    def step(self, action):
        speed = (float(action[0]) + 1) / 2 * 0.3   # 0 to 0.3 m per step
        self.heading += float(action[1]) * 0.5     # radians per step
        old = np.linalg.norm(self.goal - self.pos)
        self.pos = self.pos + speed * np.array([np.cos(self.heading), np.sin(self.heading)])
        new = np.linalg.norm(self.goal - self.pos)
        self.steps += 1

        reward = (old - new) - 0.05                # progress minus time cost
        clearance = min(np.linalg.norm(self.pos - c) for c in self.obstacles) - 0.8
        if clearance < 0.5:
            reward -= self.penalty * (0.5 - clearance)      # too close to an obstacle

        crash = bool((self.pos < 0.2).any() or (self.pos > 9.8).any() or clearance < 0)
        reached = bool(new < 0.5) and not crash
        if crash:
            reward -= 10
        if reached:
            reward += 10
        truncated = self.steps >= 200
        return self._obs(), float(reward), crash or reached, truncated, {"crash": crash, "reached": reached}