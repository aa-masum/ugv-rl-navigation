import os
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from ugv_env import UGVEnv

class SmoothEnv(UGVEnv):
    def __init__(self, smooth=0.1):
        super().__init__(penalty=0.2)
        self.smooth = smooth
        self.last_turn = 0.0
        self.observation_space = spaces.Box(-1.0, 1.0, (12,), np.float32)

    def reset(self, seed=None, options=None):
        self.last_turn = 0.0
        return super().reset(seed=seed, options=options)

    def _obs(self):
        return np.append(super()._obs(), self.last_turn).astype(np.float32)

    def step(self, action):
        change = abs(float(action[1]) - self.last_turn)
        self.last_turn = float(action[1])
        obs, reward, terminated, truncated, info = super().step(action)
        info["change"] = change
        return obs, reward - self.smooth * change, terminated, truncated, info

def evaluate(model, n=500):
    env = SmoothEnv()
    reached, changes = 0, []
    for i in range(n):
        obs, _ = env.reset(seed=10000 + i)  # same test maps for every model
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            changes.append(info["change"])
            done = terminated or truncated
        reached += info["reached"]
    return 100 * reached / n, np.mean(changes)

for smooth in [0.0, 0.1]:
    for seed in [0, 1, 2]:
        name = f"ppo_smooth_{smooth}_{seed}"
        if os.path.exists(name):  # fixed: saved files have no .zip
            model = PPO.load(name, device="cpu")
        else:
            print("Training missing model:", name)
            envs = make_vec_env(SmoothEnv, n_envs=8, seed=seed, env_kwargs={"smooth": smooth})
            model = PPO("MlpPolicy", envs, device="cpu", seed=seed)
            model.learn(total_timesteps=500_000)
            model.save(name)
        reached, change = evaluate(model)
        print("smooth", smooth, "seed", seed, "| reached:", reached,
              "% | turn change:", round(float(change), 3))