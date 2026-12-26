from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from burger_env import BurgerEnv

model = PPO("MlpPolicy", make_vec_env(BurgerEnv, n_envs=8, seed=0), device="cpu", seed=0)
model.learn(total_timesteps=1_000_000)
model.save("ppo_burger")

env, reached, crashed = BurgerEnv(), 0, 0
for i in range(500):
    obs, _ = env.reset(seed=10000 + i)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    reached += info["reached"]
    crashed += info["crash"]
print("reached:", reached / 5, "% | crashed:", crashed / 5,
      "% | timeout:", (500 - reached - crashed) / 5, "%")