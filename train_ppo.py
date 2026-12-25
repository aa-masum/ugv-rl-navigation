from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from ugv_env import UGVEnv

def evaluate(model, n=500):
    env = UGVEnv()
    reached = crashed = 0
    for i in range(n):
        obs, _ = env.reset(seed=10000 + i)   # same test maps every time
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        reached += info["reached"]
        crashed += info["crash"]
    print("reached:", 100 * reached / n, "% | crashed:", 100 * crashed / n,
          "% | timeout:", 100 * (n - reached - crashed) / n, "%")

model = PPO("MlpPolicy", make_vec_env(UGVEnv, n_envs=8), device="cpu", seed=0)
print("Before training:")
evaluate(model)
model.learn(total_timesteps=500_000, progress_bar=False)
model.save("ppo_ugv_safe")
print("After training:")
evaluate(model)