import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from ugv_env import UGVEnv

model = PPO.load("ppo_ugv", device="cpu")
env = UGVEnv()
fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for i, ax in enumerate(axes.flat):
    obs, _ = env.reset(seed=10000 + i)
    path, done = [env.pos.copy()], False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        path.append(env.pos.copy())
        done = terminated or truncated
    for c in env.obstacles:
        ax.add_patch(plt.Circle(c, 0.6, color="gray"))
    ax.plot(*zip(*path))
    ax.plot(*env.goal, "g*", markersize=15)
    ax.set_title("reached" if info["reached"] else "crashed" if info["crash"] else "timeout")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")

plt.tight_layout()
plt.savefig("paths.png")
print("Saved paths.png")