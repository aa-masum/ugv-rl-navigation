from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from ugv_env import UGVEnv

def evaluate(model, n=500):
    env = UGVEnv()
    reached = crashed = 0
    for i in range(n):
        obs, _ = env.reset(seed=10000 + i)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        reached += info["reached"]
        crashed += info["crash"]
    return 100 * reached / n, 100 * crashed / n

for penalty in [0.0, 0.2]:
    for seed in [0, 1, 2]:
        envs = make_vec_env(UGVEnv, n_envs=8, seed=seed, env_kwargs={"penalty": penalty})
        model = PPO("MlpPolicy", envs, device="cpu", seed=seed)
        model.learn(total_timesteps=500_000)
        reached, crashed = evaluate(model)
        print("penalty", penalty, "seed", seed, "| reached:", reached, "% | crashed:", crashed, "%")