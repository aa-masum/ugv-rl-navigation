import random
import torch
import watch

def run_shielded(obstacles, noise):
    pos, last, path = (0, 0), -1, [(0, 0)]
    for _ in range(50):
        x = watch.sense(pos, obstacles, last, set(path))
        for i in range(4):
            if random.random() < noise:
                x[i] = random.choice([0.0, 0.25, 0.5, 0.75, 1.0])
        with torch.no_grad():
            q = watch.net(torch.tensor(x))
        # shield: allow only moves that do not hit anything
        safe = [a for a, (dr, dc) in enumerate(watch.moves)
                if not watch.blocked((pos[0] + dr, pos[1] + dc), obstacles)]
        if not safe:
            break
        a = max(safe, key=lambda i: q[i].item())
        pos, last = (pos[0] + watch.moves[a][0], pos[1] + watch.moves[a][1]), a
        path.append(pos)
        if pos == watch.goal:
            return True
    return False

for noise in [0.0, 0.2, 0.5, 1.0]:
    random.seed(1)
    rng = random.Random(999)
    results = []
    for _ in range(2000):
        obstacles = set(rng.sample(watch.cells, 4))
        if watch.path_exists(obstacles):
            results.append(run_shielded(obstacles, noise))
    print("noise", noise, "| reached goal with shield:",
          round(100 * sum(results) / len(results), 1), "%")