import random
import watch  # reuses your model (it also prints the watch.py result first)

clean_sense = watch.sense

for noise in [0.0, 0.2, 0.5, 1.0]:
    def noisy_sense(*args):
        x = clean_sense(*args)
        for i in range(4):  # only the 4 distance readings
            if random.random() < noise:
                x[i] = random.choice([0.0, 0.25, 0.5, 0.75, 1.0])
        return x

    watch.sense = noisy_sense
    random.seed(1)
    rng = random.Random(999)
    solvable, solved, safe = 0, 0, 0
    for _ in range(2000):
        obstacles = set(rng.sample(watch.cells, 4))
        if not watch.path_exists(obstacles):
            continue
        solvable += 1
        path = watch.run(obstacles)
        crashes = sum(a == b for a, b in zip(path, path[1:]))  # did not move = hit something
        if path[-1] == watch.goal:
            solved += 1
            safe += crashes == 0
    print("noise", noise,
          "| reached goal:", round(100 * solved / solvable, 1), "%",
          "| reached without any crash:", round(100 * safe / solvable, 1), "%")