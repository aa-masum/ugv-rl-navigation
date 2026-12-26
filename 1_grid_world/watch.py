import random
import torch
import torch.nn as nn

goal = (4, 4)
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
cells = [(r, c) for r in range(5) for c in range(5) if (r, c) not in [(0, 0), goal]]

net = nn.Sequential(nn.Linear(14, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))
net.load_state_dict(torch.load("best_model_memory.pt"))

def blocked(pos, obstacles):
    r, c = pos
    return not (0 <= r < 5 and 0 <= c < 5) or pos in obstacles

def distance(pos, move, obstacles):
    r, c, free = pos[0] + move[0], pos[1] + move[1], 0
    while not blocked((r, c), obstacles):
        r, c, free = r + move[0], c + move[1], free + 1
    return free / 4

def sense(pos, obstacles, last, visited):
    near = [distance(pos, m, obstacles) for m in moves]
    direction = [float((goal[i] > pos[i]) - (goal[i] < pos[i])) for i in range(2)]
    previous = [float(last == a) for a in range(4)]
    seen = [float((pos[0] + dr, pos[1] + dc) in visited) for dr, dc in moves]
    return near + direction + previous + seen

def run(obstacles):
    pos, last, path = (0, 0), -1, [(0, 0)]
    for _ in range(50):
        with torch.no_grad():
            a = net(torch.tensor(sense(pos, obstacles, last, set(path)))).argmax().item()
        nxt = (pos[0] + moves[a][0], pos[1] + moves[a][1])
        if not blocked(nxt, obstacles):
            pos = nxt
        last = a
        path.append(pos)
        if pos == goal:
            break
    return path

def path_exists(obstacles):
    seen, todo = {(0, 0)}, [(0, 0)]
    while todo:
        r, c = todo.pop()
        for dr, dc in moves:
            n = (r + dr, c + dc)
            if n not in seen and not blocked(n, obstacles):
                seen.add(n)
                todo.append(n)
    return goal in seen

rng = random.Random(999)  # new fixed test maps
solvable, solved, failed = 0, 0, None
for _ in range(2000):
    obstacles = set(rng.sample(cells, 4))
    if not path_exists(obstacles):
        continue
    solvable += 1
    path = run(obstacles)
    if path[-1] == goal:
        solved += 1
    elif failed is None:
        failed = (obstacles, path)

print("Maps with a path:", solvable, "of 2000")
print("Solved among them:", round(100 * solved / solvable, 1), "%")

if failed:
    obstacles, path = failed
    for r in range(5):
        row = ""
        for c in range(5):
            p = (r, c)
            row += " G " if p == goal else " X " if p in obstacles else " * " if p in path else " . "
        print(row)
    print("Last 8 positions:", path[-8:])