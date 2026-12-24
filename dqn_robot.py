import random
from collections import deque
import torch
import torch.nn as nn

goal = (4, 4)
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
cells = [(r, c) for r in range(5) for c in range(5) if (r, c) not in [(0, 0), goal]]

def make_net():
    return nn.Sequential(nn.Linear(14, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))

net, target_net = make_net(), make_net()
target_net.load_state_dict(net.state_dict())
opt = torch.optim.Adam(net.parameters(), lr=3e-4)
memory = deque(maxlen=20000)

def blocked(pos, obstacles):
    r, c = pos
    return not (0 <= r < 5 and 0 <= c < 5) or pos in obstacles

def distance(pos, move, obstacles):
    r, c, free = pos[0] + move[0], pos[1] + move[1], 0
    while not blocked((r, c), obstacles):
        r, c, free = r + move[0], c + move[1], free + 1
    return free / 4  # scale to 0..1

def sense(pos, obstacles, last, visited):
    near = [distance(pos, m, obstacles) for m in moves]
    direction = [float((goal[i] > pos[i]) - (goal[i] < pos[i])) for i in range(2)]
    previous = [float(last == a) for a in range(4)]
    seen = [float((pos[0] + dr, pos[1] + dc) in visited) for dr, dc in moves]
    return near + direction + previous + seen

def learn():
    s, a, r, s2, done = zip(*random.sample(memory, 64))
    q = net(torch.tensor(s)).gather(1, torch.tensor(a).unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        future = target_net(torch.tensor(s2)).max(1).values
        y = torch.tensor(r) + 0.9 * future * (1 - torch.tensor(done))
    loss = nn.functional.smooth_l1_loss(q, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    for t, p in zip(target_net.parameters(), net.parameters()):
        t.data.lerp_(p.data, 0.005)  # soft update

def run_episode(eps, train=True):
    obstacles = set(random.sample(cells, 4))
    pos, last, visited = (0, 0), -1, {(0, 0)}
    for _ in range(50):
        s = sense(pos, obstacles, last, visited)
        if random.random() < eps:
            a = random.randrange(4)
        else:
            with torch.no_grad():
                a = net(torch.tensor(s)).argmax().item()
        nxt = (pos[0] + moves[a][0], pos[1] + moves[a][1])
        if blocked(nxt, obstacles):
            nxt, reward = pos, -10.0
        else:
            reward = 10.0 if nxt == goal else -1.0
        pos, last = nxt, a
        visited.add(pos)
        if train:
            s2 = sense(pos, obstacles, last, visited)
            memory.append((s, a, reward, s2, float(pos == goal)))
            if len(memory) >= 500:
                learn()
        if pos == goal:
            return True
    return False

best = 0
for ep in range(1, 15001):
    eps = max(0.05, 1 - ep / 2000)  # epsilon decay
    run_episode(eps)
    if ep % 500 == 0:
        state = random.getstate()
        random.seed(123)  # same test maps every time
        success = sum(run_episode(0, train=False) for _ in range(500)) / 5
        random.setstate(state)
        print("episode", ep, "success:", success, "%")
        if success > best:
            best = success
            torch.save(net.state_dict(), "best_model_memory.pt")

print("Best success:", best, "%")