import random
from collections import defaultdict

goal = (4, 4)
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
cells = [(r, c) for r in range(5) for c in range(5) if (r, c) not in [(0, 0), goal]]
Q = defaultdict(lambda: [0.0] * 4)

def blocked(pos, obstacles):
    r, c = pos
    return not (0 <= r < 5 and 0 <= c < 5) or pos in obstacles

def sense(pos, obstacles):
    # which sides are blocked + which direction the goal is
    near = tuple(blocked((pos[0] + dr, pos[1] + dc), obstacles) for dr, dc in moves)
    direction = (goal[0] > pos[0]) - (goal[0] < pos[0]), (goal[1] > pos[1]) - (goal[1] < pos[1])
    return near + direction

def run_episode(eps, learn=True):
    obstacles = set(random.sample(cells, 4))  # new map every episode
    pos, last = (0, 0), -1                    # changed: remember last action
    for step in range(1, 51):
        s = sense(pos, obstacles) + (last,)   # changed
        a = random.randrange(4) if random.random() < eps else Q[s].index(max(Q[s]))
        nxt = (pos[0] + moves[a][0], pos[1] + moves[a][1])
        if blocked(nxt, obstacles):
            nxt, reward = pos, -10
        else:
            reward = 10 if nxt == goal else -1
        if learn:
            future = 0 if nxt == goal else max(Q[sense(nxt, obstacles) + (a,)])  # changed
            Q[s][a] += 0.1 * (reward + 0.9 * future - Q[s][a])
        pos, last = nxt, a                    # changed
        if pos == goal:
            return True
    return False


def test():
    return sum(run_episode(0, learn=False) for _ in range(1000)) / 10

print("Success before training:", test(), "%")
for _ in range(100000):
    run_episode(0.1)
print("Success after training:", test(), "%")
print("Number of states:", len(Q))