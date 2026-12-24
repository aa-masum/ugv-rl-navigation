import random

goal, obstacles = (4, 4), {(1, 1), (2, 3), (3, 1)}
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]

def run_episode():
    state, total = (0, 0), 0
    for step in range(1, 201):
        dr, dc = random.choice(moves)
        r, c = state[0] + dr, state[1] + dc

        if not (0 <= r < 5 and 0 <= c < 5):
            reward = -1
        elif (r, c) in obstacles:
            reward = -10
        else:
            state = (r, c)
            reward = 10 if state == goal else -1

        total += reward
        if state == goal:
            break
    return step, total, state == goal

results = [run_episode() for _ in range(1000)]
print("Average steps:", sum(r[0] for r in results) / 1000)
print("Average return:", sum(r[1] for r in results) / 1000)
print("Success rate:", sum(r[2] for r in results) / 10, "%")