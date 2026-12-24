import random

goal, obstacles = (4, 4), {(1, 1), (2, 3), (3, 1)}
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
alpha, gamma, epsilon = 0.1, 0.9, 0.1
Q = {(r, c): [0.0] * 4 for r in range(5) for c in range(5)}

def step_env(state, a):
    r, c = state[0] + moves[a][0], state[1] + moves[a][1]
    if not (0 <= r < 5 and 0 <= c < 5):
        return state, -1           # wall: stay in place
    if (r, c) in obstacles:
        return state, -10          # obstacle: stay in place
    return (r, c), (10 if (r, c) == goal else -1)

def run_episode(eps, learn=True):
    state, total = (0, 0), 0
    for step in range(1, 201):
        if random.random() < eps:
            a = random.randrange(4)                 # exploration
        else:
            a = Q[state].index(max(Q[state]))       # exploitation
        nxt, reward = step_env(state, a)
        if learn:
            target = reward + gamma * max(Q[nxt])
            Q[state][a] += alpha * (target - Q[state][a])
        state, total = nxt, total + reward
        if state == goal:
            break
    return step, total

for eps in [0, 0.1, 0.5]:
    for s in Q:
        Q[s] = [0.0] * 4          # reset and learn from scratch
    returns = [run_episode(eps)[1] for _ in range(1000)]
    print("epsilon", eps,
          "| average training return:", sum(returns) / 1000,
          "| after learning:", run_episode(0, learn=False))

# show the learned policy
arrows = ["↑", "↓", "←", "→"]
for r in range(5):
    row = ""
    for c in range(5):
        if (r, c) == goal:
            row += " G "
        elif (r, c) in obstacles:
            row += " X "
        else:
            row += " " + arrows[Q[(r, c)].index(max(Q[(r, c)]))] + " "
    print(row)

# add a new obstacle on the learned path
obstacles = {(1, 1), (2, 3), (3, 1), (3, 2)}
print("With new obstacle:", run_episode(0, learn=False))

# let the robot learn again
for ep in range(1, 501):
    steps, total = run_episode(0.1)
    if ep in (1, 5, 10, 50, 100, 500):
        print("episode", ep, "steps", steps, "return", total)

print("After relearning:", run_episode(0, learn=False))