import random

goal, obstacles = (4, 4), {(1, 1), (2, 3), (3, 1)}
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]  #up, down, left, right

state, total = (0, 0), 0
for step in range(1, 201):
    dr, dc = random.choice(moves)
    r, c = state[0] + dr, state[1] + dc

    if not (0 <= r < 5 and 0 <= c < 5):
        reward = -1                  # wall
    elif (r, c) in obstacles:
        reward = -10                 # Obstacle
    else:
        state = (r, c)
        reward = 10 if state == goal else -1

    total += reward
    if state == goal:
        break

print("Steps":, step, "Total reward:", total)