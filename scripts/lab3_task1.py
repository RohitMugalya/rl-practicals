import numpy as np
import mdptoolbox
import matplotlib.pyplot as plt
import random

# -------------------------------
# Grid Parameters
# -------------------------------
rows, cols = 5, 5
num_states = rows * cols

# Shelf (Obstacle) positions
shelves = [(1, 1), (3, 3)]      # Removed (2,2) so the corridor is continuous

# One-way corridor (Left → Right only)
one_way_cells = [(2, 0), (2, 1), (2, 2), (2, 3)]

# Actions
actions = ['up', 'down', 'left', 'right']
num_actions = len(actions)

movement = {
    'up': (-1, 0),
    'down': (1, 0),
    'left': (0, -1),
    'right': (0, 1)
}

# -------------------------------
# Helper Functions
# -------------------------------
def to_index(x, y):
    return x * cols + y


def random_goal():
    possible = [(i, j)
                for i in range(rows)
                for j in range(cols)
                if (i, j) not in shelves]
    return random.choice(possible)


goal = random_goal()
print("Goal Position:", goal)

# -------------------------------
# Transition and Reward Matrices
# -------------------------------
P = [np.zeros((num_states, num_states)) for _ in range(num_actions)]
R = np.zeros((num_states, num_actions))

# -------------------------------
# Build Transition Matrix
# -------------------------------
for action_idx, action in enumerate(actions):

    dx, dy = movement[action]

    for x in range(rows):
        for y in range(cols):

            state = to_index(x, y)

            # Goal State
            if (x, y) == goal:
                P[action_idx][state, state] = 1
                R[state, action_idx] = 10
                continue

            # ---------------------------------
            # One-Way Path Constraint
            # ---------------------------------
            if (x, y) in one_way_cells and action != 'right':
                # Robot cannot move except to the right
                P[action_idx][state, state] = 1
                R[state, action_idx] = -10
                continue

            outcomes = []

            # Intended Move (90%)
            nx, ny = x + dx, y + dy

            if (nx, ny) in shelves or not (0 <= nx < rows and 0 <= ny < cols):
                next_state = state
                reward = -5
            else:
                next_state = to_index(nx, ny)
                reward = -1

            outcomes.append((next_state, 0.9, reward))

            # Unintended Moves (10%)
            other_actions = [a for i, a in enumerate(actions)
                             if i != action_idx]

            for other in other_actions:

                mx, my = movement[other]
                ox, oy = x + mx, y + my

                if (ox, oy) in shelves or not (0 <= ox < rows and 0 <= oy < cols):
                    mis_state = state
                    mis_reward = -5
                else:
                    mis_state = to_index(ox, oy)
                    mis_reward = -1

                outcomes.append((mis_state, 0.1 / 3, mis_reward))

            for s_next, prob, rew in outcomes:
                P[action_idx][state, s_next] += prob
                R[state, action_idx] += prob * rew

# -------------------------------
# Value Iteration
# -------------------------------
vi = mdptoolbox.mdp.ValueIteration(P, R, 0.9)
vi.run()

policy = np.array(vi.policy).reshape(rows, cols)

symbols = {
    0: '↑',
    1: '↓',
    2: '←',
    3: '→'
}

print("\nOptimal Policy:\n")

for i in range(rows):
    row = []

    for j in range(cols):

        if (i, j) == goal:
            row.append(" G ")

        elif (i, j) in shelves:
            row.append(" S ")

        elif (i, j) in one_way_cells:
            row.append("→→")

        else:
            row.append(" " + symbols[policy[i][j]] + " ")

    print(row)

# -------------------------------
# Visualization
# -------------------------------
plt.figure(figsize=(6, 6))

for x in range(rows):
    for y in range(cols):

        if (x, y) == goal:
            plt.text(y, rows - x - 1, 'G',
                     color='green',
                     fontsize=16,
                     ha='center')

        elif (x, y) in shelves:
            plt.text(y, rows - x - 1, 'S',
                     color='red',
                     fontsize=16,
                     ha='center')

        elif (x, y) in one_way_cells:
            plt.text(y, rows - x - 1, '→',
                     color='blue',
                     fontsize=16,
                     ha='center')

        else:
            plt.text(y,
                     rows - x - 1,
                     symbols[policy[x][y]],
                     fontsize=16,
                     ha='center')

plt.xticks(range(cols))
plt.yticks(range(rows))
plt.grid(True)
plt.title("Task 1: One-Way Path (Left → Right Only)")
plt.show()