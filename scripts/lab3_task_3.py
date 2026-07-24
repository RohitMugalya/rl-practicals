import numpy as np
import mdptoolbox
import matplotlib.pyplot as plt

# =====================================================
# GRID PARAMETERS
# =====================================================

rows, cols = 5, 5
num_states = rows * cols

# Shelves (Obstacles)
shelves = [(1, 1), (2, 2), (3, 3)]

# Goal Position
goal = (4, 4)

# Actions
actions = ['up', 'down', 'left', 'right']
num_actions = len(actions)

movement = {
    'up': (-1, 0),
    'down': (1, 0),
    'left': (0, -1),
    'right': (0, 1)
}

gamma = 0.9

# =====================================================
# HUMAN MOVEMENT SCHEDULE
# =====================================================

human_schedule = {

    # Top corridor
    0: [(0,1), (0,2), (0,3)],

    # Upper-middle corridor
    1: [(1,1), (1,2), (1,3)],

    # Middle corridor
    2: [(2,1), (2,2), (2,3)],

    # Lower-middle corridor
    3: [(3,1), (3,2), (3,3)],

    # Bottom corridor
    4: [(4,1), (4,2), (4,3)]
}


# =====================================================
# CONVERT (x,y) -> STATE
# =====================================================

def to_index(x, y):
    return x * cols + y


# =====================================================
# BUILD MDP
# =====================================================

def build_mdp(human_positions):

    P = [np.zeros((num_states, num_states)) for _ in range(num_actions)]
    R = np.zeros((num_states, num_actions))

    for action_idx, action in enumerate(actions):

        dx, dy = movement[action]

        for x in range(rows):
            for y in range(cols):

                current_state = to_index(x, y)

                # Goal State
                if (x, y) == goal:
                    P[action_idx][current_state, current_state] = 1
                    R[current_state, action_idx] = 100
                    continue

                outcomes = []

                # Intended move (90%)
                nx = x + dx
                ny = y + dy

                if not (0 <= nx < rows and 0 <= ny < cols):
                    nx, ny = x, y

                if (nx, ny) in shelves:
                    nx, ny = x, y

                next_state = to_index(nx, ny)

                reward = -1

                if (nx, ny) in human_positions:
                    reward = -100

                if (nx, ny) == goal:
                    reward = 100

                outcomes.append((next_state, 0.9, reward))

                # Wrong movements (10%)
                other_actions = [a for i, a in enumerate(actions) if i != action_idx]

                for wrong_action in other_actions:

                    mx, my = movement[wrong_action]

                    wx = x + mx
                    wy = y + my

                    if not (0 <= wx < rows and 0 <= wy < cols):
                        wx, wy = x, y

                    if (wx, wy) in shelves:
                        wx, wy = x, y

                    wrong_state = to_index(wx, wy)

                    reward = -1

                    if (wx, wy) in human_positions:
                        reward = -100

                    if (wx, wy) == goal:
                        reward = 100

                    outcomes.append((wrong_state, 0.1 / 3, reward))

                # Fill Transition Matrix
                for s_next, prob, rew in outcomes:
                    P[action_idx][current_state, s_next] += prob
                    R[current_state, action_idx] += prob * rew

    return P, R


# =====================================================
# PLOT POLICY
# =====================================================

def plot_policy(policy, human_positions, time_step):

    arrows = ['↑', '↓', '←', '→']

    plt.figure(figsize=(6,6))

    for x in range(rows):
        for y in range(cols):

            idx = to_index(x,y)

            if (x,y) == goal:

                plt.text(y,
                         rows-x-1,
                         'G',
                         color='green',
                         fontsize=18,
                         ha='center')

            elif (x,y) in shelves:

                plt.text(y,
                         rows-x-1,
                         'S',
                         color='black',
                         fontsize=18,
                         ha='center')

            elif (x,y) in human_positions:

                plt.text(y,
                         rows-x-1,
                         'H',
                         color='red',
                         fontsize=18,
                         ha='center')

            else:

                plt.text(y,
                         rows-x-1,
                         arrows[policy[idx]],
                         fontsize=16,
                         ha='center')

    plt.xticks(range(cols))
    plt.yticks(range(rows))
    plt.grid(True)
    plt.title(f"Optimal Policy (Time = {time_step})")
    plt.show()


# =====================================================
# MAIN
# =====================================================

for t in range(5):

    humans = human_schedule[t]

    print("=" * 60)
    print("TIME STEP :", t)
    print("Human Zones :", humans)

    P, R = build_mdp(humans)

    vi = mdptoolbox.mdp.ValueIteration(P, R, gamma)
    vi.run()

    policy = np.array(vi.policy).reshape(rows, cols)

    arrows = ['↑', '↓', '←', '→']

    policy_grid = np.array(
        [[arrows[a] for a in row] for row in policy]
    )

    print("\nOptimal Policy Grid:\n")
    print(policy_grid)

    plot_policy(vi.policy, humans, t)