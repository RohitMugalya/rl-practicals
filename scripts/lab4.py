import numpy as np
import random

# ======================================================
# Smart Ambulance Dispatch using Monte Carlo Control
# ======================================================

GRID_SIZE = 6

# Hospitals
HOSPITALS = [(0, 0), (5, 5), (2, 4)]

# Emergency location
EMERGENCY = (4, 3)

# Dynamic hospital loads (occupied beds)
hospital_load = {
    (0, 0): 8,
    (5, 5): 2,
    (2, 4): 5
}

MAX_LOAD = 10

# Actions
actions = {
    0: (-1, 0),   # Up
    1: (1, 0),    # Down
    2: (0, -1),   # Left
    3: (0, 1)     # Right
}

action_symbols = {
    0: "↑",
    1: "↓",
    2: "←",
    3: "→"
}

alpha = 0.1
gamma = 0.95
epsilon = 0.2

Q = np.zeros((GRID_SIZE, GRID_SIZE, 4))
Returns = {}

# ------------------------------------------------------
# Manhattan Distance
# ------------------------------------------------------
def manhattan(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])


# ------------------------------------------------------
# Reward Function
# ------------------------------------------------------
def hospital_reward(hospital):

    distance = manhattan(EMERGENCY, hospital)

    load = hospital_load[hospital]

    availability = MAX_LOAD - load

    delay_penalty = load * 2

    reward = 100

    reward -= distance * 5

    reward -= delay_penalty

    reward += availability * 3

    return reward


# ------------------------------------------------------
# Choose Best Hospital
# ------------------------------------------------------
def best_hospital():

    rewards = {}

    for h in HOSPITALS:
        rewards[h] = hospital_reward(h)

    best = max(rewards, key=rewards.get)

    return best


TARGET_HOSPITAL = best_hospital()


# ------------------------------------------------------
# Environment Step
# ------------------------------------------------------
def step(state, action):

    r, c = state

    dr, dc = actions[action]

    nr = max(0, min(GRID_SIZE-1, r+dr))
    nc = max(0, min(GRID_SIZE-1, c+dc))

    next_state = (nr, nc)

    reward = -1

    done = False

    if next_state == TARGET_HOSPITAL:
        reward = hospital_reward(TARGET_HOSPITAL)
        done = True

    return next_state, reward, done


# ------------------------------------------------------
# Epsilon Greedy
# ------------------------------------------------------
def choose_action(state):

    if random.random() < epsilon:
        return random.randint(0, 3)

    return np.argmax(Q[state[0], state[1]])


# ------------------------------------------------------
# Generate Episode
# ------------------------------------------------------
def generate_episode():

    state = EMERGENCY

    episode = []

    visited = set()

    for _ in range(100):

        action = choose_action(state)

        next_state, reward, done = step(state, action)

        episode.append((state, action, reward))

        state = next_state

        if done:
            break

        if state in visited:
            break

        visited.add(state)

    return episode


# ------------------------------------------------------
# Monte Carlo Training
# ------------------------------------------------------
episodes = 5000

for ep in range(episodes):

    episode = generate_episode()

    G = 0

    visited = set()

    for t in reversed(range(len(episode))):

        state, action, reward = episode[t]

        G = gamma * G + reward

        if (state, action) not in visited:

            visited.add((state, action))

            if (state, action) not in Returns:
                Returns[(state, action)] = []

            Returns[(state, action)].append(G)

            Q[state[0], state[1], action] = np.mean(Returns[(state, action)])


# ------------------------------------------------------
# Learned Policy
# ------------------------------------------------------
policy = np.empty((GRID_SIZE, GRID_SIZE), dtype=str)

for r in range(GRID_SIZE):

    for c in range(GRID_SIZE):

        if (r, c) in HOSPITALS:
            policy[r, c] = "H"

        elif (r, c) == EMERGENCY:
            policy[r, c] = "E"

        else:
            best_action = np.argmax(Q[r, c])
            policy[r, c] = action_symbols[best_action]


# ------------------------------------------------------
# Results
# ------------------------------------------------------
print("\n🚑 Training Complete: Smart Ambulance Dispatch Policy Learned.\n")

print("Hospital Loads")
for h in HOSPITALS:
    print(f"{h} -> Occupied Beds = {hospital_load[h]}")

print("\nHospital Rewards")
for h in HOSPITALS:
    print(f"{h} -> Reward = {hospital_reward(h):.2f}")

print("\nBest Hospital Chosen:")
print(TARGET_HOSPITAL)

print("\nLearned Ambulance Dispatch Policy\n")

for row in policy:
    print(" ".join(row))

print("\nEmergency Location :", EMERGENCY)

print("Recommended Hospital :", TARGET_HOSPITAL)

print("\nRoute:")

state = EMERGENCY

route = [state]

visited = set()

while state != TARGET_HOSPITAL:

    if state in visited:
        break

    visited.add(state)

    action = np.argmax(Q[state[0], state[1]])

    dr, dc = actions[action]

    nr = max(0, min(GRID_SIZE-1, state[0]+dr))
    nc = max(0, min(GRID_SIZE-1, state[1]+dc))

    state = (nr, nc)

    route.append(state)

print(route)