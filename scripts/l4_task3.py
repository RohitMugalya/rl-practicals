import numpy as np
import random
import matplotlib.pyplot as plt

# ==========================
# PARAMETERS
# ==========================

GRID_SIZE = 6

START = (0, 0)
PATIENT = (5, 2)

HOSPITALS = {
    (0, 5): 2,
    (5, 5): 8,
    (3, 3): 5
}

ACTIONS = [
    (-1, 0),   # Up
    (1, 0),    # Down
    (0, -1),   # Left
    (0, 1)     # Right
]

ALPHA = 0.1
GAMMA = 0.9
EPSILON = 0.2
EPISODES = 500

Q = {}

# ==========================
# Q TABLE
# ==========================

def get_q(state):
    if state not in Q:
        Q[state] = np.zeros(len(ACTIONS))
    return Q[state]

# ==========================
# VALID MOVE
# ==========================

def valid(pos):
    return 0 <= pos[0] < GRID_SIZE and 0 <= pos[1] < GRID_SIZE

# ==========================
# ACTION SELECTION
# ==========================

def choose_action(state):

    if random.random() < EPSILON:
        return random.randint(0, len(ACTIONS)-1)

    return np.argmax(get_q(state))

# ==========================
# UPDATE HOSPITAL OCCUPANCY
# ==========================

def update_hospital_load():

    for h in HOSPITALS:

        change = random.choice([-1, 0, 1])

        HOSPITALS[h] += change

        HOSPITALS[h] = max(0, min(10, HOSPITALS[h]))

# ==========================
# SELECT BEST HOSPITAL
# ==========================

def best_hospital():

    best = None
    best_score = float("inf")

    for h, load in HOSPITALS.items():

        distance = abs(PATIENT[0]-h[0]) + abs(PATIENT[1]-h[1])

        score = distance + load

        if score < best_score:

            best_score = score
            best = h

    return best

# ==========================
# TRAINING
# ==========================

episode_rewards = []

for episode in range(EPISODES):

    update_hospital_load()

    hospital = best_hospital()

    total_reward = 0

    # -----------------------
    # START -> PATIENT
    # -----------------------

    state = START

    while state != PATIENT:

        action = choose_action(state)

        move = ACTIONS[action]

        nxt = (state[0] + move[0], state[1] + move[1])

        if not valid(nxt):
            nxt = state

        reward = -1

        if nxt == PATIENT:
            reward = 50

        old = get_q(state)[action]

        future = np.max(get_q(nxt))

        get_q(state)[action] = old + ALPHA * (reward + GAMMA * future - old)

        total_reward += reward

        state = nxt

    # -----------------------
    # PATIENT -> HOSPITAL
    # -----------------------

    while state != hospital:

        action = choose_action(state)

        move = ACTIONS[action]

        nxt = (state[0] + move[0], state[1] + move[1])

        if not valid(nxt):
            nxt = state

        reward = -1

        if nxt == hospital:

            reward = 100

            # Delay penalty
            if HOSPITALS[hospital] >= 8:
                reward -= 60

        old = get_q(state)[action]

        future = np.max(get_q(nxt))

        get_q(state)[action] = old + ALPHA * (reward + GAMMA * future - old)

        total_reward += reward

        state = nxt

    episode_rewards.append(total_reward)

# ==========================
# TEST POLICY
# ==========================

print("\nTraining Finished\n")

print("Current Hospital Occupancy")

for h, l in HOSPITALS.items():
    print(h, "->", l, "beds occupied")

selected = best_hospital()

print("\nSelected Hospital:", selected)

# ==========================
# PRINT PATH
# ==========================

print("\nOptimal Path")

# ---------- START -> PATIENT ----------

state = START
visited = set()

while True:

    print(state, end="")

    if state == PATIENT:
        break

    print(" -> ", end="")

    visited.add(state)

    action = np.argmax(get_q(state))

    move = ACTIONS[action]

    nxt = (state[0] + move[0], state[1] + move[1])

    if not valid(nxt) or nxt in visited:
        print("\nPolicy entered a loop before reaching patient.")
        break

    state = nxt

# ---------- PATIENT -> HOSPITAL ----------

if state == PATIENT:

    visited.clear()

    while state != selected:

        print(" -> ", end="")

        visited.add(state)

        action = np.argmax(get_q(state))

        move = ACTIONS[action]

        nxt = (state[0] + move[0], state[1] + move[1])

        if not valid(nxt) or nxt in visited:
            print("\nPolicy entered a loop before reaching hospital.")
            break

        state = nxt

        print(state, end="")

print()

# ==========================
# LEARNING CURVE
# ==========================

plt.figure(figsize=(8,4))

plt.plot(episode_rewards)

plt.title("Learning Curve")

plt.xlabel("Episode")

plt.ylabel("Reward")

plt.grid(True)

plt.show()

# ==========================
# HOSPITAL OCCUPANCY GRAPH
# ==========================

plt.figure(figsize=(6,4))

plt.bar(
    [str(h) for h in HOSPITALS.keys()],
    list(HOSPITALS.values())
)

plt.title("Current Hospital Occupancy")

plt.xlabel("Hospitals")

plt.ylabel("Occupied Beds")

plt.grid(axis="y")

plt.show()