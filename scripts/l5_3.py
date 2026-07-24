import numpy as np
import random
import matplotlib.pyplot as plt

# -------------------------
# Configuration
# -------------------------

FLOORS = 5
TIMES = 2          # 0 = Morning, 1 = Evening

ACTIONS = ['Stay', 'Up', 'Down']
N_ACTIONS = len(ACTIONS)

ALPHA = 0.1
GAMMA = 0.9
EPSILON = 0.1

EPISODES = 10000
MAX_STEPS = 50

# Q Table
# Q[Elevator Floor][Request Floor][Time][Action]

Q = np.zeros((FLOORS, FLOORS, TIMES, N_ACTIONS))

episode_rewards = []

# -------------------------
# Action Selection
# -------------------------

def choose_action(state):

    ef, rf, t = state

    if random.random() < EPSILON:
        return random.randint(0, N_ACTIONS-1)

    return np.argmax(Q[ef][rf][t])

# -------------------------
# Elevator Movement
# -------------------------

def take_action(ef, action):

    if action == 0:
        return ef

    elif action == 1:
        return min(ef+1, FLOORS-1)

    else:
        return max(ef-1,0)

# -------------------------
# Reward Function
# -------------------------

def reward_function(ef, rf, next_ef):

    if next_ef == rf:
        return 10

    elif abs(next_ef-rf) < abs(ef-rf):
        return 1

    elif abs(next_ef-rf) > abs(ef-rf):
        return -2

    else:
        return -1

# -------------------------
# Generate Time-based Requests
# -------------------------

def generate_request(time):

    # Morning Peak
    if time == 0:

        elevator_floor = random.randint(0, FLOORS-1)

        request_floor = 0

    # Evening Peak
    else:

        elevator_floor = random.randint(0, FLOORS-1)

        request_floor = random.randint(1, FLOORS-1)

    return elevator_floor, request_floor

# -------------------------
# Training
# -------------------------

for episode in range(EPISODES):

    time = random.randint(0,1)

    ef, rf = generate_request(time)

    total_reward = 0

    for step in range(MAX_STEPS):

        state = (ef, rf, time)

        action = choose_action(state)

        next_ef = take_action(ef, action)

        reward = reward_function(
            ef,
            rf,
            next_ef
        )

        total_reward += reward

        Q[ef][rf][time][action] += ALPHA * (

            reward +
            GAMMA *
            np.max(Q[next_ef][rf][time]) -
            Q[ef][rf][time][action]

        )

        ef = next_ef

        if ef == rf:
            break

    episode_rewards.append(total_reward)

print("Training Completed")

# -------------------------
# Learned Policy
# -------------------------

print("\nMorning Policy\n")

for ef in range(FLOORS):

    for rf in range(FLOORS):

        best = np.argmax(Q[ef][rf][0])

        print(
            f"Elevator={ef}, Request={rf} -> {ACTIONS[best]}"
        )

print("\nEvening Policy\n")

for ef in range(FLOORS):

    for rf in range(FLOORS):

        best = np.argmax(Q[ef][rf][1])

        print(
            f"Elevator={ef}, Request={rf} -> {ACTIONS[best]}"
        )

# -------------------------
# Graph
# -------------------------

plt.plot(episode_rewards)

plt.title("Episode Rewards with Time-Based Requests")

plt.xlabel("Episodes")

plt.ylabel("Total Reward")

plt.grid()

plt.show()