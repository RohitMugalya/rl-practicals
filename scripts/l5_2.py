import numpy as np
import random
import matplotlib.pyplot as plt

# -------------------------
# Configuration
# -------------------------

FLOORS = 5

ACTIONS = ['Stay', 'Up', 'Down']
N_ACTIONS = len(ACTIONS)

ALPHA = 0.1
GAMMA = 0.9
EPSILON = 0.1

EPISODES = 10000
MAX_STEPS = 50

Q = np.zeros((FLOORS, FLOORS, N_ACTIONS))

episode_rewards = []


# -------------------------
# Action Selection
# -------------------------

def choose_action(state):

    ef, rf = state

    if random.random() < EPSILON:
        return random.randint(0, N_ACTIONS-1)

    return np.argmax(Q[ef][rf])


# -------------------------
# Take Action
# -------------------------

def take_action(ef, action):

    if action == 0:
        return ef

    elif action == 1:
        return min(ef+1, FLOORS-1)

    else:
        return max(ef-1,0)


# -------------------------
# Modified Reward Function
# -------------------------

def reward_function(ef, rf, next_ef, prev_action, action):

    reward = 0

    # Passenger served
    if next_ef == rf:
        reward += 10

    # Moving closer
    elif abs(next_ef-rf) < abs(ef-rf):
        reward += 2

    # Moving away
    else:
        reward -= 3

    # Idle penalty
    if action == 0 and ef != rf:
        reward -= 2

    # Direction switch penalty
    if prev_action is not None:

        if (prev_action == 1 and action == 2) or \
           (prev_action == 2 and action == 1):

            reward -= 4

    return reward


# -------------------------
# Training
# -------------------------

for episode in range(EPISODES):

    ef = random.randint(0,FLOORS-1)
    rf = random.randint(0,FLOORS-1)

    total_reward = 0

    prev_action = None

    for step in range(MAX_STEPS):

        state = (ef,rf)

        action = choose_action(state)

        next_ef = take_action(ef,action)

        reward = reward_function(
            ef,
            rf,
            next_ef,
            prev_action,
            action
        )

        total_reward += reward

        Q[ef][rf][action] += ALPHA * (

            reward +
            GAMMA*np.max(Q[next_ef][rf]) -
            Q[ef][rf][action]

        )

        prev_action = action

        ef = next_ef

        if ef == rf:
            break

    episode_rewards.append(total_reward)

print("Training Completed")

# -------------------------
# Learned Policy
# -------------------------

print("\nLearned Elevator Policy\n")

for ef in range(FLOORS):

    for rf in range(FLOORS):

        best = np.argmax(Q[ef][rf])

        print(
            f"Elevator={ef}, Request={rf} -> {ACTIONS[best]}"
        )

# -------------------------
# Graph
# -------------------------

plt.plot(episode_rewards)

plt.title("Episode Rewards with Energy Optimization")

plt.xlabel("Episode")

plt.ylabel("Total Reward")

plt.grid()

plt.show()