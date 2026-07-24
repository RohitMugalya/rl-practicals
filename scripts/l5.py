import numpy as np
import random
import matplotlib.pyplot as plt

# -----------------------------
# Configuration
# -----------------------------

FLOORS = 5
ACTIONS = ['Stay', 'Up', 'Down']
N_ACTIONS = len(ACTIONS)

ALPHA = 0.1
EPISODES = 10000
MAX_STEPS = 50

# Different parameters
EPSILONS = [0.05, 0.1, 0.3]
GAMMAS = [0.5, 0.9, 0.99]


# -----------------------------
# Helper Functions
# -----------------------------

def choose_action(state, Q, epsilon):
    ef, rf = state

    if random.random() < epsilon:
        return random.randint(0, N_ACTIONS - 1)

    return np.argmax(Q[ef][rf])


def take_action(ef, action):

    if action == 0:
        return ef

    elif action == 1:
        return min(ef + 1, FLOORS - 1)

    else:
        return max(ef - 1, 0)


def reward_function(ef, rf, next_ef):

    if next_ef == rf:
        return 10

    elif abs(next_ef-rf) < abs(ef-rf):
        return 1

    elif abs(next_ef-rf) > abs(ef-rf):
        return -2

    else:
        return -1


results = {}

plt.figure(figsize=(12,7))

# -----------------------------
# Training
# -----------------------------

for epsilon in EPSILONS:

    for gamma in GAMMAS:

        Q = np.zeros((FLOORS, FLOORS, N_ACTIONS))

        rewards = []

        for ep in range(EPISODES):

            ef = random.randint(0, FLOORS-1)
            rf = random.randint(0, FLOORS-1)

            total_reward = 0

            for step in range(MAX_STEPS):

                state = (ef, rf)

                action = choose_action(state, Q, epsilon)

                next_ef = take_action(ef, action)

                reward = reward_function(ef, rf, next_ef)

                total_reward += reward

                Q[ef][rf][action] += ALPHA * (
                        reward +
                        gamma * np.max(Q[next_ef][rf])
                        - Q[ef][rf][action]
                )

                ef = next_ef

                if ef == rf:
                    break

            rewards.append(total_reward)

        label = f"ε={epsilon}, γ={gamma}"
        results[label] = np.mean(rewards[-500:])

        plt.plot(rewards, label=label)

# -----------------------------
# Graph
# -----------------------------

plt.title("Learning Curves for Different ε and γ")
plt.xlabel("Episodes")
plt.ylabel("Total Reward")
plt.legend()
plt.grid()
plt.show()

# -----------------------------
# Comparison Table
# -----------------------------

print("\nPerformance Comparison")
print("-"*45)
print("{:<18} {:>12}".format("Parameters","Avg Reward"))
print("-"*45)

for k,v in results.items():
    print("{:<18} {:>12.2f}".format(k,v))