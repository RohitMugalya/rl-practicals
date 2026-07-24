import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# -----------------------------
# Environment
# -----------------------------
n_ads = 10
rounds = 1000

# Initial CTRs
true_ctr = np.random.uniform(0.05, 0.50, n_ads)

# CTR Drift (changes after 500 rounds)
drift_ctr = np.random.uniform(0.05, 0.50, n_ads)


def get_current_ctr(t):
    if t < rounds // 2:
        return true_ctr
    else:
        return drift_ctr


# -----------------------------
# Epsilon-Greedy
# -----------------------------
class EpsilonGreedy:
    def __init__(self, n_ads, epsilon=0.1):
        self.epsilon = epsilon
        self.counts = np.zeros(n_ads)
        self.values = np.zeros(n_ads)

    def select(self):
        if np.random.rand() < self.epsilon:
            return np.random.randint(len(self.values))
        return np.argmax(self.values)

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


# -----------------------------
# UCB
# -----------------------------
class UCB:
    def __init__(self, n_ads):
        self.counts = np.zeros(n_ads)
        self.values = np.zeros(n_ads)
        self.total_steps = 0

    def select(self):
        self.total_steps += 1

        for i in range(len(self.counts)):
            if self.counts[i] == 0:
                return i

        confidence = np.sqrt((2 * np.log(self.total_steps)) / self.counts)
        ucb = self.values + confidence
        return np.argmax(ucb)

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


# -----------------------------
# Softmax
# -----------------------------
class Softmax:
    def __init__(self, n_ads, temperature=0.1):
        self.temperature = temperature
        self.counts = np.zeros(n_ads)
        self.values = np.zeros(n_ads)

    def select(self):
        exp_values = np.exp(self.values / self.temperature)
        probs = exp_values / np.sum(exp_values)
        return np.random.choice(len(self.values), p=probs)

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


# -----------------------------
# Simulation
# -----------------------------
def run(agent):

    cumulative_reward = []
    cumulative_regret = []

    reward_sum = 0
    regret_sum = 0

    for t in range(rounds):

        ctr = get_current_ctr(t)

        action = agent.select()

        reward = 1 if np.random.rand() < ctr[action] else 0

        agent.update(action, reward)

        reward_sum += reward

        optimal_reward = np.max(ctr)

        regret_sum += (optimal_reward - ctr[action])

        cumulative_reward.append(reward_sum)
        cumulative_regret.append(regret_sum)

    return cumulative_reward, cumulative_regret


# -----------------------------
# Run Algorithms
# -----------------------------
eps_agent = EpsilonGreedy(n_ads, epsilon=0.1)
ucb_agent = UCB(n_ads)
soft_agent = Softmax(n_ads, temperature=0.1)

eps_reward, eps_regret = run(eps_agent)
ucb_reward, ucb_regret = run(ucb_agent)
soft_reward, soft_regret = run(soft_agent)


# -----------------------------
# Results
# -----------------------------
print("Initial CTRs")
print(np.round(true_ctr, 3))

print("\nCTRs After Drift")
print(np.round(drift_ctr, 3))


print("\nFinal Cumulative Reward")
print("Epsilon Greedy :", eps_reward[-1])
print("UCB            :", ucb_reward[-1])
print("Softmax        :", soft_reward[-1])

print("\nFinal Regret")
print("Epsilon Greedy :", round(eps_regret[-1], 2))
print("UCB            :", round(ucb_regret[-1], 2))
print("Softmax        :", round(soft_regret[-1], 2))


# -----------------------------
# Plot Reward
# -----------------------------
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(eps_reward, label="Epsilon-Greedy")
plt.plot(ucb_reward, label="UCB")
plt.plot(soft_reward, label="Softmax")
plt.xlabel("Rounds")
plt.ylabel("Cumulative Reward")
plt.title("Cumulative Reward Comparison")
plt.legend()
plt.grid(True)

# -----------------------------
# Plot Regret
# -----------------------------
plt.subplot(1,2,2)
plt.plot(eps_regret, label="Epsilon-Greedy")
plt.plot(ucb_regret, label="UCB")
plt.plot(soft_regret, label="Softmax")
plt.xlabel("Rounds")
plt.ylabel("Cumulative Regret")
plt.title("Average Regret Comparison")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# -----------------------------
# Best Strategy
# -----------------------------
rewards = {
    "Epsilon-Greedy": eps_reward[-1],
    "UCB": ucb_reward[-1],
    "Softmax": soft_reward[-1]
}

best = max(rewards, key=rewards.get)

print("\nBest Strategy under CTR Drift:", best)