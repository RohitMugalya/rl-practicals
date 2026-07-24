import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Number of advertisements
n_ads = 10

# True CTRs
true_ctr = np.random.uniform(0.05, 0.50, n_ads)

# Budget (100 displays for each ad)
budget = np.full(n_ads, 100)

epsilon = 0.1

counts = np.zeros(n_ads)
values = np.zeros(n_ads)

total_reward = 0

display_count = np.zeros(n_ads)

# Run until all budgets are exhausted
while np.any(budget > 0):

    available = np.where(budget > 0)[0]

    # ε-Greedy
    if np.random.rand() < epsilon:
        action = np.random.choice(available)
    else:
        temp = values.copy()
        temp[budget == 0] = -1
        action = np.argmax(temp)

    # Simulate reward
    reward = 1 if np.random.rand() < true_ctr[action] else 0

    # Update estimates
    counts[action] += 1
    values[action] += (reward - values[action]) / counts[action]

    budget[action] -= 1
    display_count[action] += 1
    total_reward += reward

print("\nEstimated CTR")
print(np.round(values,2))

print("\nDisplay Count")
print(display_count.astype(int))

print("\nRemaining Budget")
print(budget.astype(int))

print("\nTotal Reward =", total_reward)

# Summary Table
print("\n------------------------------------------------------------")
print("Ad\tCTR\tDisplays\tRemaining Budget")
print("------------------------------------------------------------")

for i in range(n_ads):
    print(f"Ad{i}\t{true_ctr[i]:.2f}\t{int(display_count[i])}\t\t{int(budget[i])}")

# Graph 1 - Displays per Advertisement
plt.figure(figsize=(8,5))
plt.bar(range(n_ads), display_count)
plt.xticks(range(n_ads), [f'Ad{i}' for i in range(n_ads)])
plt.xlabel("Advertisements")
plt.ylabel("Number of Displays")
plt.title("Advertisement Display Count")
plt.grid(axis='y')
plt.show()

# Graph 2 - Remaining Budget
plt.figure(figsize=(8,5))
plt.bar(range(n_ads), budget)
plt.xticks(range(n_ads), [f'Ad{i}' for i in range(n_ads)])
plt.xlabel("Advertisements")
plt.ylabel("Remaining Budget")
plt.title("Remaining Budget of Advertisements")
plt.grid(axis='y')
plt.show()