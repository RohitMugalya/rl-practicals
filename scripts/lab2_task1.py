import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# User Segments
segments = {
    "Teenagers": np.random.uniform(0.05, 0.50, 10),
    "Adults": np.random.uniform(0.05, 0.50, 10),
    "Seniors": np.random.uniform(0.05, 0.50, 10)
}

epsilon = 0.1
rounds = 1000

total_clicks = []
best_ads = []

for segment in segments:

    true_ctr = segments[segment]

    n_ads = len(true_ctr)

    counts = np.zeros(n_ads)
    values = np.zeros(n_ads)

    reward_sum = 0

    for t in range(rounds):

        # ε-Greedy
        if np.random.rand() < epsilon:
            ad = np.random.randint(n_ads)
        else:
            ad = np.argmax(values)

        reward = 1 if np.random.rand() < true_ctr[ad] else 0

        counts[ad] += 1
        values[ad] += (reward - values[ad]) / counts[ad]

        reward_sum += reward

    total_clicks.append(reward_sum)
    best_ads.append(np.argmax(values))

    print("\n", segment)
    print("Estimated CTR :", np.round(values,2))
    print("Best Advertisement : Ad", np.argmax(values))
    print("Total Clicks :", reward_sum)

# Table
print("\nSummary")
print("--------------------------------------------")
print("Segment\t\tBest Ad\t\tClicks")
print("--------------------------------------------")

for i, segment in enumerate(segments):
    print(f"{segment}\tAd {best_ads[i]}\t\t{total_clicks[i]}")

# Graph
plt.figure(figsize=(7,5))
plt.bar(segments.keys(), total_clicks)
plt.xlabel("User Segment")
plt.ylabel("Total Clicks")
plt.title("Total Clicks for Different User Segments")
plt.grid(axis='y')
plt.show()