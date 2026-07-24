import numpy as np
import matplotlib.pyplot as plt

# ===========================
# GRIDWORLD PARAMETERS
# ===========================
GRID_SIZE = 8
MAX_STEPS = 100
EPISODES = 1000

ACTIONS = ['up', 'down', 'left', 'right']
ACTION_DICT = {
    'up': (-1, 0),
    'down': (1, 0),
    'left': (0, -1),
    'right': (0, 1)
}

START_STATE = (0, 0)
GOAL_STATE = (7, 7)

BONUS_STATES = [(2, 5), (5, 2)]
TRAP_STATES = [(3, 3), (4, 5), (6, 1)]

def is_valid_state(state):
    return 0 <= state[0] < GRID_SIZE and 0 <= state[1] < GRID_SIZE

def step(state, action, visited):
    move = ACTION_DICT[action]
    new_state = (state[0] + move[0], state[1] + move[1])
    reward = 0

    if not is_valid_state(new_state):
        new_state = state
        reward -= 1
    elif new_state not in visited:
        reward += 1

    if new_state in BONUS_STATES:
        reward += 5

    if new_state in TRAP_STATES:
        reward -= 10

    done = False
    if new_state == GOAL_STATE:
        reward += 10
        done = True

    return new_state, reward, done

def run_episode():
    state = START_STATE
    visited = {START_STATE}
    trajectory = [START_STATE]
    total_reward = 0

    for _ in range(MAX_STEPS):
        action = np.random.choice(ACTIONS)
        next_state, reward, done = step(state, action, visited)
        trajectory.append(next_state)
        visited.add(next_state)
        total_reward += reward
        state = next_state
        if done:
            break

    return trajectory, total_reward, done

episode_rewards = []
episode_steps = []
success_rate_history = []
visit_counts = np.zeros((GRID_SIZE, GRID_SIZE))
goal_count = 0
last_trajectory = None

for ep in range(EPISODES):
    trajectory, reward, reached = run_episode()

    for x, y in trajectory:
        visit_counts[x, y] += 1

    if reached:
        goal_count += 1

    episode_rewards.append(reward)
    episode_steps.append(len(trajectory)-1)
    success_rate_history.append(goal_count/(ep+1))
    last_trajectory = trajectory

    print(f"Episode {ep+1:4d} | Reward={reward:4d} | Steps={len(trajectory)-1:3d} | Goal={reached}")

print("\n==============================")
print("Simulation Complete")
print("==============================")
print(f"Episodes           : {EPISODES}")
print(f"Goals Reached      : {goal_count}")
print(f"Success Rate       : {goal_count/EPISODES*100:.2f}%")
print(f"Average Reward     : {np.mean(episode_rewards):.2f}")
print(f"Best Reward        : {np.max(episode_rewards)}")
print(f"Worst Reward       : {np.min(episode_rewards)}")
print(f"Average Steps      : {np.mean(episode_steps):.2f}")

def plot_last_heatmap():
    grid = np.zeros((GRID_SIZE, GRID_SIZE))
    for x,y in last_trajectory:
        grid[x,y]+=1
    plt.figure(figsize=(6,6))
    plt.imshow(grid,cmap='Blues',origin='upper')
    plt.scatter(START_STATE[1],START_STATE[0],c='green',s=120,label='Start')
    plt.scatter(GOAL_STATE[1],GOAL_STATE[0],c='red',s=120,label='Goal')
    plt.colorbar(label="Visits")
    plt.title("Last Episode Trajectory Heatmap")
    plt.grid(True)
    plt.legend()

plot_last_heatmap()

plt.figure(figsize=(6,6))
plt.imshow(visit_counts,cmap='hot',origin='upper')
plt.scatter(START_STATE[1],START_STATE[0],c='cyan',label='Start')
plt.scatter(GOAL_STATE[1],GOAL_STATE[0],c='lime',label='Goal')
plt.title("Overall State Visit Heatmap")
plt.colorbar(label="Visits")
plt.legend()

plt.figure(figsize=(10,4))
plt.plot(episode_rewards)
plt.title("Reward per Episode")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.grid(True)

window=50
moving=np.convolve(episode_rewards,np.ones(window)/window,mode='valid')
plt.figure(figsize=(10,4))
plt.plot(moving)
plt.title("Moving Average Reward (50 Episodes)")
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.grid(True)

plt.figure(figsize=(10,4))
plt.plot(episode_steps)
plt.title("Steps per Episode")
plt.xlabel("Episode")
plt.ylabel("Steps")
plt.grid(True)

plt.figure(figsize=(10,4))
plt.plot(np.array(success_rate_history)*100)
plt.title("Success Rate")
plt.xlabel("Episode")
plt.ylabel("Success Rate (%)")
plt.grid(True)

plt.figure(figsize=(8,4))
plt.hist(episode_rewards,bins=30,edgecolor='black')
plt.title("Reward Distribution")
plt.xlabel("Reward")
plt.ylabel("Frequency")

plt.figure(figsize=(5,5))
plt.pie(
    [goal_count,EPISODES-goal_count],
    labels=["Reached Goal","Failed"],
    autopct="%1.1f%%"
)
plt.title("Goal Achievement")

plt.show()