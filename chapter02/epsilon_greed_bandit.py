import numpy as np
import matplotlib.pyplot as plt


class EpsilonGreedyBandit:
    def __init__(self, k, epsilon):
        self.k = k
        self.epsilon = epsilon
        self.Q = np.zeros(k)
        self.N = np.zeros(k)

    def select_action(self):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.k)
        else:
            return np.argmax(self.Q)

    def update(self, action, reward):
        self.N[action] += 1
        self.Q[action] += (1 / self.N[action]) * (reward - self.Q[action])


# Set up the environment (stationary true values for 10 arms)
k = 10
true_action_values = np.random.randn(k)  # q*(a), fixed for each run

# Initialize the agent
epsilon = 0.1
bandit = EpsilonGreedyBandit(k, epsilon)

# Run the bandit and track rewards
rewards = []
for t in range(1000):
    action = bandit.select_action()
    reward = np.random.randn() + true_action_values[action]  # reward from environment
    rewards.append(reward)
    bandit.update(action, reward)

# Plotting
plt.plot(np.cumsum(rewards) / (np.arange(1, 1001)))
plt.xlabel('Steps')
plt.ylabel('Average Reward')
plt.title('ε-Greedy Bandit: Average Reward Over Time')
plt.show()
