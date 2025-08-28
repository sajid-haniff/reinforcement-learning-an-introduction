import numpy as np


class Gridworld:
    def __init__(self, rows=5, cols=5, start=(0, 0), goal=(4, 4)):
        self.rows = rows
        self.cols = cols
        self.start = start
        self.goal = goal
        self.state = start
        self.action_space = [0, 1, 2, 3]  # up, right, down, left

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        row, col = self.state
        if action == 0 and row > 0: row -= 1      # up
        elif action == 1 and col < self.cols - 1: col += 1  # right
        elif action == 2 and row < self.rows - 1: row += 1  # down
        elif action == 3 and col > 0: col -= 1    # left
        next_state = (row, col)
        reward = 0 if next_state == self.goal else -1
        done = next_state == self.goal
        self.state = next_state
        return next_state, reward, done


def choose_action(Q, state, epsilon):
    if np.random.rand() < epsilon:
        return np.random.choice(len(Q[state]))
    return np.argmax(Q[state])


def state_to_index(state, n_cols):
    return state[0] * n_cols + state[1]


def sarsa(env, episodes, alpha, gamma, epsilon):
    Q = np.zeros((env.rows * env.cols, len(env.action_space)))
    for ep in range(episodes):
        state = env.reset()
        s_idx = state_to_index(state, env.cols)
        action = choose_action(Q, s_idx, epsilon)
        done = False
        while not done:
            next_state, reward, done = env.step(action)
            ns_idx = state_to_index(next_state, env.cols)
            next_action = choose_action(Q, ns_idx, epsilon)
            Q[s_idx, action] += alpha * (reward + gamma * Q[ns_idx, next_action] - Q[s_idx, action])
            state, s_idx, action = next_state, ns_idx, next_action
    return Q


def q_learning(env, episodes, alpha, gamma, epsilon):
    Q = np.zeros((env.rows * env.cols, len(env.action_space)))
    for ep in range(episodes):
        state = env.reset()
        s_idx = state_to_index(state, env.cols)
        done = False
        while not done:
            action = choose_action(Q, s_idx, epsilon)
            next_state, reward, done = env.step(action)
            ns_idx = state_to_index(next_state, env.cols)
            best_next_action = np.argmax(Q[ns_idx])
            Q[s_idx, action] += alpha * (reward + gamma * Q[ns_idx, best_next_action] - Q[s_idx, action])
            state, s_idx = next_state, ns_idx
    return Q

# Hyperparameters
episodes = 500
alpha = 0.1
gamma = 0.99
epsilon = 0.1

env = Gridworld()
Q_sarsa = sarsa(env, episodes, alpha, gamma, epsilon)
Q_q = q_learning(env, episodes, alpha, gamma, epsilon)

# Print the learned state-value function (max over actions)
print("Sarsa State Values:")
print(np.max(Q_sarsa, axis=1).reshape(env.rows, env.cols))

print("\nQ-learning State Values:")
print(np.max(Q_q, axis=1).reshape(env.rows, env.cols))

