import random
import numpy as np


class MARLAgent:
    def __init__(self):
        self.q_table = {}
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.6

    def get_local_state(self, gpu):
        return (
            gpu.get_queue_length(),
            int(gpu.crashed),
            gpu.current_memory,
            gpu.temperature
        )

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice([0, 1])

        if state not in self.q_table:
            self.q_table[state] = [0, 0]

        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state):
        if state not in self.q_table:
            self.q_table[state] = [0, 0]

        if next_state not in self.q_table:
            self.q_table[next_state] = [0, 0]

        best_next = max(self.q_table[next_state])

        self.q_table[state][action] += self.alpha * (
            reward + self.gamma * best_next - self.q_table[state][action]
        )

    def decay_epsilon(self):
        self.epsilon = max(0.05, self.epsilon * 0.98)