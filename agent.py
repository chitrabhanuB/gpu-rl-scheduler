import numpy as np
import random

class RLAgent:
    def __init__(self):
        self.q_table = {}
        self.alpha = 0.1
        self.gamma = 0.95
        self.epsilon = 0.4

    def get_state(self, gpus):
        state = []

        for g in gpus:
            state.extend([
                g.get_queue_length(),
                g.current_memory // 10,
                g.temperature // 10,
                int(g.crashed)
            ])

        return tuple(state)

    def choose_action(self, state, num_gpus):
        if random.random() < self.epsilon:
            return random.randint(0, num_gpus - 1)

        if state not in self.q_table:
            self.q_table[state] = [0] * num_gpus

        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state, num_gpus):
        if state not in self.q_table:
            self.q_table[state] = [0] * num_gpus

        if next_state not in self.q_table:
            self.q_table[next_state] = [0] * num_gpus

        best_next = max(self.q_table[next_state])

        self.q_table[state][action] += self.alpha * (
            reward + self.gamma * best_next - self.q_table[state][action]
        )

    def decay_epsilon(self):
        self.epsilon = max(0.05, self.epsilon * 0.995)