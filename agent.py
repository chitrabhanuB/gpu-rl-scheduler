import numpy as np
import random

class RLAgent:
    def __init__(self):
        self.q_table = {}
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.6

    def get_state(self, gpus):
        state = []

        for gpu in gpus:
            state.append(gpu.current_memory / gpu.memory_capacity)
            state.append(len(gpu.task_queue) / 10)
            state.append(gpu.speed)
            state.append(int(gpu.crashed))  # 0 or 1 - explicit crash status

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
        self.epsilon = max(0.05, self.epsilon * 0.98)