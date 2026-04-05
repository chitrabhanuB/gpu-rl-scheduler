# import numpy as np
# import random

# class RLAgent:
#     def __init__(self):
#         self.q_table = {}
#         self.alpha = 0.1
#         self.gamma = 0.9
#         self.epsilon = 0.3   # slightly more exploration

#     def get_state(self, gpu1, gpu2):
#         # 🔥 Discretize values (VERY IMPORTANT)
#         return (
#             gpu1.get_queue_length(),
#             gpu2.get_queue_length(),
#             gpu1.current_memory // 10,   # bucket memory
#             gpu2.current_memory // 10,
#             int(gpu1.crashed),
#             int(gpu2.crashed)
#         )

#     def choose_action(self, state):
#         # exploration vs exploitation
#         if random.random() < self.epsilon:
#             return random.choice([0, 1])

#         if state not in self.q_table:
#             self.q_table[state] = [0, 0]

#         return int(np.argmax(self.q_table[state]))

#     def update(self, state, action, reward, next_state):
#         if state not in self.q_table:
#             self.q_table[state] = [0, 0]

#         if next_state not in self.q_table:
#             self.q_table[next_state] = [0, 0]

#         best_next = max(self.q_table[next_state])

#         # Q-learning update
#         self.q_table[state][action] += self.alpha * (
#             reward + self.gamma * best_next - self.q_table[state][action]
#         )

#     def decay_epsilon(self):
#         # 🔥 reduce randomness over time
#         self.epsilon = max(0.05, self.epsilon * 0.995)


import numpy as np
import random

class RLAgent:
    def __init__(self):
        self.q_table = {}
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.3

    def get_state(self, gpu1, gpu2):
        return (
            gpu1.get_queue_length(),
            gpu2.get_queue_length(),
            gpu1.current_memory // 10,
            gpu2.current_memory // 10,
            int(gpu1.crashed),
            int(gpu2.crashed)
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
        self.epsilon = max(0.05, self.epsilon * 0.995)