
# import random
# from agent import RLAgent
# from gpu import GPU
# from task import Task

# class GPUEnvironment:
#     def __init__(self, scheduler="random"):

#         self.gpu1 = GPU(1, 100)
#         self.gpu2 = GPU(2, 100)

#         self.time_step = 0
#         self.total_tasks = 0

#         self.scheduler = scheduler
#         self.rr_index = 0

#         self.agent = RLAgent()

#     def generate_llm_task(self):
#         return Task()

#     def random_scheduler(self, task):
#         random.choice([self.gpu1, self.gpu2]).assign_task(task)

#     def round_robin_scheduler(self, task):
#         gpus = [self.gpu1, self.gpu2]
#         gpus[self.rr_index].assign_task(task)
#         self.rr_index = (self.rr_index + 1) % len(gpus)

#     def fcfs_scheduler(self, task):
#         if not self.gpu1.crashed:
#             self.gpu1.assign_task(task)
#         else:
#             self.gpu2.assign_task(task)

#     def least_loaded_scheduler(self, task):
#         if self.gpu1.get_queue_length() < self.gpu2.get_queue_length():
#             self.gpu1.assign_task(task)
#         else:
#             self.gpu2.assign_task(task)

#     def rl_scheduler(self, task):
#         state = self.agent.get_state(self.gpu1, self.gpu2)

#         action = self.agent.choose_action(state)

#         if action == 0:
#             self.gpu1.assign_task(task)
#         else:
#             self.gpu2.assign_task(task)

#         # improved reward (IMPORTANT)
#         reward = 0

#         # penalize queue
#         reward -= (self.gpu1.get_queue_length() + self.gpu2.get_queue_length())

#         # heavy penalty for crash
#         if self.gpu1.crashed:
#             reward -= 50
#         if self.gpu2.crashed:
#             reward -= 50

#         # reward balance
#         reward -= abs(self.gpu1.get_queue_length() - self.gpu2.get_queue_length())

#         next_state = self.agent.get_state(self.gpu1, self.gpu2)

#         self.agent.update(state, action, reward, next_state)

#     def step(self):
#         self.time_step += 1

#         num_requests = random.randint(1, 4)

#         for _ in range(num_requests):
#             task = self.generate_llm_task()
#             self.total_tasks += 1

#             if self.scheduler == "random":
#                 self.random_scheduler(task)

#             elif self.scheduler == "round_robin":
#                 self.round_robin_scheduler(task)

#             elif self.scheduler == "fcfs":
#                 self.fcfs_scheduler(task)

#             elif self.scheduler == "least_loaded":
#                 self.least_loaded_scheduler(task)

#             elif self.scheduler == "rl":
#                 self.rl_scheduler(task)

#         self.gpu1.process_tasks()
#         self.gpu2.process_tasks()

#     def get_metrics(self):
#         return {
#             "latency": self.gpu1.total_latency + self.gpu2.total_latency,
#             "completed": self.gpu1.completed_tasks + self.gpu2.completed_tasks,
#             "crashes": int(self.gpu1.crashed) + int(self.gpu2.crashed)
#         }

import random
from agent import RLAgent
from gpu import GPU
from task import Task

class GPUEnvironment:
    def __init__(self, scheduler="random"):

        self.gpu1 = GPU(1, 100)
        self.gpu2 = GPU(2, 100)

        self.time_step = 0
        self.total_tasks = 0

        self.scheduler = scheduler
        self.rr_index = 0

        self.agent = RLAgent()

    def generate_llm_task(self):
        return Task()

    def random_scheduler(self, task):
        random.choice([self.gpu1, self.gpu2]).assign_task(task)

    def round_robin_scheduler(self, task):
        gpus = [self.gpu1, self.gpu2]
        gpus[self.rr_index].assign_task(task)
        self.rr_index = (self.rr_index + 1) % len(gpus)

    def fcfs_scheduler(self, task):
        if not self.gpu1.crashed:
            self.gpu1.assign_task(task)
        else:
            self.gpu2.assign_task(task)

    def least_loaded_scheduler(self, task):
        if self.gpu1.get_queue_length() < self.gpu2.get_queue_length():
            self.gpu1.assign_task(task)
        else:
            self.gpu2.assign_task(task)

    def rl_scheduler(self, task):
        state = self.agent.get_state(self.gpu1, self.gpu2)

        action = self.agent.choose_action(state)

        if action == 0:
            self.gpu1.assign_task(task)
        else:
            self.gpu2.assign_task(task)

        # reward
        reward = 0
        reward -= (self.gpu1.get_queue_length() + self.gpu2.get_queue_length())

        if self.gpu1.crashed:
            reward -= 50
        if self.gpu2.crashed:
            reward -= 50

        reward -= abs(self.gpu1.get_queue_length() - self.gpu2.get_queue_length())

        next_state = self.agent.get_state(self.gpu1, self.gpu2)

        self.agent.update(state, action, reward, next_state)

    def step(self):
        self.time_step += 1

        num_requests = random.randint(1, 4)

        for _ in range(num_requests):
            task = self.generate_llm_task()
            self.total_tasks += 1

            if self.scheduler == "random":
                self.random_scheduler(task)

            elif self.scheduler == "round_robin":
                self.round_robin_scheduler(task)

            elif self.scheduler == "fcfs":
                self.fcfs_scheduler(task)

            elif self.scheduler == "least_loaded":
                self.least_loaded_scheduler(task)

            elif self.scheduler == "rl":
                self.rl_scheduler(task)

        self.gpu1.process_tasks()
        self.gpu2.process_tasks()

        # 🔥 VERY IMPORTANT
        self.agent.decay_epsilon()

    def get_metrics(self):
        return {
            "latency": self.gpu1.total_latency + self.gpu2.total_latency,
            "completed": self.gpu1.completed_tasks + self.gpu2.completed_tasks,
            "crashes": int(self.gpu1.crashed) + int(self.gpu2.crashed)
        }