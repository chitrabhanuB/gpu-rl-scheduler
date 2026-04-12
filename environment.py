import random
from agent import RLAgent
from gpu import GPU
from task import Task

class GPUEnvironment:
    def __init__(self, scheduler="random"):

        # 🔥 MULTI GPU SETUP
        self.gpus = [
            GPU(1, 80),
            GPU(2, 120),
            GPU(3, 100),
            GPU(4, 150)
        ]

        self.time_step = 0
        self.total_tasks = 0

        self.scheduler = scheduler
        self.rr_index = 0

        self.agent = RLAgent()

    def generate_llm_task(self):
        return Task()

    # -----------------------
    # SCHEDULERS
    # -----------------------

    def random_scheduler(self, task):
        random.choice(self.gpus).assign_task(task)

    def round_robin_scheduler(self, task):
        self.gpus[self.rr_index].assign_task(task)
        self.rr_index = (self.rr_index + 1) % len(self.gpus)

    def fcfs_scheduler(self, task):
        for gpu in self.gpus:
            if not gpu.crashed:
                gpu.assign_task(task)
                return

    def least_loaded_scheduler(self, task):
        gpu = min(self.gpus, key=lambda g: g.get_queue_length())
        gpu.assign_task(task)

    def rl_scheduler(self, task):

        state = self.agent.get_state(self.gpus)

        action = self.agent.choose_action(state, len(self.gpus))
        selected_gpu = self.gpus[action]

        selected_gpu.assign_task(task)

        # 🔥 FINAL CLEAN REWARD
        reward = 0

        # prefer less loaded GPU
        reward -= selected_gpu.get_queue_length()

        # reward healthy GPU
        if not selected_gpu.crashed:
            reward += 5

        # penalize crash strongly
        if selected_gpu.crashed:
            reward -= 40

        # encourage balance
        queues = [g.get_queue_length() for g in self.gpus]
        reward -= (max(queues) - min(queues)) * 0.5

        next_state = self.agent.get_state(self.gpus)

        self.agent.update(state, action, reward, next_state, len(self.gpus))

    # -----------------------
    # STEP FUNCTION
    # -----------------------

    def step(self):
        self.time_step += 1

        # 🔥 BURST TRAFFIC
        num_requests = random.choice([1, 2, 3, 5, 8])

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

        # process tasks
        for gpu in self.gpus:
            gpu.process_tasks()

        self.agent.decay_epsilon()

    # -----------------------
    # METRICS
    # -----------------------

    def get_metrics(self):
        return {
            "latency": sum(g.total_latency for g in self.gpus),
            "completed": sum(g.completed_tasks for g in self.gpus),
            "crashes": sum(int(g.crashed) for g in self.gpus)
        }