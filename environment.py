import random
from gpu import GPU
from task import Task

class GPUEnvironment:
    def __init__(self, scheduler="random"):

        # create 2 GPUs
        self.gpu1 = GPU(1, 100)
        self.gpu2 = GPU(2, 100)

        self.time_step = 0
        self.total_tasks = 0

        # scheduler mode
        self.scheduler = scheduler
        self.rr_index = 0

    def generate_llm_task(self):
        return Task()

    # 🔹 Random Scheduler
    def random_scheduler(self, task):
        chosen_gpu = random.choice([self.gpu1, self.gpu2])
        chosen_gpu.assign_task(task)

    # 🔹 Round Robin Scheduler
    def round_robin_scheduler(self, task):
        gpus = [self.gpu1, self.gpu2]

        selected_gpu = gpus[self.rr_index]
        selected_gpu.assign_task(task)

        self.rr_index = (self.rr_index + 1) % len(gpus)

    # 🔹 FCFS Scheduler
    def fcfs_scheduler(self, task):

        if not self.gpu1.crashed:
            self.gpu1.assign_task(task)
        else:
            self.gpu2.assign_task(task)

    # 🔹 Least Loaded Scheduler
    def least_loaded_scheduler(self, task):

        if self.gpu1.get_queue_length() < self.gpu2.get_queue_length():
            self.gpu1.assign_task(task)
        else:
            self.gpu2.assign_task(task)

    def step(self):

        self.time_step += 1

        # simulate traffic (LLM requests)
        num_requests = random.randint(1, 4)

        for _ in range(num_requests):
            task = self.generate_llm_task()
            self.total_tasks += 1

            # 🔁 Scheduler Selection
            if self.scheduler == "random":
                self.random_scheduler(task)

            elif self.scheduler == "round_robin":
                self.round_robin_scheduler(task)

            elif self.scheduler == "fcfs":
                self.fcfs_scheduler(task)

            elif self.scheduler == "least_loaded":
                self.least_loaded_scheduler(task)

        # process tasks
        self.gpu1.process_tasks()
        self.gpu2.process_tasks()

    def print_status(self):

        print("\n--- Time Step:", self.time_step, "---")

        print("GPU 1 | Mem:",
              self.gpu1.current_memory,
              "| Queue:",
              self.gpu1.get_queue_length(),
              "| Temp:",
              self.gpu1.temperature,
              "| Crashed:",
              self.gpu1.crashed)

        print("GPU 2 | Mem:",
              self.gpu2.current_memory,
              "| Queue:",
              self.gpu2.get_queue_length(),
              "| Temp:",
              self.gpu2.temperature,
              "| Crashed:",
              self.gpu2.crashed)

    def get_metrics(self):

        total_latency = self.gpu1.total_latency + self.gpu2.total_latency
        completed = self.gpu1.completed_tasks + self.gpu2.completed_tasks
        crashes = int(self.gpu1.crashed) + int(self.gpu2.crashed)

        return {
            "latency": total_latency,
            "completed": completed,
            "crashes": crashes
        }