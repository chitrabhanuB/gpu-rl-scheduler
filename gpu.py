import random

class GPU:
    def __init__(self, gpu_id, memory_capacity):
        self.id = gpu_id
        self.memory_capacity = memory_capacity
        self.current_memory = 0
        self.utilization = 0
        self.temperature = 30
        self.task_queue = []
        self.crashed = False
        self.total_latency = 0
        self.completed_tasks = 0

    def assign_task(self, task):
        if self.crashed:
            return

        self.task_queue.append(task)
        self.current_memory += task.memory_required

        # increase utilization
        self.utilization = min(100, self.utilization + random.randint(5, 12))

        # increase temperature
        self.temperature += random.randint(1, 4)

        # latency increases with queue
        self.total_latency += len(self.task_queue)

        # crash condition
        if self.current_memory > self.memory_capacity:
            self.crashed = True

    def process_tasks(self):
        if self.crashed:
            return

        if len(self.task_queue) > 0:
            task = self.task_queue.pop(0)

            self.current_memory -= task.memory_required
            self.completed_tasks += 1

            # decrease utilization
            self.utilization = max(0, self.utilization - random.randint(4, 8))

            # cool down
            self.temperature = max(30, self.temperature - random.randint(1, 3))

    def get_queue_length(self):
        return len(self.task_queue)