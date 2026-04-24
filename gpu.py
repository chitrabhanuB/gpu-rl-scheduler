import random

class GPU:
    def __init__(self, gpu_id):
        self.id = gpu_id
        self.current_memory = 0
        self.utilization = 0
        self.temperature = 30
        self.task_queue = []
        self.crashed = False
        self.total_latency = 0
        self.completed_tasks = 0
        self.max_parallel_tasks = 3
        self.crash_count = 0
        self.cooldown_time = 3
        self.cooldown_counter = 0
        
        # GPU types
        if gpu_id == 1:
            self.speed = 3.0   # FAST but low memory
            self.memory_capacity = 60
            self.energy_rate = 3
        elif gpu_id == 2:
            self.speed = 1.5   # SLOW but high memory
            self.memory_capacity = 150
            self.energy_rate = 1
        elif gpu_id == 3:
            self.speed = 2.0   # BALANCED
            self.memory_capacity = 100
            self.energy_rate = 2
        elif gpu_id == 4:
            self.speed = 1.8   # ENERGY EFFICIENT
            self.memory_capacity = 120
            self.energy_rate = 1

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
            self.crash_count += 1

    def process_tasks(self):
        if self.crashed:
            self.cooldown_counter += 1
            if self.cooldown_counter >= self.cooldown_time:
                self.crashed = False
                self.current_memory = 0
                self.task_queue = []
                self.cooldown_counter = 0
            return

        if len(self.task_queue) > 0:
            active_tasks = self.task_queue[:self.max_parallel_tasks]
            completed_tasks = []
            
            for task in active_tasks:
                task.execution_time -= self.speed
                if task.execution_time <= 0:
                    completed_tasks.append(task)
            
            for task in completed_tasks:
                if task in self.task_queue:
                    self.task_queue.remove(task)
                    self.current_memory -= task.memory_required
                    self.completed_tasks += 1

            # decrease utilization
            self.utilization = max(0, self.utilization - random.randint(4, 8))

            # cool down
            self.temperature = max(30, self.temperature - random.randint(1, 3))

    def get_queue_length(self):
        return len(self.task_queue)
    
    def get_avg_latency(self):
        if self.completed_tasks == 0:
            return 0
        return self.total_latency / self.completed_tasks
