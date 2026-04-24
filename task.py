import random
import time

class Task:
    def __init__(self):
        current_time = time.time()
        
        # LLM requests only
        self.memory_required = random.randint(20, 60)   # high memory pressure
        self.execution_time = random.randint(1, 3)     # shorter time for visible execution
        self.task_type = "llm"
        
        # DEADLINES (CRITICAL) - makes scheduling hard
        self.deadline = random.randint(5, 15)
        self.arrival_time = current_time
        
        # PRIORITY - adds complexity to scheduling decisions
        self.priority = random.choice([1, 2, 3])  # 1=low, 2=medium, 3=high