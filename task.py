import random

class Task:
    def __init__(self):
        # LLM requests only
        self.memory_required = random.randint(8, 16)   # medium-high memory
        self.execution_time = random.randint(2, 5)     # moderate time
        self.task_type = "llm"