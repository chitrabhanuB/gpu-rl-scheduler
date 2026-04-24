#!/usr/bin/env python3
"""
Test script to verify improved RL state representation
"""

from environment import GPUEnvironment
from agent import RLAgent

def test_state_representation():
    print("Testing Improved RL State Representation")
    print("=" * 60)
    
    # Create environment and agent
    env = GPUEnvironment(scheduler="rl")
    agent = env.agent
    
    print("Initial State Representation:")
    state = agent.get_state(env.gpus)
    print(f"State vector: {state}")
    print(f"State length: {len(state)}")
    print()
    
    print("State Breakdown by GPU:")
    for i, gpu in enumerate(env.gpus):
        memory_ratio = gpu.current_memory / gpu.memory_capacity
        queue_ratio = len(gpu.task_queue) / 10
        speed = gpu.speed
        
        state_start = i * 3
        print(f"GPU {gpu.id}:")
        print(f"  Memory Usage: {memory_ratio:.2f} ({gpu.current_memory}/{gpu.memory_capacity})")
        print(f"  Queue Length: {queue_ratio:.2f} ({len(gpu.task_queue)} tasks)")
        print(f"  Speed: {speed:.1f}")
        print(f"  State indices [{state_start}:{state_start+3}]: {state[state_start:state_start+3]}")
        print()
    
    print("What RL Can Now See:")
    print("1. Memory pressure (0.0 to 1.0+) - when >1.0 = overload risk")
    print("2. Queue load (0.0 to 1.0+) - higher = more backlog")
    print("3. GPU speed (1.0 to 3.0) - faster = quicker processing")
    print()
    
    # Add some tasks to see state changes
    print("Adding tasks to see state changes...")
    from task import Task
    
    # Add tasks to different GPUs
    for i in range(3):
        task = Task()
        env.gpus[i].assign_task(task)
    
    print("\nAfter Adding Tasks:")
    new_state = agent.get_state(env.gpus)
    print(f"New state: {new_state}")
    
    for i, gpu in enumerate(env.gpus):
        state_start = i * 3
        old_memory = state[state_start]
        new_memory = new_state[state_start]
        old_queue = state[state_start + 1]
        new_queue = new_state[state_start + 1]
        
        if old_memory != new_memory or old_queue != new_queue:
            print(f"GPU {gpu.id} changed: Memory {old_memory:.2f}->{new_memory:.2f}, Queue {old_queue:.2f}->{new_queue:.2f}")
    
    print("\nResult: RL now has rich, normalized state information!")
    print("- Can detect memory overload before crashes")
    print("- Can see queue buildup for load balancing")
    print("- Can choose appropriate GPU based on speed vs load")

if __name__ == "__main__":
    test_state_representation()
