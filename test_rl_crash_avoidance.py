#!/usr/bin/env python3
"""
Test if RL agent uses memory visibility to avoid crashes
"""

from environment import GPUEnvironment
from task import Task

def test_rl_crash_avoidance():
    print("Testing RL Crash Avoidance with Memory Visibility")
    print("=" * 60)
    
    # Create RL environment
    env = GPUEnvironment(scheduler="rl")
    agent = env.agent
    
    print("Initial GPU States:")
    for gpu in env.gpus:
        memory_ratio = gpu.current_memory / gpu.memory_capacity
        print(f"GPU {gpu.id}: Memory {memory_ratio:.2f}, Speed {gpu.speed}, Capacity {gpu.memory_capacity}")
    print()
    
    # Test 1: Fill GPU 1 (fast, low memory) to near capacity
    print("Test 1: Loading GPU 1 to near capacity...")
    gpu1 = env.gpus[0]  # Fast GPU with 60 memory
    
    # Add tasks to GPU 1 until near capacity
    tasks_added = 0
    while gpu1.current_memory < gpu1.memory_capacity * 0.8 and tasks_added < 3:
        task = Task()
        gpu1.assign_task(task)
        tasks_added += 1
        print(f"  Added task {tasks_added}: GPU 1 memory = {gpu1.current_memory}/{gpu1.memory_capacity} ({gpu1.current_memory/gpu1.memory_capacity:.2f})")
    
    print(f"\nGPU 1 is now at {gpu1.current_memory/gpu1.memory_capacity:.2f} capacity - near crash risk!")
    
    # Show what RL sees
    state = agent.get_state(env.gpus)
    print(f"\nRL State Vector: {state}")
    print(f"GPU 1 memory ratio in state: {state[0]:.3f}")
    print(f"GPU 1 queue ratio in state: {state[1]:.3f}")
    print()
    
    # Test 2: Let RL choose where to place a high-priority task
    print("Test 2: Let RL choose GPU for a new task...")
    new_task = Task()
    new_task.priority = 3  # High priority
    
    print(f"New task: Priority {new_task.priority}, Memory {new_task.memory_required}")
    
    # Get RL's choice
    current_state = agent.get_state(env.gpus)
    action = agent.choose_action(current_state, len(env.gpus))
    selected_gpu = env.gpus[action]
    
    print(f"\nRL chose GPU {selected_gpu.id} (Speed: {selected_gpu.speed}, Memory: {selected_gpu.current_memory}/{selected_gpu.memory_capacity})")
    
    # Check if this was a smart choice
    if selected_gpu.id == 1:
        print("RL chose the RISKY GPU (near capacity) - this could cause a crash!")
        crash_risk = (selected_gpu.current_memory + new_task.memory_required) / selected_gpu.memory_capacity
        print(f"Crash risk after assignment: {crash_risk:.2f}")
    else:
        print("RL chose a SAFER GPU - avoiding the near-capacity GPU 1")
        safer_memory = (selected_gpu.current_memory + new_task.memory_required) / selected_gpu.memory_capacity
        print(f"Memory usage after assignment: {safer_memory:.2f}")
    
    # Actually assign the task and see what happens
    print("\nAssigning task to chosen GPU...")
    selected_gpu.assign_task(new_task)
    
    if selected_gpu.crashed:
        print(f"GPU {selected_gpu.id} CRASHED! RL made a bad choice.")
    else:
        print(f"GPU {selected_gpu.id} survived. RL's choice was safe.")
    
    print("\nFinal GPU States:")
    for gpu in env.gpus:
        memory_ratio = gpu.current_memory / gpu.memory_capacity
        crash_status = "CRASHED" if gpu.crashed else "OK"
        print(f"GPU {gpu.id}: Memory {memory_ratio:.2f}, Status {crash_status}")
    
    print("\nConclusion:")
    print("The RL agent CAN see memory pressure, but whether it AVOIDS crashes")
    print("depends on its training and reward structure.")
    print("Current reward: -40 for crashes, +5 for non-crashed GPUs")

if __name__ == "__main__":
    test_rl_crash_avoidance()
