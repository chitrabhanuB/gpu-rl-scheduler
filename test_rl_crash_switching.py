#!/usr/bin/env python3
"""
Test if RL agent switches GPUs when crashes occur
"""

from environment import GPUEnvironment
from task import Task

def test_rl_crash_switching():
    print("Testing RL GPU Switching When Crashes Occur")
    print("=" * 60)
    
    # Create RL environment
    env = GPUEnvironment(scheduler="rl")
    agent = env.agent
    
    print("Initial GPU States:")
    for gpu in env.gpus:
        print(f"GPU {gpu.id}: Memory {gpu.current_memory}/{gpu.memory_capacity}, Speed {gpu.speed}, Status OK")
    print()
    
    # Test 1: Force a crash on GPU 1
    print("Test 1: Forcing crash on GPU 1...")
    gpu1 = env.gpus[0]
    
    # Add tasks until GPU 1 crashes
    crash_tasks = []
    while not gpu1.crashed:
        task = Task()
        crash_tasks.append(task)
        gpu1.assign_task(task)
        print(f"  Added task: GPU 1 memory = {gpu1.current_memory}/{gpu1.memory_capacity}")
        
        if gpu1.crashed:
            print(f"  GPU 1 CRASHED! Crash count: {gpu1.crash_count}")
            break
    
    print()
    
    # Test 2: See what RL does after crash
    print("Test 2: Testing RL decisions after crash...")
    
    # Show what RL sees now
    state = agent.get_state(env.gpus)
    print(f"Current RL state: {state}")
    print(f"GPU 1 (crashed) in state: memory={state[0]:.3f}, queue={state[1]:.3f}")
    print()
    
    # Test multiple task assignments to see if RL avoids crashed GPU
    print("Testing 5 task assignments after crash:")
    rl_choices = []
    
    for i in range(5):
        new_task = Task()
        
        # Get RL's choice
        current_state = agent.get_state(env.gpus)
        action = agent.choose_action(current_state, len(env.gpus))
        selected_gpu = env.gpus[action]
        
        rl_choices.append(selected_gpu.id)
        
        # Check if this is smart
        if selected_gpu.crashed:
            choice_status = "BAD - chose crashed GPU!"
        else:
            choice_status = "GOOD - chose working GPU"
        
        print(f"  Task {i+1}: RL chose GPU {selected_gpu.id} ({choice_status})")
        
        # Assign task and update
        selected_gpu.assign_task(new_task)
        
        # Update RL with reward
        reward = 0
        if not selected_gpu.crashed:
            reward += 5
        else:
            reward -= 40
        
        next_state = agent.get_state(env.gpus)
        agent.update(current_state, action, reward, next_state, len(env.gpus))
    
    print()
    print("RL Choice Summary:")
    from collections import Counter
    choice_counts = Counter(rl_choices)
    for gpu_id, count in choice_counts.items():
        print(f"  GPU {gpu_id}: chosen {count} times")
    
    print()
    print("Test 3: Check if RL learns to avoid crashed GPU over time...")
    
    # Reset and train RL a bit
    print("Training RL for 20 steps...")
    for step in range(20):
        # Generate random tasks
        for _ in range(3):
            task = Task()
            env.rl_scheduler(task)
        
        # Process tasks
        for gpu in env.gpus:
            gpu.process_tasks()
        
        # Let crashed GPUs recover
        for gpu in env.gpus:
            if gpu.crashed:
                gpu.cooldown_counter += 1
                if gpu.cooldown_counter >= gpu.cooldown_time:
                    gpu.crashed = False
                    gpu.current_memory = 0
                    gpu.task_queue = []
                    gpu.cooldown_counter = 0
    
    print()
    print("Final Test: RL choices after training...")
    
    # Crash GPU 1 again
    gpu1 = env.gpus[0]
    gpu1.current_memory = gpu1.memory_capacity + 10
    gpu1.crashed = True
    gpu1.crash_count += 1
    
    # Test choices again
    final_choices = []
    for i in range(5):
        new_task = Task()
        current_state = agent.get_state(env.gpus)
        action = agent.choose_action(current_state, len(env.gpus))
        selected_gpu = env.gpus[action]
        final_choices.append(selected_gpu.id)
        
        status = "BAD" if selected_gpu.crashed else "GOOD"
        print(f"  Task {i+1}: RL chose GPU {selected_gpu.id} ({status})")
    
    # Analyze improvement
    gpu1_choices_before = rl_choices.count(1)
    gpu1_choices_after = final_choices.count(1)
    
    print()
    print("Analysis:")
    print(f"Before training: RL chose crashed GPU 1 {gpu1_choices_before}/5 times")
    print(f"After training: RL chose crashed GPU 1 {gpu1_choices_after}/5 times")
    
    if gpu1_choices_after < gpu1_choices_before:
        print("RL LEARNED to avoid crashed GPUs!")
    elif gpu1_choices_after == 0:
        print("RL PERFECTLY avoids crashed GPUs!")
    else:
        print("RL still needs more training to avoid crashes.")

if __name__ == "__main__":
    test_rl_crash_switching()
