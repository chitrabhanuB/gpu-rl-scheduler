#!/usr/bin/env python3
"""
Complete test for RL crash avoidance with fixes and expanded GPU cluster
"""

from environment import GPUEnvironment
from agent import RLAgent
from marl_agent import MARLAgent
from gpu import GPU
from task import Task
import numpy as np

def create_expanded_environment():
    """Create environment with more GPUs for better training"""
    from gpu import GPU
    
    class ExpandedGPUEnvironment(GPUEnvironment):
        def __init__(self, scheduler="random"):
            # Expanded GPU setup - 8 GPUs instead of 4
            self.gpus = [
                GPU(1),  # FAST, low memory
                GPU(2),  # SLOW, high memory  
                GPU(3),  # BALANCED
                GPU(4),  # ENERGY EFFICIENT
                GPU(1),  # Second FAST GPU
                GPU(2),  # Second SLOW GPU
                GPU(3),  # Second BALANCED GPU
                GPU(4),  # Second ENERGY EFFICIENT
            ]
            
            # Assign unique IDs to duplicated GPUs
            for i, gpu in enumerate(self.gpus[4:], start=5):
                gpu.id = i
            
            self.time_step = 0
            self.total_tasks = 0
            self.scheduler = scheduler
            self.rr_index = 0
            self.agent = RLAgent()
            self.marl_agents = [MARLAgent() for _ in self.gpus]
    
    return ExpandedGPUEnvironment(scheduler="rl")

def test_complete_rl_avoidance():
    print("Complete RL Crash Avoidance Test with Fixes")
    print("=" * 70)
    
    # Create expanded environment
    env = create_expanded_environment()
    agent = env.agent
    
    print(f"Expanded GPU Cluster: {len(env.gpus)} GPUs")
    for gpu in env.gpus:
        gpu_type = {1: "FAST", 2: "SLOW", 3: "BALANCED", 4: "EFFICIENT"}[gpu.id if gpu.id <= 4 else gpu.id-4]
        print(f"GPU {gpu.id}: {gpu_type}, Memory {gpu.memory_capacity}, Speed {gpu.speed}")
    print()
    
    # Test 1: Verify RL can see crash status in state
    print("Test 1: Verifying crash status in state representation...")
    state = agent.get_state(env.gpus)
    print(f"State length: {len(state)} (should be {len(env.gpus) * 4})")
    
    # Show state structure
    print("State structure per GPU: [memory_ratio, queue_ratio, speed, crashed_status]")
    for i, gpu in enumerate(env.gpus):
        start_idx = i * 4
        end_idx = start_idx + 4
        gpu_state = state[start_idx:end_idx]
        crashed_status = "CRASHED" if gpu_state[3] == 1 else "OK"
        print(f"GPU {gpu.id}: {gpu_state} -> {crashed_status}")
    print()
    
    # Test 2: Force crashes and test RL avoidance
    print("Test 2: Testing RL crash avoidance...")
    
    # Crash 3 random GPUs
    crashed_gpus = [1, 3, 6]  # Crash GPUs 1, 3, 6
    for gpu_id in crashed_gpus:
        gpu = env.gpus[gpu_id - 1]
        gpu.current_memory = gpu.memory_capacity + 20
        gpu.crashed = True
        gpu.crash_count += 1
        print(f"Crashed GPU {gpu.id}")
    
    print(f"\nCrashed GPUs: {crashed_gpus}")
    print(f"Available GPUs: {[g.id for g in env.gpus if not g.crashed]}")
    print()
    
    # Test RL choices
    print("Testing 20 RL decisions with crashed GPUs:")
    rl_choices = []
    good_choices = 0
    bad_choices = 0
    
    for i in range(20):
        new_task = Task()
        
        # Get RL choice
        current_state = agent.get_state(env.gpus)
        action = agent.choose_action(current_state, len(env.gpus))
        selected_gpu = env.gpus[action]
        rl_choices.append(selected_gpu.id)
        
        # Evaluate choice
        if selected_gpu.crashed:
            bad_choices += 1
            status = "BAD - chose crashed GPU!"
        else:
            good_choices += 1
            status = "GOOD - chose working GPU"
        
        print(f"  Task {i+1:2d}: RL chose GPU {selected_gpu.id} ({status})")
        
        # Assign task and update RL
        selected_gpu.assign_task(new_task)
        
        # Calculate reward
        reward = 0
        reward -= selected_gpu.get_queue_length()
        
        if not selected_gpu.crashed:
            reward += 5
        else:
            reward -= 40  # Crash penalty
            reward -= 20  # Immediate penalty for choosing crashed GPU
        
        # Update RL
        next_state = agent.get_state(env.gpus)
        agent.update(current_state, action, reward, next_state, len(env.gpus))
    
    print()
    print("Results Summary:")
    print(f"Good choices (working GPUs): {good_choices}/20 ({good_choices/20*100:.1f}%)")
    print(f"Bad choices (crashed GPUs): {bad_choices}/20 ({bad_choices/20*100:.1f}%)")
    print()
    
    # Test 3: Train RL extensively and retest
    print("Test 3: Training RL for 100 episodes...")
    
    training_episodes = 100
    for episode in range(training_episodes):
        # Random crash scenario
        np.random.shuffle(env.gpus)
        num_crashes = np.random.randint(1, 4)
        
        # Crash random GPUs
        for gpu in env.gpus[:num_crashes]:
            gpu.crashed = True
            gpu.current_memory = gpu.memory_capacity + 10
        
        # Train for 10 steps per episode
        for step in range(10):
            task = Task()
            env.rl_scheduler(task)
        
        # Recover all GPUs
        for gpu in env.gpus:
            gpu.crashed = False
            gpu.current_memory = 0
            gpu.task_queue = []
        
        # Decay epsilon
        agent.decay_epsilon()
        
        if (episode + 1) % 20 == 0:
            print(f"  Completed episode {episode + 1}/{training_episodes}, Epsilon: {agent.epsilon:.3f}")
    
    print()
    print("Test 4: Final performance test after training...")
    
    # Reset crashes
    for gpu_id in crashed_gpus:
        gpu = env.gpus[gpu_id - 1]
        gpu.crashed = True
        gpu.current_memory = gpu.memory_capacity + 20
    
    # Test final performance
    final_good = 0
    final_bad = 0
    
    for i in range(20):
        task = Task()
        current_state = agent.get_state(env.gpus)
        action = agent.choose_action(current_state, len(env.gpus))
        selected_gpu = env.gpus[action]
        
        if selected_gpu.crashed:
            final_bad += 1
        else:
            final_good += 1
        
        selected_gpu.assign_task(task)
        
        # Update with rewards
        reward = 0
        reward -= selected_gpu.get_queue_length()
        if not selected_gpu.crashed:
            reward += 5
        else:
            reward -= 40
            reward -= 20
        
        next_state = agent.get_state(env.gpus)
        agent.update(current_state, action, reward, next_state, len(env.gpus))
    
    print()
    print("FINAL RESULTS:")
    print(f"Before training: {good_choices}/20 good choices ({good_choices/20*100:.1f}%)")
    print(f"After training:  {final_good}/20 good choices ({final_good/20*100:.1f}%)")
    print(f"Improvement: {final_good - good_choices} better choices")
    
    if final_good >= 18:
        print("EXCELLENT: RL consistently avoids crashed GPUs!")
    elif final_good >= 15:
        print("GOOD: RL mostly avoids crashed GPUs!")
    elif final_good >= 12:
        print("FAIR: RL is learning but needs more training!")
    else:
        print("NEEDS WORK: RL still struggles with crash avoidance!")
    
    print()
    print("Key Improvements Made:")
    print("1. Added crash status to state representation")
    print("2. Added immediate penalty (-20) for choosing crashed GPUs")
    print("3. Expanded to 8 GPUs for better training diversity")
    print("4. Extensive training with random crash scenarios")

if __name__ == "__main__":
    test_complete_rl_avoidance()
