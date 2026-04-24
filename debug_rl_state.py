#!/usr/bin/env python3
"""
Debug RL state to see why it's not learning to avoid crashes
"""

from environment import GPUEnvironment
from agent import RLAgent
from task import Task

def debug_rl_state():
    print("Debugging RL State and Learning")
    print("=" * 50)
    
    env = GPUEnvironment(scheduler="rl")
    agent = env.agent
    
    # Crash GPU 1
    gpu1 = env.gpus[0]
    gpu1.crashed = True
    gpu1.current_memory = gpu1.memory_capacity + 10
    
    print("After crashing GPU 1:")
    state = agent.get_state(env.gpus)
    print(f"Full state: {state}")
    print()
    
    # Show state per GPU
    for i, gpu in enumerate(env.gpus):
        start_idx = i * 4
        end_idx = start_idx + 4
        gpu_state = state[start_idx:end_idx]
        crashed_flag = gpu_state[3]
        print(f"GPU {gpu.id}: memory={gpu_state[0]:.3f}, queue={gpu_state[1]:.3f}, speed={gpu_state[2]:.1f}, crashed={crashed_flag}")
    
    print()
    
    # Test Q-table values
    print("Testing Q-table values for crashed vs working GPUs:")
    
    # Ensure state exists in Q-table
    if state not in agent.q_table:
        agent.q_table[state] = [0] * len(env.gpus)
    
    print(f"Q-values for current state: {agent.q_table[state]}")
    
    # Test actions and rewards
    print("\nTesting action rewards:")
    for i, gpu in enumerate(env.gpus):
        # Simulate choosing this GPU
        reward = 0
        reward -= gpu.get_queue_length()
        
        if not gpu.crashed:
            reward += 5
        else:
            reward -= 40  # Crash penalty
            reward -= 20  # Immediate penalty for choosing crashed GPU
        
        print(f"GPU {gpu.id}: reward={reward} (crashed={gpu.crashed})")
    
    print()
    
    # Manual Q-learning step
    print("Manual Q-learning update:")
    action = 0  # Choose crashed GPU 1
    reward = -65  # Expected reward for crashed GPU
    
    print(f"Before update - Q(state, action={action}): {agent.q_table[state][action]}")
    
    # Q-learning update
    best_next = max(agent.q_table[state])
    agent.q_table[state][action] += agent.alpha * (reward + agent.gamma * best_next - agent.q_table[state][action])
    
    print(f"After update - Q(state, action={action}): {agent.q_table[state][action]}")
    
    # Test multiple updates
    print("\nTraining RL to avoid crashed GPU 1...")
    for iteration in range(10):
        action = 0  # Always choose crashed GPU 1
        reward = -65  # Always get bad reward
        
        best_next = max(agent.q_table[state])
        agent.q_table[state][action] += agent.alpha * (reward + agent.gamma * best_next - agent.q_table[state][action])
        
        if iteration % 2 == 0:
            print(f"Iteration {iteration}: Q-value = {agent.q_table[state][action]:.2f}")
    
    print(f"\nFinal Q-values: {agent.q_table[state]}")
    
    # Test action choice after training
    print("\nTesting action choice after training:")
    agent.epsilon = 0  # No exploration
    action = agent.choose_action(state, len(env.gpus))
    chosen_gpu = env.gpus[action]
    
    print(f"RL chose GPU {chosen_gpu.id} (crashed={chosen_gpu.crashed})")
    
    if chosen_gpu.crashed:
        print("Still choosing crashed GPU - needs more training!")
    else:
        print("Successfully avoiding crashed GPU!")

if __name__ == "__main__":
    debug_rl_state()
