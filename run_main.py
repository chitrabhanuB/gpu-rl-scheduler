from environment import GPUEnvironment
import time

env = GPUEnvironment(scheduler="round_robin")

for i in range(10):
    env.step()
    metrics = env.get_metrics()
    print(f"Step {i+1}: Avg Latency={metrics['avg_latency']:.2f}, Completed={metrics['completed']}, Crashes={metrics['crashes']}, Load Imbalance={metrics['load_imbalance']}")
    
    # Show GPU status
    for gpu in env.gpus:
        print(f"  GPU {gpu.id}: Mem={gpu.current_memory}/{gpu.memory_capacity}, Speed={gpu.speed}, Energy={gpu.energy_rate}, Queue={gpu.get_queue_length()}, Crashed={gpu.crashed}, Crash Count={gpu.crash_count}")
    print("-" * 70)
    time.sleep(0.5)

print("\nFINAL METRICS")
final_metrics = env.get_metrics()
print(f"Average Latency per task: {final_metrics['avg_latency']:.2f}")
print(f"Total Completed: {final_metrics['completed']}")
print(f"Total Crashes: {final_metrics['crashes']}")
print(f"Load Imbalance: {final_metrics['load_imbalance']}")
