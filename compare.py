from environment import GPUEnvironment
import matplotlib.pyplot as plt


def run_simulation(scheduler_name):
    print("\n==============================")
    print(f" Running Scheduler: {scheduler_name.upper()}")
    print("==============================\n")

    env = GPUEnvironment(scheduler=scheduler_name)

    for step in range(30):
        print(f"\n--- Time Step: {step+1} ---")
        env.step()

        print(
            f"GPU 1 | Mem: {env.gpu1.current_memory} | "
            f"Queue: {len(env.gpu1.task_queue)} | "
            f"Temp: {env.gpu1.temperature} | "
            f"Crashed: {env.gpu1.crashed}"
        )

        print(
            f"GPU 2 | Mem: {env.gpu2.current_memory} | "
            f"Queue: {len(env.gpu2.task_queue)} | "
            f"Temp: {env.gpu2.temperature} | "
            f"Crashed: {env.gpu2.crashed}"
        )

    return env.get_metrics()


# Run all schedulers
fcfs_metrics = run_simulation("fcfs")
rr_metrics = run_simulation("round_robin")
ll_metrics = run_simulation("least_loaded")

print("\nFINAL COMPARISON")
print("------------------------------------------------")
print("Scheduler        Latency    Completed    Crashes")
print("------------------------------------------------")

print(f"FCFS             {fcfs_metrics['latency']}         {fcfs_metrics['completed']}          {fcfs_metrics['crashes']}")
print(f"Round Robin      {rr_metrics['latency']}         {rr_metrics['completed']}          {rr_metrics['crashes']}")
print(f"Least Loaded     {ll_metrics['latency']}         {ll_metrics['completed']}          {ll_metrics['crashes']}")

schedulers = ["FCFS", "Round Robin", "Least Loaded"]

latency = [
    fcfs_metrics["latency"],
    rr_metrics["latency"],
    ll_metrics["latency"]
]

completed = [
    fcfs_metrics["completed"],
    rr_metrics["completed"],
    ll_metrics["completed"]
]

crashes = [
    fcfs_metrics["crashes"],
    rr_metrics["crashes"],
    ll_metrics["crashes"]
]


colors = ["gold", "royalblue", "seagreen"]

plt.figure()
plt.bar(schedulers, latency, color=colors)
plt.title("Latency Comparison")
plt.ylabel("Total Latency")

plt.figure()
plt.bar(schedulers, completed, color=colors)
plt.title("Completed Tasks Comparison")
plt.ylabel("Tasks Completed")

plt.figure()
plt.bar(schedulers, crashes, color=colors)
plt.title("Crash Comparison")
plt.ylabel("Crash Count")

plt.show()