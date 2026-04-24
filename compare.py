from environment import GPUEnvironment
import matplotlib.pyplot as plt

print("Starting program...")


def run_simulation(scheduler_name):
    print("\n==============================")
    print(f" Running Scheduler: {scheduler_name.upper()}")
    print("==============================\n")

    env = GPUEnvironment(scheduler=scheduler_name)

    for step in range(30):
        print(f"\n--- Time Step: {step+1} ---")
        env.step()

        for i, gpu in enumerate(env.gpus):
            print(
                f"GPU {i+1} | Mem: {gpu.current_memory} | "
                f"Queue: {len(gpu.task_queue)} | "
                f"Temp: {gpu.temperature} | "
                f"Crashed: {gpu.crashed}"
            )

    return env.get_metrics()


# -----------------------
# RUN BASELINES
# -----------------------

fcfs_metrics = run_simulation("fcfs")
rr_metrics = run_simulation("round_robin")
ll_metrics = run_simulation("least_loaded")
marl_metrics = run_simulation("marl")


# -----------------------
# TRAIN RL
# -----------------------

print("\nTraining RL agent...")

train_env = GPUEnvironment(scheduler="rl")

for episode in range(300):

    train_env = GPUEnvironment(scheduler="rl")

    for step in range(30):
        train_env.step()

    if episode % 50 == 0:
        print(f"Episode {episode}")

train_env.agent.epsilon = 0.05


# -----------------------
# TEST RL
# -----------------------

rl_env = GPUEnvironment(scheduler="rl")
rl_env.agent = train_env.agent

rl_metrics = run_simulation("rl")


# -----------------------
# FINAL TABLE
# -----------------------

print("\nFINAL COMPARISON")
print("-------------------------------------------------------------")
print("Scheduler        Latency    Completed    Crashes")
print("-------------------------------------------------------------")

print(f"FCFS             {fcfs_metrics['latency']}         {fcfs_metrics['completed']}          {fcfs_metrics['crashes']}")
print(f"Round Robin      {rr_metrics['latency']}         {rr_metrics['completed']}          {rr_metrics['crashes']}")
print(f"Least Loaded     {ll_metrics['latency']}         {ll_metrics['completed']}          {ll_metrics['crashes']}")
print(f"MARL             {marl_metrics['latency']}         {marl_metrics['completed']}          {marl_metrics['crashes']}")
print(f"RL               {rl_metrics['latency']}         {rl_metrics['completed']}          {rl_metrics['crashes']}")


# -----------------------
# PLOTS
# -----------------------

schedulers = ["FCFS", "Round Robin", "Least Loaded", "MARL", "RL"]

latency = [
    fcfs_metrics["latency"],
    rr_metrics["latency"],
    ll_metrics["latency"],
    marl_metrics["latency"],
    rl_metrics["latency"]
]

completed = [
    fcfs_metrics["completed"],
    rr_metrics["completed"],
    ll_metrics["completed"],
    marl_metrics["completed"],
    rl_metrics["completed"]
]

crashes = [
    fcfs_metrics["crashes"],
    rr_metrics["crashes"],
    ll_metrics["crashes"],
    marl_metrics["crashes"],
    rl_metrics["crashes"]
]


plt.figure(figsize=(18, 5))

plt.subplot(1, 3, 1)
plt.bar(schedulers, latency)
plt.title("Latency Comparison")

plt.subplot(1, 3, 2)
plt.bar(schedulers, completed)
plt.title("Completed Tasks")

plt.subplot(1, 3, 3)
plt.bar(schedulers, crashes)
plt.title("Crash Comparison")

plt.tight_layout()
plt.show()