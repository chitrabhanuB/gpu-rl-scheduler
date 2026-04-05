# from environment import GPUEnvironment
# import matplotlib.pyplot as plt


# def run_simulation(scheduler_name):
#     print("\n==============================")
#     print(f" Running Scheduler: {scheduler_name.upper()}")
#     print("==============================\n")

#     env = GPUEnvironment(scheduler=scheduler_name)

#     for step in range(30):
#         print(f"\n--- Time Step: {step+1} ---")
#         env.step()

#         print(
#             f"GPU 1 | Mem: {env.gpu1.current_memory} | "
#             f"Queue: {len(env.gpu1.task_queue)} | "
#             f"Temp: {env.gpu1.temperature} | "
#             f"Crashed: {env.gpu1.crashed}"
#         )

#         print(
#             f"GPU 2 | Mem: {env.gpu2.current_memory} | "
#             f"Queue: {len(env.gpu2.task_queue)} | "
#             f"Temp: {env.gpu2.temperature} | "
#             f"Crashed: {env.gpu2.crashed}"
#         )

#     return env.get_metrics()


# # Run all schedulers
# fcfs_metrics = run_simulation("fcfs")
# rr_metrics = run_simulation("round_robin")
# ll_metrics = run_simulation("least_loaded")
# rl_metrics = run_simulation("rl")

# print("\nFINAL COMPARISON")
# print("------------------------------------------------")
# print("Scheduler        Latency    Completed    Crashes")
# print("------------------------------------------------")

# print(f"FCFS             {fcfs_metrics['latency']}         {fcfs_metrics['completed']}          {fcfs_metrics['crashes']}")
# print(f"Round Robin      {rr_metrics['latency']}         {rr_metrics['completed']}          {rr_metrics['crashes']}")
# print(f"Least Loaded     {ll_metrics['latency']}         {ll_metrics['completed']}          {ll_metrics['crashes']}")
# print(f"RL               {rl_metrics['latency']}         {rl_metrics['completed']}          {rl_metrics['crashes']}")

# schedulers = ["FCFS", "Round Robin", "Least Loaded", "RL"]

# latency = [
#     fcfs_metrics["latency"],
#     rr_metrics["latency"],
#     ll_metrics["latency"],
#     rl_metrics["latency"]
# ]

# completed = [
#     fcfs_metrics["completed"],
#     rr_metrics["completed"],
#     ll_metrics["completed"],
#     rl_metrics["completed"]
# ]

# crashes = [
#     fcfs_metrics["crashes"],
#     rr_metrics["crashes"],
#     ll_metrics["crashes"],
#     rl_metrics["crashes"]
# ]

# colors = ["gold", "royalblue", "seagreen", "crimson"]

# plt.figure()
# plt.bar(schedulers, latency, color=colors)
# plt.title("Latency Comparison")

# plt.figure()
# plt.bar(schedulers, completed, color=colors)
# plt.title("Completed Tasks")

# plt.figure()
# plt.bar(schedulers, crashes, color=colors)
# plt.title("Crash Comparison")

# plt.show()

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


# -----------------------------
# RUN TRADITIONAL SCHEDULERS
# -----------------------------
fcfs_metrics = run_simulation("fcfs")
rr_metrics = run_simulation("round_robin")
ll_metrics = run_simulation("least_loaded")


# -----------------------------
# TRAIN RL
# -----------------------------
print("\nTraining RL agent...")
train_env = GPUEnvironment(scheduler="rl")

for _ in range(300):
    train_env.step()


# -----------------------------
# TEST RL (USE TRAINED AGENT)
# -----------------------------
rl_env = GPUEnvironment(scheduler="rl")
rl_env.agent = train_env.agent

rl_metrics = run_simulation("rl")   # reuse same function


# -----------------------------
# FINAL COMPARISON
# -----------------------------
print("\nFINAL COMPARISON")
print("------------------------------------------------")
print("Scheduler        Latency    Completed    Crashes")
print("------------------------------------------------")

print(f"FCFS             {fcfs_metrics['latency']}         {fcfs_metrics['completed']}          {fcfs_metrics['crashes']}")
print(f"Round Robin      {rr_metrics['latency']}         {rr_metrics['completed']}          {rr_metrics['crashes']}")
print(f"Least Loaded     {ll_metrics['latency']}         {ll_metrics['completed']}          {ll_metrics['crashes']}")
print(f"RL               {rl_metrics['latency']}         {rl_metrics['completed']}          {rl_metrics['crashes']}")


# -----------------------------
# PLOTS
# -----------------------------
schedulers = ["FCFS", "Round Robin", "Least Loaded", "RL"]

latency = [
    fcfs_metrics["latency"],
    rr_metrics["latency"],
    ll_metrics["latency"],
    rl_metrics["latency"]
]

completed = [
    fcfs_metrics["completed"],
    rr_metrics["completed"],
    ll_metrics["completed"],
    rl_metrics["completed"]
]

crashes = [
    fcfs_metrics["crashes"],
    rr_metrics["crashes"],
    ll_metrics["crashes"],
    rl_metrics["crashes"]
]


plt.figure(figsize=(15, 5))

# 🔹 Latency
plt.subplot(1, 3, 1)
plt.bar(schedulers, latency)
plt.title("Latency Comparison")

# 🔹 Completed Tasks
plt.subplot(1, 3, 2)
plt.bar(schedulers, completed)
plt.title("Completed Tasks")

# 🔹 Crashes
plt.subplot(1, 3, 3)
plt.bar(schedulers, crashes)
plt.title("Crash Comparison")

plt.tight_layout()
plt.show()