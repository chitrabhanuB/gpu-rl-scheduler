from environment import GPUEnvironment
import time

env = GPUEnvironment(scheduler="round_robin")

for i in range(30):
    env.step()
    env.print_status()
    time.sleep(0.5)

print("\nFINAL METRICS")
print(env.get_metrics())