#!/usr/bin/env python3
"""
Test script to verify task deadlines and priority modifications
"""

from task import Task

def test_task_modifications():
    print("Testing Task Deadlines and Priority Modifications")
    print("=" * 60)
    
    # Create multiple tasks to see the variety
    print("Creating 5 tasks with deadlines and priorities:")
    print()
    
    for i in range(5):
        task = Task()
        
        # Determine priority text
        priority_text = {1: "LOW", 2: "MEDIUM", 3: "HIGH"}[task.priority]
        
        print(f"Task {i+1}:")
        print(f"  Memory Required: {task.memory_required}")
        print(f"  Execution Time: {task.execution_time}")
        print(f"  Priority: {task.priority} ({priority_text})")
        print(f"  Deadline: {task.deadline} time units")
        print(f"  Arrival Time: {task.arrival_time:.2f}")
        print(f"  Task Type: {task.task_type}")
        print()
    
    print("DEADLINES: Tasks must complete within 5-15 time units")
    print("PRIORITY: High priority tasks (3) should be scheduled first")
    print("ARRIVAL TIME: Tracks when task entered system")
    print()
    print("This makes scheduling much harder for RL!")
    print("   - Must meet deadlines")
    print("   - Must respect priorities") 
    print("   - Must consider GPU capabilities")
    print("   - Must handle memory constraints")

if __name__ == "__main__":
    test_task_modifications()
