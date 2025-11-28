"""
Generate Balanced Reflection Memory (Success + Failure Cases)

This script generates reflection memories that include both successful and failed
experiences, providing a more balanced view for the agent.
"""

import json
import os
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / 'src'))

from litellm import completion

DATA_DIR = Path(__file__).parent.parent.parent.parent / 'data'


def load_simulation(filepath: str) -> dict:
    """Load simulation results from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def load_tasks(domain: str = 'airline') -> dict:
    """Load task definitions."""
    tasks_path = DATA_DIR / 'tau2' / 'domains' / domain / 'tasks.json'
    with open(tasks_path, 'r') as f:
        tasks = json.load(f)
    return {t['id']: t for t in tasks}


def load_policy(domain: str = 'airline') -> str:
    """Load domain policy."""
    policy_path = DATA_DIR / 'tau2' / 'domains' / domain / 'policy.md'
    with open(policy_path, 'r') as f:
        return f.read()


def extract_trajectory_summary(simulation: dict) -> str:
    """Extract a summary of the agent's actions from a simulation."""
    actions = []
    for msg in simulation['messages']:
        if msg.get('tool_calls'):
            for tc in msg['tool_calls']:
                if tc['name'] != 'retrieve_reflection_memory':
                    actions.append(f"- {tc['name']}({json.dumps(tc['arguments'])[:100]}...)")
        elif msg.get('role') == 'assistant' and msg.get('content'):
            content = msg['content'][:150] + "..." if len(msg.get('content', '')) > 150 else msg.get('content', '')
            actions.append(f"- [말함] {content}")
    
    return "\n".join(actions[:15])  # Limit to first 15 actions


def generate_success_reflection(
    task: dict,
    simulation: dict,
    policy: str,
    model: str = "gpt-4.1"
) -> str:
    """Generate a reflection for a successful task."""
    
    task_desc = task.get('description', {}).get('purpose', 'N/A')
    trajectory = extract_trajectory_summary(simulation)
    
    prompt = f"""You are analyzing a SUCCESSFUL customer service interaction. 
Extract the key patterns that led to success.

## Task Description
{task_desc}

## Agent's Action Sequence
{trajectory}

## Policy (Reference)
{policy[:3000]}...

---

Generate a CONCISE reflection in this exact format:

**Task Type**: [one of: booking, modification, cancellation, refund, compensation, inquiry]

**Situation**: [1-2 sentences describing the customer's request]

**Successful Pattern**:
1. [Key action that led to success]
2. [Another key action]
3. [Policy compliance point]

**Key Takeaway**: [One sentence about what made this interaction successful]

Keep it SHORT and ACTIONABLE. Focus on WHAT WORKED."""

    response = completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500
    )
    
    return response.choices[0].message.content


def generate_failure_reflection(
    task: dict,
    simulation: dict,
    policy: str,
    model: str = "gpt-4.1"
) -> str:
    """Generate a reflection for a failed task."""
    
    task_desc = task.get('description', {}).get('purpose', 'N/A')
    trajectory = extract_trajectory_summary(simulation)
    
    # Get evaluation details
    reward_info = simulation.get('reward_info', {})
    action_scores = reward_info.get('action_reward', {}).get('action_scores', [])
    failed_actions = [a for a in action_scores if a.get('reward', 1) == 0]
    
    prompt = f"""You are analyzing a FAILED customer service interaction.
Identify what went wrong and how to fix it.

## Task Description
{task_desc}

## Agent's Action Sequence
{trajectory}

## Failed Actions
{json.dumps(failed_actions, indent=2)[:500] if failed_actions else "No specific action failures recorded"}

## Policy (Reference)
{policy[:3000]}...

---

Generate a CONCISE reflection in this exact format:

**Task Type**: [one of: booking, modification, cancellation, refund, compensation, inquiry]

**Situation**: [1-2 sentences describing the customer's request]

**What Went Wrong**:
1. [Specific error made]
2. [Policy violation if any]

**Correct Approach**:
1. [What should have been done instead]
2. [Specific action to take]

**Key Lesson**: [One sentence about the critical mistake to avoid]

Keep it SHORT and ACTIONABLE. Focus on the SPECIFIC ERROR and FIX."""

    response = completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500
    )
    
    return response.choices[0].message.content


def generate_balanced_reflections(
    simulation_file: str,
    output_file: str,
    model: str = "gpt-4.1"
):
    """Generate balanced reflection memory from simulation results."""
    
    print(f"Loading simulations from {simulation_file}...")
    sim_data = load_simulation(simulation_file)
    
    print("Loading tasks and policy...")
    tasks = load_tasks()
    policy = load_policy()
    
    reflections = []
    
    for sim in sim_data['simulations']:
        task_id = sim['task_id']
        task = tasks.get(task_id)
        
        if not task:
            print(f"  Task {task_id} not found, skipping...")
            continue
        
        reward = sim['reward_info']['reward']
        is_success = reward == 1.0
        
        print(f"  Task {task_id}: {'✅ Success' if is_success else '❌ Failure'}", flush=True)
        
        try:
            if is_success:
                reflection_text = generate_success_reflection(task, sim, policy, model)
            else:
                reflection_text = generate_failure_reflection(task, sim, policy, model)
            
            reflections.append({
                'task_id': task_id,
                'outcome': 'success' if is_success else 'failure',
                'task_description': task.get('description', {}).get('purpose', ''),
                'reflection_text': reflection_text,
                'reward': reward
            })
            
            print(f"    Generated reflection ({len(reflection_text)} chars)", flush=True)
            
        except Exception as e:
            print(f"    Error: {e}", flush=True)
    
    # Save reflections
    output_data = {
        'source_file': simulation_file,
        'model': model,
        'total_reflections': len(reflections),
        'success_count': sum(1 for r in reflections if r['outcome'] == 'success'),
        'failure_count': sum(1 for r in reflections if r['outcome'] == 'failure'),
        'reflections': reflections
    }
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n✅ Saved {len(reflections)} reflections to {output_file}")
    print(f"   Success: {output_data['success_count']}, Failure: {output_data['failure_count']}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--simulation-file', type=str, 
                        default='data/simulations/airline_gpt51_train.json')
    parser.add_argument('--output-file', type=str,
                        default='data/reflection_memories/airline_gpt51/reflection_memory_balanced.json')
    parser.add_argument('--model', type=str, default='gpt-4.1')
    
    args = parser.parse_args()
    
    generate_balanced_reflections(
        simulation_file=args.simulation_file,
        output_file=args.output_file,
        model=args.model
    )

