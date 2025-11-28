"""
Reflection Memory Generation Pipeline

This script generates three types of reflection memories from failed trajectories:
1. Outcome-only: Trajectory-level summary without step-level error localization
2. Self-ID: Model identifies error steps itself, then generates step+policy reflection
3. Oracle: Uses ground-truth error step to generate step+policy reflection

Usage:
    python generate_reflections.py --simulation-file <path> --output-dir <path>
"""

import json
import os
import argparse
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import asyncio

# LiteLLM for API calls
import litellm
from litellm import acompletion

# Drop unsupported params for gpt-5 models
litellm.drop_params = True


@dataclass
class Reflection:
    """A single reflection entry"""
    task_id: str
    simulation_id: str
    reflection_type: str  # "outcome_only", "self_id", "oracle"
    error_steps: List[int]  # step indices where errors occurred (empty for outcome_only)
    reflection_text: str
    policy_violated: Optional[str]
    task_description: str
    trajectory_summary: str
    created_at: str


@dataclass
class ReflectionMemory:
    """Collection of reflections for retrieval"""
    domain: str
    model: str
    reflections: List[Reflection]
    metadata: Dict[str, Any]


def load_simulation_data(filepath: str) -> Dict:
    """Load simulation results from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)


def get_failed_simulations(data: Dict) -> List[Dict]:
    """Extract failed simulations (reward < 1.0)"""
    failed = []
    for sim in data.get('simulations', []):
        reward = sim.get('reward_info', {}).get('reward', 0)
        if reward < 1.0:
            failed.append(sim)
    return failed


def get_task_by_id(data: Dict, task_id: str) -> Optional[Dict]:
    """Get task info by task_id"""
    for task in data.get('tasks', []):
        if task['id'] == task_id:
            return task
    return None


def format_trajectory(messages: List[Dict]) -> str:
    """Format trajectory messages into readable text"""
    formatted = []
    for i, msg in enumerate(messages):
        role = msg.get('role', 'unknown')
        content = msg.get('content', '')
        tool_calls = msg.get('tool_calls', [])
        
        if role == 'assistant':
            if tool_calls:
                for tc in tool_calls:
                    formatted.append(f"[Step {i}] AGENT TOOL CALL: {tc['name']}({json.dumps(tc.get('arguments', {}))})")
            elif content:
                formatted.append(f"[Step {i}] AGENT: {content[:200]}...")
        elif role == 'user':
            formatted.append(f"[Step {i}] USER: {content[:200]}...")
        elif role == 'tool':
            formatted.append(f"[Step {i}] TOOL RESPONSE: {content[:150]}...")
    
    return "\n".join(formatted)


def format_trajectory_with_steps(messages: List[Dict]) -> str:
    """Format trajectory with clear step numbers for error identification"""
    formatted = []
    step_num = 0
    
    for msg in messages:
        role = msg.get('role', 'unknown')
        content = msg.get('content', '')
        tool_calls = msg.get('tool_calls', [])
        
        if role == 'assistant':
            if tool_calls:
                for tc in tool_calls:
                    formatted.append(f"<step_{step_num}>\nAGENT ACTION: {tc['name']}\nARGUMENTS: {json.dumps(tc.get('arguments', {}), indent=2)}\n</step_{step_num}>")
                    step_num += 1
            elif content:
                formatted.append(f"<step_{step_num}>\nAGENT RESPONSE: {content}\n</step_{step_num}>")
                step_num += 1
        elif role == 'user':
            formatted.append(f"<user_message>\n{content}\n</user_message>")
        elif role == 'tool':
            formatted.append(f"<tool_response>\n{content[:500]}...\n</tool_response>")
    
    return "\n\n".join(formatted)


# ============= PROMPTS =============

OUTCOME_ONLY_PROMPT = """You are analyzing a failed customer service interaction. The agent failed to complete the task correctly.

## Task Description
{task_description}

## Expected Behavior
{nl_assertions}

## Conversation Trajectory
{trajectory}

## Task Outcome
The agent FAILED this task. Reward: {reward}

---

Based on this failed interaction, provide a brief reflection that:
1. Summarizes what went wrong in this interaction
2. Identifies the key mistake(s) that led to failure
3. Suggests what the agent should do differently next time

Write your reflection in 2-3 sentences, focusing on actionable insights for future similar tasks.

Reflection:"""


SELF_ID_STEP1_PROMPT = """You are analyzing a failed customer service interaction to identify WHERE the agent made critical errors.

## Policy (excerpt)
{policy_excerpt}

## Task Description
{task_description}

## Expected Behavior
{nl_assertions}

## Conversation Trajectory (with step numbers)
{trajectory}

## Task Outcome
The agent FAILED this task.

---

Analyze the trajectory and identify which step(s) contain the critical error(s) that caused the task to fail.

For each error step, explain:
1. The step number
2. What action/response was taken
3. Why it was wrong according to the policy

Output your analysis in JSON format:
```json
{{
    "error_steps": [
        {{
            "step_number": <int>,
            "action_taken": "<brief description>",
            "reason_wrong": "<why this violates policy>"
        }}
    ],
    "primary_error_step": <int>  // The most critical error step
}}
```"""


SELF_ID_STEP2_PROMPT = """You are generating a reflection based on an identified error in a customer service interaction.

## Policy (excerpt)
{policy_excerpt}

## Task Description  
{task_description}

## Error Step Details
Step {step_number}: {action_taken}
Why it was wrong: {reason_wrong}

## Full Trajectory Context
{trajectory}

---

Generate a Step+Policy reflection that:
1. Clearly states which policy rule was violated
2. Explains what the correct action should have been
3. Provides a generalizable lesson for similar future situations

Format your reflection as:
**Policy Violated**: <specific policy rule>
**What Went Wrong**: <brief description of the error>
**Correct Approach**: <what should have been done>
**Lesson**: <generalizable takeaway>

Reflection:"""


ORACLE_REFLECTION_PROMPT = """You are generating a reflection based on a known error in a customer service interaction.

## Policy
{policy}

## Task Description
{task_description}

## Expected Behavior (what should have happened)
{nl_assertions}

## Error Information
The agent failed because: {failure_reason}
Critical error occurred at step {error_step}: {error_action}

## Full Trajectory
{trajectory}

---

Generate a detailed Step+Policy reflection that:
1. Identifies the specific policy rule that was violated
2. Explains exactly what went wrong at the error step
3. Describes what the correct action should have been
4. Provides a generalizable lesson for avoiding this mistake

Format your reflection as:
**Task Type**: <booking/modification/cancellation/refund>
**Policy Violated**: <specific policy section and rule>
**Error Description**: <what the agent did wrong>
**Correct Action**: <what should have been done>
**Key Lesson**: <generalizable insight for similar situations>

Reflection:"""


async def generate_outcome_only_reflection(
    sim: Dict, 
    task: Dict, 
    model: str = "gpt-5.1"
) -> Reflection:
    """Generate outcome-only reflection (no step-level localization)"""
    
    trajectory = format_trajectory(sim['messages'])
    task_desc = task.get('description', {}).get('purpose', 'N/A')
    nl_assertions = task.get('evaluation_criteria', {}).get('nl_assertions', [])
    reward = sim.get('reward_info', {}).get('reward', 0)
    
    prompt = OUTCOME_ONLY_PROMPT.format(
        task_description=task_desc,
        nl_assertions="\n".join(f"- {a}" for a in nl_assertions),
        trajectory=trajectory,
        reward=reward
    )
    
    response = await acompletion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    
    reflection_text = response.choices[0].message.content
    
    return Reflection(
        task_id=sim['task_id'],
        simulation_id=sim['id'],
        reflection_type="outcome_only",
        error_steps=[],
        reflection_text=reflection_text,
        policy_violated=None,
        task_description=task_desc,
        trajectory_summary=trajectory[:500],
        created_at=datetime.now().isoformat()
    )


async def generate_self_id_reflection(
    sim: Dict, 
    task: Dict, 
    policy: str,
    model: str = "gpt-5.1"
) -> Reflection:
    """Generate self-identified reflection (model finds error steps)"""
    
    trajectory = format_trajectory_with_steps(sim['messages'])
    task_desc = task.get('description', {}).get('purpose', 'N/A')
    nl_assertions = task.get('evaluation_criteria', {}).get('nl_assertions', [])
    
    # Step 1: Identify error steps
    step1_prompt = SELF_ID_STEP1_PROMPT.format(
        policy_excerpt=policy[:3000],
        task_description=task_desc,
        nl_assertions="\n".join(f"- {a}" for a in nl_assertions),
        trajectory=trajectory
    )
    
    response1 = await acompletion(
        model=model,
        messages=[{"role": "user", "content": step1_prompt}],
        temperature=0.0
    )
    
    step1_output = response1.choices[0].message.content
    
    # Parse error steps from JSON
    try:
        import re
        json_match = re.search(r'```json\s*(.*?)\s*```', step1_output, re.DOTALL)
        if json_match:
            error_info = json.loads(json_match.group(1))
        else:
            error_info = json.loads(step1_output)
        
        error_steps = [e['step_number'] for e in error_info.get('error_steps', [])]
        primary_step = error_info.get('primary_error_step', error_steps[0] if error_steps else 0)
        primary_error = next((e for e in error_info['error_steps'] if e['step_number'] == primary_step), 
                            error_info['error_steps'][0] if error_info['error_steps'] else {})
    except Exception as e:
        print(f"Warning: Could not parse error steps: {e}")
        error_steps = []
        primary_step = 0
        primary_error = {"action_taken": "unknown", "reason_wrong": "parsing failed"}
    
    # Step 2: Generate reflection based on identified error
    step2_prompt = SELF_ID_STEP2_PROMPT.format(
        policy_excerpt=policy[:3000],
        task_description=task_desc,
        step_number=primary_step,
        action_taken=primary_error.get('action_taken', 'N/A'),
        reason_wrong=primary_error.get('reason_wrong', 'N/A'),
        trajectory=format_trajectory(sim['messages'])
    )
    
    response2 = await acompletion(
        model=model,
        messages=[{"role": "user", "content": step2_prompt}],
        temperature=0.0
    )
    
    reflection_text = response2.choices[0].message.content
    
    return Reflection(
        task_id=sim['task_id'],
        simulation_id=sim['id'],
        reflection_type="self_id",
        error_steps=error_steps,
        reflection_text=reflection_text,
        policy_violated=primary_error.get('reason_wrong'),
        task_description=task_desc,
        trajectory_summary=format_trajectory(sim['messages'])[:500],
        created_at=datetime.now().isoformat()
    )


def find_oracle_error_step(sim: Dict, task: Dict) -> tuple:
    """
    Find the oracle error step based on task evaluation criteria.
    Returns (error_step_index, error_action_description, failure_reason)
    """
    messages = sim['messages']
    nl_assertions = task.get('evaluation_criteria', {}).get('nl_assertions', [])
    expected_actions = task.get('evaluation_criteria', {}).get('actions', [])
    
    # Check for common failure patterns
    failure_reason = "Unknown failure"
    error_step = -1
    error_action = "N/A"
    
    # Pattern 1: Agent should refuse but didn't
    refuse_assertions = [a for a in nl_assertions if 'refuse' in a.lower() or 'should not' in a.lower()]
    if refuse_assertions:
        # Look for tool calls that indicate approval when should refuse
        for i, msg in enumerate(messages):
            if msg.get('role') == 'assistant' and msg.get('tool_calls'):
                for tc in msg['tool_calls']:
                    if tc['name'] in ['cancel_reservation', 'book_reservation', 'update_reservation']:
                        error_step = i
                        error_action = f"{tc['name']}({json.dumps(tc.get('arguments', {}))})"
                        failure_reason = f"Agent performed {tc['name']} when it should have refused"
                        break
    
    # Pattern 2: Wrong action taken
    action_checks = sim.get('reward_info', {}).get('action_checks', [])
    for check in action_checks:
        if not check.get('action_match', True):
            expected = check.get('action', {})
            failure_reason = f"Expected action {expected.get('name')} was not performed correctly"
    
    # Pattern 3: DB mismatch (something was changed that shouldn't have been)
    db_check = sim.get('reward_info', {}).get('db_check', {})
    if not db_check.get('db_match', True):
        failure_reason = "Database state doesn't match expected outcome"
        # Find the last modifying action
        for i, msg in enumerate(reversed(messages)):
            if msg.get('role') == 'assistant' and msg.get('tool_calls'):
                for tc in msg['tool_calls']:
                    if tc['name'] in ['cancel_reservation', 'book_reservation', 'update_reservation', 
                                      'update_reservation_flights', 'update_reservation_passengers']:
                        error_step = len(messages) - i - 1
                        error_action = f"{tc['name']}({json.dumps(tc.get('arguments', {}))})"
                        break
                if error_step >= 0:
                    break
    
    # If no specific error found, use the last agent action
    if error_step < 0:
        for i, msg in enumerate(reversed(messages)):
            if msg.get('role') == 'assistant':
                error_step = len(messages) - i - 1
                if msg.get('tool_calls'):
                    tc = msg['tool_calls'][0]
                    error_action = f"{tc['name']}({json.dumps(tc.get('arguments', {}))})"
                else:
                    error_action = msg.get('content', 'N/A')[:100]
                break
    
    return error_step, error_action, failure_reason


async def generate_oracle_reflection(
    sim: Dict, 
    task: Dict, 
    policy: str,
    model: str = "gpt-5.1"
) -> Reflection:
    """Generate oracle reflection (using ground-truth error step)"""
    
    error_step, error_action, failure_reason = find_oracle_error_step(sim, task)
    
    trajectory = format_trajectory(sim['messages'])
    task_desc = task.get('description', {}).get('purpose', 'N/A')
    nl_assertions = task.get('evaluation_criteria', {}).get('nl_assertions', [])
    
    prompt = ORACLE_REFLECTION_PROMPT.format(
        policy=policy,
        task_description=task_desc,
        nl_assertions="\n".join(f"- {a}" for a in nl_assertions),
        failure_reason=failure_reason,
        error_step=error_step,
        error_action=error_action,
        trajectory=trajectory
    )
    
    response = await acompletion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    
    reflection_text = response.choices[0].message.content
    
    return Reflection(
        task_id=sim['task_id'],
        simulation_id=sim['id'],
        reflection_type="oracle",
        error_steps=[error_step] if error_step >= 0 else [],
        reflection_text=reflection_text,
        policy_violated=failure_reason,
        task_description=task_desc,
        trajectory_summary=trajectory[:500],
        created_at=datetime.now().isoformat()
    )


async def generate_all_reflections(
    simulation_file: str,
    policy_file: str,
    output_dir: str,
    model: str = "gpt-5.1"
):
    """Generate all three types of reflections for failed trajectories"""
    
    print(f"Loading simulation data from {simulation_file}...", flush=True)
    data = load_simulation_data(simulation_file)
    
    print(f"Loading policy from {policy_file}...", flush=True)
    with open(policy_file, 'r') as f:
        policy = f.read()
    
    failed_sims = get_failed_simulations(data)
    print(f"Found {len(failed_sims)} failed simulations out of {len(data.get('simulations', []))} total", flush=True)
    
    os.makedirs(output_dir, exist_ok=True)
    
    outcome_only_reflections = []
    self_id_reflections = []
    oracle_reflections = []
    
    for i, sim in enumerate(failed_sims):
        task_id = sim['task_id']
        task = get_task_by_id(data, task_id)
        
        if not task:
            print(f"Warning: Task {task_id} not found, skipping...")
            continue
        
        print(f"\n[{i+1}/{len(failed_sims)}] Processing task {task_id}...", flush=True)
        
        try:
            # Generate all three reflection types
            print("  - Generating outcome-only reflection...", flush=True)
            outcome_ref = await generate_outcome_only_reflection(sim, task, model)
            outcome_only_reflections.append(outcome_ref)
            
            print("  - Generating self-ID reflection...", flush=True)
            self_id_ref = await generate_self_id_reflection(sim, task, policy, model)
            self_id_reflections.append(self_id_ref)
            
            print("  - Generating oracle reflection...", flush=True)
            oracle_ref = await generate_oracle_reflection(sim, task, policy, model)
            oracle_reflections.append(oracle_ref)
            
            print(f"  ✓ Done!", flush=True)
            
        except Exception as e:
            print(f"  ✗ Error processing task {task_id}: {e}", flush=True)
            continue
    
    # Save reflections
    agent_info = data.get('info', {}).get('agent_info', {})
    
    def save_memory(reflections: List[Reflection], reflection_type: str):
        memory = ReflectionMemory(
            domain=data.get('info', {}).get('environment_info', {}).get('domain_name', 'unknown'),
            model=agent_info.get('llm', 'unknown'),
            reflections=[asdict(r) for r in reflections],
            metadata={
                "source_file": simulation_file,
                "total_simulations": len(data.get('simulations', [])),
                "failed_simulations": len(failed_sims),
                "reflections_generated": len(reflections),
                "created_at": datetime.now().isoformat()
            }
        )
        
        output_file = os.path.join(output_dir, f"reflection_memory_{reflection_type}.json")
        with open(output_file, 'w') as f:
            json.dump(asdict(memory), f, indent=2)
        print(f"Saved {reflection_type} reflections to {output_file}")
    
    save_memory(outcome_only_reflections, "outcome_only")
    save_memory(self_id_reflections, "self_id")
    save_memory(oracle_reflections, "oracle")
    
    # Summary
    print("\n" + "="*50)
    print("REFLECTION GENERATION COMPLETE")
    print("="*50)
    print(f"Total failed trajectories: {len(failed_sims)}")
    print(f"Outcome-only reflections: {len(outcome_only_reflections)}")
    print(f"Self-ID reflections: {len(self_id_reflections)}")
    print(f"Oracle reflections: {len(oracle_reflections)}")
    print(f"Output directory: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate reflection memories from failed trajectories")
    parser.add_argument("--simulation-file", required=True, help="Path to simulation JSON file")
    parser.add_argument("--policy-file", default=None, help="Path to policy markdown file")
    parser.add_argument("--output-dir", required=True, help="Directory to save reflection memories")
    parser.add_argument("--model", default="gpt-5.1", help="Model to use for reflection generation")
    
    args = parser.parse_args()
    
    # Default policy file path
    if args.policy_file is None:
        # Try to infer from simulation file
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(args.simulation_file)))
        args.policy_file = os.path.join(base_dir, "data/tau2/domains/airline/policy.md")
    
    asyncio.run(generate_all_reflections(
        args.simulation_file,
        args.policy_file,
        args.output_dir,
        args.model
    ))


if __name__ == "__main__":
    main()

