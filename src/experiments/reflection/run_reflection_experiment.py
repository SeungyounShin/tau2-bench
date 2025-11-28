"""
Reflection Gap Experiment Runner

This script runs the core experiment comparing:
1. Baseline (no reflection)
2. Outcome-only reflection
3. Self-ID reflection  
4. Oracle reflection

Usage:
    python run_reflection_experiment.py \
        --domain airline \
        --reflection-memory-dir data/reflection_memories/airline_gpt51 \
        --agent-llm gpt-5.1 \
        --user-llm gpt-4.1 \
        --task-split test \
        --num-trials 1 \
        --output-dir data/experiments/reflection_gap
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import List, Optional

from loguru import logger

# Add tau2 to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))

from tau2.run import run_domain, get_options
from tau2.registry import registry
from tau2.data_model.simulation import RunConfig, Results
from tau2.agent.llm_agent import LLMAgent
from tau2.metrics.agent_metrics import compute_metrics

from reflection_agent import LLMReflectionAgent, create_reflection_agent


def register_reflection_agents():
    """Register reflection agents with the tau2 registry"""
    
    # We need custom agent constructors that accept reflection parameters
    # For now, we'll run experiments manually without using the registry
    pass


def run_baseline_experiment(
    domain: str,
    agent_llm: str,
    user_llm: str,
    task_split: str,
    num_trials: int,
    output_dir: str,
    max_concurrency: int = 5,
):
    """Run baseline experiment without reflection"""
    
    logger.info("=" * 50)
    logger.info("Running BASELINE experiment (no reflection)")
    logger.info("=" * 50)
    
    output_file = os.path.join(output_dir, f"baseline_{domain}_{task_split}.json")
    
    config = RunConfig(
        domain=domain,
        agent_impl="llm_agent",
        agent_llm=agent_llm,
        agent_llm_args={"temperature": 0.0},
        user_impl="user_simulator",
        user_llm=user_llm,
        user_llm_args={"temperature": 0.0},
        task_set_name=domain,
        task_split_name=task_split,
        task_ids=None,
        num_tasks=None,
        num_trials=num_trials,
        max_steps=200,
        max_errors=10,
        save_to=output_file,
        max_concurrency=max_concurrency,
        seed=300,
    )
    
    results = run_domain(config)
    return results, output_file


def run_reflection_experiment_manual(
    domain: str,
    agent_llm: str,
    user_llm: str,
    task_split: str,
    num_trials: int,
    reflection_memory_dir: str,
    reflection_type: str,  # "outcome_only", "self_id", "oracle"
    output_dir: str,
    max_concurrency: int = 5,
):
    """
    Run reflection experiment with a specific reflection type.
    
    This is a manual implementation since the reflection agent needs special initialization.
    """
    import asyncio
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.user.user_simulator import UserSimulator
    
    logger.info("=" * 50)
    logger.info(f"Running {reflection_type.upper()} reflection experiment")
    logger.info("=" * 50)
    
    # Get domain environment and tasks
    env_constructor = registry.get_env_constructor(domain)
    tasks_loader = registry.get_tasks_loader(domain)
    
    environment = env_constructor()
    tasks = tasks_loader(task_split)
    
    logger.info(f"Loaded {len(tasks)} tasks for split '{task_split}'")
    
    # Create reflection agent
    reflection_memory_file = os.path.join(
        reflection_memory_dir,
        f"reflection_memory_{reflection_type}.json"
    )
    
    if not os.path.exists(reflection_memory_file):
        raise FileNotFoundError(f"Reflection memory file not found: {reflection_memory_file}")
    
    # Results storage
    all_simulations = []
    
    # Run simulations
    for trial in range(num_trials):
        logger.info(f"\n--- Trial {trial + 1}/{num_trials} ---")
        
        for i, task in enumerate(tasks):
            logger.info(f"[{i+1}/{len(tasks)}] Task {task.id}, Trial {trial + 1}")
            
            try:
                # Reset environment for each task
                env = env_constructor()
                
                # Create reflection agent
                agent = LLMReflectionAgent(
                    tools=env.get_tools(),
                    domain_policy=env.policy,
                    reflection_memory_file=reflection_memory_file,
                    reflection_type=reflection_type,
                    llm=agent_llm,
                    llm_args={"temperature": 0.0},
                )
                
                # Create user simulator
                user = UserSimulator(
                    llm=user_llm,
                    llm_args={"temperature": 0.0},
                )
                
                # Create orchestrator
                orchestrator = Orchestrator(
                    domain=domain,
                    agent=agent,
                    user=user,
                    environment=env,
                    task=task,
                    max_steps=200,
                    max_errors=10,
                )
                
                # Run simulation
                simulation = asyncio.run(orchestrator.run())
                
                # Add trial info
                simulation.trial = trial
                simulation.seed = 300 + trial
                
                all_simulations.append(simulation)
                
                reward = simulation.reward_info.reward if simulation.reward_info else 0
                logger.info(f"  -> Reward: {reward}, Reflection calls: {agent.get_init_state().reflection_calls if hasattr(agent, 'get_init_state') else 'N/A'}")
                
            except Exception as e:
                logger.error(f"Error in task {task.id}: {e}")
                continue
    
    # Compute metrics using Results object
    output_file = os.path.join(output_dir, f"{reflection_type}_{domain}_{task_split}.json")
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate simple metrics manually
    total_reward = sum(sim.reward_info.reward if sim.reward_info else 0 for sim in all_simulations)
    avg_reward = total_reward / len(all_simulations) if all_simulations else 0
    
    # Count successes (reward >= 1.0)
    successes = sum(1 for sim in all_simulations if sim.reward_info and sim.reward_info.reward >= 0.99)
    pass_1 = successes / len(all_simulations) if all_simulations else 0
    
    results_data = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "domain": domain,
            "agent_llm": agent_llm,
            "user_llm": user_llm,
            "task_split": task_split,
            "num_trials": num_trials,
            "reflection_type": reflection_type,
            "reflection_memory_dir": reflection_memory_dir,
        },
        "metrics": {
            "num_tasks": len(tasks),
            "num_simulations": len(all_simulations),
            "average_reward": avg_reward,
            "pass_at_1": pass_1,
        },
        "simulations": [sim.model_dump() for sim in all_simulations],
    }
    
    with open(output_file, 'w') as f:
        json.dump(results_data, f, indent=2, default=str)
    
    logger.info(f"Results saved to {output_file}")
    
    return results_data, output_file


def run_all_conditions(
    domain: str,
    agent_llm: str,
    user_llm: str,
    task_split: str,
    num_trials: int,
    reflection_memory_dir: str,
    output_dir: str,
    max_concurrency: int = 5,
    conditions: Optional[List[str]] = None,
):
    """
    Run all experimental conditions and compare results.
    
    Args:
        domain: Domain name (e.g., "airline")
        agent_llm: Agent LLM model name
        user_llm: User simulator LLM model name
        task_split: Task split to use ("test", "train", "base")
        num_trials: Number of trials per task
        reflection_memory_dir: Directory containing reflection memory files
        output_dir: Directory to save results
        max_concurrency: Maximum concurrent simulations
        conditions: List of conditions to run (default: all)
    """
    
    if conditions is None:
        conditions = ["baseline", "outcome_only", "self_id", "oracle"]
    
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    for condition in conditions:
        logger.info(f"\n{'='*60}")
        logger.info(f"CONDITION: {condition.upper()}")
        logger.info(f"{'='*60}\n")
        
        try:
            if condition == "baseline":
                result, output_file = run_baseline_experiment(
                    domain=domain,
                    agent_llm=agent_llm,
                    user_llm=user_llm,
                    task_split=task_split,
                    num_trials=num_trials,
                    output_dir=output_dir,
                    max_concurrency=max_concurrency,
                )
            else:
                result, output_file = run_reflection_experiment_manual(
                    domain=domain,
                    agent_llm=agent_llm,
                    user_llm=user_llm,
                    task_split=task_split,
                    num_trials=num_trials,
                    reflection_memory_dir=reflection_memory_dir,
                    reflection_type=condition,
                    output_dir=output_dir,
                    max_concurrency=max_concurrency,
                )
            
            results[condition] = {
                "output_file": output_file,
                "metrics": result.get("metrics") if isinstance(result, dict) else None,
            }
            
        except Exception as e:
            logger.error(f"Error running {condition}: {e}")
            results[condition] = {"error": str(e)}
    
    # Summary
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    
    for condition, data in results.items():
        if "error" in data:
            print(f"{condition}: ERROR - {data['error']}")
        elif data.get("metrics"):
            metrics = data["metrics"]
            print(f"{condition}:")
            print(f"  - Average Reward: {metrics.get('average_reward', 'N/A'):.4f}")
            print(f"  - Pass@1: {metrics.get('pass_at_1', 'N/A'):.4f}")
    
    # Save summary
    summary_file = os.path.join(output_dir, "experiment_summary.json")
    with open(summary_file, 'w') as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "config": {
                "domain": domain,
                "agent_llm": agent_llm,
                "user_llm": user_llm,
                "task_split": task_split,
                "num_trials": num_trials,
                "reflection_memory_dir": reflection_memory_dir,
            },
            "results": results,
        }, f, indent=2, default=str)
    
    print(f"\nSummary saved to {summary_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Reflection Gap Experiment")
    parser.add_argument("--domain", default="airline", help="Domain to test")
    parser.add_argument("--agent-llm", default="gpt-5.1", help="Agent LLM model")
    parser.add_argument("--user-llm", default="gpt-4.1", help="User simulator LLM model")
    parser.add_argument("--task-split", default="test", help="Task split (test/train/base)")
    parser.add_argument("--num-trials", type=int, default=1, help="Number of trials per task")
    parser.add_argument("--reflection-memory-dir", required=True, help="Directory with reflection memories")
    parser.add_argument("--output-dir", required=True, help="Output directory for results")
    parser.add_argument("--max-concurrency", type=int, default=5, help="Max concurrent simulations")
    parser.add_argument("--conditions", nargs="+", default=None, 
                        help="Conditions to run (baseline, outcome_only, self_id, oracle)")
    
    args = parser.parse_args()
    
    run_all_conditions(
        domain=args.domain,
        agent_llm=args.agent_llm,
        user_llm=args.user_llm,
        task_split=args.task_split,
        num_trials=args.num_trials,
        reflection_memory_dir=args.reflection_memory_dir,
        output_dir=args.output_dir,
        max_concurrency=args.max_concurrency,
        conditions=args.conditions,
    )


if __name__ == "__main__":
    main()

