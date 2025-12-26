import argparse
import json
import os
from pathlib import Path
from typing import Any


def _read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _safe_strip(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x.strip()
    try:
        return json.dumps(x, ensure_ascii=False).strip()
    except Exception:
        return str(x).strip()


def _litellm_completion(model: str, messages: list[dict], **kwargs: Any) -> str:
    try:
        from litellm import completion  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "litellm is required. Install it in the active environment (e.g., `pip install litellm`)."
        ) from e

    resp = completion(model=model, messages=messages, **kwargs)
    choice0 = resp.choices[0]
    content = getattr(choice0.message, "content", None)
    if content is None:
        try:
            content = choice0.message["content"]
        except Exception:
            content = ""
    if not isinstance(content, str):
        try:
            content = json.dumps(content, ensure_ascii=False)
        except Exception:
            content = str(content)
    return content


def _load_policy_from_run(run_obj: dict) -> str:
    return _safe_strip(((run_obj.get("info") or {}).get("environment_info") or {}).get("policy"))


def _reconstruct_system_prompt(*, policy: str, agent_instruction: str) -> str:
    from tau2.agent.llm_agent import SYSTEM_PROMPT  # type: ignore

    return SYSTEM_PROMPT.format(domain_policy=policy, agent_instruction=agent_instruction)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Rewrite tau2 system prompt instructions using merged insights (LLM)."
    )
    ap.add_argument("--run-file", type=str, required=True, help="Path to tau2 run JSON (data/simulations/*.json)")
    ap.add_argument("--merged-insights", type=str, required=True, help="Path to merged insights JSON")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory")
    ap.add_argument("--rewrite-model", type=str, required=True, help="LLM model name for rewrite (litellm)")
    ap.add_argument(
        "--rewrite-model-args",
        type=str,
        default="{}",
        help="JSON dict for litellm.completion kwargs (e.g. '{\"temperature\":0.2}')",
    )
    ap.add_argument(
        "--max-instruction-lines",
        type=int,
        default=18,
        help="Target max lines for the rewritten instruction block (default: 18)",
    )
    ap.add_argument(
        "--style",
        type=str,
        default="concise",
        choices=["concise", "detailed"],
        help="concise: short high-signal instruction block; detailed: longer guidance.",
    )

    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_obj = _read_json(args.run_file)
    policy = _load_policy_from_run(run_obj)
    merged = _read_json(args.merged_insights)
    insights = merged.get("insights")

    from tau2.agent.llm_agent import AGENT_INSTRUCTION  # type: ignore

    base_instruction = str(AGENT_INSTRUCTION).strip()
    base_system_prompt = _reconstruct_system_prompt(policy=policy, agent_instruction=base_instruction)
    _write_text(out_dir / "base_system_prompt.txt", base_system_prompt)

    instruction = f"""You are rewriting ONLY the <instructions> part of a tau2 system prompt to improve an airline customer-service agent.

Inputs:
- base_instruction: current instruction block (do not rewrite the policy)
- policy: domain policy (must remain unchanged; do not restate it)
- merged_insights: consolidated insights mined from trajectories (no correctness labels assumed)

Goals:
- Produce a rewritten instruction block that is higher-signal and less verbose than accumulated patches.
- Preserve hard constraints:
  - One tool call OR one user message per turn (never both).
  - Before any write action, summarize action details and request explicit user confirmation.
  - Do not hallucinate facts not provided by user or tools.
  - Follow the policy.
- Integrate the merged insights as concrete rules/checks.
- Avoid redundancy; merge overlapping ideas.

Style:
- {args.style}
- Target <= {int(args.max_instruction_lines)} lines (soft constraint).

Output:
Return VALID JSON only:
{{
  "rewritten_agent_instruction": "string",
  "rationale": ["bullet", ...],
  "kept_invariants": ["bullet", ...]
}}

Language: English.
"""

    model_args = json.loads(args.rewrite_model_args)
    messages = [
        {"role": "system", "content": "Output must be valid JSON only."},
        {
            "role": "user",
            "content": instruction
            + "\n\nINPUT:\n"
            + json.dumps(
                {
                    "base_instruction": base_instruction,
                    "policy": policy,
                    "merged_insights": insights,
                },
                ensure_ascii=False,
            ),
        },
    ]

    raw = _litellm_completion(args.rewrite_model, messages, **model_args)
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {
            "rewritten_agent_instruction": base_instruction,
            "rationale": [f"Model output was not valid JSON. Raw:\n{raw}"],
            "kept_invariants": [
                "One tool call OR one user message per turn",
                "Explicit confirmation before write actions",
                "No hallucinations; follow policy",
            ],
        }

    rewritten_instruction = _safe_strip(parsed.get("rewritten_agent_instruction"))
    rewritten_system_prompt = _reconstruct_system_prompt(
        policy=policy, agent_instruction=rewritten_instruction
    )

    _write_text(out_dir / "rewritten_agent_instruction.txt", rewritten_instruction)
    _write_text(out_dir / "rewritten_system_prompt.txt", rewritten_system_prompt)
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_file": str(args.run_file),
                "merged_insights": str(args.merged_insights),
                "rewrite_model": args.rewrite_model,
                "rewrite_model_args": model_args,
                "output_files": {
                    "base_system_prompt": str(out_dir / "base_system_prompt.txt"),
                    "rewritten_agent_instruction": str(out_dir / "rewritten_agent_instruction.txt"),
                    "rewritten_system_prompt": str(out_dir / "rewritten_system_prompt.txt"),
                },
                "llm_output": parsed,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[OK] Wrote rewritten prompt to: {out_dir}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()


