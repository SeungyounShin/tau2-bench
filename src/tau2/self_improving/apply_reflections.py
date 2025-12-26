import argparse
import json
import os
from pathlib import Path
from typing import Any, Optional


def _read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _safe_strip(s: Any) -> str:
    if s is None:
        return ""
    if isinstance(s, str):
        return s.strip()
    try:
        return json.dumps(s, ensure_ascii=False).strip()
    except Exception:
        return str(s).strip()


def _load_policy_from_run(run_obj: dict) -> str:
    return _safe_strip(((run_obj.get("info") or {}).get("environment_info") or {}).get("policy"))


def _reconstruct_system_prompt(*, policy: str, agent_instruction: str) -> str:
    try:
        from tau2.agent.llm_agent import SYSTEM_PROMPT  # type: ignore

        return SYSTEM_PROMPT.format(domain_policy=policy, agent_instruction=agent_instruction)
    except Exception:
        return (
            "<instructions>\n"
            + agent_instruction
            + "\n</instructions>\n"
            + "<policy>\n"
            + policy
            + "\n</policy>"
        )


def _default_agent_instruction() -> str:
    # Use tau2’s canonical instruction as the base.
    from tau2.agent.llm_agent import AGENT_INSTRUCTION  # type: ignore

    return str(AGENT_INSTRUCTION)


def _insert_patch(agent_instruction: str, patch: str) -> str:
    """
    Insert the patch into the agent instruction block.
    - We never rewrite the policy section.
    - We insert near the top (after the 'You cannot do both at the same time.' line) when possible.
    - If the marker isn't found, append to the end of the instruction block.
    - Avoid duplicating the exact same patch if already present.
    """
    patch = patch.strip()
    if not patch:
        return agent_instruction
    if patch in agent_instruction:
        return agent_instruction

    marker = "You cannot do both at the same time."
    if marker in agent_instruction:
        parts = agent_instruction.split(marker, 1)
        left = parts[0] + marker
        right = parts[1]
        return (left + "\n\n" + patch + "\n\n" + right).strip()

    # Fallback: append.
    return (agent_instruction.strip() + "\n\n" + patch).strip()


def _iter_reflection_files(reflections_dir: Path) -> list[Path]:
    files = sorted(reflections_dir.glob("chunk_*.json"))
    return files


def _extract_patch_from_reflection_file(obj: dict) -> str:
    """
    Expected format: { ..., "reflection": { "proposed_system_prompt_patch": "...", ... } }
    """
    reflection = obj.get("reflection") or {}
    patch = reflection.get("proposed_system_prompt_patch")
    return _safe_strip(patch)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Apply proposed_system_prompt_patch from reflection chunks to build improved system prompts."
    )
    ap.add_argument("--run-file", type=str, required=True, help="Path to tau2 run JSON (data/simulations/*.json)")
    ap.add_argument(
        "--reflections-dir",
        type=str,
        required=True,
        help="Directory containing reflection chunk_*.json files",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for improved prompts (txt) and manifest (json)",
    )
    ap.add_argument(
        "--base-system-prompt-file",
        type=str,
        default="",
        help="Optional: explicit base system prompt to start from (txt). If omitted, we reconstruct from tau2 template + policy.",
    )
    ap.add_argument(
        "--mode",
        type=str,
        default="cumulative",
        choices=["cumulative", "per_chunk"],
        help="cumulative: apply patches sequentially and save after each chunk. per_chunk: save one improved prompt per chunk (base+patch only).",
    )

    args = ap.parse_args()
    run_obj = _read_json(args.run_file)
    policy = _load_policy_from_run(run_obj)

    reflections_dir = Path(args.reflections_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Base system prompt/instruction
    if args.base_system_prompt_file:
        base_system_prompt = Path(args.base_system_prompt_file).read_text(encoding="utf-8")
        # We can't reliably extract agent_instruction from an arbitrary text file,
        # so we treat it as the full base system prompt and only append patches to the top.
        base_agent_instruction = None
    else:
        base_agent_instruction = _default_agent_instruction()
        base_system_prompt = _reconstruct_system_prompt(policy=policy, agent_instruction=base_agent_instruction)

    _write_text(out_dir / "base_system_prompt.txt", base_system_prompt)

    files = _iter_reflection_files(reflections_dir)
    if not files:
        raise SystemExit(f"No chunk_*.json found in {reflections_dir}")

    manifest: dict[str, Any] = {
        "run_file": str(args.run_file),
        "reflections_dir": str(reflections_dir),
        "out_dir": str(out_dir),
        "mode": args.mode,
        "num_chunks": len(files),
        "base_system_prompt_file": str(out_dir / "base_system_prompt.txt"),
        "applied": [],
    }

    current_agent_instruction: Optional[str] = base_agent_instruction
    current_system_prompt: str = base_system_prompt

    for i, fp in enumerate(files):
        obj = _read_json(fp)
        patch = _extract_patch_from_reflection_file(obj)

        if args.mode == "per_chunk":
            if base_agent_instruction is not None:
                ai = _insert_patch(base_agent_instruction, patch)
                sp = _reconstruct_system_prompt(policy=policy, agent_instruction=ai)
            else:
                # Full system prompt file mode: just prepend the patch into the instructions area.
                sp = (patch + "\n\n" + base_system_prompt).strip() if patch else base_system_prompt
            out_path = out_dir / "improved_prompts" / f"chunk_{i:03d}.txt"
            _write_text(out_path, sp)
            manifest["applied"].append(
                {"chunk": i, "reflection_file": str(fp), "output_prompt_file": str(out_path), "patch": patch}
            )
            continue

        # cumulative mode
        if current_agent_instruction is not None:
            current_agent_instruction = _insert_patch(current_agent_instruction, patch)
            current_system_prompt = _reconstruct_system_prompt(
                policy=policy, agent_instruction=current_agent_instruction
            )
        else:
            current_system_prompt = (patch + "\n\n" + current_system_prompt).strip() if patch else current_system_prompt

        out_path = out_dir / "improved_prompts" / f"after_chunk_{i:03d}.txt"
        _write_text(out_path, current_system_prompt)
        manifest["applied"].append(
            {"chunk": i, "reflection_file": str(fp), "output_prompt_file": str(out_path), "patch": patch}
        )

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[OK] Wrote improved prompts to: {out_dir / 'improved_prompts'}")
    print(f"[OK] Wrote manifest to: {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()


