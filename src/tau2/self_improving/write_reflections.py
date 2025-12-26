import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None  # type: ignore


def _read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _safe_truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return text
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 20)] + "\n...[TRUNCATED]..."


def _reconstruct_system_prompt(run_obj: dict) -> str:
    """
    tau2 run JSON에는 system message가 저장되지 않으므로,
    tau2 코드의 템플릿 + policy를 이용해 system prompt를 재구성한다.
    """
    policy = (
        ((run_obj.get("info") or {}).get("environment_info") or {}).get("policy")
        or ""
    )
    try:
        # Prefer using tau2's canonical prompt template if available.
        from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT  # type: ignore

        return SYSTEM_PROMPT.format(
            domain_policy=policy,
            agent_instruction=AGENT_INSTRUCTION,
        )
    except Exception:
        # Fallback: minimal compatible prompt.
        return (
            "<instructions>\n"
            "You are a customer service agent. In each turn you can either send a message or call a tool (not both).\n"
            "Always produce valid JSON only.\n"
            "</instructions>\n"
            "<policy>\n"
            + policy
            + "\n</policy>"
        )


@dataclass
class TrajectoryDigest:
    simulation_id: str
    task_id: str
    termination_reason: Optional[str]
    num_messages: int
    tool_calls: list[str]
    transcript: str


def _extract_tool_calls_from_message(msg: dict) -> list[str]:
    tcs = msg.get("tool_calls") or []
    names: list[str] = []
    for tc in tcs:
        name = tc.get("name")
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _render_transcript(messages: list[dict], *, max_msg_chars: int) -> str:
    """
    Render a compact transcript. We avoid using evaluation_criteria (unknown correctness assumption).
    """
    lines: list[str] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        tool_calls = m.get("tool_calls")

        if tool_calls:
            # Only list tool names + shallow arguments keys to avoid huge dumps.
            for tc in tool_calls:
                name = tc.get("name", "")
                args = tc.get("arguments") or {}
                if isinstance(args, dict):
                    arg_keys = sorted(list(args.keys()))[:12]
                else:
                    arg_keys = ["_non_dict_args"]
                lines.append(f"[{role}] TOOL_CALL name={name} args_keys={arg_keys}")
            continue

        if content is None:
            continue
        if not isinstance(content, str):
            try:
                content = json.dumps(content, ensure_ascii=False)
            except Exception:
                content = str(content)
        content = content.strip()
        if not content:
            continue
        content = _safe_truncate(content, max_msg_chars)
        lines.append(f"[{role}] {content}")
    return "\n".join(lines)


def _digest_simulation(sim: dict, *, max_msg_chars: int, max_traj_chars: int) -> TrajectoryDigest:
    sim_id = str(sim.get("id", ""))
    task_id = str(sim.get("task_id", ""))
    term = sim.get("termination_reason")
    messages = sim.get("messages") or []
    tool_calls: list[str] = []
    for m in messages:
        tool_calls.extend(_extract_tool_calls_from_message(m))
    transcript = _render_transcript(messages, max_msg_chars=max_msg_chars)
    transcript = _safe_truncate(transcript, max_traj_chars)
    return TrajectoryDigest(
        simulation_id=sim_id,
        task_id=task_id,
        termination_reason=str(term) if term is not None else None,
        num_messages=len(messages),
        tool_calls=tool_calls,
        transcript=transcript,
    )


def _build_reflection_prompt(*, system_prompt: str, digests: list[TrajectoryDigest]) -> str:
    """
    GEPA prompt-optimization 파트의 스타일(목적/컨텍스트/관찰/실천 전략/출력)을 참고한 reflection 프롬프트.

    IMPORTANT: correctness labels/rewards are not provided to the model.
    """
    seed = (
        "Given `system_prompt` and a batch of `trajectories`, write `reflection` to improve the system prompt."
    )

    header = f"""[Seed]\n{seed}\n\n"""

    instruction = """[Task]\nYou will be given:\n- system_prompt: the current system prompt used by an airline customer-service agent.\n- trajectories: past conversations (tool calls + messages). You MUST assume you do NOT know which outcomes are correct/incorrect.\n\nYour job: write a reflection memo that proposes how to revise the system prompt to improve future performance.\n\n[Critical Constraints]\n- Do NOT assume access to ground-truth labels, rewards, or hidden evaluation criteria.\n- Do NOT invent facts about the environment. Base insights only on patterns observable in trajectories.\n- Keep suggestions actionable: propose concrete prompt deltas (what to add/remove/rephrase).\n- Avoid overfitting: prefer generalizable rules over one-off fixes.\n\n[What to Look For]\n- Repeated failure modes or confusion patterns (even without labels): e.g., missing confirmations, mixing tool calls with user text, asking for wrong identifiers, policy misunderstandings.\n- Tool-use hygiene: one tool call per turn, requesting confirmation before write actions, etc.\n- Information gathering: whether the agent asks for required IDs/fields.\n- Communication quality: clarity, step-by-step, not hallucinating unprovided info.\n\n[Output Format]\nReturn JSON with the following fields:\n- reflection: string. A concise but information-dense memo.\n- proposed_system_prompt_patch: string. A revised instruction block that can be inserted into the system prompt (do NOT rewrite the whole policy).\n- observed_patterns: array of strings. Bullet-like observations.\n- proposed_rules: array of strings. Concrete behavioral rules to add.\n- quick_checks: array of strings. Cheap checks the agent can do each turn.\n\n[Language]\n- Write all fields in English.\n"""

    traj_lines: list[str] = []
    for i, d in enumerate(digests, 1):
        tool_hist = ", ".join(d.tool_calls[:40])
        traj_lines.append(
            f"--- trajectory {i} ---\n"
            f"simulation_id: {d.simulation_id}\n"
            f"task_id: {d.task_id}\n"
            f"termination_reason: {d.termination_reason}\n"
            f"num_messages: {d.num_messages}\n"
            f"tool_calls: {tool_hist}\n"
            f"transcript:\n{d.transcript}\n"
        )

    payload = (
        header
        + instruction
        + "\n[system_prompt]\n"
        + system_prompt
        + "\n\n[trajectories]\n"
        + "\n".join(traj_lines)
    )
    return payload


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


def main() -> None:
    ap = argparse.ArgumentParser(description="Write prompt-optimization reflections from tau2 trajectories.")
    ap.add_argument("--run-file", type=str, required=True, help="Path to tau2 run JSON (data/simulations/*.json)")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for reflection JSON files")
    ap.add_argument("--chunk-size", type=int, default=30, help="How many simulations per reflection (default: 30)")
    ap.add_argument("--start", type=int, default=0, help="Start index in simulations list (default: 0)")
    ap.add_argument("--limit", type=int, default=0, help="Max number of simulations to process (0 = all)")
    ap.add_argument("--max-msg-chars", type=int, default=600, help="Max chars per message in transcript")
    ap.add_argument("--max-traj-chars", type=int, default=60000, help="Max chars per trajectory transcript")
    ap.add_argument("--reflection-model", type=str, required=True, help="LLM model name for reflection (litellm)")
    ap.add_argument(
        "--reflection-model-args",
        type=str,
        default="{}",
        help="JSON dict for litellm.completion kwargs (e.g. '{\"temperature\":0.2}')",
    )
    ap.add_argument(
        "--system-prompt-file",
        type=str,
        default="",
        help="Optional: explicit system prompt text file. If omitted, we reconstruct from tau2 template + policy in run file.",
    )

    args = ap.parse_args()
    run_file = Path(args.run_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_obj = _read_json(run_file)
    simulations = run_obj.get("simulations") or []

    start = int(args.start)
    if start < 0:
        start = 0
    end = len(simulations)
    if int(args.limit) and int(args.limit) > 0:
        end = min(end, start + int(args.limit))
    sims = simulations[start:end]

    if args.system_prompt_file:
        system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8")
    else:
        system_prompt = _reconstruct_system_prompt(run_obj)

    model_args = json.loads(args.reflection_model_args)
    chunk_size = max(1, int(args.chunk_size))

    manifest: dict[str, Any] = {
        "run_file": str(run_file),
        "out_dir": str(out_dir),
        "chunk_size": chunk_size,
        "start": start,
        "end": end,
        "num_simulations": len(sims),
        "reflection_model": args.reflection_model,
        "reflection_model_args": model_args,
    }
    _write_json(out_dir / "manifest.json", manifest)

    chunk_starts = list(range(0, len(sims), chunk_size))
    it = chunk_starts
    if tqdm is not None:
        it = tqdm(chunk_starts, desc="writing reflections", unit="chunk")  # type: ignore
    else:
        print("[WARN] tqdm is not installed; progress bar is disabled. Install with `pip install tqdm`.")

    for chunk_idx in it:
        chunk = sims[chunk_idx : chunk_idx + chunk_size]
        digests = [
            _digest_simulation(
                s,
                max_msg_chars=int(args.max_msg_chars),
                max_traj_chars=int(args.max_traj_chars),
            )
            for s in chunk
        ]

        prompt = _build_reflection_prompt(system_prompt=system_prompt, digests=digests)
        messages = [
            {"role": "system", "content": "You are a careful prompt engineer. Output must be valid JSON only."},
            {"role": "user", "content": prompt},
        ]

        raw = _litellm_completion(args.reflection_model, messages, **model_args)

        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {
                "reflection": raw,
                "proposed_system_prompt_patch": "",
                "observed_patterns": [],
                "proposed_rules": [],
                "quick_checks": [],
                "_note": "Model output was not valid JSON; stored raw text in reflection.",
            }

        out_obj = {
            "chunk_index": chunk_idx // chunk_size,
            "start_simulation_index": start + chunk_idx,
            "num_trajectories": len(digests),
            "simulation_ids": [d.simulation_id for d in digests],
            "task_ids": [d.task_id for d in digests],
            "reflection": parsed,
        }

        _write_json(out_dir / "reflections" / f"chunk_{chunk_idx // chunk_size:03d}.json", out_obj)

    print(f"[OK] Wrote reflections to: {out_dir / 'reflections'}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()


