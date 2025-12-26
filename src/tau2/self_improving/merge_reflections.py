import argparse
import json
import os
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


def _safe_strip(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x.strip()
    try:
        return json.dumps(x, ensure_ascii=False).strip()
    except Exception:
        return str(x).strip()


def _safe_truncate(text: str, max_chars: int) -> str:
    text = text or ""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 20)] + "\n...[TRUNCATED]..."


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


def _iter_reflection_files(reflections_dir: Path) -> list[Path]:
    return sorted(reflections_dir.glob("chunk_*.json"))


def _extract_reflection(obj: dict) -> dict:
    """
    Expected file shape:
      { ..., "reflection": { "reflection": "...", "observed_patterns": [...], "proposed_rules": [...], ... } }
    """
    r = obj.get("reflection") or {}
    if not isinstance(r, dict):
        return {"reflection": _safe_strip(r)}
    return r


def _compact_reflection_for_merge(ref: dict, *, max_chars: int) -> dict:
    out = {
        "reflection": _safe_truncate(_safe_strip(ref.get("reflection")), max_chars),
        "proposed_system_prompt_patch": _safe_truncate(
            _safe_strip(ref.get("proposed_system_prompt_patch")), max_chars
        ),
        "observed_patterns": ref.get("observed_patterns") or [],
        "proposed_rules": ref.get("proposed_rules") or [],
        "quick_checks": ref.get("quick_checks") or [],
    }
    return out


def _merge_prompt(*, items: list[dict], current: Optional[dict]) -> str:
    """
    Ask LLM to merge reflections into a compact insight JSON.
    """
    instruction = """You are consolidating many independent reflection notes into a single high-signal insights artifact.

You will be given:
- existing: the current merged insights JSON (may be null)
- new_items: a list of reflection objects (each includes reflection text, proposed rules, and quick checks)

Goal:
- Merge and deduplicate aggressively.
- Keep only generalizable, policy-consistent guidance (avoid overfitting to one case).
- Preserve hard constraints: one tool call OR one user message per turn; require user confirmation before write actions; never hallucinate.

Output:
Return VALID JSON only with fields:
{
  "top_insights": [string, ...],             // <= 12 bullets
  "recurring_failure_modes": [string, ...],  // <= 12 bullets
  "high_leverage_rules": [string, ...],      // <= 15 bullets, phrased as rules
  "quick_checks": [string, ...],             // <= 10 bullets
  "anti_patterns_to_avoid": [string, ...],   // <= 10 bullets
  "notes": string                            // short, optional
}

Language: English.
"""
    payload = {
        "existing": current,
        "new_items": items,
    }
    messages = [
        {"role": "system", "content": "Output must be valid JSON only."},
        {"role": "user", "content": instruction + "\n\nINPUT:\n" + json.dumps(payload, ensure_ascii=False)},
    ]
    return _litellm_completion


def _merge_once(
    *,
    model: str,
    model_args: dict,
    items: list[dict],
    current: Optional[dict],
) -> dict:
    instruction = """You are consolidating many independent reflection notes into a single high-signal insights artifact.

You will be given:
- existing: the current merged insights JSON (may be null)
- new_items: a list of reflection objects (each includes reflection text, proposed rules, and quick checks)

Goal:
- Merge and deduplicate aggressively.
- Keep only generalizable, policy-consistent guidance (avoid overfitting to one case).
- Preserve hard constraints: one tool call OR one user message per turn; require user confirmation before write actions; never hallucinate.

Output:
Return VALID JSON only with fields:
{
  "top_insights": [string, ...],             // <= 12 bullets
  "recurring_failure_modes": [string, ...],  // <= 12 bullets
  "high_leverage_rules": [string, ...],      // <= 15 bullets, phrased as rules
  "quick_checks": [string, ...],             // <= 10 bullets
  "anti_patterns_to_avoid": [string, ...],   // <= 10 bullets
  "notes": string                            // short, optional
}

Language: English.
"""
    payload = {"existing": current, "new_items": items}
    messages = [
        {"role": "system", "content": "Output must be valid JSON only."},
        {"role": "user", "content": instruction + "\n\nINPUT:\n" + json.dumps(payload, ensure_ascii=False)},
    ]
    raw = _litellm_completion(model, messages, **model_args)
    try:
        return json.loads(raw)
    except Exception:
        return {
            "top_insights": [],
            "recurring_failure_modes": [],
            "high_leverage_rules": [],
            "quick_checks": [],
            "anti_patterns_to_avoid": [],
            "notes": f"Model output was not valid JSON. Raw:\n{raw}",
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge reflection chunk JSONs into a single insights JSON.")
    ap.add_argument("--reflections-dir", type=str, required=True, help="Directory with chunk_*.json files")
    ap.add_argument("--out-file", type=str, required=True, help="Output merged insights JSON path")
    ap.add_argument("--merge-model", type=str, required=True, help="LLM model name for merging (litellm)")
    ap.add_argument(
        "--merge-model-args",
        type=str,
        default="{}",
        help="JSON dict for litellm.completion kwargs (e.g. '{\"temperature\":0.2}')",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="How many reflection files to merge per LLM call (default: 10)",
    )
    ap.add_argument(
        "--max-item-chars",
        type=int,
        default=1200,
        help="Max chars per reflection text/patch fed into the merge model (default: 1200)",
    )

    args = ap.parse_args()
    reflections_dir = Path(args.reflections_dir)
    out_file = Path(args.out_file)

    files = _iter_reflection_files(reflections_dir)
    if not files:
        raise SystemExit(f"No chunk_*.json found in {reflections_dir}")

    model_args = json.loads(args.merge_model_args)
    batch_size = max(1, int(args.batch_size))

    current: Optional[dict] = None
    batches = [files[i : i + batch_size] for i in range(0, len(files), batch_size)]
    it = batches
    if tqdm is not None:
        it = tqdm(batches, desc="merging reflections", unit="batch")  # type: ignore
    else:
        print("[WARN] tqdm is not installed; progress bar is disabled. Install with `pip install tqdm`.")

    for batch in it:
        items: list[dict] = []
        for fp in batch:
            obj = _read_json(fp)
            ref = _extract_reflection(obj)
            items.append(_compact_reflection_for_merge(ref, max_chars=int(args.max_item_chars)))
        current = _merge_once(model=args.merge_model, model_args=model_args, items=items, current=current)

    result = {
        "reflections_dir": str(reflections_dir),
        "num_reflections": len(files),
        "merge_model": args.merge_model,
        "merge_model_args": model_args,
        "insights": current,
    }
    _write_json(out_file, result)
    print(f"[OK] Wrote merged insights to: {out_file}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()


