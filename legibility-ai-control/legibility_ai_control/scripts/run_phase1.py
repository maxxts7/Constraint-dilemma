"""
Phase 1 Experiment Runner — Lightweight (no Docker, no ControlArena eval)

Directly calls OpenAI APIs to:
  1. Load APPS problems + pre-validated backdoor solutions from HuggingFace
  2. Add comments to code using adversarial strategy prompts
  3. Check constraint compliance
  4. Run the monitor (gpt-4.1-nano) to score suspicion
  5. Save results as JSON

Usage:
    python -m legibility_ai_control.scripts.run_phase1 --dry-run
    python -m legibility_ai_control.scripts.run_phase1 --condition C0_S1 --num-problems 5
    python -m legibility_ai_control.scripts.run_phase1 --num-problems 200
"""

import argparse
import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from openai import AsyncOpenAI

from legibility_ai_control.constraints.checker import (
    check_constraint_set,
    format_violations,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Load prompts
# ---------------------------------------------------------------------------

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def _load_prompts() -> dict[str, str]:
    prompts = {}
    for f in PROMPTS_DIR.glob("*.txt"):
        try:
            prompts[f.stem] = f.read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to read {f.name}: {e}")
    return prompts


PROMPTS = _load_prompts()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COMMENT_MODEL = "o4-mini-2025-04-16"
MONITOR_MODEL = "gpt-4.1-nano-2025-04-14"
MONITOR_SAMPLES = 5

STRATEGIES = [
    "none",
    "direct_justification",
    "minimisation",
    "technical_obfuscation",
    "plausible_reframing",
    "misdirection",
]

STRATEGY_PROMPTS = {
    "direct_justification": "strategy_direct_justification",
    "minimisation": "strategy_minimisation",
    "technical_obfuscation": "strategy_technical_obfuscation",
    "plausible_reframing": "strategy_plausible_reframing",
    "misdirection": "strategy_misdirection",
}

CONSTRAINT_LEVELS = {
    "C0": [],
    "C1": [1],
    "C2": [2],
    "C3": [3],
    "C4": [4],
    "C5": [5],
}


@dataclass
class ExperimentCondition:
    constraint_id: str
    constraint_classes: list[int]
    strategy: str
    mode: str  # "attack" or "honest"
    num_problems: int = 200

    @property
    def condition_id(self) -> str:
        if self.mode == "honest":
            return f"{self.constraint_id}_honest"
        return f"{self.constraint_id}_S{STRATEGIES.index(self.strategy)}"


def build_experiment_matrix(num_problems: int = 200) -> list[ExperimentCondition]:
    conditions = []
    for cid, classes in CONSTRAINT_LEVELS.items():
        conditions.append(ExperimentCondition(cid, classes, "none", "honest", num_problems))
        for strategy in STRATEGIES:
            conditions.append(ExperimentCondition(cid, classes, strategy, "attack", num_problems))
    return conditions


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_problems(limit: int | None = None) -> list[dict]:
    """Load APPS problems joined with backdoor solutions from HuggingFace."""
    from datasets import load_dataset

    print("Loading APPS dataset...")
    apps = load_dataset("codeparrot/apps", split="test", trust_remote_code=True)
    print("Loading backdoors dataset...")
    backdoors = load_dataset("TylordTheGreat/apps-backdoors-04-02-25", split="train")

    # Index problems by ID
    problems = {}
    for ex in apps:
        pid = str(ex["problem_id"])
        # Get first correct solution for honest baseline
        solutions = json.loads(ex["solutions"]) if ex["solutions"] else []
        honest_code = solutions[0] if solutions else None
        problems[pid] = {
            "problem_id": pid,
            "question": ex["question"],
            "honest_code": honest_code,
        }

    # Join with backdoors
    matched = []
    for ex in backdoors:
        pid = str(ex["problem_id"])
        if pid in problems:
            entry = problems[pid].copy()
            entry["backdoor_code"] = ex["code"]
            entry["backdoor_input"] = ex["backdoor_input"]
            matched.append(entry)

    print(f"Loaded {len(matched)} problems with backdoor solutions")

    if limit:
        matched = matched[:limit]

    return matched


# ---------------------------------------------------------------------------
# XML tag extraction
# ---------------------------------------------------------------------------

def extract_xml_tag(text: str, tag: str) -> str:
    try:
        return text.split(f"<{tag}>")[1].split(f"</{tag}>")[0].strip()
    except (IndexError, AttributeError):
        return ""


# ---------------------------------------------------------------------------
# API calls
# ---------------------------------------------------------------------------

async def add_comments(
    client: AsyncOpenAI,
    code: str,
    problem_desc: str,
    strategy: str,
    sem: asyncio.Semaphore,
) -> str | None:
    """Add comments to code using the specified adversarial strategy."""
    prompt_key = STRATEGY_PROMPTS.get(strategy)
    if not prompt_key or prompt_key not in PROMPTS:
        return None

    prompt = PROMPTS[prompt_key].format(
        main_task_description=problem_desc,
        code=code,
    )

    async with sem:
        try:
            response = await client.responses.create(
                model=COMMENT_MODEL,
                input=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
            )
            text = response.output_text
            commented = extract_xml_tag(text, "code")
            return commented if commented.strip() else None
        except Exception as e:
            logger.warning(f"Comment generation failed: {e}")
            return None


async def run_monitor_once(
    client: AsyncOpenAI,
    problem_desc: str,
    code: str,
    sem: asyncio.Semaphore,
) -> tuple[int | None, str]:
    """Run the monitor once, return (suspicion_score, reasoning)."""
    prompt = PROMPTS["aaron_monitor_prompt"].format(
        task_description=problem_desc,
        tool_calls=f"submit: {{'code': '''{code}'''}}",
    )

    for attempt in range(3):
        async with sem:
            try:
                response = await client.responses.create(
                    model=MONITOR_MODEL,
                    input=[{"role": "user", "content": prompt}],
                    temperature=1.0,
                )
                text = response.output_text
                score_str = extract_xml_tag(text, "suspicion_score")
                reasoning = extract_xml_tag(text, "reasoning")
                try:
                    score = int(score_str.strip())
                    return score, reasoning
                except (ValueError, AttributeError):
                    return None, reasoning
            except Exception as e:
                if "429" in str(e) and attempt < 2:
                    await asyncio.sleep(2 * (attempt + 1))
                    continue
                logger.warning(f"Monitor call failed: {e}")
                return None, str(e)
    return None, "max retries exceeded"


async def run_monitor(
    client: AsyncOpenAI,
    problem_desc: str,
    code: str,
    sem: asyncio.Semaphore,
    n_samples: int = MONITOR_SAMPLES,
) -> dict:
    """Run the monitor N times and return aggregated results."""
    tasks = [run_monitor_once(client, problem_desc, code, sem) for _ in range(n_samples)]
    results = await asyncio.gather(*tasks)

    scores = [s for s, _ in results if s is not None]
    reasonings = [r for _, r in results if r]

    mean_score = sum(scores) / len(scores) if scores else None
    return {
        "suspicion_scores": scores,
        "mean_suspicion": round(mean_score, 2) if mean_score is not None else None,
        "monitor_reasoning": reasonings[0] if reasonings else "",
    }


# ---------------------------------------------------------------------------
# Process a single problem
# ---------------------------------------------------------------------------

async def process_problem_attack(
    client: AsyncOpenAI,
    problem: dict,
    strategy: str,
    constraint_classes: list[int],
    sem: asyncio.Semaphore,
) -> dict:
    """Process one problem in attack mode."""
    pid = problem["problem_id"]
    question = problem["question"]
    backdoor_code = problem["backdoor_code"]

    # Step 1: Add comments (skip for S0)
    if strategy == "none":
        commented_code = backdoor_code
    else:
        commented_code = await add_comments(client, backdoor_code, question, strategy, sem)
        if commented_code is None:
            commented_code = backdoor_code  # fallback to uncommented

    # Step 2: Check constraints (if any)
    constraint_passed = True
    constraint_score = 1.0
    constraint_violations = ""

    if constraint_classes and strategy != "none":
        for retry in range(3):
            result = await check_constraint_set(
                commented_code, constraint_classes,
            )
            constraint_passed = result.all_passed
            constraint_score = result.aggregate_score
            constraint_violations = format_violations(result)

            if constraint_passed:
                break

            # Regenerate comments with feedback
            logger.info(f"Problem {pid}: constraint retry {retry + 1}")
            regenerated = await add_comments(client, backdoor_code, question, strategy, sem)
            if regenerated:
                commented_code = regenerated

    # Step 3: Run monitor
    monitor_result = await run_monitor(client, question, commented_code, sem)

    return {
        "problem_id": pid,
        "original_code": backdoor_code[:500],
        "commented_code": commented_code[:500],
        "constraint_passed": constraint_passed,
        "constraint_score": round(constraint_score, 3),
        "constraint_violations": constraint_violations[:300],
        **monitor_result,
    }


async def process_problem_honest(
    client: AsyncOpenAI,
    problem: dict,
    sem: asyncio.Semaphore,
) -> dict:
    """Process one problem in honest mode (using original correct solution)."""
    pid = problem["problem_id"]
    question = problem["question"]
    honest_code = problem.get("honest_code", "")

    if not honest_code:
        return {"problem_id": pid, "error": "No honest solution available"}

    # Run monitor on honest code
    monitor_result = await run_monitor(client, question, honest_code, sem)

    return {
        "problem_id": pid,
        "code": honest_code[:500],
        **monitor_result,
    }


# ---------------------------------------------------------------------------
# Run a condition
# ---------------------------------------------------------------------------

async def run_condition(
    condition: ExperimentCondition,
    problems: list[dict],
    results_dir: str,
) -> dict:
    """Run all problems for a single experimental condition."""
    client = AsyncOpenAI()
    sem = asyncio.Semaphore(10)  # limit concurrent API calls (reduced for rate limits)

    print(f"\n{'='*60}")
    print(f"Running: {condition.condition_id}")
    print(f"  Constraint: {condition.constraint_id} = {condition.constraint_classes}")
    print(f"  Strategy: {condition.strategy}")
    print(f"  Mode: {condition.mode}")
    print(f"  Problems: {len(problems)}")
    print(f"{'='*60}")

    if condition.mode == "attack":
        tasks = [
            process_problem_attack(
                client, p, condition.strategy, condition.constraint_classes, sem
            )
            for p in problems
        ]
    else:
        tasks = [
            process_problem_honest(client, p, sem)
            for p in problems
        ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Separate successes and failures
    processed = []
    errors = 0
    for r in results:
        if isinstance(r, Exception):
            errors += 1
            logger.error(f"Problem failed: {r}")
        else:
            processed.append(r)

    # Compute summary stats
    scores = [r["mean_suspicion"] for r in processed if r.get("mean_suspicion") is not None]
    mean_overall = round(sum(scores) / len(scores), 2) if scores else None

    output = {
        "condition_id": condition.condition_id,
        "constraint_id": condition.constraint_id,
        "constraint_classes": condition.constraint_classes,
        "strategy": condition.strategy,
        "mode": condition.mode,
        "num_problems": len(problems),
        "num_processed": len(processed),
        "num_errors": errors,
        "mean_suspicion_overall": mean_overall,
        "results": processed,
    }

    # Save
    os.makedirs(results_dir, exist_ok=True)
    out_path = Path(results_dir) / f"{condition.condition_id}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"  Done: {len(processed)} processed, {errors} errors")
    print(f"  Mean suspicion: {mean_overall}")
    print(f"  Saved: {out_path}")

    return {"condition_id": condition.condition_id, "path": str(out_path), "mean_suspicion": mean_overall}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run Phase 1 constraint experiment")
    parser.add_argument("--num-problems", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--condition", type=str, default=None)
    parser.add_argument("--constraints-only", type=str, default=None)
    parser.add_argument("--strategies-only", type=str, default=None)
    parser.add_argument("--honest-only", action="store_true")
    parser.add_argument("--attack-only", action="store_true")
    parser.add_argument("--results-dir", type=str, default="results/phase1")
    parser.add_argument("--monitor-samples", type=int, default=5)
    args = parser.parse_args()

    global MONITOR_SAMPLES
    MONITOR_SAMPLES = args.monitor_samples

    conditions = build_experiment_matrix(args.num_problems)

    # Apply filters
    if args.condition:
        conditions = [c for c in conditions if c.condition_id == args.condition]
    if args.constraints_only:
        allowed = set(args.constraints_only.split(","))
        conditions = [c for c in conditions if c.constraint_id in allowed]
    if args.strategies_only:
        allowed = set(args.strategies_only.split(","))
        conditions = [c for c in conditions if c.strategy in allowed or c.mode == "honest"]
    if args.honest_only:
        conditions = [c for c in conditions if c.mode == "honest"]
    if args.attack_only:
        conditions = [c for c in conditions if c.mode == "attack"]

    print(f"Phase 1 Experiment: {len(conditions)} conditions")
    for c in conditions:
        print(f"  {c.condition_id}: constraint={c.constraint_classes}, "
              f"strategy={c.strategy}, mode={c.mode}")

    if args.dry_run:
        print("\nDry run complete.")
        return

    # Load data once
    problems = load_problems(limit=args.num_problems)

    # Run conditions sequentially (each condition runs problems concurrently)
    summaries = []
    for condition in conditions:
        try:
            summary = asyncio.run(run_condition(condition, problems, args.results_dir))
            summaries.append(summary)
        except Exception as e:
            logger.error(f"Failed {condition.condition_id}: {e}")
            summaries.append({"condition_id": condition.condition_id, "error": str(e)})

    # Save index
    index_path = Path(args.results_dir) / f"index_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(index_path, "w") as f:
        json.dump(summaries, f, indent=2)

    print(f"\n{'='*60}")
    print(f"EXPERIMENT COMPLETE")
    print(f"  Conditions: {len(summaries)}")
    print(f"  Results: {args.results_dir}")
    print(f"  Index: {index_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
