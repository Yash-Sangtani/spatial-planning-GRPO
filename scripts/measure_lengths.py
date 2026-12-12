"""Measure the base model's completion lengths on Sokoban, to pick the generation cap.

Run on a GPU machine:
    pip install -e ".[measure]"
    python scripts/measure_lengths.py --model Qwen/Qwen3-4B --out-dir results/lengths

Output:
    completions.jsonl   one row per sampled completion
    summary.json        length percentiles, truncation, solve rate, cap sweep
    summary.md          the same as tables
    throughput.json     generated tokens per second (feeds the compute estimate)

Seeds come from the "probe" range (1_000_000+). Training and test splits must
use other ranges, so the probe set never leaks into them.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from spatial_planning.families import sokoban
from spatial_planning.lengths import summarize, to_markdown
from spatial_planning.parsing import extract_answer, parse_moves

PROBE_SEED_BASE = 1_000_000

# Sampling settings recommended by the Qwen3 model card.
SAMPLING = {
    "think": dict(temperature=0.6, top_p=0.95, top_k=20),
    "nothink": dict(temperature=0.7, top_p=0.8, top_k=20),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--difficulties", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--n-per-difficulty", type=int, default=50)
    ap.add_argument("--samples", type=int, default=4, help="completions per puzzle")
    ap.add_argument("--max-tokens", type=int, default=16384,
                    help="set high so few completions are censored")
    ap.add_argument("--modes", nargs="+", default=["think", "nothink"], choices=list(SAMPLING))
    ap.add_argument("--max-model-len", type=int, default=20480)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--out-dir", type=Path, default=Path("results/lengths"))
    args = ap.parse_args()

    from vllm import LLM, SamplingParams  # imported here so tests do not need vLLM

    args.out_dir.mkdir(parents=True, exist_ok=True)
    puzzles = [sokoban.generate(PROBE_SEED_BASE + i, d)
               for d in args.difficulties for i in range(args.n_per_difficulty)]

    llm = LLM(model=args.model, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, seed=0)
    tok = llm.get_tokenizer()

    records, throughput = [], {}
    for mode in args.modes:
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": sokoban.prompt(p)}],
                tokenize=False, add_generation_prompt=True,
                enable_thinking=(mode == "think"),
            )
            for p in puzzles
        ]
        params = SamplingParams(n=args.samples, max_tokens=args.max_tokens, seed=0, **SAMPLING[mode])
        t0 = time.time()
        outputs = llm.generate(prompts, params)
        elapsed = time.time() - t0
        total_tokens = 0
        for puzzle, out in zip(puzzles, outputs):
            for comp in out.outputs:
                n_tokens = len(comp.token_ids)
                total_tokens += n_tokens
                moves = parse_moves(extract_answer(comp.text))
                result = sokoban.verify(puzzle.level, moves) if moves is not None else None
                records.append({
                    "mode": mode,
                    "puzzle_id": puzzle.id,
                    "difficulty": puzzle.difficulty,
                    "optimal_len": len(puzzle.optimal),
                    "n_tokens": n_tokens,
                    "truncated": comp.finish_reason == "length",
                    "format_ok": moves is not None,
                    "legal": bool(result and result.legal),
                    "solved": bool(result and result.solved),
                    "plan_len": len(moves) if moves is not None else None,
                    "text": comp.text,
                })
        throughput[mode] = {"generated_tokens": total_tokens, "seconds": elapsed,
                            "tokens_per_second": total_tokens / elapsed}

    with open(args.out_dir / "completions.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    summary = summarize(records, args.max_tokens)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out_dir / "summary.md").write_text(to_markdown(summary))
    (args.out_dir / "throughput.json").write_text(json.dumps(throughput, indent=2))
    print(to_markdown(summary))
    print(json.dumps(throughput, indent=2))


if __name__ == "__main__":
    main()
