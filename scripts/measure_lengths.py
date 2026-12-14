"""Measure the base model's completion lengths on Sokoban, to pick the generation cap.

Run on a GPU machine:
    pip install -e ".[measure]"
    python scripts/measure_lengths.py --model Qwen/Qwen3-4B --out-dir results/lengths

Pause and resume: press Ctrl+C (or shut the PC down) at any time. Run the
same command again to continue. Finished chunks are kept and skipped.

Output:
    completions.jsonl   one row per sampled completion (append-only)
    summary.json        length percentiles, truncation, solve rate, cap sweep
    summary.md          the same as tables
    throughput.json     generated tokens per second (feeds the compute estimate)
    throughput.jsonl    per-chunk timing log (append-only)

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
from spatial_planning.resume import append_jsonl, read_jsonl, repair_jsonl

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
    ap.add_argument("--chunk", type=int, default=20,
                    help="puzzles per saved chunk; a stop loses at most one chunk")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams  # imported here so tests do not need vLLM

    args.out_dir.mkdir(parents=True, exist_ok=True)
    puzzles = [sokoban.generate(PROBE_SEED_BASE + i, d)
               for d in args.difficulties for i in range(args.n_per_difficulty)]

    completions_path = args.out_dir / "completions.jsonl"
    throughput_path = args.out_dir / "throughput.jsonl"
    repair_jsonl(completions_path)
    repair_jsonl(throughput_path)
    done = {(r["mode"], r["puzzle_id"]) for r in read_jsonl(completions_path)}
    todo = {mode: [p for p in puzzles if (mode, p.id) not in done] for mode in args.modes}
    n_left = sum(len(v) for v in todo.values())
    print(f"resume: {len(done)} puzzle-mode pairs done, {n_left} left")

    if n_left:
        llm = LLM(model=args.model, max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_mem, seed=0)
        tok = llm.get_tokenizer()
        for mode in args.modes:
            pending = todo[mode]
            for start in range(0, len(pending), args.chunk):
                chunk = pending[start:start + args.chunk]
                prompts = [
                    tok.apply_chat_template(
                        [{"role": "user", "content": sokoban.prompt(p)}],
                        tokenize=False, add_generation_prompt=True,
                        enable_thinking=(mode == "think"),
                    )
                    for p in chunk
                ]
                params = SamplingParams(n=args.samples, max_tokens=args.max_tokens, **SAMPLING[mode])
                t0 = time.time()
                outputs = llm.generate(prompts, params)
                elapsed = time.time() - t0
                rows, total_tokens = [], 0
                for puzzle, out in zip(chunk, outputs):
                    for comp in out.outputs:
                        n_tokens = len(comp.token_ids)
                        total_tokens += n_tokens
                        moves = parse_moves(extract_answer(comp.text))
                        result = sokoban.verify(puzzle.level, moves) if moves is not None else None
                        rows.append({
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
                # One append per chunk: a stop loses at most this chunk.
                append_jsonl(completions_path, rows)
                append_jsonl(throughput_path, [{"mode": mode, "generated_tokens": total_tokens,
                                                "seconds": elapsed}])
                print(f"{mode}: {start + len(chunk)}/{len(pending)} puzzles this session")

    records = read_jsonl(completions_path)
    throughput = {}
    for t in read_jsonl(throughput_path):
        agg = throughput.setdefault(t["mode"], {"generated_tokens": 0, "seconds": 0.0})
        agg["generated_tokens"] += t["generated_tokens"]
        agg["seconds"] += t["seconds"]
    for agg in throughput.values():
        agg["tokens_per_second"] = agg["generated_tokens"] / max(agg["seconds"], 1e-9)

    summary = summarize(records, args.max_tokens)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out_dir / "summary.md").write_text(to_markdown(summary))
    (args.out_dir / "throughput.json").write_text(json.dumps(throughput, indent=2))
    print(to_markdown(summary))
    print(json.dumps(throughput, indent=2))

if __name__ == "__main__":
    main()
