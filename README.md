# spatial-planning-GRPO

Procedural spatial-planning puzzles with exact verifiers, for RL with verifiable rewards (RLVR).

Status: early. One family (Sokoban) and a length-measurement script. No training code yet.

## Layout

- `src/spatial_planning/families/sokoban.py`: generator, BFS solver (optimal), exact verifier, prompt.
- `src/spatial_planning/parsing.py`: reads the plan from `<answer>` tags after any `<think>` block.
- `src/spatial_planning/lengths.py`: length percentiles and cap sweep.
- `scripts/measure_lengths.py`: samples the base model with vLLM and reports completion lengths.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Measure baseline lengths (GPU)

```bash
pip install -e ".[measure]"
python scripts/measure_lengths.py --model Qwen/Qwen3-4B --out-dir results/lengths
```

Pause with Ctrl+C at any time, or shut the PC down. Run the same command again to resume.
Finished chunks of 20 puzzles are kept; a stop loses at most one chunk.

Pick the generation cap near the p75 of completion length. If more than 25% of
completions hit `--max-tokens`, p75 is censored: raise `--max-tokens` and run again.
