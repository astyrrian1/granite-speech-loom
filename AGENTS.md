# Granite Speech (Loom Port)

Loom port, kernel optimizations, and benchmarks for Granite Speech.

## Mechanical Completion & Repo Hygiene Gates

Before claiming completion or landing changes on `main`, satisfy these six gates:

1. **Official tool provenance only:** Generate rooflines with `roofline.py --buckets`, select/record baselines with `pick_llamacpp.sh` (ROCm) and `perf_vulkan.jsonl` (Vulkan), check drafters with `llama_spec_tune.py` / `find_drafter.py`, and write only `perf.py` / `c4_steady.py` rows to `bench/perf_log.jsonl`. Put custom subsystem or standalone kernel microbenchmarks in `bench/subsystem_bench.jsonl`. Hardware constants for Strix Halo (`gfx1151`): **32 MB MALL**, **228 GB/s** measured streaming read, **43.8 TFLOP/s** @ 85 W (never `16-megabyte` MALL claims).
2. **Single canonical package & non-negotiable correctness gates:**
   - **LLM / VLM / omni ports:** Pin one canonical `pkg_hash` and pass `gates.sh LEVEL=full` + `audit.py` with `0` FAIL (including `context_admit`, `chat_probe.py --verify`, and `template_compare` for `None`/`True`/`False` when thinking is supported). Never skip, mock, or loosen a gate.
   - **Non-LLM speech / audio / TTS ports:** Pass V1-V4 oracle parity, `loom-test` A/B kernel checks, `loom-compile-report` (`0` spills / `0 B` private mem where applicable), and repo hygiene tests.
3. **Zero hand-typed benchmark numbers in docs:** Generate `bench/report.{html,md}` via `report.py` and render `README.md` / `docs/benchmark-report.md` deterministically via `scripts/render_docs.py --check` when present (executive summary first).
4. **Verified licenses & pinned upstream SHAs:** Verify every third-party license from the upstream `LICENSE` file and pin exact commits via `git rev-parse HEAD` in `NOTICE` and reuse maps. **`ROCm/hrx-loom-library` and `loom-fun/loom-skills` are MIT License** — never Apache-2.0.
5. **Parallel subagent single-writer discipline:** Optimization subagents only prototype/A/B kernels in isolated branches or worktrees and return structured evidence. Subagents never edit `README.md`, `docs/benchmark-report.md`, `NOTICE`, `bench/perf_log.jsonl`, or `bench/decisions.jsonl`. The coordinator integrates winners, logs every keep/reject in `bench/decisions.jsonl`, verifies zero rejected kernels remain wired, and regenerates docs once from the canonical package.
6. **GPU lease wrapper & hermetic hygiene tests:** Serialize shared-GPU runs through the host's exclusive GPU lease wrapper (`maximum_queue_count=1` if shared) — never use legacy `flock` lock files. Before committing, run:
   ```bash
   HOME=$(mktemp -d) python3 -m unittest discover -s test -p "test_*hygiene*.py" -v
   ```
