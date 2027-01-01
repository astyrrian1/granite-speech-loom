#!/usr/bin/env python3
"""Repository hygiene tests for roofline records, decision logs, model card, and docs."""

import json
import os
import pathlib
import re
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
ROOFLINE_JSON = ROOT / "bench" / "roofline.json"
DECISIONS_JSONL = ROOT / "bench" / "decisions.jsonl"
TARGETS_JSONL = ROOT / "bench" / "targets.jsonl"
MODEL_JSON = ROOT / "model.json"
MODEL_LOCK = ROOT / "model.json.lock"

STALE_MALL_PATTERNS = [
    re.compile(r"(?i)~?\b16\s*(?:MiB|MB)\s+MALL\b"),
    re.compile(r"(?i)\bMALL\b[^.\n]{0,20}~?\b16\s*(?:MiB|MB)\b"),
]


def find_progress_py():
    candidates = []
    env_dir = os.environ.get("LOOM_SKILLS_DIR")
    if env_dir:
        candidates.append(pathlib.Path(env_dir) / "skills" / "loom-roofline" / "progress.py")
        candidates.append(pathlib.Path(env_dir) / "loom-roofline" / "progress.py")
    home = pathlib.Path.home()
    candidates.extend(
        [
            home / "halo-loom" / "loom-skills" / "skills" / "loom-roofline" / "progress.py",
            home / ".gemini" / "config" / "plugins" / "loom-skills" / "skills" / "loom-roofline" / "progress.py",
        ]
    )
    for c in candidates:
        if c.is_file():
            return c
    return None


class TestRepoHygiene(unittest.TestCase):
    def test_roofline_json_schema_and_bucket_sums(self):
        self.assertTrue(ROOFLINE_JSON.is_file(), "bench/roofline.json missing")
        rj = json.loads(ROOFLINE_JSON.read_text(encoding="utf-8"))

        self.assertIn("device", rj)
        self.assertEqual(rj["bw"], 228e9)
        self.assertEqual(rj["flops"], 43.8e12)
        self.assertEqual(rj["flops_spec"], 59e12)
        self.assertEqual(rj["power_mode"], "85 W")
        self.assertEqual(rj["mall_mb"], 32)
        self.assertIn("campaign", rj)
        self.assertIn("budget_h", rj["campaign"])
        self.assertIn("reserve_min", rj["campaign"])
        self.assertIsInstance(rj["metrics"], list)
        self.assertGreaterEqual(len(rj["metrics"]), 1)

        seen_metrics = set()
        for m in rj["metrics"]:
            for field in ("metric", "ceiling", "target", "stretch", "roof_ms", "buckets"):
                self.assertIn(field, m, f"missing field {field} in metric {m.get('metric')}")
            self.assertNotIn(m["metric"], seen_metrics)
            seen_metrics.add(m["metric"])
            self.assertGreater(m["ceiling"], 0)
            self.assertGreater(m["target"], 0)
            self.assertGreater(m["stretch"], 0)

            bucket_sum_ms = sum(b["floor_ms"] for b in m["buckets"].values())
            bucket_sum_bytes = sum(b["bytes"] for b in m["buckets"].values())
            self.assertAlmostEqual(bucket_sum_ms, m["roof_ms"], places=3)
            self.assertAlmostEqual(1000.0 / bucket_sum_ms, m["ceiling"], delta=0.1)
            self.assertEqual(bucket_sum_bytes, m["bytes"])
            self.assertEqual(bucket_sum_bytes, rj["gemm_1x_read_bytes"])

    def test_progress_py_parses_roofline_and_targets(self):
        self.assertTrue(TARGETS_JSONL.is_file(), "bench/targets.jsonl missing")
        rj = json.loads(ROOFLINE_JSON.read_text(encoding="utf-8"))
        metric_names = {m["metric"] for m in rj["metrics"]}
        rows = [json.loads(line) for line in TARGETS_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(rows), 2)
        for row in rows:
            for key in ("ts", "metric", "value", "commit", "change", "kept"):
                self.assertIn(key, row)
            self.assertIn(row["metric"], metric_names)
            self.assertGreater(row["value"], 0)

        progress_py = find_progress_py()
        if progress_py is None:
            self.skipTest("loom-roofline/progress.py not installed on this machine")
        res = subprocess.run(
            [sys.executable, str(progress_py), str(ROOFLINE_JSON), str(TARGETS_JSONL)],
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
        self.assertIn("->", res.stdout)

    def test_decisions_jsonl_valid(self):
        self.assertTrue(DECISIONS_JSONL.is_file(), "bench/decisions.jsonl missing")
        lines = [line for line in DECISIONS_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(lines), 3)
        required_keys = {"ts", "commit", "decision", "chosen", "rejected"}
        commits = []
        for idx, line in enumerate(lines):
            rec = json.loads(line)
            self.assertTrue(required_keys.issubset(rec.keys()), f"line {idx+1} missing keys: {required_keys - set(rec.keys())}")
            self.assertIsInstance(rec["rejected"], list)
            commits.append(rec["commit"])
        self.assertIn("51f683a", commits)
        self.assertIn("48df51f", commits)

    def test_model_json_and_lock_complete(self):
        card = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
        lock = json.loads(MODEL_LOCK.read_text(encoding="utf-8"))
        for key in ("programs", "services", "variants", "presets"):
            self.assertIn(key, card)
        self.assertEqual(lock.get("schema_version"), 2)
        self.assertGreaterEqual(len(lock.get("files", [])), 2)

        def check_paths(obj):
            if isinstance(obj, dict):
                if "path" in obj and isinstance(obj["path"], str):
                    if not str(obj.get("origin", "")).startswith("@checkpoint/"):
                        self.assertTrue((ROOT / obj["path"]).is_file(), f"missing {obj['path']}")
                for v in obj.values():
                    check_paths(v)
            elif isinstance(obj, list):
                for item in obj:
                    check_paths(item)

        check_paths(card)

    def test_no_stale_16mb_mall_claims(self):
        scan_roots = [
            ROOT / "README.md",
            ROOT / "docs",
            ROOT / "bench",
            ROOT / "program",
            ROOT / "tools",
        ]
        offenders = []
        for target in scan_roots:
            if not target.exists():
                continue
            files = [target] if target.is_file() else sorted(target.rglob("*"))
            for f in files:
                if not f.is_file() or f.suffix in (".npy", ".bin", ".vmfb", ".png"):
                    continue
                txt = f.read_text(encoding="utf-8", errors="ignore")
                for lineno, line in enumerate(txt.splitlines(), 1):
                    for pat in STALE_MALL_PATTERNS:
                        if pat.search(line):
                            offenders.append(f"{f.relative_to(ROOT)}:{lineno}: {line.strip()}")
        self.assertEqual(offenders, [], "stale 16 MiB/MB MALL claim(s) found:\n" + "\n".join(offenders))


    def test_agents_gate_and_no_legacy_lock(self):
        import subprocess
        agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("## Mechanical Completion & Repo Hygiene Gates", agents)
        notice_path = ROOT / "NOTICE"
        if notice_path.is_file():
            notice = notice_path.read_text(encoding="utf-8")
            self.assertNotIn("hrx-loom-library (Apache", notice)
            self.assertNotIn("loom-skills (Apache", notice)
        legacy_lock = "/tmp/" + "halo_gpu.lock"
        listed = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        bad_lock = []
        for rel in listed:
            if rel.startswith("test/test_") and "hygiene" in rel:
                continue
            p = ROOT / rel
            if not p.is_file() or p.suffix in (".png", ".jpg", ".npy", ".bin", ".vmfb", ".wav", ".gguf"):
                continue
            if legacy_lock in p.read_text(encoding="utf-8", errors="ignore"):
                bad_lock.append(rel)
        self.assertEqual(bad_lock, [], f"legacy lock file references found: {bad_lock}")

if __name__ == "__main__":
    unittest.main()
