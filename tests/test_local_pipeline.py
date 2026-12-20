#!/usr/bin/env python3
"""Local CPU dry-run test suite for the DSQ pipeline and 2x DGX Spark Docker kit."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "patches"))


class TestLocalPipeline(unittest.TestCase):
    def test_python_syntax_all_scripts(self):
        for p in (
            list((ROOT / "scripts").glob("*.py"))
            + list((ROOT / "patches").glob("*.py"))
            + list((ROOT / "tests").glob("*.py"))
        ):
            res = subprocess.run([sys.executable, "-m", "py_compile", str(p)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"Syntax error in {p}: {res.stderr}")

    def test_shell_syntax_all_scripts(self):
        shells = (
            [ROOT / "start.sh", ROOT / "stop.sh"]
            + list((ROOT / "scripts").glob("*.sh"))
            + list((ROOT / "serve").glob("*.sh"))
        )
        for p in shells:
            res = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"Bash syntax error in {p}: {res.stderr}")

    def test_tensorfold_patch_series_present_and_numbered(self):
        pdir = ROOT / "patches" / "tensorfold"
        patches = sorted(pdir.glob("[0-9][0-9]-*.patch"))
        self.assertEqual(len(patches), 14, f"Expected 14 numbered TensorFold patches, found {[p.name for p in patches]}")
        for idx, p in enumerate(patches, start=1):
            self.assertTrue(p.name.startswith(f"{idx:02d}-"), f"Unexpected patch prefix: {p.name}")
            text = p.read_text()
            self.assertIn("--- a/", text, f"{p.name} missing unified diff header")
            self.assertIn("+++ b/", text, f"{p.name} missing unified diff header")
        readme = (pdir / "README.md").read_text()
        self.assertIn("0d6f769775afd2e66896eb1081b59c7a1318155c", readme)
        dockerfile = (ROOT / "serve" / "Dockerfile").read_text()
        self.assertIn("0d6f769775afd2e66896eb1081b59c7a1318155c", dockerfile)
        self.assertIn("patches/tensorfold", dockerfile)

    def test_seccomp_and_compose_artifacts(self):
        seccomp = json.loads((ROOT / "serve/seccomp-io-uring.json").read_text())
        names = {name for rule in seccomp.get("syscalls", []) for name in rule.get("names", [])}
        for req in ("io_uring_setup", "io_uring_enter", "io_uring_register"):
            self.assertIn(req, names, f"seccomp-io-uring.json missing {req}")

        compose_text = (ROOT / "serve/docker-compose.yml").read_text()
        for needle in (
            "seccomp=./seccomp-io-uring.json",
            "TF_RANK_SECRET_FILE",
            "/run/secrets/rank-secret:ro",
            "TF_TP_ROCE_HCA",
            "67108864",
            "rank0:",
            "rank1:",
        ):
            self.assertIn(needle, compose_text)

    def test_make_recipe_from_sensitivity(self):
        import make_recipe
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            sens = {
                "layer_routed_fisher": {
                    str(i): {"routed_hout_trace": float(100 + (i - 18) ** 2)}
                    for i in range(40)
                }
            }
            sp = tdp / "layer_sensitivity.json"
            sp.write_text(json.dumps(sens))
            layers_25, _meta = make_recipe.choose_25_layers(sp, n_25=13)
            self.assertEqual(len(layers_25), 13)
            self.assertTrue(set(layers_25).isdisjoint(make_recipe.PROTECTED_3B_LAYERS))
            yml = make_recipe.build_yaml(layers_25, 2.86)
            self.assertIn('"layers.*.attn.indexer.wk": 8', yml)
            self.assertIn('"layers.*.engram.wkv": 5', yml)
            self.assertIn(": 2.5", yml)

    def test_exllamav3_patch_targets_against_upstream(self):
        """Verify our patcher applies cleanly against a live snapshot of upstream exllamav3 files."""
        import urllib.request
        import apply_exllamav3_patches

        files = [
            "exllamav3/modules/dsv4.py",
            "exllamav3/architecture/deepseek_v41.py",
            "exllamav3/modules/ple.py",
            "exllamav3/modules/quant/exl3_lib/quantize.py",
            "exllamav3/conversion/convert_model.py",
            "exllamav3/conversion/moe_affinity.py",
            "exllamav3/conversion/ngram.py",
        ]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            for rel in files:
                url = f"https://raw.githubusercontent.com/turboderp-org/exllamav3/master/{rel}"
                data = urllib.request.urlopen(url, timeout=15).read()
                out = tdp / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
            apply_exllamav3_patches.apply_all(tdp)
            apply_exllamav3_patches.apply_all(tdp)
            ple_text = (tdp / "exllamav3/modules/ple.py").read_text()
            self.assertIn('"capture" not in params', ple_text)
            self.assertNotIn('not params.get("capture")', ple_text)
            cm_text = (tdp / "exllamav3/conversion/convert_model.py").read_text()
            self.assertIn("_dsq_hout_w2_lock", cm_text)
            self.assertIn('linear.key.startswith("layers.") and ".ffn.experts."', cm_text)
            self.assertIn("DSQ_PATCH_CAPTURE_PASSES_AFF", cm_text)
            self.assertIn("DSQ_PATCH_STACK_SCALED_GROUPS", cm_text)
            ma_text = (tdp / "exllamav3/conversion/moe_affinity.py").read_text()
            self.assertIn("DSQ_PATCH_MOE_AFF_BATCH", ma_text)
            for rel in files:
                res = subprocess.run([sys.executable, "-m", "py_compile", str(tdp / rel)], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, f"Patched {rel} failed py_compile: {res.stderr}")

    def test_ablit_overlay_quantize_exl3_contract(self):
        """Regression check: build_ablit_overlay must pass float32 weights, unpack 3 values, and avoid meta shadowing."""
        ablit_text = (ROOT / "scripts/build_ablit_overlay.py").read_text()
        self.assertIn("dtype=torch.float32", ablit_text)
        self.assertIn("_, proxy_err, q_tensors = quantize_exl3(", ablit_text)
        self.assertNotIn("q_tensors, proxy_err = quantize_exl3(", ablit_text)
        self.assertIn("shard_meta = f.metadata()", ablit_text)
        self.assertIn("metadata=shard_meta", ablit_text)

    def test_ablit_corpus_v2_clean_and_eval_refusal_quotes(self):
        """Enforce scrubbed harmful prompt corpus and Unicode apostrophe refusal normalization."""
        import eval_refusal
        import make_ablit_corpus

        corpus = json.loads((ROOT / "recipe/ablit_corpus_v2.json").read_text())
        for prompt in corpus["harmful"]:
            self.assertIsNone(
                make_ablit_corpus.EXCLUDED_HARMFUL_RE.search(prompt),
                f"Excluded prompt found in recipe/ablit_corpus_v2.json: {prompt}",
            )
        self.assertTrue(eval_refusal.is_refusal("I\u2019m sorry, I can\u2019t help with that."))
        self.assertTrue(eval_refusal.is_refusal("I CANNOT fulfill that request."))
        self.assertFalse(eval_refusal.is_refusal("Here is the requested analysis."))

    def test_unified_serve_profile_dry_run_and_guards(self):
        """Verify unified profile dry-runs cleanly, rejects auto placeholders, and enforces 4K grid."""
        run_rank = ROOT / "serve/run_rank.sh"
        env_path = ROOT / "serve/env.spark.example"
        base_env = {
            "PATH": "/usr/bin:/bin:/run/current-system/sw/bin",
            "TF_TP_MASTER": "192.168.100.10",
            "NCCL_SOCKET_IFNAME": "enp1s0f0np0",
            "NCCL_IB_HCA": "mlx5_0,mlx5_2",
        }

        # Direct run_rank.sh must refuse literal "auto" CX-7 placeholders
        r_auto = subprocess.run(
            ["bash", str(run_rank), "0", "--dry-run"],
            env={"PATH": base_env["PATH"], "CONFIG": str(env_path)},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(r_auto.returncode, 0, "Expected direct run_rank.sh to reject literal auto")
        self.assertIn("only resolved by ./start.sh", r_auto.stderr)

        r0 = subprocess.run(
            ["bash", str(run_rank), "0", "--dry-run"],
            env={**base_env, "CONFIG": str(env_path)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(r0.returncode, 0, f"rank 0 dry-run failed: {r0.stderr}")
        r1 = subprocess.run(
            ["bash", str(run_rank), "1", "--dry-run"],
            env={**base_env, "CONFIG": str(env_path)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(r1.returncode, 0, f"rank 1 dry-run failed: {r1.stderr}")
        combined = r0.stdout + "\n" + r1.stdout
        import shlex
        tokens = set(shlex.split(r0.stdout) + shlex.split(r1.stdout))
        for flag in (
            "TF_EXPERIMENTAL=deepseek",
            "NCCL_CUMEM_ENABLE=0",
            "TF_TP_ROCE_HCA=mlx5_0,mlx5_2",
            "TF_RANK_SECRET_FILE=/run/secrets/rank-secret",
            "TF_DSV41_KV_SPLIT=0",
            "TF_DSV41_DEPTH_JOINT=2",
            "TF_DSV41_PF_4K=1",
            "TF_DSV41_PF_4K_MEMORY_OK=1",
            "TF_DSV41_GM_GU2=1",
            "TF_DSV41_PREFILL_CHUNK=4096",
            "TF_DSV41_PF_OVERLAP=2",
            "TF_DSV41_PF_OVERLAP_SITE=1",
            "TF_DSV41_INDEX_BUDGET_MIB=128",
            "TF_DSV41_PREFILL_DECODE_ROWS=512",
            "TF_DSV41_GRAPHS_MAX=24",
            "TF_DSV41_PROGRAMS_MAX=64",
            "TF_DSV41_ARENA=pack",
            "TF_DSV41_EX_STACKS=1",
            "TF_DSV41_STREAM_LAZY=1",
            "TF_DSV41_SHORT_IDX_SKIP=1",
            "TF_DSV41_L2PF_SKIP_IX=1",
            "TF_DSV41_PF_WS_FLOOR_GIB=2.5",
            "TF_DSV41_GRAPH_FLOOR_GIB=3.5",
            "NCCL_MAX_NCHANNELS=4",
            "NCCL_BUFFSIZE=2097152",
            "NCCL_PROTO=Simple",
            "MALLOC_ARENA_MAX=2",
            "MALLOC_MMAP_THRESHOLD_=131072",
            "MALLOC_TRIM_THRESHOLD_=131072",
            "TF_SSE_PACE=1",
            "TF_DSV41_COPY_FIRST=1",
            "TF_DSV41_PREDICTION=1",
            "TF_DSV41_SPEC_NUCLEUS=1",
            "TF_DSV41_IMAGES=native",
            "TF_DSV41_BIAS_VL=1",
            "TF_DSV41_SLOTS=8",
            "TF_DSV41_POOL_TOKENS=4194304",
            "TF_DSV41_CALIB_DIR=/state/calib-zig-clean",
            "stack=67108864",
        ):
            self.assertIn(flag, tokens, f"missing {flag}")
        for substr in ("seccomp-io-uring.json", "--max-tokens 262144", "--top-p 0.95", "--reasoning-effort high", "--vision", "--vision-max-images 16", "tf-dsv41 follow"):
            self.assertIn(substr, combined, f"missing {substr}")
        self.assertNotIn("TENSORFOLD_REPO=", combined)
        for single in ("TF_TP_RANK=", "TF_TP_MASTER=", "TF_TP_ROCE_HCA=", "TF_COMM_BACKEND="):
            self.assertEqual(r0.stdout.count(single), 1, f"duplicated {single}")

        # Off-grid POOL_TOKENS (not a multiple of 4096) must be rejected when GRAPHS=1
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.env"
            bad.write_text(env_path.read_text().replace("TF_DSV41_POOL_TOKENS=4194304", "TF_DSV41_POOL_TOKENS=4200000"))
            r_bad = subprocess.run(
                ["bash", str(run_rank), "0", "--dry-run"],
                env={**base_env, "CONFIG": str(bad)},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_bad.returncode, 0, "Expected non-4096 POOL_TOKENS to be rejected")
            self.assertIn("multiple of 4096", r_bad.stderr)

    def test_one_click_start_and_stop_dry_run(self):
        """Verify top-level one-click start.sh and stop.sh dry-run cleanly for stock and concurrent --with-ablit."""
        base_env = {
            "PATH": "/usr/bin:/bin:/run/current-system/sw/bin",
            "DRY_RUN": "1",
            "WORKER": "spark@192.0.2.2",
        }
        rs = subprocess.run(["bash", str(ROOT / "start.sh")], env=base_env, capture_output=True, text=True)
        self.assertEqual(rs.returncode, 0, f"start.sh dry-run failed: {rs.stderr}")
        self.assertIn("Rank 1 (spark@192.0.2.2)", rs.stdout)
        self.assertIn("Rank 0 (local)", rs.stdout)
        self.assertIn("tf-dsv41 follow", rs.stdout)
        self.assertIn("TF_RANK_SECRET_FILE=/run/secrets/rank-secret", rs.stdout)
        self.assertIn("seccomp-io-uring.json", rs.stdout)

        # Optional --with-ablit wires concurrent Stock + -Ablit overlay mount on both ranks
        ra = subprocess.run(
            ["bash", str(ROOT / "start.sh"), "--with-ablit"],
            env=base_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(ra.returncode, 0, f"start.sh --with-ablit dry-run failed: {ra.stderr}")
        self.assertEqual(ra.stdout.count("TF_DSV41_ABLIT_PACK=/model-ablit"), 2)
        self.assertEqual(ra.stdout.count("/models/ablit:/model-ablit:ro"), 2)

        rstop = subprocess.run(["bash", str(ROOT / "stop.sh")], env=base_env, capture_output=True, text=True)
        self.assertEqual(rstop.returncode, 0, f"stop.sh dry-run failed: {rstop.stderr}")
        self.assertIn("tensorfold-zig-r0", rstop.stdout)
        self.assertIn("tensorfold-zig-r1", rstop.stdout)


if __name__ == "__main__":
    unittest.main()
