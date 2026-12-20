"""T4 path: engine selection, command line, benchmark, reduced pilot, validity of checks. SIMULATED model and Lean."""
import json
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from tests.fakes import BAD, G, OK, SKETCH, FakeModel, kind, lemma_answer, retriever, verifier
from tests.helpers import HEADER

from atp.experiment import benchmark, report
from atp.experiment import integration as it
from atp.experiment import runner as R
from atp.model import backends as B

T4 = {"name": "Tesla T4", "memory_total_mib": 15360, "memory_used_mib": 0, "driver": "580", "cuda": 13.0}


def quiet(*_a, **_k):
    pass


class TestEngine(unittest.TestCase):
    def test_server_command(self):
        seen = {}

        class P:
            pid, returncode = 1, None

            def __init__(self, cmd, **kw):
                seen["cmd"], seen["env"] = cmd, kw["env"]

            def poll(self):
                return None
        for gpu, want, no in ((T4, ["float16", "bitsandbytes", "--enforce-eager", "TRITON_ATTN"], "fp8"),
                              ({**T4, "name": "NVIDIA A100-SXM4-40GB", "memory_total_mib": 40960}, ["bfloat16"], "--attention-backend")):
            prof = B.choose_profile(gpu)
            s = B.VLLMServer("/m", prof, {"fp8": "fp8", "installed": {}}, 32768, log=Path(tempfile.mkdtemp()) / "l",
                             attention="TRITON_ATTN" if prof["precision"] == "nf4" else None)
            states = iter([False, True])
            with mock.patch.object(subprocess, "Popen", P), mock.patch.object(s, "healthy", lambda: next(states)):
                s.start()
            self.assertTrue(set(want) <= set(seen["cmd"]), seen["cmd"])
            self.assertNotIn(no, seen["cmd"])

    def test_engine_order_and_fallback(self):
        tried = []

        def start(self, timeout=0):
            tried.append(self.attention)
            if self.attention in fail:
                raise B.BackendError("no")
            return self
        inst = {"vllm": "0.19.1", "installed": {}}
        hf = types.SimpleNamespace(name="hf")
        prof = B.choose_profile(T4)
        with mock.patch.object(B.VLLMServer, "start", start), mock.patch.object(B, "install_vllm", lambda *a, **k: inst), \
                mock.patch.object(B, "HFGenerator", lambda *a, **k: hf), mock.patch("builtins.print"):
            for fail, name, n in ((), "vllm", 1), (("TRITON_ATTN",), "vllm", 2), (("TRITON_ATTN", "FLASHINFER"), "hf", 2):
                tried.clear()
                b = B.start_backend(prof, 32768, "/m", T4)
                self.assertEqual((b.name, len(tried), b.profile["backend"]), (name, n, name))

    def test_only_the_nf4_version_is_installed_on_t4(self):
        cmds = []

        def run(cmd, **kw):
            cmds.append(cmd)
            return types.SimpleNamespace(returncode=0, stderr="", stdout="x\n@@" + json.dumps({"vllm": "0.19.1", "bitsandbytes": "0.49.2"}))
        d = Path(tempfile.mkdtemp())
        (d / "env").mkdir()
        with mock.patch.object(subprocess, "run", run), mock.patch.object(B.shutil, "rmtree"):
            got = B.install_vllm(T4, d / "env", d / "log", nf4=True)
            n = len(cmds)
            self.assertEqual(B.install_vllm(T4, d / "env", d / "log", nf4=True)["vllm"], "0.19.1")   # second call: nothing to do
            self.assertEqual(len(cmds), n)
        self.assertEqual(got["vllm"], "0.19.1")
        self.assertTrue(any("bitsandbytes==0.49.2" in c and "vllm==0.19.1" in c for c in cmds))
        compile(next(c[-1] for c in cmds if c[1] == "-c"), "check", "exec")

    def test_batch_limit(self):
        g = B.HFGenerator.__new__(B.HFGenerator)
        g.kv_tokens, g._ids = 40000, lambda m: [0] * 1000
        req = [types.SimpleNamespace(messages=(), max_new_tokens=n) for n in (8192, 8192, 8192, 16384)]
        self.assertEqual((g._fit(req[:3]), g._fit(req), g._fit(req[3:]), g._fit([])), (3, 3, 1, 0))


class TestT4Pilot(unittest.TestCase):
    def lab(self, root, gpu="Tesla T4", precision="nf4"):
        recs = {f"{d}/p{i}": {"problem_id": f"{d}/p{i}", "name": "demo_thm", "header": HEADER, "formal_statement": G.statement,
                              "dataset": d, "category": "c"} for d in ("minif2f", "putnambench") for i in range(30)}

        class Cfg:
            drive_root = Path(root)
        ws = types.SimpleNamespace(cfg=Cfg, review_dir=Path(root) / "review", artifacts=types.SimpleNamespace(path=lambda n: Path(root) / n))

        def rule(m, s):
            k = kind(m)
            return OK if s % 4 == 0 else SKETCH if k == "SKETCH" else lemma_answer(m) if k == "LEMMA" else BAD
        hw = {"name": gpu, "profile": {"precision": precision, "max_num_seqs": 12, "concurrency": 12}}
        lab = R.Lab(ws, FakeModel(rule, 0.001), verifier(), retriever(), hw)
        pilot = {p: r for p, r in recs.items() if int(p.split("/p")[1]) < 20}
        test = {"t/" + p: dict(r, problem_id="t/" + p) for p, r in recs.items()}
        lab.problems = lambda part: {"pilot": pilot, "dev": recs, "test": test}[part]
        return lab

    def test_benchmark_then_pilot(self):
        lab = self.lab(tempfile.mkdtemp())
        with self.assertRaises(R.pl.StepError):                          # no guessing: measure first
            R.run_pilot(lab, 4, progress=quiet)
        plan = benchmark.run(lab, printer=quiet)
        self.assertFalse({r["problem"] for r in plan["sample"]} & set(lab.problems("pilot")))
        self.assertEqual(len(plan["sample"]), 12)
        plan["pilot"] = {"name": "pilot_t4", "problems": {"minif2f": 4, "putnambench": 4}}
        R.atomic_write_json(R.plan_path(lab), plan)
        out = R.run_pilot(lab, 4, progress=quiet)
        self.assertTrue(out["complete"])
        self.assertEqual((out["calibration"]["budget"], lab.cfg["common"]["caps"]["RETRY"]), (16384, 8192))
        rep = report.pilot_report(lab, out)
        self.assertEqual({s: t["episodes"] for s, t in rep["systems"].items()}, {s: 8 for s in ("B1", "B2", "B3", "M1", "EXPLORE")})
        self.assertEqual(rep["projection"]["t4"]["main"]["episodes"], (30 + 20) * 4)     # only 30 + 20 simulated test problems
        self.assertIn("total_by_test_problems", rep["projection"]["t4"])
        with self.assertRaises(R.NotApproved):
            R.run_test_mode(lab, "main", 1)
        lab.hardware["name"] = "NVIDIA L4"                               # the plan belongs to the T4
        self.assertIsNone(R.read_plan(lab))

    def test_gpu_checks_run_in_short_form(self):
        root = tempfile.mkdtemp()
        lab = self.lab(root)
        lab.gen.backend.rule = lambda m, s: (lemma_answer(m) if kind(m) == "LEMMA" else SKETCH if kind(m) == "SKETCH" else BAD) + "x" * 900
        lab.problems = lambda part, f=lab.problems: {} if part == "pilot" else f(part)
        suite = it.Suite(root, quiet)
        with mock.patch.object(it.backends, "gpu_info", lambda: T4):
            it.gpu_suite(lab, suite)
        self.assertEqual({k: v["ok"] for k, v in suite.rep["checks"].items()}, {k: True for k in it.GPU_CHECKS}, suite.rep["checks"])
        self.assertLessEqual(max(r.max_new_tokens for r in lab.gen.backend.calls), 3072)

    def test_fast_gpu_keeps_the_full_pilot(self):
        lab = self.lab(tempfile.mkdtemp(), "NVIDIA A100-SXM4-40GB", "bf16")
        self.assertEqual(R.pilot_experiment(lab)["budget"], 32768)
        R.apply_agent(lab, R.load_experiment("pilot_t4"))
        R.apply_agent(lab, R.load_experiment("pilot"))
        self.assertEqual(lab.cfg, R.load_agent_config())

    def test_scope_is_consistent(self):
        p, s = R.load_experiment("pilot_t4"), R.final_scope("t4")
        self.assertEqual((p["budget"], p["agent_common"]), (s["main"]["budget"], s["agent_common"]))
        self.assertEqual((s["main"]["systems"], s["ablation"]["systems"]), (["B1", "B2", "B3", "M1"], ["M1_no_cost"]))
        caps = R.load_agent_config()["common"]["caps"]
        self.assertEqual({k: v // 2 for k, v in caps.items()}, p["agent_common"]["caps"])     # everything is halved alike


class TestValidity(unittest.TestCase):
    def test_checks_are_bound_to_code_and_gpu(self):
        root = Path(tempfile.mkdtemp())
        s = it.Suite(root, quiet)
        R.atomic_write_json(root / "hardware_last_session.json", {"context": {"gpu": "T4"}})
        for n in ("lean.soundness", "gpu.budget"):
            s.check(n, lambda: {})
        self.assertEqual(s.missing(["lean.soundness", "gpu.budget"]), [])
        R.atomic_write_json(root / "hardware_last_session.json", {"context": {"gpu": "A100"}})
        self.assertEqual(s.missing(["lean.soundness", "gpu.budget"]), ["gpu.budget"])
        for n in ("lean.soundness", "gpu.budget"):                       # records written by hotfix 1
            s.rep["checks"][n]["package"] = it.LEAN_PASSED
            s.rep["checks"][n].pop("context")
        with mock.patch.object(it, "LEAN_CODE", {"lean": it.code_tag("lean.soundness")}):
            self.assertEqual(s.missing(["lean.soundness", "gpu.budget"]), ["gpu.budget"])
        with mock.patch.object(it, "LEAN_CODE", {"lean": "other"}):                # verifier or agent changed since then
            self.assertEqual(s.missing(["lean.soundness"]), ["lean.soundness"])


if __name__ == "__main__":
    unittest.main()
