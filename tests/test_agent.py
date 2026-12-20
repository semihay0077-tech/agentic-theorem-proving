"""CPU tests of verifier source checks, decomposition, actions and routers with SIMULATED Lean and model (tests/fakes.py).
Real Lean and GPU checks run in notebook 02."""
import unittest

from tests.fakes import BAD, G, OK, SKETCH, FakePool, cfg, episode, kind, lemma_answer, verifier
from tests.helpers import HEADER

from atp.agent import decompose as D
from atp.agent import policies as P
from atp.agent.prompts import error_text, repair_prompt, sketch_prompt
from atp.agent.state import ACTIONS, Budget, BudgetExceeded
from atp.experiment import calibrate as C
from atp.lean.messages import LeanMessage, LeanResponse
from atp.lean.pool import HeaderRepl, header_opens
from atp.lean.verify import (REF_NAME, Goal, Parts, Rejected, Verifier, extract_block, parse_axioms, split_code, strip_comments,
                             t2_code)


class TestVerifier(unittest.TestCase):
    def check(self, code):
        return verifier().check_output(G, f"plan\n```lean4\n{code}\n```")[1]

    def proof(self, body, pre=""):
        return f"{HEADER}{pre}theorem demo_thm (x : ℝ) (h₀ : x = 1) : x + 1 = 2 := by\n{body}"

    def test_accepts_valid_and_helper_lemma(self):
        self.assertTrue(self.check(self.proof("  good_tactic")).ok)
        fb = self.check(self.proof("  exact aux x h₀", "lemma aux (x : ℝ) (h : x = 1) : x + 1 = 2 := by\n  good_tactic\n\n"))
        self.assertTrue(fb.ok, fb.reason)

    def test_rejects_unsound_code(self):
        p = self.proof
        cases = {
            "sorry": p("  sorry"), "admit": p("  admit"), "native_decide": p("  native_decide"),
            "axiom": p("  exact bad x", "axiom cheat : False\n\n"), "indented axiom": p("  good_tactic\n  axiom c : False"),
            "helper sorry": p("  exact aux", "lemma aux : 1 = 1 := by\n  sorry\n\n"),
            "helper error": p("  exact aux", "lemma aux : 1 = 1 := by\n  bad_tactic\n\n"),
            "macro": p("  t", 'macro "t" : tactic => `(tactic| skip)\n\n'), "notation": p("  t", 'local notation "ℝ" => ℕ\n\n'),
            "instance": p("  t", "instance : Add ℝ := ⟨fun _ _ => 2⟩\n\n"),
            "option": p("  t", "set_option debug.skipKernelTC true\n\n"), "run_cmd": p("  t", "run_cmd pure ()\n\n"),
            "reference": p(f"  exact {REF_NAME} x h₀"), "wrong theorem": "theorem other : 1 = 1 := by\n  good_tactic",
            "apply?": p("  apply?"), "meta tactic": p("  run_tac do pure ()"), "axiom through tactic": p("  sneaky_axiom"),
            "namespace": p("  t", "namespace A\n\n"), "comment": p("  /- x -/ skip\n  native_decide -- fine"),
        }
        for name, code in cases.items():
            self.assertFalse(self.check(code).ok, name)
        self.assertEqual(self.check(cases["sorry"]).category, "E9")
        self.assertEqual(verifier().check_output(G, "no code")[1].category, "E8")

    def test_statement_is_always_the_benchmark_statement(self):
        weaker = self.proof("  good_tactic").replace("x + 1 = 2", "x = x").replace("(h₀ : x = 1)", "(h₀ : False)")
        parts, _ = verifier().check_output(G, f"```lean4\n{weaker}\n```")
        self.assertTrue(parts.statement_rewritten)
        text = t2_code(G, parts.aux, parts.body)
        self.assertNotIn("(h₀ : False)", text)
        self.assertEqual(text.count("x + 1 = 2 := by"), 2)                       # reference copy and the theorem itself
        self.assertLess(text.index(REF_NAME), text.index("theorem demo_thm"))
        self.assertFalse(self.check(self.proof("  good_tactic", "open Evil\n\n")).ok)   # changed meaning -> type mismatch

    def test_let_in_statement_is_not_the_proof(self):
        g = Goal("t", HEADER, "theorem t (c : ℝ) :\n    let ⟨a, b⟩ := ((⟨3,1⟩) : ℤ × ℤ )\n    c = a + b :=\n  by\n ")
        p = split_code(g, "theorem t (c : ℝ) :\n  let ⟨a, b⟩ := ((⟨3,1⟩) : ℤ × ℤ)\n  c = a + b := by\n  intro_thing\n")
        self.assertFalse(p.statement_rewritten)
        self.assertEqual(p.body.strip(), "intro_thing")
        self.assertTrue(g.core.endswith("c = a + b"))

    def test_bodies(self):
        self.assertEqual(split_code(G, f"{G.core} := by good_tactic").body, "  good_tactic")
        self.assertIn("exact (foo x)", split_code(G, f"{G.core} := foo x").body)
        self.assertNotIn("other", split_code(G, f"{G.core} := by\n  good_tactic\n\ntheorem other : True := by\n  trivial").body)
        with self.assertRaises(Rejected):
            split_code(G, "theorem demo_thm_2 : True := by\n  trivial")

    def test_text_helpers(self):
        self.assertEqual("".join(strip_comments("a /- b /- c -/ d -/ e -- f\ng")[0].split()), "aeg")
        self.assertEqual(extract_block("```lean4\ntheorem demo_thm\n```\n```lean4\nx\n```", "demo_thm"), "theorem demo_thm")
        m = [LeanMessage("info", "'a.b' depends on axioms: [propext,\n Quot.sound]")]
        self.assertEqual(parse_axioms(m, "a.b"), ["propext", "Quot.sound"])
        self.assertEqual(parse_axioms([LeanMessage("info", "'t' does not depend on any axioms")], "t"), [])
        self.assertIsNone(parse_axioms(m, "a"))

    def test_memo_and_final_check_failure(self):
        v = verifier()
        a = v.check_output(G, OK)[1]
        n = v.pool.n
        self.assertTrue(v.check_output(G, OK)[1].ok and a.ok and v.pool.n == n)
        v = Verifier(FakePool(), ".", compile_file=lambda *a: (0, [], "nothing"))
        self.assertFalse(v.check_output(G, OK)[1].ok)                            # silent success of `lean` is not enough

    def test_headers(self):
        self.assertEqual(header_opens(HEADER), "open BigOperators Real Nat Topology Rat")
        with self.assertRaises(ValueError):
            header_opens(HEADER + "axiom x : False\n")

    def test_header_repl_one_environment_per_header(self):
        r, sent, starts = HeaderRepl(".", recycle_after=3), [], []

        class Proc:
            def poll(self):
                return None

        def start():
            r._envs, r._n, r.proc, r.header_env = {}, 0, Proc(), 0
            starts.append(1)

        def send(payload, timeout):
            sent.append(payload)
            return LeanResponse(env=len(sent) + 10)
        r.start, r.send, r.close = start, send, lambda: setattr(r, "proc", None)
        other = HEADER.replace("open BigOperators Real Nat Topology Rat", "open Set")
        for h in (HEADER, other, HEADER):
            r.check("x", 1, h)
        self.assertEqual([p["cmd"] for p in sent].count("open Set"), 1)
        self.assertEqual([p["env"] for p in sent if p["cmd"] == "x"], [11, 13, 11])
        r.check("x", 1, other)
        self.assertEqual(len(starts), 2)                                          # recycled, environments rebuilt


class TestDecomposition(unittest.TestCase):
    def test_build_prove_assemble(self):
        v = verifier()
        d = D.build(G, SKETCH, v, "1")
        self.assertEqual(len(d.targets), 2)                                       # the failing `have` proof became a lemma
        self.assertNotIn("sorry", d.skeleton)
        self.assertIn("exact atp_lemma_1_1 x h₀", d.skeleton)
        with self.assertRaises(D.SketchError):
            d.assembled()
        for t in d.targets:
            t.parts, t.status = Parts("", "  good_tactic"), "proven"
        self.assertTrue(v.check_parts(G, d.assembled()).ok)
        for bad in ("  bad_tactic", "  sorry"):
            d.targets[0].parts = Parts("", bad)
            self.assertFalse(v.check_parts(G, d.assembled()).ok)                  # an unverified lemma never passes

    def test_rejections(self):
        def why(text):
            with self.assertRaises(D.SketchError) as e:
                D.build(G, text, verifier(), "1")
            return str(e.exception)
        self.assertEqual(why("text"), "no_code_block")
        self.assertEqual(why(OK), "no_intermediate_claims")
        self.assertEqual(why(OK.replace("good_tactic", "have h : x + 1 = 2 := by sorry\n  exact h")), "circular_claim")
        self.assertIn("forbidden", why(SKETCH.replace("good_tactic", "native_decide")))
        many = "\n  ".join(f"have k{i} : x = {i} := by sorry" for i in range(8))
        self.assertEqual(why(OK.replace("good_tactic", many + "\n  good_tactic")), "too_many_gaps")

    def test_closing_gap(self):
        d = D.build(G, OK.replace("good_tactic", "have h₁ : x = 1 := by sorry\n  bad_tactic"), verifier(), "2")
        self.assertEqual(len(d.targets), 2)                                       # claim + closing step

    def test_binders(self):
        self.assertEqual(D.explicit_binders("(x y : ℝ) {n : ℕ} [inst : Foo n] (h : (x : ℝ) = y) : x = y"), ["x", "y", "h"])
        self.assertEqual(D.explicit_binders(": 1 = 1"), [])


class TestEpisodes(unittest.TestCase):
    def run_system(self, name, rule, budget=20000, cal=None, **c):
        ep = episode(rule, budget, cfg(**c))
        res = P.run_episode(ep, P.POLICIES[name](ep.cfg, cal or C.PRIOR))
        self.assertLessEqual(ep.s.budget.used, budget)
        self.assertEqual(ep.s.budget.used, sum(r.tokens_out for r in ep.s.history))
        return ep, res

    def test_budget_is_strict(self):
        b = Budget(100)
        b.charge(60, 60)
        for n, g in ((41, 41), (10, 5), (-1, 5)):
            with self.assertRaises(BudgetExceeded):
                b.charge(n, g)
        for name in P.POLICIES:
            for budget in (60, 130, 700, 1111, 3000):
                _, res = self.run_system(name, lambda m, s: BAD if kind(m) != "SKETCH" else SKETCH, budget)
                self.assertFalse(res["solved"])

    def test_first_attempt_success_costs_the_same_for_all(self):
        self.assertEqual(len({self.run_system(n, lambda m, s: OK)[1]["tokens_out"] for n in P.POLICIES}), 1)

    def test_b1_b2(self):
        ep, _ = self.run_system("B1", lambda m, s: BAD, 4000)
        self.assertEqual({r.action for r in ep.s.history}, {"RETRY"})
        seeds = [c.seed for c in ep.gen.backend.calls]
        self.assertEqual(len(seeds), len(set(seeds)))
        ep, _ = self.run_system("B2", lambda m, s: BAD.replace("bad_tactic", f"bad_t{s}"), 6000)
        self.assertEqual([r.action for r in ep.s.history][:7], ["RETRY", "REPAIR", "REPAIR", "RETRY", "REPAIR", "REPAIR", "RETRY"])
        ep, _ = self.run_system("B2", lambda m, s: "no code here", 1000)
        self.assertEqual({r.action for r in ep.s.history}, {"RETRY"})             # nothing to repair

    def test_repair_uses_lean_feedback(self):
        ep, res = self.run_system("B2", lambda m, s: OK if kind(m) == "REPAIR" else BAD)
        self.assertTrue(res["solved"])
        msg = ep.gen.backend.calls[1].messages
        self.assertEqual([r for r, _ in msg], ["user", "assistant", "user"])
        self.assertIn("<error>bad_tactic</error>", msg[2][1])
        self.assertIn("linarith failed", msg[2][1])
        self.assertNotIn("#print axioms", msg[1][1])

    def test_explore_reaches_all_actions(self):
        def rule(m, s):
            k = kind(m)
            return SKETCH if k == "SKETCH" else lemma_answer(m, "bad_tactic") if k == "LEMMA" else BAD
        seen = set()
        for seed in range(12):
            ep = episode(rule, 30000)
            ep.s.seed = seed
            P.run_episode(ep, P.RandomActions(ep.cfg))
            seen |= {r.action for r in ep.s.history}
        self.assertEqual(seen, set(ACTIONS))

    def test_replan_proves_lemmas_and_resumes(self):
        n = {"fail": 2}

        def rule(m, s):
            k = kind(m)
            if k == "LEMMA" and "claim_2" in m[0][1] and n["fail"] > 0:
                n["fail"] -= 1
                return lemma_answer(m, "bad_tactic")
            return lemma_answer(m) if k == "LEMMA" else SKETCH if k == "SKETCH" else BAD
        ep = episode(rule)
        ep.run("RETRY")
        ep.run("RETRY")
        r1 = ep.run("REPLAN")
        self.assertEqual((r1.reason, r1.calls, len(r1.detail["proven"])), ("lemma_unproven", 4, 1))
        r2 = ep.run("REPLAN")
        self.assertTrue(r2.detail["resumed"] and r2.success and r2.calls == 1)
        self.assertIn("theorem atp_lemma_1_1", ep.s.final_code)
        self.assertIn(f"theorem {REF_NAME}", ep.s.final_code)

    def test_retrieve(self):
        ep = episode(lambda m, s: BAD.replace("bad_tactic", "good_x\n  good_y\n  good_z\n  bad_name") if kind(m) == "RETRY"
                     else OK.replace("good_tactic", "good_tactic [Real.lemma_real]"))
        ep.run("RETRY")
        self.assertEqual(ep.s.category, "E2")
        r = ep.run("RETRIEVE")
        self.assertEqual(len(r.detail["retrieved"]), 5)
        self.assertEqual((r.detail["mode"], r.success), ("repair", True))
        self.assertIn("exist in Mathlib", ep.gen.backend.calls[1].messages[2][1])
        ep2 = episode(lambda m, s: BAD)
        ep2.run("RETRY")
        a, b = ep2.run("RETRIEVE").detail["retrieved"], ep2.run("RETRIEVE").detail["retrieved"]
        self.assertTrue(a and b and not set(a) & set(b))                           # only new declarations

    def test_m1_router(self):
        ep = episode(lambda m, s: BAD.replace("bad_tactic", f"bad_t{s}"))
        ep.run("RETRY")
        self.assertEqual(set(P.eligible_actions(ep, ep.cfg)), {"RETRY", "REPAIR", "RETRIEVE"})   # REPLAN needs 2 failures
        ep.run("RETRY")
        self.assertIn("REPLAN", P.eligible_actions(ep, ep.cfg))
        self.assertNotIn("REPAIR", P.eligible_actions(ep, cfg(actions=["RETRY", "RETRIEVE"])))
        cal = dict(C.PRIOR, p_marginal=dict.fromkeys(ACTIONS, 0.1), p_table={"REPLAN|E6": 0.3},
                   mean_tokens={"RETRY": 1000, "REPAIR": 1000, "RETRIEVE": 1000, "REPLAN": 9000})

        def pick(p):
            s = p.scores(ep, list(ACTIONS))
            return max(s, key=lambda a: s[a]["score"])
        self.assertEqual(pick(P.MultiActionRouter(cfg(cost_aware=False), cal)), "REPLAN")        # highest gain
        self.assertNotEqual(pick(P.MultiActionRouter(cfg(), cal)), "REPLAN")                     # not worth its cost
        self.assertEqual(P.MultiActionRouter(cfg(use_error_features=False), cal).gain("REPLAN", ep.s), 0.1)
        ep, _ = self.run_system("M1", lambda m, s: "nothing", 2000)
        self.assertNotIn("REPAIR", {r.action for r in ep.s.history})
        self.assertIn("router", ep.s.history[-1].detail)

    def test_b3_router(self):
        def rule(m, s):
            k = kind(m)
            return lemma_answer(m) if k == "LEMMA" else SKETCH if k == "SKETCH" else BAD
        always = dict(C.PRIOR, b3_model={"type": "constant", "value": 1.0}, b3_lambda=0.0)
        ep, _ = self.run_system("B3", rule, 3000, always)
        self.assertEqual({r.action for r in ep.s.history}, {"RETRY"})              # lambda 0: identical to B1
        never = dict(C.PRIOR, b3_model={"type": "constant", "value": 0.0}, b3_lambda=1e-3)
        ep, res = self.run_system("B3", rule, 20000, never)
        self.assertEqual([r.action for r in ep.s.history], ["RETRY", "RETRY", "SKETCH", "LEMMA", "LEMMA", "ASSEMBLE"])
        self.assertTrue(res["solved"])
        ep, res = self.run_system("B3", lambda m, s: lemma_answer(m, "bad_tactic") if kind(m) == "LEMMA" else rule(m, s), 9000, never)
        self.assertEqual(sum(r.action == "SKETCH" for r in ep.s.history), 4)       # bounded breakdowns ...
        self.assertEqual(res["stop"], "budget")                                    # ... and the whole budget is usable

    def test_timeout_and_truncation(self):
        ep, _ = self.run_system("B1", lambda m, s: BAD.replace("bad_tactic", "slow_tactic"), 700)
        self.assertEqual(ep.s.history[0].category_after, "E7")
        self.assertIn("timeout", repair_prompt(G, ep.s.failed[0].feedback)[-1][1])
        ep, _ = self.run_system("B1", lambda m, s: "x" * 5000, 700)
        self.assertEqual((ep.s.history[0].category_after, ep.s.history[0].truncated_calls), ("E8", 1))

    def test_prompts(self):
        self.assertIn("between 2 and 5 intermediate claims", sketch_prompt(G, "syntax error x1")[0][1])
        t = error_text("a\nb\nccc\nd", [{"pos": {"line": 3, "column": 1}, "endPos": {"line": 3, "column": 2}, "data": "E"}] * 10)
        self.assertIn("c<error>c</error>c", t)
        self.assertIn("Omitted 2 more", t)
        error_text("a", [{"pos": {"line": 99, "column": 7}, "endPos": None, "data": "E"}])     # out of range is tolerated


if __name__ == "__main__":
    unittest.main()
