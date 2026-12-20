"""Strict proof verification.

A proof is accepted only if all of the following hold:
  1. the model's code passes the source checks (no sorry/admit, axioms, native_decide, macros, meta commands, ...);
  2. the benchmark statement is inserted VERBATIM; the model's own copy of the statement is discarded;
  3. T1: the file elaborates in a persistent REPL without errors or `sorry`, axioms within the whitelist;
  4. T2: a fresh `lean` process compiles the complete file (authorised header included) with exit code 0, and the
     type of the proved theorem equals the type of a reference copy that was elaborated directly under the authorised
     header, before any model code. This catches definitions, notation or `open` lines that change the meaning;
  5. `#print axioms` in T2 lists only propext, Classical.choice, Quot.sound.
Helper lemmas are part of the same file, so an error or gap in any of them rejects the proof.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from .messages import SORRY_WARNING, LeanMessage, LeanResponse, categorize_error
from .toolchain import ELAN_BIN, _env

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
REF_NAME = "atp_reference_statement"


@dataclass(frozen=True)
class Goal:
    """A theorem to prove: a benchmark problem or an extracted lemma."""
    name: str
    header: str
    statement: str               # ends with `:= by` (whitespace may vary)

    @property
    def core(self) -> str:
        """Statement without the trailing `:= by`."""
        return re.sub(r":=\s*by\s*$", "", self.statement.rstrip()).rstrip()


@dataclass
class Parts:
    """Model code split into auxiliary declarations and the tactic body of the target theorem."""
    aux: str
    body: str
    statement_rewritten: bool = False   # the model's copy of the statement differed from the benchmark


@dataclass
class Feedback:
    ok: bool
    category: str | None = None         # E1..E10 (Stage 1 taxonomy); None when ok
    reason: str = ""
    code: str = ""                       # text the error positions refer to
    errors: list[dict] = field(default_factory=list)
    n_errors: int = 0
    goals: list[str] = field(default_factory=list)
    rho: float = 0.0                     # fraction of lines before the first error
    timeout: bool = False
    t1_seconds: float = 0.0
    t2_seconds: float = 0.0
    axioms: list[str] | None = None
    statement_rewritten: bool = False
    infra: bool = False                  # verifier trouble, not evidence about the proof

    def to_dict(self) -> dict:
        return asdict(self)


class Rejected(ValueError):
    def __init__(self, category: str, reason: str):
        super().__init__(reason)
        self.category, self.reason = category, reason


# ------------------------------------------------------------------ source text
def strip_comments(code: str) -> tuple[str, str]:
    """Return (code without comments, same text with string contents blanked). Handles nested block comments."""
    out, mask, i, depth, n = [], [], 0, 0, len(code)
    in_str = False
    while i < n:
        two = code[i:i + 2]
        if depth:
            if two == "/-":
                depth += 1; i += 2
            elif two == "-/":
                depth -= 1; i += 2
            else:
                if code[i] == "\n":
                    out.append("\n"); mask.append("\n")
                i += 1
            continue
        if in_str:
            if code[i] == "\\" and i + 1 < n:
                out.append(two); mask.append("  "); i += 2; continue
            in_str = code[i] != '"'
            out.append(code[i]); mask.append('"' if not in_str else ("\n" if code[i] == "\n" else " ")); i += 1
            continue
        if two == "/-":
            depth, i = 1, i + 2
            out.append(" "); mask.append(" ")
            continue
        if two == "--":
            while i < n and code[i] != "\n":
                i += 1
            continue
        if code[i] == '"' and code[i - 1:i + 2] != "'\"'":
            in_str = True
        out.append(code[i]); mask.append(code[i]); i += 1
    if depth or in_str:
        raise Rejected("E1", "unterminated comment or string")
    return "".join(out), "".join(mask)


_ANYWHERE = re.compile(
    r"(?<![\w.'«])(sorry|admit|sorryAx|native_decide|ofReduceBool|ofReduceNat|reduceBool|reduceNat|trustCompiler|"
    r"run_tac|unsafe|implemented_by|extern|unsafeCast|skipKernelTC|lcProof|lcUnreachable|"
    r"apply\?|exact\?|rw\?|hint|Lean\.\w+|Elab\.\w+|IO\.\w+|"
    + REF_NAME + r")(?![\w'])|(?<!\w)debug\.|\+native|«")
_LINE_CMD = re.compile(
    r"^[ \t]*(?:(?:local|scoped|private|protected|noncomputable|partial|@\[[^\]]*\])[ \t]+)*"
    r"(axiom|constant|opaque|macro|macro_rules|syntax|notation|notation3|infix|infixl|infixr|prefix|postfix|elab|"
    r"elab_rules|declare_syntax_cat|run_cmd|run_elab|run_meta|initialize|builtin_initialize|instance|attribute|"
    r"deriving|inductive|structure|class|mutual|import|export|namespace|universe|variable|simproc|add_decl_doc|"
    r"register_\w+)\b", re.M)
_COL0 = re.compile(
    r"^(?:(?:private|protected|noncomputable|partial|unsafe|local|scoped)[ \t]+|@\[[^\]\n]*\][ \t]*)*"
    r"(theorem|lemma|def|abbrev|example|open|set_option|section|end|import|namespace|variable|universe|axiom|"
    r"instance|attribute|macro|macro_rules|syntax|notation|notation3|infix|infixl|infixr|prefix|postfix|elab|"
    r"elab_rules|run_cmd|run_elab|run_meta|initialize|opaque|constant|structure|inductive|class|mutual|deriving|"
    r"simproc|export|#\w+)(?![\w'])", re.M)
_AUX_OK = {"theorem", "lemma", "def", "abbrev", "open"}
_SAFE_OPTION = re.compile(r"set_option\s+(maxHeartbeats|maxRecDepth|linter\.[\w.]+|autoImplicit|relaxedAutoImplicit|"
                          r"synthInstance\.max\w+)\s+(\d+|true|false)\b")
_BLOCKS = (re.compile(r"```lean4\n(.*?)\n```", re.S), re.compile(r"```lean4\n(.*?)```", re.S),
           re.compile(r"```lean\n(.*?)```", re.S))


def extract_block(text: str, name: str | None = None) -> str | None:
    """Last Lean code block (official pattern order); prefers the last one that contains the theorem name."""
    for rx in _BLOCKS:
        found = rx.findall(text or "")
        if found:
            named = [b for b in found if name and re.search(r"(?<![\w.'])" + re.escape(name) + r"(?![\w'])", b)]
            return (named or found)[-1]
    return None


def _match_statement(text: str, start: int, core: str) -> int | None:
    """Index in `text` after `core`, comparing without whitespace; None if they differ."""
    want, i, j = "".join(core.split()), start, 0
    while j < len(want):
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text) or text[i] != want[j]:
            return None
        i += 1; j += 1
    return i


def _first_proof_start(mask: str, start: int) -> re.Match | None:
    depth, i = 0, start
    rx = re.compile(r":=\s*by(?![\w'])")
    while i < len(mask):
        c = mask[i]
        if c in "([{⟨":
            depth += 1
        elif c in ")]}⟩":
            depth -= 1
        elif depth == 0 and (m := rx.match(mask, i)):
            return m
        i += 1
    return None


def split_code(goal: Goal, code: str) -> Parts:
    """Split model code for `goal`. Raises Rejected when it cannot be used."""
    code, mask = strip_comments(code.replace("\r\n", "\n").replace("\t", "  "))
    m = re.search(r"^(?:[ \t]*@\[[^\]\n]*\]\s*)?[ \t]*(theorem|lemma)\s+(" + re.escape(goal.name) + r")(?![\w'.])", mask, re.M)
    if not m:
        raise Rejected("E8", f"no theorem named {goal.name} in the output")
    core = strip_comments(goal.core)[0]
    core_rest = re.sub(r"^\s*theorem\s+" + re.escape(goal.name), "", core, count=1)
    end = _match_statement(code, m.end(2), core_rest)
    rewritten = end is None
    term = False
    if end is not None and (p := re.compile(r"\s*:=\s*by(?![\w'])").match(mask, end)):
        body_at = p.end()
    elif end is not None and (p := re.compile(r"\s*:=").match(mask, end)):
        body_at, term = p.end(), True
    else:
        rewritten = True
        p = _first_proof_start(mask, m.end(2))
        if not p:
            raise Rejected("E1", "no `:= by` proof found for the theorem")
        body_at = p.end()
    nxt = _COL0.search(mask, body_at)
    stop = nxt.start() if nxt else len(mask)
    body, aux = code[body_at:stop].rstrip(), _clean_aux(code[:m.start()], mask[:m.start()])
    if not body.strip():
        raise Rejected("E8", "empty proof")
    if term:
        body = "\n  exact (" + body.strip() + ")"
    elif not body.startswith("\n") and body.lstrip(" ") and "\n" not in body[:len(body) - len(body.lstrip())]:
        body = "\n  " + body.lstrip()
    bad = _forbidden(body)
    if bad:
        raise Rejected("E9", f"forbidden in the proof: {bad}")
    return Parts(aux=aux, body=body.strip("\n"), statement_rewritten=rewritten)


def _forbidden(text: str, allow_sorry: bool = False) -> str | None:
    mask = strip_comments(text)[1]
    for m in _ANYWHERE.finditer(mask):
        if allow_sorry and m.group(0) == "sorry":
            continue
        return m.group(0).strip()
    if m := _LINE_CMD.search(mask):
        return m.group(1)
    for m in re.finditer(r"set_option\s+\S+(?:\s+\S+)?", mask):
        if not _SAFE_OPTION.match(m.group(0)):
            return m.group(0)
    return None


def _clean_aux(code: str, mask: str) -> str:
    """Keep helper theorems/definitions and `open`; drop the header and harmless # commands; reject everything else."""
    starts = [(m.start(), m.group(1)) for m in _COL0.finditer(mask)]
    if mask[:starts[0][0] if starts else len(mask)].strip():
        raise Rejected("E1", "text outside declarations before the theorem")
    keep = []
    for k, (s, kw) in enumerate(starts):
        seg = code[s:starts[k + 1][0] if k + 1 < len(starts) else len(code)].rstrip()
        if kw == "import" or kw.startswith("#") or kw in ("section", "end"):
            continue                                   # imports are replaced by the authorised header
        if kw == "set_option":
            if not _SAFE_OPTION.match(seg):
                raise Rejected("E9", f"forbidden option: {seg[:80]}")
            if re.search(r"\bin\s*$", seg):
                keep.append(seg)
            continue
        if kw not in _AUX_OK or (bad := _forbidden(seg)):
            raise Rejected("E9", f"forbidden auxiliary command: {kw if kw not in _AUX_OK else bad}")
        if kw == "open" and re.sub(r"\s+", " ", seg) == "open BigOperators Real Nat Topology Rat":
            continue
        keep.append(seg)
    return "\n\n".join(keep)


# ------------------------------------------------------------------ canonical files
def t1_code(goal: Goal, aux: str, body: str, axioms: bool = True) -> str:
    head = aux.strip("\n") + "\n\n" if aux.strip() else ""
    tail = f"\n\n#print axioms {goal.name}\n" if axioms else "\n"
    return f"{head}{goal.core.strip()} := by\n{body}{tail}"


def t2_code(goal: Goal, aux: str, body: str) -> str:
    ref, n = re.subn(r"^(\s*theorem\s+)" + re.escape(goal.name) + r"(?![\w'])", lambda m: m.group(1) + REF_NAME,
                     goal.core, count=1)
    if n != 1:
        raise Rejected("E9", "the benchmark statement does not start with its theorem name")
    check = (f"run_cmd Lean.Elab.Command.liftTermElabM do\n  let a ← Lean.getConstInfo `{goal.name}\n"
             f"  let b ← Lean.getConstInfo `{REF_NAME}\n  let thm := match a with | .thmInfo _ => true | _ => false\n"
             "  let same ← if a.type == b.type then pure true else Lean.Meta.isDefEq a.type b.type\n"
             '  Lean.logInfo m!"[atp-verify] theorem={thm} statement_match={same}"\n')
    return f"{goal.header.rstrip()}\n\n{ref.strip()} := by\n  sorry\n\n{t1_code(goal, aux, body)}\n{check}"


def parse_axioms(messages: list[LeanMessage], name: str) -> list[str] | None:
    for m in messages:
        if re.match(rf"'(?:_root_\.)?{re.escape(name)}' does not depend on any axioms", m.data):
            return []
        mm = re.match(rf"'(?:_root_\.)?{re.escape(name)}' depends on axioms:\s*\[(.*?)\]", m.data, re.S)
        if mm:
            return [a.strip() for a in mm.group(1).split(",") if a.strip()]
    return None


def goals_in(messages: list[LeanMessage], limit: int = 6) -> list[str]:
    out = []
    for m in messages:
        if "⊢" in m.data:
            for g in re.split(r"\n\s*\n", m.data):
                if "⊢" in g:
                    g = re.sub(r"^.*?unsolved goals\s*\n", "", g, flags=re.S).strip()
                    if g not in out:
                        out.append(g)
    return out[:limit]


def feedback_from(resp: LeanResponse, code: str, seconds: float) -> Feedback:
    """Feedback for a T1 response that is not (yet) a success."""
    fb = Feedback(ok=False, code=code, t1_seconds=round(seconds, 3))
    if resp.timeout:
        fb.category, fb.reason, fb.timeout = "E7", "Lean verification timed out", True
        return fb
    if resp.failure:
        fb.category, fb.reason, fb.infra = "E10", resp.failure[:500], True
        return fb
    errs = sorted(resp.errors, key=lambda m: ((m.pos or {}).get("line", 0), (m.pos or {}).get("column", 0)))
    n_print = len(code.rstrip().splitlines())
    if len(errs) > 1 and "#print axioms" in code:       # follow-up error of the appended command, not of the proof
        errs = [m for m in errs if (m.pos or {}).get("line") != n_print] or errs
    fb.n_errors = len(errs)
    fb.errors = [{"pos": m.pos, "endPos": m.end_pos, "data": m.data[:4000]} for m in errs[:16]]
    fb.goals = goals_in(errs)
    if errs:
        fb.category = categorize_error(errs[0].data)[0]
        fb.reason = errs[0].data[:200]
        n_lines = max(1, len(code.rstrip().splitlines()) - 2)
        fb.rho = round(min(1.0, max(0, (errs[0].pos or {}).get("line", 1) - 1) / n_lines), 3)
    return fb


def run_lean_file(text: str, mathlib_dir: Path, timeout: float) -> tuple[int | None, list[LeanMessage], str]:
    """Compile a complete file in a fresh `lean` process. Returns (exit code or None on timeout, messages, raw tail)."""
    with tempfile.TemporaryDirectory(prefix="atp_t2_") as d:
        f = Path(d) / "Candidate.lean"
        f.write_text(text, encoding="utf-8")
        kw = {"start_new_session": True} if os.name == "posix" else {}
        p = subprocess.Popen([str(ELAN_BIN / "lake"), "env", "lean", "--json", str(f)], cwd=str(mathlib_dir),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=_env(), **kw)
        try:
            raw = p.communicate(timeout=timeout)[0].decode("utf-8", "replace")
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                import signal
                os.killpg(p.pid, signal.SIGKILL)
            p.kill()
            p.communicate()
            return None, [], "timeout"
    msgs = []
    for line in raw.splitlines():
        if line.startswith("{"):
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs.append(LeanMessage({"information": "info"}.get(o.get("severity"), o.get("severity", "")),
                                    str(o.get("data", "")).strip(), o.get("pos"), o.get("endPos")))
    return p.returncode, msgs, raw[-1500:]


class Verifier:
    """Thread-safe: T1 in a REPL pool, T2 in fresh processes (at most `t2_parallel` at a time)."""

    def __init__(self, pool, mathlib_dir, t1_timeout: float = 90.0, t2_timeout: float = 400.0, t2_parallel: int = 2,
                 compile_file=run_lean_file):
        self.pool, self.mathlib_dir = pool, Path(mathlib_dir)
        self.t1_timeout, self.t2_timeout = t1_timeout, t2_timeout
        self._t2 = threading.Semaphore(t2_parallel)
        self._memo: dict = {}                      # identical candidates are verified once per session
        self._memo_lock = threading.Lock()
        self._compile = compile_file

    # -------------------------------------------------------------- pieces
    def t1(self, goal: Goal, aux: str, body: str, allow_sorry: bool = False) -> tuple[LeanResponse, str, float]:
        code = t1_code(goal, aux, body, axioms=not allow_sorry)
        t0 = time.monotonic()
        resp = self.pool.check(code, self.t1_timeout, goal.header)
        if resp.failure:                           # worker crashed: one retry in a fresh process
            resp = self.pool.check(code, self.t1_timeout, goal.header)
        return resp, code, time.monotonic() - t0

    def check_parts(self, goal: Goal, parts: Parts, final: bool = True) -> Feedback:
        """T1 and, if `final`, T2. Lemmas of a decomposition use final=False; the assembled proof always uses T2."""
        key = (goal, parts.aux, parts.body, final)
        while True:
            with self._memo_lock:
                hit = self._memo.get(key)
                if hit is None:
                    self._memo[key] = threading.Event()
                    break
            if isinstance(hit, Feedback):
                return replace(hit, statement_rewritten=parts.statement_rewritten)
            hit.wait()
        fb = None
        try:
            fb = self._check_parts(goal, parts, final)
            return fb
        finally:
            with self._memo_lock:
                ev = self._memo.pop(key)
                if fb is not None and not fb.infra and not fb.timeout:
                    self._memo[key] = fb
            ev.set()

    def _check_parts(self, goal: Goal, parts: Parts, final: bool) -> Feedback:
        bad = _forbidden(parts.body) or (_forbidden_aux(parts.aux) if parts.aux else None)
        if bad:
            return Feedback(False, "E9", f"forbidden: {bad}")
        resp, code, sec = self.t1(goal, parts.aux, parts.body)
        fb = feedback_from(resp, code, sec)
        fb.statement_rewritten = parts.statement_rewritten
        if fb.category:
            return fb
        if resp.has_sorry_warning or resp.sorries:
            fb.category, fb.reason = "E9", "declaration uses sorry"
            return fb
        fb.axioms = parse_axioms(resp.messages, goal.name)
        if fb.axioms is None or not set(fb.axioms) <= ALLOWED_AXIOMS:
            fb.category, fb.reason = "E9", f"axioms not allowed or not reported: {fb.axioms}"
            return fb
        fb.rho = 1.0
        if not final:
            fb.ok = True
            return fb
        return self._t2_check(goal, parts, fb)

    def _t2_check(self, goal: Goal, parts: Parts, fb: Feedback) -> Feedback:
        text = t2_code(goal, parts.aux, parts.body)
        with self._t2:
            t0 = time.monotonic()
            rc, msgs, raw = self._compile(text, self.mathlib_dir, self.t2_timeout)
            fb.t2_seconds = round(time.monotonic() - t0, 3)
        problems = []
        if rc is None:
            fb.timeout, fb.category, fb.reason = True, "E7", "final compilation timed out"
            return fb
        if rc != 0:
            problems.append(f"exit code {rc}")
        errs = [m for m in msgs if m.severity == "error"]
        if errs:
            problems.append("error: " + errs[0].data[:200])
        ref_line = text[:text.index(REF_NAME)].count("\n") + 1
        n_ref = len(goal.core.strip().splitlines()) + 1
        sorries = [m for m in msgs if SORRY_WARNING in m.data]
        if len(sorries) != 1 or not ref_line <= (sorries[0].pos or {}).get("line", 0) <= ref_line + n_ref:
            problems.append(f"{len(sorries)} sorry warnings; exactly one (reference statement) is expected")
        ax = parse_axioms(msgs, goal.name)
        if ax is None or not set(ax) <= ALLOWED_AXIOMS:
            problems.append(f"axioms not allowed or not reported: {ax}")
        if not any(m.data == "[atp-verify] theorem=true statement_match=true" for m in msgs):
            problems.append("the proved statement could not be matched with the benchmark statement")
        if problems:
            if not msgs and rc != 0:
                fb.infra = True
            fb.category, fb.reason = "E9", "final check failed: " + "; ".join(problems) + (f" | {raw[-300:]}" if not msgs else "")
            return fb
        fb.ok, fb.axioms, fb.category, fb.reason = True, ax, None, "verified"
        return fb

    # -------------------------------------------------------------- model output
    def check_output(self, goal: Goal, text: str, final: bool = True) -> tuple[Parts | None, Feedback]:
        block = extract_block(text, goal.name)
        if block is None:
            return None, Feedback(False, "E8", "no complete Lean code block in the output")
        try:
            parts = split_code(goal, block)
        except Rejected as exc:
            return None, Feedback(False, exc.category, exc.reason)
        return parts, self.check_parts(goal, parts, final)


def _forbidden_aux(aux: str) -> str | None:
    try:
        code, mask = strip_comments(aux)
        _clean_aux(code, mask)
    except Rejected as exc:
        return exc.reason
    return None
