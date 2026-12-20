"""REPLAN: genuine decomposition. A sketch is turned into separately provable lemma theorems by Lean itself.

sketch -> gaps (`have .. := by sorry`) -> `extract_goal` gives each gap as a stand-alone theorem -> the skeleton must
compile when every gap is closed by *applying* its lemma (lemmas still `sorry`) -> lemmas are proved one by one ->
the assembled file, with all lemma proofs, must pass the full T1+T2 verification of the original theorem.
Shared unchanged by M1 (REPLAN) and B3 (breakdown)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..lean.verify import Goal, Parts, Rejected, _forbidden, extract_block, split_code, strip_comments

MAX_GAPS = 6          # at most 5 claims plus one closing gap
_PP = ("", "set_option pp.numericTypes true in ",
       "set_option pp.numericTypes true in set_option pp.funBinderTypes true in set_option pp.piBinderTypes true in ")


class SketchError(ValueError):
    pass


@dataclass
class Target:
    goal: Goal
    closer: str
    status: str = "open"                 # open | proven | failed
    parts: Parts | None = None
    attempts: int = 0


@dataclass
class Decomposition:
    uid: str
    aux: str
    skeleton: str                        # tactic body with closers instead of gaps
    targets: list[Target] = field(default_factory=list)
    rounds: int = 0

    @property
    def open_targets(self) -> list[Target]:
        return [t for t in self.targets if t.status == "open"]

    @property
    def proven_fraction(self) -> float:
        return sum(t.status == "proven" for t in self.targets) / max(1, len(self.targets))

    def assembled(self) -> Parts:
        """All lemma proofs followed by the skeleton."""
        if self.open_targets or any(t.parts is None for t in self.targets):
            raise SketchError("not all lemmas are proven")
        blocks = [self.aux] if self.aux.strip() else []
        for t in self.targets:
            if t.parts.aux.strip():
                blocks.append(t.parts.aux)
            blocks.append(f"{t.goal.core} := by\n{t.parts.body}")
        return Parts(aux="\n\n".join(blocks), body=self.skeleton)


# ------------------------------------------------------------------ sketch text
def _items(body: str) -> tuple[list[str], int]:
    """Split a tactic block into top-level steps by indentation."""
    lines = [ln for ln in strip_comments(body)[0].split("\n") if ln.strip()]
    if not lines:
        return [], 0
    base = min(len(ln) - len(ln.lstrip()) for ln in lines)
    items: list[str] = []
    for ln in lines:
        if len(ln) - len(ln.lstrip()) == base and not ln.lstrip().startswith(("|", "<;>", "·", ")", "]", "}", "⟩")) or not items:
            items.append(ln)
        else:
            items[-1] += "\n" + ln
    return items, base


_HAVE = re.compile(r"^\s*have\b")


def _open_have(item: str) -> str:
    """`have h : P := <proof>` -> `have h : P := by sorry`; unchanged without an explicit statement."""
    if not _HAVE.match(item):
        return item
    depth = 0
    for i, c in enumerate(item):
        depth += (c in "([{⟨") - (c in ")]}⟩")
        if depth == 0 and item.startswith(":=", i):
            return item[:i].rstrip() + " := by sorry" if ":" in item[:i] else item
    return item


def sketch_candidates(body: str) -> list[str]:
    """(1) the sketch as written; (2) the same with every top-level `have` proof opened; (3) also the closing steps.

    The prover often writes full `have` proofs although a skeleton was requested. Opening them keeps the model's own
    decomposition and turns each claim into a lemma to be proved separately."""
    body = re.sub(r":=\s*sorry\b", ":= by sorry", body)
    items, base = _items(body)
    opened = [_open_have(x) for x in items]
    out = [body] if re.search(r"\bsorry\b", strip_comments(body)[1]) else []
    last = max((i for i, x in enumerate(opened) if re.search(r"\bsorry\b", x)), default=-1)
    if last >= 0:
        out.append("\n".join(opened))
        if last + 1 < len(opened):
            out.append("\n".join(opened[:last + 1] + [" " * base + "sorry"]))
    return list(dict.fromkeys(out))


def _replace_at(code: str, gaps: list[dict], repl: list[str]) -> str:
    lines = code.split("\n")
    for g, r in sorted(zip(gaps, repl), key=lambda x: (x[0]["pos"]["line"], x[0]["pos"]["column"]), reverse=True):
        ln, c = g["pos"]["line"] - 1, g["pos"]["column"]
        if lines[ln][c:c + 5] != "sorry":
            raise SketchError("gap position does not point to `sorry`")
        lines[ln] = lines[ln][:c] + r + lines[ln][c + 5:]
    return "\n".join(lines)


def _target_of(goal_text: str) -> str:
    return " ".join(goal_text.split("⊢")[-1].split())


def explicit_binders(sig: str) -> list[str] | None:
    """Names of the explicit binders of `(a b : T) {c : U} (h : P) : goal`; None if the text is not of this form."""
    names, i = [], 0
    while True:
        while i < len(sig) and sig[i].isspace():
            i += 1
        if i >= len(sig) or sig[i] not in "([{⦃":
            return names if i < len(sig) and sig[i] == ":" else None
        start, depth = i, 0
        while i < len(sig):
            depth += (sig[i] in "([{⟨⦃") - (sig[i] in ")]}⟩⦄")
            i += 1
            if depth == 0:
                break
        if sig[start] == "(":
            names += sig[start + 1:i - 1].split(":")[0].split()


# ------------------------------------------------------------------ Lean side
def build(goal: Goal, text: str, verifier, uid: str, closing_claim: bool = False) -> Decomposition:
    """Validate a sketch and extract its lemmas. Raises SketchError with the reason.

    `closing_claim`: a last gap that states the goal again after other claims is the closing step "claims -> goal", exactly
    like a bare closing `sorry`; it becomes a lemma that assumes the claims. Without other claims it stays circular."""
    block = extract_block(text, goal.name)
    if block is None:
        raise SketchError("no_code_block")
    try:
        parts = split_code(goal, _hide_sorry(block))
    except Rejected as exc:
        raise SketchError(f"rejected:{exc.reason[:80]}") from exc
    parts = Parts(_show_sorry(parts.aux), _show_sorry(parts.body), parts.statement_rewritten)
    if "sorry" in strip_comments(parts.aux)[1]:
        raise SketchError("gap_in_auxiliary_lemma")
    bad = _forbidden(parts.body, allow_sorry=True)
    if bad:
        raise SketchError(f"forbidden:{bad}")
    main, _, _ = verifier.t1(goal, "", "  sorry", allow_sorry=True)
    main_goal = _target_of(main.sorries[0]["goal"]) if main.sorries else None
    reason = "no_intermediate_claims"
    for body in sketch_candidates(parts.body):
        resp, code, _ = verifier.t1(goal, parts.aux, body, allow_sorry=True)
        if resp.timeout or resp.failure:
            reason = "sketch_timeout"
            continue
        if resp.errors:
            reason = "sketch_does_not_elaborate"
            continue
        gaps = list({(s["pos"]["line"], s["pos"]["column"]): s for s in resp.sorries if s.get("pos")}.values())
        if not gaps:
            continue
        if len(gaps) > MAX_GAPS:
            reason = "too_many_gaps"
            continue
        claims = [g for g in gaps if _is_claim(code, g["pos"])]
        if not claims:
            continue
        same = [g for g in claims if _target_of(g["goal"]) == main_goal]
        last = max(gaps, key=lambda g: (g["pos"]["line"], g["pos"]["column"]))
        if same and not (closing_claim and len(same) == 1 and same[0] is last and len(claims) > 1):
            reason = "circular_claim"
            continue
        try:
            return _extract(goal, parts.aux, body, code, gaps, verifier, uid)
        except SketchError as exc:
            reason = str(exc)
    raise SketchError(reason)


def _is_claim(code: str, pos: dict) -> bool:
    """True if the gap at `pos` is the whole proof of a `have` statement."""
    lines = code.split("\n")[:pos["line"]]
    lines[-1] = lines[-1][:pos["column"]]
    before = "\n".join(lines)
    k = [m.start() for m in re.finditer(r"(?<![\w.'])have(?![\w'])", before)]
    return bool(k) and re.search(r":=\s*by\s*$", before[k[-1]:]) is not None


def _hide_sorry(s: str) -> str:
    return re.sub(r"(?<![\w.'])sorry(?![\w'])", "atp_gap_marker", s)


def _show_sorry(s: str) -> str:
    return s.replace("atp_gap_marker", "sorry")


def _extract(goal: Goal, aux: str, body: str, code: str, gaps: list[dict], verifier, uid: str) -> Decomposition:
    names = [f"atp_lemma_{uid}_{i + 1}" for i in range(len(gaps))]
    prefix = len(code) - len(code.split(goal.core.strip(), 1)[1])          # end of the statement inside `code`
    reason = "extraction_failed"
    for pp in _PP:
        probe = _replace_at(code, gaps, [f"({pp}extract_goal * using {n}; sorry)" for n in names])
        resp = verifier.pool.check(probe, verifier.t1_timeout, goal.header)
        found = {}
        for m in resp.messages:
            mm = re.match(r"theorem\s+(atp_lemma_\w+)(?:\.\{[^}]*\})?\s*(.*):=\s*sorry\s*$", m.data, re.S)
            if mm:
                found[mm.group(1)] = mm.group(2).strip()
        if resp.errors or set(found) != set(names):
            continue
        targets = []
        for n in names:
            sig = found[n]
            ex = explicit_binders(sig)
            alts = ([f"exact {n} {' '.join(ex)}".rstrip()] if ex is not None and not any("✝" in x for x in ex) else []) \
                + [f"(apply {n} <;> assumption)"]
            targets.append(Target(Goal(n, goal.header, f"theorem {n} {sig} := by"),
                                  "(first | " + " | ".join(alts) + ")"))
        new = _replace_at(code, gaps, [t.closer for t in targets])
        skeleton = new[prefix:]
        skeleton = re.sub(r"^\s*:=\s*by[ \t]*\n", "", skeleton, count=1).rstrip()
        lemmas = "\n\n".join(t.goal.core + " := by\n  sorry" for t in targets)
        chk, _, _ = verifier.t1(goal, (aux + "\n\n" if aux.strip() else "") + lemmas, skeleton, allow_sorry=True)
        if chk.errors or chk.timeout or chk.failure:
            reason = "lemmas_do_not_close_the_gaps"
            continue
        if any("sorry" in strip_comments(t.closer)[1] for t in targets) or "sorry" in strip_comments(skeleton)[1]:
            reason = "gap_left_in_skeleton"
            continue
        return Decomposition(uid, aux, skeleton, targets)
    raise SketchError(reason)
