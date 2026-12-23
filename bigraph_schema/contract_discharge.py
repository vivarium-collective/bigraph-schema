"""Discharge engine (design-by-contract Layer 1a).

Decides, over the frozen ``contract_expr`` trees, whether a producer's ``ensures``
entails a consumer's ``requires`` — the wire obligation ``p.ensures|_s ⟹ c.requires|_s``
— without a general SMT solver. Each contract condition in this DSL is a single
comparison (optionally wrapped in a reducer), so an atom normalizes to
``(reducer, path, op, bound)`` and entailment is **interval subset** on the same
``(reducer, path)``, or structural identity, or a registered lemma.

**Sound, not complete:** a false "discharged" is a bug; an atom the engine cannot
show is reported *undischarged* (left for a human or for runtime), never assumed.

Callers restrict both sides to the shared store first (rewrite ``outputs.<p>`` and
``inputs.<c>`` to the same path), so here two atoms refer to the same variable iff
their ``(reducer, path)`` keys are equal. Walking a composite's wiring to produce
those restricted pairs + the three outcomes (composite-precondition / composition-
error / unfed-input) is Layer 1b, elsewhere.

A **conservation** law such as ``outputs.a + outputs.b == 0`` relates several ports,
so it cannot be a single-comparison :class:`Atom`. A :class:`LinearAtom` holds the
affine combination ``Σ cᵢ·reducer(pathᵢ) OP bound`` instead, normalized so equivalent
spellings share one key; entailment is then the same interval-subset test, on the
normalized linear expression. This is still sound-not-complete — only entailments the
linear fragment can prove discharge; a conservation obligation it cannot show stays
undischarged, for runtime.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from bigraph_schema.contract_expr import parse as _parse, Expr, ExprError

#: Reducers that wrap the path on the *value* side of a comparison (``sum(x) <= 10``).
_VALUE_REDUCERS = frozenset({'sum', 'min', 'max', 'abs'})
#: Reducers that wrap the whole comparison (``all(x >= 0)`` / ``any(...)``).
_QUANTIFIERS = frozenset({'all', 'any'})

_FLIP = {'<': '>', '<=': '>=', '>': '<', '>=': '<=', '==': '==', '!=': '!='}


@dataclass(frozen=True)
class Atom:
    """A normalized single-comparison constraint ``reducer(path) OP bound``
    (``reducer`` ``None`` for a bare path; ``all``/``any`` for a quantified
    comparison). Only produced for a comparison of a path to a numeric literal."""
    reducer: str | None
    path: tuple
    op: str
    bound: float

    @property
    def key(self):
        """The variable an atom constrains — two atoms compare iff keys are equal."""
        return (self.reducer, self.path)


@dataclass(frozen=True)
class LinearAtom:
    """A normalized affine constraint ``Σ cᵢ·reducer(pathᵢ) OP bound`` over one or
    more ``(reducer, path)`` terms — what a conservation law such as
    ``outputs.a + outputs.b == 0`` becomes once it is restricted to its stores.

    ``combo`` is the term vector normalized so its leading coefficient is ``+1`` (and,
    for that, the comparison is flipped when the leading coefficient was negative), so
    equivalent spellings — reordered terms, a shared scalar factor, an overall sign on
    an equality — share one ``combo``. Two linear atoms constrain the same expression
    iff their ``combo`` is equal, and then entailment is interval subset on ``bound``,
    exactly as for a single :class:`Atom`. A single-term linear atom (one that the
    plain :class:`Atom` path already covers) is produced but not used by the linear
    route, which is gated to ``len(combo) >= 2``."""
    combo: tuple           # ((key, coeff), ...) sorted, leading coeff 1.0
    op: str
    bound: float

    @property
    def key(self):
        """The (normalized) linear expression — two atoms compare iff keys are equal."""
        return self.combo


@dataclass(frozen=True)
class Interval:
    lo: float
    lo_closed: bool
    hi: float
    hi_closed: bool


def _as_expr(expr):
    if isinstance(expr, Expr):
        return expr
    try:
        return _parse(expr)
    except (ExprError, TypeError):
        return None


def _literal_value(node):
    """The numeric value of a literal node, including a negated literal
    (``-5`` parses as ``neg(lit 5)``); ``None`` for a non-literal or a bool."""
    if node.kind == 'lit' and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if node.kind == 'neg' and node.args:
        inner = _literal_value(node.args[0])
        return None if inner is None else -inner
    return None


def _value_side(node):
    """Return ``(reducer, path)`` for a value-side node, or ``None`` if it is not a
    bare path or a ``sum/min/max/abs`` of one."""
    if node.kind == 'name':
        return (None, node.value)
    if node.kind == 'call' and node.op in _VALUE_REDUCERS:
        inner = node.args[0] if node.args else None
        if inner is not None and inner.kind == 'name':
            return (node.op, inner.value)
    return None


def _atom_from_cmp(node, *, reducer_override=None):
    """Build an :class:`Atom` from a ``cmp`` Expr whose one side is a numeric
    literal and the other a (reduced) path. ``!=`` and literal-less comparisons
    return ``None``."""
    if node.kind != 'cmp':
        return None
    op = node.op
    if op == '!=':
        return None
    left, right = node.args
    # Identify the literal side (incl. a negated literal); normalize path to the left.
    right_val, left_val = _literal_value(right), _literal_value(left)
    if right_val is not None:
        value_node, bound = left, right_val
    elif left_val is not None:
        value_node, bound, op = right, left_val, _FLIP[op]
    else:
        return None
    vs = _value_side(value_node)
    if vs is None:
        return None
    reducer, path = vs
    if reducer_override is not None:
        if reducer is not None:   # e.g. all(sum(x) >= 0) — out of the sound fragment
            return None
        reducer = reducer_override
    return Atom(reducer=reducer, path=path, op=op, bound=bound)


def as_atom(expr):
    """Normalize ``expr`` (a string or an :class:`Expr`) to an :class:`Atom`, or
    ``None`` when it is not a single comparison of a (reduced) path to a numeric
    literal. Never raises."""
    node = _as_expr(expr)
    if node is None:
        return None
    if node.kind == 'call' and node.op in _QUANTIFIERS:
        inner = node.args[0] if node.args else None
        if inner is None or inner.kind != 'cmp':
            return None
        return _atom_from_cmp(inner, reducer_override=node.op)
    return _atom_from_cmp(node)


#: Sentinel key for the constant term in an affine expansion.
_CONST = object()


def _affine_add(a, b):
    """Sum two affine ``{key: coeff}`` maps."""
    out = dict(a)
    for key, coeff in b.items():
        out[key] = out.get(key, 0.0) + coeff
    return out


def _affine_scale(a, b):
    """Multiply two affine maps when one side is a pure constant; ``None`` for a
    path×path product (nonlinear)."""
    if set(a) == {_CONST}:
        scalar, other = a[_CONST], b
    elif set(b) == {_CONST}:
        scalar, other = b[_CONST], a
    else:
        return None
    return {key: coeff * scalar for key, coeff in other.items()}


def _affine(node):
    """Expand a value-side node to an affine map ``{key: coeff}`` (``_CONST`` keys the
    constant term), or ``None`` when it is not affine over (reduced) paths and numeric
    literals. Keys are ``(reducer, path)`` as in :class:`Atom`. A bare ``tol`` (a free
    per-condition symbol), a quantifier, a path×path product, or a path in a
    denominator all make it non-affine, so the linear route never treats them as
    variables."""
    kind = node.kind
    if kind == 'lit':
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            return None
        return {_CONST: float(node.value)}
    if kind == 'name':
        if node.value == ('tol',):
            return None
        return {(None, node.value): 1.0}
    if kind == 'neg':
        inner = _affine(node.args[0]) if node.args else None
        return None if inner is None else {key: -coeff for key, coeff in inner.items()}
    if kind == 'call' and node.op in _VALUE_REDUCERS:
        inner = node.args[0] if node.args else None
        if inner is not None and inner.kind == 'name' and inner.value != ('tol',):
            return {(node.op, inner.value): 1.0}
        return None
    if kind == 'bin':
        left, right = _affine(node.args[0]), _affine(node.args[1])
        if left is None or right is None:
            return None
        if node.op == '+':
            return _affine_add(left, right)
        if node.op == '-':
            return _affine_add(left, {key: -coeff for key, coeff in right.items()})
        if node.op == '*':
            return _affine_scale(left, right)
        if node.op == '/':
            if set(right) == {_CONST} and right[_CONST] != 0.0:
                return {key: coeff / right[_CONST] for key, coeff in left.items()}
            return None
    return None


def _term_sort_key(key):
    """Order ``(reducer, path)`` keys with ``None`` reducers first, deterministically."""
    reducer, path = key
    return (reducer or '', path)


def as_linear_atom(expr):
    """Normalize ``expr`` to a :class:`LinearAtom`, or ``None`` when it is not an
    affine comparison of (reduced) paths to a numeric bound (``!=`` and
    constant-only comparisons included). Both sides are expanded affinely and moved
    to the left, then the term vector is divided through by its leading coefficient so
    the normal form is sign- and scale-canonical. Never raises."""
    node = _as_expr(expr)
    if node is None or node.kind != 'cmp' or node.op == '!=':
        return None
    left, right = (_affine(arg) for arg in node.args)
    if left is None or right is None:
        return None
    combined = _affine_add(left, {key: -coeff for key, coeff in right.items()})
    const = combined.pop(_CONST, 0.0)
    terms = {key: coeff for key, coeff in combined.items() if coeff != 0.0}
    if not terms:
        return None
    op, bound = node.op, -const        # Σ coeff·key OP -const
    keys = sorted(terms, key=_term_sort_key)
    lead = terms[keys[0]]
    combo = tuple((key, terms[key] / lead) for key in keys)
    bound = bound / lead
    if lead < 0:                       # dividing a comparison by a negative flips it
        op = _FLIP[op]
    return LinearAtom(combo=combo, op=op, bound=bound)


def interval_of(atom):
    """The :class:`Interval` an atom's comparison constrains its path to."""
    b = atom.bound
    if atom.op == '>=':
        return Interval(b, True, math.inf, False)
    if atom.op == '>':
        return Interval(b, False, math.inf, False)
    if atom.op == '<=':
        return Interval(-math.inf, False, b, True)
    if atom.op == '<':
        return Interval(-math.inf, False, b, False)
    if atom.op == '==':
        return Interval(b, True, b, True)
    raise ValueError(f'no interval for op {atom.op!r}')  # pragma: no cover — != filtered upstream


def interval_subset(a, b):
    """True iff interval ``a`` ⊆ interval ``b`` (so a constraint ``a`` entails ``b``)."""
    lower_ok = a.lo > b.lo or (a.lo == b.lo and (b.lo_closed or not a.lo_closed))
    upper_ok = a.hi < b.hi or (a.hi == b.hi and (b.hi_closed or not a.hi_closed))
    return lower_ok and upper_ok


def interval_intersect(a, b):
    """The intersection ``a ∩ b`` — the strongest interval both constrain to
    (used to combine one writer's several atoms on the same key)."""
    if a.lo > b.lo:
        lo, lo_closed = a.lo, a.lo_closed
    elif b.lo > a.lo:
        lo, lo_closed = b.lo, b.lo_closed
    else:
        lo, lo_closed = a.lo, (a.lo_closed and b.lo_closed)
    if a.hi < b.hi:
        hi, hi_closed = a.hi, a.hi_closed
    elif b.hi < a.hi:
        hi, hi_closed = b.hi, b.hi_closed
    else:
        hi, hi_closed = a.hi, (a.hi_closed and b.hi_closed)
    return Interval(lo, lo_closed, hi, hi_closed)


def interval_hull(a, b):
    """The smallest interval containing both ``a`` and ``b`` (their union hull) —
    the weakest interval both constraints satisfy."""
    if a.lo < b.lo:
        lo, lo_closed = a.lo, a.lo_closed
    elif b.lo < a.lo:
        lo, lo_closed = b.lo, b.lo_closed
    else:
        lo, lo_closed = a.lo, (a.lo_closed or b.lo_closed)
    if a.hi > b.hi:
        hi, hi_closed = a.hi, a.hi_closed
    elif b.hi > a.hi:
        hi, hi_closed = b.hi, b.hi_closed
    else:
        hi, hi_closed = a.hi, (a.hi_closed or b.hi_closed)
    return Interval(lo, lo_closed, hi, hi_closed)


def _interval_to_exprs(key, iv):
    """Render an interval back to ≤2 atom expression strings on ``key`` — a point
    interval as ``==``, otherwise a lower and/or upper bound; the whole real line
    as ``[]`` (no constraint)."""
    reducer, path = key
    dotted = '.'.join(path)

    def render(op, bound):
        if reducer is None:
            return f"{dotted} {op} {bound}"
        if reducer in _QUANTIFIERS:
            return f"{reducer}({dotted} {op} {bound})"
        return f"{reducer}({dotted}) {op} {bound}"

    if iv.lo == iv.hi and iv.lo_closed and iv.hi_closed:
        return [render('==', iv.lo)]
    out = []
    if iv.lo > -math.inf:
        out.append(render('>=' if iv.lo_closed else '>', iv.lo))
    if iv.hi < math.inf:
        out.append(render('<=' if iv.hi_closed else '<', iv.hi))
    return out


def meet(writer_expr_lists):
    """The weakest guarantee that **every** writer satisfies — the derived ensures
    when several edges write one store. Per atom key present in *every* writer, hull
    each writer's interval (its own atoms on that key intersected first); a key absent
    from any writer is dropped, and a non-atom guarantee is kept only when it (tol-free)
    appears in every writer. Sound under-claim: never asserts a guarantee some writer
    does not make."""
    if not writer_expr_lists:
        return []
    per_writer_keys = []
    per_writer_nonatoms = []
    for exprs in writer_expr_lists:
        keyed: dict = {}
        nonatoms = set()
        for expr in exprs:
            atom = as_atom(expr)
            if atom is None:
                node = _as_expr(expr)
                if node is not None and not _mentions_tol(node):
                    nonatoms.add(expr)
                continue
            iv = interval_of(atom)
            keyed[atom.key] = interval_intersect(keyed[atom.key], iv) if atom.key in keyed else iv
        per_writer_keys.append(keyed)
        per_writer_nonatoms.append(nonatoms)

    common_keys = set(per_writer_keys[0])
    for keyed in per_writer_keys[1:]:
        common_keys &= set(keyed)
    out = []
    for key in common_keys:
        hull = per_writer_keys[0][key]
        for keyed in per_writer_keys[1:]:
            hull = interval_hull(hull, keyed[key])
        out.extend(_interval_to_exprs(key, hull))

    common_nonatoms = set(per_writer_nonatoms[0])
    for nonatoms in per_writer_nonatoms[1:]:
        common_nonatoms &= nonatoms
    out.extend(common_nonatoms)
    return sorted(out)


#: Registered lemmas: ``fn(producer_exprs: list[str], consumer_expr: str) -> bool``.
#: A lemma asserts a domain fact the interval fragment can't see (e.g. "a conserved
#: total is bounded"); it must be SOUND — a wrong lemma makes the audit lie.
_LEMMAS: list = []


def register_lemma(fn):
    """Register a sound discharge lemma consulted when interval reasoning cannot
    show an obligation. Returns ``fn`` (usable as a decorator)."""
    _LEMMAS.append(fn)
    return fn


def _mentions_tol(node):
    """True if the Expr references the bare ``tol`` symbol — a per-condition free
    variable (each condition supplies its own numeric ``tol``), so two conditions
    that both mention it are not necessarily the same constraint."""
    if node is None:
        return False
    if node.kind == 'name' and node.value == ('tol',):
        return True
    return any(_mentions_tol(arg) for arg in node.args)


def _implied_atoms(atom):
    """The atoms a producer ``atom`` SOUNDLY implies on a (possibly different)
    ``(reducer, path)`` key — the Tier-A reducer algebra. Each entry is a fact
    that holds whenever ``atom`` holds, so an obligation it covers may be
    discharged. Only sound directions are listed: e.g. ``min(x) >= c`` implies
    ``all(x >= c)`` but NOT the reverse (``all`` is vacuously true on an empty
    sequence, where ``min`` is undefined)."""
    r, p, op, b = atom.reducer, atom.path, atom.op, atom.bound
    out = []
    # |x| <= b   ==>   x <= b  AND  x >= -b   (only for b >= 0; a negative bound
    # is an unsatisfiable premise we decline to exploit).
    if r == 'abs' and op in ('<=', '<') and b >= 0:
        out.append(Atom(None, p, op, b))
        out.append(Atom(None, p, '>' if op == '<' else '>=', -b))
    # min(x) >= c   ==>   all(x >= c)   (every element is at least the minimum);
    # max(x) <= c   ==>   all(x <= c).
    if r == 'min' and op in ('>=', '>'):
        out.append(Atom('all', p, op, b))
    if r == 'max' and op in ('<=', '<'):
        out.append(Atom('all', p, op, b))
    # A collection bounded below by 0 has a sum bounded below by 0 (the empty sum
    # is 0, so only the ``>= 0`` conclusion is safe; a negative lower bound is not).
    if r in ('all', 'min') and op in ('>=', '>') and b >= 0:
        out.append(Atom('sum', p, '>=', 0.0))
    return out


def implies(producer_expr, consumer_expr, *, lemmas=None):
    """True iff the producer's condition entails the consumer's — by structural
    identity, by interval containment on the same ``(reducer, path)``, by a sound
    cross-reducer implication (:func:`_implied_atoms`), or by a lemma. Sound but
    incomplete: ``False`` means *not shown*, not *false*."""
    pe, ce = _as_expr(producer_expr), _as_expr(consumer_expr)
    # Structural identity is sound only for expressions with no free per-condition
    # symbol: two identical ``>= -tol`` conditions can carry different numeric tol,
    # so identity must not discharge a tol-bearing expression (resolve tol first).
    if pe is not None and ce is not None and pe == ce and not _mentions_tol(pe):
        return True
    pa, ca = as_atom(producer_expr), as_atom(consumer_expr)
    if pa is not None and ca is not None:
        if pa.key == ca.key and interval_subset(interval_of(pa), interval_of(ca)):
            return True
        # Cross-reducer entailment: a producer atom may soundly imply facts on a
        # different (reducer, path) key (|x| <= b bounds x; min/max bound all; a
        # nonnegative collection has a nonnegative sum). Check the consumer atom
        # against each implied fact on its own key.
        for implied in _implied_atoms(pa):
            if implied.key == ca.key and interval_subset(interval_of(implied), interval_of(ca)):
                return True
    # Linear route: a multi-term (conservation) obligation discharges when it
    # constrains the SAME normalized linear expression to a subset interval. Gated to
    # len >= 2 so single-term atoms keep flowing through the Atom path above.
    pla, cla = as_linear_atom(producer_expr), as_linear_atom(consumer_expr)
    if (pla is not None and cla is not None and len(pla.combo) >= 2
            and pla.combo == cla.combo
            and interval_subset(interval_of(pla), interval_of(cla))):
        return True
    effective = _LEMMAS if lemmas is None else lemmas
    return any(fn([producer_expr], consumer_expr) for fn in effective)


@dataclass
class DischargeResult:
    """Per-obligation outcome of a discharge check."""
    discharged: list
    undischarged: list   # [{'expr': str, 'why': str}]
    ok: bool


def discharge(producer_exprs, consumer_exprs, *, lemmas=None):
    """Try to discharge every consumer ``requires`` against the producer's
    ``ensures`` (any one producer condition may discharge a consumer condition),
    then the lemmas (which see all producer conditions at once). Returns a
    :class:`DischargeResult`; undischarged obligations carry a reason, never
    dropped."""
    effective = _LEMMAS if lemmas is None else lemmas
    discharged, undischarged = [], []
    for consumer in consumer_exprs:
        if any(implies(p, consumer, lemmas=[]) for p in producer_exprs) \
                or any(fn(producer_exprs, consumer) for fn in effective):
            discharged.append(consumer)
        else:
            why = ('not a single-comparison interval atom; no identity or lemma match'
                   if as_atom(consumer) is None
                   else 'no producer ensures entails it (interval/identity/lemma)')
            undischarged.append({'expr': consumer, 'why': why})
    return DischargeResult(discharged=discharged, undischarged=undischarged,
                           ok=not undischarged)


@dataclass
class StoreOutcome:
    """Per-store result of the wiring audit."""
    store: str
    discharged: list        # consumer requires entailed by the producers
    undischarged: list      # [{'expr', 'why', 'outcome'}]


@dataclass
class WiringReport:
    """The wire-discharge audit of a whole composite's shared stores."""
    stores: list                 # [StoreOutcome]
    composite_requires: list     # undischarged bridge-input obligations, pulled up
    findings: list               # flat [{store, expr, outcome, severity, why}]
    ok: bool                     # no error-severity finding


def audit_wiring(stores, *, bridge_inputs=(), lemmas=None):
    """Audit a composite's wiring: for each shared store, discharge its consumers'
    ``requires`` against its producers' ``ensures`` (both already restricted to that
    store), and classify every undischarged obligation into one of three outcomes:

    - ``composition_error`` — the store is written by a producer inside the composite
      but that producer's ``ensures`` does not entail the consumer's ``requires``
      (severity error: parts wired together whose guarantees don't meet assumptions);
    - ``composite_precondition`` — the store is a bridge input, so the obligation is
      the environment's to meet; it is pulled up into ``composite_requires`` (not an
      error — this is how a composite's own ``requires`` is derived);
    - ``unfed_input`` — no producer writes the store and it is not a bridge input
      (severity error: a dangling required input, now with a reason).

    ``stores`` maps a store name to ``{'producers': [ensures-exprs], 'consumers':
    [requires-exprs]}``. Pure; sound-but-incomplete (it inherits :func:`discharge`)."""
    bridge = set(bridge_inputs)
    store_outcomes, findings, composite_requires = [], [], []
    for name, spec in stores.items():
        producers = list(spec.get('producers') or [])
        consumers = list(spec.get('consumers') or [])
        result = discharge(producers, consumers, lemmas=lemmas)
        for expr in result.discharged:
            findings.append({'store': name, 'expr': expr, 'outcome': 'discharged',
                             'severity': 'info', 'why': 'entailed by a producer ensures'})
        undischarged = []
        for item in result.undischarged:
            expr, why = item['expr'], item['why']
            if producers:
                outcome, severity = 'composition_error', 'error'
            elif name in bridge:
                outcome, severity = 'composite_precondition', 'info'
                composite_requires.append(expr)
            else:
                outcome, severity = 'unfed_input', 'error'
            findings.append({'store': name, 'expr': expr, 'outcome': outcome,
                             'severity': severity, 'why': why})
            undischarged.append({'expr': expr, 'why': why, 'outcome': outcome})
        store_outcomes.append(StoreOutcome(store=name, discharged=list(result.discharged),
                                           undischarged=undischarged))
    ok = not any(f['severity'] == 'error' for f in findings)
    return WiringReport(stores=store_outcomes, composite_requires=composite_requires,
                        findings=findings, ok=ok)
