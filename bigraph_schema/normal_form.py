"""Exact build trace + labeled normal-form stopping for reduction (C01b).

:func:`bigraph_schema.assembly.run_reactions` reduces a state by firing the *first*
match of the *first* rule by walk order and stops opaquely — it cannot tell quiescence
from a step budget, it silently commits to a walk-order choice, and it leaves no record
of what it did. This module reduces over the *checked* firing of
:mod:`bigraph_schema.match_select` instead and makes the whole reduction legible:

- an **exact build trace** — one :class:`BuildStep` per firing (rule label, content-
  addressed match key, path), in order, so a normal form is reproducible from its inputs;
- an **explicit, labeled stopping outcome** on the returned :class:`NormalForm`:
  ``quiescence`` (fired, then nothing matched), ``no_match`` (nothing ever matched),
  ``ambiguity`` (two rewrites *conflict* and neither can be chosen — rejected, with the
  counterexample persisted), ``budget`` (still reducible at ``max_steps``), or
  ``blocked`` (every remaining rewrite was refused by the checked firing);
- a **deterministic, content-canonical selection policy**: at each step the canonically-
  least *conflict-free* rewrite is fired, ordered by its match key (not the state-tree
  walk order), so selection does not depend on walk order.

**Independence is decided by support overlap, not by path.** Two rewrites conflict when
the state region one rewrites overlaps the region the other reads or rewrites — the same
parent *and an overlapping consumed/produced key*, or one firing *inside* a subtree the
other restructures. Rewrites with disjoint support are parallel-independent and reduce
in canonical order; when progress would require choosing between *conflicting* rewrites,
the reducer refuses (strict v1: no auto-selection) and stops with ``ambiguity``.

Scope: conflict is computed from each rewrite's top-level support. A redex or reactum
with an **open (rest) site** captures/re-emits a whole parent, so it is treated
conservatively as touching that entire parent subtree — it may be reported as conflicting
with a rewrite that is in fact independent. This is deliberately sound-over-complete for a
strict verifier: it never *misses* a real conflict, and it never silently picks between
two that overlap. Order-invariance of the normal form therefore holds for rewrites the
reducer proves support-disjoint; a genuinely order-dependent rule set is surfaced as
``ambiguity`` rather than silently resolved.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

from bigraph_schema.assembly import Site, find_matches
from bigraph_schema.match_select import _top_consumed_keys, checked_fire, match_key

# Labeled stopping outcomes.
QUIESCENCE = 'quiescence'   # at least one firing, then no rule matched
NO_MATCH = 'no_match'       # no rule ever matched the initial state
AMBIGUITY = 'ambiguity'     # conflicting rewrites, none selectable — rejected
BUDGET = 'budget'           # still reducible when max_steps was reached
BLOCKED = 'blocked'         # every remaining rewrite was refused by checked_fire

_NORMAL_FORMS = (QUIESCENCE, NO_MATCH)


@dataclass(frozen=True)
class BuildStep:
    """One firing in the build trace: which rule fired, the content-addressed match it
    fired on (:func:`bigraph_schema.match_select.match_key`), and the path it fired at.
    Re-running the rules and replaying these keys reproduces the normal form."""
    step: int
    rule_label: Optional[str]
    match_key: tuple
    path: list


@dataclass(frozen=True)
class NormalForm:
    """Result of :func:`reduce_to_normal_form`.

    - ``state``: the reduced state (a copy; the input is never mutated).
    - ``trace``: the :class:`BuildStep` firings in order.
    - ``stopping``: the labeled outcome (:data:`QUIESCENCE` / :data:`NO_MATCH` /
      :data:`AMBIGUITY` / :data:`BUDGET` / :data:`BLOCKED`).
    - ``detail``: a human-readable reason for the stop.
    - ``counterexample``: on :data:`AMBIGUITY`, the conflicting rewrites and where they
      conflict (``None`` otherwise) — the persisted rejected-selection witness.
    """
    state: dict
    trace: tuple
    stopping: str
    detail: str
    counterexample: Optional[dict]

    @property
    def quiescent(self):
        """True iff reduction ran to a normal form (nothing left to fire): either
        :data:`QUIESCENCE` or :data:`NO_MATCH`. Ambiguity, budget and blocked are *not*
        normal forms — the reduction stopped with work it refused or could not finish."""
        return self.stopping in _NORMAL_FORMS


@dataclass(frozen=True)
class _Applicable:
    rule_index: int
    rule: object
    rule_label: Optional[str]
    key: tuple
    path: tuple
    support: frozenset   # absolute paths this firing reads/writes
    broad: bool          # open (rest) site -> touches the whole parent subtree


def _has_open_site(pattern):
    """True iff ``pattern`` has an open (rest) :class:`~bigraph_schema.assembly.Site` at
    its top level — a site that captures/re-emits a whole parent's surplus children."""
    return isinstance(pattern, dict) and any(
        isinstance(v, Site)
        for k, v in pattern.items()
        if isinstance(k, str) and not k.startswith('_'))


def _produced_keys(rule, match):
    """The top-level state keys a firing adds at its parent (reactum keys, remapped to
    state keys). Site-valued reactum keys expand to captured keys and are covered by the
    conservative ``broad`` flag, so they are skipped here."""
    reactum = getattr(rule, 'reactum', None)
    if not isinstance(reactum, dict):
        return set()
    remap = {k: v for k, v in match.key_map.items() if v is not None}
    keys = set()
    for key, value in reactum.items():
        if not (isinstance(key, str) and not key.startswith('_')):
            continue
        if isinstance(value, Site):
            continue
        keys.add(remap.get(key, key))
    return keys


def _support(rule, match):
    """The absolute state paths a firing reads or writes. A firing restructures the dict
    at ``match.path`` by deleting the keys the redex consumes and adding the keys the
    reactum produces, so its support is those child paths; a redex that matches a node by
    sort alone (no top-level keys) restructures the node *at* ``match.path``."""
    parent = tuple(match.path)
    touched = set(_top_consumed_keys(rule, match)) | _produced_keys(rule, match)
    if touched:
        return frozenset(parent + (k,) for k in touched)
    return frozenset({parent})


def _is_prefix(short, long):
    return len(short) <= len(long) and tuple(long[:len(short)]) == tuple(short)


def _conflict(a, b):
    """True iff rewrites ``a`` and ``b`` cannot both fire independently: one operates at
    or inside a region the other restructures, an open-site footprint overlaps the other
    parent's subtree, or they restructure an overlapping key-set at a shared parent."""
    # One firing's write region contains the other's parent (it sits inside a subtree the
    # first deletes/rebuilds).
    for region, other_parent in ((a.support, b.path), (b.support, a.path)):
        if any(_is_prefix(w, other_parent) for w in region):
            return True
    # An open (rest) site reads/writes its whole parent subtree.
    if a.broad and (_is_prefix(a.path, b.path) or _is_prefix(b.path, a.path)):
        return True
    if b.broad and (_is_prefix(b.path, a.path) or _is_prefix(a.path, b.path)):
        return True
    # Same parent, overlapping touched keys.
    if a.path == b.path and (a.support & b.support):
        return True
    return False


def _applicable(state, rules, control_status):
    """Every distinct rewrite applicable to ``state`` right now, deduped by
    ``(rule_index, match_key)`` so a rule reported twice for one occurrence counts once.
    Each carries its support and tie-break order."""
    items = []
    seen = set()
    for rule_index, rule in enumerate(rules):
        broad = _has_open_site(getattr(rule, 'redex', None)) or \
            _has_open_site(getattr(rule, 'reactum', None))
        for match in find_matches(state, rule.redex, control_status):
            key = match_key(match)
            dedup = (rule_index, key)
            if dedup in seen:
                continue
            seen.add(dedup)
            items.append(_Applicable(
                rule_index, rule, getattr(rule, 'label', None), key,
                tuple(match.path), _support(rule, match), broad))
    return items


def _rank(item):
    return (item.rule_index, repr(item.key))


def reduce_to_normal_form(state, rules, *, max_steps=200, control_status=None):
    """Reduce ``state`` under ``rules`` to a normal form, returning a :class:`NormalForm`
    with an exact build trace and a labeled stopping outcome.

    At each step the applicable rewrites are gathered and partitioned by support
    conflict. The canonically-least rewrite that conflicts with no other applicable
    rewrite — ordered by ``(rule_index, match_key)``, independent of walk order — is fired
    via :func:`bigraph_schema.match_select.checked_fire` and recorded. If *every*
    applicable rewrite conflicts with another, the reduction stops with :data:`AMBIGUITY`
    and the counterexample (strict v1: no auto-selection). Reduction continues until
    nothing matches (:data:`QUIESCENCE` / :data:`NO_MATCH`), ``max_steps`` is reached with
    rewrites remaining (:data:`BUDGET`), or every conflict-free rewrite is refused by the
    checked firing (:data:`BLOCKED`)."""
    state = copy.deepcopy(state)
    trace = []

    for step in range(max_steps):
        applicable = _applicable(state, rules, control_status)
        if not applicable:
            stopping = QUIESCENCE if trace else NO_MATCH
            detail = ('reduced to a normal form' if trace
                      else 'no rule matched the initial state')
            return NormalForm(state, tuple(trace), stopping, detail, None)

        conflict_free = [
            item for item in applicable
            if not any(_conflict(item, other) for other in applicable
                       if other is not item)]

        if not conflict_free:
            # Every rewrite conflicts with another: progress needs an unforced choice.
            a = min(applicable, key=_rank)
            b = min((o for o in applicable if o is not a and _conflict(a, o)),
                    key=_rank)
            counterexample = {
                'step': step,
                'conflict': sorted(
                    ([{'rule': a.rule_label, 'match_key': a.key, 'path': list(a.path)},
                      {'rule': b.rule_label, 'match_key': b.key, 'path': list(b.path)}]),
                    key=repr),
            }
            return NormalForm(
                state, tuple(trace), AMBIGUITY,
                f'conflicting rewrites at {list(a.path)} and {list(b.path)}; '
                'no auto-selection in strict v1', counterexample)

        # Fire the canonically-least conflict-free rewrite; skip any the checked firing
        # refuses (stale / fresh_name_collision) and try the next, so one refused rewrite
        # does not mask the independent progress still available this step.
        fired = False
        refused = []
        for item in sorted(conflict_free, key=_rank):
            result = checked_fire(
                state, item.rule, control_status=control_status, key=item.key)
            if result.outcome == 'fired':
                trace.append(BuildStep(step, item.rule_label, item.key, list(item.path)))
                state = result.state
                fired = True
                break
            refused.append((item, result))
        if not fired:
            item, result = refused[0]
            return NormalForm(
                state, tuple(trace), BLOCKED,
                f'every conflict-free rewrite was refused; '
                f'{item.rule_label} at {list(item.path)}: {result.outcome} '
                f'({result.detail})', None)

    remaining = _applicable(state, rules, control_status)
    if remaining:
        return NormalForm(
            state, tuple(trace), BUDGET,
            f'still reducible after max_steps={max_steps} '
            '(rule set may be non-terminating)', None)
    stopping = QUIESCENCE if trace else NO_MATCH
    return NormalForm(
        state, tuple(trace), stopping,
        'reduced to a normal form' if trace else 'no rule matched the initial state',
        None)
