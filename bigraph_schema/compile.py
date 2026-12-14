"""Compile-by-rewrite: an abstract, actor-typed bigraph -> an executable composite.

Compilation is a Bigraphical Reactive System over the existing reaction-rule
machinery (``bigraph_schema.assembly``):

  compile = dissolve o nf(elaboration_rules)

*elaboration* rules (capability-keyed, ``Absent``-guarded, fire-once) mint
``process`` nodes + typed shared stores; *dissolution* strips the spent abstract
scaffolding, leaving a pure executable-form document. See
``docs/superpowers/specs/2026-12-14-compile-by-rewrite-design.md``.
"""

import copy
import re

from bigraph_schema.assembly import run_reactions

# Fresh hyperedges minted by a reactum (unbound LinkVar) are named with a
# module-global gensym counter (``~e_<N>`` in assembly._gensym_edge), so their ids
# differ between two compile runs. They are canonicalized before order-invariance
# comparison so gensym non-determinism is not mistaken for order dependence.
_MINTED_EDGE_RE = re.compile(r'^~e_\d+$')

__all__ = [
    'compile_to_normal_form',
    'assert_order_invariant',
    'dissolve_scaffolding',
    'leftover_abstract_types',
    'CompileError',
]


class CompileError(Exception):
    """Raised when elaboration fails to reach a normal form (did not quiesce)."""


def compile_to_normal_form(state, elaboration_rules, *, abstract_types, max_steps=200):
    """Elaborate ``state`` to quiescence, then dissolve the abstract scaffolding.

    Runs ``elaboration_rules`` deterministically to a normal form, then strips the
    declared ``abstract_types``. Raises :class:`CompileError` if elaboration has not
    quiesced within ``max_steps`` (a cyclic / unguarded rule set).
    """
    state2, events = run_reactions(
        state, elaboration_rules, mode='deterministic', max_steps=max_steps)
    if len(events) >= max_steps:
        # Hit the budget: confirm it is genuinely still firing (vs. exactly
        # max_steps reactions and then quiescent) before failing.
        _, more = run_reactions(
            state2, elaboration_rules, mode='deterministic', max_steps=1)
        if more:
            raise CompileError(
                f'elaboration did not quiesce within {max_steps} steps '
                f'(rule set may be cyclic or unguarded)')
    return dissolve_scaffolding(state2, abstract_types)


def assert_order_invariant(state, rules, abstract_types, *, orderings=None, max_steps=200):
    """Compile under several rule orderings and assert they agree (pragmatic confluence).

    Because elaboration redexes are capability-keyed and ``Absent``-guarded they do
    not overlap, so the normal form should not depend on rule order. This checks that
    empirically: it compiles under ``orderings`` (default: the given order, its
    reverse, and -- with more than two rules -- one rotation), requires all results
    equal, and returns the canonical normal form. Raises :class:`CompileError`,
    naming the two orderings, on disagreement.
    """
    base = list(rules)
    if orderings is None:
        orderings = [base, list(reversed(base))]
        if len(base) > 2:
            orderings.append(base[1:] + base[:1])
    results = [
        compile_to_normal_form(state, order, abstract_types=abstract_types,
                               max_steps=max_steps)
        for order in orderings]
    reference = _canonicalize_minted_edges(results[0])
    for i, result in enumerate(results[1:], start=1):
        if _canonicalize_minted_edges(result) != reference:
            raise CompileError(
                f'compile is order-dependent: orderings 0 and {i} disagree')
    return results[0]


def _canonicalize_minted_edges(doc):
    """Rename gensym edge ids (``~e_<N>``) to position-canonical tokens.

    Minted-edge ids differ run-to-run; replacing each distinct one with a token in
    first-occurrence order lets two normal forms compare equal when they differ
    only in those ids (genuine structural differences still compare unequal).
    """
    mapping = {}

    def token(value):
        if value not in mapping:
            mapping[value] = f'~e#{len(mapping)}'
        return mapping[value]

    def walk(node):
        if isinstance(node, dict):
            return {
                (token(k) if isinstance(k, str) and _MINTED_EDGE_RE.match(k) else k):
                    walk(v)
                for k, v in node.items()}
        if isinstance(node, list):
            return [
                token(v) if isinstance(v, str) and _MINTED_EDGE_RE.match(v)
                else walk(v)
                for v in node]
        if isinstance(node, str) and _MINTED_EDGE_RE.match(node):
            return token(node)
        return node

    return walk(doc)


def _has_process(node):
    """True if ``node``'s subtree contains a ``process`` node."""
    if isinstance(node, dict):
        if node.get('_type') == 'process':
            return True
        return any(_has_process(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_process(v) for v in node)
    return False


def _dissolve(node, abstract_types):
    if not isinstance(node, dict):
        return node
    # Elaboration rules consume the capabilities they elaborate (their reactums do
    # not re-emit the capability), so dissolution never has to guess which markers
    # are spent. It only strips the abstract control off a container that actually
    # holds a minted process -- that container becomes a generic store. A dangling
    # abstract node with no process in its subtree (an unelaborated capability, or
    # a not-yet-elaborated container) keeps its _type and stays visible to
    # leftover_abstract_types as a compile-incompleteness signal.
    if node.get('_type') in abstract_types and _has_process(node):
        node.pop('_type', None)
    for v in node.values():
        _dissolve(v, abstract_types)
    return node


def dissolve_scaffolding(state, abstract_types):
    """Remove the abstract scaffolding, returning a pure executable-form document.

    Strips ``_type`` wherever it is in ``abstract_types``, and deletes spent
    capability markers (abstract-typed, no process descendant, beside a minted
    process). Processes, typed stores and plain data are untouched.
    """
    return _dissolve(copy.deepcopy(state), abstract_types)


def leftover_abstract_types(state, abstract_types):
    """The abstract ``_type``s still present in ``state`` (compile-completeness check)."""
    found = set()

    def walk(node):
        if isinstance(node, dict):
            t = node.get('_type')
            if t in abstract_types:
                found.add(t)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(state)
    return found
