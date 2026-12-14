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

from bigraph_schema.assembly import run_reactions

__all__ = [
    'compile_to_normal_form',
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
    # A spent capability marker is an abstract-typed child with no process in its
    # own subtree that sits beside a minted process (elaboration happened here).
    # The sibling-process signal is what distinguishes a *spent* marker from an
    # *unelaborated* capability (which must survive visibly) -- both look identical
    # on their own subtree. (Ruling: refines the plan's subtree-only rule, which
    # would silently delete an unelaborated capability.)
    sibling_process = any(
        isinstance(v, dict) and v.get('_type') == 'process' for v in node.values())
    if sibling_process:
        for k, v in list(node.items()):
            if (isinstance(v, dict) and v.get('_type') in abstract_types
                    and not _has_process(v)):
                del node[k]
    # Strip the abstract control only on a container that actually holds a minted
    # process -- it becomes a generic store. A dangling abstract node with no
    # process in its subtree (an unelaborated capability) keeps its _type, so it
    # stays visible to leftover_abstract_types as a compile-incompleteness signal.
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
