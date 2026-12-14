# Compile-by-rewrite (bigraph-schema core) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `compile_to_normal_form` capability to bigraph-schema that rewrites an abstract, actor-typed bigraph into an executable process-bigraph composite, using the existing reaction-rule machinery.

**Architecture:** Compilation is a Bigraphical Reactive System over existing `assembly.py` primitives: *elaboration* `ReactionRule`s (capability-keyed, `Absent`-guarded, fire-once) mint `process` nodes + typed shared stores, then a *dissolve* strip-pass removes the abstract scaffolding, leaving a pure executable composite. A thin deterministic driver runs elaboration to quiescence with a termination guard. Two-tier elaboration: tissue-scoped rules mint one shared store; cell-scoped rules mint processes that wire up to it by place-path.

**Tech Stack:** Python, `bigraph_schema.assembly` (`ReactionRule`, `run_reactions`, `Absent`, `Site`, `fire_rule`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-14-compile-by-rewrite-design.md`

## Global Constraints

- **No new dependency on `process_bigraph`** (it is downstream of this package). Tests assert the compiled composite's *structure* (node types, config, wiring, store identity, determinism), never execution. The "runs" proof is the multicell-blueprint consumer PR.
- Build on existing `assembly.py` primitives. **No `assembly.py` change is expected** (elaboration/dissolve are data + a driver); if a primitive is genuinely missing — most likely **surplus-`Site` splice-back** (a redex `Site` that captures sibling children must, in the reactum, splice them back as siblings, not nest them under the site key; see Task 2) — stop and surface it. A minimal, test-driven `assembly.py` addition is in scope only then.
- Confluence stance = **pragmatic** (author, 2026-12-14): deterministic driver + termination guard + non-overlapping capability-keyed redexes + an order-agreement test. No critical-pair analysis.
- Dissolve strips only an **explicit** set of abstract types (never strip-all); every other `_type` is preserved.
- New code lives in `bigraph_schema/compile.py`; tests in `tests/test_compile_by_rewrite.py`.

## Review Focus

- **Non-quiescing rule set** (a cyclic/unguarded rule) must raise at `max_steps`, not hang → Task 1 termination-guard test.
- **Recompiling an already-executable document** must be a no-op (idempotent) — `Absent` guards ensure it → Task 3 idempotence test.
- **A capability with no elaboration rule** must survive visibly (its abstract `_type` remains) rather than be silently dissolved into a dangling store → Task 1 `assert_executable` / leftover-abstract-type check.
- **Two sibling containers each minting a store** must not collide — nested conventional names isolate them → Task 2 two-tissue isolation assertion.
- **Dissolve over-stripping** a runtime-needed `_type` — only the explicit abstract set is stripped; a `process` node and a typed store keep their `_type` → Task 1 dissolve-scope assertion.

---

### Task 1: Compile driver + flat elaboration + dissolve (spike reproduction)

**Files:**
- Create: `bigraph_schema/compile.py`
- Test: `tests/test_compile_by_rewrite.py`

**Interfaces:**
- Consumes: `bigraph_schema.assembly.run_reactions`, `ReactionRule`, `Absent`, `Site`.
- Produces:
  - `compile_to_normal_form(state: dict, elaboration_rules: list[ReactionRule], *, abstract_types: set[str], max_steps: int = 200) -> dict` — elaborate to quiescence, then dissolve; raises `CompileError` if elaboration has not quiesced by `max_steps`.
  - `dissolve_scaffolding(state: dict, abstract_types: set[str]) -> dict` — recursively remove `_type` where it is in `abstract_types`, and drop child nodes whose `_type` is in `abstract_types` and that carry no `process` descendant (consumed capability markers); all other nodes untouched.
  - `leftover_abstract_types(state: dict, abstract_types: set[str]) -> set[str]` — the abstract `_type`s still present (for the no-rule-for-capability check).
  - `class CompileError(Exception)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_compile_by_rewrite.py
import pytest
from bigraph_schema.assembly import ReactionRule, Absent, Site
from bigraph_schema.compile import (
    compile_to_normal_form, dissolve_scaffolding, leftover_abstract_types, CompileError)

ABSTRACT_TYPES = {'cell_type', 'tissue', 'adheres', 'secretes'}
ADHESION = 'local:!demo.AdhesionProcess'
SECRETION = 'local:!demo.SecretionProcess'

def _flat_abstract():
    return {
        'cells': {'ep': 1.0, 'im': 1.0},
        'epithelial': {'_type': 'cell_type',
                       'adheres': {'_type': 'adheres', 'strength': 7.0}},
        'immune': {'_type': 'cell_type',
                   'secretes': {'_type': 'secretes', 'rate': 0.1}},
    }

def _elaborate(cap_type, addr, param, marker):
    # one rule per capability, cell-type-agnostic, fire-once via Absent(marker)
    redex = {'cap': {'_type': cap_type, param: Site()}, marker: Absent()}
    reactum = {'cap': {'_type': cap_type, param: Site()},
               marker: {'_type': 'process', 'address': addr,
                        'config': {param: Site()},
                        'inputs': {'cells': ['..', 'cells']},
                        'outputs': {'cells': ['..', 'cells']}}}
    return ReactionRule(redex=redex, reactum=reactum,
                        instantiation={param: param}, label=f'elaborate {cap_type}')

def test_flat_compile_mints_processes_and_dissolves():
    rules = [_elaborate('adheres', ADHESION, 'strength', 'proc'),
             _elaborate('secretes', SECRETION, 'rate', 'proc')]
    out = compile_to_normal_form(_flat_abstract(), rules, abstract_types=ABSTRACT_TYPES)
    # two process nodes, params threaded
    procs = [n['proc'] for n in (out['epithelial'], out['immune'])]
    assert all(p['_type'] == 'process' for p in procs)
    assert out['epithelial']['proc']['config']['strength'] == 7.0
    assert out['immune']['proc']['config']['rate'] == 0.1
    # scaffolding dissolved: no abstract _type survives
    assert leftover_abstract_types(out, ABSTRACT_TYPES) == set()
    # dissolve scope: process node + plain store kept
    assert out['epithelial']['proc']['_type'] == 'process'
    assert out['cells'] == {'ep': 1.0, 'im': 1.0}

def test_dissolve_only_strips_declared_abstract_types():
    doc = {'keep': {'_type': 'process', 'address': 'x'},
           'drop': {'_type': 'cell_type', 'inner': {'_type': 'process', 'address': 'y'}}}
    out = dissolve_scaffolding(doc, {'cell_type'})
    assert out['keep']['_type'] == 'process'          # untouched
    assert '_type' not in out['drop']                 # stripped (has process descendant → container kept)
    assert out['drop']['inner']['_type'] == 'process'

def test_nonquiescing_ruleset_raises():
    # a rule with no Absent guard re-fires forever
    flip = ReactionRule(redex={'x': {'_type': 'a'}},
                        reactum={'x': {'_type': 'a'}}, label='loop')
    with pytest.raises(CompileError):
        compile_to_normal_form({'n': {'x': {'_type': 'a'}}}, [flip],
                               abstract_types=set(), max_steps=10)

def test_unelaborated_capability_survives_visibly():
    rules = [_elaborate('adheres', ADHESION, 'strength', 'proc')]  # no secretes rule
    out = compile_to_normal_form(_flat_abstract(), rules, abstract_types=ABSTRACT_TYPES)
    assert 'secretes' in leftover_abstract_types(out, ABSTRACT_TYPES)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_compile_by_rewrite.py -x -q`
Expected: FAIL (`No module named bigraph_schema.compile`).

- [ ] **Step 3: Implement `bigraph_schema/compile.py`**

- `compile_to_normal_form`: `state2, events = run_reactions(state, elaboration_rules, mode='deterministic', max_steps=max_steps)`; if the run did not quiesce (a final step still fired — detect by `len(events) == max_steps` after a confirming extra `run_reactions(..., max_steps=1)` that still fires), raise `CompileError`; else return `dissolve_scaffolding(state2, abstract_types)`.
- `dissolve_scaffolding`: deep-copy; recurse; a node whose `_type ∈ abstract_types` has `_type` popped; a *child* whose `_type ∈ abstract_types` and whose subtree contains no `process` node is deleted (consumed marker). Keep everything else.
- `leftover_abstract_types`: walk, collect `_type`s in `abstract_types`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_compile_by_rewrite.py -x -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add bigraph_schema/compile.py tests/test_compile_by_rewrite.py
git commit -m "feat: compile_to_normal_form — elaborate + dissolve over run_reactions"
```

---

### Task 2: Two-tier nesting — tissue-minted shared store, cells wire up

**Files:**
- Modify: `tests/test_compile_by_rewrite.py` (add nesting tests)
- (No new module code expected — the driver from Task 1 is rule-agnostic. If a genuinely missing primitive surfaces, stop and raise it before adding to `assembly.py`.)

**Interfaces:**
- Consumes: `compile_to_normal_form` (Task 1).
- Produces: the nesting acceptance pattern (two-tier rules) — the real new done-bar vs. the flat spike.

- [ ] **Step 1: Write the failing tests**

```python
def _nested_abstract():
    mk = lambda rate: {'_type': 'cell_type', 'secretes': {'_type': 'secretes', 'rate': rate}}
    return {'tissue': {'_type': 'tissue', 'cell_a': mk(0.1), 'cell_b': mk(0.2)}}

def _tissue_mint_rule():
    # tissue-scoped: mint ONE typed field store, fire once (Absent 'field')
    redex = {'rest': Site(), 'field': Absent()}
    reactum = {'rest': Site(),
               'field': {'_type': 'map[float]', '_value': {}}}
    # constrain to tissue nodes via _type on the matched node:
    return ReactionRule(redex={'_type': 'tissue', **redex},
                        reactum={'_type': 'tissue', **reactum},
                        instantiation={'rest': 'rest'}, label='mint tissue field')

def _cell_secretes_rule():
    # cell-scoped: mint a process wired UP two levels to the tissue field
    redex = {'cap': {'_type': 'secretes', 'rate': Site()}, 'proc': Absent()}
    reactum = {'cap': {'_type': 'secretes', 'rate': Site()},
               'proc': {'_type': 'process', 'address': SECRETION,
                        'config': {'rate': Site()},
                        'inputs': {'field': ['..', '..', 'field']},
                        'outputs': {'field': ['..', '..', 'field']}}}
    return ReactionRule(redex=redex, reactum=reactum,
                        instantiation={'rate': 'rate'}, label='elaborate secretes (nested)')

def test_tissue_mints_one_shared_store_cells_wire_up():
    rules = [_tissue_mint_rule(), _cell_secretes_rule()]
    out = compile_to_normal_form(_nested_abstract(), rules, abstract_types=ABSTRACT_TYPES)
    tissue = out['tissue']
    # exactly one shared field store, typed
    assert tissue['field']['_type'] == 'map[float]'
    # both cells' processes wire to THE SAME store, by place-path
    for cell in ('cell_a', 'cell_b'):
        w = tissue[cell]['proc']['outputs']['field']
        assert w == ['..', '..', 'field']
    assert tissue['cell_a']['proc']['config']['rate'] == 0.1
    assert tissue['cell_b']['proc']['config']['rate'] == 0.2
    assert leftover_abstract_types(out, ABSTRACT_TYPES) == set()

def test_sibling_tissues_do_not_collide():
    doc = {'t1': dict(_nested_abstract()['tissue']),
           't2': dict(_nested_abstract()['tissue'])}
    out = compile_to_normal_form(doc, [_tissue_mint_rule(), _cell_secretes_rule()],
                                 abstract_types=ABSTRACT_TYPES)
    # each tissue owns its own field; wiring stays relative, no cross-wiring
    assert 'field' in out['t1'] and 'field' in out['t2']
    assert out['t1']['cell_a']['proc']['outputs']['field'] == ['..', '..', 'field']
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_compile_by_rewrite.py -k nested or collide -q`
Expected: FAIL (assertions on `field` / wiring).

- [ ] **Step 3: Make them pass**

Expected to pass with Task 1's driver unchanged (rules are data). **The one real risk is surplus-`Site` splice-back:** the tissue rule's `'rest': Site()` captures the sibling cells, and the reactum must splice them back as siblings of the new `field` store. First probe this empirically (a one-off: fire `_tissue_mint_rule()` once, inspect whether cells come back as siblings or nested under `rest`). If the machinery nests them, that is the missing primitive — add the minimal splice-back fix to `assembly.py`'s `instantiate`/`fire_rule` under its own failing test, then continue. Do not work around it by changing the document shape.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_compile_by_rewrite.py -q`
Expected: PASS (all tasks so far).

- [ ] **Step 5: Commit**

```bash
git add tests/test_compile_by_rewrite.py
git commit -m "test: two-tier nesting — tissue-minted shared store, cells wire up"
```

---

### Task 3: Pragmatic confluence — order-invariance + idempotence

**Files:**
- Modify: `bigraph_schema/compile.py` (add `assert_order_invariant` helper)
- Modify: `tests/test_compile_by_rewrite.py`

**Interfaces:**
- Produces: `assert_order_invariant(state, rules, abstract_types, *, orderings=None) -> dict` — compiles under each rule permutation (default: a few), asserts all normal forms equal, returns the canonical one; raises `CompileError` on disagreement.

- [ ] **Step 1: Write the failing tests**

```python
def test_compile_is_order_invariant():
    rules = [_tissue_mint_rule(), _cell_secretes_rule()]
    canon = assert_order_invariant(_nested_abstract(), rules, ABSTRACT_TYPES)
    assert canon['tissue']['field']['_type'] == 'map[float]'

def test_recompile_is_idempotent():
    rules = [_elaborate('secretes', SECRETION, 'rate', 'proc')]
    once = compile_to_normal_form(_flat_abstract(), rules, abstract_types=ABSTRACT_TYPES)
    twice = compile_to_normal_form(once, rules, abstract_types=ABSTRACT_TYPES)
    assert once == twice            # Absent guards + dissolved markers → fixpoint
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_compile_by_rewrite.py -k invariant or idempotent -q`
Expected: FAIL (`assert_order_invariant` undefined).

- [ ] **Step 3: Implement `assert_order_invariant`**

Compile once per ordering in `orderings` (default: the identity order and its reverse, plus one rotation); compare results with `==`; raise `CompileError` naming the two orderings that disagree; return the canonical normal form.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_compile_by_rewrite.py -q`
Expected: PASS (whole file).

- [ ] **Step 5: Commit**

```bash
git add bigraph_schema/compile.py tests/test_compile_by_rewrite.py
git commit -m "feat: assert_order_invariant + idempotence — pragmatic confluence stance"
```
