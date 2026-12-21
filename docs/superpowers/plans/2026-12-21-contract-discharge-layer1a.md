# Contract Discharge (Layer 1a — the entailment engine) Implementation Plan

> Executed inline (Native) with TDD.

**Goal:** A pure, sound-but-incomplete engine that decides `producer.ensures ⟹ consumer.requires` over the frozen `Expr` trees — the heart of the Layer-1 wire-discharge audit — without SMT.

**Architecture:** New module `bigraph_schema/contract_discharge.py`, depending only on `contract_expr` (already on main). Each contract condition is a single comparison atom (the DSL allows only one comparison), optionally wrapped in a reducer (`sum/min/max/abs` on the path side, or `all/any` around the comparison). Normalize an atom to `(reducer, path, interval)` where the interval is the constraint a comparison-to-literal puts on the path. Entailment = interval **subset** on the same `(reducer, path)` key, or structural identity of the `Expr` trees, or a registered lemma. Sound: only claims "discharged" when shown; everything else is reported undischarged with a reason. Slice 1b (`audit_composite` walking a real composite's wiring, the three outcomes) is a separate follow-up in process-bigraph/workbench.

**Tech Stack:** Python, dataclasses, `bigraph_schema.contract_expr`, pytest.

**Spec:** `/private/tmp/claude-502/s/349467831413/scratchpad/2026-12-21-process-contract-requires-ensures-design.md` (Layer 1, the discharge audit).

## Global Constraints
- Pure; never raises on odd input (a non-atom / unparseable expr → reported undischarged, not an exception).
- **Sound, not complete:** a false "discharged" is a bug; a false "undischarged" is acceptable (reported for a human / runtime).
- Additive new module; no existing behavior changes. No AI attribution.

## Review Focus
- Strictness at the shared endpoint: `x >= 5` must NOT discharge `x > 5` (fails at x=5); `x > 5` DOES discharge `x >= 5`. — Task 2 test.
- Opposite-direction bounds never discharge (`x >= 0` ⊭ `x <= 10`). — Task 2 test.
- Reducer/wrapper must match: `all(x>=5)` discharges `all(x>=0)` but not a bare `x>=0` (different aggregation). — Task 2 test.
- Flipped literal (`0 <= x`) normalizes to the same interval as `x >= 0`. — Task 2 test.
- `!=` / both-sides-path / non-literal bound → not an interval atom; discharged only by structural identity, else reported undischarged (never a false positive). — Task 1 + Task 2 tests.

---

### Task 1: Atom normalization + interval model

**Files:** Create `bigraph_schema/contract_discharge.py`; Test `tests/test_contract_discharge.py`

**Interfaces:**
- Produces: `as_atom(expr) -> Atom | None` (`Atom(reducer, path, op, bound)`); `Interval` + `interval_of(atom)`; `interval_subset(a, b) -> bool`.

- [ ] Step 1 (RED): test `as_atom('state.s >= 0')` → reducer None, path `('state','s')`, op `>=`, bound 0.0; `as_atom('0 <= state.s')` normalizes to the same; `as_atom('sum(outputs.x) <= 10')` → reducer 'sum'; `as_atom('all(outputs.x >= 0)')` → reducer 'all', op `>=`; `as_atom('state.s != 0')` → None; `as_atom('a.b == c.d')` → None (no literal); `as_atom('garbage +')` → None. Run → FAIL (ImportError).
- [ ] Step 2 (GREEN): implement. Run → PASS.
- [ ] Step 3: commit.

### Task 2: implies() + discharge() + lemma hook

**Files:** Modify `bigraph_schema/contract_discharge.py`; Test `tests/test_contract_discharge.py`

**Interfaces:**
- Consumes: Task 1.
- Produces: `implies(producer_expr, consumer_expr, *, lemmas=None) -> bool`; `discharge(producer_exprs, consumer_exprs, *, lemmas=None) -> DischargeResult(discharged, undischarged, ok)`; `register_lemma(fn)` where `fn(producer_exprs, consumer_expr) -> bool`.

- [ ] Step 1 (RED): tests — identical discharges; stronger lower bound discharges (and reverse does not); upper-bound subsumption; strictness at endpoint (both directions); `==` discharges a containing bound; opposite direction does not; different path does not; `all(x>=5)`⟹`all(x>=0)` but not bare `x>=0`; structural-identity discharges a `!=`; `discharge` aggregates (one req discharged, one not → ok False, reasons on the undischarged); a passed `lemmas=[fn]` discharges an otherwise-undischarged req. Run → FAIL.
- [ ] Step 2 (GREEN): implement. Run → PASS.
- [ ] Step 3: full `pytest tests/` green. Commit.

### Task 3 (Layer 1b): audit_wiring — per-store discharge + the three outcomes

**Files:** Modify `bigraph_schema/contract_discharge.py`; Test `tests/test_contract_discharge.py`

**Interfaces:**
- Consumes: Task 2's `discharge`.
- Produces: `audit_wiring(stores, *, bridge_inputs=(), lemmas=None) -> WiringReport`, where `stores = {name: {'producers': [ensures-exprs], 'consumers': [requires-exprs]}}` (both already restricted to that store). `WiringReport(stores=[StoreOutcome], composite_requires=[expr], findings=[{store,expr,outcome,severity,why}], ok)`. Outcome per undischarged consumer: `composition_error` (store has producers but they don't entail it), `composite_precondition` (bridge input — pulled up into `composite_requires`, not an error), `unfed_input` (no producer, not a bridge). `ok` = no error-severity finding.

- [ ] Step 1 (RED): end-to-end test over a 4-store wiring exercising all outcomes — discharged (producer entails consumer), composition_error (internal, not entailed), composite_precondition (bridge input, pulled into composite_requires), unfed_input — asserting `ok is False`, the right outcome per store, and `composite_requires`. Run → FAIL.
- [ ] Step 2 (GREEN): implement. Run → PASS.
- [ ] Step 3: full `pytest tests/` green. Commit.
