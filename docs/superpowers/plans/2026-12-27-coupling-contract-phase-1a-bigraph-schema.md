# Coupling contract — Phase 1a (bigraph-schema kernel) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give bigraph-schema a public, pure coupling kernel — `coupling_of(schema)` (type → `Coupling` descriptor) and `couples(producer, store)` (per-level update-mode compatibility) — that reproduces process-bigraph #319's per-level `update_rule` decision, so the detector can later run off a public API over plain-data descriptors instead of bigraph-schema internals.

**Architecture:** One new pure module `bigraph_schema/coupling.py`. `coupling_of` folds the update-mode classification that currently lives in pb `wire_check.update_rule` (plus the `_units` dimension) into bigraph-schema, which owns the schema classes. `couples` is the per-level decision #319's `iter_shifts` makes inline (store resolves to `replace`/`keep` and differs from the producer's own mode → shift), lifted to operate on descriptors (plain data), with the "a port that states its own rule is honoured" skip preserved. The structural dict/Map walk stays in process-bigraph (Phase 1b) and delegates each level to `couples`.

**Tech Stack:** Python; bigraph-schema's `schema.py` node classes; stdlib `dataclasses`; pytest.

**Spec:** `docs/superpowers/specs/2026-12-27-coupling-contract-design.md` (§1 descriptor, §3 discharge, §6 subsuming #319, §7 Phase 1).

## Global Constraints

- **Soundness (one-directional):** `couples` may return "compatible" only when compatibility is provable from the descriptors. A false "compatible" (clearing a real shift) is a bug; a false "incompatible" is acceptable (reported downstream, never fatal here). Copied from spec anti-goals.
- **Behavior parity with #319:** `coupling_of(...).update_mode` must equal pb `wire_check.update_rule(schema)` for every schema class that function handles today (`replace`/`keep`/`or`/`and`/`xor`/`add`/`append`/`union`/`merge`/`None`), and `couples` must make the same per-level pass/fail decision `iter_shifts` makes. Phase 1 adds no new detections.
- **Pure, plain-data relation:** `couples` takes two `Coupling` values (plain data), never schema objects. Only `coupling_of` touches schemas.
- **Additive, default-inert:** new module only; no existing bigraph-schema behavior changes. Python floor and lint config as the repo's current `pyproject.toml` sets them; run `ruff` locally before pushing (CI lints in the `test` job).
- **No AI attribution** in commits.

## Review Focus

- **Deferring wrappers** (`maybe`, the `divide_*` family): a `maybe[overwrite[float]]` must classify as `replace`, not be read as the outer wrapper — `coupling_of` must strip them exactly as `_unwrap` does. *(test in Task 1)*
- **A port that states its own rule** (`Overwrite`/`Const`/`Quote` producer): #319 honours it and never flags it; `couples` must return compatible for such a producer regardless of the store. *(test in Task 2)*
- **Unjudged types** (`None` update_mode — custom nodes, `any`): must stay unjudged — `couples` returns compatible (not a crash, not a false shift) when either side's `update_mode` is `None`. *(test in Task 2)*
- **The #319 direction asymmetry:** an `overwrite` producer into a store resolved as `add` is safe and must not be flagged (the store already took the wrapper upstream); an `add` producer into a `replace`/`keep` store is the shift. *(test in Task 2)*
- **Units empty-string vs absent:** `_units == ''` means "no unit declared" → `dimension is None`, not `''`; a declared unit passes through verbatim. *(test in Task 1)*

---

### Task 1: `Coupling` descriptor + `coupling_of(schema)`

**Files:**
- Create: `bigraph_schema/coupling.py`
- Test: `bigraph_schema/tests/test_coupling.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Coupling: update_mode: Optional[str]; dimension: Optional[str]`
  - `coupling_of(schema: Any) -> Coupling`
  - module constant `UPDATE_MODES: frozenset` = `{'add','replace','keep','or','and','xor','append','union','merge'}` (the non-`None` modes)

- [ ] **Step 1: Write the failing tests** (in `test_coupling.py`), one assertion group per classification, using real `bigraph_schema.schema` constructors / `core.access` to build schemas:

```python
# update_mode parity with the behaviours wire_check.update_rule encodes today
assert coupling_of(Float()).update_mode == 'add'
assert coupling_of(Overwrite(Float())).update_mode == 'replace'
assert coupling_of(Const(Float())).update_mode == 'keep'
assert coupling_of(String()).update_mode == 'replace'
assert coupling_of(Boolean()).update_mode == 'replace'
assert coupling_of(Or(Boolean())).update_mode == 'or'      # and/xor analogous
assert coupling_of(ListSchema(Float())).update_mode == 'append'
assert coupling_of(SetSchema(Float())).update_mode == 'union'
assert coupling_of(Map(Float())).update_mode == 'merge'
assert coupling_of(CustomNode()).update_mode is None       # unjudged
# deferring wrappers are stripped
assert coupling_of(maybe(Overwrite(Float()))).update_mode == 'replace'
# dimension from _units
assert coupling_of(Float(_units='mg')).dimension == 'mg'
assert coupling_of(Float()).dimension is None               # '' → None
```

(Use the actual constructors/aliases the repo exposes; mirror the class set in `wire_check.update_rule`: `Overwrite, Quote, String, Path → replace`; `Const → keep`; `Or/And/Xor/Boolean`; `Number/Array → add`; `ListSchema → append`; `SetSchema → union`; `Map/Tree/dict → merge`.)

- [ ] **Step 2: Run tests — verify they fail** (`coupling` module missing).

Run: `pytest bigraph_schema/tests/test_coupling.py -v` — Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `coupling_of` in `bigraph_schema/coupling.py`.** Port `wire_check._unwrap` + `update_rule`'s isinstance ladder verbatim (same class → mode mapping) for `update_mode`; read `getattr(schema, '_units', '') or None` for `dimension`. Define the `Coupling` dataclass and `UPDATE_MODES`.

- [ ] **Step 4: Run tests — verify they pass.**

Run: `pytest bigraph_schema/tests/test_coupling.py -v` — Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add bigraph_schema/coupling.py bigraph_schema/tests/test_coupling.py
git commit -m "feat(coupling): coupling_of(schema) — public type→Coupling descriptor"
```

---

### Task 2: `couples(producer, store)` — the per-level decision

**Files:**
- Modify: `bigraph_schema/coupling.py`
- Test: `bigraph_schema/tests/test_coupling.py`

**Interfaces:**
- Consumes: `Coupling`, `coupling_of` (Task 1).
- Produces:
  - `@dataclass(frozen=True) class CoupleResult: ok: bool; reason: Optional[str]` (`reason` names the producer's declared mode and the store's applied mode, `None` when `ok`).
  - `couples(producer: Coupling, store: Coupling) -> CoupleResult`

- [ ] **Step 1: Write the failing tests.** Encode #319's per-level decision over descriptors:

```python
C = Coupling
# the shift: additive producer into a replace/keep store
assert couples(C('add', None),     C('replace', None)).ok is False
assert couples(C('add', None),     C('keep', None)).ok    is False
# same mode → fine
assert couples(C('add', None),     C('add', None)).ok     is True
assert couples(C('replace', None), C('replace', None)).ok is True
# producer states its own rule → honoured, never flagged (the #319 skip)
assert couples(C('replace', None), C('add', None)).ok     is True   # overwrite-output into additive store is safe
assert couples(C('keep', None),    C('add', None)).ok     is True
# unjudged either side → compatible (not judged)
assert couples(C(None, None),      C('replace', None)).ok is True
assert couples(C('add', None),     C(None, None)).ok      is True
# the store applies replace/keep is the only gate in Phase 1 (parity):
# an add producer into an or/and/xor store is NOT flagged in Phase 1
assert couples(C('add', None),     C('or', None)).ok      is True
# reason names both modes on a real shift
assert 'add' in couples(C('add', None), C('replace', None)).reason
```

- [ ] **Step 2: Run tests — verify they fail.**

Run: `pytest bigraph_schema/tests/test_coupling.py::test_couples -v` — Expected: FAIL (`couples` undefined).

- [ ] **Step 3: Implement `couples`.** The Phase-1 rule, mirroring `iter_shifts` at one level:
  - if `producer.update_mode in ('replace', 'keep')` → `ok=True` (the producer states its own rule);
  - if `producer.update_mode is None or store.update_mode is None` → `ok=True` (unjudged);
  - if `store.update_mode in ('replace', 'keep')` and `store.update_mode != producer.update_mode` → `ok=False`, reason `f"declares {producer.update_mode} ({_DESCRIBE...}) but the store {_DESCRIBE[store.update_mode]}"`;
  - else `ok=True`.
  (Dimension is ignored in Phase 1 — reserved for Phase 3.)

- [ ] **Step 4: Run tests — verify they pass.**

Run: `pytest bigraph_schema/tests/test_coupling.py::test_couples -v` — Expected: PASS.

- [ ] **Step 5: Commit.**

```bash
git add bigraph_schema/coupling.py bigraph_schema/tests/test_coupling.py
git commit -m "feat(coupling): couples(producer, store) — per-level update-mode compatibility"
```

---

### Task 3: Public export + full-suite parity

**Files:**
- Modify: `bigraph_schema/__init__.py`
- Test: `bigraph_schema/tests/test_coupling.py`

**Interfaces:**
- Produces: `from bigraph_schema import coupling_of, couples, Coupling, CoupleResult` importable.

- [ ] **Step 1: Write the failing test.**

```python
def test_public_exports():
    import bigraph_schema as bs
    assert all(hasattr(bs, n) for n in ('coupling_of', 'couples', 'Coupling', 'CoupleResult'))
```

- [ ] **Step 2: Run — verify it fails.** Run: `pytest bigraph_schema/tests/test_coupling.py::test_public_exports -v` — Expected: FAIL (AttributeError).

- [ ] **Step 3: Export** the four names from `bigraph_schema/__init__.py` (add to the existing export surface / `__all__` if present).

- [ ] **Step 4: Run the full suite + ruff — verify no regression.**

Run: `pytest bigraph_schema/ -q` (Expected: PASS, same as baseline) and `ruff check bigraph_schema/coupling.py bigraph_schema/tests/test_coupling.py` (Expected: clean).

- [ ] **Step 5: Commit.**

```bash
git add bigraph_schema/__init__.py bigraph_schema/tests/test_coupling.py
git commit -m "feat(coupling): export coupling_of/couples/Coupling/CoupleResult"
```

---

## Notes for the builder / downstream

- **Release gate:** after this merges, cut a bigraph-schema minor release (the usual `release.sh` flow); Phase 1b (process-bigraph) repoints `wire_check` onto `bigraph_schema.coupling` and `importorskip`s it until that release is on PyPI.
- **Left to the builder:** whether `CoupleResult.reason` reuses `_DESCRIBE` phrasings copied from `wire_check` or imports an equivalent; the exact `__all__` edit; test fixture style (constructors vs `core.access`), following the repo's existing `tests/` conventions.
