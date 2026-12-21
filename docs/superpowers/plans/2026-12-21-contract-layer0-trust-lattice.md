# Contract Layer 0 — trust lattice + requires/ensures ergonomics Implementation Plan

> **For agentic workers:** executed inline (Native) with TDD. Steps use checkbox syntax.

**Goal:** Turn the pilot's ad-hoc `trust`/`proof` Step dict into a first-class, audited primitive on bigraph-schema's `ProcessContract`, by adding a trust lattice to the existing conditions model and ergonomic `requires`/`ensures`/`config_requires`/`invariant` authoring.

**Architecture:** DRY onto what `origin/main` (v1.9.1) already has. `ProcessContract` carries conditions as `narrow` amendments (`detail['condition'] = {kind, name, expr, tol}`, `kind ∈ {invariant, pre, post, validity}`), authored via `narrow_condition`, read via `conditions(kind)`, audited by `contract_audit.audit_face`. The design's vocabulary maps on: `requires→pre`, `ensures→post`, `config_requires→validity`, `invariants→invariant`. The one genuinely missing piece is a **trust lattice** on a condition's guarantee. `.old`/`.new` already parse as ordinary path segments and `audit_face` validates the port from `path[1]`, so they need only a pinning test + a doc line.

**Tech Stack:** Python, dataclasses, stdlib `ast` (existing `contract_expr`), pytest.

**Spec:** `/private/tmp/claude-502/s/349467831413/scratchpad/2026-12-21-process-contract-requires-ensures-design.md` (Layer 0 §116; trust lattice §366–378; D2 authored-as-axiom §436).

## Global Constraints
- Additive and back-compatible: a contract/condition authored without trust keeps working; existing tests stay green. Default trust for a hand-authored condition = `axiom` (per design D2).
- Trust lattice order (low→high): `axiom < validated < runtime_checked < proven`.
- Honesty guardrail: `trust == "proven"` is malformed without a non-empty `proof` reference.
- Pure: no module runs a process; audit never raises on well-formed-but-incomplete input.
- No AI attribution on commits.

## Review Focus
- A condition claiming `trust=proven` with no `proof` must be an audit **error**, not silently accepted (the whole point is honesty). — Task 3 test.
- An unknown trust string must be rejected at authoring, like a bad expr is. — Task 1 test.
- `.old`/`.new` paths (`outputs.x.new`, `inputs.x.old`) must parse AND audit clean (port resolved from `path[1]`, trailing segment ignored). — Task 3 test.
- Back-compat: `narrow_condition(c, 'post', expr)` with no trust still produces a usable condition (trust defaults to `axiom`) and existing `conditions()`/audit behavior is unchanged. — Task 1 test.
- `ensures`/`requires` readers must not confuse kinds (an `ensures` must never return a `pre`). — Task 2 test.

---

### Task 1: Trust lattice on conditions

**Files:**
- Modify: `bigraph_schema/contract.py` (add `TRUST_LEVELS`, `trust_rank`; extend `narrow_condition`)
- Test: `tests/test_contract_predicates.py`

**Interfaces:**
- Produces: `TRUST_LEVELS: tuple` (low→high), `trust_rank(level: str) -> int`, and `narrow_condition(contract, kind, expr, *, name=None, tol=0.0, trust="axiom", proof=None)` storing `trust`/`proof` in the condition dict.

- [ ] **Step 1 (RED):** test `narrow_condition` rejects an unknown trust; test default trust is `axiom`; test `trust="proven"` without `proof` raises; test `trust="proven", proof="kani:x"` stores both. Run → FAIL (TypeError: unexpected kwarg `trust`).
- [ ] **Step 2 (GREEN):** add `TRUST_LEVELS = ("axiom", "validated", "runtime_checked", "proven")`, `trust_rank`, extend `narrow_condition` signature + validation (unknown trust → ValueError; proven-without-proof → ValueError) + store `trust`/`proof` in the condition dict (omit `proof` key when None). Run → PASS.
- [ ] **Step 3:** full `pytest tests/test_contract_predicates.py tests/test_process_contract.py` green. Commit.

### Task 2: requires / ensures / config_requires / invariant ergonomics

**Files:**
- Modify: `bigraph_schema/contract.py` (four thin authoring helpers + kind-filtered readers)
- Test: `tests/test_contract_predicates.py`

**Interfaces:**
- Consumes: Task 1's `narrow_condition`.
- Produces: `requires(contract, expr, **kw)` → `narrow_condition(kind='pre')`; `ensures(...)` → `post`; `config_requires(...)` → `validity`; `invariant(...)` → `invariant`. Each passes `trust`/`proof`/`name`/`tol` through. Plus readers `ProcessContract.requires_conditions()`/`.ensures_conditions()` returning `conditions('pre')`/`conditions('post')`.

- [ ] **Step 1 (RED):** test `ensures(c, "sum(outputs.x.new) == sum(inputs.x.old)", trust="proven", proof="kani:k")` yields one `post` condition with that trust; test `requires_conditions()` returns only `pre`, `ensures_conditions()` only `post`; test `config_requires` yields a `validity` condition. Run → FAIL (NameError).
- [ ] **Step 2 (GREEN):** implement the four helpers + two readers. Run → PASS.
- [ ] **Step 3:** full `pytest tests/test_contract_predicates.py` green. Commit.

### Task 3: audit surfaces trust + honesty guardrail + .old/.new

**Files:**
- Modify: `bigraph_schema/contract_audit.py` (proof guardrail in `audit_face`; trust summary in `audit_contract`)
- Modify: `bigraph_schema/contract.py` (document `.old`/`.new` convention in module/`ProcessContract` docstring)
- Test: `tests/test_contract_audit.py`

**Interfaces:**
- Consumes: condition dicts carrying `trust`/`proof` (Task 1).
- Produces: `audit_face` emits `Finding('error', 'unsubstantiated_proof', ...)` for a condition with `trust=='proven'` and no `proof`; `AuditReport` carries a `trust_floor` (min `trust_rank` over post/invariant conditions, or None).

- [ ] **Step 1 (RED):** test a proven-without-proof condition audits to an error with code `unsubstantiated_proof`; test a well-formed proven+proof condition audits clean and `report.trust_floor` reflects it; test `ensures(c, "outputs.counts.new >= 0")` + an `inputs.counts.old` reference audit with no `unknown_port` finding. Run → FAIL.
- [ ] **Step 2 (GREEN):** add the guardrail to `audit_face`; compute `trust_floor` in `audit_contract` (extend `AuditReport` with `trust_floor: int | None = None`); add the `.old`/`.new` doc line. Run → PASS.
- [ ] **Step 3:** full `pytest tests/` green. Commit.
