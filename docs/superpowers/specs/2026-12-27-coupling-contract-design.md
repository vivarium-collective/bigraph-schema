# The coupling contract: wire-boundary apply-semantics as its inferred first slice

**Status:** Design (approach B + fold-into-`coupling` approved 2026-12-27) · **Date:**
2026-12-27 · **Repos:** bigraph-schema (`contract`, `contract_discharge`, type→descriptor
API) + process-bigraph (`contract_wiring`, `wire_check`, `contract_runtime`) ·
**First consumer:** any multi-process composite that shares a store across ports with
different update semantics (the `#319` hazard) + the contracts tutorials.

## Intent and why

process-bigraph #319 (merged, off-by-default) ships a detector for a silent-correctness
hazard: **a store has one type, shared by every port wired to it.** If any one port declares
`overwrite[float]` — even a read-only monitor — the store resolves to `overwrite[float]`,
and a *different* process returning an additive delta through a plain `float` port has that
delta **silently replaced** instead of added. Nothing raises; the trajectory is wrong. The
detector (`wire_check.py`; the `check_wires` setting, `off`/`record`/`raise`) models what
`apply` actually does and flags the producer whose updates the store would reinterpret.

Separately, the ecosystem has a mature **requires/ensures contract system** (bs
`contract`/`contract_discharge`, pb `contract_wiring`/`contract_runtime`; released
bs 1.10.0 / pb 1.12.0): a **condition** = `expr(what) × kind(when) × trust/proof` (`kinds =
{pre, post, invariant, validity}`; `trust = axiom < validated < runtime_checked < proven`);
`contract_wiring.audit_composite` groups ports **per shared store** into producers (`post`)
and consumers (`pre`) and discharges **producer ⟹ consumer** via `contract_discharge.implies`
(interval + linear reasoning), classifying each undischarged obligation as
`composition_error` / `composite_precondition` / `unfed_input`; a **derived composite
contract** (`describe_contract()`); **runtime enforcement** (`contract_runtime`, env
`VIVARIUM_WORKBENCH_CONTRACTS=off|observe|enforce`); a **trust lattice**; and **MCP**
surfacing. Cost was folded in (#222/#223) as a non-truth-valued axis (summed, not
discharged).

**The system already reserved a slot for this.** `ProcessContract` declares, but reads
nowhere today:

```python
# Optional per-direction/port scientific coupling declaration, audited at wiring
# (quantity/basis/frame/axes/domain and the update mode). Empty by default…
coupling: dict = field(default_factory=dict)
```

That is precisely this problem's shape: a **per-port, wiring-audited coupling declaration**
whose named dimensions include **the update mode** (#319's merge rule). The wire-semantics
hazard is the same *shape* as a contract obligation — a producer-side property must entail a
consumer/store-side property, per shared store — but a different *kind* of fact: a property
of a port's **type**, not a value predicate like `sum(x) >= 0`.

**This design implements the `coupling` axis, with its inferable dimensions first.** Rather
than a standalone linter or a parallel "third axis," apply-semantics (**update mode** +
**dimension/units**) becomes the **automatically-inferred first slice of the reserved
`coupling` contract**, discharged producer ⟹ store per shared store through the same
`audit_composite` spine, and surfaced through the same report, derived contract, runtime
modes, trust lattice, and MCP. #319's `wire_check` becomes the kernel of the inferred
update-mode dimension. The remaining coupling dimensions (quantity / basis / frame / axes /
domain) — which a type cannot reveal — become the **named, authored future of the same
axis**.

## Goals

- **Implement the `coupling` axis**, discharged at wiring alongside value (requires/ensures)
  and cost, one shared audit spine and surface.
- **Infer its first slice from types** — update mode + units — with **zero authoring
  burden**; auto-extracted during the per-store grouping `audit_composite` already does.
- **Author the rest, reconciled.** An authored `coupling` entry supplies the non-inferable
  dimensions and may refine an inferred one; where authored and inferred both speak to a
  dimension they must agree (a conflict is a `composition_error`), inferred is the default
  floor.
- **Subsume #319.** `wire_check`'s kernel becomes the update-mode relation; `check_wires`
  becomes a thin facade over the unified audit; its detection is unchanged in Phase 1.
- **Close the uncovered contexts** as the axis matures: the units one-sided passthrough,
  container/nested mismatches, and processes added by **structural updates**.

## Non-goals

- **Not** touching `realize`/type-resolution to *prevent* the coercion at its source
  (approach C, deferred — this design does not preclude it).
- **Not** an SMT solver or general type theory — the coupling discharge is a small decidable
  relation over a closed descriptor plus the existing pint converter.
- **Not** changing the value-predicate engine (`implies`) or the cost path.
- **Not** building the non-inferable coupling dimensions (quantity/basis/frame/axes/domain)
  now — only reserving their place in the data model.

## Anti-goals (a failure even if it technically works)

- **Soundness regression.** A false "compatible" — silently clearing a real shift — is a bug
  and must never happen. A false "incompatible" is acceptable: reported, never fatal by
  default.
- **Contaminating the value engine** (approach A) — `implies()` stays value-only; the
  coupling relation is separate.
- **Re-flagging what core already fixes.** bigraph-schema's core already converts compatible
  units on the wire; the audit must not report those as mismatches.
- **Breaking existing callers** — value discharge, `check_wires`, runtime modes behave as
  before.

## Approaches considered

- **A — force coupling into the value-predicate engine** (represent "additive" as a
  `contract_expr` predicate discharged by `implies`). Contorts the one clean part of the
  system; a merge rule is a type property, not a value predicate. Rejected.
- **B — coupling as a sibling axis: same discharge *shape* (producer ⟹ store per store), its
  own discharge *relation*** (**chosen**). Reuses the `audit_composite` spine; the per-store
  discharge dispatches on axis — value → `implies`, coupling → a type-compatibility relation
  whose kernel is #319's logic plus the pint converter. One audit, report, runtime, trust.
- **C — reframe the store's resolved type as a foundational apply-contract**, value
  conditions atop, pushed into `realize` so an incompatible store refuses to form. Cleanest
  theory, biggest change; drifts to "prevent at source." Deferred; B does not preclude it.

## The design (B, implementing `coupling`)

### 1. Coupling descriptor — the inferable "what"

A small **closed, plain-data** descriptor of a type's coupling, computed from a schema:

```
Coupling = { update_mode, dimension, ... }   # a plain dict — the shape ProcessContract.coupling holds
  update_mode ∈ { add, replace, keep, or, and, xor, container(inner: Coupling), none }
  dimension   = the type's `_units` string, or None
  # quantity / basis / frame / axes / domain: authored-only for now; reserved keys, unset by inference
```

`update_mode` generalizes `wire_check.update_rule` (already `add`/`replace`/`keep`/
`or`/`and`/`xor`/`None`) by recursing containers on their inner type. `dimension` reads the
existing `_units` declaration core already uses. **bigraph-schema owns the type system, so
it owns `coupling_of(schema) -> Coupling`** — the public "coupling of a schema" API that
#319's review wanted (today `wire_check` drives `isinstance` against bs-**internal** classes,
so a future rename silently degrades detection to a false negative).

### 2. Inferred, authored, and their reconciliation

- **Inferred** coupling (update_mode + dimension) is derived from each port's type during the
  per-store grouping `audit_composite` already performs — no authoring, no `narrow_condition`
  calls.
- **Authored** coupling lives in `ProcessContract.coupling[direction][port]` (the reserved
  field), supplying non-inferable dimensions and optionally refining an inferred one.
- **Reconciliation** (per port, before the wiring discharge): the *effective* coupling is the
  authored entry overlaid on the inferred one, but a dimension present in **both** must
  **agree** — a disagreement (e.g. authored `update_mode: add` on a port whose type infers
  `replace`) is a `composition_error`, surfaced like any other. Inference is the default
  floor; authoring narrows, never silently contradicts.

### 3. Axis-dispatched discharge — truth-valued, it *discharges* (not summed)

Coupling is truth-valued (compatible / not, per store), so it travels the **discharge** path,
not cost's summed path; cost was cited only as precedent that non-value axes exist. The
per-store discharge in `audit_composite` dispatches per obligation on its axis:

- **value** → `contract_discharge.implies` — unchanged.
- **coupling** → **`couples(producer_coupling, store_coupling) -> ok | reason`**, a pure
  relation over **descriptors** (plain data, not schema objects — so bs's discharge engine
  stays pure, exactly as it already reasons over expr-strings):
  - **update mode:** the **producer apply-claim = the output port's *own* declared mode**; the
    **store requirement = the store's *resolved* mode** (the join of all wired ports). Holds
    iff the resolved mode **preserves** the producer's own mode, per a small preservation
    table seeded by #319. *This reproduces #319's sound asymmetry exactly:* only output ports
    are producers; and because the resolved mode already absorbs any `overwrite` output (the
    store "takes the wrapper"), an `overwrite` output into an otherwise-additive store sees
    `resolved == producer-own == replace` → compatible, correctly unflagged. An additive
    output into a store some monitor forced to `replace` sees `resolved=replace ≠ own=add` →
    flagged.
  - **dimension:** core **already** converts compatible units on the wire and raises on
    incompatible ones — those are **not** hazards and must **not** be re-flagged. The only
    residual silent gap is the **one-sided passthrough** (`_compute_unit_scale` returns 1.0
    when exactly one side declares a unit). `couples` flags only that case, over **declared**
    units.

  A failed `couples` → the same `composition_error` outcome, with a human message in
  `wire_check`'s current style (optionally a finer `coupling_shift` sub-reason).

`couples` returns "compatible" only when preservation is **provable** from the descriptors;
anything unprovable is reported, never cleared.

### 4. Module seam (bs pure, pb sees schemas)

bigraph-schema exposes two pure functions: `coupling_of(schema) -> Coupling` (schema → data)
and `couples(Coupling, Coupling) -> ok|reason` (data → verdict). process-bigraph's
`contract_wiring._extract` computes each port's `Coupling` (via `core.traverse` for the
resolved store type), applies the authored-overlay reconciliation (§2), and calls `couples`,
folding verdicts into the returned `WiringReport`. Descriptors cross the repo seam as
**plain data**, so `contract_discharge`/`audit_wiring` keep their pure-expr contract; the
release-gating is the usual one (the bs API ships in a release before pb consumes it,
`importorskip` until then).

### 5. Surface and lifecycle reuse

- **WiringReport** gains coupling obligations next to value ones (same `composition_error`
  vocabulary).
- **`describe_contract()`** reports each store's resolved coupling as a derived guarantee.
- **Runtime:** coupling is fixed at build time until a **structural** update, so the "runtime"
  check is re-running the coupling audit on the structural-apply hook `contract_runtime`
  already has; `off`/`observe`/`enforce` map onto `check_wires`' `off`/`record`/`raise`.
- **MCP `describe_process`** surfaces per-port coupling.
- **Trust:** an inferred coupling fact is structural (the type is the evidence) → trust
  `validated`. The coupling axis carries its **own** floor, separate from the value
  `trust_floor`, so a derived structural coupling fact does **not** lower a composite's
  value-contract credited trust. An authored coupling dimension carries the trust its author
  states (default `axiom`).

### 6. Subsuming #319

`wire_check.update_rule`/`iter_shifts` become the update-mode kernel of `couples`.
`check_wires(composite, mode)` becomes a **thin facade** running the coupling-axis audit and
mapping results back to `WireShift`/its modes — existing callers and tests unchanged.

### 7. Phasing

1. **Phase 1 — the `coupling` axis + update-mode discharge, strictly subsuming #319
   (behavior-preserving).** Detection is **bit-identical** to #319 (its tests pass
   unchanged); what changes is that it now flows through `audit_composite` / WiringReport /
   `describe_contract` as the `coupling` axis, bs gains `coupling_of`/`couples`, and the
   authored-`coupling` reconciliation (§2) lands. New *detections* (below) are deferred out
   of this phase to keep the facade honest.
2. **Phase 2 — widen update-mode coverage:** the `add → boolean` and `add → container` cases
   the current `replace`/`keep` gate skips, via the preservation table + container recursion
   — each a genuine new detection with its own soundness review.
3. **Phase 3 — dimension (units) one-sided-passthrough flag**, reusing the pint machinery and
   *not* re-flagging core-converted pairs. (Small — a sub-check, not a large phase.)
4. **Phase 4 — structural re-check:** re-run the coupling audit on the structural-apply hook
   so processes added by a structural update (e.g. division daughters) are covered.

Each phase is TDD'd and fresh-review'd for soundness (adversarial "stays-flagged" /
"stays-discharged" probes + #319's run-it-twice semantic tests) and cross-repo release-gated
as the prior contract layers were.

## Decisions resolved (from the builder review)

- **Module seam** → §4: descriptors are plain data; bs stays pure; pb sees schemas.
- **`coupling` field** → the design *is* its implementation (approved); §1–§2.
- **Axis plumbing** → §3: coupling is truth-valued and *discharges* (own relation `couples`),
  it does **not** follow cost's summed path.
- **Phase 1 scope** → §7: strictly behavior-preserving; widening deferred to Phases 2–4.
- **#319 asymmetry** → §3: producer = port's own mode, requirement = store's resolved mode;
  reproduces #319's quiet, sound asymmetry.
- **Units scope** → §3/§7: only the one-sided-passthrough gap (core handles the rest); must
  not re-flag convertible pairs.
- **Trust level** → §5: inferred coupling = `validated`, on a per-axis floor separate from the
  value `trust_floor`.

## What's left to the builder

- The exact **preservation table** over the closed update-mode set (seeded by `wire_check`'s
  `replace`/`keep` gate and its `_unwrap` treatment of deferring wrappers).
- Whether coupling obligations **reuse `composition_error`** or get a distinct
  `coupling_shift` obligation type in the WiringReport.
- The authored-`coupling` entry's concrete schema (keys per dimension) beyond `update_mode`/
  `dimension` — only the two inferred keys are exercised now; the rest are reserved.
- Test layout mirroring the existing contract layers (per-repo TDD, paired-env integration,
  adversarial soundness probes).

## Phase 3 — units, as built (2026-12-27; corrects a design assumption)

An empirical probe (unit wirings built as real composites + direct `_compute_unit_scale`
calls) **falsified this design's assumption that "core raises on incompatible units."** It does
not: both wire-scale sites (`_collect_view_scales`, `precompile_project`) wrap
`_compute_unit_scale` in `except Exception: 1.0`, so a pint `DimensionalityError` (e.g.
`fg → mol`) is **swallowed to scale 1.0** and the composite runs silently with a wrong value —
the same silent failure as the one-sided passthrough. Only *compatible* units (`mg → g`) get a
real conversion. So the units gap is broader than "one-sided," and the incompatible case is the
safest, highest-value thing to flag (dimensionally impossible, zero false positives).

Phase 3 was therefore built as **two complementary layers** (user-approved scope), with the
division of labour sharpened by a fresh-review pass (below):

- **3b — core fix (always-on, scoped to `DimensionalityError`).** `_compute_unit_scale`'s two
  wire-scale sites (`_collect_view_scales`, `precompile_project`) re-raise `DimensionalityError`
  instead of swallowing it to 1.0; **and the precompile wrappers that call them
  (`precompile_view`, `precompile_link`) re-raise it too**, so it is not re-swallowed by their
  broad `except Exception: return None` fallback. The result: a composite wiring dimensionally-
  incompatible units (`fg → mol`) fails to **build** (the error surfaces through `_compile_links`)
  rather than running silently with a wrong magnitude. Benign exceptions (unparseable units,
  traversal misses) still fall back to 1.0. Behavior-changing by design — such a composite was
  already producing wrong numbers.
- **3a — static audit (advisory, additive).** `couples` gains a **dimension axis**, judged
  independent of update mode: it flags **one-sided declared units** (the case 3b leaves as a
  benign 1.0 passthrough, so only the audit catches it). It also judges incompatible units for
  kernel completeness and defense-in-depth, but in practice 3b blocks an incompatible composite
  at build, so the audit only ever *reaches* the one-sided case on a buildable composite.
  `dimensionless` on either side is **not** a shift (core short-circuits it to 1.0; flagging it
  would disagree with core and 3b). Unknown/unparseable unit strings are not judged here (the
  face audit's `bad_units`). `wire_check` surfaces shifts through the existing `check_wires`
  `off`/`record`/`raise` modes.

**Review-driven corrections (applied):** (1) the first 3b cut re-raised only at the inner scale
sites, where the error was re-swallowed by `precompile_view`/`precompile_link` — leaving 3b inert
end-to-end; the fix threads the re-raise through both wrappers, verified by a `Composite`-level
test (not just the inner methods). (2) the dimension axis initially flagged `dimensionless` as a
shift (it sent `dimensionless` to pint, which raised) — corrected to mirror core's short-circuit.

Deferred: Phase 4 (structural re-check); the positive per-store resolved-coupling *guarantee*
surface; the own-rule producer still short-circuits the dimension axis (harmless in practice —
`coupling_of` of a wrapper carries no `_units`); a units-driven shift that coincides with a
`replace`/`keep`/`combine` leaf renders with the mode, not the units (near-unreachable).
