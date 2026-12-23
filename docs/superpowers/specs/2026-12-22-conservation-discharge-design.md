# Conservation discharge: letting multi-store linear relations reach the audit

**Status:** Phase 1 implemented (approved) · **Date:** 2026-12-22 · **Repo:** bigraph-schema
(reasoner: `contract_discharge`) + process-bigraph (extraction: `contract_wiring`) ·
**First consumer:** the viva contracts tutorials + any conservation-bearing composite

> **Phase 1 built** (approved 2026-12-22): the `LinearAtom` + sound linear route in
> `implies` ship in bigraph-schema **#226**; the multi-store extraction + conservation
> surfacing on the derived contract ship in process-bigraph **#305**. A conservation
> *ensures* now surfaces on a composite's outer ports and a conservation *requires*
> discharges against a matching ensures. **Decision (2026-12-22): stop at Phase 1.**
> Phases 2 (difference constraints / DBM across stores) and 3 (general linear combinations)
> are **deferred, not planned** — kept below as the design of record should the need arise.

## Intent and why

Today the wire-discharge engine is **strictly per-store**. `audit_wiring` discharges a
consumer's `requires` against a producer's `ensures` only after both have been *restricted*
to a single shared store (`outputs.<p>` / `inputs.<c>` rewritten to the same store var).
The restriction is sound but it **silently drops any condition that references more than one
port** — which is exactly the shape a *conservation law* takes.

Concretely, the canonical conservation ensures

```python
"outputs.a + outputs.b == 0"          # whatever leaves a enters b
```

touches two ports (`a`, `b`). `contract_wiring._restrict` keeps a condition only when it
references *exactly one* wired port, so this condition never becomes a store obligation and
never reaches `contract_discharge`. It is therefore **only ever checked at runtime**
(`VIVARIUM_WORKBENCH_CONTRACTS=observe|enforce`), never discharged statically.

This surprised us while extending the discharge engine (Tier-A reducer algebra, PR #224):
a difference-bound (DBM) or octagon fragment added to `implies()` would not help, because
multi-store conditions **never reach `implies()`**. Making conservation *statically
discharge* is an **architectural** change to the extraction + the atom model, not a drop-in
sound fragment. This spec scopes that change so we can decide whether the value justifies
it, and in what order to build it.

## Goals

- Let a condition that relates **several stores linearly** (`Σ cᵢ·reducer(pathᵢ) OP bound`,
  including the conservation equality `… == 0`) participate in the static audit.
- Preserve the cardinal rule **sound, not complete**: a false "discharged" is the only
  unacceptable outcome. Anything the fragment cannot prove stays *undischarged*, with a
  reason — never assumed.
- No general SMT solver and no heavy dependency: soundness by construction over a small,
  decidable linear fragment (difference constraints / rational linear combinations).
- Keep everything **additive**: contracts that declare no linear relation behave exactly as
  today; runtime enforcement is unchanged.

## Non-goals

- Full linear programming / SMT, nonlinear relations, or quantifier alternation.
- Changing runtime enforcement (`contract_runtime` stays pre/post, value-checked).
- Discharging relations whose port→store mapping is ambiguous (those stay skipped — sound).

## Why it's dropped today (the two seams)

1. **Atom model** — `contract_discharge.as_atom` only recognizes `reducer(path) OP literal`
   (reducer ∈ {None, sum, min, max, abs} or an `all`/`any` wrapper). A sum-of-ports
   (`a + b`) parses as a `bin` node and yields `None`.
2. **Extraction** — `contract_wiring._restrict` admits a condition to a store only when it
   maps to exactly one wired port; a two-port condition returns no single store and is
   skipped (see `_extract`, the `pre`/`post` loops).

Both are deliberately conservative. The change is to *add* a multi-store path through both,
not to loosen the single-store path.

## Proposed architecture

### 1. A linear atom (bigraph-schema `contract_discharge`)

Introduce a `LinearAtom`: an affine combination over one-or-more `(reducer, store-path)`
terms with a comparison to a numeric bound,

```
Σ  cᵢ · reducer(pathᵢ)   OP   bound          cᵢ ∈ ℚ,  OP ∈ {<=, <, >=, >, ==}
```

`as_linear_atom(expr)` normalizes a `cmp` whose sides are affine over paths and literals
(moving everything to one side; folding constants into `bound`). The existing single-atom
path stays as the common special case (one term, coefficient 1).

### 2. A sound linear reasoner (bigraph-schema `contract_discharge`)

`linear_implies(producer_atoms, consumer_atom)` decides entailment over the linear fragment:

- **Difference constraints** (`x − y OP c`): a DBM / Bellman-Ford closure — sound and
  decidable; discharges the `out <= in` class and transitive chains.
- **Equality combinations** (conservation, `Σ cᵢ·xᵢ == 0`): Gaussian elimination over the
  producers' equalities to test whether the consumer's relation is a linear consequence.
- Falls back to the existing interval/identity/Tier-A reasoning for single-term atoms.

Soundness guards carry over from Tier-A: `min`/`max` over a possibly-empty sequence stay
undischarged; a reducer term is only combined when its emptiness semantics are safe.

**As built (Phase 1, #226):** no separate `linear_implies` and no DBM/Gaussian — the linear
route lives inside `implies()` and discharges when producer and consumer normalize to the
**same** canonical term vector (`combo`, leading coefficient 1) with an interval-subset bound.
That covers conservation *equalities* and tolerant bands around them; the DBM and
equality-combination reasoners above are the deferred Phase 2/3 extensions.

### 3. Multi-store extraction (process-bigraph `contract_wiring`)

`_extract` keeps a multi-port condition when **every** referenced port maps to exactly one
wired store (else still skip — sound). It is stored as a `LinearAtom` keyed by the *set* of
stores it touches. `audit_wiring` groups obligations by store-set (the single-store case is
the 1-element set), and discharges each consumer linear-require against the producers'
linear-ensures via `linear_implies`.

### 4. Surfacing (process-bigraph `CompositeContract`)

`derive_composite_contract` already carries `invariants` and `obligations`; add linear
relations to `requires`/`ensures`/`invariants` in their outer-rewritten form, and a new
`invariant_not_preserved`-style obligation for a conservation law some writer breaks.

## Phasing (each shippable, TDD, with adversarial soundness probes)

- **Phase 1 — edge-internal conservation as a first-class fact. ✅ DONE (#226 + #305).**
  A multi-port relation (`outputs.a + outputs.b == 0`) is admitted to the audit keyed by its
  store-set, surfaced on the derived contract's outer ports, and discharged against a matching
  consumer requires. Turns NB12/NB13's Pump conservation from runtime-only into a *declared,
  statically-surfaced* guarantee.
- **Phase 2 — difference constraints across stores (DBM). _Deferred, not planned._** `out <= in`
  and transitive chains; the classic sound+decidable fragment. Reopen only on demonstrated need.
- **Phase 3 — general linear/equality combinations across edges. _Deferred, not planned._**
  Conservation as a linear consequence of several producers' equalities. Highest complexity.

## Alternatives considered

- **Keep conservation runtime-only (status quo).** Cheap, already works, already honest
  (NB13 shows it). The baseline we must beat: the static win is "catch the mismatch before a
  run," which matters most in CI / composition review.
- **A lemma library for specific conservation patterns** (via the existing
  `register_lemma` hook). Narrower and simpler, but lemmas in the audit only ever see
  *restricted single-store* atoms, so they cannot recover a dropped multi-store condition —
  the extraction change (§3) is required regardless.
- **Full SMT (z3).** Rejected: a heavy dependency and soundness-by-trust rather than
  soundness-by-construction; contrary to the engine's "small sound fragment" design.

## Decision (resolved 2026-12-22)

1. **Yes** — the static win (catch a conservation mismatch before a run / in composition
   review, and declare the law on the composite's contract) is worth the extraction change.
2. **Phase 1 only, and stop there.** Phase 1 is built (#226 + #305); the Phase 2 DBM fragment
   and Phase 3 general-linear reasoner are deferred and not planned — reopen on real need.

## Validation / first consumer

A contracts-tutorial section (or an NB13 follow-up cell) plus a test composite whose
conservation obligation **statically discharges** — paired, as always, with an adversarial
case that must stay *undischarged*.

## Related

- Tier-A reducer algebra: bigraph-schema PR #224 (`feat/discharge-tier-a`).
- Runtime enforcement: `process_bigraph/contract_runtime.py` (pre/post only).
- Prior layer plans: `docs/superpowers/plans/2026-12-21-contract-discharge-layer1a.md`.
