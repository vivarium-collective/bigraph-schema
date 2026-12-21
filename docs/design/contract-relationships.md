# Contract relationships — what a process contract can say, and where it lives

A process contract is a design-by-contract description of a process (a `ProcessContract`
on an edge). It answers four questions about the internal model it wraps:

- **What can it do?** — its guarantees (`ensures`).
- **When can it be used?** — its *domain of validity* (`requires` on parameters and inputs).
- **How well-founded is a guarantee?** — its confidence (the trust lattice).
- **What does it cost?** — its performance profile *(a proposed extension; see below)*.

This note maps those ideas onto the concrete contract structure so that adding a new
kind of relationship means filling a known slot, not inventing a shape.

## The structure

```
ProcessContract
├─ face: {inputs: {port: type}, outputs: {port: type}}   # the machine-CHECKED typed core
├─ descriptive (prose, not machine-checked):
│   summary, description, inputs, outputs, config, math, symbols, assumptions, references
└─ amendments: [...]                                      # a MONOTONE list (narrow | annotate)
      every declarative condition is a `narrow` amendment carrying
        detail['condition'] = {kind, name, expr, tol  (+ trust, proof)}
```

- `face` is the typed interface the type system checks directly.
- The descriptive fields are the documented meaning around that same interface — prose,
  not evaluated. (Note the deliberate split: `face['inputs']` maps a port to its *type*;
  `inputs` maps a port to its *prose semantics*.)
- `amendments` is where the checkable relationships live. `amend` is **monotone** — an
  amendment may only `narrow` (add a constraint) or `annotate` (add metadata), never
  relax — so a contract can only get stronger.

## The key decomposition

Every checkable relationship factors into three independent slots of one condition dict:

> **`expr`** (the relationship) × **`kind`** (when it applies) × **`trust` / `proof`** (how well-founded)

- **`expr`** is a `contract_expr` predicate: port/config/state paths (`inputs.x`,
  `outputs.y`, `config.k`, `state.s`), `.old`/`.new`, comparisons, `+ - * /`, the reducers
  `sum`/`min`/`max`/`abs`/`all`/`any`, and a bare `tol`. It is parsed at authoring time, so
  a typo fails then. This is the whole expressive surface for a relationship's content.
- **`kind` ∈ {`pre`, `post`, `validity`, `invariant`}** says *when* the relationship is
  asserted.
- **`trust` / `proof`** say *how well we know* the relationship holds.

Because of this factoring, most of the vocabulary needs no new structure — only the right
`kind` and an `expr`.

### requires vs ensures — the obligation/benefit asymmetry

| Concept | `kind` | Whose duty | Checked | Example `expr` |
|---|---|---|---|---|
| `requires` (input domain) | `pre` | caller | before update | `all(inputs.conc >= 0)` |
| `config_requires` (parameter domain of validity) | `validity` | caller (at build) | before construction | `0 < config.k_cat < 1e6` |
| `ensures` (output guarantee) | `post` | process | after update | `all(outputs.conc >= 0)` |
| `invariant` (preserved relationship) | `invariant` | process | across the step | `sum(state.n.new) == sum(state.n.old)` |

A **`requires`** is the caller's obligation — the *domain of validity* (a.k.a. applicability
domain / operating envelope). If it is false, it is misuse and the process promises
nothing. An **`ensures`** is the process's promise, owed only when the `requires` held; a
false `ensures` with a true `requires` means the process (or its axiom) is wrong.

This asymmetry is what makes composition work. Along a wire:

> **producer.`ensures` ⟹ consumer.`requires`**

A guarantee *discharges* a requirement. An undischarged requirement is pulled up to become
the composite's own `requires`; a satisfied one disappears. (See the discharge engine and
the derived composite contract.)

### The relationships, by category

- **Conservation / balance** — a reduced equality across ports or across `.old`/`.new`,
  within a tolerance. `kind = post` or `invariant`:
  - `sum(outputs.mass) == sum(inputs.mass)`
  - `abs(sum(outputs.m) - sum(inputs.m)) <= tol`  (float-safe; `tol` is the condition's own slot)
  - covers the linear first integrals: mass, moles, charge, energy, particle count.
- **Domain of validity** — box/range constraints. `validity` for parameters, `pre` for inputs:
  - `0 < config.k < 1e6`, `config.temperature >= 273`
  - `all(inputs.conc >= 0)`, `inputs.glucose <= 20   # fit validated only to 20 mM`
- **Output guarantees beyond conservation** — `kind = post`:
  - sign / non-negativity: `all(outputs.conc >= 0)`
  - bounds: `outputs.fraction <= 1`
  - monotonicity / directionality: `outputs.biomass.new >= outputs.biomass.old`
  - relational: `outputs.a <= outputs.b`, residuals: `abs(S_dot_v) <= tol`

### Confidence — the trust lattice

Every `ensures` (and `invariant`) carries, in the same condition dict, how well-founded it
is:

```
proven (Kani/Creusot)  >  runtime-checked  >  empirically-validated (study Tests)  >  axiom
```

`trust` names the level and `proof` points at the evidence (a proof artifact, a checker, a
study). A composite's derived guarantee inherits the **minimum trust along its dataflow**,
so the surfaced contract shows how trustworthy a guarantee is and which leaf to harden to
raise it. Trust qualifies a *guarantee*; a `requires` is just a gate and carries none.

> **Quantitative confidence** needs no new structure: the condition dict is open, so the
> `empirically-validated` level can carry
> `detail['condition']['validation'] = {metric: 'RMSE', value: 0.03, dataset: <ref>}`
> alongside `trust`/`proof`.

## Two levels

All of the above are authored at the **leaf** — each edge's `ProcessContract`. Layer 2
*derives* the composite-level contract,
`CompositeContract(requires, ensures, frame, invariants, obligations)`:

- leaf `pre`/`validity` → pulled up into the composite's `requires` (undischarged ones),
- leaf `post` → `meet`-combined (weakest common guarantee) into the composite's `ensures`,
- leaf `invariant` → promoted only if **every** writer of the store preserves it,
- everything a wire discharges disappears; everything it can't becomes an `obligation`.

So a relationship authored once at a leaf propagates to the whole-composite statement
automatically.

## The one genuine gap — performance cost

Performance cost (algorithmic complexity, per-step wall-time, scaling in state size,
memory, GIL-release / parallelizability) is **not** a truth-valued relationship — it has no
`expr` to evaluate — so it does not fit the condition list. It also *composes differently*:
`ensures` **discharge** along a wire, whereas cost **sums** along the dataflow. That
different algebra is why it wants its own slot.

Two options, in increasing weight:

1. **An `annotate` amendment** (preferred — reuses existing machinery, since `amend`
   already allows `annotate`):
   ```python
   detail['cost'] = {
       'complexity': 'O(n_species**2)',   # symbolic scaling
       'per_step_seconds': 0.012,         # measured/estimated wall time
       'scales_with': 'state.species',    # the dimension that drives it
       'parallelizable': True,
       'releases_gil': True,
   }
   ```
2. A dedicated top-level `cost` field on `ProcessContract`, parallel to `math`/`assumptions`.

In the derivation, a composite's cost is the **sum** (or schedule-aware roll-up) of its
edges' costs — `CompositeContract.cost` — rather than a discharge. This is the clean
next extension; it is deliberately kept out of `requires`/`ensures` because it answers
"what does it cost," not "what is true."

## Summary

| Idea | In the structure today? | Where |
|---|---|---|
| requires / ensures asymmetry | yes | condition `kind` (`pre`/`validity` vs `post`) |
| conservation / balance | yes | `post`/`invariant` condition, `expr` + `tol` |
| domain of validity (applicability domain) | yes | `validity` (params) + `pre` (inputs) conditions |
| output bounds / sign / monotonicity | yes | `post` conditions |
| confidence (ordinal) | yes | `trust` / `proof` on the condition |
| quantitative confidence | one open-dict key | `detail['condition']['validation']` |
| **performance cost** | **no — proposed** | **`annotate` amendment `detail['cost']`, summed in the derivation** |
