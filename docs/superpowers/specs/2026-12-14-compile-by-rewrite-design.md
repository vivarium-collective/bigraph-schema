# Compile-by-rewrite: a shareable actor library → executable composites, within the formalism

**Status:** design, awaiting approval · **Date:** 2026-12-14 · **Repo:** bigraph-schema
(core capability) · **First consumer:** viva-multicell-blueprint

## Intent and why

We want people to compose a simulation from a **public library of reusable
"actors"** — cell types, tissue types — and have that composition **compile to
something executable**, with the whole thing living **inside the process-bigraph
formalism** rather than in a bespoke compiler written alongside it.

Today `viva-multicell-blueprint` already does actor → executable, but as a
pipeline of ordinary Python: `actors/compile.py` merges actor content into a flat
"blueprint", then `compile/to_cpm.py` emits a process-bigraph composite. It works,
but the transformation is hand-written code outside the formalism — there is
nothing bigraph-theoretic about it, so it can't be shared, composed, or reasoned
about as a bigraph operation.

The insight driving this design: **a bigraph plus a set of reaction (rewrite)
rules is a Bigraphical Reactive System (BRS)**, and compilation is naturally a
rewrite. So:

- **Actors are bigraph-schema types** (A). A public library is a registry of these
  types: `cell_type`, `tissue_type`, and the capability types they carry
  (`adheres`, `secretes`, `chemotaxis`, …).
- **You compose actors natively as a process-bigraph** (B): a ground bigraph whose
  nodes are those types, nested via the place graph (cells inside tissues), wired
  via the link graph.
- **Compilation is a BRS**: a set of reaction rules rewrites the abstract,
  structural bigraph into an **executable** process-bigraph — binding each
  capability to the concrete process(es) that implement it. The rewrite capability
  *is* the compiler.

This is realizable now because **bigraph-schema already ships the rewrite
machinery** (see "Prior art in this repo"). A throwaway spike on 2026-12-14
(`spike_compile_by_rewrite.py`, not committed) proved the full loop end to end on
the current 1.9.1 code with no framework changes.

## Goals

- Actors are bigraph-schema **types** in a shareable library/registry.
- Compose actors natively as a process-bigraph (place-graph nesting + link-graph
  wiring), no bespoke intermediate format.
- **Compile = elaborate + dissolve**, both expressed as reaction rules:
  - *elaborate*: each capability rewrites into the executable process node(s) that
    implement it, with the capability's parameters threaded into process `config`
    and the process wired to the right shared stores. The rule **consumes** the
    capability (a reaction consumes its redex), so a capability that survives
    elaboration is unambiguously one no rule fired on — which is what lets dissolve
    stay a blind strip;
  - *dissolve*: strip the abstract scaffolding (actor `_type`s, consumed capability
    markers) so the normal form is a **pure executable composite**.
- Deterministic, **terminating** compilation to a unique normal form —
  `compile_to_normal_form(...)` — distinct from the stochastic *simulation*
  semantics the same engine also offers.
- The compiler lives in the **formalism** (reaction rules + a thin driver), not in
  per-domain Python. The core capability lands in **bigraph-schema**;
  multicell-blueprint is the **first consumer**.

## Non-goals

- Not replacing process-bigraph's execution engine; the output is an ordinary
  Composite document it already runs.
- Not the library-publishing / browsing UX (that is the later "deploy" phase in
  multicell-blueprint, after the formalism is developed).
- Not reimplementing the domain processes (CPM/field/etc.); elaboration **targets**
  the existing engine processes.

## Anti-goals (these would mean failure even if it "works")

- A second bespoke compiler bolted next to the rewrite engine — the thing we are
  removing.
- Abstract/structural types leaking into the executable document (the executable
  type-system rejects them; the spike hit exactly this).
- A compile pass that is non-terminating or non-confluent (no unique normal form).

## Constraints

- **Build on `bigraph_schema/assembly.py`; extend, don't fork.** The rewrite
  primitives already exist and are Milner-faithful.
- The executable output must be a valid process-bigraph `Composite` document
  (`{"state": {...}}` with `process` nodes carrying `address`/`config`/`inputs`/
  `outputs`).
- Addresses in minted process nodes must resolve in the target core — either the
  self-describing `local:!module.Class` form or a registry `local:<name>`.

## Prior art in this repo (what we build on)

`bigraph_schema/assembly.py` already implements a BRS:

- `ReactionRule(redex, reactum, instantiation, rate, label)` — a **parametric**
  rewrite rule. `Site()` entries in the redex are holes matching arbitrary
  subtrees; `instantiation` threads matched subtrees into the reactum; `LinkVar`
  matches shared wires.
- Matching (`_match_node`/`_match_dict`) does subgraph isomorphism, **keyed on
  `_type`** (same namespace as the type system), with `Absent()` giving negative
  application conditions and `Site` "rest" capture.
- `fire_rule` / `find_matches` apply a rule; **`_`-prefixed keys like `_type` on
  the matched node are preserved** (only the redex-named children are consumed).
- `run_reactions(state, rules, mode='deterministic'|'stochastic', max_steps=...)`
  fires rules to quiescence (deterministic = first match each step) — i.e. it is
  already a **rewrite-to-normal-form** engine, not only a stochastic simulator.
- `bigraph_schema/calculi.py` encodes CCS, Mobile Ambients, and Petri nets as
  `(Sorting, [ReactionRule], initial_state)` triples — the template for encoding a
  domain as a BRS.

## Approaches considered

- **A — actors as bigraph-schema types + pure type elaboration.** Clean typing,
  but type elaboration alone cannot *mint process nodes or wiring*; it has no notion
  of rewriting structure.
- **B — actors as process-bigraph fragments with abstract addresses + an address
  resolver.** Executable-ish from the start, but "resolve abstract address →
  concrete process + wiring" is bespoke Python — the anti-goal, just relocated.
- **C — two schemas (abstract, executable) + a morphism function.** The morphism is
  again hand-written code outside the formalism.
- **Chosen — A+B unified by rewrite.** Actors are types (A), composed as a
  process-bigraph (B), and the abstract→executable transform is a **BRS**, not a
  Python morphism. This is the only approach where the compiler is itself a bigraph
  operation, which is the whole point. The user selected this and chose
  **dissolve** (strip scaffolding) as the default normal-form strategy.

## The design

### Two document forms, one rewrite between them

1. **Actor form** (structural, shareable): a ground bigraph of actor-typed nodes
   (`cell_type`, `tissue_type`), nested via the place graph, each carrying
   capability nodes (`adheres`, `secretes`, …). **No process nodes.** This is what a
   library ships and what people compose.
2. **Executable form** (runtime): a process-bigraph `Composite` — `process` nodes
   wired to shared stores. This is what runs.

`compile(actor_form) → executable_form` is a BRS applied to quiescence.

### Compile = elaborate + dissolve

- **Elaboration rules** (one per capability, cell-type-agnostic): the redex matches
  *any* node carrying the capability — it keys on the **capability node's `_type`**
  (`adheres`), not on the cell-type name, so one rule serves the whole library —
  plus an `Absent(<marker>)` guard so it **fires exactly once** and the compile
  terminates. The reactum preserves the node and **mints the executable process
  node(s)** that implement the capability, threading the capability's parameters
  into `config` via `instantiation`, and wiring the process to the shared store(s).
- **Dissolve rules** (default normal-form strategy): strip actor `_type`s from
  containers (they become generic stores) and drop the consumed capability markers,
  leaving **only typed `process` nodes + plain data stores** — a document the
  executable type-system accepts. (Registering the actor types in the target core
  is a *supported alternative*, not the default: once a capability is elaborated,
  its abstract type carries no runtime meaning, so dissolving is simpler and was
  what the spike showed to be clean.)
- **Driver:** a new thin `compile_to_normal_form(state, rules, ...)` wrapping
  `run_reactions(mode='deterministic')` with explicit **termination + confluence**
  handling (the simulation path stays as-is; compilation is the deterministic,
  terminating specialization).

### The capability → process mapping is data, per domain

The set of elaboration rules is a **registry** a consumer supplies.
multicell-blueprint provides its own — mapping its verbs
(`chemotaxis`/`secretes`/`consumes`/`kills`/`becomes`/`recruited`) to elaboration
rules that target its **existing** engine processes — and thereby replaces the
bespoke `actors/compile.py` + `compile/to_cpm.py` path.

### What the spike validated vs. what still needs building

**Validated on 1.9.1 today (no framework changes):**

- Capability-keyed matching — one rule elaborates any cell-type carrying the
  capability.
- Reactums mint real `process` nodes, with capability params threaded into `config`.
- Fire-once termination via `Absent()` guards; deterministic `run_reactions` to
  quiescence.
- Dissolve → a pure executable composite that **instantiates and runs** in
  process-bigraph (cells state evolved over 3 steps).

**Needs real development (the "develop the formalism first" work):**

1. **Fresh shared-store / wire minting in reactums.** The spike used static wires
   (`['..','cells']`). Real nesting — cells in a tissue sharing a tissue-level field
   store — requires reactums that *generate new stores and edges*. This is the
   central new capability and the hardest part. **Ownership model (settled, see
   below):** a tissue-scoped elaboration rule mints the shared store **once**; cell
   capabilities (`secretes`, `chemotaxis`, …) only *wire to* that existing store by
   place-path convention — they do not each mint one.
2. **`compile_to_normal_form` with termination + a confluence stance** (the strength
   of that stance is the one open decision — see "Open decision"), and **dissolve
   expressed as reaction rules** rather than the spike's post-pass.
3. **Library / registry seam** for per-domain elaboration rule sets (how a consumer
   supplies its capability→process rules). Abstract actor types do **not** need to be
   registered in a core for the default path (matching is structural — see settled
   call #4), so this seam is about rule sets, not a second type registry.

**Subtype-aware matching is deferred** out of this branch (settled call #3). The
core loop keys on the *capability* node's `_type` via structural match, which needs
no subtyping; a `cell_type` taxonomy that must match across subtypes is a later
addition, and the only thing that would require registering the actor types.

## Confluence stance — decided: pragmatic (author, 2026-12-14)

`run_reactions(mode='deterministic')` fires the first match each step, so it always
returns one result — a unique normal form in the trivial sense is free. The branch
takes the **pragmatic** stance: a deterministic driver + a termination guard + a
**non-overlapping-rule-set discipline** (capability-keyed redexes with `Absent`
guards don't overlap) + a test that a few rule orderings agree. Genuine confluence
analysis (critical-pair / overlap detection, proving order-independence) is
**future work**, not in this branch. The "non-confluent is a failure" anti-goal is
met by the discipline + order-agreement test, not by a proof.

## Decisions settled during review (2026-12-14)

These were raised by a builder-check pass and settled here so the plan is
unambiguous; each is my call unless the author overrides.

1. **Shared-store ownership = tissue-owns-one.** A tissue-scoped elaboration rule
   mints a shared store (e.g. a field) once and cell-scoped capability rules wire to
   it by place-path convention. This sidesteps `LinkVar`'s per-firing gensym (which
   would mint one store per cell) and fixes the rule decomposition: elaboration is
   **two-tier** — container rules mint shared stores, leaf rules mint processes +
   wire up.
2. **Dissolve = strip, because elaboration mints *typed, initialized* stores.** The
   spike confirmed a dissolved container with its `_type` simply removed runs (the
   `cells` store was a plain typed leaf). So dissolve stays a strip-pass; the
   obligation to give every runtime store a concrete data schema + initial value sits
   on the **elaboration reactums** (a minted field store carries its shape/initial
   value from the capability params / tissue, at mint time). Elaboration reactums are
   therefore *not* thin — they mint typed stores as well as process nodes.
3. **Subtype matching deferred** (above). The toy acceptance library uses
   capability-keyed structural matching only; no cell-type taxonomy, so no inheritance
   query and no actor-type registration in this branch.
4. **Single core, abstract types unregistered.** Matching the actor form keys on
   `_type` **strings** structurally (as the spike did: `{'_type': 'adheres', …}` in
   the redex), needing no registration; dissolve removes those types before the run
   core sees them. So one core suffices and Approach C's two-schema split stays
   rejected. A separate compile-time core only returns if subtype matching is added
   later.
5. **Spike done-bar (acceptance target for the toy library).** The 2026-12-14 spike:
   **2 capabilities** (`adheres`→AdhesionProcess, `secretes`→SecretionProcess),
   **flat** (no nesting), **static** `['..','cells']` wires, `Absent`-guarded
   fire-once elaboration, a **post-pass** dissolve, then instantiate + run 3 steps in
   `process_bigraph` (state evolved). The core branch must reproduce this as a
   committed test, then extend it along the one axis the spike did **not** cover:
   **one level of nesting with a tissue-minted shared store** (exercising settled
   call #1 and "needs development" #1). That nesting case is the real new done-bar.

## What's left to the builder

- Exact placement and signature of `compile_to_normal_form` (extend `assembly.py`
  vs. a new `bigraph_schema/compile.py`).
- The **fresh-store minting** *syntax*: how a tissue-scoped reactum names a new
  shared store + edges (candidate: a "mint" marker the engine resolves to a fresh
  name + wires, or new `LinkVar`-minting semantics). Ownership is settled (tissue
  owns one); the surface syntax is the builder's to prototype.
- Whether dissolve rules are **generic** (strip any non-`process` `_type` outside an
  allow-list) or authored per actor-type.
- The multicell-blueprint consumer mapping: each verb → elaboration rule → existing
  engine process, and the retirement of the bespoke compile path. (Separate consumer
  PR, after the core capability lands.)

## Rollout

1. **bigraph-schema (this branch):** the core capability — `compile_to_normal_form`,
   fresh-store minting, subtype matching, dissolve-as-rules — with tests encoding a
   toy two-capability library end to end (the spike, hardened).
2. **multicell-blueprint (later):** supply the actor type library + capability→process
   rules; replace `actors/compile.py`/`compile/to_cpm.py`; keep output parity with
   the current pipeline as the acceptance bar.
