"""
Bigraph-Schema Core
===================

This module defines the **Core** class — the main operational interface for
`bigraph-schema`. Core manages the translation between *compiled*
(dataclass-based) and *encoded* (JSON-compatible) representations of both
**schemas** and **states**.

Core provides a consistent API for all major transformations:
- `access` / `render`: parse and serialize schema definitions
- `default` / `infer`: connect schemas to example states
- `serialize` / `realize`: encode and decode state data

These methods form a reversible, type-aware layer for schema construction,
validation, and data transformation.

`CoreVisitor` implements the parsing backend, converting textual bigraph
expressions into structured schema nodes (`Union`, `Tuple`, `Array`, `Link`, etc.).
"""

import copy
import collections

from pprint import pformat as pf

from dataclasses import replace
import importlib.metadata

from pint import DimensionalityError

from bigraph_schema.schema import (
    BASE_TYPES,
    resolve_path,
    convert_jump,
    convert_path,
    blank_context,
    Node,
    Tuple,
    Index,
)

from bigraph_schema.parse import visit_expression, CoreVisitor
from bigraph_schema.edge import Edge
from bigraph_schema.methods import (
    reify_schema,
    infer,
    default,
    resolve,
    promote,
    generalize,
    check,
    validate,
    render,
    to_json_schema,
    serialize,
    realize,
    merge,
    jump,
    traverse,
    apply,
    reconcile,
    bundle)

from bigraph_schema.package import discover_packages
from bigraph_schema.translator import Translator, Refusal, Crossed, worst_mode


def schema_keys(schema):
    keys = []
    for key in schema.__dataclass_fields__:
        if key.startswith('_'):
            keys.append(key)
    return keys


def append_link_path(schema, link_path):
    if isinstance(schema, Node):
        if not hasattr(schema, '_link_path'):
            schema._link_path = []
        schema._link_path.append(link_path)
    else:
        if not '_link_path' in schema:
            schema['_link_path'] = []
        schema['_link_path'].append(link_path)

    return schema


class Core:
    """Bigraph-schema operation: registry, parsing, normalization, and ops.

    - Maintains a registry mapping type keys to node constructors (see `BASE_TYPES`).
    - Normalizes schema representations (strings, dicts, lists) into dataclass nodes
      via `access(...)` using the bigraph grammar (`parse.visit_expression`).
    - Exposes core methods (`infer`, `render`, `default`, `resolve`, `check`,
      `serialize`, `realize`, `merge`, `jump`, `traverse`, `bind`, `apply`).
    - Post-access invariants: e.g., `Array._shape -> tuple[int,...]`,
      `Array._data -> numpy.dtype`; node fields like `_values`, `_options`,
      `_key/_value`, `_inputs/_outputs` are populated.
    """

    def __init__(self, types):
        """Initialize operation with a base type registry (e.g., `BASE_TYPES`)."""

        self.packages_distributions = {
            key: list(set(values))
            for key, values in importlib.metadata.packages_distributions().items()
            for value in values}

        # dist -> LIST of its import packages. A single distribution can ship
        # more than one import package (e.g. a real package plus a back-compat
        # shim), so this must AGGREGATE, not last-wins-collapse to a single
        # package — otherwise an empty shim can shadow the real package and its
        # edges/types/visualizations are never discovered (bigraph-schema
        # discover walks every package listed here).
        self.distributions_packages = {}
        for package, dists in self.packages_distributions.items():
            for dist in dists:
                self.distributions_packages.setdefault(dist, []).append(package)

        self.registry = {}
        self.link_registry = {}
        self.method_registry = {}
        # Import allowlist for document-driven dynamic resolution (realize /
        # process addresses). See bigraph_schema/importing.py (GHSA-4985-344h-4qmm).
        # When True, a module from any installed distribution is importable from a
        # document; set False (or env BIGRAPH_SCHEMA_IMPORT_STRICT=1) to require a
        # registered or explicitly-allowed module.
        self.trust_installed_distributions = True
        # Top-level packages explicitly trusted via ``allow_import`` — for a
        # module that is neither an installed distribution nor registered.
        self._import_allow: set = set()
        # translator id -> Translator: declared typed crossings registered
        # via ``register_translator`` and applied via ``cross``. See
        # ``bigraph_schema/translator.py``.
        self.translator_registry = {}
        # sort name -> admits(core, site, filler): the FILLING discipline
        # (what may close a hole), as opposed to Sorting.formation, which
        # is the NESTING discipline (what may live inside what).
        self.sort_registry = {}
        # sort name -> ProcessContract: the interface a site of that sort
        # *requires*, amendments included.
        self.contract_registry = {}
        # ``_access_cache`` is keyed by ``id(dict)`` and holds the dict
        # witness alive (so id reuse after GC is detected). Fresh
        # short-lived dicts produced per-tick (projection schemas,
        # update_schemas) would otherwise leak — each one entering
        # the cache is never evicted, pinning its dict in memory.
        # ``OrderedDict`` + size cap implements LRU eviction so the
        # cache stays bounded under high-churn workloads while still
        # serving the vEcoli-style steady-state schemas (~5x reuse
        # observed) effectively.
        self._access_cache = collections.OrderedDict()
        self._access_cache_max = 100_000
        self._access_string_cache = {}
        self._link_cache = {}
        # Resolve memoization: map (id(current), id(update)) → result Node.
        # Schemas in the hot path come from precompiled link caches (Node
        # objects built once at construction), so the same id pairs recur
        # every tick. The witness tuple verifies the ids still refer to
        # the same objects. LRU-bounded so per-tick projection schemas
        # don't pin objects in memory forever (same leak pattern as
        # _access_cache).
        self._resolve_cache = collections.OrderedDict()
        self._resolve_cache_max = 100_000
        # promote() memoization: id(library) × id(sparse) → result.
        # Composite hands us the same combined_schema repeatedly when
        # the same set of processes emits each tick (covered by
        # _combined_schema_cache); memoizing promote on top makes the
        # apply_schema stable across ticks. Cleared on structural
        # changes by callers via ``invalidate_caches``.
        self._promote_cache = collections.OrderedDict()
        self._promote_cache_max = 10_000

        self.parse_visitor = CoreVisitor(self)

        self.register_types(types)
        self.register_link('edge', Edge)

    def allow_import(self, package):
        """Trust ``package`` (and its submodules) for document-driven imports.

        The escape hatch for a module that is neither an installed distribution
        nor registered — e.g. a workspace package on ``sys.path`` only. Accepts a
        dotted name; the top-level package is what is trusted. Chainable."""
        if isinstance(package, str) and package:
            self._import_allow.add(package.split(".", 1)[0])
        return self

    def safe_import(self, module_name, *, sink):
        """Import ``module_name`` iff the allowlist permits it, else raise
        ``ImportPermissionError``. The single gate for document-driven imports
        (see ``bigraph_schema/importing.py``; GHSA-4985-344h-4qmm)."""
        from bigraph_schema.importing import safe_import as _safe_import
        return _safe_import(module_name, sink=sink, core=self)

    def check_resolved(self, obj, *, sink):
        """Refuse an object resolved by drilling into an imported module when it
        ORIGINATES outside the allowlist (a re-exported stdlib module/function).
        Companion to :meth:`safe_import` — gate the import name, then re-check
        the resolved object (see ``bigraph_schema/importing.py``;
        GHSA-4985-344h-4qmm). Returns ``obj`` when allowed."""
        from bigraph_schema.importing import check_resolved as _check_resolved
        return _check_resolved(obj, sink=sink, core=self)

    def register_type(self, key, data):
        """Register a single type key; deep-merge if it already exists."""
        found = self.access(data)
        if key in self.registry:
            self.update_type(key, found)
        else:
            self.registry[key] = found
        # Invalidate cached parses since the type registry changed.
        # ``key`` is a type NAME (a string), so it is memoized in
        # ``_access_string_cache`` (keyed by the string). ``_access_cache``
        # is keyed by ``id(dict)``, so popping a string from it is always a
        # no-op — which left the stale parse in ``_access_string_cache``
        # serving the old definition forever.
        self._access_string_cache.pop(key, None)
        # Record the reverse class -> name mapping so serialize.render() can emit
        # this type's NAME (not a Python class repr) when a port declares it as a
        # type OBJECT (e.g. a process whose inputs() returns InPlaceDict()).
        try:
            from bigraph_schema.methods.serialize import register_type_name
            from bigraph_schema.schema import Node
            cls = found if isinstance(found, type) else type(found)
            if isinstance(cls, type) and issubclass(cls, Node):
                register_type_name(cls, key)
        except Exception:
            pass

    def register_types(self, types):
        """Bulk register multiple type keys into the operation registry."""
        for key, data in types.items():
            self.register_type(key, data)

    def update_type(self, key, data):
        """Deep-merge metadata/overrides into an existing registry entry."""
        if self.registry[key] != data:
            self.registry[key] = self.resolve(self.registry[key], data)

    def register_link(self, key, link):
        if key in self.link_registry:
            self.update_link(key, link)
        else:
            self.link_registry[key] = link

    def register_links(self, links):
        """Bulk register multiple link into the operation registry."""
        for key, link in links.items():
            self.register_link(key, link)

    def list_processes(self):
        """Return every known link NAME without importing anything.

        Works whether ``link_registry`` is a plain dict (eager discovery) or a
        LazyLinkRegistry (lazy discovery) — in the lazy case this enumerates
        pending placeholders too, so "list every available process" callers see
        the full set without triggering heavy imports. Use ``materialize_links``
        (or iterate ``link_registry.items()``) when the actual classes are
        needed.
        """
        return list(self.link_registry.keys())

    def materialize_links(self):
        """Force lazy discovery to import every pending process module.

        No-op for an eager/plain-dict registry. After this call
        ``link_registry`` holds real classes for every known name — the
        explicit "eager" escape hatch for callers that must introspect every
        registered class.
        """
        materialize = getattr(self.link_registry, "materialize_all", None)
        if callable(materialize):
            materialize()
        return self

    def update_link(self, key, data):
        """Deep-merge metadata/overrides into an existing registry entry."""
        self.link_registry[key] = data

    def register_method(self, key, data):
        self.method_registry[key] = data

    def register_translator(self, translator):
        """Register a declared, typed crossing between two schema types.

        Validates well-typedness of ``translator.source``/``translator.target``
        (each must resolve to a real, compiled schema via ``access``) and, for
        ``mode == 'lossy'``, that ``translator.loss`` is a non-empty string
        describing what information the crossing discards. Raises
        ``ValueError`` on either violation. Returns the (stored) translator.
        """
        for label, encoded in (('source', translator.source), ('target', translator.target)):
            try:
                found = self.access(encoded)
            except Exception as e:
                raise ValueError(
                    f"translator '{translator.id}': {label} type {encoded!r} "
                    f"is not a valid schema (failed to access): {e}"
                )
            if not isinstance(found, Node):
                raise ValueError(
                    f"translator '{translator.id}': {label} type {encoded!r} "
                    f"is not a valid, registered schema"
                )

        if translator.mode == 'lossy':
            if not isinstance(translator.loss, str) or not translator.loss.strip():
                raise ValueError(
                    f"translator '{translator.id}': mode 'lossy' requires a "
                    f"non-empty 'loss' description of what information is discarded"
                )

        self.translator_registry[translator.id] = translator
        return translator

    def cross(self, translator_id, value):
        """Apply a registered translator to ``value``.

        Returns ``Crossed(result)`` on success, or a ``Refusal`` — **never**
        ``None`` and **never a propagated exception** (every crossing
        outcome is ``Crossed | Refusal``: a raising ``cross_fn`` is caught
        and converted to a ``Refusal`` rather than escaping ``cross``).
        This is the contrast with ``coerce``: a translator refuses exactly
        where ``coerce`` would silently substitute a default.

        Modes (``total``/``partial``/``lossy``/``widening``) are advisory
        labels declared on the ``Translator`` — only ``lossy``'s ``loss``
        requirement is enforced (at registration time, in
        ``register_translator``). A ``total`` translator is not exempt
        from the source/target checks below; it can still yield a
        ``Refusal``.
        """
        translator = self.translator_registry.get(translator_id)
        if translator is None:
            raise ValueError(f"no translator registered with id '{translator_id}'")

        source_label = self.render(self.access(translator.source))
        target_label = self.render(self.access(translator.target))

        if not self.check(translator.source, value):
            return Refusal(
                translator_id=translator.id,
                reason=f'source type mismatch: value does not satisfy {source_label!r}',
                source=str(source_label),
                target=str(target_label),
                offending=value,
            )

        try:
            result = translator.cross_fn(value)
        except Exception as e:
            return Refusal(
                translator_id=translator.id,
                reason=f'cross_fn raised: {e!r}',
                source=str(source_label),
                target=str(target_label),
                offending=value,
            )

        if isinstance(result, Refusal):
            return result

        if result is None:
            return Refusal(
                translator_id=translator.id,
                reason='crossing returned None (anti-silent-None law)',
                source=str(source_label),
                target=str(target_label),
                offending=value,
            )

        if not self.check(translator.target, result):
            return Refusal(
                translator_id=translator.id,
                reason=f'target type mismatch: result does not satisfy {target_label!r}',
                source=str(source_label),
                target=str(target_label),
                offending=result,
            )

        return Crossed(result)

    def compose_translators(self, id2, id1, new_id=None):
        """Compose two registered translators: apply ``id1`` then ``id2``.

        Requires ``t1.target`` and ``t2.source`` to resolve to the same
        type (compared via their rendered normal forms), raising
        ``ValueError`` otherwise. Returns (and registers) a new
        ``Translator`` whose ``cross_fn`` threads a ``Refusal`` from either
        stage straight through without applying the next stage. The
        composed ``mode`` is the worst of the two input modes (``partial``
        worst, then ``lossy``, then ``widening``, then ``total``); the
        composed ``loss`` concatenates both declared losses (empty parts
        omitted).
        """
        t1 = self.translator_registry.get(id1)
        t2 = self.translator_registry.get(id2)
        if t1 is None:
            raise ValueError(f"no translator registered with id '{id1}'")
        if t2 is None:
            raise ValueError(f"no translator registered with id '{id2}'")

        t1_target_label = self.render(self.access(t1.target))
        t2_source_label = self.render(self.access(t2.source))
        if t1_target_label != t2_source_label:
            raise ValueError(
                f"cannot compose '{id1}' -> '{id2}': "
                f"{id1}.target ({t1_target_label!r}) != {id2}.source ({t2_source_label!r})"
            )

        composed_id = new_id or f'{id1}__then__{id2}'
        composed_mode = worst_mode(t1.mode, t2.mode)
        losses = [loss for loss in (t1.loss, t2.loss) if loss]
        composed_loss = '; '.join(losses) if losses else None

        def composed_cross_fn(value, _id1=id1, _id2=id2):
            first = self.cross(_id1, value)
            if isinstance(first, Refusal):
                return first
            second = self.cross(_id2, first.value)
            if isinstance(second, Refusal):
                return second
            return second.value

        composed = Translator(
            id=composed_id,
            source=t1.source,
            target=t2.target,
            mode=composed_mode,
            cross_fn=composed_cross_fn,
            loss=composed_loss,
        )
        return self.register_translator(composed)

    def register_sort(self, key, admits):
        """Register the **filling** discipline for a sort.

        ``admits(core, site, filler) -> bool`` decides whether a filler may
        close a site of this sort. Distinct from ``Sorting.formation``,
        which is the *nesting* discipline (see ``assembly``); a sort with no
        registered ``admits`` falls back to face-conformance when it names a
        link and to ``check`` otherwise.
        """
        self.sort_registry[key] = admits

    def register_contract(self, key, contract):
        """Register the contract a sort names.

        A site sorted with this name then requires that contract — including
        any amendments it carries — so a narrowed or better-documented
        interface can be shared by name rather than restated at each site.
        """
        self.contract_registry[key] = contract

    def describe_contract(self, node):
        """The contract of an edge **or a site** — the face as typed core,
        plus its documented meaning and amendment history.

        For a site this is the contract it *requires*; for an edge, the one
        it provides. ``Edge.describe_contract()`` remains the per-instance
        spelling of the same thing.
        """
        from bigraph_schema.assembly import contract_of
        return contract_of(self, node)

    def admits(self, site, filler):
        """Is ``filler`` an admissible filling for this sorted site?"""
        from bigraph_schema.assembly import admits
        return admits(self, site, filler)

    def fill_sites(self, body, bindings):
        """Substitute fillers into ``body``'s named open sites.

        The one substitution primitive: ``admits``-checked, order-independent
        across independent sites, and leaving unbound sites open so a
        partially filled document is still a document. Note this is **not**
        ``Core.bind``, which binds a logical key (a jump) to a target.
        """
        from bigraph_schema.assembly import fill_sites
        return fill_sites(self, body, bindings)

    def replicate(self, template, counts=None):
        """Expand marked regions into keyed copies (the cardinality
        reaction), before any filling."""
        from bigraph_schema.assembly import replicate
        return replicate(template, counts)

    def build(self, template, overrides=None):
        """Replicate, fill, default, and check groundness — returns a
        runnable ``(schema, state)``. Convenience over ``replicate`` +
        ``fill_sites`` + ``fill``; not a primitive."""
        from bigraph_schema.assembly import build
        return build(self, template, overrides)

    def call_method(self, key, *args, **kwargs):
        method = self.method_registry.get(key)
        if method is None:
            raise Exception(f'no method {key} in the method registry')

        return method(self, *args, **kwargs)

    def select_fields(self, base, schema):
        """Project dict `schema` onto dataclass `base` fields, normalizing values via `access` (except `_default`)."""
        select = {}
        for key in base.__dataclass_fields__.keys():
            schema_key = schema.get(key)
            if schema_key:
                down = schema_key if key == '_default' else self.access(schema_key)
                select[key] = down
        return select

    def make_instance(self, base, state):
        """Instantiate dataclass `base` from dict `state` after field selection/normalization."""
        fields = self.select_fields(base, state)
        instance = base(**fields)
        return instance

    def access_type(self, value):
        if isinstance(value, dict) and '_type' in value:
            schema = self.access(value['_type'])

            default_value = None
            if '_default' in value:
                default_value = value['_default']
            elif isinstance(schema, Node) and schema._default is not None:
                default_value = schema._default

            if not isinstance(schema, Node):
                raise Exception(f'accessing {value} but schema is not found\n{schema}')

            schema = replace(
                schema,
                **{'_default': default_value})

            parameters = {
                key: subvalue
                for key, subvalue in value.items()
                if not key in ('_type', '_default')}

            schema = reify_schema(self, schema, parameters)
            return schema

    def resolve_inherit(self, key):
        result = {}
        if '_inherit' in key:
            inherit = key['_inherit']
            if not isinstance(inherit, list):
                inherit = [inherit]
            for ancestor in inherit:
                found = self.access(ancestor)
                if not result:
                    result = found
                else:
                    result = self.resolve(result, found)

        return result

    def access(self, key):
        """Interpret an encoded schema or object and produce a compiled node.

        Converts strings, dicts, or lists into dataclass-based schema instances.
        Acts as the main entry point for parsing bigraph expressions and building
        normalized in-memory representations.

        Caches:
        - Already-resolved Node instances are returned as-is (fast path).
        - String keys are memoized in `_access_string_cache`; deep-copied on
          retrieval since callers may mutate the result.
        - Dict keys are memoized in `_access_cache` by `id()`, with the
          original dict held as a witness so id reuse after GC is detected.
          Schemas in vEcoli are constructed once and reused many times,
          so this hits often (5x reuse ratio observed).
        """

        # Fast path: already-resolved schema node. ~99.99% of dataclass
        # inputs are Node subclasses; the rare class-object case (where
        # is_dataclass returns True for a type) falls through to the
        # final else and is also returned as-is.
        if isinstance(key, Node):
            return key

        elif isinstance(key, str):
            cached = self._access_string_cache.get(key)
            if cached is not None:
                return copy.deepcopy(cached)
            if key not in self.registry:
                try:
                    result = visit_expression(key, self.parse_visitor)
                except Exception as e:
                    raise Exception(f'unable to parse type "{key}"\n\ndue to\n{e}')
            else:
                entry = self.registry[key]
                if callable(entry):
                    result = entry()
                elif isinstance(entry, Node):
                    return entry
                elif isinstance(entry, dict):
                    return self.access(entry)
                else:
                    return entry
            self._access_string_cache[key] = result
            return copy.deepcopy(result)

        elif isinstance(key, dict):
            # Identity cache for dict inputs. The witness verifies that
            # the cached id() really refers to the same object (Python
            # may reuse ids for new objects after GC). The cached result
            # is returned by reference — Node trees are conceptually
            # immutable in the codebase (mutations go through `replace`,
            # which creates new instances).
            kid = id(key)
            cached = self._access_cache.get(kid)
            if cached is not None and cached[0] is key:
                # LRU touch: move-to-end so frequently used schemas
                # survive eviction.
                self._access_cache.move_to_end(kid)
                return cached[1]

            if '_type' in key:
                result = self.access_type(key)
            else:
                result = self.resolve_inherit(key)

                for subkey, subitem in key.items():
                    if (isinstance(subkey, str) and not subkey.startswith('_')) or isinstance(subkey, (int, tuple)):
                        # Skip the recursive access() call if subitem is
                        # already a Node — this is the most common case
                        # (~90% of redundant access calls come from here)
                        # and the recursive call only burns function-call
                        # overhead before returning the Node unchanged.
                        if not isinstance(subitem, Node):
                            subitem = self.access(subitem)

                    if isinstance(result, Node):
                        if hasattr(result, subkey):
                            result = replace(result, **{subkey: subitem})
                        else:
                            setattr(result, subkey, subitem)
                    else:
                        result[subkey] = subitem

            self._access_cache[kid] = (key, result)
            # LRU eviction: drop oldest entries once we exceed the
            # cap. This keeps RAM bounded under high-churn workloads
            # (e.g. hundreds of fresh projection schemas per tick)
            # without losing the steady-state hits the cache exists
            # to serve.
            if len(self._access_cache) > self._access_cache_max:
                self._access_cache.popitem(last=False)
            return result

        elif isinstance(key, list):
            return [self.access(element) for element in key]

        else:
            return key

    def infer_merges(self, state, path=()):
        """Derive a schema that matches the structure of an example state.

        Analyzes values to infer types, shapes, and nested relationships, generating
        a schema node that captures the structure of the provided data.
        """
        return infer(self, state, path=path)

    def infer(self, state, path=()):
        """Derive a schema that matches the structure of an example state.

        Analyzes values to infer types, shapes, and nested relationships, generating
        a schema node that captures the structure of the provided data.
        """
        schema, merges = infer(self, state, path=path)
        merge_schema = self.resolve_merges(schema, merges)

        return merge_schema

    def render(self, schema, defaults=False):
        """Produce a serializable view of a compiled schema.

        Converts internal dataclass nodes into JSON-friendly dicts or strings.
        This is the inverse of `access()`, ensuring round-trip fidelity between
        code representations and stored schema definitions.
        """
        found = self.access(schema)
        return render(found, defaults=defaults)

    def to_json_schema(self, schema):
        """Project a schema onto a standard JSON Schema fragment.

        A lossy sibling of :meth:`render`: ``render`` emits bigraph-schema's own
        encoding; ``to_json_schema`` emits a JSON Schema an external consumer can
        use directly (an MCP tool ``inputSchema``, an OpenAPI parameter, a form
        generator). Lets a tool layer PROJECT the type system instead of
        hand-re-deriving tool contracts. See ``methods/json_schema.py`` for the
        shape of the projection.
        """
        found = self.access(schema)
        return to_json_schema(found)

    def default_merges(self, schema, path=()):
        """Generate a representative state that satisfies a schema.

        Uses type defaults and explicit `_default` values to instantiate an example
        state consistent with the given schema.
        """
        found = self.access(schema)

        value = default(found)
        return realize(self, found, value, path=path)

    def default(self, schema, path=()):
        found = self.access(schema)
        value = default(found)
        decode_schema, decode_state, _ = self.realize(found, value, path=path)
        return decode_schema, decode_state

    def resolve(self, current_schema, update_schema, path=None):
        """Unify two schemas under node semantics (e.g., Map/Tree/Link field-wise resolution).

        Memoized by (id(current), id(update)) when both inputs are
        already Node objects (the common hot-path case from
        precompiled link caches). The witness tuple verifies the ids
        still point to the same objects (Python may reuse ids after GC).
        """
        # Skip access() when the schema is already a Node — pure
        # function-call overhead otherwise.
        current_is_node = isinstance(current_schema, Node)
        update_is_node = isinstance(update_schema, Node)
        current = current_schema if current_is_node else self.access(current_schema)
        update = update_schema if update_is_node else self.access(update_schema)

        # Identity short-circuit: same Python object on both sides.
        if current is update:
            return current

        if path:
            return resolve(current, update, path=path)

        # Memoize the (current, update) → result mapping. Only cache
        # when both inputs are Nodes (otherwise the access() call above
        # may have produced fresh objects we don't want to pin).
        cache_key = None
        if current_is_node and update_is_node:
            cache_key = (id(current), id(update))
            cached = self._resolve_cache.get(cache_key)
            if cached is not None and cached[0] is current and cached[1] is update:
                self._resolve_cache.move_to_end(cache_key)
                return cached[2]

        try:
            if current == update:
                result = current
            else:
                result = resolve(current, update)
        except Exception:
            # Any comparison failure means "not equal" — fall through to
            # the dispatched resolve. Two known culprits: numpy raises
            # ValueError on ambiguous array truthiness, and Unum raises
            # IncompatibleUnitsError on `unum_a == unum_b` when their
            # units differ rather than returning False.
            result = resolve(current, update)

        if cache_key is not None:
            self._resolve_cache[cache_key] = (current, update, result)
            # LRU eviction: bounded so per-tick fresh schemas don't
            # leak. Same pattern as _access_cache above.
            if len(self._resolve_cache) > self._resolve_cache_max:
                self._resolve_cache.popitem(last=False)
        return result

    def promote(self, library_schema, sparse_schema):
        """Sparse projection of `library_schema` over `sparse_schema`.

        Walks only ``sparse_schema``'s keys and substitutes typed
        nodes from ``library_schema`` where they exist along the path.
        Unlike ``resolve(library, sparse)``, does NOT walk every key
        of ``library`` — paths that ``sparse`` doesn't touch are
        omitted from the result.

        Use case: per-tick apply, where ``sparse_schema`` is the
        combined update schema (only paths the update touches) and
        ``library_schema`` is the full Composite state schema. The
        promoted schema reaches dispatch with the right typed nodes
        (Array, Map, ProcessLink, ...) without paying the full
        resolve cost.

        Memoized by ``(id(library), id(sparse))``: when both inputs
        are reused (e.g. a Composite whose schema is stable and whose
        combined_schema is cached across ticks), this returns the
        same result object — saving the per-tick recompute cost.
        """
        cache_key = (id(library_schema), id(sparse_schema))
        cached = self._promote_cache.get(cache_key)
        if cached is not None and cached[0] is library_schema and cached[1] is sparse_schema:
            self._promote_cache.move_to_end(cache_key)
            return cached[2]

        library_is_node = isinstance(library_schema, Node)
        sparse_is_node = isinstance(sparse_schema, Node)
        library = library_schema if library_is_node else self.access(library_schema)
        sparse = sparse_schema if sparse_is_node else self.access(sparse_schema)
        if library is sparse:
            result = library
        else:
            result = promote(library, sparse)

        self._promote_cache[cache_key] = (library_schema, sparse_schema, result)
        if len(self._promote_cache) > self._promote_cache_max:
            self._promote_cache.popitem(last=False)
        return result

    def generalize(self, current_schema, update_schema):
        """Unify two schemas under node semantics (e.g., Map/Tree/Link field-wise resolution)."""
        current = self.access(current_schema)
        update = self.access(update_schema)
        return generalize(current, update)

    def check(self, schema, state):
        """Returns True if the `state` fits the `schema`."""
        found = self.access(schema)
        return check(found, state)

    def validate(self, schema, state, message=None):
        """Returns a nested description of how the state does not match the schema"""
        found = self.access(schema)
        validation = validate(self, found, state)
        if validation:
            message = f'state failed schema validation:\\nschema: {pf(render(schema))}\n\nstate: {pf(state)}'
            raise Exception(f'{message}: {validation}')

    def serialize(self, schema, state):
        """Convert a structured Python state into an encoded representation.

        Encodes typed values into JSON-compatible primitives while respecting the
        schema’s structure and constraints.
        """
        found = self.access(schema)
        return serialize(found, state)

    def bundle(self, schema, state, context=None):
        """Serialize state to a bundle — large arrays go to Parquet files.

        Like ``serialize`` but dispatches through the ``bundle`` method,
        which writes large arrays directly to Parquet instead of
        converting them to Python lists. Small values stay inline.

        Args:
            schema: The schema to serialize against.
            state: The state to serialize.
            context: A ``BundleContext`` with the output directory and
                dedup map. If *None*, behaves like ``serialize``.
        """
        found = self.access(schema)
        return bundle(found, state, context)

    def discover(self, schema, state, path=()):
        """First of two realize phases: walk state + schema, coerce
        existing values to match their declared types, and collect
        ``port_merges`` from any ``Link`` nodes encountered. Does NOT
        fill missing schema keys with their defaults — that's
        ``realize``'s job, and deferring it lets port_merges supply a
        better default on the second phase.
        """
        from bigraph_schema.methods.realize import discover as _discover
        found = self.access(schema)
        return _discover(self, found, state, path=path)

    def realize(self, schema, state, path=(), realize_root=None):
        """Two-phase realization: ``discover`` + fill/coerce.

        Port-level defaults (declared on a wire's input/output schema,
        e.g. ``'float{5.5}'``) only appear via ``port_merges`` returned
        from Link realization. If the bare schema's defaults were
        pre-filled eagerly, port_merges would have nothing to override
        — hence the split.

        ``realize_root`` is the absolute path that defines the scope of
        this realize. Merges produced by ``port_merges`` carry absolute
        paths; those falling under ``realize_root`` are stripped of the
        prefix and applied to the local ``decode_schema``. Merges whose
        paths escape ``realize_root`` (e.g. from ``..`` wires that point
        outside the subtree being realized) are returned as
        ``escape_merges`` so the caller can apply them at a higher
        scope. Defaults to ``path`` — i.e. a top-level realize call
        owns its full subtree.
        """
        if realize_root is None:
            realize_root = path
        realize_root = tuple(realize_root)

        # Phase 1 — walk state, coerce existing values, collect merges.
        decode_schema, decode_state, merges = self.discover(
            schema, state, path=path)

        local_merges, escape_merges = self._partition_merges(
            merges, realize_root)

        if local_merges:
            merge_schema = self.resolve_merges({}, local_merges)
            decode_schema = self.resolve(decode_schema, merge_schema)

        # Phase 2 — fill missing defaults (now port-enhanced) + coerce.
        decode_schema, decode_state, phase2_merges = realize(
            self, decode_schema, decode_state, path=path)

        p2_local, p2_escape = self._partition_merges(
            phase2_merges, realize_root)
        if p2_local:
            merge_schema = self.resolve_merges({}, p2_local)
            decode_schema = self.resolve(decode_schema, merge_schema)
        escape_merges.extend(p2_escape)

        return decode_schema, decode_state, escape_merges

    @staticmethod
    def _partition_merges(merges, realize_root):
        """Partition merges into ``(local, escape)`` by whether each
        merge's absolute path falls under ``realize_root``.

        Each merge subpath is canonicalized via ``resolve_path`` first
        (so any ``..`` segments produced by ``port_merges`` are reduced
        to their absolute form). Subpaths whose canonical form starts
        with ``realize_root`` get the prefix stripped and become local
        merges. Subpaths outside ``realize_root`` (typically from
        ``..`` wires that escape the subtree) are returned with their
        canonical absolute path so the caller can apply them at a
        higher scope.

        Each merge tuple from ``port_merges`` has shape
        ``(subpath, port_schema, link_path)``.
        """
        local = []
        escape = []
        n = len(realize_root)
        for entry in merges:
            try:
                canonical = resolve_path(entry[0])
            except Exception:
                # Unresolvable path (e.g. ``..`` escapes past the top
                # of the absolute tree). Skip — there's nothing
                # sensible to do with this merge.
                continue
            rest = tuple(entry[1:])
            if not realize_root:
                # Empty root: everything is local; keep canonical path.
                local.append((canonical,) + rest)
            elif len(canonical) >= n and canonical[:n] == realize_root:
                local.append((canonical[n:],) + rest)
            else:
                escape.append((canonical,) + rest)
        return local, escape

    def generalize_merges(self, schema, merges):
        if len(merges) > 0:
            merge_schema = {}
            for path, subschema in merges:
                merge_schema = self.resolve(
                    merge_schema,
                    subschema,
                    resolve_path(path))

            schema = self.generalize(schema, merge_schema)

        return schema

    def resolve_merges(self, schema, merges):
        if len(merges) > 0:
            merge_schema = {}
            for path, subschema, link_path in merges:
                subschema = append_link_path(subschema, link_path)
                merge_schema = self.resolve(
                    merge_schema,
                    subschema,
                    resolve_path(path))

            schema = self.resolve(schema, merge_schema)

        return schema

    def resolve_schemas(self, schemas):
        if len(schemas) > 0:
            schema = schemas[0]
            for subschema in schemas[1:]:
                schema = self.resolve(schema, subschema)
            return schema

    def jump(self, schema, state, raw_key):
        """Navigate by logical jump (`Key`/`Index`/`Star`)."""
        found = self.access(schema)
        key = convert_jump(raw_key)
        context = blank_context(found, state, ())
        return jump(found, state, key, context)

    def traverse(self, schema, state, raw_path):
        """Traverse along a resolved path (supports `..` and wildcards) via `convert_path`."""
        found = self.access(schema)
        path = convert_path(raw_path)
        context = blank_context(found, state, path)
        return traverse(found, state, path, context)

    def bind(self, schema, state, raw_key, target):
        """Bind a logical key (a single jump) to a target within ``state``.

        The write-side counterpart to :meth:`jump`: ``jump`` reads the
        value under ``raw_key``; ``bind`` returns a NEW state in which
        that key resolves to ``target``. ``raw_key`` is normalized via
        ``convert_jump`` — string/``Key`` and ``Star`` keys set a mapping
        entry, integer/``Index`` keys set a sequence element (extending
        by one when the index is past the end). The input ``state`` is
        never mutated.
        """
        self.access(schema)
        key = convert_jump(raw_key)

        if isinstance(key, Index):
            elements = list(state or [])
            index = key._value
            if 0 <= index < len(elements):
                elements[index] = target
            else:
                elements.append(target)
            return tuple(elements) if isinstance(state, tuple) else elements

        # Key / Star / fallback: mapping-style bind.
        bound = dict(state or {})
        bound[key._value] = target
        return bound

    def merge(self, schema, state, merge_state, path=()):
        """Schema-aware merge of `merge_state` into `state`."""
        found = self.access(schema)
        return merge(found, state, merge_state, path=path)

    def fill(self, schema, state, overwrite=False):
        found = self.access(schema)
        base_schema, base_state, merges = self.default_merges(found)
        merge_schema = self.resolve_merges(base_schema, merges)

        if overwrite:
            return merge(merge_schema, state, base_state)
        else:
            return merge(merge_schema, base_state, state)

    def fill_config(self, config_schema, config):
        """Fill an edge/process config from its ``config_schema``.

        Config-filling is NOT state-merging. A value the caller SUPPLIES
        replaces the schema default outright: a supplied ``0``, ``0.0``,
        ``''`` or ``[]`` stands as given, and a supplied list replaces the
        default rather than concatenating onto it. A declared key the caller
        omits (or sets to ``None``) takes its default, so every declared key
        with a default is present. Only genuine field GROUPS (a dict of
        sub-fields, no ``_type``) recurse, which keeps a partially-supplied
        group's untouched siblings at their defaults.

        ``fill`` (used for state) keeps its merge semantics — this method is
        used only for config, so state-filling is untouched.
        """
        self.access(config_schema)
        return self._fill_config(config_schema, config)

    def _fill_config(self, schema, config):
        is_group = (
            isinstance(schema, dict)
            and '_type' not in schema
            and any(not str(key).startswith('_') for key in schema))

        if not is_group:
            # A leaf field (typed, or an opaque schema): a supplied non-None
            # value replaces the default wholesale.
            if config is None:
                _, default_state = self.default(schema)
                return default_state
            return config

        if config is not None and not isinstance(config, dict):
            return config
        config = config or {}

        result = {}
        for key in schema:
            if str(key).startswith('_'):
                continue
            subschema = schema[key]
            if key in config and config[key] is not None:
                result[key] = self._fill_config(subschema, config[key])
            else:
                _, default_state = self.default(subschema)
                if default_state is not None:
                    result[key] = default_state
        return result

    def view_ports(self, schema, state, path, declared_schema, wires):
        """Return the state visible through a port.

        `declared_schema` is the schema the process declared via inputs()
        or outputs() for this port. The wire may land anywhere above the
        declared leaves; this function always returns a value shaped to
        match `declared_schema`, projecting the traversed subtree down to
        just the declared sub-fields.
        """
        if isinstance(wires, str):
            wires = [wires]

        if isinstance(wires, (list, tuple)):
            _, result = self.traverse(schema, state, list(path) + list(wires))
            result = self._project_through_schema(result, declared_schema)

        elif isinstance(wires, dict):
            result = {}
            for port_key, subport in wires.items():
                subschema, subwires = self.jump(
                    declared_schema,
                    wires,
                    port_key)

                # If the port isn't declared in inputs() / outputs(), the
                # process can't read/write it — skip so the view shape
                # matches the declared schema.
                if subschema is None:
                    continue

                inner_view = self.view_ports(
                    schema,
                    state,
                    path,
                    subschema,
                    subwires)

                if inner_view is not None:
                    result[port_key] = inner_view

        else:
            raise Exception(f'trying to view state at path {path} with these ports:\n{declared_schema}\nbut not sure what these wires are:\n{wires}')

        return result

    def _project_through_schema(self, value, declared_schema):
        """Project `value` down to only what `declared_schema` declares.

        - If `declared_schema` is a leaf (string type ref, or dict with
          `_type` / no non-underscore keys), return `value` unchanged.
        - If `declared_schema` is a branch (nested dict of port_name →
          sub-schema), return a dict containing only the declared keys,
          with each sub-value recursively projected.
        - If `value` is not a dict where a branch is expected, return it
          as-is (the process is reading a leaf that we can't subselect).
        """
        if isinstance(declared_schema, str):
            return value
        if not isinstance(declared_schema, dict):
            return value
        if '_type' in declared_schema:
            return value
        non_meta_keys = [k for k in declared_schema if not k.startswith('_')]
        if not non_meta_keys:
            return value
        if not isinstance(value, dict):
            return value
        projected = {}
        for key in non_meta_keys:
            if key in value:
                projected[key] = self._project_through_schema(
                    value[key], declared_schema[key])
        return projected

    def view(self, schema, state, link_path, ports_key='inputs'):
        link_schema, link_state = self.traverse(schema, state, link_path)
        ports_schema = getattr(link_schema, f'_{ports_key}')
        wires = link_state.get(ports_key) or {}
        view = self.view_ports(
            schema,
            state,
            link_path[:-1],
            ports_schema,
            wires)

        return view

    def project_ports(self, ports_schema, wires, path, view):
        project_schema = {}
        project_state = {}

        if isinstance(wires, str):
            wires = [wires]

        if isinstance(wires, (list, tuple)):
            destination = resolve_path(list(path) + list(wires))

            # Only the keys the port declares may travel through it — a
            # projected view (e.g. from initial_state()) that carries extra
            # keys must not write them into the wired store (#201).
            view = self._project_through_schema(view, ports_schema)

            project_schema = self.resolve(
                project_schema,
                ports_schema,
                path=destination)

            project_state = self.merge(
                project_schema,
                project_state,
                view,
                path=destination)

        elif isinstance(wires, dict):
            if isinstance(view, list):
                result = [
                    self.project_ports(ports_schema, wires, path, state)
                    for state in view]
                project_schema = Tuple(_values=[
                    item[0]
                    for item in result])
                project_state = [
                    item[1]
                    for item in result]
            else:
                branches = []
                for key, subwires in wires.items():
                    subports, subview = self.jump(ports_schema, view, key)
                    if subview is None:
                        continue

                    subschema, substate = self.project_ports(
                        subports,
                        subwires,
                        path,
                        subview)

                    if substate is not None:
                        branches.append((subschema, substate))

                project_schema = Node()
                project_state = {}
                for branch_schema, branch_state in branches:
                    project_schema = resolve(project_schema, branch_schema)
                    project_state = self.merge(project_schema, project_state, branch_state)

        else:
            raise Exception(
                f'inverting state\n  {view}\naccording to ports schema\n  {ports_schema}\nbut wires are not recognized\n  {wires}')

        return project_schema, project_state

    def _resolve_wire_paths(self, wires, parent_path):
        """Recursively resolve wires to absolute state paths.

        Returns a structure matching the wires layout, but with leaf wire
        lists resolved to absolute tuple paths. Returns None if the wires
        contain unsupported patterns.
        """
        if isinstance(wires, str):
            wires = [wires]

        if isinstance(wires, (list, tuple)):
            return resolve_path(list(parent_path) + list(wires))

        elif isinstance(wires, dict):
            resolved = {}
            for port_key, subwires in wires.items():
                sub_resolved = self._resolve_wire_paths(subwires, parent_path)
                if sub_resolved is None:
                    return None
                resolved[port_key] = sub_resolved
            return resolved

        return None

    def precompile_view(self, schema, state, link_path):
        """Precompile a view operation for a link at the given path.

        Resolves the link's input port schemas and wires once, then
        pre-resolves wire paths to absolute state paths so that
        view_fast() can extract values via direct get_path() lookups
        instead of traversing the schema tree.

        Also computes any unit-conversion scale factors at compile time:
        if a wire connects state with `_units='fg'` to a port reading
        `_units='g'`, the scale `1e-15` is computed once via pint here
        and applied as a single multiply at view time. Wires with
        matching units (the common case) get scale=1.0 and pay no
        runtime cost (the 'resolved' kind path is unchanged).

        Args:
            schema: The full schema tree.
            state: The full state tree.
            link_path: Path to the link (process/step) in the tree.

        Returns:
            A compiled view structure for use with view_fast(), or None
            if precompilation is not possible for this link.
        """
        try:
            link_schema, link_state = self.traverse(schema, state, link_path)
            parent_path = link_path[:-1]
            ports_schema = getattr(link_schema, '_inputs', None)
            wires = link_state.get('inputs') or {}

            if ports_schema is None:
                return None

            resolved = self._resolve_wire_paths(wires, parent_path)
            if resolved is not None:
                # Walk the wires + ports schema to compute per-leaf scales.
                scales = self._collect_view_scales(
                    wires, parent_path, ports_schema, schema)
                if scales is not None and self._has_nonunit_scale(scales):
                    return ('scaled_resolved', resolved, scales)
                return ('resolved', resolved)

            # Fall back to storing port schema and wires for view_ports
            return ('ports', ports_schema, wires, parent_path)
        except DimensionalityError:
            # incompatible declared units are a real wire error; do not let the
            # broad fallback below swallow them into a slow-path None (3b)
            raise
        except Exception:
            return None

    def _compute_unit_scale(self, src_units, dst_units):
        """Compute the multiplier to convert from src_units to dst_units.

        Returns 1.0 in any of these "no conversion" cases:
        - either side has no unit declared (empty string)
        - units match exactly
        - one side is 'dimensionless' (treated as unitless passthrough)

        Otherwise, uses pint at compile time to compute the scalar
        conversion factor. Raises ``DimensionalityError`` if units are
        incompatible (e.g. fg → mol); the precompile wrappers re-raise it
        (3b) so it surfaces as a build-time wire error rather than silently
        passing as 1.0.
        """
        if not src_units or not dst_units:
            return 1.0
        if src_units == dst_units:
            return 1.0
        if src_units == 'dimensionless' or dst_units == 'dimensionless':
            return 1.0
        from bigraph_schema.units import units as _ureg
        src_q = 1.0 * _ureg(src_units)
        dst_q = src_q.to(_ureg(dst_units))
        return float(dst_q.magnitude)

    def _schema_units_at_path(self, full_schema, path):
        """Look up `_units` of the state schema at an absolute path.

        Returns empty string if not found or if the schema at the
        path has no _units attribute.
        """
        try:
            sub_schema, _ = self.traverse(full_schema, None, list(path))
            return getattr(sub_schema, '_units', '') or ''
        except Exception:
            return ''

    @staticmethod
    def _port_units(port_schema):
        """Extract `_units` from a port schema, unwrapping common wrappers."""
        if port_schema is None:
            return ''
        # Unwrap Wrap/Maybe/Overwrite to find inner Number type
        seen = set()
        while hasattr(port_schema, '_value') and id(port_schema) not in seen:
            seen.add(id(port_schema))
            port_schema = port_schema._value
        return getattr(port_schema, '_units', '') or ''

    def _collect_view_scales(self, wires, parent_path, port_schema, full_schema):
        """Walk the wires + port schema, returning a parallel scale tree.

        Each leaf in the result is a float scale factor (or 1.0 if no
        conversion is needed). The structure mirrors `wires`.
        """
        if isinstance(wires, str):
            wires = [wires]

        if isinstance(wires, (list, tuple)):
            full_path = resolve_path(list(parent_path) + list(wires))
            src_units = self._schema_units_at_path(full_schema, full_path)
            dst_units = self._port_units(port_schema)
            try:
                return self._compute_unit_scale(src_units, dst_units)
            except DimensionalityError:
                # incompatible declared units are a real wire error, not a
                # benign fallback — surface them instead of silently passing 1.0
                raise
            except Exception:
                return 1.0

        elif isinstance(wires, dict):
            scales = {}
            for port_key, subwires in wires.items():
                # Drill into port schema for this key
                sub_port_schema = self._subport_schema(port_schema, port_key)
                sub = self._collect_view_scales(
                    subwires, parent_path, sub_port_schema, full_schema)
                if sub is not None:
                    scales[port_key] = sub
            return scales

        return None

    @staticmethod
    def _subport_schema(port_schema, key):
        """Pull a sub-port schema by key from a structured port type."""
        if port_schema is None:
            return None
        # If it's a dict (structured port), index it
        if isinstance(port_schema, dict):
            return port_schema.get(key)
        # If it's a Node with named fields (rare for structured ports)
        if hasattr(port_schema, key):
            return getattr(port_schema, key)
        return None

    @staticmethod
    def _has_nonunit_scale(scales):
        """Recursively check whether any leaf scale is != 1.0."""
        if isinstance(scales, dict):
            return any(Core._has_nonunit_scale(v) for v in scales.values())
        if isinstance(scales, (int, float)):
            return scales != 1.0
        return False

    @staticmethod
    def _apply_view_scales(view, scales):
        """Multiply leaves of `view` by their scale factors in `scales`.

        Both arguments share the same nested-dict structure.
        Multiplication is in-place where the value is a numpy array
        and out-of-place for plain floats. Skips scales of 1.0.
        """
        if isinstance(scales, (int, float)):
            if scales == 1.0 or view is None:
                return view
            return view * scales
        if isinstance(scales, dict) and isinstance(view, dict):
            for key, sub_scale in scales.items():
                if key in view:
                    view[key] = Core._apply_view_scales(view[key], sub_scale)
        return view

    def view_fast(self, compiled, state):
        """Extract input state using a precompiled view.

        Args:
            compiled: Result from precompile_view().
            state: The current full state tree.

        Returns:
            The input state dict for the process.
        """
        kind = compiled[0]
        if kind == 'resolved':
            return self._view_resolved(compiled[1], state)
        elif kind == 'scaled_resolved':
            # Wires include unit conversions — extract then scale.
            result = self._view_resolved(compiled[1], state)
            return self._apply_view_scales(result, compiled[2])
        elif kind == 'ports':
            _, ports_schema, wires, parent_path = compiled
            return self.view_ports(
                None, state, parent_path, ports_schema, wires)

    @staticmethod
    def _get_path(tree, path):
        """Follow a path of keys down a nested dict, list, or array.

        A `*` segment fans out: it gathers values from every child key
        at that level into a dict. Multiple `*` segments nest the result.
        Used by view_fast to support wildcard wires.
        """
        for i, key in enumerate(path):
            if key == '*':
                remaining = path[i+1:]
                if isinstance(tree, dict):
                    result = {}
                    for k, v in tree.items():
                        sub = Core._get_path(v, remaining)
                        if sub is not None:
                            result[k] = sub
                    return result
                return None
            if isinstance(tree, dict):
                if key not in tree:
                    return None
                tree = tree[key]
            elif isinstance(key, int) and hasattr(tree, '__getitem__'):
                try:
                    tree = tree[key]
                except (IndexError, KeyError):
                    return None
            else:
                return None
        return tree

    @staticmethod
    def _view_resolved(resolved_paths, state):
        """Extract state values using pre-resolved absolute paths."""
        if isinstance(resolved_paths, tuple):
            return Core._get_path(state, resolved_paths)
        elif isinstance(resolved_paths, dict):
            result = {}
            for port_key, sub_paths in resolved_paths.items():
                value = Core._view_resolved(sub_paths, state)
                if value is not None:
                    result[port_key] = value
            return result

    def precompile_link(self, schema, state, link_path):
        """Precompile both view and project operations for a link.

        Convenience method that combines precompile_view and
        precompile_project for a process at the given path. The result
        is cached internally keyed by link_path. Call invalidate_link()
        or re-call this method to refresh after wiring changes.

        Args:
            schema: The full schema tree.
            state: The full state tree.
            link_path: Path to the link (process/step) in the tree.

        Returns:
            A dict with 'view' and 'project' compiled structures,
            or None if precompilation fails.
        """
        try:
            link_schema, link_state = self.traverse(schema, state, link_path)
            parent_path = link_path[:-1]

            compiled = {}

            # Compile view (inputs)
            compiled['view'] = self.precompile_view(schema, state, link_path)

            # Compile project (outputs)
            out_ports_schema = getattr(link_schema, '_outputs', None)
            out_wires = link_state.get('outputs') or {}
            if out_ports_schema is not None:
                compiled['project'] = self.precompile_project(
                    out_ports_schema, out_wires, parent_path,
                    full_schema=schema)
            else:
                compiled['project'] = None

            self._link_cache[tuple(link_path)] = compiled
            return compiled
        except DimensionalityError:
            # incompatible declared units are a real wire error; do not let the
            # broad fallback below swallow them into a slow-path None (3b)
            raise
        except Exception:
            return None

    def get_compiled_link(self, link_path):
        """Retrieve the cached compiled link structure for a path.

        Returns:
            The cached compiled dict, or None if not cached.
        """
        return self._link_cache.get(tuple(link_path))

    def invalidate_link(self, link_path):
        """Remove the cached compiled structure for a link path.

        Call this when wiring changes for a link so that the next
        precompile_link call rebuilds the compiled structure.
        """
        self._link_cache.pop(tuple(link_path), None)

    def precompile_project(self, ports_schema, wires, path, full_schema=None):
        """Precompile the schema resolution for project_ports.

        Returns a compiled structure that can be used by project_ports_fast
        to skip repeated schema resolution. Call once per process, then use
        project_ports_fast on each timestep.

        If `full_schema` is provided, also computes per-leaf unit
        conversion scales (port unit → state unit). The scale is the
        *inverse* of the view direction. Leaves with scale=1.0 use the
        existing zero-overhead 'leaf' kind. Non-trivial scales use
        'scaled_leaf' so the multiply happens at project time.

        Returns:
            A compiled projection structure, or None if the wires pattern
            is not supported for fast projection.
        """
        if isinstance(wires, str):
            wires = [wires]

        if isinstance(wires, (list, tuple)):
            destination = resolve_path(list(path) + list(wires))
            project_schema = self.resolve({}, ports_schema, path=destination)
            scale = 1.0
            if full_schema is not None:
                src_units = self._port_units(ports_schema)
                dst_units = self._schema_units_at_path(full_schema, destination)
                try:
                    scale = self._compute_unit_scale(src_units, dst_units)
                except DimensionalityError:
                    # incompatible declared units are a real wire error, not a
                    # benign fallback — surface them instead of silently passing 1.0
                    raise
                except Exception:
                    scale = 1.0
            if scale != 1.0:
                return ('scaled_leaf', destination, project_schema, scale)
            return ('leaf', destination, project_schema)

        elif isinstance(wires, dict):
            sub_compiled = []
            for key, subwires in wires.items():
                subports, _ = self.jump(ports_schema, {}, key)
                if subports is None:
                    continue
                sub = self.precompile_project(subports, subwires, path, full_schema)
                if sub is None:
                    return None
                sub_compiled.append((key, sub))

            # Precompute the merged schema
            project_schema = Node()
            for _, sub in sub_compiled:
                # sub[2] is project_schema for both leaf and dict kinds
                if sub[0] in ('leaf', 'scaled_leaf', 'dict'):
                    project_schema = resolve(project_schema, sub[2])
            return ('dict', sub_compiled, project_schema)

        return None

    @staticmethod
    def _set_nested(target, path, value):
        """Set a value at a nested path in a dict, creating intermediates.

        A `*` segment fans out: `value` must be a dict whose keys are the
        keys to expand into. For each (k, sub_value) in value, set the
        path with `*` replaced by `k` and the remaining path traversed.
        Multiple stars nest the expansion.
        """
        if not path:
            return
        # Find first star, if any
        star_idx = None
        for i, key in enumerate(path):
            if key == '*':
                star_idx = i
                break
        if star_idx is not None:
            prefix = path[:star_idx]
            suffix = path[star_idx+1:]
            # Walk to the prefix dict
            current = target
            for key in prefix:
                if key not in current:
                    current[key] = {}
                current = current[key]
            if not isinstance(value, dict):
                return
            for k, sub_value in value.items():
                if k not in current:
                    current[k] = {}
                Core._set_nested(current[k], suffix, sub_value)
            return
        # No star — original behavior
        current = target
        for key in path[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        current[path[-1]] = value

    @staticmethod
    def _merge_nested(target, source):
        """Recursively merge source dict into target dict."""
        for key, value in source.items():
            if key in target and isinstance(target[key], dict) and isinstance(value, dict):
                Core._merge_nested(target[key], value)
            else:
                target[key] = value

    def project_ports_fast(self, compiled, view):
        """Fast version of project_ports using precompiled schema.

        Args:
            compiled: Result from precompile_project.
            view: The process update values.

        Returns:
            (project_schema, project_state) tuple.
        """
        kind = compiled[0]

        if kind == 'leaf':
            _, destination, project_schema = compiled
            # Build nested dict directly instead of calling self.merge
            project_state = {}
            self._set_nested(project_state, destination, view)
            return project_schema, project_state

        elif kind == 'scaled_leaf':
            _, destination, project_schema, scale = compiled
            # Apply unit conversion (port unit → state unit) before storing.
            # The scale was computed once at compile time via pint and is
            # 1.0 in the common case (matching units).
            scaled_view = view * scale if view is not None else view
            project_state = {}
            self._set_nested(project_state, destination, scaled_view)
            return project_schema, project_state

        elif kind == 'dict':
            _, sub_compiled, full_schema = compiled
            if isinstance(view, list):
                result = [
                    self.project_ports_fast(('dict', sub_compiled, full_schema), state)
                    for state in view]
                project_schema = Tuple(_values=[item[0] for item in result])
                project_state = [item[1] for item in result]
                return project_schema, project_state
            else:
                project_state = {}
                project_schema = full_schema
                for key, sub in sub_compiled:
                    if key not in view:
                        continue
                    subview = view[key]
                    _, substate = self.project_ports_fast(sub, subview)
                    if substate is not None:
                        self._merge_nested(project_state, substate)
                return project_schema, project_state

    def project(self, schema, state, link_path, view, ports_key='outputs'):
        link_schema, link_state = self.traverse(schema, state, link_path)
        ports_schema = getattr(link_schema, f'_{ports_key}')
        wires = link_state.get(ports_key) or {}
        project_schema, project_state = self.project_ports(
            ports_schema,
            wires,
            link_path[:-1],
            view)

        return project_schema, project_state

    def combine(self, schema, state, update_schema, update_state):
        resolved = self.resolve(schema, update_schema)
        merged = self.merge(resolved, state, update_state)
        decode_schema, decode_state, _ = self.realize(resolved, merged)

        return decode_schema, decode_state

    def link_state(self, link, path):
        result_schema = {}
        result_state = {}

        instance = link.get('instance')

        if instance is not None:
            initial_state = instance.initial_state()

            if initial_state:
                for ports_key in ['inputs', 'outputs']:
                    ports_schema = link.get(f'_{ports_key}', {})
                    wires = link.get(ports_key, {})

                    project_schema, project_state = self.project_ports(ports_schema, wires, path[:-1], initial_state)
                    result_schema, result_state = self.combine(
                        result_schema, result_state,
                        project_schema, project_state)

        return result_schema, result_state

    def wire_schema(self, schema, state, wires, path=None):
        outcome = {}
        path = path or []

        if isinstance(wires, dict):
            for key, subwires in wires.items():
                outcome[key] = self.wire_schema(
                    schema,
                    state,
                    wires[key],
                    path)

        else:
            outcome, _ = self.traverse(schema, state, path + wires)

        return outcome

    def apply(self, schema, state, update, path=(), update_has_structural=None,
              events=None):
        """Apply a schema-aware update/patch; provides minimal context.

        ``update_has_structural`` is accepted for API compatibility with
        callers that already walked the update (e.g.
        ``Composite.apply_updates``); it is no longer consulted by this
        method since dispatch is uniform for all updates.

        ``events`` (optional list): when provided, structural events
        emitted by sentinel handlers (``_add`` -> ``NodeAdded``,
        ``_remove`` -> ``NodeRemoved``, ``_divide`` -> ``Divided``)
        are appended. ``None`` discards events (preserves the original
        2-tuple return).
        """
        if update is None:
            return state, []
        found = self.access(schema)

        if events is not None:
            from bigraph_schema.methods.events import install_sink, uninstall_sink
            prev = install_sink(events)
            try:
                return apply(found, state, update, path)
            finally:
                uninstall_sink(prev)
        return apply(found, state, update, path)

    def invalidate_caches(self):
        """Drop schema-derived caches that go stale on in-place schema
        mutation (notably ``apply(dict)``'s ``_divide`` branch, which
        pops mother keys and inserts daughter keys)."""
        self._promote_cache = collections.OrderedDict()

    def reconcile(self, schema, updates):
        """Reconcile multiple updates into a single combined update.

        Groups updates by destination path and combines them according
        to each schema type's reconciliation semantics. The result can
        be passed to apply() for a single atomic state update.

        Fast path: when there is only ONE non-None update, return it
        directly. If a ReconcileSummary sink is installed, walk the
        single update once to populate paths/has_structural — much
        cheaper than dispatching the full reconcile machinery just to
        observe the tree.

        Args:
            schema: The schema at the update target path.
            updates: List of updates to reconcile.

        Returns:
            A single reconciled update, or None if all updates are empty.
        """
        if not updates:
            return None
        non_none_count = 0
        single = None
        for u in updates:
            if u is not None:
                non_none_count += 1
                single = u
                if non_none_count > 1:
                    break
        if non_none_count == 0:
            return None
        if non_none_count == 1:
            from bigraph_schema.methods.events import (
                get_reconcile_sink, emit_to_reconcile_sink)
            sink = get_reconcile_sink()
            if sink is not None:
                emit_to_reconcile_sink(single, sink)
            return single
        # Multiple updates — dispatch to per-type reconcile, which
        # already walks the tree naturally and populates the sink via
        # its dict/Map handlers.
        found = self.access(schema)
        return reconcile(found, updates)


_cached_base_core = None
_cached_base_core_eager = None


def _isolated_copy(base):
    """Return a Core that shares nothing mutable with ``base``.

    ``copy.copy`` alone is a *shallow* copy: the new object would share
    the very same ``registry``, ``link_registry``, ``method_registry`` and
    cache dicts as ``base``, so registering a type on one leaks into all
    others. Here we shallow-copy the object (preserving cheaply-derived
    state like ``packages_distributions``) and then give the copy its own
    registry containers plus fresh, empty per-instance caches.

    The copy depth is deliberately container-level, not deep: registry
    *entries* are immutable schema nodes/dicts, so duplicating the dicts
    that hold them is enough to prevent key-level leakage between cores
    without the cost of deep-copying every schema.
    """
    import copy
    clone = copy.copy(base)
    clone.registry = dict(base.registry)
    # ``link_registry`` may be a LazyLinkRegistry: use its ``.copy()`` so
    # placeholders are preserved instead of being materialized (a plain
    # ``dict(...)`` would import every pending module). Falls back to ``dict``
    # for the eager/plain-dict case.
    _copy = getattr(base.link_registry, "copy", None)
    clone.link_registry = _copy() if callable(_copy) else dict(base.link_registry)
    clone.method_registry = dict(base.method_registry)
    clone.translator_registry = dict(base.translator_registry)
    # Fresh, empty per-instance caches so warm entries (and the id-keyed
    # witnesses they hold) never bleed between independently-allocated cores.
    clone._access_cache = collections.OrderedDict()
    clone._access_string_cache = {}
    clone._link_cache = {}
    clone._resolve_cache = collections.OrderedDict()
    clone._promote_cache = collections.OrderedDict()
    # The parse visitor closes over its owning core; rebind it to the clone.
    clone.parse_visitor = CoreVisitor(clone)
    return clone


def allocate_core(top=None, eager=None):
    """Allocate a new Core with all discovered packages.

    The base core (without ``top``) is built once and cached to avoid
    repeated expensive package discovery. Each call returns an *isolated*
    copy: it shares no mutable state with any other allocated core, so
    types/links/methods registered on one core never leak into another,
    while the base types from discovery are present on every copy. See
    :func:`_isolated_copy` for the (container-level) copy semantics.

    Discovery is LAZY by default: process modules are imported only when a
    process address is first resolved, so a cold ``allocate_core()`` no longer
    imports every (possibly heavy) package up front. ``core.link_registry``
    still enumerates every known process NAME without importing. Pass
    ``eager=True`` to force the classic behaviour of importing everything and
    populating a plain-dict registry (also toggled by
    ``BIGRAPH_SCHEMA_LAZY_DISCOVERY=0``). The lazy and eager base cores are
    cached separately.
    """
    global _cached_base_core, _cached_base_core_eager
    if top is None:
        cached = _cached_base_core_eager if eager else _cached_base_core
        if cached is not None:
            return _isolated_copy(cached)

    core = Core(BASE_TYPES)
    core = discover_packages(core, top, eager=eager)

    if top is None:
        if eager:
            _cached_base_core_eager = core
        else:
            _cached_base_core = core
        return _isolated_copy(core)

    return core
