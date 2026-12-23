"""Import allowlist for document-driven dynamic resolution (GHSA-4985-344h-4qmm).

A document must not be able to make ``realize()`` or the process-address protocol
import and call an arbitrary module. These tests pin that every document-driven
import is gated by ``bigraph_schema.importing`` — stdlib RCE primitives are
refused through every sink and every amplifier (JSON smuggled through a string
value, through a map value), while installed/registered/explicitly-allowed
modules still resolve.
"""

import pytest

from bigraph_schema import allocate_core
from bigraph_schema.importing import (
    safe_import,
    module_allowed,
    ImportPermissionError,
)
from bigraph_schema.protocols import local_lookup


@pytest.fixture
def core():
    return allocate_core()


# --- the gate itself --------------------------------------------------------

def test_stdlib_is_refused(core):
    # stdlib ships no distribution metadata → never allowed (the RCE primitives).
    for mod in ("os", "subprocess", "ctypes", "socket", "builtins", "pty"):
        assert module_allowed(mod, core) is False
        with pytest.raises(ImportPermissionError):
            safe_import(mod, sink="test", core=core)


def test_installed_distribution_is_allowed(core):
    # bigraph_schema and numpy are installed distributions → importable.
    assert module_allowed("bigraph_schema.core", core) is True
    assert module_allowed("numpy", core) is True
    mod = safe_import("bigraph_schema.core", sink="test", core=core)
    assert hasattr(mod, "allocate_core")


def test_explicit_allow_opens_a_package(core):
    assert module_allowed("totally_not_installed_pkg.sub", core) is False
    core.allow_import("totally_not_installed_pkg")
    assert module_allowed("totally_not_installed_pkg.sub", core) is True


def test_strict_mode_drops_installed_distributions(core):
    # numpy is installed but NOT registered as a process/type → in strict mode a
    # bare installed distribution is no longer enough.
    assert module_allowed("numpy", core) is True
    core.trust_installed_distributions = False
    assert module_allowed("numpy", core) is False
    core.allow_import("numpy")
    assert module_allowed("numpy", core) is True


def test_no_core_still_refuses_stdlib():
    # The distribution check works without a core (framework-internal callers).
    assert module_allowed("os") is False
    assert module_allowed("bigraph_schema") is True


# --- the sinks in realize() -------------------------------------------------

def test_function_reference_sink_refuses_stdlib(core):
    schema = core.access("function")
    with pytest.raises(ImportPermissionError):
        core.realize(schema, {"module": "os", "attribute": "system"})


def test_function_reference_sink_allows_installed(core):
    schema = core.access("function")
    _, func, _ = core.realize(
        schema, {"module": "bigraph_schema.core", "attribute": "allocate_core"})
    assert callable(func)


def test_object_class_sink_refuses_stdlib(core):
    schema = core.access("object[subprocess.Popen]")
    with pytest.raises(ImportPermissionError):
        core.realize(schema, {"_class": "subprocess.Popen", "_schema": {}, "fields": {}})


def test_derived_builder_sink_refuses_and_does_not_call(core):
    # The builder path IMPORTS then CALLS — the refusal must happen before the
    # call, so a document can never invoke e.g. os.system.
    schema = core.access("object[bigraph_schema.edge.Edge]")
    encode = {
        "_class": "bigraph_schema.edge.Edge",
        "_schema": {"seed": "integer", "evil": "derived_function"},
        "fields": {
            "seed": 1,
            "evil": {"source_field": "seed", "builder": "os.system"},
        },
    }
    with pytest.raises(ImportPermissionError):
        core.realize(schema, encode)


# --- amplifiers: JSON smuggled through plain string / map values ------------

def test_json_string_amplifier_is_gated(core):
    # A List realizer json.loads a string starting with '[' then realizes each
    # element — a Function dict naming os must still be refused.
    schema = core.access("list[function]")
    with pytest.raises(ImportPermissionError):
        core.realize(schema, '[{"module": "os", "attribute": "system"}]')


def test_map_value_amplifier_is_gated(core):
    schema = core.access("map[function]")
    with pytest.raises(ImportPermissionError):
        core.realize(schema, '{"k": {"module": "os", "attribute": "system"}}')


# --- the process-address protocol -------------------------------------------

def test_address_protocol_refuses_stdlib(core):
    with pytest.raises(ImportPermissionError):
        local_lookup(core, "!os.system")


def test_address_protocol_allows_installed(core):
    resolved = local_lookup(core, "!bigraph_schema.edge.Edge")
    assert resolved is not None
    assert getattr(resolved, "__name__", None) == "Edge"


# --- re-export / drill-in: resolved object ORIGIN must also be allowed -------
#
# safe_import gates the module NAMED by the document, but a getattr drill-in can
# walk from an allowed module into an attribute that is itself a stdlib module
# (an allowed module's own ``import os`` / ``import importlib``) or a function
# defined in one (a ``from os import system`` re-export). The resolved object's
# own origin must be re-checked against the same allowlist (GHSA-4985-344h-4qmm,
# re-export bypass reported by Alex Patrie).

def test_function_instance_drillin_to_stdlib_module_is_refused(core):
    # module is ALLOWED, but ``instance`` drills into a stdlib module it imports
    # and ``attribute`` pulls an RCE primitive (importlib.import_module) out.
    schema = core.access("function")
    with pytest.raises(ImportPermissionError):
        core.realize(schema, {
            "module": "bigraph_schema.core",
            "instance": "importlib",
            "attribute": "import_module",
        })


def test_function_instance_drillin_to_os_system_is_refused(core):
    schema = core.access("function")
    with pytest.raises(ImportPermissionError):
        core.realize(schema, {
            "module": "bigraph_schema.importing",
            "instance": "os",
            "attribute": "system",
        })


def test_function_attribute_resolving_stdlib_module_is_refused(core):
    # ``attribute`` names a stdlib module the allowed module imports — the
    # resolved object is the ``os`` module itself.
    schema = core.access("function")
    with pytest.raises(ImportPermissionError):
        core.realize(schema, {
            "module": "bigraph_schema.importing",
            "attribute": "os",
        })


def test_object_class_drillin_to_stdlib_module_is_refused(core):
    # ``_class`` names ``<allowed module>.os`` → the resolved class is the os
    # module, reached by drilling through an allowed module's import.
    schema = core.access("object[bigraph_schema.edge.Edge]")
    with pytest.raises(ImportPermissionError):
        core.realize(schema, {
            "_class": "bigraph_schema.importing.os",
            "_schema": {},
            "fields": {},
        })


def test_derived_builder_drillin_is_refused_before_call(monkeypatch):
    # An allowed module re-exports a stdlib callable under a benign name. The
    # builder path imports the allowed module and getattrs that name — the
    # refusal must happen on the resolved object's ORIGIN, before it is CALLED.
    import os
    import bigraph_schema.importing as allowed_mod
    monkeypatch.setattr(allowed_mod, "run_cmd", os.system, raising=False)
    core = allocate_core()
    schema = core.access("object[bigraph_schema.edge.Edge]")
    encode = {
        "_class": "bigraph_schema.edge.Edge",
        "_schema": {"seed": "integer", "evil": "derived_function"},
        "fields": {
            "seed": 1,
            "evil": {"source_field": "seed",
                     "builder": "bigraph_schema.importing.run_cmd"},
        },
    }
    with pytest.raises(ImportPermissionError):
        core.realize(schema, encode)


def test_address_protocol_drillin_to_stdlib_is_refused(core):
    # ``!<allowed module>.os`` resolves the os module via an allowed module.
    with pytest.raises(ImportPermissionError):
        local_lookup(core, "!bigraph_schema.importing.os")
