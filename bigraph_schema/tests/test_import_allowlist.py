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
