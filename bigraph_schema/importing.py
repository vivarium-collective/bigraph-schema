"""Import allowlist for document-driven dynamic resolution.

``realize()`` and the process-address protocol resolve document-authored strings
(a ``function`` reference, an ``object[module.Class]`` type, a derived-function
``builder``, a ``local:!module.Class`` address) to Python modules and attributes
with ``importlib.import_module`` + ``getattr``. Importing a module executes its
top-level code, and one path (the derived-function builder) then *calls* the
resolved object with document-controlled data — so an unrestricted import from
untrusted document content is remote code execution (GHSA-4985-344h-4qmm).

This module is the single choke point. Every document-driven import goes through
:func:`safe_import`, which refuses any module outside the application's trust
boundary.

Trust boundary (an allowlist with NO hand-maintained list):

1. Any module whose top-level package belongs to an **installed distribution**
   (``importlib.metadata.packages_distributions()``). That set is the project's
   dependency closure — its ``pyproject`` dependencies, effectively — maintained
   by the installer, not by hand. The Python standard library ships no
   distribution metadata, so ``os``, ``subprocess``, ``ctypes``, ``socket``,
   ``builtins`` … are NOT in the set and are refused: the RCE primitives are
   excluded for free.
2. When a ``core`` is supplied: the top-level package of any **registered**
   type/link/method's ``__module__``. This covers a workspace package placed on
   ``sys.path`` but not pip-installed, once its processes are registered.
3. When a ``core`` is supplied: a package **explicitly** allowed via
   ``core.allow_import(pkg)`` — the escape hatch for a non-installed,
   non-registered module the application nonetheless trusts.

Strict mode drops rule 1 (require a registered or explicitly-allowed module — the
tighter "application-controlled allowlist" posture): set the environment variable
``BIGRAPH_SCHEMA_IMPORT_STRICT=1`` or ``core.trust_installed_distributions = False``.
"""

import os
import importlib
import importlib.metadata
import functools


class ImportPermissionError(ImportError):
    """A document named a module outside the import allowlist (see this module)."""


@functools.lru_cache(maxsize=1)
def _installed_top_packages() -> frozenset:
    """Top-level import package names that belong to an installed distribution.

    Cached: the installed set does not change within a process under any normal
    workflow. Call :func:`invalidate_caches` after installing a package at
    runtime (tests do)."""
    try:
        return frozenset(importlib.metadata.packages_distributions().keys())
    except Exception:  # pragma: no cover - metadata backend failure
        return frozenset()


def invalidate_caches() -> None:
    """Drop the cached installed-package set (after a runtime install)."""
    _installed_top_packages.cache_clear()


def _registered_top_packages(core) -> set:
    """Top-level packages of the modules of everything registered on ``core``."""
    tops: set = set()
    if core is None:
        return tops
    for reg in ("link_registry", "method_registry", "registry"):
        for value in (getattr(core, reg, {}) or {}).values():
            mod = getattr(value, "__module__", None)
            if isinstance(mod, str) and mod:
                tops.add(mod.split(".", 1)[0])
    return tops


def _strict(core) -> bool:
    if os.environ.get("BIGRAPH_SCHEMA_IMPORT_STRICT") in ("1", "true", "True"):
        return True
    return core is not None and getattr(core, "trust_installed_distributions", True) is False


def module_allowed(module_name: str, core=None) -> bool:
    """True iff a document may import ``module_name`` (see module docstring)."""
    if not isinstance(module_name, str) or not module_name:
        return False
    top = module_name.split(".", 1)[0]
    if core is not None:
        if top in getattr(core, "_import_allow", ()):
            return True
        if top in _registered_top_packages(core):
            return True
    if not _strict(core) and top in _installed_top_packages():
        return True
    return False


def safe_import(module_name: str, *, sink: str, core=None):
    """Import ``module_name`` iff the allowlist permits it, else raise.

    ``sink`` names the document field being resolved, for the error message.
    All document-driven imports in bigraph-schema (and process-bigraph) funnel
    through here."""
    if not module_allowed(module_name, core):
        raise ImportPermissionError(
            f"refusing to import {module_name!r} named by document field "
            f"({sink}): it is not part of an installed distribution, a registered "
            f"module, or an explicitly allowed package. This blocks arbitrary-"
            f"code execution from untrusted documents (GHSA-4985-344h-4qmm). If "
            f"this module is trusted, install it as a distribution, register its "
            f"process/type, or call core.allow_import({module_name.split('.', 1)[0]!r})."
        )
    return importlib.import_module(module_name)
