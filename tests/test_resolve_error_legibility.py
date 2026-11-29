"""The fallback resolve() error must be legible (paired-trial INC-005).

A value resolved against a type schema (e.g. a store declared
{'_type': 'overwrite[float]', '_value': 0.0}) used to raise an opaque
'cannot resolve types, not schemas: Float / 0.0' naming neither the locus
nor the cause. It now labels type-vs-value, names the path, and gives the remedy.
"""
import pytest

from bigraph_schema.methods.resolve import resolve


def test_fallback_error_is_legible_with_path():
    with pytest.raises(Exception) as e:
        resolve("Float", 0.0, path=("stores", "bado_flux"))
    msg = str(e.value)
    assert "stores/bado_flux" in msg          # locus named
    assert "type/schema" in msg and "value" in msg  # sides labelled
    assert "PORT" in msg                       # the actionable remedy


def test_fallback_error_without_path_still_labelled():
    with pytest.raises(Exception) as e:
        resolve("Float", 0.0)
    m = str(e.value)
    assert "cannot resolve types, not schemas" in m and "type/schema" in m
