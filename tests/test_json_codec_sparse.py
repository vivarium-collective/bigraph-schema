"""scipy.sparse matrices round-trip through the schema-agnostic JSON codec.

Regression for: ``json.dumps(..., cls=BigraphJSONEncoder)`` refused a scipy
sparse matrix (``TypeError: Object of type csr_matrix is not JSON serializable``),
which blocked exporting a composite whose state carries one (v2ecoli's
``cistron_tu_mapping_matrix``). The encoding is generic: any scipy sparse matrix
is serialised self-contained in the document.
"""

import json

import pytest

from bigraph_schema.json_codec import BigraphJSONEncoder, dumps, loads

sp = pytest.importorskip("scipy.sparse")
np = pytest.importorskip("numpy")


def _round_trip(matrix):
    return loads(json.dumps({"m": matrix}, cls=BigraphJSONEncoder))["m"]


def _assert_same(a, b):
    assert a.format == b.format
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    assert (a != b).nnz == 0


def test_csr_round_trip_preserves_values_dtype_and_format():
    m = sp.csr_matrix(np.array([[0, 3, 0], [1, 0, 2], [0, 0, 0]], dtype=np.int64))
    _assert_same(m, _round_trip(m))


def test_csc_round_trip_preserves_values_dtype_and_format():
    m = sp.csc_matrix(np.array([[0.5, 0.0], [0.0, 2.25], [1e-300, 0.0]]))
    _assert_same(m, _round_trip(m))


def test_coo_round_trip_preserves_values_dtype_and_format():
    m = sp.coo_matrix(np.array([[0, 7], [8, 0]], dtype=np.float64))
    _assert_same(m, _round_trip(m))


def test_empty_sparse_matrix_round_trips():
    m = sp.csr_matrix((4, 5), dtype=np.int64)
    _assert_same(m, _round_trip(m))


def test_other_formats_come_back_as_coo_with_the_same_values():
    m = sp.lil_matrix(np.array([[1.0, 0.0], [0.0, 4.0]]))
    back = _round_trip(m)
    assert back.format == "coo"
    assert (back.toarray() == m.toarray()).all()


def test_sparse_matrix_survives_dumps_and_loads():
    m = sp.random(50, 40, density=0.1, format="csr", random_state=0, dtype=np.float64)
    _assert_same(m, loads(dumps({"m": m}))["m"])
