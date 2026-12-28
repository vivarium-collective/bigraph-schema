"""Phase 3b: dimensionally-incompatible declared units no longer pass silently
as scale 1.0. The two wire-scale sites (``_collect_view_scales`` and
``precompile_project``) let pint's ``DimensionalityError`` surface instead of
swallowing it. Compatible units still convert; one-sided and benign cases still
fall back to 1.0.
"""
import pytest

from bigraph_schema import allocate_core


@pytest.fixture
def core():
    return allocate_core()


def _ftype(units):
    s = {'_type': 'float'}
    if units:
        s['_units'] = units
    return s


def _store(core, units):
    return core.access({'x': _ftype(units)})


def _port(core, units):
    return core.access(_ftype(units))


# --- _collect_view_scales (view/read path) --------------------------------

def test_view_scale_incompatible_units_raise(core):
    from pint import DimensionalityError
    full, port = _store(core, 'mol'), _port(core, 'fg')
    with pytest.raises(DimensionalityError):
        core._collect_view_scales(['x'], [], port, full)


def test_view_scale_compatible_units_still_convert(core):
    # g store, mg port -> 1 g reads as 1000 mg
    assert core._collect_view_scales(['x'], [], _port(core, 'mg'), _store(core, 'g')) == 1000.0


def test_view_scale_one_sided_units_pass_at_one(core):
    # exactly one side declares units: not a DimensionalityError, still 1.0
    assert core._collect_view_scales(['x'], [], _port(core, 'fg'), _store(core, None)) == 1.0
    assert core._collect_view_scales(['x'], [], _port(core, None), _store(core, 'fg')) == 1.0


def test_view_scale_unparseable_units_still_fall_back(core):
    # an unknown unit string is NOT a dimensionality error — benign fallback
    assert core._collect_view_scales(['x'], [], _port(core, 'not_a_unit_xyz'), _store(core, None)) == 1.0


# --- precompile_project (project/write path) ------------------------------

def test_project_incompatible_units_raise(core):
    from pint import DimensionalityError
    with pytest.raises(DimensionalityError):
        core.precompile_project(_port(core, 'fg'), ['x'], [], _store(core, 'mol'))


def test_project_compatible_units_still_scale(core):
    out = core.precompile_project(_port(core, 'g'), ['x'], [], _store(core, 'mg'))
    # a non-unit scale produces a 'scaled_leaf' node carrying the factor
    assert out[0] == 'scaled_leaf' and out[-1] == 1000.0
