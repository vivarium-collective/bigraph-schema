"""Layer 2 engine: the interval-lattice MEET — the weakest guarantee that every
writer of a shared store satisfies (used to derive a Composite's ensures when
several edges write one bridge-output store). Sound under-claim: a key not
guaranteed by every writer is dropped; the common interval is the UNION hull."""
from bigraph_schema.contract_discharge import (
    Interval, interval_hull, meet,
)


def test_interval_hull_widens_to_cover_both():
    # [5, inf) ∪ [0, inf) = [0, inf)
    a = Interval(5.0, True, float('inf'), False)
    b = Interval(0.0, True, float('inf'), False)
    h = interval_hull(a, b)
    assert h.lo == 0.0 and h.lo_closed and h.hi == float('inf')


def test_interval_hull_endpoint_closedness_is_union():
    # (0, 3] ∪ [0, 3) = [0, 3]  (closed if EITHER side is closed at that endpoint)
    a = Interval(0.0, False, 3.0, True)
    b = Interval(0.0, True, 3.0, False)
    h = interval_hull(a, b)
    assert h.lo == 0.0 and h.lo_closed is True
    assert h.hi == 3.0 and h.hi_closed is True


def test_meet_of_two_writers_is_the_weaker_bound():
    # one writer guarantees x >= 5, the other x >= 0 → composite guarantees x >= 0
    # (atom guarantees are reconstructed canonically from the hull interval)
    assert meet([['state.x >= 5'], ['state.x >= 0']]) == ['state.x >= 0.0']


def test_meet_single_writer_returns_its_guarantee():
    assert meet([['state.x >= 0']]) == ['state.x >= 0.0']


def test_meet_drops_a_key_not_guaranteed_by_every_writer():
    # only one writer constrains x → the composite cannot guarantee anything about x
    assert meet([['state.x >= 0'], ['state.y >= 0']]) == []


def test_meet_two_sided_hull_yields_two_bound_exprs():
    # [0,10] ∪ [5,20] = [0,20] → lower and upper atom
    got = meet([['state.x >= 0', 'state.x <= 10'],
                ['state.x >= 5', 'state.x <= 20']])
    assert set(got) == {'state.x >= 0.0', 'state.x <= 20.0'}


def test_meet_keeps_identical_non_atom_drops_differing():
    same = 'sum(outputs.m) == sum(inputs.m)'
    assert meet([[same], [same]]) == [same]
    assert meet([[same], ['sum(outputs.m) == 0']]) == []
