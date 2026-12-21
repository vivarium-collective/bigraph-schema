"""Cost annotation on a ProcessContract — a performance profile (not a truth-valued
condition), carried as an `annotate` amendment that merges into the `cost` field. It
composes by SUM along a composite's dataflow, not by discharge (see the composite
derivation), so it gets its own slot rather than joining requires/ensures."""
from bigraph_schema.contract import ProcessContract, annotate_cost


def test_annotate_cost_sets_the_cost_field():
    c = annotate_cost(ProcessContract(), per_step_seconds=0.012,
                      complexity='O(n**2)', parallelizable=True)
    assert c.cost['per_step_seconds'] == 0.012
    assert c.cost['complexity'] == 'O(n**2)'
    assert c.cost['parallelizable'] is True


def test_annotate_cost_is_pure_and_monotone_merge():
    base = annotate_cost(ProcessContract(), per_step_seconds=0.01)
    more = annotate_cost(base, releases_gil=True)
    # original untouched; later annotation merges in (does not drop the first)
    assert 'releases_gil' not in base.cost
    assert more.cost == {'per_step_seconds': 0.01, 'releases_gil': True}


def test_cost_round_trips_through_to_dict():
    c = annotate_cost(ProcessContract(), per_step_seconds=0.5)
    assert c.to_dict()['cost'] == {'per_step_seconds': 0.5}
