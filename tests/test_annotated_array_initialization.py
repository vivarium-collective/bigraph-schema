"""Regression for explicit native array store declarations."""
import numpy as np
from bigraph_schema import allocate_core

def test_annotated_array_default_is_data_not_metadata():
    c = allocate_core()
    schema, state, _ = c.realize(None, {
        "x": {"_type":"array","_shape":[2,2],"_data":"float64",
              "_default":[[1.,2.],[3.,4.]]}
    })
    np.testing.assert_array_equal(state["x"], [[1.,2.],[3.,4.]])
    assert schema["x"]._shape == (2,2)

def test_annotated_array_without_default():
    c = allocate_core()
    schema, state, _ = c.realize(None, {
        "x": {"_type":"array","_shape":[2,3],"_data":"float64"}
    })
    assert state["x"].shape == (2,3)
    assert state["x"].dtype == np.float64
    np.testing.assert_array_equal(state["x"], np.zeros((2,3)))
