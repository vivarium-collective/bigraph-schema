import pytest
import numpy as np
from bigraph_schema import allocate_core
from bigraph_schema.schema import Site, Float, Link
from bigraph_schema.assembly import ReactionRule, Absent, interfaces, find_matches, identity
from bigraph_schema.checked import (
    checked_tensor, checked_compose, checked_fill, checked_fire, checked_normal_form,
    document_digest, selections, ConstructionError,
)

def test_tensor_associativity_and_unit():
    a,b,c = {"a": Float()}, {"b": Float()}, {"c": Float()}
    assert checked_tensor(checked_tensor(a,b),c) == checked_tensor(a,checked_tensor(b,c))
    assert checked_tensor({},a) == a == checked_tensor(a,{})
    with pytest.raises(ConstructionError, match="SUPPORT_COLLISION"):
        checked_tensor(a,a)

def test_identity_faces_are_checked():
    a = {"a": Site()}
    inner,outer = interfaces(a,strict=True)
    assert checked_compose(identity(outer),a) == a
    assert checked_compose(a,identity(inner)) == a
    with pytest.raises(ConstructionError, match="FACE_MISMATCH"):
        checked_compose(identity(inner),a)

def test_place_composition_and_associativity():
    a={"a":Site()}; b={"b":{"s":Site()}}; c={"c":Float()}
    assert checked_compose(checked_compose(a,b),c) == checked_compose(a,checked_compose(b,c))

def test_duplicate_open_port_rejected():
    one = Link(_inputs={"x":Float()})
    a={"left":one,"right":one}
    with pytest.raises(ValueError,match="ambiguous open name"):
        interfaces(a,strict=True)

def test_fill_alias_and_open():
    core=allocate_core()
    doc={"cell":{"p":Site(_sort="float")}}
    with pytest.raises(ConstructionError,match="DUPLICATE_BINDING"):
        checked_fill(core,doc,{"p":1.0,"cell/p":1.0})
    with pytest.raises(ConstructionError,match="OPEN_SITES"):
        checked_fill(core,doc,{})
    assert checked_fill(core,doc,{"p":2.0})["cell"]["p"]._default == 2.0
    with pytest.raises(ConstructionError,match="FILL_REJECTED"):
        checked_fill(core,doc,{"p":"wrong"})

def rule():
    return ReactionRule(redex={"cap":{"_type":"cap"},"proc":Absent()},
                        reactum={"proc":{"_type":"process"}},label="lower")

def test_all_assignments_at_same_path_are_visible():
    state={"cell":{"a":{"_type":"cap"},"b":{"_type":"cap"}}}
    r=rule()
    assert len(find_matches(state,r.redex))==1
    options=selections(state,r)
    assert len(options)==2
    with pytest.raises(ConstructionError,match="AMBIGUOUS_MATCH"):
        checked_fire(state,r)
    selected=next(s for s in options if dict(s.key_map)["cap"]=="b")
    out,_=checked_fire(state,r,selected)
    assert out["cell"]["a"] == state["cell"]["a"] and "b" not in out["cell"]
    assert "proc" in out["cell"]
    with pytest.raises(ConstructionError,match="STALE_SELECTION"):
        checked_fire({"cell":state["cell"],"new":1},r,selected)

def test_nested_assignments_visible_and_frame_preserved():
    r=ReactionRule(redex={"cap":{"_type":"cap","val":Site()}},reactum={"run":{"config":Site()}},
                   instantiation={"config":"val"},label="nested")
    state={"cell":{"a":{"_type":"cap","v1":1,"v2":2},"keep":42}}
    assert len(selections(state,r))==2
    assert state["cell"]["keep"]==42

def test_frame_collision_and_no_match():
    r=ReactionRule(redex={"a":{"_type":"cap"}},reactum={"keep":3},label="collision")
    with pytest.raises(ConstructionError,match="FRAME_COLLISION"):
        checked_fire({"a":{"_type":"cap"},"keep":1},r)
    with pytest.raises(ConstructionError,match="NO_MATCH"):
        checked_fire({},r)

def test_normal_form_trace_and_budget():
    src={"cell":{"cap":{"_type":"cap"}}}
    out, trace=checked_normal_form(src,[rule()],abstract_types={"cap"},max_steps=1)
    assert len(trace)==1 and trace[0]["before"]==document_digest(src)
    assert trace[0]["after"]==document_digest(out)
    with pytest.raises(ConstructionError,match="BUDGET_EXHAUSTED"):
        checked_normal_form(src,[rule()],max_steps=0)
    with pytest.raises(ConstructionError,match="ABSTRACT_REMAINS"):
        checked_normal_form(src,[],abstract_types={"cap"})

def test_native_annotated_array_defaults():
    c=allocate_core()
    schema,state,_=c.realize(None,{"x":{"_type":"array","_shape":[2,2],"_data":"float64","_default":[[1.,2.],[3.,4.]]}})
    np.testing.assert_array_equal(state["x"],[[1.,2.],[3.,4.]])
    assert schema["x"]._shape==(2,2)
