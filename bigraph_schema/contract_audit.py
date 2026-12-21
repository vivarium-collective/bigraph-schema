"""Static audit of a ProcessContract: well-formedness, narrow soundness, and a
completeness grade. Pure analysis — never runs the process, never raises on a
well-formed-but-incomplete contract."""
from __future__ import annotations
from dataclasses import dataclass, field

from bigraph_schema.contract_expr import parse, names_in, ExprError
from bigraph_schema.contract import trust_rank as _trust_rank

try:
    from bigraph_schema.units import units as _unit_registry  # the shared pint registry
except Exception:  # noqa: BLE001 — units optional; absence is not an audit error
    _unit_registry = None

_BARE = frozenset({'float', 'int', 'integer', 'number', 'string', 'boolean', 'bool', 'any'})

@dataclass
class Finding:
    severity: str   # 'error' | 'warning' | 'info'
    code: str
    where: str
    message: str
    # Optional graded fields, set by leveled audits (e.g. the study L0-L5 audit)
    # that ride this same record; the composite contract audit leaves them None.
    level: str | None = None   # e.g. 'L0'..'L5'
    tier: str | None = None    # e.g. 'hard' | 'soft'
    score: float | None = None

@dataclass
class AuditReport:
    ok: bool
    findings: list = field(default_factory=list)
    grade: float | None = None   # optional completeness/sufficiency grade in [0, 1]
    # The weakest trust rank among the contract's guarantees (post / invariant
    # conditions); None when it makes none. Lets a composite take the minimum trust
    # along a chain — the proven-solver payoff is only as strong as its weakest link.
    trust_floor: int | None = None

def _port_constrained(port_type) -> bool:
    if isinstance(port_type, dict):
        keys = set(port_type)
        return bool(keys & {'_min', '_max', '_units', '_values'}) or port_type.get('_type') not in _BARE | {None}
    if isinstance(port_type, str):
        base = port_type.split('[', 1)[0].split('{', 1)[0].strip()
        return base not in _BARE or ('[' in port_type)
    return False

def completeness(contract) -> float:
    face = contract.face or {}
    ports = list((face.get('inputs') or {}).values()) + list((face.get('outputs') or {}).values())
    if not ports:
        port_score = 0.0
    else:
        port_score = sum(1 for p in ports if _port_constrained(p)) / len(ports)
    predicate_bonus = 0.25 if contract.conditions() else 0.0
    return min(1.0, 0.75 * port_score + predicate_bonus)

def audit_face(core, face, *, conditions=None) -> list:
    """Audit a raw contract *face* (an ``{'inputs': {...}, 'outputs': {...}}``
    port-type dict) plus optional declarative predicate ``conditions`` (each a
    ``{'name', 'expr', ...}`` dict), returning a list of :class:`Finding`.

    This is the typed audit kernel shared by the composite contract audit
    (``audit_contract``, below, which passes a ``ProcessContract``'s face +
    conditions) and the study-level ``contract.face`` audit in viva-superpowers,
    so both levels run the same port/predicate well-formedness checks. Pure
    analysis: it never runs anything and never raises on a well-formed-but-
    incomplete face.
    """
    findings = []
    face = face or {}
    in_ports = set((face.get('inputs') or {}).keys())
    out_ports = set((face.get('outputs') or {}).keys())
    for predicate in (conditions or []):
        name = predicate.get('name', '?')
        expr = predicate.get('expr')
        # Honesty guardrail: a condition may not claim it is proven without naming
        # the proof. narrow_condition blocks this at authoring; this catches a
        # condition that reached the audit another way (deserialized, hand-built).
        proof = predicate.get('proof')
        if predicate.get('trust') == 'proven' and not (isinstance(proof, str) and proof.strip()):
            findings.append(Finding('error', 'unsubstantiated_proof', f'condition:{name}',
                                    "trust='proven' without a proof reference"))
        if not expr:
            findings.append(Finding('error', 'malformed_condition', f'condition:{name}', 'condition has no expr'))
            continue
        try:
            ast = parse(expr)
        except ExprError as error:
            findings.append(Finding('error', 'expr_parse', f'condition:{name}', str(error)))
            continue
        for path in names_in(ast):
            root, port = path[0], (path[1] if len(path) > 1 else None)
            if root == 'inputs' and port not in in_ports:
                findings.append(Finding('error', 'unknown_port', f'predicate:{name}', f'inputs.{port} is not a declared input port'))
            elif root == 'outputs' and port not in out_ports:
                findings.append(Finding('error', 'unknown_port', f'predicate:{name}', f'outputs.{port} is not a declared output port'))
            elif root not in {'inputs', 'outputs', 'config', 'state'}:
                findings.append(Finding('error', 'unknown_root', f'predicate:{name}', f'{root} is not a valid reference root'))
    for direction in ('inputs', 'outputs'):
        for port, port_type in (face.get(direction) or {}).items():
            if not isinstance(port_type, dict):
                continue
            lo, hi = port_type.get('_min'), port_type.get('_max')
            for edge_name, edge_val in (('_min', lo), ('_max', hi)):
                if edge_val is not None and not isinstance(edge_val, (int, float)):
                    findings.append(Finding('error', 'bad_range', f'{direction}.{port}', f'{edge_name} must be numeric, got {edge_val!r}'))
            if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo > hi:
                findings.append(Finding('error', 'bad_range', f'{direction}.{port}', f'_min {lo} > _max {hi}'))
            unit = port_type.get('_units')
            if unit and _unit_registry is not None:
                try:
                    _unit_registry.Unit(unit)
                except Exception:  # noqa: BLE001 — a bad unit string is the finding
                    findings.append(Finding('error', 'bad_units', f'{direction}.{port}', f'cannot parse units {unit!r}'))
    return findings


def _credited_trust(condition):
    """The trust a condition may be CREDITED with for the floor: a ``proven`` claim
    with no valid proof reference is not credited as proven (it is also flagged
    ``unsubstantiated_proof``), so the aggregate the design sends up a composite
    chain can never launder a fabricated guarantee."""
    trust = condition.get('trust')
    if trust == 'proven':
        proof = condition.get('proof')
        if not (isinstance(proof, str) and proof.strip()):
            return 'axiom'
    return trust


def audit_contract(core, contract) -> AuditReport:
    """Static audit of a ``ProcessContract``: routes its face + declarative
    conditions through :func:`audit_face`, then appends a completeness grade.
    Pure analysis — never runs the process, never raises on a well-formed-but-
    incomplete contract."""
    findings = audit_face(core, contract.face or {}, conditions=contract.conditions())
    grade = completeness(contract)
    findings.append(Finding('info', 'completeness', 'contract', f'completeness grade {grade:.2f}'))
    guarantees = contract.conditions(kind='post') + contract.conditions(kind='invariant')
    trust_floor = (min(_trust_rank(_credited_trust(g)) for g in guarantees)
                   if guarantees else None)
    return AuditReport(ok=not any(f.severity == 'error' for f in findings),
                       findings=findings, grade=grade, trust_floor=trust_floor)
