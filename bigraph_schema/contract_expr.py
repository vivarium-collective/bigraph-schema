"""A tiny, safe expression language for contract predicates.

parse() -> an Expr tree (frozen); names_in() -> referenced port/config/state
paths. NEVER uses eval/exec: the string is parsed with the stdlib ``ast`` module
and every node is checked against a whitelist before a hand-written parser builds
the frozen Expr tree.
"""
from __future__ import annotations
import ast as _ast
import operator as _operator
from dataclasses import dataclass

class ExprError(ValueError):
    """A contract expression is malformed or uses a disallowed construct."""

class EvalError(ExprError):
    """A contract expression cannot be evaluated against the given environment —
    a referenced path is absent, or the values have the wrong shape or type. The
    caller treats this as *not checkable* (skip), never as a violation."""

REDUCERS = frozenset({'sum', 'min', 'max', 'abs', 'all', 'any'})
_CMP = {_ast.Eq: '==', _ast.NotEq: '!=', _ast.Lt: '<', _ast.LtE: '<=', _ast.Gt: '>', _ast.GtE: '>='}
_BIN = {_ast.Add: '+', _ast.Sub: '-', _ast.Mult: '*', _ast.Div: '/'}

@dataclass(frozen=True)
class Expr:
    kind: str           # 'name' | 'lit' | 'cmp' | 'bin' | 'neg' | 'call'
    value: object = None
    op: str = ''
    args: tuple = ()

def parse(expr: str) -> Expr:
    if not isinstance(expr, str) or not expr.strip():
        raise ExprError('expression must be a non-empty string')
    try:
        tree = _ast.parse(expr, mode='eval').body
    except SyntaxError as error:
        raise ExprError(f'could not parse {expr!r}: {error.msg}') from None
    return _convert(tree, expr)

def _convert(node, expr):
    if isinstance(node, _ast.Constant):
        if isinstance(node.value, (int, float, bool, str)):
            return Expr('lit', value=node.value)
        raise ExprError(f'unsupported literal in {expr!r}')
    if isinstance(node, _ast.Name):
        if node.id == 'tol':
            return Expr('name', value=('tol',))
        raise ExprError(f'bare name {node.id!r} — use a path like inputs.x (only `tol` is bare)')
    if isinstance(node, _ast.Attribute):
        return Expr('name', value=_path(node, expr))
    if isinstance(node, _ast.UnaryOp) and isinstance(node.op, _ast.USub):
        return Expr('neg', args=(_convert(node.operand, expr),))
    if isinstance(node, _ast.BinOp) and type(node.op) in _BIN:
        return Expr('bin', op=_BIN[type(node.op)], args=(_convert(node.left, expr), _convert(node.right, expr)))
    if isinstance(node, _ast.Compare):
        if len(node.ops) != 1 or type(node.ops[0]) not in _CMP:
            raise ExprError(f'only a single simple comparison is allowed in {expr!r}')
        return Expr('cmp', op=_CMP[type(node.ops[0])], args=(_convert(node.left, expr), _convert(node.comparators[0], expr)))
    if isinstance(node, _ast.Call):
        if not isinstance(node.func, _ast.Name) or node.func.id not in REDUCERS:
            raise ExprError(f'only the reducers {sorted(REDUCERS)} may be called, not {_ast.dump(node.func)}')
        if node.keywords:
            raise ExprError('reducers take no keyword arguments')
        if len(node.args) != 1:
            raise ExprError(f'{node.func.id}() takes exactly 1 argument, got {len(node.args)}')
        return Expr('call', op=node.func.id, args=tuple(_convert(a, expr) for a in node.args))
    raise ExprError(f'disallowed construct {type(node).__name__} in {expr!r}')

def _path(node, expr):
    parts = []
    while isinstance(node, _ast.Attribute):
        if node.attr.startswith('__'):
            raise ExprError(f'dunder path segment {node.attr!r} not allowed in {expr!r}')
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, _ast.Name):
        raise ExprError(f'a name path must start at a bare root (inputs/outputs/config/state) in {expr!r}')
    parts.append(node.id)
    return tuple(reversed(parts))

_ARITH = {'+': _operator.add, '-': _operator.sub, '*': _operator.mul, '/': _operator.truediv}
_COMPARE = {'==': _operator.eq, '!=': _operator.ne, '<': _operator.lt,
            '<=': _operator.le, '>': _operator.gt, '>=': _operator.ge}


def _is_seq(value):
    """A sized value to broadcast/reduce elementwise — list, tuple, or an array-like
    (e.g. a numpy ndarray), but never a string, bytes, or mapping. Avoids importing
    numpy: anything with ``__len__`` that is not a scalar wrapper counts."""
    if isinstance(value, (str, bytes, dict)):
        return False
    if isinstance(value, (list, tuple)):
        return True
    return hasattr(value, '__len__') and getattr(value, 'ndim', 1) != 0


def _broadcast(left, right, fn):
    """Apply ``fn`` scalar-to-scalar, or elementwise with scalar broadcasting when
    either side is a sequence (so ``all(outputs.m >= 0)`` compares each element)."""
    sl, sr = _is_seq(left), _is_seq(right)
    if not sl and not sr:
        return fn(left, right)
    if sl and sr:
        if len(left) != len(right):
            raise EvalError(f'length mismatch: {len(left)} vs {len(right)}')
        return [_broadcast(a, b, fn) for a, b in zip(left, right)]
    if sl:
        return [_broadcast(a, right, fn) for a in left]
    return [_broadcast(left, b, fn) for b in right]


def _flatten_values(value):
    if _is_seq(value):
        for child in value:
            yield from _flatten_values(child)
    else:
        yield value


def _unary(value, fn):
    return [_unary(v, fn) for v in value] if _is_seq(value) else fn(value)


def _eval(node, env, tol):
    kind = node.kind
    if kind == 'lit':
        return node.value
    if kind == 'name':
        if node.value == ('tol',):
            return tol
        try:
            return env[node.value]
        except KeyError:
            raise EvalError(f'no value for path {".".join(node.value)!r}') from None
    if kind == 'neg':
        value = _eval(node.args[0], env, tol)
        return _unary(value, _operator.neg)
    if kind == 'bin':
        return _broadcast(_eval(node.args[0], env, tol), _eval(node.args[1], env, tol),
                          _ARITH[node.op])
    if kind == 'cmp':
        return _broadcast(_eval(node.args[0], env, tol), _eval(node.args[1], env, tol),
                          _COMPARE[node.op])
    if kind == 'call':
        value = _eval(node.args[0], env, tol)
        if node.op == 'abs':
            return _unary(value, abs)
        seq = list(_flatten_values(value))
        if node.op == 'sum':
            return sum(seq)
        if node.op in ('min', 'max'):
            if not seq:
                raise EvalError(f'{node.op}() of an empty sequence')
            return min(seq) if node.op == 'min' else max(seq)
        if node.op == 'all':
            return all(seq)
        if node.op == 'any':
            return any(seq)
    raise EvalError(f'cannot evaluate node kind {node.kind!r}')  # pragma: no cover


def evaluate(expr, env, *, tol=0.0):
    """Evaluate ``expr`` (a string or :class:`Expr`) against ``env`` — a mapping of
    path tuples (e.g. ``('inputs', 'x')`` or ``('outputs', 'y', 'new')``) to numbers
    or sequences. Returns the value (a bool for a comparison/quantifier). Raises
    :class:`EvalError` when it cannot be evaluated (absent path, bad shape); never
    uses ``eval``/``exec``."""
    try:
        node = expr if isinstance(expr, Expr) else parse(expr)
        return _eval(node, env, tol)
    except EvalError:
        raise
    except (ExprError, TypeError, ValueError, KeyError, ZeroDivisionError, IndexError) as error:
        # Any failure to evaluate (including a parse error) surfaces as EvalError so a
        # runtime enforcer's single `except EvalError` skips it rather than crashing.
        raise EvalError(str(error)) from error


def names_in(ast: Expr) -> set:
    found = set()
    def walk(node):
        if node.kind == 'name' and node.value != ('tol',):
            found.add(node.value)
        for arg in node.args:
            walk(arg)
    walk(ast)
    return found

