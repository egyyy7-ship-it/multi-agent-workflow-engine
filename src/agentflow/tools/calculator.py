"""A safe arithmetic evaluator for agent-written expressions.

LLMs are unreliable at arithmetic and must never run arbitrary code. Agents therefore write
expressions such as ``monthly_support_tickets * deflection_gain_points / 100``; this module parses
them with ``ast`` and evaluates only numbers, named variables and + - * / // % ** with parentheses.
Anything else (calls, attributes, subscripts, comprehensions, lambdas ...) is rejected.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Mapping

from agentflow.errors import CalculationError

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
MAX_EXPRESSION_LENGTH = 300
MAX_EXPONENT = 10


def variables(expression: str) -> set[str]:
    """Names referenced by an expression (raises on syntax errors)."""
    tree = _parse(expression)
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def evaluate(expression: str, env: Mapping[str, float]) -> float:
    tree = _parse(expression)
    missing = sorted(variables(expression) - set(env))
    if missing:
        raise CalculationError(f"unknown variable(s): {', '.join(missing)}")
    result = _eval(tree.body, env)
    if not math.isfinite(result):
        raise CalculationError("result is not a finite number")
    return float(result)


_ALLOWED = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Name,
    ast.Load,
    *_BINARY,
    *_UNARY,
)


def _parse(expression: str) -> ast.Expression:
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise CalculationError("expression too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"invalid expression: {exc.msg}") from exc
    # Whitelist the whole tree before anything else: calls, attributes, subscripts and
    # comprehensions are rejected as syntax, regardless of the names they use.
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise CalculationError(f"unsupported syntax: {type(node).__name__}")
    return tree


def _eval(node: ast.AST, env: Mapping[str, float]) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        if isinstance(node.value, bool):
            raise CalculationError("booleans are not numbers")
        return float(node.value)
    if isinstance(node, ast.Name):
        return float(env[node.id])
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left, env), _eval(node.right, env)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalculationError("exponent too large")
        try:
            return _BINARY[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise CalculationError("division by zero") from exc
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand, env))
    raise CalculationError(f"unsupported syntax: {type(node).__name__}")
