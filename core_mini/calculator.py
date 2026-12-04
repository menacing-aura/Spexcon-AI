"""Handle self-contained arithmetic without executing user-provided code."""

import ast
from fractions import Fraction
import operator
import re


EXPRESSION = re.compile(r"(?:(?:what is|what's|calculate|compute|evaluate)\s+)?([0-9()+*/.\s−×÷-]+)[?=.]?", re.I)
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
OPERATORS = str.maketrans("−×÷", "-*/")


def _evaluate(node, expression):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(ast.get_source_segment(expression, node))
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](_evaluate(node.operand, expression))
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        return BINARY[type(node.op)](_evaluate(node.left, expression), _evaluate(node.right, expression))
    raise ValueError("Unsupported arithmetic")


def calculate(prompt):
    """Return an exact result for a standalone expression, or defer to the model."""
    if len(prompt) > 128 or "\n" in prompt.strip():
        return None
    match = EXPRESSION.fullmatch(prompt.strip())
    if not match:
        return None
    expression = match[1].strip().translate(OPERATORS)
    if expression.endswith(".."):
        return None
    expression = expression.removesuffix(".")
    try:
        node = ast.parse(expression, mode="eval").body
        if not isinstance(node, ast.BinOp):
            return None
        if any(type(part) not in (ast.BinOp, ast.UnaryOp, ast.Constant, *BINARY, *UNARY)
               for part in ast.walk(node)):
            return None
        answer = _evaluate(node, expression)
    except ZeroDivisionError:
        return "Division by zero is undefined."
    except (SyntaxError, ValueError):
        return None
    return str(answer)
