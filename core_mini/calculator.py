"""Handle self-contained arithmetic without executing user-provided code."""

import ast
from fractions import Fraction
import operator
import re


EXPRESSION = re.compile(r"(?:(?:what is|what's|calculate|compute|evaluate)\s+)?([0-9()+*/.\s−×÷-]+)[?=.]?", re.I)
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
OPERATORS = str.maketrans("−×÷", "-*/")
NUMBER = r"([+-]?(?:\d{1,24}(?:\.\d{1,12})?|\.\d{1,12}))"
QUESTION = r"(?:what(?: is|'s)\s+|calculate\s+|compute\s+)?"
PERCENT_OF = re.compile(rf"{QUESTION}{NUMBER}\s*(?:%|percent)\s+of\s+{NUMBER}", re.I)
PERCENT_CHANGE = re.compile(rf"{QUESTION}(?:the\s+)?percent(?:age)?\s+change\s+from\s+{NUMBER}\s+to\s+{NUMBER}", re.I)
CONVERSION = re.compile(rf"(?:convert\s+|{QUESTION}){NUMBER}\s*([a-z°]+)\s+(?:to|in)\s+([a-z°]+)", re.I)

# Each unit is represented by its exact ratio to the dimension's reference unit.
UNITS = {
    "mm": ("length", "0.001"), "cm": ("length", "0.01"), "m": ("length", "1"),
    "km": ("length", "1000"), "in": ("length", "0.0254"), "ft": ("length", "0.3048"),
    "yd": ("length", "0.9144"), "mi": ("length", "1609.344"),
    "g": ("mass", "1"), "kg": ("mass", "1000"),
    "oz": ("mass", "28.349523125"), "lb": ("mass", "453.59237"),
    "ml": ("volume", "0.001"), "l": ("volume", "1"),
    "s": ("time", "1"), "min": ("time", "60"), "h": ("time", "3600"),
}
ALIASES = {
    "inches": "in", "inch": "in", "feet": "ft", "foot": "ft", "miles": "mi", "mile": "mi",
    "meters": "m", "meter": "m", "kilometers": "km", "kilometer": "km",
    "pounds": "lb", "pound": "lb", "lbs": "lb", "kilograms": "kg", "kilogram": "kg",
    "liters": "l", "liter": "l", "litres": "l", "litre": "l",
    "seconds": "s", "second": "s", "minutes": "min", "minute": "min", "hours": "h", "hour": "h",
    "celsius": "c", "fahrenheit": "f", "kelvin": "k", "°c": "c", "°f": "f",
}
UNIT_LABELS = {"c": "°C", "f": "°F", "k": "K", "l": "L", "ml": "mL"}
TEMPERATURES = {"c", "f", "k"}


def _decimal(value, unit=""):
    scale = 10**6
    scaled = round(value * scale)
    whole, tail = divmod(abs(scaled), scale)
    result = f"{'-' if scaled < 0 else ''}{whole}.{tail:06d}".rstrip("0").rstrip(".")
    if Fraction(scaled, scale) != value:
        result = f"≈ {result}"
    if unit and unit != "%":
        unit = " " + unit
    return result + unit


def _convert(match):
    value = Fraction(match[1])
    source, target = (ALIASES.get(u, u) for u in (match[2].lower(), match[3].lower()))
    if source in TEMPERATURES and target in TEMPERATURES:
        offset = Fraction("273.15")
        celsius = {"c": value, "f": (value - 32) * Fraction(5, 9), "k": value - offset}[source]
        if celsius < -offset:
            return "That temperature is below absolute zero."
        result = {"c": celsius, "f": celsius * Fraction(9, 5) + 32, "k": celsius + offset}[target]
    else:
        if source not in UNITS or target not in UNITS or UNITS[source][0] != UNITS[target][0]:
            return None
        result = value * Fraction(UNITS[source][1]) / Fraction(UNITS[target][1])
    return _decimal(result, UNIT_LABELS.get(target, target))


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
    question = prompt.strip().translate(OPERATORS)
    plain = question.removesuffix("?").removesuffix(".").strip()
    if match := PERCENT_OF.fullmatch(plain):
        return _decimal(Fraction(match[1]) * Fraction(match[2]) / 100)
    if match := PERCENT_CHANGE.fullmatch(plain):
        start, end = Fraction(match[1]), Fraction(match[2])
        if start == 0:
            return "Percent change from zero is undefined."
        return _decimal((end - start) / start * 100, "%")
    if match := CONVERSION.fullmatch(plain):
        return _convert(match)
    match = EXPRESSION.fullmatch(question)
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
