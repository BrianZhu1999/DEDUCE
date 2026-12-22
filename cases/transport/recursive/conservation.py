"""Post hoc local conservation diagnostics for one declared spatial axis.

The state Euler value is a necessary check. A local total-derivative decision
uses Euler values for every actual field depending on that axis. Transverse
or time derivatives are outside this diagnostic and return an explicit null
decision. Search, fitting, selection, and explicit-flux AST extraction are
independent of this post hoc report.
"""
from __future__ import annotations
import sympy as sp
from sympy.core.function import AppliedUndef
from .expressions import Algebra, Expr, is_diff


class UnsupportedConservationDiagnostic(ValueError):
    pass


def _axis_symbol(axis):
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be one of x, y, z; got {axis!r}")
    return sp.symbols("x y z")["xyz".index(axis)]


def _coefficient(value):
    return value if isinstance(value, sp.Basic) else sp.Rational(str(value))


def _functions(value):
    return sorted(value.atoms(AppliedUndef), key=sp.default_sort_key)


def _check_scope(value, axis_symbol):
    outside = sorted(
        (atom for atom in value.atoms(sp.Derivative)
         if any(symbol != axis_symbol for symbol, _ in atom.variable_count)),
        key=sp.default_sort_key)
    if outside:
        raise UnsupportedConservationDiagnostic(
            "UNSUPPORTED_TRANSVERSE_OR_TIME_DERIVATIVE: "
            + "; ".join(sp.sstr(atom) for atom in outside))
    signatures = {}
    for field in _functions(value):
        signatures.setdefault(str(field.func), set()).add(field)
    if any(len(items) > 1 for items in signatures.values()):
        raise UnsupportedConservationDiagnostic("UNSUPPORTED_AMBIGUOUS_FIELD_SIGNATURE")


def _jet_derivatives(value, state, axis_symbol):
    found = [state]
    for atom in value.atoms(sp.Derivative):
        if atom.expr == state and all(symbol == axis_symbol for symbol, _ in atom.variable_count):
            found.append(atom)
    return sorted(set(found), key=lambda item: (
        0 if item == state else sum(count for _, count in item.variable_count),
        sp.default_sort_key(item)))


def euler_operator(value, state_name, axis="x"):
    """Vary the actual field signature, restricted to the declared axis."""
    value = sp.sympify(value).doit()
    axis_symbol = _axis_symbol(axis)
    _check_scope(value, axis_symbol)
    matches = [field for field in _functions(value) if str(field.func) == str(state_name)]
    if not matches or not matches[0].has(axis_symbol):
        return sp.Integer(0)
    state = matches[0]
    result = sp.Integer(0)
    for jet in _jet_derivatives(value, state, axis_symbol):
        order = 0 if jet == state else sum(count for _, count in jet.variable_count)
        result += (-1)**order*sp.diff(sp.diff(value, jet), axis_symbol, order)
    return sp.simplify(sp.expand(result))


def _diagnostic(value, state_name, axis):
    value = sp.expand(sp.sympify(value).doit())
    axis_symbol = _axis_symbol(axis)
    functions = _functions(value)
    common = {
        "state": state_name, "axis": axis,
        "criterion": "local single-axis Euler criterion over all fields depending on the axis",
        "state_euler_role": "necessary_only",
        "local_primitive_scope": "smooth differential functions on a regular domain; explicit coordinate primitives allowed",
        "dependent_fields": [str(field.func) for field in functions if field.has(axis_symbol)],
        "axis_independent_parameters": [sp.sstr(field) for field in functions if not field.has(axis_symbol)],
    }
    try:
        _check_scope(value, axis_symbol)
    except UnsupportedConservationDiagnostic as error:
        status = str(error).split(":", 1)[0]
        common.update(status=status, unsupported_reason=str(error),
                      euler_operator=None, state_euler_zero=None,
                      euler_operators=None, is_total_spatial_derivative=None)
        return common, None
    state_value = euler_operator(value, state_name, axis)
    all_values = {str(field.func): euler_operator(value, str(field.func), axis)
                  for field in functions if field.has(axis_symbol)}
    common.update(status="SUPPORTED_SINGLE_AXIS",
                  euler_operator=sp.sstr(state_value), state_euler_zero=bool(state_value == 0),
                  euler_operators={name: sp.sstr(item) for name, item in all_values.items()},
                  is_total_spatial_derivative=all(item == 0 for item in all_values.values()))
    return common, state_value


def _strip_outer_axis_derivative(expression, axis):
    if expression.op == "D"+axis:
        return expression.args[0]
    if is_diff(expression.op):
        axes = expression.op[1:]
        if axes.startswith(axis):
            remainder = axes[1:]
            return expression.args[0] if not remainder else Expr("D"+remainder, expression.args)
    return None


def explicit_flux(expression, axis="x"):
    """Preserve the explicit outer-derivative AST, including unsupported jets."""
    _axis_symbol(axis)
    return _strip_outer_axis_derivative(expression, axis)


def audit_expression(expression, coefficient=1., state_name="u", axis="x"):
    value = _coefficient(coefficient)*Algebra([]).symbolic(expression)
    result, _ = _diagnostic(value, state_name, axis)
    flux = explicit_flux(expression, axis)
    result.update(expression=expression.text(), coefficient=float(coefficient),
                  explicit_flux=flux.text() if flux is not None else None,
                  explicit_flux_ast=flux.pack() if flux is not None else None)
    return result


def audit_terms(terms, state_name="u", axis="x"):
    terms = list(terms)
    algebra = Algebra([])
    combined = sum((_coefficient(coefficient)*algebra.symbolic(expression)
                    for expression, coefficient in terms), sp.Integer(0))
    diagnosis, residual = _diagnostic(combined, state_name, axis)
    fluxes = [explicit_flux(expression, axis) for expression, _ in terms]
    result = {key: value for key, value in diagnosis.items()
              if key not in ("euler_operator", "euler_operators", "is_total_spatial_derivative")}
    result.update(
        equation_euler_operator=diagnosis["euler_operator"],
        equation_euler_operator_numeric=sp.sstr(sp.N(residual, 16)) if residual is not None else None,
        equation_euler_operators=diagnosis["euler_operators"],
        equation_is_total_spatial_derivative=diagnosis["is_total_spatial_derivative"],
        explicit_flux=([
            ("+" if index == 0 else "")+f"({coefficient})*{flux.text()}"
            for index, ((_, coefficient), flux) in enumerate(zip(terms, fluxes))
        ] if all(flux is not None for flux in fluxes) else None),
        explicit_flux_ast=([
            {"coefficient": float(coefficient), "expression": flux.pack()}
            for (_, coefficient), flux in zip(terms, fluxes)
        ] if all(flux is not None for flux in fluxes) else None),
        terms=[audit_expression(expression, coefficient, state_name, axis)
               for expression, coefficient in terms])
    return result


def is_flux_expression(expression: Expr, axis: str | None = None):
    """Return True when an AST has an outer spatial derivative.

    With ``axis`` supplied, the outer derivative must start in that direction.
    The default keeps the historical multi-direction behavior used by the
    three-dimensional flux case.
    """
    if not is_diff(expression.op):
        return False
    if axis is None:
        return any(direction in "xyz" for direction in expression.op[1:])
    if axis not in "xyz":
        raise ValueError(f"axis must be one of x, y, z; got {axis!r}")
    return expression.op.startswith("D" + axis)
