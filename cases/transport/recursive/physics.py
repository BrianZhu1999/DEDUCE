"""Whole-equation physics constraints and validation-only selection.

Coefficients always refer to the original, unscaled design columns.
"""
from __future__ import annotations
from collections.abc import Mapping
from functools import lru_cache
import json
import math
import re
import itertools
import numpy as np
import sympy as sp
from .expressions import Algebra, Expr, is_diff, is_parameter, is_time_diff

PHYSICS_TOLERANCE = 1e-8
_RCOND = 1e-10
_COORDS = sp.symbols('x y z t')
_NAMES = {'conservation': 'conservation', 'flux_conservation': 'conservation',
          'mirror': 'mirror_symmetry', 'mirror_symmetry': 'mirror_symmetry',
          'galilean': 'galilean_invariance', 'galilean_invariance': 'galilean_invariance',
          'axis_permutation': 'axis_permutation', 'scalar_rotation': 'scalar_rotation',
          'planar_rotation': 'planar_rotation',
          'zero_state_preserving': 'zero_state_preserving'}

class UnsupportedZeroStateContract(ValueError):
    """The declared zero state is outside the expression's regular domain."""
    status = 'unsupported_contract'


class NoAdmissibleCandidate(ValueError):
    """No fitted candidate satisfies the declared physical rules."""


def _axis(value):
    if not isinstance(value, str) or value not in ('x', 'y', 'z'):
        raise ValueError('axis must be x, y or z')
    return value


def _field(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z_]\w*', value):
        raise ValueError('field names must be nonempty identifiers')
    return value


def _parity(value):
    if isinstance(value, bool) or value not in (-1, 1):
        raise ValueError('field and target parities must be +1 or -1')
    return int(value)


def normalize_constraints(spec):
    """Validate the complete declaration, including unused/misspelled keys."""
    if spec is None:
        return []
    if isinstance(spec, Mapping):
        unknown = set(spec) - {'constraints', 'principles'}
        if unknown:
            raise ValueError(f'unknown physics contract fields: {sorted(unknown)}')
        if 'constraints' in spec and 'principles' in spec:
            raise ValueError('declare constraints or principles, not both')
        spec = spec.get('constraints', spec.get('principles', []))
    if isinstance(spec, str):
        spec = [spec]
    if not isinstance(spec, (list, tuple)):
        raise TypeError('physics constraints must be a name or sequence')
    result = []
    for item in spec:
        item = {'name': item} if isinstance(item, str) else item
        if not isinstance(item, Mapping):
            raise TypeError('each physical rule must be a name or mapping')
        if 'name' in item and 'type' in item:
            raise ValueError('declare a rule name or type, not both')
        raw = str(item.get('name', item.get('type', ''))).lower().strip()
        if raw not in _NAMES:
            raise ValueError(f'unknown physical rule: {raw!r}')
        name = _NAMES[raw]
        allowed = {'name', 'type', 'axis'}
        if name == 'conservation':
            allowed |= {'conserved_field'}
        if name == 'zero_state_preserving':
            allowed = {'name', 'type', 'state_fields', 'target_fields'}
        elif name == 'mirror_symmetry':
            allowed |= {'field_parity', 'target_parity'}
        elif name == 'galilean_invariance':
            allowed |= {'velocity_field', 'velocity_fields'}
        elif name in ('axis_permutation', 'scalar_rotation'):
            allowed = {'name', 'type', 'axes', 'scalar_fields'}
        elif name == 'planar_rotation':
            allowed = {'name', 'type', 'axes', 'scalar_fields', 'vector_fields', 'tensor_fields'}
        unknown = set(item) - allowed
        if unknown:
            raise ValueError(f'unknown fields for {name}: {sorted(unknown)}')
        rule = {'name': name}
        if name == 'conservation':
            if 'axis' in item:
                rule['axis'] = _axis(item['axis'])
            if 'conserved_field' in item:
                rule['conserved_field'] = _field(item['conserved_field'])
        elif name == 'zero_state_preserving':
            fields = item.get('state_fields')
            if (not isinstance(fields, (list, tuple)) or not fields
                    or len(set(fields)) != len(fields)):
                raise ValueError('zero_state_preserving requires distinct explicit state_fields')
            rule['state_fields'] = sorted(_field(field) for field in fields)
            targets = item.get('target_fields', fields)
            if (not isinstance(targets, (list, tuple)) or not targets
                    or len(set(targets)) != len(targets)):
                raise ValueError('zero_state_preserving requires distinct target_fields')
            rule['target_fields'] = sorted(_field(field) for field in targets)
            if not set(rule['target_fields']) <= set(rule['state_fields']):
                raise ValueError('zero-state target_fields must be contained in state_fields')
        elif name == 'mirror_symmetry':
            rule['axis'] = _axis(item.get('axis', 'x'))
            parities = item.get('field_parity', {})
            if not isinstance(parities, Mapping):
                raise ValueError('field_parity must map fields to +1 or -1')
            rule['field_parity'] = {_field(key): _parity(value)
                                    for key, value in sorted(parities.items())}
            if 'target_parity' in item:
                rule['target_parity'] = _parity(item['target_parity'])
        elif name == 'planar_rotation':
            axes = item.get('axes')
            if not isinstance(axes, (list, tuple)) or len(axes) != 2 or len(set(axes)) != 2:
                raise ValueError('planar_rotation requires two ordered spatial axes')
            rule['axes'] = [_axis(axis) for axis in axes]
            declarations = []
            scalar = item.get('scalar_fields', [])
            if not isinstance(scalar, (list, tuple)):
                raise ValueError('scalar_fields must be a sequence')
            rule['scalar_fields'] = sorted(_field(field) for field in scalar)
            declarations.extend(rule['scalar_fields'])
            for key in ('vector_fields', 'tensor_fields'):
                pairs = item.get(key, [])
                if not isinstance(pairs, (list, tuple)):
                    raise ValueError(f'{key} must list pairs of component names')
                rule[key] = []
                for pair in pairs:
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        raise ValueError(f'{key} requires two components per declaration')
                    components = [_field(field) for field in pair]
                    rule[key].append(components)
                    declarations.extend(components)
            if not declarations or len(declarations) != len(set(declarations)):
                raise ValueError('every system field must have one distinct transformation declaration')
        elif name in ('axis_permutation', 'scalar_rotation'):
            axes = item.get('axes')
            fields = item.get('scalar_fields')
            if (not isinstance(axes, (list, tuple)) or len(axes) not in (2, 3)
                    or len(set(axes)) != len(axes)):
                raise ValueError('rotation/permutation axes must contain two or three distinct axes')
            if not isinstance(fields, (list, tuple)) or not fields or len(set(fields)) != len(fields):
                raise ValueError('scalar_fields must explicitly list every scalar field')
            rule['axes'] = sorted(_axis(axis) for axis in axes)
            rule['scalar_fields'] = sorted(_field(field) for field in fields)
        else:
            if 'velocity_fields' in item:
                if 'velocity_field' in item or 'axis' in item:
                    raise ValueError('velocity_fields already declares boost axes')
                fields = item['velocity_fields']
                if not isinstance(fields, Mapping) or not fields:
                    raise ValueError('velocity_fields must map axes to velocity components')
                rule['velocity_fields'] = {_axis(key): _field(value)
                                           for key, value in sorted(fields.items())}
                if len(set(rule['velocity_fields'].values())) != len(fields):
                    raise ValueError('each boost axis requires its own velocity component')
            else:
                rule['velocity_fields'] = {_axis(item.get('axis', 'x')):
                                           _field(item.get('velocity_field', 'u'))}
        if rule in result:
            raise ValueError('duplicate physical rule')
        result.append(rule)
    return result


def _target(target_field, target_time_order):
    _field(target_field)
    if isinstance(target_time_order, bool) or target_time_order not in (0, 1, 2):
        raise ValueError('target_time_order must be 0, 1 or 2')
    return (Expr('D' + 't' * target_time_order, (Expr(target_field),))
            if target_time_order else Expr(target_field))


@lru_cache(maxsize=8192)
def _symbolic(expression):
    return Algebra([]).symbolic(expression)


@lru_cache(maxsize=8192)
def _transformed(expression, rule_json):
    rule = json.loads(rule_json)
    name = rule['name']
    if not expression.args:
        value = _symbolic(expression)
        if expression.op == '1' or is_parameter(expression.op):
            return value
        if name == 'mirror_symmetry':
            return rule['field_parity'].get(expression.op, 1) * value
        if name == 'axis_permutation':
            return value
        for axis, velocity in rule['velocity_fields'].items():
            if expression.op == velocity:
                return value + sp.Symbol('boost_' + axis, real=True)
        return value
    children = [_transformed(child, rule_json) for child in expression.args]
    op = expression.op
    if op == 'Add': return children[0] + children[1]
    if op == 'Mul': return children[0] * children[1]
    if op == 'Div': return children[0] / children[1]
    if is_diff(op):
        value = children[0]
        for axis in op[1:]:
            derivative_axis = axis
            if name == 'axis_permutation' and axis in rule['axes']:
                derivative_axis = rule['axes'][1 - rule['axes'].index(axis)]
            value = sp.diff(value, _COORDS['xyz'.index(derivative_axis)])
            if name == 'mirror_symmetry' and axis == rule['axis']:
                value = -value
        return value
    if is_time_diff(op):
        value = children[0]
        for _ in op[1:]:
            next_value = sp.diff(value, _COORDS[3])
            if name == 'galilean_invariance':
                next_value -= sum(sp.Symbol('boost_' + axis, real=True) *
                                  sp.diff(value, _COORDS['xyz'.index(axis)])
                                  for axis in rule['velocity_fields'])
            value = next_value
        return value
    return {'Sin': sp.sin, 'Cos': sp.cos, 'Tanh': sp.tanh, 'Exp': sp.exp}[op](children[0])


def _simplify(value):
    """Normalize algebra after differentiating, treating finite jets as atoms.

    SymPy 1.12's hyperbolic trigsimp path calls collect, which does not support
    multivariate Derivative factors. An injective temporary renaming avoids
    that implementation limit. All differentiation is evaluated first; each
    field value and derivative then has its own Dummy during algebra only.
    Restoring the inverse map retains the original differential expression.
    """
    value = sp.sympify(value).doit()
    jets = sorted(value.atoms(sp.Derivative, sp.core.function.AppliedUndef),
                  key=sp.default_sort_key)
    rename = {jet: sp.Dummy(commutative=jet.is_commutative) for jet in jets}
    restore = {symbol: jet for jet, symbol in rename.items()}
    normalized = sp.expand(sp.cancel(sp.trigsimp(value.xreplace(rename))))
    return normalized.xreplace(restore)


@lru_cache(maxsize=8192)
def _rotation_variation(expression, first, second, field_variations=()):
    """Infinitesimal scalar rotation: D_first -> -D_second and vice versa."""
    if not expression.args:
        return sum(sp.Integer(coefficient) * _symbolic(Expr(field))
                   for name, terms in field_variations if name == expression.op
                   for field, coefficient in terms)
    values = [_symbolic(child) for child in expression.args]
    variations = [_rotation_variation(child, first, second, field_variations) for child in expression.args]
    op = expression.op
    if op == 'Add': return variations[0] + variations[1]
    if op == 'Mul': return variations[0] * values[1] + values[0] * variations[1]
    if op == 'Div': return (variations[0] * values[1] - values[0] * variations[1]) / values[1] ** 2
    if is_diff(op) or is_time_diff(op):
        value, variation = values[0], variations[0]
        for axis in op[1:]:
            derivative = _COORDS['xyzt'.index(axis)]
            changed = sp.diff(variation, derivative)
            if axis == first: changed -= sp.diff(value, _COORDS['xyz'.index(second)])
            if axis == second: changed += sp.diff(value, _COORDS['xyz'.index(first)])
            variation, value = changed, sp.diff(value, derivative)
        return variation
    derivative = {'Sin': sp.cos(values[0]), 'Cos': -sp.sin(values[0]),
                  'Tanh': 1 - sp.tanh(values[0]) ** 2, 'Exp': sp.exp(values[0])}[op]
    return derivative * variations[0]


def _validate_scalar_fields(expressions, target_field, rule):
    fields = {target_field}
    def visit(expression):
        if not expression.args and expression.op != '1' and not is_parameter(expression.op):
            fields.add(expression.op)
        for child in expression.args:
            visit(child)
    for expression in expressions:
        visit(expression)
    missing = fields - set(rule['scalar_fields'])
    if missing:
        raise ValueError(f'rotation/permutation requires explicitly declared scalar fields: {sorted(missing)}')


def expression_parity(expression, axis, field_parity=None):
    """Return +1, -1 or 0 after reflection of the full expression."""
    rule = normalize_constraints([{'name': 'mirror', 'axis': axis,
                                   'field_parity': field_parity or {}}])[0]
    value = _symbolic(expression)
    transformed = _transformed(expression, json.dumps(rule, sort_keys=True))
    if _simplify(transformed - value) == 0: return 1
    if _simplify(transformed + value) == 0: return -1
    return 0


def _spatial_euler(value, state, axes, outside_orders):
    base = state
    for axis, count in outside_orders:
        base = sp.diff(base, axis, count)
    jets = {base}
    for derivative in value.atoms(sp.Derivative):
        if derivative.expr == state:
            outside = tuple((axis, count) for axis, count in derivative.variable_count if axis not in axes)
            if outside == outside_orders: jets.add(derivative)
    result = sp.Integer(0)
    for jet in jets:
        counts = (() if jet == state else
                  tuple((axis, count) for axis, count in jet.variable_count if axis in axes))
        part = sp.diff(value, jet)
        for axis, count in counts:
            part = sp.diff(part, axis, count)
        result += (-1) ** sum(count for _, count in counts) * part
    return _simplify(result)


def _zero_state_substitute(value, state_fields):
    states = {_symbolic(Expr(field)) for field in state_fields}
    replacement = {state: sp.Integer(0) for state in states}
    replacement.update({derivative: sp.Integer(0)
                        for derivative in value.atoms(sp.Derivative)
                        if derivative.expr in states})
    reduced = _simplify(value.xreplace(replacement))
    if reduced.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise UnsupportedZeroStateContract('zero state gives a singular or nonfinite expression')
    return reduced


def _zero_state_value(expression, rule):
    """Evaluate the entire linear equation at a declared regular zero state.

    Inspect unsimplified tree denominators before symbolic cancellation, so an
    undefined original expression such as u/u is not silently extended at u=0.
    Known fields outside state_fields retain their values and derivatives.
    """
    def check_domain(node):
        if node.op == 'Div':
            denominator = _zero_state_substitute(_symbolic(node.args[1]), rule['state_fields'])
            if denominator == 0 or denominator.is_zero is True:
                raise UnsupportedZeroStateContract('zero state lies on a declared expression denominator')
        for child in node.args:
            check_domain(child)
    check_domain(expression)
    return _zero_state_substitute(_symbolic(expression), rule['state_fields'])


def _identity_rows(columns, rhs, *, metadata=False):
    """Extract constant coefficient equations from an expanded symbolic identity."""
    values = [_simplify(value) for value in (*columns, rhs)]
    denominators = sorted({sp.denom(sp.together(value)) for value in values}, key=sp.srepr)
    denominator = sp.prod(denominators)
    dictionaries = [_simplify(value * denominator).as_coefficients_dict() for value in values]
    bases = sorted(set().union(*(set(row) for row in dictionaries)), key=sp.srepr)
    rows, targets, row_scales, row_keys = [], [], [], []
    for basis in bases:
        row = [float(values.get(basis, 0)) for values in dictionaries[:-1]]
        target = float(dictionaries[-1].get(basis, 0))
        if any(row) or target:
            scale = max([abs(target), *map(abs, row)])
            rows.append([value / scale for value in row])
            targets.append(target / scale)
            row_scales.append(scale)
            row_keys.append(sp.srepr(basis))
    if metadata:
        return rows, targets, row_scales, row_keys
    return rows, targets


def _constraint_residual(matrix, coefficients, rhs):
    if not len(rhs): return 0.0
    scale = np.maximum(1.0, np.maximum(np.abs(rhs), np.abs(matrix) @ np.abs(coefficients)))
    return float(np.max(np.abs(matrix @ coefficients - rhs) / scale))


@lru_cache(maxsize=2048)
def _compiled_constraints(expressions, rules_json, target_field, target_time_order):
    lhs = _symbolic(_target(target_field, target_time_order))
    values = [_symbolic(expression) for expression in expressions]
    rows, rhs, labels, row_scales, row_keys = [], [], [], [], []
    for rule_index, rule in enumerate(json.loads(rules_json)):
        identities = []
        name = rule['name']
        if name == 'conservation':
            axes = tuple(_COORDS['xyz'.index(axis)] for axis in
                         ([rule['axis']] if 'axis' in rule else 'xyz'))
            states = sorted(set().union(*(value.atoms(sp.core.function.AppliedUndef)
                                          for value in values)), key=sp.srepr)
            for state in states:
                outside_sets = {()}
                for value in values:
                    for derivative in value.atoms(sp.Derivative):
                        if derivative.expr == state:
                            outside_sets.add(tuple((axis, count) for axis, count in
                                                   derivative.variable_count if axis not in axes))
                for outside in sorted(outside_sets, key=str):
                    identities.append(([_spatial_euler(value, state, axes, outside)
                                        for value in values], sp.Integer(0)))
            identities.append(([_simplify(value).as_independent(*states, as_Add=True)[0]
                                for value in values], sp.Integer(0)))
        elif name == 'zero_state_preserving':
            if target_field not in rule['target_fields']:
                continue
            identities.append(([_zero_state_value(expression, rule)
                                for expression in expressions],
                               _zero_state_value(_target(target_field, target_time_order), rule)))
        elif name in ('axis_permutation', 'scalar_rotation'):
            _validate_scalar_fields(expressions, target_field, rule)
            for first, second in itertools.combinations(rule['axes'], 2):
                if name == 'scalar_rotation':
                    identities.append(([_rotation_variation(expression, first, second)
                                        for expression in expressions],
                                       _rotation_variation(_target(target_field, target_time_order), first, second)))
                else:
                    pair_rule = {**rule, 'axes': [first, second]}
                    pair_json = json.dumps(pair_rule, sort_keys=True)
                    identities.append(([_transformed(expression, pair_json) - value
                                        for expression, value in zip(expressions, values)],
                                       _transformed(_target(target_field, target_time_order), pair_json) - lhs))
        else:
            rule_json = json.dumps(rule, sort_keys=True)
            sign = (rule.get('target_parity', rule['field_parity'].get(target_field, 1))
                    if name == 'mirror_symmetry' else 1)
            transformed_lhs = _transformed(_target(target_field, target_time_order), rule_json)
            identities.append(([_transformed(expression, rule_json) - sign * value
                                for expression, value in zip(expressions, values)],
                               transformed_lhs - sign * lhs))
        for identity_index, (columns, value) in enumerate(identities):
            try:
                added, targets, scales, keys = _identity_rows(columns, value, metadata=True)
            except (TypeError, ValueError, NotImplementedError) as exc:
                if name == 'zero_state_preserving':
                    raise UnsupportedZeroStateContract('zero-state identity cannot be compiled as linear coefficient constraints') from exc
                raise
            row_scales.extend(scales)
            row_keys.extend(json.dumps([target_field, target_time_order, rule, identity_index, key], sort_keys=True) for key in keys)
            rows.extend(added)
            rhs.extend(targets)
            labels.extend([name] * len(added))
    matrix = np.asarray(rows, dtype=float).reshape((len(rows), len(expressions)))
    target = np.asarray(rhs, dtype=float)
    if len(rows):
        particular, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=_RCOND)
        feasible = _constraint_residual(matrix, particular, target) <= PHYSICS_TOLERANCE
    else:
        rank, feasible = 0, True
    return matrix, target, bool(feasible), int(rank), tuple(labels), tuple(row_scales), tuple(row_keys)


def _rule_applicability(rules, target_fields):
    targets = sorted(set(target_fields))
    result = []
    for rule in rules:
        selected = (sorted(set(targets) & set(rule['target_fields']))
                    if rule['name'] == 'zero_state_preserving' else targets)
        result.append({'name': rule['name'], 'applied_targets': selected,
                       'not_applicable_targets': sorted(set(targets) - set(selected)),
                       'status': 'applied' if selected else 'not_applicable'})
    return result


def coefficient_constraints(expressions, constraints=None, *, target_field='u', target_time_order=1):
    """Return A and b for the whole-equation identity A @ coefficients = b."""
    _target(target_field, target_time_order)
    expressions = tuple(_unpack(expression) for expression in expressions)
    rules = normalize_constraints(constraints)
    if any(rule['name'] == 'planar_rotation' for rule in rules):
        raise ValueError('planar_rotation requires coefficient_constraints_system for joint targets')
    for rule in rules:
        if rule['name'] == 'mirror_symmetry' and 'target_parity' in rule:
            parity = rule['target_parity']
            if rule['field_parity'].get(target_field, parity) != parity:
                raise ValueError('target parity contradicts its field parity')
            rule['field_parity'][target_field] = parity
    matrix, rhs, feasible, rank, labels, row_scales, row_keys = _compiled_constraints(
        expressions, json.dumps(rules, sort_keys=True), target_field, target_time_order)
    return {'matrix': matrix.copy(), 'rhs': rhs.copy(), 'feasible': feasible,
            'rank': rank, 'labels': list(labels),
            'rule_applicability': _rule_applicability(rules, [target_field]),
            'row_scales': list(row_scales), 'row_keys': list(row_keys),
            'row_normalization': 'divide_by_max_absolute_row_or_rhs_v1'}


def _system_signature(equations):
    if not equations:
        raise ValueError('a joint equation system must contain targets')
    signatures = []
    for equation in equations:
        if set(equation) - {'target_field', 'target_time_order', 'expressions', 'terms'}:
            raise ValueError('unknown fields in joint equation specification')
        if 'expressions' in equation and 'terms' in equation:
            raise ValueError('provide expressions or fitted terms for each equation')
        field = equation['target_field']
        order = equation.get('target_time_order', 1)
        _target(field, order)
        expressions = equation.get('expressions')
        if expressions is None:
            expressions = [term['expression'] for term in equation.get('terms', [])]
        signatures.append((field, order, tuple(_unpack(expression) for expression in expressions)))
    if len({field for field, _, _ in signatures}) != len(signatures):
        raise ValueError('each joint target field must occur once')
    return tuple(signatures)


def _planar_field_variations(rule):
    variations = []
    for key, factor in (('vector_fields', 1), ('tensor_fields', 2)):
        for first, second in rule[key]:
            variations.extend(((first, ((second, -factor),)), (second, ((first, factor),))))
    return tuple(sorted(variations))


@lru_cache(maxsize=1024)
def _compiled_system(signatures, rules_json):
    widths = [len(expressions) for _, _, expressions in signatures]
    offsets = np.cumsum([0, *widths]).tolist()
    total = offsets[-1]
    rows, rhs, labels, row_scales, row_keys = [], [], [], [], []
    for rule_index, rule in enumerate(json.loads(rules_json)):
        if rule['name'] != 'planar_rotation':
            for index, (field, order, expressions) in enumerate(signatures):
                constraint = coefficient_constraints(expressions, [rule], target_field=field,
                                                     target_time_order=order)
                for row, value, label in zip(constraint['matrix'], constraint['rhs'], constraint['labels']):
                    padded = [0.] * total
                    padded[offsets[index]:offsets[index + 1]] = row.tolist()
                    rows.append(padded)
                    rhs.append(float(value))
                    labels.append(label)
                row_scales.extend(constraint['row_scales'])
                row_keys.extend(constraint['row_keys'])
            continue
        scalar_fields = set(rule['scalar_fields'])
        declared = scalar_fields | {field for key in ('vector_fields', 'tensor_fields')
                                    for pair in rule[key] for field in pair}
        declared_rule = {'scalar_fields': list(declared)}
        for field, _, expressions in signatures:
            _validate_scalar_fields(expressions, field, declared_rule)
        variations = _planar_field_variations(rule)
        field_matrix = {field: dict(terms) for field, terms in variations}
        target_indices = {field: index for index, (field, _, _) in enumerate(signatures)}
        for field, order, _ in signatures:
            for other in field_matrix.get(field, {}):
                if other not in target_indices:
                    raise ValueError(f'joint rotation requires the partner target {other}')
                if signatures[target_indices[other]][1] != order:
                    raise ValueError('coupled target components must have the same time derivative order')
        first, second = rule['axes']
        for target_index, (field, order, _) in enumerate(signatures):
            columns = []
            mixing = field_matrix.get(field, {})
            for equation_index, (source_field, _, expressions) in enumerate(signatures):
                for expression in expressions:
                    variation = (_rotation_variation(expression, first, second, variations)
                                 if equation_index == target_index else sp.Integer(0))
                    columns.append(variation - mixing.get(source_field, 0) * _symbolic(expression))
            target = _rotation_variation(_target(field, order), first, second, variations)
            target -= sum(coefficient * _symbolic(_target(other, signatures[target_indices[other]][1]))
                          for other, coefficient in mixing.items())
            added, targets, scales, keys = _identity_rows(columns, target, metadata=True)
            row_scales.extend(scales)
            row_keys.extend(json.dumps([field, order, rule, 'planar', key], sort_keys=True) for key in keys)
            rows.extend(added)
            rhs.extend(targets)
            labels.extend(['planar_rotation:' + field] * len(added))
    matrix = np.asarray(rows, float).reshape((len(rows), total))
    target = np.asarray(rhs, float)
    if len(rows):
        particular, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=_RCOND)
        feasible = _constraint_residual(matrix, particular, target) <= PHYSICS_TOLERANCE
    else:
        rank, feasible = 0, True
    return matrix, target, bool(feasible), int(rank), tuple(labels), tuple(offsets), tuple(row_scales), tuple(row_keys)


def coefficient_constraints_system(equations, constraints):
    """Joint A c=b, with coefficients flattened in equation/term order.

    A planar tensor pair means the independent components Q11, Q12 of the
    symmetric traceless matrix [[Q11,Q12],[Q12,-Q11]]. Vector pairs follow the
    declared axis order. Rotated target partners must occur in this system.
    """
    signatures = _system_signature(equations)
    rules = normalize_constraints(constraints)
    matrix, rhs, feasible, rank, labels, offsets, row_scales, row_keys = _compiled_system(
        signatures, json.dumps(rules, sort_keys=True))
    return {'matrix': matrix.copy(), 'rhs': rhs.copy(), 'feasible': feasible,
            'rank': rank, 'labels': list(labels), 'coefficient_offsets': list(offsets),
            'target_fields': [field for field, _, _ in signatures],
            'rule_applicability': _rule_applicability(rules, [field for field, _, _ in signatures]),
            'row_scales': list(row_scales), 'row_keys': list(row_keys),
            'row_normalization': 'divide_by_max_absolute_row_or_rhs_v1'}


def assess_equation_system(equations, constraints):
    """Audit a fitted equation system under the declared joint transformations."""
    _system_signature(equations)
    coefficients = []
    for equation in equations:
        if 'terms' not in equation:
            raise ValueError('joint fitted checks require terms with actual coefficients')
        for term in equation['terms']:
            if 'coefficient' not in term:
                raise ValueError('joint fitted checks require every coefficient')
            coefficients.append(float(term['coefficient']))
    coefficients = np.asarray(coefficients, float)
    if not np.isfinite(coefficients).all():
        raise ValueError('joint physical coefficients must be finite')
    rules, checks = normalize_constraints(constraints), []
    for rule in rules:
        constraint = coefficient_constraints_system(equations, [rule])
        violation = _constraint_residual(constraint['matrix'], coefficients, constraint['rhs'])
        checks.append({'name': rule['name'], 'valid': bool(violation <= PHYSICS_TOLERANCE),
                       'normalized_residual': violation, 'tolerance': PHYSICS_TOLERANCE,
                       'coefficient_constraint_count': len(constraint['rhs']),
                       'support_can_satisfy_rule': constraint['feasible'],
                       'applicability': constraint['rule_applicability'][0]})
    return {'physics_constraints': [rule['name'] for rule in rules],
            'physics_valid': all(check['valid'] for check in checks),
            'physics_status': ('not_applicable' if checks and not any(check['applicability']['applied_targets'] for check in checks) else 'checked' if checks else 'no_rules_declared'),
            'physics_violation_count': sum(not check['valid'] for check in checks),
            'physics_checks': checks, 'target_fields': [equation['target_field'] for equation in equations],
            'joint_coefficients': len(coefficients)}


def support_admissible(expressions, constraints=None, *, target_field='u', target_time_order=1):
    """Retain partial supports; later terms can cancel a current violation."""
    _target(target_field, target_time_order)
    tuple(_unpack(expression) for expression in expressions)
    normalize_constraints(constraints)
    return True


def fit_constrained_lstsq(matrix, target, constraint_matrix, constraint_rhs):
    """Fit A c=b with a particular solution and null-space least squares.

    Rank is constraint rank plus free-fit rank. Singular values describe only
    the free-fit matrix; a fully fixed coefficient vector returns an empty list.
    """
    matrix, target = np.asarray(matrix, float), np.asarray(target, float)
    a, b = np.asarray(constraint_matrix, float), np.asarray(constraint_rhs, float)
    if matrix.ndim != 2 or target.ndim != 1 or len(target) != len(matrix):
        raise ValueError('fit requires a matrix and matching target vector')
    if a.ndim != 2 or a.shape[1] != matrix.shape[1] or b.shape != (len(a),):
        raise ValueError('coefficient constraint shapes do not match the design matrix')
    if not all(np.isfinite(value).all() for value in (matrix, target, a, b)):
        raise ValueError('fit and constraint arrays must be finite')
    if not len(a):
        coefficient, _, rank, singular = np.linalg.lstsq(matrix, target, rcond=_RCOND)
        return coefficient, int(rank), singular
    scales = np.maximum(np.max(np.abs(a), axis=1), np.abs(b))
    scales[scales == 0] = 1.0
    a, b = a / scales[:, None], b / scales
    particular, _, constraint_rank, _ = np.linalg.lstsq(a, b, rcond=_RCOND)
    if _constraint_residual(a, particular, b) > PHYSICS_TOLERANCE:
        raise ValueError('infeasible physical coefficient constraints')
    _, _, vh = np.linalg.svd(a, full_matrices=True)
    null = vh[constraint_rank:].T
    if not null.shape[1]:
        return particular, int(constraint_rank), np.empty(0)
    free, _, free_rank, singular = np.linalg.lstsq(matrix @ null, target - matrix @ particular,
                                                 rcond=_RCOND)
    coefficient = particular + null @ free
    if _constraint_residual(a, coefficient, b) > PHYSICS_TOLERANCE:
        raise ValueError('physical coefficient constraint lost numerical accuracy')
    return coefficient, int(constraint_rank + free_rank), singular


def _unpack(value):
    if isinstance(value, Expr): return value
    if not isinstance(value, (list, tuple)) or not value:
        raise TypeError('expression must be an Expr or packed expression')
    return Expr(value[0], tuple(_unpack(child) for child in value[1:]))


def assess_candidate(terms, constraints=None, *, target_field='u', target_time_order=1):
    """Check the fitted whole equation, including actual coefficients."""
    expressions, coefficients = [], []
    for term in terms:
        if isinstance(term, Mapping):
            if 'coefficient' not in term:
                raise ValueError('fitted physical checks require every coefficient')
            expression, coefficient = term['expression'], term['coefficient']
        else:
            expression, coefficient = term
        expressions.append(_unpack(expression))
        coefficients.append(float(coefficient))
    coefficients = np.asarray(coefficients)
    if not np.isfinite(coefficients).all():
        raise ValueError('physical coefficients must be finite')
    rules = normalize_constraints(constraints)
    checks = []
    for rule in rules:
        constraint = coefficient_constraints(expressions, [rule], target_field=target_field,
                                             target_time_order=target_time_order)
        violation = _constraint_residual(constraint['matrix'], coefficients, constraint['rhs'])
        checks.append({'name': rule['name'], 'valid': bool(violation <= PHYSICS_TOLERANCE),
                       'normalized_residual': violation, 'tolerance': PHYSICS_TOLERANCE,
                       'coefficient_constraint_count': len(constraint['rhs']),
                       'support_can_satisfy_rule': constraint['feasible'],
                       'applicability': constraint['rule_applicability'][0]})
    return {'physics_constraints': [row['name'] for row in rules],
            'physics_valid': all(row['valid'] for row in checks),
            'physics_status': ('not_applicable' if checks and not any(row['applicability']['applied_targets'] for row in checks) else 'checked' if checks else 'no_rules_declared'),
            'physics_violation_count': sum(not row['valid'] for row in checks),
            'physics_checks': checks}


def canonical_complexity_system(equations, constraints=None):
    """Count the normalized equation system in the frozen v2 comparison order."""
    signatures = _system_signature(equations)
    nodes_total, terms_total, derivative_order = 0, 0, 0
    symbolic_matrices, parameters = [], set()

    def nodes(value):
        if isinstance(value, sp.core.function.AppliedUndef): return 1
        if isinstance(value, sp.Derivative): return 1 + nodes(value.expr)
        if not value.args: return 1
        own = len(value.args) - 1 if isinstance(value, (sp.Add, sp.Mul)) else 1
        return own + sum(nodes(child) for child in value.args)

    def order(value):
        if isinstance(value, sp.Derivative):
            return sum(count for _, count in value.variable_count) + order(value.expr)
        return max((order(child) for child in value.args), default=0)

    for _, _, expressions in signatures:
        algebra, bases = Algebra([]), set()
        values = [algebra.normalized(expression) for expression in expressions]
        for value in values:
            for part in sp.Add.make_args(value):
                _, base = part.as_independent(*algebra.coords, as_Add=False)
                if part != 0: bases.add(base)
        nodes_total += sum(nodes(base) for base in bases) + max(0, len(bases) - 1)
        terms_total += len(bases)
        derivative_order = max(derivative_order, max((order(base) for base in bases), default=0))
        rows, _ = _identity_rows(values, sp.Integer(0))
        symbolic_matrices.append(np.asarray(rows, dtype=float).reshape((len(rows), len(expressions))))
        parameters.update(op for expression in expressions for op in expression.operators if is_parameter(op))
    nrows = sum(matrix.shape[0] for matrix in symbolic_matrices)
    ncols = sum(matrix.shape[1] for matrix in symbolic_matrices)
    symbolic_columns = np.zeros((nrows, ncols))
    row, col = 0, 0
    for matrix in symbolic_matrices:
        height, width = matrix.shape
        symbolic_columns[row:row + height, col:col + width] = matrix
        row += height
        col += width
    constraint = coefficient_constraints_system(equations, constraints)
    matrix = constraint['matrix']
    if len(matrix):
        _, _, vh = np.linalg.svd(matrix, full_matrices=True)
        null = vh[constraint['rank']:].T
    else:
        null = np.eye(ncols)
    projected = symbolic_columns @ null
    free = int(np.linalg.matrix_rank(projected, tol=_RCOND)) if projected.size else 0
    return (int(nodes_total), int(terms_total), int(free + len(parameters)), int(derivative_order))


def select_candidate(entries, constraints=None, *, target_field='u', target_time_order=1,
                     one_standard_error=True):
    """Use independent validation groups and the frozen canonical complexity tuple."""
    normalize_constraints(constraints)
    if not entries: raise ValueError('entries must not be empty')


    finite = []
    for row in entries:
        value = float(row.get('validation_relative_mse', row.get('val_loss', math.nan)))
        if math.isfinite(value):
            if value < 0: raise ValueError('validation losses must be nonnegative')
            finite.append(row)
    if not finite: raise ValueError('entries must contain a finite validation loss')
    entries, audited, group_counts = finite, [], set()
    for index, row in enumerate(entries):
        item = dict(row)
        complexity = item.get('complexity')
        if complexity is not None and (isinstance(complexity, bool) or
                not isinstance(complexity, (int, np.integer)) or complexity < 0):
            raise ValueError('complexity must be a nonnegative integer')
        groups = np.asarray(item.get('validation_group_losses', []), float)
        if groups.ndim != 1 or not np.isfinite(groups).all() or np.any(groups < 0):
            raise ValueError('validation group losses must be a finite nonnegative vector')
        group_counts.add(len(groups))
        item['validation_selection_loss'] = (float(groups.mean()) if len(groups) else
            float(item.get('validation_relative_mse', item.get('val_loss'))))
        item.update(assess_candidate(item.get('terms', []), constraints,
                                     target_field=target_field, target_time_order=target_time_order))
        item['physics_complexity_tuple'] = canonical_complexity_system([{'target_field': target_field,
            'target_time_order': target_time_order, 'terms': item.get('terms', [])}], constraints)
        item['_physics_index'] = index
        audited.append(item)
    if len(group_counts) != 1: raise ValueError('candidates must use the same validation groups')
    admissible = [row for row in audited if row['physics_valid']]
    if not admissible:
        error = NoAdmissibleCandidate('no candidate satisfies the declared physical rules')
        error.physics_selection_audit = {'status': 'no_admissible_candidate', 'finalized': False,
                                         'candidate_count': len(entries), 'admissible_count': 0}
        error.audited_candidates = audited
        raise error
    def objective(row): return row['validation_selection_loss'], row['physics_complexity_tuple']
    frontier = [row for row in admissible if not any(
        all(a <= b for a, b in zip(objective(other), objective(row))) and
        any(a < b for a, b in zip(objective(other), objective(row))) for other in admissible)]
    best = min(frontier, key=lambda row: (row['validation_selection_loss'],
                                         row['physics_complexity_tuple'], row['_physics_index']))
    groups = best.get('validation_group_losses', [])
    available = len(groups) > 1
    insufficient = bool(one_standard_error and not available)
    se = float(np.std(groups, ddof=1) / math.sqrt(len(groups))) if available else None
    threshold = best['validation_selection_loss'] + (se if one_standard_error and available else 0.0)
    eligible = ([best] if insufficient else
                [row for row in frontier if row['validation_selection_loss'] <= threshold])
    chosen = min(eligible, key=lambda row: (row['physics_complexity_tuple'],
                                           row['validation_selection_loss'], row['_physics_index']))
    audit = {'rule': 'physics_admissibility_pareto_then_one_standard_error_complexity',
             'status': 'INSUFFICIENT_VALIDATION' if insufficient else 'admissible',
             'finalized': not insufficient, 'candidate_count': len(entries),
             'admissible_count': len(admissible), 'fallback': False,
             'pareto_front_indices': [row['_physics_index'] for row in frontier],
             'best_validation_loss': best['validation_selection_loss'],
             'validation_loss_aggregation': 'equal_group_mean' if len(groups) else 'row_mean',
             'one_standard_error_available': available,
             'validation_standard_error': se, 'validation_group_count': len(groups),
             'threshold': None if insufficient else threshold,
             'eligible_indices': [row['_physics_index'] for row in eligible],
             'selected_index': chosen['_physics_index'],
             'selected_complexity_tuple': list(chosen['physics_complexity_tuple']),
             'complexity_protocol': 'selection_complexity_v2',
             'diagnostic_choice_only': insufficient}
    for row in audited: row.pop('_physics_index', None)
    return entries[audit['selected_index']], audited, audit
