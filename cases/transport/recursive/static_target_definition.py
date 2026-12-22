"""Public derived-target identities, independent of data and fitted coefficients.

A target definition is an observation operator, not a discovered physical law.
Its exact span in an unknown-free RHS support supplies a definitional relation.
That relation is recorded rather than counted as an independent physical model.
"""
from collections import OrderedDict
from collections.abc import Mapping

import sympy as sp

from .expressions import Expr, is_diff, is_time_diff


class StaticTargetDefinition:
    def __init__(self, metadata, target_name, unknown_field=None):
        definitions = metadata.get('derived_field_definitions', {})
        if not isinstance(definitions, Mapping):
            raise ValueError('derived_field_definitions must map field names to public prefix trees')
        self.definitions = dict(definitions)
        self.target_name, self.unknown_field = target_name, unknown_field
        self.coords = sp.symbols('x y z t')
        self.axes = set(metadata.get('spatial_axes', ('x', 'y', 'z')))
        self.fields = {row['name'] for row in metadata.get('fields', [])}
        self.cache, self.expanded_definitions = {}, {}
        self.support_cache = OrderedDict()
        self.maximum_support_cache = 1024
        self.target = (self._field(target_name, ()) if target_name in self.definitions else None)
        self.target_has_space = self.target is not None and self.has_space(self.target)

    @staticmethod
    def _canonical(value):
        if any(power.exp.is_negative for power in value.atoms(sp.Pow)):
            value = sp.cancel(value)
        return sp.expand(value)

    def _field(self, name, path):
        if name in self.definitions:
            if name in path:
                raise ValueError('Cyclic public derived-field definition: ' + ' -> '.join((*path, name)))
            if name not in self.expanded_definitions:
                self.expanded_definitions[name] = self._canonical(self._prefix(self.definitions[name], (*path, name)))
            return self.expanded_definitions[name]
        if name not in self.fields:
            raise ValueError('Unknown field in public derived-field definition: ' + str(name))
        return sp.Function(name)(*self.coords)

    def _prefix(self, expression, path=()):
        if isinstance(expression, Expr):
            op, children = expression.op, expression.args
        elif isinstance(expression, (list, tuple)) and expression:
            op, children = expression[0], expression[1:]
        else:
            raise ValueError('A public derived-field expression must be a nonempty prefix tree')
        if not isinstance(op, str):
            raise ValueError('A public prefix operator must be a string')
        if not children:
            if op.startswith('Param:'):
                return sp.Symbol(op, real=True)
            try:
                number = sp.Rational(op)
                if number.is_finite:
                    return number
            except (TypeError, ValueError):
                pass
            return self._field(op, path)
        unary = {'Identity', 'Neg', 'Sin', 'Cos', 'Tanh', 'Exp'}
        binary = {'Add', 'Sub', 'Mul', 'Div', 'Pow'}
        expected = 1 if op in unary or is_diff(op) or is_time_diff(op) else 2 if op in binary else None
        if expected is None or len(children) != expected:
            raise ValueError('Invalid operator or arity in public derived-field expression: ' + op)
        args = [self._prefix(child, path) for child in children]
        if op == 'Identity': return args[0]
        if op == 'Neg': return -args[0]
        if op == 'Add': return args[0] + args[1]
        if op == 'Sub': return args[0] - args[1]
        if op == 'Mul': return args[0] * args[1]
        if op == 'Div': return args[0] / args[1]
        if op == 'Pow': return args[0] ** args[1]
        if is_diff(op) or is_time_diff(op):
            value = args[0]
            for axis in op[1:]:
                value = sp.diff(value, self.coords['xyzt'.index(axis)])
            return value
        return {'Sin': sp.sin, 'Cos': sp.cos, 'Tanh': sp.tanh, 'Exp': sp.exp}[op](args[0])

    def normalize(self, expression):
        if expression not in self.cache:
            self.cache[expression] = self._canonical(self._prefix(expression))
        return self.cache[expression]

    def has_space(self, value):
        return any(any(str(axis) in self.axes for axis, _ in derivative.variable_count)
                   for derivative in value.atoms(sp.Derivative))

    def equation_type(self, expressions, coefficients, *, rhs_normalize=None):
        left = self.target if self.target is not None else sp.Function(self.target_name)(*self.coords)
        normalize = self.normalize if rhs_normalize is None else rhs_normalize
        right = sp.expand(sum(sp.Float(str(float(c)), 30) * normalize(e)
                              for e, c in zip(expressions, coefficients)))
        residual = sp.expand(left - right)
        return {'derived_target_expanded': self.target is not None,
                'target_formula': str(left), 'residual_formula': str(residual),
                'target_has_spatial_operator': bool(self.has_space(left)),
                'has_spatial_operator': bool(self.has_space(residual))}

    def identity(self, expressions):
        """Check exact target span using only columns independent of the unknown.

        A rejected support stays definitional after adding columns, so callers
        may use this check to prune partial supports. No numerical threshold or
        fitted outer coefficient is involved.
        """
        key = tuple(expressions)
        if key in self.support_cache:
            self.support_cache.move_to_end(key)
            return self.support_cache[key]
        report = {'checked': False, 'detected': False, 'data_independent': True,
                  'target_field': self.target_name, 'unknown_field': self.unknown_field,
                  'source': 'public_derived_field_definitions'}
        if self.target is None:
            report['status'] = 'no_declared_derived_target'
            return report
        unknown = sp.Function(self.unknown_field)(*self.coords) if self.unknown_field else None
        indices, values = [], []
        for index, expression in enumerate(expressions):
            value = self.normalize(expression)
            if unknown is None or not value.has(unknown):
                indices.append(index)
                values.append(value)
        # Exact additive bodies are independent formal differential functions.
        # Parameters are formal constants; no observation-grid rank is used.
        dictionaries = []
        for value in [*values, self.target]:
            parts = {}
            for term in sp.Add.make_args(sp.expand(value)):
                coefficient, body = term.as_independent(*self.coords, as_Add=False)
                parts[body] = parts.get(body, sp.Integer(0)) + coefficient
            dictionaries.append(parts)
        bodies = sorted(set().union(*(set(row) for row in dictionaries)), key=sp.srepr)
        matrix = sp.Matrix([[row.get(body, sp.Integer(0)) for row in dictionaries] for body in bodies])
        reduced, pivots = matrix.rref()
        column_count = len(values)
        target_in_span = column_count not in pivots
        report.update(checked=True, detected=bool(target_in_span),
                      status='derived_target_definition_reconstruction' if target_in_span else 'independent_of_definition_span',
                      target_formula=str(self.target), unknown_free_support_indices=indices,
                      unknown_free_support_formulas=[str(value) for value in values],
                      rank_scope='target_and_unknown_free_rhs_columns',
                      unknown_free_rhs_column_count=column_count,
                      symbolic_rhs_rank=sum(index < column_count for index in pivots),
                      symbolic_augmented_rank=len(pivots),
                      symbolic_augmented_nullity=column_count + 1 - len(pivots),
                      coefficient_field='formal_constants_independent_of_coordinates')
        if target_in_span:
            solution = [sp.Integer(0)] * column_count
            for row, pivot in enumerate(pivots):
                if pivot < column_count:
                    solution[pivot] = reduced[row, column_count]
            direction = [sp.Integer(0)] * len(expressions)
            for index, coefficient in zip(indices, solution):
                direction[index] = -coefficient
            report['definition_direction'] = {
                'column_order': ['target', *[str(self.normalize(e)) for e in expressions]],
                'coefficients': ['1', *map(str, direction)],
                'relation': 'target minus the listed unknown-free RHS combination equals zero'}
            report['ambiguity'] = {
                'retain_definitional_relation': True,
                'physical_relations_can_combine_with_definition': True,
                'all_explicit_rhs_coefficients_necessarily_nonunique': False,
                'explanation': 'The augmented implicit relation has a definition direction. Explicit RHS uniqueness also depends on its own design rank; independent physical relations and their equivalence class must be retained.'}
        self.support_cache[key] = report
        if len(self.support_cache) > self.maximum_support_cache:
            self.support_cache.popitem(last=False)
        return report
