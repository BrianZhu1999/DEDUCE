"""Shared candidate-family retention for CLI and in-process DEDUCE searches.

The module has no dependency on either search driver.  Both entry points keep
the same bounded set of polynomial and open expression families.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .expressions import Expr, is_diff, unpack, make, canonicalize_linear_derivatives


def _trees(terms):
    return [term if isinstance(term, Expr) else
            unpack(term['expression'] if isinstance(term, dict) else term)
            for term in terms]


def polynomial_profile(expression, cache):
    """Describe arithmetic differential families without a tree-size cutoff."""
    if expression in cache:
        return cache[expression]
    if not expression.args:
        constant = expression.op == '1' or expression.op.startswith(('Param:', 'Const:'))
        result = (0 if constant else 1, 0, (), () if constant else (expression.op,))
    elif expression.op not in ('Add', 'Mul') and not is_diff(expression.op):
        result = None
    else:
        children = [polynomial_profile(child, cache) for child in expression.args]
        if any(child is None for child in children):
            result = None
        else:
            degree = (max(child[0] for child in children) if expression.op == 'Add'
                      else sum(child[0] for child in children))
            derivatives = {}
            for child in children:
                for axis, count in child[2]:
                    derivatives[axis] = derivatives.get(axis, 0) + count
            if is_diff(expression.op):
                for axis in expression.op[1:]:
                    derivatives[axis] = derivatives.get(axis, 0) + 1
            names = tuple(sorted({name for child in children for name in child[3]}))
            result = (degree, expression.order, tuple(sorted(derivatives.items())), names)
    cache[expression] = result
    return result


def _canonical_expression(expression, cache=None):
    """Canonicalize algebraic tree syntax before bounded candidate identity."""
    expression = expression if isinstance(expression, Expr) else unpack(expression)
    if cache is not None and expression in cache:
        return cache[expression]
    children = tuple(_canonical_expression(child, cache) for child in expression.args)
    if expression.op in ('Add', 'Mul'):
        flat = []
        for child in children:
            flat.extend(child.args if child.op == expression.op else (child,))
        if expression.op == 'Mul':
            flat = [child for child in flat if child.op not in {'1', 'Const:1', 'Const:1.0'}]
            if not flat:
                return Expr('1')
        flat.sort(key=lambda child: json.dumps(child.pack(), sort_keys=True, separators=(',', ':')))
        current = flat[0] if len(flat) == 1 else flat[0]
        for child in flat[1:]:
            current = Expr(expression.op, (current, child))
    else:
        current = Expr(expression.op, children)
    result = canonicalize_linear_derivatives(current)
    if cache is not None:
        cache[expression] = result
    return result


def _canonical_identity(identity, cache=None):
    """Normalize only algebraic expression fields; preserve source and parameter metadata."""
    if isinstance(identity, dict):
        out = dict(identity)
        if 'terms' in out:
            terms = out['terms']
            if isinstance(terms, list):
                normalized = []
                for term in terms:
                    if isinstance(term, str):
                        try: term = json.loads(term)
                        except (TypeError, ValueError): pass
                    if isinstance(term, (list, tuple)):
                        normalized.append(_canonical_expression(term, cache).pack())
                    else:
                        normalized.append(term)
                out['terms'] = sorted(normalized, key=lambda value: json.dumps(value, sort_keys=True, separators=(',', ':')))
        return {key: _canonical_identity(value, cache) for key, value in out.items()}
    if isinstance(identity, list):
        return [_canonical_identity(value, cache) for value in identity]
    return identity


def candidate_structure_id(row, *, canonical_cache=None):
    """Identify algebraic structure and internal values independently of loss."""
    identity = row.get('_retention_identity')
    if identity is None:
        terms = [_canonical_expression(expression, canonical_cache).pack() for expression in _trees(row['terms'])]
        identity = {'terms': sorted(terms, key=lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'))),
                    'parameters': row.get('parameters', {})}
    else:
        identity = _canonical_identity(identity, canonical_cache)
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def candidate_structure_families(row, *, canonical_cache=None):
    """Describe polynomial degree/derivatives and open operators uniformly."""
    profiles, opened = set(), set()
    cache = {}

    def inspect_operators(expression):
        if expression.args and expression.op not in {'Add', 'Mul'} and not is_diff(expression.op):
            opened.add(('operator', expression.op))
        for child in expression.args:
            inspect_operators(child)

    for expression in (_canonical_expression(value, canonical_cache) for value in _trees(row['terms'])):
        profile = polynomial_profile(expression, cache)
        if profile is not None and profile[0] > 0:
            profiles.add(('polynomial', *profile))
        inspect_operators(expression)
    return sorted(profiles | opened, key=repr)


def retain_candidate_families(candidates, maximum, *, required=(), audit=None, mode="legacy"):
    """Keep a bounded, interleaved set of polynomial and open model families."""
    if mode not in {"legacy", "delayed_shape"}:
        raise ValueError("Unknown candidate retention mode: " + str(mode))
    if maximum < 1:
        raise ValueError('At least one candidate branch must be retained')
    # Candidate rows remain unchanged during this call. Cache the expensive
    # structural canonicalization once per row, without retaining mutable rows
    # or stale parameter values between calls.
    identities, trees, complexities, losses = {}, {}, {}, {}
    canonical_cache = {}

    def identity(row):
        key = id(row)
        if key not in identities:
            identities[key] = candidate_structure_id(row, canonical_cache=canonical_cache)
        return identities[key]

    def expressions(row):
        key = id(row)
        if key not in trees:
            trees[key] = _trees(row['terms'])
        return trees[key]

    rows, seen = [], set()
    for row in [*required, *candidates]:
        key = identity(row)
        if key not in seen:
            rows.append(row)
            seen.add(key)
    descriptions = {identity(row): candidate_structure_families(row, canonical_cache=canonical_cache) for row in rows}

    def complexity(row):
        key = id(row)
        if key not in complexities:
            complexities[key] = sum(expression.size for expression in expressions(row))
        return complexities[key]

    def loss(row):
        key = id(row)
        if key not in losses:
            value = float(row.get('val_loss', row.get('validation_relative_mse', 1e30)))
            losses[key] = value if np.isfinite(value) else 1e30
        return losses[key]

    def representative(row):
        return complexity(row), loss(row), identity(row)

    groups = {}
    for row in rows:
        for family in descriptions[identity(row)]:
            groups.setdefault(family, []).append(row)
    queues = {family: sorted(group, key=representative) for family, group in groups.items()}

    def ordered_families(predicate):
        return sorted((family for family in queues if predicate(family)),
                      key=lambda family: (loss(queues[family][0]), complexity(queues[family][0]), repr(family)))

    polynomial = ordered_families(lambda family: family[0] == 'polynomial' and family[1] > 1)
    opened = ordered_families(lambda family: family[0] == 'operator')
    other = ordered_families(lambda family: family[0] == 'polynomial' and family[1] <= 1)
    kept, kept_ids = [], set()
    capacity = 8 if mode == "delayed_shape" and maximum > 8 else maximum

    def retain(row):
        key = identity(row)
        if key not in kept_ids and len(kept) < capacity:
            kept_ids.add(key)
            kept.append(row)

    for row in required:
        retain(row)
    for depth in range(max(len(polynomial), len(opened))):
        for families in (polynomial, opened):
            if depth < len(families):
                retain(queues[families[depth]][0])
    for family in other:
        retain(queues[family][0])
    for row in rows:
        retain(row)
    if mode == 'delayed_shape' and maximum > 8:
        legacy_audit = {'retained_ids': [identity(row) for row in kept]}
        capacity = maximum
        reference = required[0] if required else min(rows, key=loss, default=None)
        tolerance = float(reference.get('selection_tolerance', 0.)) if reference else 0.
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError('Candidate retention tolerance must be finite and nonnegative')
        limit = loss(reference) + tolerance if reference else -np.inf
        shape_groups = {}
        for row in rows:
            if loss(row) > limit:
                continue
            for expression in expressions(row):
                profile = polynomial_profile(expression, {})
                if profile is None or profile[0] <= 1:
                    continue
                outer, inside = [], expression
                while is_diff(inside.op):
                    outer.append(inside.op)
                    inside = inside.args[0]
                shape = (profile, tuple(outer), inside.op)
                shape_groups.setdefault(shape, []).append(row)
        representatives = {identity(row): row for row in
                           (min(group, key=representative) for group in shape_groups.values())}
        for row in sorted(representatives.values(), key=representative):
            retain(row)
        for row in rows:
            retain(row)
    if audit is not None:
        audit.update(rule='polynomial_degree_derivative_and_open_operator_round_robin',
                     maximum=maximum, mode=mode,
                     candidates=[{'id': identity(row),
                                  'families': descriptions[identity(row)],
                                  'expressions': [expression.pack() for expression in expressions(row)],
                                  'parameters': row.get('parameters', {}),
                                  'complexity': complexity(row), 'validation_loss': loss(row),
                                  'val_loss': loss(row),
                                  'retained': identity(row) in kept_ids} for row in rows],
                     retained_ids=[identity(row) for row in kept],
                     required_ids=[identity(row) for row in required],
                     dropped_required_ids=[identity(row) for row in required
                                           if identity(row) not in kept_ids],
                     dropped_ids=[identity(row) for row in rows
                                  if identity(row) not in kept_ids])
    if audit is not None and mode == 'delayed_shape' and maximum > 8:
        audit.update(rule='legacy_eight_plus_deferred_nonlinear_polynomial_shapes',
                     legacy_retained_ids=legacy_audit['retained_ids'],
                     deferred_retained_ids=[identity(row) for row in kept
                                            if identity(row) not in set(legacy_audit['retained_ids'])],
                     deferred_shape_count=len(shape_groups),
                     deferred_loss_reference=loss(reference) if reference else None,
                     deferred_loss_tolerance=tolerance,
                     deferred_loss_limit=limit if reference else None,
                     tolerance_interpretation='original development standard-error selection setting')
    return kept
