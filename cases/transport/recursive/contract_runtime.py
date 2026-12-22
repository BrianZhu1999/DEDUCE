"""Shared mode-aware physical declarations, compiler metadata and constrained fit.

Symbolic transformations live in core.physics. Both the public adapter and
standalone search use this module for mixed strict and approximate fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from typing import Any, Mapping

import numpy as np

from pathlib import Path
import hashlib


_SUPPORTED = {
    "conservation": "conservation",
    "zero_state_preserving": "zero_state_preserving",
    "flux_conservation": "conservation",
    "mirror": "mirror_symmetry",
    "mirror_symmetry": "mirror_symmetry",
    "galilean": "galilean_invariance",
    "galilean_invariance": "galilean_invariance",
    "axis_permutation": "axis_permutation",
    "scalar_rotation": "scalar_rotation",
    "planar_rotation": "planar_rotation",
}
_MODES = {"exact", "approximate", "diagnostic"}
_META_KEYS = {"mode", "sigma", "covariance", "requirements", "coordinates", "assumptions", "covariance_source", "covariance_row_keys"}


@dataclass(frozen=True)
class ContractDeclaration:
    rule: dict[str, Any]
    mode: str = "exact"
    requirements: tuple[str, ...] = ()
    covariance: Any = None
    covariance_source: Any = None
    covariance_row_keys: Any = None
    covariance_explicit: bool = False


class PhysicsContractRegistry:
    """Registry of declaration metadata and supported symbolic rule names."""

    def __init__(self) -> None:
        self._rules: dict[str, dict[str, Any]] = {
            name: {"name": canonical, "supported": True}
            for name, canonical in _SUPPORTED.items()
        }
        self._rules["zero_state_preserving"].update(
            variables="explicit state_fields and target_fields", coordinates="inherited equation coordinates",
            assumptions="the declared zero state belongs to each expression regular domain",
            transformation="set declared state fields and all their derivatives to zero in the complete equation",
            constraints="linear coefficient identity after whole-equation zero-state substitution",
            inapplicable="zero-state pole, nonfinite substitution or unsupported nonlinear coefficient identity")
        self._rules["conservation"]["conserved_field_semantics"] = "variable declaration; no implicit zero-state rule"

    def register(self, name: str, *, canonical: str | None = None,
                 requirements: tuple[str, ...] = ()) -> None:
        key = str(name).lower().strip()
        canonical = canonical or key
        if canonical not in set(_SUPPORTED.values()):
            raise ValueError(f"unsupported canonical rule: {canonical}")
        self._rules[key] = {"name": canonical, "supported": True,
                            "requirements": tuple(requirements)}

    def resolve(self, name: str) -> dict[str, Any] | None:
        return self._rules.get(str(name).lower().strip())

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._rules))


class PhysicsContractCompiler:
    """Compile declarations into the existing DEDUCE coefficient constraints."""

    def __init__(self, registry: PhysicsContractRegistry | None = None) -> None:
        self.registry = registry or PhysicsContractRegistry()

    def _declarations(self, spec: Any) -> tuple[list[ContractDeclaration], list[dict[str, Any]]]:
        if spec is None:
            return [], []
        if isinstance(spec, Mapping):
            if "constraints" in spec and "principles" in spec:
                raise ValueError("declare constraints or principles, not both")
            spec = spec.get("constraints", spec.get("principles", [spec]))
        if isinstance(spec, str):
            spec = [spec]
        if not isinstance(spec, (list, tuple)):
            raise TypeError("physics contract must be a rule or sequence")
        parsed: list[ContractDeclaration] = []
        deferred: list[dict[str, Any]] = []
        for item in spec:
            if isinstance(item, str):
                item = {"name": item}
            if not isinstance(item, Mapping):
                raise TypeError("each contract rule must be a name or mapping")
            raw = str(item.get("name", item.get("type", ""))).lower().strip()
            info = self.registry.resolve(raw)
            mode = str(item.get("mode", "exact")).lower().strip()
            if mode not in _MODES:
                raise ValueError(f"unknown contract mode: {mode!r}")
            if info is None:
                deferred.append({"name": raw, "mode": mode,
                                 "status": "unsupported_contract"})
                continue
            rule = {key: value for key, value in item.items()
                    if key not in _META_KEYS}
            rule["name"] = info["name"]
            requirements = item.get("requirements", info.get("requirements", ()))
            if isinstance(requirements, str):
                requirements = (requirements,)
            elif not isinstance(requirements, (list, tuple)):
                raise TypeError("requirements must be a string or sequence")
            parsed.append(ContractDeclaration(
                rule=rule, mode=mode, requirements=tuple(map(str, requirements)),
                covariance=item.get("covariance", item.get("sigma")),
                covariance_source=item.get("covariance_source"),
                covariance_row_keys=item.get("covariance_row_keys"),
                covariance_explicit="covariance" in item))
        return parsed, deferred

    @staticmethod
    def _empty(mode: str, requirements: list[str], deferred: list[dict[str, Any]]) -> dict[str, Any]:
        return {"status": "ok" if not deferred else "unsupported_contract",
                "mode": mode, "matrix": np.zeros((0, 0)), "rhs": np.zeros(0),
                "rank": 0, "feasible": not deferred, "labels": [],
                "coefficient_offsets": [0], "target_fields": [],
                "requirements": requirements, "deferred_rules": deferred,
                "condition_number": 0.0}

    def compile(self, spec: Any, *, expressions: list[Any] | None = None,
                equations: list[Mapping[str, Any]] | None = None,
                target_field: str = "u", target_time_order: int = 1) -> dict[str, Any]:
        declarations, deferred = self._declarations(spec)
        supported = [item for item in declarations if item.mode != "diagnostic"]
        exact = [item.rule for item in supported if item.mode == "exact"]
        approximate = [item for item in supported if item.mode == "approximate"]
        diagnostic = [item for item in declarations if item.mode == "diagnostic"]
        requirements = [req for item in declarations for req in item.requirements]
        if not exact and not approximate:
            result = self._empty("diagnostic" if diagnostic else "exact", requirements, deferred)
            width = (sum(len(eq.get("expressions", eq.get("terms", []))) for eq in equations)
                     if equations is not None else len(expressions or []))
            result["matrix"] = np.zeros((0, width))
            if equations is not None:
                widths = [len(eq.get("expressions", eq.get("terms", []))) for eq in equations]
                result["coefficient_offsets"] = np.cumsum([0,*widths]).tolist()
                result["target_fields"] = [eq["target_field"] for eq in equations]
            result["deferred_rules"].extend({"name": item.rule["name"], "mode": item.mode,
                                              "status": "diagnostic_only"}
                                             for item in diagnostic)
            return result
        soft_rules = [item.rule for item in approximate]

        def compile_rules(rules):
            if not rules:
                if equations is None:
                    width = len(expressions or [])
                    return {"matrix": np.zeros((0, width)), "rhs": np.zeros(0),
                            "rank": 0, "feasible": True, "labels": []}
                width = sum(len(eq.get("expressions", eq.get("terms", []))) for eq in equations)
                return {"matrix": np.zeros((0, width)), "rhs": np.zeros(0),
                        "rank": 0, "feasible": True, "labels": [],
                        "coefficient_offsets": np.cumsum([0, *[
                            len(eq.get("expressions", eq.get("terms", []))) for eq in equations
                        ]]).tolist(),
                        "target_fields": [eq["target_field"] for eq in equations]}
            if equations is None:
                if expressions is None:
                    raise ValueError("expressions are required for a single equation")
                from .physics import coefficient_constraints
                return coefficient_constraints(expressions, rules,
                                               target_field=target_field,
                                               target_time_order=target_time_order)
            from .physics import coefficient_constraints_system
            return coefficient_constraints_system(equations, rules)

        try:
            compiled = compile_rules(exact)
            soft = compile_rules(soft_rules)
        except (ValueError, TypeError) as exc:
            return {"status": ("unsupported_contract" if getattr(exc, "status", None) == "unsupported_contract"
                               else "invalid_or_infeasible"), "mode": "mixed" if approximate and exact else
                    ("approximate" if approximate else "exact"), "matrix": np.zeros((0, 0)),
                    "rhs": np.zeros(0), "rank": 0, "feasible": False, "labels": [],
                    "coefficient_offsets": [], "target_fields": [], "requirements": requirements,
                    "deferred_rules": deferred + [{"name": item.rule["name"], "mode": item.mode,
                                                     "status": ("unsupported_contract" if getattr(exc, "status", None) == "unsupported_contract" else "compile_error"), "detail": str(exc)}
                                                    for item in declarations],
                    "error": str(exc), "condition_number": float("inf")}
        result = dict(compiled)
        matrix = np.asarray(result.get("matrix", np.zeros((0, 0))), float)
        soft_matrix = np.asarray(soft.get("matrix", np.zeros((0, matrix.shape[1]))), float)
        result.update({"status": ("soft_ready" if approximate and not exact else
                                   ("ok" if result.get("feasible", False) else "infeasible")),
                       "mode": "mixed" if exact and approximate else
                       ("approximate" if approximate else "exact"),
                       "requirements": requirements, "deferred_rules": deferred +
                       [{"name": item.rule["name"], "mode": "diagnostic",
                         "status": "diagnostic_only"} for item in diagnostic],
                       "condition_number": (float(np.linalg.cond(matrix))
                                             if matrix.size and np.linalg.matrix_rank(matrix) else 0.0)})
        if approximate:
            blocks = [compile_rules([item.rule]) for item in approximate]
            row_counts = [len(block.get("rhs", [])) for block in blocks]
            covariances = [transform_covariance(item, block) for item, block in zip(approximate, blocks)]
            result.update({"soft_matrix": soft_matrix, "soft_rhs": np.asarray(soft["rhs"], float),
                           "soft_rank": int(soft.get("rank", 0)),
                           "soft_feasible": bool(soft.get("feasible", False)),
                           "soft_labels": list(soft.get("labels", [])),
                           "soft_row_counts": row_counts,
                           "approximate_covariance": covariances,
                           "soft_row_scales": [block.get("row_scales", []) for block in blocks],
                           "soft_row_keys": [block.get("row_keys", []) for block in blocks],
                           "covariance_sources": [item.covariance_source for item in approximate],
                           "soft_row_policy": "preserve_compiler_rows_no_rank_compression",
                           "soft_row_count": len(soft_matrix),
                           "soft_redundant_row_count": len(soft_matrix)-int(soft.get("rank",0)),
                           "cross_declaration_covariance": "block_diagonal"})
            result["soft_residual_covariance_audits"] = []
            for block, covariance in zip(blocks, covariances):
                value = np.asarray(covariance, float) if covariance is not None else None
                if value is not None and value.ndim == 2:
                    _, _, _, audit = _prepare_covariance_block(
                        np.asarray(block["matrix"],float), np.asarray(block["rhs"],float), value)
                    result["soft_residual_covariance_audits"].append(audit)
                else:
                    result["soft_residual_covariance_audits"].append({"mode":"positive_scalar_variance"})
        if deferred or diagnostic:
            result["status"] = "ok_with_deferred" if result.get("feasible", False) else result["status"]
        applicability = [{**row, "mode": mode} for mode, block in
                         (("exact", compiled), ("approximate", soft))
                         for row in block.get("rule_applicability", [])]
        result["rule_applicability"] = applicability
        all_targets = ([eq["target_field"] for eq in equations]
                       if equations is not None else [target_field])
        result["applied_targets"] = sorted({field for row in applicability for field in row["applied_targets"]})
        result["not_applicable_targets"] = sorted(set(all_targets) - set(result["applied_targets"]))
        if applicability and not result["applied_targets"] and not deferred:
            result["status"] = "not_applicable"
        return result

    def prepare_for_search(self, spec: Any) -> list[dict[str, Any]]:
        """Normalize modes and verify independent covariance artifacts before search."""
        declarations, deferred = self._declarations(spec)
        if deferred:
            names = ", ".join(str(row.get("name")) for row in deferred)
            raise ContractInputError("UNSUPPORTED_CONTRACT", names)
        result = []
        for item in declarations:
            row = {**item.rule, "mode": item.mode}
            if item.requirements: row["requirements"] = list(item.requirements)
            if item.mode == "approximate":
                if item.covariance is None or not item.covariance_explicit:
                    raise ContractInputError("MISSING_COVARIANCE", item.rule["name"])
                source = item.covariance_source
                if not isinstance(source, Mapping):
                    raise ContractInputError("MISSING_COVARIANCE_SOURCE", item.rule["name"])
                required = {"path", "sha256", "independent_group_ids", "units", "coordinates", "kind", "value_key"}
                if required - set(source):
                    raise ContractInputError("INVALID_COVARIANCE_SOURCE", str(sorted(required-set(source))))
                if source["coordinates"] != "raw_symbolic_identity_coefficients_v1":
                    raise ContractInputError("UNSUPPORTED_COVARIANCE_COORDINATES", str(source["coordinates"]))
                if source["kind"] not in {"independent_measurement", "independent_simulation", "development_diagnostic"}:
                    raise ContractInputError("INVALID_COVARIANCE_SOURCE", "unknown calibration kind")
                if not source["units"] or not isinstance(source["units"], str):
                    raise ContractInputError("INVALID_COVARIANCE_SOURCE", "units must be declared")
                groups = source["independent_group_ids"]
                if not isinstance(groups, (list, tuple)) or not groups or len(set(map(str,groups))) != len(groups):
                    raise ContractInputError("INVALID_COVARIANCE_SOURCE", "independent calibration groups required")
                path = Path(source["path"])
                if not path.is_absolute() or not path.is_file():
                    raise ContractInputError("MISSING_COVARIANCE_SOURCE_FILE", str(path))
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != source["sha256"]:
                    raise ContractInputError("COVARIANCE_SOURCE_HASH_MISMATCH", str(path))
                covariance = np.asarray(item.covariance, float)
                try:
                    artifact = json.loads(path.read_text())
                    declared = np.asarray(artifact[source["value_key"]],float)
                except (ValueError, TypeError, KeyError) as exc:
                    raise ContractInputError("INVALID_COVARIANCE_SOURCE_VALUE", str(path)) from exc
                if covariance.shape != declared.shape or not np.array_equal(covariance,declared):
                    raise ContractInputError("COVARIANCE_SOURCE_VALUE_MISMATCH", str(path))
                if covariance.ndim == 0:
                    if not np.isfinite(covariance) or covariance <= 0:
                        raise ContractInputError("INVALID_COVARIANCE", "positive finite variance required")
                elif covariance.ndim == 2:
                    keys = item.covariance_row_keys
                    if (not isinstance(keys, (list, tuple)) or len(keys) != len(covariance)
                            or len(set(keys)) != len(keys) or covariance.shape != (len(keys),len(keys))):
                        raise ContractInputError("MISSING_COVARIANCE_MAPPING", "unique raw row keys required")
                    artifact_key = source.get("row_keys_key")
                    if not artifact_key or artifact.get(artifact_key) != list(keys):
                        raise ContractInputError("MISSING_COVARIANCE_MAPPING", "row mapping must match the hashed calibration artifact")
                    if not np.isfinite(covariance).all() or not np.allclose(covariance,covariance.T,rtol=1e-12,atol=0):
                        raise ContractInputError("INVALID_COVARIANCE", "finite symmetric covariance required")
                    try: np.linalg.cholesky(covariance)
                    except np.linalg.LinAlgError:
                        _validate_semidefinite_matrix(covariance)
                else:
                    raise ContractInputError("INVALID_COVARIANCE", "scalar variance or mapped covariance matrix required")
                row.update(covariance=item.covariance, covariance_source=dict(source))
                if item.covariance_row_keys is not None:
                    row["covariance_row_keys"] = list(item.covariance_row_keys)
            result.append(row)
        return result


def fit_soft_constrained_lstsq(matrix: Any, target: Any, compiled: Mapping[str, Any], *, return_diagnostics=False, return_solver_audit=False):
    """Fit approximate residuals while preserving every exact coefficient rule.

    ``approximate_covariance`` contains one positive scalar or symmetric
    positive-definite covariance block per approximate declaration.  Blocks
    follow ``soft_row_counts`` and the compiler's row order.  No uncertainty
    weight is inferred when nonempty approximate rows lack a covariance.
    The return value remains the fitted coefficient vector.
    """
    if not isinstance(compiled, Mapping):
        raise TypeError("compiled contract must be a mapping")
    if not bool(compiled.get("feasible", True)) or compiled.get("status") in {
            "infeasible", "invalid_or_infeasible", "unsupported_contract"}:
        raise ValueError("exact contract compilation is invalid or infeasible")
    if any(item.get("status") in {"unsupported_contract", "compile_error"}
           for item in compiled.get("deferred_rules", [])):
        raise ValueError("compiled contract contains an unsupported or failed declaration")
    matrix, target = np.asarray(matrix, float), np.asarray(target, float)
    if matrix.ndim != 2 or target.ndim != 1 or target.shape != (len(matrix),):
        raise ValueError("fit requires a matrix and matching target vector")
    width = matrix.shape[1]
    exact_matrix = np.asarray(compiled.get("matrix", np.zeros((0, width))), float)
    exact_rhs = np.asarray(compiled.get("rhs", np.zeros(0)), float)
    soft_matrix = np.asarray(compiled.get("soft_matrix", np.zeros((0, width))), float)
    soft_rhs = np.asarray(compiled.get("soft_rhs", np.zeros(0)), float)
    for name, rows, values in (("exact", exact_matrix, exact_rhs),
                               ("approximate", soft_matrix, soft_rhs)):
        if rows.ndim != 2 or rows.shape[1] != width or values.shape != (len(rows),):
            raise ValueError(f"{name} coefficient constraint shapes do not match the design matrix")
    if not all(np.isfinite(value).all() for value in
               (matrix, target, exact_matrix, exact_rhs, soft_matrix, soft_rhs)):
        raise ValueError("fit and constraint arrays must be finite")

    covariance_blocks = compiled.get("approximate_covariance", [])
    if not isinstance(covariance_blocks, (list, tuple)):
        raise TypeError("approximate covariance must list one block per declaration")
    row_counts = compiled.get("soft_row_counts", [len(soft_matrix)] if len(soft_matrix) else [])
    if not isinstance(row_counts, (list, tuple)) or any(
            isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer))
            or count < 0 for count in row_counts):
        raise ValueError("soft row counts must be nonnegative integers")
    if sum(row_counts) != len(soft_matrix) or len(covariance_blocks) != len(row_counts):
        raise ValueError("soft row counts and covariance blocks must match approximate rows")

    augmented_rows, augmented_values = [matrix], [target]
    offset = 0
    for count, covariance in zip(row_counts, covariance_blocks):
        rows = soft_matrix[offset:offset + count]
        values = soft_rhs[offset:offset + count]
        offset += count
        if covariance is None:
            if count:
                raise ValueError("nonempty approximate constraints require a declared covariance")
            continue
        covariance = np.asarray(covariance, float)
        if covariance.ndim == 0:
            if not np.isfinite(covariance) or float(covariance) <= 0:
                raise ValueError("approximate covariance must be finite and positive")
            if count:
                scale = np.sqrt(float(covariance))
                augmented_rows.append(rows / scale)
                augmented_values.append(values / scale)
            continue
        if covariance.shape != (count, count):
            raise ValueError("approximate covariance shape does not match its declaration rows")
        if not np.isfinite(covariance).all() or not np.allclose(
                covariance, covariance.T, rtol=1e-12, atol=0.0):
            raise ValueError("approximate covariance must be finite and symmetric")
        rows, values, chol, _ = _prepare_covariance_block(rows, values, covariance)
        if len(values):
            augmented_rows.append(np.linalg.solve(chol, rows))
            augmented_values.append(np.linalg.solve(chol, values))

    coefficients, rank, singular, solver_audit = _fit_with_separated_soft_space(
        matrix, target, exact_matrix, exact_rhs, soft_matrix,
        np.vstack(augmented_rows[1:]) if len(augmented_rows)>1 else np.zeros((0,width)),
        np.concatenate(augmented_values[1:]) if len(augmented_values)>1 else np.zeros(0),
        rank_exact_source=compiled.get("_rank_certificate_exact_matrix",exact_matrix),
        rank_soft_source=compiled.get("_rank_certificate_soft_matrix",soft_matrix))
    if return_solver_audit:
        return coefficients,rank,singular,solver_audit
    return (coefficients, rank, singular) if return_diagnostics else coefficients


def compile_contract(spec: Any, **kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper used by tests and experiment adapters."""
    return PhysicsContractCompiler().compile(spec, **kwargs)



class ContractInputError(ValueError):
    def __init__(self, status, detail):
        self.status = status
        super().__init__(f"{status}: {detail}")


def split_search_contract(spec):
    declarations, deferred = PhysicsContractCompiler()._declarations(spec)
    if deferred:
        raise ContractInputError("UNSUPPORTED_CONTRACT", str(deferred))
    return {mode: [item.rule for item in declarations if item.mode == mode]
            for mode in ("exact", "approximate", "diagnostic")}


def transform_covariance(declaration, block):
    """Map external raw-row covariance through the compiler's row scaling."""
    if declaration.covariance_source is None:
        return declaration.covariance  # Compatibility for the lower-level fitting API.
    if declaration.covariance_source.get("coordinates") != "raw_symbolic_identity_coefficients_v1":
        raise ContractInputError("UNSUPPORTED_COVARIANCE_COORDINATES", "raw row convention required")
    scales = np.asarray(block.get("row_scales", []),float)
    keys = block.get("row_keys", [])
    if len(scales) != len(block["rhs"]) or len(keys) != len(scales) or np.any(scales <= 0):
        raise ContractInputError("MISSING_COVARIANCE_MAPPING", "compiler row metadata incomplete")
    covariance = np.asarray(declaration.covariance,float)
    if covariance.ndim == 0:
        return np.diag(np.full(len(scales),float(covariance))/scales**2)
    source_keys = declaration.covariance_row_keys
    if source_keys is None or len(set(source_keys)) != len(source_keys):
        raise ContractInputError("MISSING_COVARIANCE_MAPPING", "raw row keys required")
    lookup = {key:index for index,key in enumerate(source_keys)}
    if any(key not in lookup for key in keys) or len(set(keys)) != len(keys):
        raise ContractInputError("MISSING_COVARIANCE_MAPPING", "candidate has unmapped or ambiguous raw identity rows")
    indices = [lookup[key] for key in keys]
    raw = covariance[np.ix_(indices,indices)]
    return raw/scales[:,None]/scales[None,:]


def validate_calibration_groups(spec, blocks):
    declarations, _ = PhysicsContractCompiler()._declarations(spec)
    observed = {str(getattr(block,"independent_group_id","undeclared")) for block in blocks}
    for item in declarations:
        if item.mode != "approximate": continue
        source = item.covariance_source
        if not source:
            raise ContractInputError("MISSING_COVARIANCE_SOURCE", item.rule["name"])
        if observed & set(map(str,source["independent_group_ids"])):
            raise ContractInputError("CALIBRATION_GROUP_LEAKAGE", item.rule["name"])


def fit_compiled_contract(matrix, target, compiled, scales=None, *, return_solver_audit=False):
    """Fit on normalized data columns while preserving raw coefficient rules."""
    value = dict(compiled)
    value["_rank_certificate_exact_matrix"] = compiled.get("matrix",np.zeros((0,np.asarray(matrix).shape[1])))
    value["_rank_certificate_soft_matrix"] = compiled.get("soft_matrix",np.zeros((0,np.asarray(matrix).shape[1])))
    if scales is not None:
        scales = np.asarray(scales,float)
        if scales.shape != (np.asarray(matrix).shape[1],) or np.any(scales <= 0) or not np.isfinite(scales).all():
            raise ValueError("positive finite coefficient column scales required")
        for key in ("matrix", "soft_matrix"):
            if key in value: value[key] = np.asarray(value[key],float)/scales
    return fit_soft_constrained_lstsq(matrix,target,value,return_diagnostics=True,
                                     return_solver_audit=return_solver_audit)


def assess_search_contract(terms=None, spec=None, *, target_field="u", target_time_order=1, equations=None):
    """Only exact rules determine admissibility; all declared modes retain residuals."""
    from .physics import assess_candidate, assess_equation_system
    groups = split_search_contract(spec)
    def assess(rules):
        if equations is not None: return assess_equation_system(equations,rules)
        return assess_candidate(terms or [],rules,target_field=target_field,target_time_order=target_time_order)
    result = assess(groups["exact"])
    result["physics_contract_modes"] = {}
    for mode in ("approximate","diagnostic"):
        result["physics_contract_modes"][mode] = assess(groups[mode])
    return result


def serializable_compilation(compiled):
    return {key: (value.tolist() if isinstance(value,np.ndarray) else
                  [v.tolist() if isinstance(v,np.ndarray) else v for v in value] if isinstance(value,list) else value)
            for key,value in compiled.items()}



def _validate_semidefinite_matrix(covariance):
    """Numerical PSD check; it never creates exact coefficient constraints."""
    covariance = np.asarray(covariance,float)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    scale = float(np.max(np.abs(eigenvalues),initial=0.))
    tolerance = 64*np.finfo(float).eps*max(len(covariance),1)*scale
    if len(eigenvalues) and eigenvalues[0] < -tolerance:
        raise ContractInputError("INVALID_COVARIANCE", "covariance is indefinite")
    return eigenvalues,eigenvectors,tolerance


@lru_cache(maxsize=2048)
def _exact_residual_coordinates(row_tuples, rhs_tuple):
    """Certify exact declared-row relations independently of covariance estimates.

    Float64 entries are represented as their exact binary rationals. Thus an
    almost redundant direction remains a direction; no numerical singular-value
    cutoff decides the algebraic rank. Lost symbolic identities remain unresolved.
    """
    import sympy as sp
    rows=np.asarray(row_tuples,float)
    rhs=np.asarray(rhs_tuple,float)
    count=len(rhs)
    augmented=np.column_stack((rows,-rhs))
    exact=sp.Matrix([[sp.Rational(float(value)) for value in row] for row in augmented])
    _,pivots=exact.rref()
    rank=len(pivots)
    left_null=exact.T.nullspace()
    certificate={'domain':'exact_binary_rational_values_of_declared_float64_rows',
        'augmented_rank':rank,'original_row_count':count,'pivot_columns':list(pivots),
        'left_nullspace_exact':[[str(value) for value in vector] for vector in left_null],
        'all_left_null_relations_verified':all(vector.T*exact==sp.zeros(1,exact.cols) for vector in left_null)}
    if rank==0:
        return np.zeros((count,0)),certificate
    if rank==count:
        return np.eye(count),certificate
    basis=augmented[:,list(pivots)]
    u,singular,_=np.linalg.svd(basis,full_matrices=False)
    if singular[-1] <= 64*np.finfo(float).eps*max(basis.shape)*singular[0]:
        raise ContractInputError('ALGEBRAIC_SUBSPACE_NUMERICALLY_UNRESOLVED',
            'exact residual-space rank exceeds the numerically resolved basis rank')
    q=u[:,:rank]
    for column in range(rank):
        pivot=np.argmax(np.abs(q[:,column]))
        if q[pivot,column]<0:q[:,column]*=-1
    return q,certificate


def _prepare_covariance_block(rows, values, covariance):
    """Keep SPD whitening unchanged; reduce a compatible algebraically redundant PSD.

    For the supported PSD case the covariance range equals the exact augmented
    residual range. Restricted whitening then equals the original generalized
    squared loss. A finite calibration null direction is never made a hard rule.
    """
    rows,values,covariance=np.asarray(rows,float),np.asarray(values,float),np.asarray(covariance,float)
    if rows.ndim!=2 or values.shape!=(len(rows),) or covariance.shape!=(len(rows),len(rows)):
        raise ValueError('covariance and residual block shapes must agree')
    if not all(np.isfinite(value).all() for value in (rows,values,covariance)):
        raise ValueError('covariance and residual rows must be finite')
    if not np.allclose(covariance,covariance.T,rtol=1e-12,atol=0.):
        raise ValueError('covariance must be symmetric')
    try:
        chol=np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        chol=None
    if chol is not None:
        # A Cholesky routine can report success for an exactly singular repeated
        # row (for example [[2,2],[2,2]]) through positive roundoff at its pivot.
        # Exact covariance rank resolves only that case. Every actually SPD
        # declared matrix retains the original Cholesky factor and whitening.
        eigenvalues=np.linalg.eigvalsh(covariance)
        near_tolerance=64*np.finfo(float).eps*max(len(covariance),1)*float(np.max(np.abs(eigenvalues),initial=0.))
        exactly_singular=(len(eigenvalues)>0 and eigenvalues[0]<=near_tolerance
            and _exact_matrix_rank(tuple(map(tuple,covariance)))<len(covariance))
        if not exactly_singular:
            return rows,values,chol,{'mode':'spd_cholesky_unchanged','original_row_count':len(rows)}
    eigenvalues,eigenvectors,tolerance=_validate_semidefinite_matrix(covariance)
    q,certificate=_exact_residual_coordinates(tuple(map(tuple,rows)),tuple(values))
    rank=q.shape[1]
    positive=eigenvalues>tolerance
    covariance_rank=int(positive.sum())
    support=eigenvectors[:,positive]
    missing=float(np.linalg.norm(q-support@(support.T@q))) if rank else 0.
    geometry_tolerance=1e-9
    if missing>geometry_tolerance or covariance_rank<rank:
        raise ContractInputError('COVARIANCE_INSUFFICIENT_ON_REACHABLE_SUBSPACE',
            f'covariance rank {covariance_rank}, certified residual rank {rank}, uncovered norm {missing}')
    if covariance_rank!=rank:
        raise ContractInputError('UNSUPPORTED_PSD_COVARIANCE_SUPPORT',
            'covariance has additional directions outside the certified residual space')
    projector=q@q.T
    outside=float(np.linalg.norm(covariance-projector@covariance@projector))
    reference=max(float(np.linalg.norm(covariance)),np.finfo(float).tiny)
    if outside/reference>geometry_tolerance:
        raise ContractInputError('UNSUPPORTED_PSD_COVARIANCE_SUPPORT',
            'covariance support differs from the certified residual space')
    reduced_matrix=q.T@rows
    reduced_rhs=q.T@values
    reduced_covariance=q.T@covariance@q
    if rank:
        reduced_eigenvalues=np.linalg.eigvalsh(reduced_covariance)
        if reduced_eigenvalues[0]<=tolerance:
            raise ContractInputError('COVARIANCE_INSUFFICIENT_ON_REACHABLE_SUBSPACE',
                'covariance remains degenerate on a certified residual direction')
        try:chol=np.linalg.cholesky(reduced_covariance)
        except np.linalg.LinAlgError as exc:
            raise ContractInputError('COVARIANCE_INSUFFICIENT_ON_REACHABLE_SUBSPACE',
                'covariance cannot be whitened on the residual subspace') from exc
    else:
        chol=np.zeros((0,0))
    audit={'mode':'certified_redundant_psd','original_row_count':len(rows),'reduced_row_count':rank,
        'algebraic_certificate':certificate,'orthonormal_coordinates':q.tolist(),
        'original_matrix':rows.tolist(),'original_rhs':values.tolist(),'original_covariance':covariance.tolist(),
        'reduced_matrix':reduced_matrix.tolist(),'reduced_rhs':reduced_rhs.tolist(),
        'reduced_covariance':reduced_covariance.tolist(),'covariance_rank':covariance_rank,
        'covariance_eigenvalues':eigenvalues.tolist(),'covariance_rank_tolerance':tolerance,
        'uncovered_reachable_norm':missing,'covariance_outside_residual_space_relative_norm':outside/reference,
        'support_geometry_tolerance':geometry_tolerance,'loss':'original_generalized_squared_loss',
        'hard_constraints_added':0}
    return reduced_matrix,reduced_rhs,chol,audit


@lru_cache(maxsize=2048)
def _exact_matrix_rank(row_tuples):
    import sympy as sp
    return int(sp.Matrix([[sp.Rational(float(value)) for value in row] for row in row_tuples]).rank())



def _fit_with_separated_soft_space(matrix,target,exact,rhs,soft_unweighted,soft_whitened,soft_target,
                                  *,rank_exact_source,rank_soft_source):
    """Variable projection for the unchanged finite-covariance objective.

    Data-only directions are solved at their own scale. No variance floor or
    additional equality is introduced. Algebraic ranks do not depend on weights.
    """
    from .physics import fit_constrained_lstsq,_constraint_residual,PHYSICS_TOLERANCE
    width=matrix.shape[1]
    def ordinary(data,values):
        c,rank,singular=fit_constrained_lstsq(data,values,exact,rhs)
        condition=float(singular[0]/singular[-1]) if len(singular) and singular[-1]>0 else None
        return c,rank,singular,{'solver':'original_affine_augmented_lstsq',
            'numerical_identifiability_condition':condition,'variance_floor_added':False,'hard_constraints_added':0}
    if not len(soft_whitened):return ordinary(matrix,target)
    if len(exact):
        row_scale=np.maximum(np.max(np.abs(exact),axis=1),np.abs(rhs));row_scale[row_scale==0]=1.
        normalized=exact/row_scale[:,None];values=rhs/row_scale
        particular,_,strict_rank,_=np.linalg.lstsq(normalized,values,rcond=1e-10)
        if _constraint_residual(normalized,particular,values)>PHYSICS_TOLERANCE:
            raise ValueError('infeasible physical coefficient constraints')
        null=np.linalg.svd(normalized,full_matrices=True)[2][strict_rank:].T
    else:
        particular=np.zeros(width);strict_rank=0;null=np.eye(width)
    free_width=null.shape[1]
    if not free_width:return ordinary(np.vstack((matrix,soft_whitened)),np.r_[target,soft_target])
    source_exact=np.asarray(rank_exact_source,float);source_soft=np.asarray(rank_soft_source,float)
    exact_rank=_exact_matrix_rank(tuple(map(tuple,source_exact)))
    stacked_rank=_exact_matrix_rank(tuple(map(tuple,np.vstack((source_exact,source_soft)))))
    soft_rank=stacked_rank-exact_rank
    if exact_rank!=strict_rank or soft_rank<0 or soft_rank>free_width:
        raise ContractInputError('AFFINE_SOFT_SUBSPACE_NUMERICALLY_UNRESOLVED',
            'declared row rank differs from the numerical strict feasible space')
    if soft_rank==0:
        c,rank,singular,audit=ordinary(matrix,target)
        audit.update(solver='data_fit_with_constant_soft_residual',soft_rank_in_exact_space=0)
        return c,rank,singular,audit
    if soft_rank==free_width:return ordinary(np.vstack((matrix,soft_whitened)),np.r_[target,soft_target])
    soft_free=soft_unweighted@null
    _,unweighted_singular,vh=np.linalg.svd(soft_free,full_matrices=True)
    if len(unweighted_singular)<soft_rank or unweighted_singular[soft_rank-1]<=64*np.finfo(float).eps*max(soft_free.shape)*unweighted_singular[0]:
        raise ContractInputError('AFFINE_SOFT_SUBSPACE_NUMERICALLY_UNRESOLVED',
            'certified soft row-space rank is not resolved before whitening')
    affected=vh[:soft_rank].T;unaffected=vh[soft_rank:].T
    data_free=matrix@null
    observed_free=data_free@unaffected;observed_affected=data_free@affected
    data_rhs=target-matrix@particular
    u0,s0,vh0=np.linalg.svd(observed_free,full_matrices=False)
    keep=s0>1e-10*(s0[0] if len(s0) else 0.);data_only_rank=int(keep.sum())
    basis=u0[:,keep]
    projected_matrix=observed_affected-basis@(basis.T@observed_affected)
    projected_rhs=data_rhs-basis@(basis.T@data_rhs)
    stiff_matrix=soft_whitened@null@affected;stiff_rhs=soft_target-soft_whitened@particular
    reduced=np.vstack((projected_matrix,stiff_matrix));values=np.r_[projected_rhs,stiff_rhs]
    z_affected,_,affected_rank,affected_singular=np.linalg.lstsq(reduced,values,rcond=1e-10)
    if affected_rank<soft_rank:
        raise ContractInputError('SOFT_WEIGHTED_SUBSPACE_NUMERICALLY_UNRESOLVED',
            'finite-covariance affected directions exceed the resolved reduced-system rank')
    remaining=data_rhs-observed_affected@z_affected
    z_free=vh0[keep].T@((u0[:,keep].T@remaining)/s0[keep])
    coefficient=particular+null@(affected@z_affected+unaffected@z_free)
    if _constraint_residual(exact,coefficient,rhs)>PHYSICS_TOLERANCE:
        raise ValueError('physical coefficient constraint lost numerical accuracy')
    singular=np.sort(np.r_[affected_singular,s0[keep]])[::-1]
    affected_condition=float(affected_singular[0]/affected_singular[-1]) if len(affected_singular) else None
    data_condition=float(s0[keep][0]/s0[keep][-1]) if data_only_rank else None
    conditions=[value for value in (affected_condition,data_condition) if value is not None]
    audit={'solver':'exact_space_soft_rowspace_variable_projection','strict_rank':int(strict_rank),
        'soft_rank_in_exact_space':int(soft_rank),'data_only_free_dimensions':int(unaffected.shape[1]),
        'data_only_fit_rank':data_only_rank,'affected_fit_rank':int(affected_rank),
        'affected_singular_values':affected_singular.tolist(),'data_only_singular_values':s0.tolist(),
        'unweighted_soft_singular_values':unweighted_singular.tolist(),
        'affected_condition':affected_condition,'data_only_condition':data_condition,
        'numerical_identifiability_condition':max(conditions) if conditions else None,
        'singular_value_coordinates':'separate_soft_affected_and_data_only_blocks',
        'between_block_scale_ratio':float(singular[0]/singular[-1]) if len(singular) and singular[-1]>0 else None,
        'objective_data_loss':float(np.linalg.norm(matrix@coefficient-target)**2),
        'objective_soft_loss':float(np.linalg.norm(soft_whitened@coefficient-soft_target)**2),
        'variance_floor_added':False,'hard_constraints_added':0}
    return coefficient,int(strict_rank+affected_rank+data_only_rank),singular,audit
