"""Exact nice-treewidth DP patch-set optimizer with genuine independent verification.

Solves the budgeted conflict-free patch selection problem with pairwise synergies:
  maximize   sum_{i in S} gain_i + sum_{(i,j) in synergies, i,j in S} bonus_{ij}
  subject to (i, j) not both in S  for all (i, j) in conflicts
             sum_{i in S} cost_i <= max_cost  (when specified)
             sum_{i in S} risk_i <= max_risk  (when specified)

Verification (`verify_optimality_certificate`) NEVER self-attests from the DP's
own bound:
  1. If `scipy.optimize.milp` (HiGHS) is installed, builds and solves an
     independent MILP formulation with `mip_rel_gap = 0.0`, `mip_abs_gap = 0.0`,
     requires `status == 0` and `mip_gap <= tol`, and returns:
       `"verification_method": "independent_milp_highs"`
  2. If `z3-solver` is installed, solves an independent `z3.Optimize()` SMT
     model and returns `"verification_method": "independent_smt_z3"` (or
     cross-checks both via `--verifier both`).
  3. Otherwise, if `len(patches) <= exact_enum_limit` (default 20), runs an
     independent exact enumerator and returns:
       `"verification_method": "independent_exact_enum"`
  4. Otherwise, checks primal feasibility only and explicitly returns:
       `"verification_method": "primal_feasible_only"`, `"verified_optimal": False`
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import warnings

from perfgate import __version__

SCHEMA_VERSION = "1.0"

try:
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    _HAS_SCIPY_MILP = True
except Exception:
    np = None  # type: ignore[assignment]
    Bounds = None  # type: ignore[assignment]
    LinearConstraint = None  # type: ignore[assignment]
    milp = None  # type: ignore[assignment]
    _HAS_SCIPY_MILP = False

try:
    import z3  # type: ignore[import-untyped]

    _HAS_Z3 = True
except Exception:
    z3 = None
    _HAS_Z3 = False


@dataclass(frozen=True)
class Patch:
    id: str
    gain: float
    cost: int = 1
    risk: int = 0


@dataclass(frozen=True)
class Synergy:
    a: str
    b: str
    bonus: float


@dataclass(frozen=True)
class PatchProblem:
    patches: tuple[Patch, ...]
    conflicts: tuple[tuple[str, str], ...] = ()
    synergies: tuple[Synergy, ...] = ()
    max_cost: int | None = None
    max_risk: int | None = None


@dataclass
class NiceNode:
    kind: str  # "leaf" | "introduce" | "forget" | "join"
    bag: frozenset[int]
    vertex: int | None = None
    left: NiceNode | None = None
    right: NiceNode | None = None


def validate_problem(problem: PatchProblem) -> None:
    """Validate problem inputs up front, rejecting duplicate IDs, NaN/Inf, or negative costs/risks."""
    seen: set[str] = set()
    for p in problem.patches:
        if p.id in seen:
            raise ValueError(f"Duplicate patch id: `{p.id}`")
        seen.add(p.id)
        if not math.isfinite(p.gain):
            raise ValueError(f"Non-finite gain for patch `{p.id}`: {p.gain}")
        if p.cost < 0:
            raise ValueError(f"Negative cost for patch `{p.id}`: {p.cost}")
        if p.risk < 0:
            raise ValueError(f"Negative risk for patch `{p.id}`: {p.risk}")
    for syn in problem.synergies:
        if not math.isfinite(syn.bonus):
            raise ValueError(f"Non-finite synergy bonus for ({syn.a}, {syn.b}): {syn.bonus}")


def _effective_problem_terms(
    problem: PatchProblem,
) -> tuple[list[float], set[int], set[tuple[int, int]], dict[tuple[int, int], float]]:
    """Fold self-conflicts `(a, a)` into forbidden vertices and self-synergies `(a, a)` into `gain_a`."""
    patches = problem.patches
    id_to_idx = {p.id: i for i, p in enumerate(patches)}
    eff_gains = [float(p.gain) for p in patches]
    forbidden: set[int] = set()
    conflict_pairs: set[tuple[int, int]] = set()
    synergy_map: dict[tuple[int, int], float] = {}

    for a, b in problem.conflicts:
        if a in id_to_idx and b in id_to_idx:
            u, v = id_to_idx[a], id_to_idx[b]
            if u == v:
                forbidden.add(u)
            else:
                conflict_pairs.add((min(u, v), max(u, v)))

    for syn in problem.synergies:
        if syn.a in id_to_idx and syn.b in id_to_idx:
            u, v = id_to_idx[syn.a], id_to_idx[syn.b]
            if u == v:
                eff_gains[u] += float(syn.bonus)
            else:
                key = (min(u, v), max(u, v))
                synergy_map[key] = synergy_map.get(key, 0.0) + float(syn.bonus)

    return eff_gains, forbidden, conflict_pairs, synergy_map


def evaluate_selection(problem: PatchProblem, selected_ids: set[str]) -> dict[str, Any]:
    """Independently verify primal feasibility and exact objective of a patch selection."""
    validate_problem(problem)
    by_id = {p.id: p for p in problem.patches}
    unknown = sorted(selected_ids - set(by_id.keys()))
    if unknown:
        return {
            "feasible": False,
            "reasons": [f"unknown patch ids: {unknown}"],
            "objective": float("-inf"),
            "total_cost": 0,
            "total_risk": 0,
        }

    # Includes self-conflicts `(a, a)` since `a in selected_ids and a in selected_ids`
    violated_conflicts = [
        (a, b) for a, b in problem.conflicts if a in selected_ids and b in selected_ids
    ]
    total_cost = sum(by_id[pid].cost for pid in selected_ids)
    total_risk = sum(by_id[pid].risk for pid in selected_ids)

    feasible = True
    reasons: list[str] = []
    if violated_conflicts:
        feasible = False
        reasons.append(f"conflict violation: {violated_conflicts}")
    if problem.max_cost is not None and total_cost > problem.max_cost:
        feasible = False
        reasons.append(f"cost {total_cost} exceeds max_cost {problem.max_cost}")
    if problem.max_risk is not None and total_risk > problem.max_risk:
        feasible = False
        reasons.append(f"risk {total_risk} exceeds max_risk {problem.max_risk}")

    base_gain = sum(by_id[pid].gain for pid in selected_ids)
    # Includes self-synergies `(a, a)` since `a in selected_ids and a in selected_ids`
    synergy_bonus = sum(
        s.bonus for s in problem.synergies if s.a in selected_ids and s.b in selected_ids
    )
    objective = base_gain + synergy_bonus

    return {
        "feasible": feasible,
        "reasons": reasons,
        "objective": round(objective, 9),
        "total_cost": total_cost,
        "total_risk": total_risk,
    }


def _build_interaction_graph(n: int, edges: list[tuple[int, int]]) -> list[set[int]]:
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    return adj


def _build_nice_tree_decomposition(vertices: list[int], adj: dict[int, set[int]]) -> tuple[NiceNode, int]:
    """Build a nice tree decomposition via min-degree elimination ordering."""
    if not vertices:
        return NiceNode(kind="leaf", bag=frozenset()), 0

    remaining = set(vertices)
    work_adj: dict[int, set[int]] = {v: set(adj[v] & remaining) for v in vertices}
    bag_by_elim: list[tuple[int, frozenset[int]]] = []

    while remaining:
        v = min(remaining, key=lambda x: (len(work_adj[x]), x))
        nbrs = set(work_adj[v])
        bag_by_elim.append((v, frozenset(nbrs | {v})))
        nbr_list = list(nbrs)
        for i in range(len(nbr_list)):
            for j in range(i + 1, len(nbr_list)):
                a, b = nbr_list[i], nbr_list[j]
                work_adj[a].add(b)
                work_adj[b].add(a)
        for u in nbrs:
            work_adj[u].discard(v)
        remaining.remove(v)

    bags = [b for _, b in bag_by_elim]
    treewidth = max((len(b) - 1 for b in bags), default=0)

    children: list[list[int]] = [[] for _ in range(len(bags))]
    roots: list[int] = []
    for i, (v, bag) in enumerate(bag_by_elim):
        rest = bag - {v}
        found_parent = None
        for j in range(i + 1, len(bags)):
            if rest.issubset(bags[j]):
                found_parent = j
                break
        if found_parent is not None:
            children[found_parent].append(i)
        else:
            roots.append(i)

    def make_chain(node: NiceNode, target_bag: frozenset[int]) -> NiceNode:
        cur = node
        for v in sorted(cur.bag - target_bag):
            cur = NiceNode(kind="forget", bag=cur.bag - {v}, vertex=v, left=cur)
        for v in sorted(target_bag - cur.bag):
            cur = NiceNode(kind="introduce", bag=cur.bag | {v}, vertex=v, left=cur)
        return cur

    def build_subtree(idx: int) -> NiceNode:
        bag = bags[idx]
        ch_list = children[idx]
        if not ch_list:
            cur = NiceNode(kind="leaf", bag=frozenset())
            return make_chain(cur, bag)
        built_children = [make_chain(build_subtree(c), bag) for c in ch_list]
        cur = built_children[0]
        for nxt in built_children[1:]:
            cur = NiceNode(kind="join", bag=bag, left=cur, right=nxt)
        return cur

    if len(roots) == 1:
        root_node = build_subtree(roots[0])
    else:
        built_roots = [make_chain(build_subtree(r), frozenset()) for r in roots]
        root_node = built_roots[0]
        for nxt in built_roots[1:]:
            root_node = NiceNode(kind="join", bag=frozenset(), left=root_node, right=nxt)

    root_node = make_chain(root_node, frozenset())
    return root_node, treewidth


def _prune_pareto(
    entries: dict[tuple[int, int], tuple[float, frozenset[int]]],
    use_cost: bool,
    use_risk: bool,
) -> dict[tuple[int, int], tuple[float, frozenset[int]]]:
    """Prune dominated (cost, risk) -> (gain, chosen) states for a fixed bag assignment."""
    if len(entries) <= 1:
        return entries
    ordered = sorted(entries.items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[1][0]))
    kept: dict[tuple[int, int], tuple[float, frozenset[int]]] = {}
    if not use_cost and not use_risk:
        best_k, best_v = max(ordered, key=lambda kv: kv[1][0])
        return {best_k: best_v}
    if use_cost and not use_risk:
        best_gain = float("-inf")
        for k, v in ordered:
            if v[0] > best_gain + 1e-12:
                kept[k] = v
                best_gain = v[0]
        return kept
    if use_risk and not use_cost:
        best_gain = float("-inf")
        for k, v in ordered:
            if v[0] > best_gain + 1e-12:
                kept[k] = v
                best_gain = v[0]
        return kept
    kept_list: list[tuple[int, int, float]] = []
    for (c, r), (g, sel) in ordered:
        dominated = False
        for kc, kr, kg in kept_list:
            if kc <= c and kr <= r and kg >= g - 1e-12:
                dominated = True
                break
        if not dominated:
            kept[(c, r)] = (g, sel)
            kept_list.append((c, r, g))
    return kept


def solve_patch_dp(problem: PatchProblem) -> dict[str, Any]:
    """Solve patch selection exactly via nice treewidth DP."""
    validate_problem(problem)
    patches = problem.patches
    n = len(patches)

    if n == 0:
        primal = evaluate_selection(problem, set())
        return {
            "schema_version": SCHEMA_VERSION,
            "tool": "perfgate-select-patches",
            "version": __version__,
            "solver": "nice_treewidth_dp",
            "treewidth": 0,
            "selected_patches": [],
            "dp_objective": round(primal["objective"], 9) if primal["feasible"] else None,
            "total_cost": primal["total_cost"],
            "total_risk": primal["total_risk"],
            "primal_feasible": primal["feasible"],
        }

    eff_gains, forbidden, conflict_pairs, synergy_map = _effective_problem_terms(problem)
    edges = list(conflict_pairs) + list(synergy_map.keys())
    adj_list = _build_interaction_graph(n, edges)
    adj_dict = {i: adj_list[i] for i in range(n)}
    root, treewidth = _build_nice_tree_decomposition(list(range(n)), adj_dict)

    use_cost = problem.max_cost is not None
    use_risk = problem.max_risk is not None
    max_c = problem.max_cost if problem.max_cost is not None else 0
    max_r = problem.max_risk if problem.max_risk is not None else 0

    def eval_node(node: NiceNode) -> dict[frozenset[int], dict[tuple[int, int], tuple[float, frozenset[int]]]]:
        if node.kind == "leaf":
            if (use_cost and max_c < 0) or (use_risk and max_r < 0):
                return {}
            return {frozenset(): {(0, 0): (0.0, frozenset())}}

        if node.kind == "introduce":
            assert node.left is not None and node.vertex is not None
            child_dp = eval_node(node.left)
            v = node.vertex
            pv = patches[v]
            out: dict[frozenset[int], dict[tuple[int, int], tuple[float, frozenset[int]]]] = {}

            for subset, states in child_dp.items():
                out[subset] = dict(states)
                if v in forbidden:
                    continue
                conflict = any((min(u, v), max(u, v)) in conflict_pairs for u in subset)
                if not conflict:
                    syn_add = sum(
                        synergy_map.get((min(u, v), max(u, v)), 0.0) for u in subset
                    )
                    new_sub = subset | {v}
                    new_states: dict[tuple[int, int], tuple[float, frozenset[int]]] = {}
                    dc = pv.cost if use_cost else 0
                    dr = pv.risk if use_risk else 0
                    for (c, r), (g, chosen) in states.items():
                        nc = c + dc
                        nr = r + dr
                        if use_cost and nc > max_c:
                            continue
                        if use_risk and nr > max_r:
                            continue
                        ng = g + eff_gains[v] + syn_add
                        prev = new_states.get((nc, nr))
                        if prev is None or ng > prev[0]:
                            new_states[(nc, nr)] = (ng, chosen | {v})
                    if new_states:
                        out[new_sub] = _prune_pareto(new_states, use_cost, use_risk)
            return out

        if node.kind == "forget":
            assert node.left is not None and node.vertex is not None
            child_dp = eval_node(node.left)
            v = node.vertex
            out = {}
            for subset, states in child_dp.items():
                proj = subset - {v}
                bucket = out.setdefault(proj, {})
                for cr, val in states.items():
                    prev = bucket.get(cr)
                    if prev is None or val[0] > prev[0]:
                        bucket[cr] = val
            for proj in list(out.keys()):
                out[proj] = _prune_pareto(out[proj], use_cost, use_risk)
            return out

        if node.kind == "join":
            assert node.left is not None and node.right is not None
            left_dp = eval_node(node.left)
            right_dp = eval_node(node.right)
            out = {}
            for subset in set(left_dp.keys()) & set(right_dp.keys()):
                bag_gain = sum(eff_gains[u] for u in subset)
                sub_list = sorted(subset)
                for i in range(len(sub_list)):
                    for j in range(i + 1, len(sub_list)):
                        bag_gain += synergy_map.get((sub_list[i], sub_list[j]), 0.0)
                bag_c = sum(patches[u].cost for u in subset) if use_cost else 0
                bag_r = sum(patches[u].risk for u in subset) if use_risk else 0

                merged: dict[tuple[int, int], tuple[float, frozenset[int]]] = {}
                for (c1, r1), (g1, sel1) in left_dp[subset].items():
                    for (c2, r2), (g2, sel2) in right_dp[subset].items():
                        nc = c1 + c2 - bag_c
                        nr = r1 + r2 - bag_r
                        if use_cost and nc > max_c:
                            continue
                        if use_risk and nr > max_r:
                            continue
                        ng = g1 + g2 - bag_gain
                        prev = merged.get((nc, nr))
                        if prev is None or ng > prev[0]:
                            merged[(nc, nr)] = (ng, sel1 | sel2)
                if merged:
                    out[subset] = _prune_pareto(merged, use_cost, use_risk)
            return out

        raise ValueError(f"Unknown NiceNode kind: {node.kind}")

    final_table = eval_node(root)
    best_gain = float("-inf")
    best_chosen: frozenset[int] = frozenset()
    found_feasible = False
    for states in final_table.values():
        for _, (g, sel) in states.items():
            if (not found_feasible) or g > best_gain + 1e-12 or (
                abs(g - best_gain) <= 1e-12 and len(sel) < len(best_chosen)
            ):
                best_gain = g
                best_chosen = sel
                found_feasible = True

    selected_ids = sorted(patches[i].id for i in best_chosen) if found_feasible else []
    primal = evaluate_selection(problem, set(selected_ids))

    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "perfgate-select-patches",
        "version": __version__,
        "solver": "nice_treewidth_dp",
        "treewidth": treewidth,
        "selected_patches": selected_ids,
        "dp_objective": round(primal["objective"], 9) if primal["feasible"] else None,
        "total_cost": primal["total_cost"],
        "total_risk": primal["total_risk"],
        "primal_feasible": primal["feasible"],
    }


def _verify_via_highs_milp(problem: PatchProblem, *, tol: float = 1e-6) -> dict[str, Any]:
    """Independent MILP formulation solved by SciPy HiGHS with zero MIP gap tolerance."""
    validate_problem(problem)
    patches = problem.patches
    n = len(patches)
    if n == 0:
        ev = evaluate_selection(problem, set())
        return {
            "success": True,
            "feasible": ev["feasible"],
            "status": 0,
            "mip_gap": 0.0,
            "highs_objective": ev["objective"] if ev["feasible"] else None,
            "highs_selected_patches": [],
        }

    eff_gains, forbidden, conflict_pairs, synergy_map = _effective_problem_terms(problem)
    syn_pairs = [(u, v, bonus) for (u, v), bonus in sorted(synergy_map.items())]

    m_syn = len(syn_pairs)
    num_vars = n + m_syn

    c = np.zeros(num_vars, dtype=float)
    for i in range(n):
        c[i] = -eff_gains[i]
    for k, (_, _, bonus) in enumerate(syn_pairs):
        c[n + k] = -float(bonus)

    integrality = np.ones(num_vars, dtype=int)
    ub = np.ones(num_vars, dtype=float)
    for f_idx in forbidden:
        ub[f_idx] = 0.0
    bounds = Bounds(lb=np.zeros(num_vars), ub=ub)

    rows: list[list[float]] = []
    lbs: list[float] = []
    ubs: list[float] = []

    for u, v in sorted(conflict_pairs):
        row = [0.0] * num_vars
        row[u] = 1.0
        row[v] = 1.0
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(1.0)

    if problem.max_cost is not None:
        row = [0.0] * num_vars
        for i, p in enumerate(patches):
            row[i] = float(p.cost)
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(float(problem.max_cost))

    if problem.max_risk is not None:
        row = [0.0] * num_vars
        for i, p in enumerate(patches):
            row[i] = float(p.risk)
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(float(problem.max_risk))

    for k, (u, v, _) in enumerate(syn_pairs):
        y_idx = n + k
        r1 = [0.0] * num_vars
        r1[y_idx] = 1.0
        r1[u] = -1.0
        rows.append(r1)
        lbs.append(-np.inf)
        ubs.append(0.0)

        r2 = [0.0] * num_vars
        r2[y_idx] = 1.0
        r2[v] = -1.0
        rows.append(r2)
        lbs.append(-np.inf)
        ubs.append(0.0)

        r3 = [0.0] * num_vars
        r3[u] = 1.0
        r3[v] = 1.0
        r3[y_idx] = -1.0
        rows.append(r3)
        lbs.append(-np.inf)
        ubs.append(1.0)

    constraints = LinearConstraint(np.array(rows, dtype=float), lbs, ubs) if rows else None
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Unrecognized options detected:.*mip_abs_gap",
            category=RuntimeWarning,
        )
        res = milp(
            c=c,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={"mip_rel_gap": 0.0, "mip_abs_gap": 0.0},
        )
    mip_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)
    if res.status != 0 or not res.success or res.x is None or mip_gap > tol:
        return {
            "success": False,
            "status": int(res.status),
            "mip_gap": mip_gap,
            "message": str(res.message),
        }

    chosen_ids = sorted(patches[i].id for i in range(n) if res.x[i] > 0.5)
    eval_res = evaluate_selection(problem, set(chosen_ids))
    return {
        "success": True,
        "feasible": eval_res["feasible"],
        "status": int(res.status),
        "mip_gap": mip_gap,
        "highs_objective": eval_res["objective"],
        "highs_selected_patches": chosen_ids,
    }


def _verify_via_exact_enum(problem: PatchProblem) -> dict[str, Any]:
    """Independent exact enumeration verifier for small instances."""
    validate_problem(problem)
    patches = problem.patches
    n = len(patches)
    best_obj = float("-inf")
    best_sel: list[str] = []
    found_feasible = False

    for mask in range(1 << n):
        sel = {patches[i].id for i in range(n) if (mask >> i) & 1}
        ev = evaluate_selection(problem, sel)
        if ev["feasible"] and ((not found_feasible) or ev["objective"] > best_obj + 1e-12):
            best_obj = ev["objective"]
            best_sel = sorted(sel)
            found_feasible = True

    if not found_feasible:
        return {
            "feasible": False,
            "exact_objective": None,
            "exact_selected_patches": [],
        }
    return {
        "feasible": True,
        "exact_objective": round(best_obj, 9),
        "exact_selected_patches": best_sel,
    }


def _verify_via_z3(problem: PatchProblem, tol: float = 1e-6) -> dict[str, Any]:
    """Independent exact SMT optimization verifier using `z3.Optimize()`."""
    validate_problem(problem)
    if not _HAS_Z3:
        return {"success": False, "message": "z3-solver is not installed"}

    patches = problem.patches
    n = len(patches)
    if n == 0:
        ev = evaluate_selection(problem, set())
        return {
            "success": True,
            "feasible": ev["feasible"],
            "status": "sat" if ev["feasible"] else "unsat",
            "z3_objective": ev["objective"] if ev["feasible"] else None,
            "z3_selected_patches": [],
        }

    eff_gains, self_conflicts, pair_conflicts, synergy_map = _effective_problem_terms(problem)

    opt = z3.Optimize()
    x = [z3.Bool(f"x_{i}") for i in range(n)]

    for i in sorted(self_conflicts):
        opt.add(z3.Not(x[i]))

    for u, v in sorted(pair_conflicts):
        opt.add(z3.Not(z3.And(x[u], x[v])))

    y_vars: list[tuple[Any, float]] = []
    for k, ((u, v), bonus) in enumerate(sorted(synergy_map.items())):
        yv = z3.Bool(f"y_{k}")
        opt.add(yv == z3.And(x[u], x[v]))
        y_vars.append((yv, bonus))

    if problem.max_cost is not None:
        cost_terms = [z3.If(x[i], z3.IntVal(patches[i].cost), z3.IntVal(0)) for i in range(n)]
        opt.add(z3.Sum(cost_terms) <= z3.IntVal(problem.max_cost))
    if problem.max_risk is not None:
        risk_terms = [z3.If(x[i], z3.IntVal(patches[i].risk), z3.IntVal(0)) for i in range(n)]
        opt.add(z3.Sum(risk_terms) <= z3.IntVal(problem.max_risk))

    obj_terms = [
        z3.If(x[i], z3.RealVal(repr(eff_gains[i])), z3.RealVal(0))
        for i in range(n)
    ]
    for yv, bonus in y_vars:
        obj_terms.append(z3.If(yv, z3.RealVal(repr(bonus)), z3.RealVal(0)))

    opt.maximize(z3.Sum(obj_terms))

    status = opt.check()
    if status != z3.sat:
        return {
            "success": True,
            "feasible": False,
            "status": str(status),
            "z3_objective": None,
            "z3_selected_patches": [],
        }

    model = opt.model()
    chosen_ids = sorted(
        patches[i].id for i in range(n) if z3.is_true(model.evaluate(x[i], model_completion=True))
    )
    eval_res = evaluate_selection(problem, set(chosen_ids))
    return {
        "success": True,
        "feasible": eval_res["feasible"],
        "status": "sat",
        "z3_objective": eval_res["objective"],
        "z3_selected_patches": chosen_ids,
    }


def explain_infeasibility_z3(
    problem: PatchProblem,
    required_ids: set[str] | list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Use `z3.Solver()` + `assert_and_track` to return a minimal UNSAT core explaining infeasibility."""
    validate_problem(problem)
    req_list = sorted(set(required_ids))
    id_to_idx = {p.id: i for i, p in enumerate(problem.patches)}
    unknown = [pid for pid in req_list if pid not in id_to_idx]
    if unknown:
        raise ValueError(f"Unknown required patch ID(s): {', '.join(unknown)}")
    if not _HAS_Z3:
        raise RuntimeError("z3-solver is required for UNSAT-core infeasibility diagnostics")

    patches = problem.patches
    n = len(patches)
    _, self_conflicts, pair_conflicts, _ = _effective_problem_terms(problem)

    solver = z3.Solver()
    solver.set("unsat_core", True)
    solver.set("core.minimize", True)
    x = [z3.Bool(f"x_{i}") for i in range(n)]

    for pid in req_list:
        idx = id_to_idx[pid]
        solver.assert_and_track(x[idx], f"require:{pid}")

    for i in self_conflicts:
        solver.assert_and_track(z3.Not(x[i]), f"self_conflict:{patches[i].id}")

    for u, v in pair_conflicts:
        solver.assert_and_track(
            z3.Not(z3.And(x[u], x[v])),
            f"conflict:{patches[u].id}:{patches[v].id}",
        )

    if problem.max_cost is not None:
        cost_terms = [z3.If(x[i], z3.IntVal(patches[i].cost), z3.IntVal(0)) for i in range(n)]
        solver.assert_and_track(
            z3.Sum(cost_terms) <= z3.IntVal(problem.max_cost),
            f"budget:max_cost<={problem.max_cost}",
        )

    if problem.max_risk is not None:
        risk_terms = [z3.If(x[i], z3.IntVal(patches[i].risk), z3.IntVal(0)) for i in range(n)]
        solver.assert_and_track(
            z3.Sum(risk_terms) <= z3.IntVal(problem.max_risk),
            f"budget:max_risk<={problem.max_risk}",
        )

    status = solver.check()
    if status == z3.sat:
        return {
            "feasible": True,
            "solver": "z3",
            "required_patches": req_list,
            "unsat_core": [],
        }
    core = sorted(str(c) for c in solver.unsat_core())
    return {
        "feasible": False,
        "solver": "z3",
        "required_patches": req_list,
        "unsat_core": core,
    }


def verify_optimality_certificate(
    problem: PatchProblem,
    dp_solution: dict[str, Any],
    *,
    verifier: str = "auto",
    force_no_scipy: bool = False,
    force_no_z3: bool = False,
    exact_enum_limit: int = 20,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Independently verify a DP solution without ever self-attesting from DP bounds.

    Verifier modes:
      - `auto`: HiGHS MILP -> Z3 SMT Optimize -> exact enum (<=20) -> primal_feasible_only
      - `highs`: SciPy HiGHS MILP only
      - `z3`: Z3 SMT Optimize only (`independent_smt_z3`)
      - `both`: Cross-checks DP == HiGHS == Z3 (both must verify optimal)
    """
    if verifier not in ("auto", "highs", "z3", "both"):
        raise ValueError(f"Unsupported verifier mode: {verifier} (expected auto|highs|z3|both)")

    validate_problem(problem)
    selected = set(dp_solution.get("selected_patches", []))
    primal = evaluate_selection(problem, selected)

    if not primal["feasible"]:
        return {
            "verification_method": "primal_infeasible",
            "verified_optimal": False,
            "primal_feasible": False,
            "reasons": primal["reasons"],
            "dp_objective": dp_solution.get("dp_objective"),
        }

    dp_obj = float(primal["objective"])

    if len(problem.patches) == 0:
        return {
            "verification_method": "independent_exact_enum",
            "verified_optimal": True,
            "primal_feasible": True,
            "dp_objective": dp_obj,
            "independent_objective": 0.0,
            "gap": 0.0,
            "independent_selected_patches": [],
        }

    use_highs = _HAS_SCIPY_MILP and not force_no_scipy
    use_z3 = _HAS_Z3 and not force_no_z3

    if verifier == "highs":
        if not use_highs:
            raise RuntimeError("HiGHS verifier requested (`--verifier highs`), but scipy is unavailable")
        milp_res = _verify_via_highs_milp(problem, tol=tol)
        if not (milp_res.get("success") and milp_res.get("feasible")):
            return {
                "verification_method": "independent_milp_highs",
                "verified_optimal": False,
                "primal_feasible": True,
                "dp_objective": dp_obj,
                "highs_failure_reason": milp_res.get("message", "HiGHS failed"),
            }
        highs_obj = float(milp_res["highs_objective"])
        gap = abs(highs_obj - dp_obj)
        return {
            "verification_method": "independent_milp_highs",
            "verified_optimal": gap <= tol,
            "primal_feasible": True,
            "dp_objective": dp_obj,
            "independent_objective": highs_obj,
            "gap": round(gap, 9),
            "mip_gap": milp_res.get("mip_gap", 0.0),
            "independent_selected_patches": milp_res["highs_selected_patches"],
        }

    if verifier == "z3":
        if not use_z3:
            raise RuntimeError("Z3 verifier requested (`--verifier z3`), but z3-solver is unavailable")
        z3_res = _verify_via_z3(problem, tol=tol)
        if not (z3_res.get("success") and z3_res.get("feasible")):
            return {
                "verification_method": "independent_smt_z3",
                "verified_optimal": False,
                "primal_feasible": True,
                "dp_objective": dp_obj,
                "z3_failure_reason": z3_res.get("message", z3_res.get("status", "Z3 failed")),
            }
        z3_obj = float(z3_res["z3_objective"])
        gap = abs(z3_obj - dp_obj)
        return {
            "verification_method": "independent_smt_z3",
            "verified_optimal": gap <= tol,
            "primal_feasible": True,
            "dp_objective": dp_obj,
            "independent_objective": z3_obj,
            "gap": round(gap, 9),
            "independent_selected_patches": z3_res["z3_selected_patches"],
        }

    if verifier == "both":
        if not use_highs or not use_z3:
            missing = []
            if not use_highs:
                missing.append("scipy")
            if not use_z3:
                missing.append("z3-solver")
            raise RuntimeError(
                f"Cross-check verifier requested (`--verifier both`), but missing: {', '.join(missing)}"
            )
        milp_res = _verify_via_highs_milp(problem, tol=tol)
        z3_res = _verify_via_z3(problem, tol=tol)
        h_ok = bool(milp_res.get("success") and milp_res.get("feasible"))
        z_ok = bool(z3_res.get("success") and z3_res.get("feasible"))
        h_obj = float(milp_res["highs_objective"]) if h_ok else None
        z_obj = float(z3_res["z3_objective"]) if z_ok else None
        gap_h = abs(h_obj - dp_obj) if h_obj is not None else float("inf")
        gap_z = abs(z_obj - dp_obj) if z_obj is not None else float("inf")
        gap_hz = abs(h_obj - z_obj) if (h_obj is not None and z_obj is not None) else float("inf")
        verified = h_ok and z_ok and gap_h <= tol and gap_z <= tol and gap_hz <= tol
        return {
            "verification_method": "independent_cross_check_highs_and_z3",
            "verified_optimal": verified,
            "primal_feasible": True,
            "dp_objective": dp_obj,
            "highs_objective": h_obj,
            "z3_objective": z_obj,
            "independent_objective": z_obj if z_obj is not None else h_obj,
            "gap": round(max(gap_h, gap_z), 9) if (h_ok and z_ok) else None,
            "highs_z3_gap": round(gap_hz, 9) if (h_ok and z_ok) else None,
            "highs_selected_patches": milp_res.get("highs_selected_patches", []),
            "z3_selected_patches": z3_res.get("z3_selected_patches", []),
        }

    # verifier == "auto": HiGHS -> Z3 -> exact enum <= limit -> primal_feasible_only
    highs_failure_reason: str | None = None
    if use_highs:
        milp_res = _verify_via_highs_milp(problem, tol=tol)
        if milp_res.get("success") and milp_res.get("feasible"):
            highs_obj = float(milp_res["highs_objective"])
            gap = abs(highs_obj - dp_obj)
            return {
                "verification_method": "independent_milp_highs",
                "verified_optimal": gap <= tol,
                "primal_feasible": True,
                "dp_objective": dp_obj,
                "independent_objective": highs_obj,
                "gap": round(gap, 9),
                "mip_gap": milp_res.get("mip_gap", 0.0),
                "independent_selected_patches": milp_res["highs_selected_patches"],
            }
        highs_failure_reason = (
            f"HiGHS status={milp_res.get('status')}, mip_gap={milp_res.get('mip_gap')}: "
            f"{milp_res.get('message', 'unknown failure')}"
        )

    z3_failure_reason: str | None = None
    if use_z3:
        z3_res = _verify_via_z3(problem, tol=tol)
        if z3_res.get("success") and z3_res.get("feasible"):
            z3_obj = float(z3_res["z3_objective"])
            gap = abs(z3_obj - dp_obj)
            out_z3: dict[str, Any] = {
                "verification_method": "independent_smt_z3",
                "verified_optimal": gap <= tol,
                "primal_feasible": True,
                "dp_objective": dp_obj,
                "independent_objective": z3_obj,
                "gap": round(gap, 9),
                "independent_selected_patches": z3_res["z3_selected_patches"],
            }
            if highs_failure_reason:
                out_z3["highs_failure_reason"] = highs_failure_reason
            return out_z3
        z3_failure_reason = str(z3_res.get("message") or z3_res.get("status") or "Z3 failed")

    if len(problem.patches) <= exact_enum_limit:
        enum_res = _verify_via_exact_enum(problem)
        if not enum_res["feasible"]:
            out: dict[str, Any] = {
                "verification_method": "independent_exact_enum",
                "verified_optimal": False,
                "primal_feasible": False,
                "dp_objective": dp_obj,
                "independent_objective": None,
            }
            if highs_failure_reason:
                out["highs_failure_reason"] = highs_failure_reason
            if z3_failure_reason:
                out["z3_failure_reason"] = z3_failure_reason
            return out
        ex_obj = float(enum_res["exact_objective"])
        gap = abs(ex_obj - dp_obj)
        out = {
            "verification_method": "independent_exact_enum",
            "verified_optimal": gap <= tol,
            "primal_feasible": True,
            "dp_objective": dp_obj,
            "independent_objective": ex_obj,
            "gap": round(gap, 9),
            "independent_selected_patches": enum_res["exact_selected_patches"],
        }
        if highs_failure_reason:
            out["highs_failure_reason"] = highs_failure_reason
        if z3_failure_reason:
            out["z3_failure_reason"] = z3_failure_reason
        return out

    out = {
        "verification_method": "primal_feasible_only",
        "verified_optimal": False,
        "primal_feasible": True,
        "dp_objective": dp_obj,
        "independent_objective": None,
        "note": (
            "Neither scipy.optimize.milp (HiGHS), z3.Optimize (SMT), nor small-instance exact enumeration ran; "
            "primal feasibility is verified, but global optimality is NOT independently certified."
        ),
    }
    if highs_failure_reason:
        out["highs_failure_reason"] = highs_failure_reason
    if z3_failure_reason:
        out["z3_failure_reason"] = z3_failure_reason
    return out


def problem_from_dict(data: dict[str, Any]) -> PatchProblem:
    if not isinstance(data, dict):
        raise ValueError("Patch problem JSON must be an object")

    raw_patches = data.get("patches", [])
    if not isinstance(raw_patches, list):
        raise ValueError("`patches` must be a JSON array")
    parsed_patches: list[Patch] = []
    for idx, p in enumerate(raw_patches):
        if not isinstance(p, dict):
            raise ValueError(f"Patch entry at index {idx} must be a JSON object")
        for req_key in ("id", "gain"):
            if req_key not in p or p[req_key] is None:
                raise ValueError(f"Patch entry at index {idx} missing required key `{req_key}`")
        try:
            parsed_patches.append(
                Patch(
                    id=str(p["id"]),
                    gain=float(p["gain"]),
                    cost=int(p.get("cost", 1)),
                    risk=int(p.get("risk", 0)),
                )
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid field value in patch entry at index {idx}: {exc}") from exc

    raw_conflicts = data.get("conflicts", [])
    if not isinstance(raw_conflicts, list):
        raise ValueError("`conflicts` must be a JSON array")
    parsed_conflicts: list[tuple[str, str]] = []
    for idx, c in enumerate(raw_conflicts):
        if not isinstance(c, (list, tuple)) or len(c) != 2:
            raise ValueError(f"Conflict entry at index {idx} must be a 2-element array [a, b]")
        parsed_conflicts.append((str(c[0]), str(c[1])))

    raw_synergies = data.get("synergies", [])
    if not isinstance(raw_synergies, list):
        raise ValueError("`synergies` must be a JSON array")
    parsed_synergies: list[Synergy] = []
    for idx, s in enumerate(raw_synergies):
        if not isinstance(s, dict):
            raise ValueError(f"Synergy entry at index {idx} must be a JSON object")
        for req_key in ("a", "b", "bonus"):
            if req_key not in s or s[req_key] is None:
                raise ValueError(f"Synergy entry at index {idx} missing required key `{req_key}`")
        try:
            parsed_synergies.append(
                Synergy(a=str(s["a"]), b=str(s["b"]), bonus=float(s["bonus"]))
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid field value in synergy entry at index {idx}: {exc}") from exc

    max_cost = data.get("max_cost")
    max_risk = data.get("max_risk")
    try:
        parsed_max_cost = int(max_cost) if max_cost is not None else None
        parsed_max_risk = int(max_risk) if max_risk is not None else None
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid budget value for `max_cost`/`max_risk`: {exc}") from exc

    prob = PatchProblem(
        patches=tuple(parsed_patches),
        conflicts=tuple(parsed_conflicts),
        synergies=tuple(parsed_synergies),
        max_cost=parsed_max_cost,
        max_risk=parsed_max_risk,
    )
    validate_problem(prob)
    return prob
