"""Unit tests for perfgate.patch_dp (nice-treewidth DP + independent HiGHS & Z3 verifiers)."""

from __future__ import annotations

import unittest

from perfgate import patch_dp


class TestPatchDP(unittest.TestCase):
    def _sample_problem(self) -> patch_dp.PatchProblem:
        patches = (
            patch_dp.Patch("p1", gain=12.0, cost=2, risk=1),
            patch_dp.Patch("p2", gain=15.0, cost=3, risk=2),
            patch_dp.Patch("p3", gain=10.0, cost=2, risk=1),
            patch_dp.Patch("p4", gain=9.0, cost=1, risk=1),
            patch_dp.Patch("p5", gain=14.0, cost=3, risk=2),
            patch_dp.Patch("p6", gain=7.0, cost=1, risk=0),
            patch_dp.Patch("p7", gain=11.0, cost=2, risk=1),
        )
        conflicts = (("p1", "p2"), ("p2", "p5"), ("p3", "p7"))
        synergies = (
            patch_dp.Synergy("p1", "p3", bonus=5.0),
            patch_dp.Synergy("p3", "p4", bonus=3.5),
            patch_dp.Synergy("p1", "p4", bonus=2.0),
            patch_dp.Synergy("p5", "p6", bonus=4.0),
        )
        return patch_dp.PatchProblem(
            patches=patches,
            conflicts=conflicts,
            synergies=synergies,
            max_cost=8,
            max_risk=4,
        )

    def test_dp_verified_independently_by_highs_milp(self) -> None:
        prob = self._sample_problem()
        dp_sol = patch_dp.solve_patch_dp(prob)
        self.assertEqual(dp_sol["schema_version"], "1.0")
        self.assertTrue(dp_sol["primal_feasible"])

        cert = patch_dp.verify_optimality_certificate(prob, dp_sol)
        expected_method = (
            "independent_milp_highs"
            if patch_dp._HAS_SCIPY_MILP
            else ("independent_smt_z3" if patch_dp._HAS_Z3 else "independent_exact_enum")
        )
        self.assertEqual(cert["verification_method"], expected_method)
        self.assertTrue(cert["verified_optimal"])
        self.assertAlmostEqual(cert["gap"], 0.0, places=6)
        self.assertAlmostEqual(cert["dp_objective"], cert["independent_objective"], places=6)

    def test_empty_infeasible_self_conflict_and_self_synergy(self) -> None:
        # Empty problem handled without invoking HiGHS
        empty = patch_dp.PatchProblem(patches=())
        sol_e = patch_dp.solve_patch_dp(empty)
        cert_e = patch_dp.verify_optimality_certificate(empty, sol_e)
        self.assertIn(cert_e["verification_method"], ("independent_exact_enum", "trivial_empty"))
        self.assertTrue(cert_e["verified_optimal"])

        # Infeasible budget returns primal_feasible=False
        infeas = patch_dp.PatchProblem(patches=(patch_dp.Patch("a", gain=5.0, cost=1),), max_cost=-1)
        sol_i = patch_dp.solve_patch_dp(infeas)
        self.assertFalse(sol_i["primal_feasible"])
        enum_i = patch_dp._verify_via_exact_enum(infeas)
        self.assertFalse(enum_i["feasible"])

        # Self-conflict (a, a) forces x_a = 0; self-synergy (b, b) folds into gain_b
        self_prob = patch_dp.PatchProblem(
            patches=(
                patch_dp.Patch("a", gain=100.0, cost=1),
                patch_dp.Patch("b", gain=10.0, cost=1),
            ),
            conflicts=(("a", "a"),),
            synergies=(patch_dp.Synergy("b", "b", bonus=5.0),),
            max_cost=5,
        )
        sol_s = patch_dp.solve_patch_dp(self_prob)
        self.assertEqual(sol_s["selected_patches"], ["b"])
        self.assertAlmostEqual(sol_s["dp_objective"], 15.0, places=6)
        cert_s = patch_dp.verify_optimality_certificate(self_prob, sol_s)
        expected_method = (
            "independent_milp_highs"
            if patch_dp._HAS_SCIPY_MILP
            else ("independent_smt_z3" if patch_dp._HAS_Z3 else "independent_exact_enum")
        )
        self.assertEqual(cert_s["verification_method"], expected_method)
        self.assertTrue(cert_s["verified_optimal"])

    def test_validation_rejects_duplicate_ids_negative_cost_and_nan(self) -> None:
        with self.assertRaises(ValueError):
            patch_dp.solve_patch_dp(
                patch_dp.PatchProblem(patches=(patch_dp.Patch("a", 1.0), patch_dp.Patch("a", 2.0)))
            )
        with self.assertRaises(ValueError):
            patch_dp.solve_patch_dp(
                patch_dp.PatchProblem(patches=(patch_dp.Patch("a", 1.0, cost=-1),))
            )
        with self.assertRaises(ValueError):
            patch_dp.solve_patch_dp(
                patch_dp.PatchProblem(patches=(patch_dp.Patch("a", float("nan")),))
            )

    def test_independent_z3_exact_enum_and_primal_feasible_only_and_suboptimal(self) -> None:
        prob = self._sample_problem()
        dp_sol = patch_dp.solve_patch_dp(prob)

        # With force_no_scipy=True and Z3 installed, auto falls back to Z3 SMT
        cert_z3 = patch_dp.verify_optimality_certificate(prob, dp_sol, force_no_scipy=True)
        self.assertIn(
            cert_z3["verification_method"],
            ("independent_smt_z3", "independent_exact_enum"),
        )
        self.assertTrue(cert_z3["verified_optimal"])

        # With both SciPy and Z3 disabled, auto falls back to exact enum
        cert_enum = patch_dp.verify_optimality_certificate(
            prob, dp_sol, force_no_scipy=True, force_no_z3=True
        )
        self.assertEqual(cert_enum["verification_method"], "independent_exact_enum")
        self.assertTrue(cert_enum["verified_optimal"])

        # Above exact_enum_limit with both solvers disabled -> primal_feasible_only
        cert_pf = patch_dp.verify_optimality_certificate(
            prob, dp_sol, force_no_scipy=True, force_no_z3=True, exact_enum_limit=3
        )
        self.assertEqual(cert_pf["verification_method"], "primal_feasible_only")
        self.assertFalse(cert_pf["verified_optimal"])

        suboptimal = {"selected_patches": ["p6"], "dp_objective": 7.0}
        cert_sub = patch_dp.verify_optimality_certificate(prob, suboptimal)
        self.assertFalse(cert_sub["verified_optimal"])
        self.assertGreater(cert_sub["gap"], 1.0)


if __name__ == "__main__":
    unittest.main()
