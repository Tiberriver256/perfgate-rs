"""Unit tests for perfgate.commute and perfgate.cache_audit (honest heuristic rankers, zero Z3)."""

from __future__ import annotations

import unittest

from perfgate import cache_audit, commute


class TestCommuteAndCacheAudit(unittest.TestCase):
    def test_commute_rejects_try_short_circuiting_and_bare_await(self) -> None:
        a = commute.assess_statement_pair(
            "let a = load_a().await?;",
            "let b = load_b().await?;",
        )
        self.assertEqual(a.verdict, commute.VERDICT_HAZARD)
        self.assertTrue(any("error_short_circuit_try_operator" in h for h in a.hazards))
        self.assertTrue(any("await_suspension_point" in h for h in a.hazards))

        bare_await = commute.assess_statement_pair("let a = fut_a.await;", "let b = fut_b.await;")
        self.assertEqual(bare_await.verdict, commute.VERDICT_HAZARD)
        self.assertTrue(any("await_suspension_point" in h for h in bare_await.hazards))

    def test_commute_rejects_unsafe_macros_clone_and_destructuring_or_field_writes(self) -> None:
        u = commute.assess_statement_pair("let x = unsafe { 1 };", "let y = 2;")
        self.assertEqual(u.verdict, commute.VERDICT_HAZARD)
        self.assertTrue(any("unsafe_code" in h for h in u.hazards))

        m = commute.assess_statement_pair('println!("hi");', "let y = 2;")
        self.assertEqual(m.verdict, commute.VERDICT_HAZARD)
        self.assertTrue(any("macro_invocation" in h for h in m.hazards))

        # User-overridable .clone() must NOT be assumed pure
        cl = commute.assess_statement_pair("let a = x.clone();", "let b = y + 1;")
        self.assertEqual(cl.verdict, commute.VERDICT_HAZARD)
        self.assertTrue(any("unanalyzed_callees" in h for h in cl.hazards))

        # Destructuring let RAW dependency
        destr = commute.assess_statement_pair("let (a, b) = pair;", "let c = b + 1;")
        self.assertEqual(destr.verdict, commute.VERDICT_HAZARD)
        self.assertTrue(any("data_dependency_RAW" in h for h in destr.hazards))

        # Index/field LHS write WAW / WAR
        field_w = commute.assess_statement_pair("let v = s.count;", "s.count = 5;")
        self.assertEqual(field_w.verdict, commute.VERDICT_HAZARD)
        self.assertTrue(any("data_dependency_WAR" in h for h in field_w.hazards))

    def test_commute_rejects_interior_mutability(self) -> None:
        for stmt_a, stmt_b in (
            ("let g = state.lock();", "let x = 1;"),
            ("let r: Arc<Mutex<usize>> = a.clone();", "let y = 2;"),
            ("let v = counter.fetch_add(1, Ordering::SeqCst);", "let z = 3;"),
            ("let c = RefCell::new(1);", "let w = 4;"),
            ("let o = OnceLock::new();", "let q = 5;"),
        ):
            res = commute.assess_statement_pair(stmt_a, stmt_b)
            self.assertEqual(res.verdict, commute.VERDICT_HAZARD)
            self.assertTrue(any("interior_mutability" in h for h in res.hazards))

    def test_commute_splits_block_statements_cleanly_without_fusing(self) -> None:
        src = """
fn f(cond: bool, p: usize, q: usize) -> usize {
    if cond {
        return 0;
    }
    let a = p + 1;
    let b = q + 2;
    a + b
}
"""
        res = commute.analyze_rust_source(src)
        self.assertEqual(res["schema_version"], "1.0")
        self.assertFalse(res["formal_proof"])
        # Pair (let a, let b) must be evaluated cleanly on its own (not fused with `if cond { ... }`)
        no_haz = [c for c in res["candidates"] if c["verdict"] == "no_local_syntactic_hazard"]
        self.assertGreaterEqual(len(no_haz), 1)
        self.assertNotIn("PROVEN_SAFE", str(res))
        self.assertNotIn("UNSAT", str(res))

    def test_cache_audit_ignores_string_literals_and_flags_reassignment_and_unsafe(self) -> None:
        src = r'''
fn strings_only() {
    let a = "repeated_call(1)";
    let b = "repeated_call(1)";
}

fn reassigned_ident(mut x: usize) -> usize {
    let a = x.abs();
    x = 42;
    let b = x.abs();
    a + b
}
'''
        res = cache_audit.audit_rust_source(src, include_all_calls=True)
        self.assertEqual(res["schema_version"], "1.0")
        # String literal repeated_call(1) must NOT produce a candidate
        exprs = [c["expression"] for c in res["candidates"]]
        self.assertFalse(any("repeated_call" in e for e in exprs))
        # Reassigned `x` between `x.abs()` calls MUST be flagged
        x_cands = [c for c in res["candidates"] if c["function"] == "reassigned_ident"]
        self.assertEqual(len(x_cands), 1)
        self.assertEqual(x_cands[0]["verdict"], cache_audit.VERDICT_HAZARD)
        self.assertTrue(
            any("intervening_reassignment_or_shadowing" in h for h in x_cands[0]["hazards"])
        )


if __name__ == "__main__":
    unittest.main()
