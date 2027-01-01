"""Hardening regression tests for theia-silicon v0.1.1 (0 limit_denominator, exact dyadic, Semantic C14 v3)."""
from __future__ import annotations

import copy
from fractions import Fraction
import unittest

import theia_silicon as ts
from theia_silicon import fsm_and_blocks as fsb
from theia_dynamics.core.schema import CircuitTerm, TheiaRefusal, build_csr_from_incoming


class TestTheiaSiliconV011Hardening(unittest.TestCase):
    def test_version_is_0_1_1(self) -> None:
        self.assertEqual(ts.__version__, "0.1.6")

    def test_exact_input_frac_no_truncation_and_refusals(self) -> None:
        self.assertEqual(fsb._exact_input_frac(2.0 ** -44), Fraction(1, 1 << 44))
        for bad in (True, False, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                fsb._exact_input_frac(bad)

    def test_semantic_c14_v3_eda_and_tamper_refusal(self) -> None:
        inc = [[], [CircuitTerm(1, 2, (0,))]]
        csr = build_csr_from_incoming(2, inc, sens_idx=[0], mot_idx=[1], name="unit_wire")
        res = ts.certify_standard_cell_datasheet(
            "unit_wire",
            csr,
            input_port_boxes={0: (Fraction(0), Fraction(1))},
        )
        self.assertTrue(res["holds"])
        self.assertTrue(res["theorem_applicability"])
        self.assertTrue(res["theorem_fqn"].startswith("TheiaSilicon."))
        self.assertTrue(ts.verify_silicon_semantic_c14_v3_receipt(res["semantic_c14_v3"]))

        bad = copy.deepcopy(res["semantic_c14_v3"])
        bad["holds"] = False
        with self.assertRaises(TheiaRefusal):
            ts.verify_silicon_semantic_c14_v3_receipt(bad)

        # Algebraic identity overclaim must fail closed
        with self.assertRaises(TheiaRefusal):
            ts.build_silicon_semantic_c14_v3_receipt(
                callable_name="test",
                theorem_fqn=ts.DEFAULT_SILICON_THEOREMS["compile_program_to_theia"],
                interpretation_tier="algebraic_identity",
                premise_discharge={"p": {"provenance": "verified", "discharged": True}},
                summary={"var_total": "0"},
            )


if __name__ == "__main__":
    unittest.main()
