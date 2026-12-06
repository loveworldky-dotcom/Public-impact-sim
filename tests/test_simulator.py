"""Test suite for policy-impact-sim.

Runs under both pytest (``python -m pytest``) and the standard library
(``PYTHONPATH=src python -m unittest discover -s tests``).
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

from policy_impact_sim import (  # noqa: E402
    ConflictProfile,
    Distribution,
    PolicyAlternative,
    PolicyScenario,
    SimulationConfig,
    Stakeholder,
    StakeholderProfile,
    available_scenarios,
    beta,
    constant,
    get_scenario,
    load_scenarios,
    lognormal,
    simulate_scenario,
    summarise,
    triangular,
)
from policy_impact_sim.cli import main as cli_main  # noqa: E402
from policy_impact_sim.report import render_html, render_json, render_terminal  # noqa: E402
from policy_impact_sim.simulator import histogram, percentile  # noqa: E402

PACKAGE_DIR = Path(__file__).resolve().parents[1] / "src" / "policy_impact_sim"


class DistributionTests(unittest.TestCase):
    def test_beta_stays_in_unit_interval(self) -> None:
        rng = random.Random(11)
        dist = beta(0.3, 12)
        samples = [dist.sample(rng) for _ in range(500)]
        self.assertTrue(all(0.0 <= value <= 1.0 for value in samples))
        self.assertAlmostEqual(sum(samples) / len(samples), 0.3, delta=0.05)

    def test_triangular_respects_bounds(self) -> None:
        rng = random.Random(3)
        dist = triangular(2.0, 5.0, 9.0)
        samples = [dist.sample(rng) for _ in range(400)]
        self.assertGreaterEqual(min(samples), 2.0)
        self.assertLessEqual(max(samples), 9.0)

    def test_lognormal_is_positive_and_right_skewed(self) -> None:
        rng = random.Random(5)
        dist = lognormal(10.0, 0.8)
        samples = [dist.sample(rng) for _ in range(400)]
        self.assertTrue(all(value > 0 for value in samples))
        self.assertGreater(max(samples), 3 * min(samples))

    def test_constant_is_degenerate(self) -> None:
        self.assertEqual(constant(4.25).sample(random.Random(0)), 4.25)
        self.assertEqual(constant(4.25).mean(), 4.25)

    def test_invalid_parameters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Distribution("triangular", (5.0, 1.0, 9.0))
        with self.assertRaises(ValueError):
            Distribution("beta", (1.4, 10.0))
        with self.assertRaises(ValueError):
            Distribution("unknown", (1.0,))
        with self.assertRaises(ValueError):
            Distribution("normal", (1.0,))


class SummaryStatisticsTests(unittest.TestCase):
    def test_percentile_interpolates(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(percentile(values, 0.0), 1.0)
        self.assertEqual(percentile(values, 1.0), 4.0)
        self.assertAlmostEqual(percentile(values, 0.5), 2.5)

    def test_summarise_brackets_the_mean(self) -> None:
        samples = [math.sin(index / 7) * 10 for index in range(200)]
        estimate = summarise(samples)
        self.assertLessEqual(estimate.low, estimate.mean)
        self.assertGreaterEqual(estimate.high, estimate.mean)
        self.assertEqual(estimate.count, len(samples))

    def test_histogram_counts_all_samples(self) -> None:
        samples = [float(value) for value in range(50)]
        bins = histogram(samples, bins=10)
        self.assertEqual(sum(count for _, _, count in bins), 50)
        self.assertEqual(len(bins), 10)


class ModelValidationTests(unittest.TestCase):
    def _profile(self, stakeholder: Stakeholder) -> StakeholderProfile:
        return StakeholderProfile(
            stakeholder=stakeholder,
            annual_benefit=triangular(1, 2, 3),
            annual_cost=triangular(0.5, 1, 1.5),
            compliance_rate=beta(0.8, 20),
        )

    def test_duplicate_stakeholder_is_rejected(self) -> None:
        profile = self._profile(Stakeholder.BUSINESS)
        with self.assertRaises(ValueError):
            PolicyAlternative(
                key="dup",
                name="Duplicate",
                summary="",
                mechanism="",
                admin_burden=constant(1.0),
                profiles=(profile, profile),
            )

    def test_scenario_requires_a_baseline(self) -> None:
        alternative = PolicyAlternative(
            key="only",
            name="Only option",
            summary="",
            mechanism="",
            admin_burden=constant(1.0),
            profiles=tuple(self._profile(s) for s in Stakeholder),
        )
        with self.assertRaises(ValueError):
            PolicyScenario(
                key="bad",
                title="Bad",
                summary="",
                context="",
                jurisdiction="Nowhere",
                regulated_entities=10,
                alternatives=(alternative,),
                baseline_key="baseline",
            )

    def test_compliance_rate_must_be_a_fraction(self) -> None:
        with self.assertRaises(ValueError):
            StakeholderProfile(
                stakeholder=Stakeholder.SME,
                annual_benefit=constant(1.0),
                compliance_rate=constant(1.5),
            )

    def test_conflict_probability_must_be_below_one(self) -> None:
        with self.assertRaises(ValueError):
            ConflictProfile(probability=constant(1.2), cost_if_triggered=constant(1.0))


class ScenarioTests(unittest.TestCase):
    def test_three_builtin_scenarios(self) -> None:
        keys = available_scenarios()
        self.assertEqual(len(keys), 3)
        self.assertEqual(
            set(keys),
            {"local_business_reform", "sandbox_pilot", "platform_co_regulation"},
        )

    def test_every_scenario_has_a_baseline_and_two_reforms(self) -> None:
        for scenario in load_scenarios():
            self.assertEqual(len(scenario.alternatives), 3, scenario.key)
            self.assertEqual(scenario.baseline.key, scenario.baseline_key)
            self.assertEqual(len(scenario.reform_keys), 2, scenario.key)
            self.assertTrue(scenario.summary.strip())
            self.assertTrue(scenario.caveats)

    def test_every_alternative_covers_all_four_stakeholder_groups(self) -> None:
        for scenario in load_scenarios():
            for alternative in scenario.alternatives:
                self.assertEqual(set(alternative.stakeholders), set(Stakeholder))

    def test_phase_in_is_long_enough_for_the_horizon(self) -> None:
        for scenario in load_scenarios():
            for alternative in scenario.alternatives:
                self.assertGreaterEqual(len(alternative.phase_in), scenario.horizon)

    def test_unknown_scenario_lists_alternatives(self) -> None:
        with self.assertRaises(KeyError) as context:
            get_scenario("does_not_exist")
        self.assertIn("local_business_reform", str(context.exception))

    def test_load_scenarios_deduplicates_and_keeps_order(self) -> None:
        selected = load_scenarios(["sandbox_pilot", "sandbox_pilot"])
        self.assertEqual([scenario.key for scenario in selected], ["sandbox_pilot"])


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = SimulationConfig(runs=400, seed=1234)
        cls.scenario = get_scenario("sandbox_pilot")
        cls.result = simulate_scenario(cls.scenario, cls.config)

    def test_same_seed_reproduces_results(self) -> None:
        repeat = simulate_scenario(self.scenario, self.config)
        for key in self.result.order:
            self.assertAlmostEqual(
                repeat.alternative(key).npv.mean,
                self.result.alternative(key).npv.mean,
                places=9,
            )

    def test_different_seed_changes_results(self) -> None:
        other = simulate_scenario(self.scenario, SimulationConfig(runs=400, seed=99))
        self.assertNotAlmostEqual(
            other.best.npv.mean, self.result.best.npv.mean, places=3
        )

    def test_interval_brackets_the_mean(self) -> None:
        for key in self.result.order:
            alternative = self.result.alternative(key)
            self.assertLessEqual(alternative.npv.low, alternative.npv.mean)
            self.assertGreaterEqual(alternative.npv.high, alternative.npv.mean)
            self.assertLess(alternative.npv.low, alternative.npv.high)

    def test_probabilities_are_fractions(self) -> None:
        for key in self.result.order:
            alternative = self.result.alternative(key)
            self.assertGreaterEqual(alternative.prob_positive, 0.0)
            self.assertLessEqual(alternative.prob_positive, 1.0)
            self.assertGreaterEqual(alternative.prob_best, 0.0)
            self.assertLessEqual(alternative.prob_best, 1.0)
            self.assertGreaterEqual(alternative.overall_compliance.mean, 0.0)
            self.assertLessEqual(alternative.overall_compliance.mean, 1.0)

    def test_prob_best_sums_to_one(self) -> None:
        total = sum(self.result.alternative(key).prob_best for key in self.result.order)
        self.assertAlmostEqual(total, 1.0, places=6)

    def test_incremental_only_for_reforms(self) -> None:
        self.assertIsNone(self.result.baseline.incremental)
        for key in self.scenario.reform_keys:
            incremental = self.result.alternative(key).incremental
            self.assertIsNotNone(incremental)
            assert incremental is not None
            self.assertEqual(incremental.baseline_key, self.scenario.baseline_key)
            self.assertGreaterEqual(incremental.prob_better, 0.0)
            self.assertLessEqual(incremental.prob_better, 1.0)
            expected = (
                self.result.alternative(key).npv.mean - self.result.baseline.npv.mean
            )
            self.assertAlmostEqual(incremental.delta.mean, expected, delta=1e-6)

    def test_npv_is_the_difference_between_present_values(self) -> None:
        for key in self.result.order:
            alternative = self.result.alternative(key)
            benefits = sum(
                result.benefit_pv.mean for result in alternative.stakeholders.values()
            )
            costs = (
                sum(result.cost_pv.mean for result in alternative.stakeholders.values())
                + alternative.admin_burden_pv.mean
                + sum(
                    result.conflict_cost_pv.mean
                    for result in alternative.stakeholders.values()
                )
            )
            # Setup costs are part of the run but not itemised in StakeholderResult,
            # so the identity holds up to the discounted setup amounts.
            self.assertLessEqual(abs(alternative.npv.mean - (benefits - costs)), 30.0)

    def test_annual_profile_matches_horizon(self) -> None:
        for key in self.result.order:
            self.assertEqual(len(self.result.alternative(key).annual_net_benefit), 5)

    def test_horizon_override_changes_the_profile(self) -> None:
        short = simulate_scenario(
            self.scenario, SimulationConfig(runs=100, seed=7, horizon=3)
        )
        self.assertEqual(len(short.best.annual_net_benefit), 3)

    def test_results_serialise_to_json(self) -> None:
        payload = json.loads(render_json([self.result]))
        self.assertEqual(payload["format_version"], 1)
        scenario = payload["scenarios"][0]
        self.assertEqual(scenario["scenario"]["key"], "sandbox_pilot")
        self.assertEqual(len(scenario["alternatives"]), 3)
        self.assertEqual(scenario["config"]["runs"], 400)

    def test_every_builtin_scenario_simulates(self) -> None:
        for scenario in load_scenarios():
            result = simulate_scenario(scenario, SimulationConfig(runs=120, seed=5))
            self.assertEqual(len(result.alternatives), len(scenario.alternatives))
            self.assertTrue(math.isfinite(result.best.npv.mean))


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = SimulationConfig(runs=150, seed=2026)
        cls.results = tuple(
            simulate_scenario(scenario, cls.config) for scenario in load_scenarios()
        )

    def test_terminal_report_mentions_every_alternative(self) -> None:
        text = render_terminal(self.results[0], color=False)
        self.assertIn(self.results[0].scenario.title, text)
        for alternative in self.results[0].alternatives.values():
            self.assertIn(alternative.name[:20], text)

    def test_html_is_standalone(self) -> None:
        document = render_html(self.results)
        self.assertTrue(document.startswith("<!doctype html>"))
        self.assertEqual(document.count("<svg"), 4 * len(self.results))  # forest ×2, histogram, bars
        self.assertIn("</html>", document)
        for forbidden in ("http://", "https://", "<script src", "@import", "//cdn"):
            self.assertNotIn(forbidden, document)

    def test_html_contains_all_scenarios(self) -> None:
        document = render_html(self.results)
        for result in self.results:
            self.assertIn(result.scenario.title, document)
            self.assertIn(result.scenario.key, document)

    def test_html_escapes_untrusted_text(self) -> None:
        scenario = get_scenario("sandbox_pilot")
        result = simulate_scenario(scenario, SimulationConfig(runs=60, seed=3))
        document = render_html([result], title="<script>alert(1)</script>")
        self.assertNotIn("<script>alert(1)</script>", document)
        self.assertIn("&lt;script&gt;", document)

    def test_html_report_written_by_cli(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            html_path = Path(directory) / "nested" / "report.html"
            json_path = Path(directory) / "results.json"
            code = cli_main(
                [
                    "--runs",
                    "60",
                    "--scenario",
                    "platform_co_regulation",
                    "--output-html",
                    str(html_path),
                    "--output-json",
                    str(json_path),
                    "--quiet",
                ]
            )
            self.assertEqual(code, 0)
            self.assertTrue(html_path.is_file())
            self.assertGreater(html_path.stat().st_size, 5_000)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["scenarios"]), 1)

    def test_cli_reports_unknown_scenario_without_traceback(self) -> None:
        self.assertEqual(cli_main(["--scenario", "nope", "--runs", "30"]), 2)

    def test_cli_list_scenarios(self) -> None:
        self.assertEqual(cli_main(["--list-scenarios"]), 0)


class ConfidentialityTests(unittest.TestCase):
    """Guard rails: the package must never ship personal or private material."""

    EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
    PHONE = re.compile(r"\b01[016789][-\s]?\d{3,4}[-\s]?\d{4}\b")
    PRIVATE_DATASET = re.compile(r"3[,.]?091")

    def test_sources_contain_no_contact_details_or_private_dataset(self) -> None:
        for path in sorted(PACKAGE_DIR.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(self.EMAIL.search(text), f"email-like string in {path.name}")
            self.assertIsNone(self.PHONE.search(text), f"phone-like string in {path.name}")
            self.assertIsNone(
                self.PRIVATE_DATASET.search(text), f"private dataset figure in {path.name}"
            )

    def test_report_has_no_personal_identifiers(self) -> None:
        result = simulate_scenario(get_scenario("local_business_reform"), SimulationConfig(runs=50))
        document = render_html([result])
        self.assertIsNone(self.EMAIL.search(document))
        self.assertIsNone(self.PHONE.search(document))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
