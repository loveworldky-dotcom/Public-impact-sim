"""Test suite for policy-impact-sim.

Runs under both pytest (``python -m pytest``) and the standard library
(``PYTHONPATH=src python -m unittest discover -s tests``).
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import random
import re
import tempfile
import unittest
from pathlib import Path

from policy_impact_sim import (
    EMPIRICAL_3091,
    EMPIRICAL_BASELINE,
    EMPIRICAL_TRACKS,
    AcceptancePrior,
    ConflictProfile,
    Distribution,
    PolicyAlternative,
    PolicyScenario,
    SimulationConfig,
    Stakeholder,
    StakeholderProfile,
    acceptance_prior,
    available_scenarios,
    baseline_summary,
    beta,
    constant,
    empirical_track,
    get_scenario,
    load_scenarios,
    lognormal,
    outcome_mix,
    prior_from_counts,
    simulate_scenario,
    summarise,
    triangular,
)
from policy_impact_sim.cli import main as cli_main
from policy_impact_sim.report import render_html, render_json, render_terminal
from policy_impact_sim.simulator import histogram, percentile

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
    def test_builtin_scenarios(self) -> None:
        keys = available_scenarios()
        self.assertEqual(len(keys), 4)
        self.assertEqual(
            set(keys),
            {
                "local_business_reform",
                "sandbox_pilot",
                "platform_co_regulation",
                "empirical_3091",
            },
        )

    def test_every_scenario_has_a_baseline_and_at_least_two_reforms(self) -> None:
        for scenario in load_scenarios():
            self.assertGreaterEqual(len(scenario.alternatives), 3, scenario.key)
            self.assertEqual(scenario.baseline.key, scenario.baseline_key)
            self.assertGreaterEqual(len(scenario.reform_keys), 2, scenario.key)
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
        self.assertEqual(payload["format_version"], 2)
        self.assertIsNone(payload["empirical_baseline"])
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
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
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
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()
        ):
            self.assertEqual(cli_main(["--scenario", "nope", "--runs", "30"]), 2)

    def test_cli_list_scenarios(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()
        ):
            self.assertEqual(cli_main(["--list-scenarios"]), 0)


class EmpiricalPriorTests(unittest.TestCase):
    """The 3,091-case baseline must be internally consistent and traceable."""

    def test_sample_totals_reconcile(self) -> None:
        baseline = EMPIRICAL_BASELINE
        self.assertEqual(baseline.sample_size, 3091)
        self.assertEqual(baseline.accepted_total, 410)
        self.assertAlmostEqual(baseline.acceptance_rate, 0.1326, places=4)

    def test_every_group_sums_to_the_sample(self) -> None:
        for key in (
            "outcomes",
            "legal_forms",
            "tiers",
            "years",
            "regions",
            "ministries",
            "policy_areas",
            "regulatory_politics",
        ):
            group = EMPIRICAL_BASELINE.group(key)
            self.assertEqual(group.total, 3091, key)
            self.assertEqual(group.accepted_total, 410, key)

    def test_reported_counts_and_rates_agree(self) -> None:
        baseline = EMPIRICAL_BASELINE
        for row in baseline.legal_forms.all_rows:
            self.assertAlmostEqual(
                row.acceptance_rate, (row.accepted or 0) / row.count, delta=1e-4
            )
        self.assertAlmostEqual(baseline.outcome("rejected_hard").share, 1534 / 3091, delta=1e-4)
        self.assertAlmostEqual(baseline.outcome("delayed").share, 347 / 3091, delta=1e-4)

    def test_outcome_shares_sum_to_one(self) -> None:
        total = sum(row.share for row in EMPIRICAL_BASELINE.outcomes.all_rows)
        self.assertAlmostEqual(total, 1.0, places=4)

    def test_legal_form_tracks_reproduce_the_reported_rows(self) -> None:
        statute = EMPIRICAL_BASELINE.track_stat(empirical_track("statute"))
        self.assertEqual((statute.count, statute.accepted), (1131, 143))
        subordinate = EMPIRICAL_BASELINE.track_stat(empirical_track("subordinate_statute"))
        self.assertEqual((subordinate.count, subordinate.accepted), (1418, 194))
        administrative = EMPIRICAL_BASELINE.track_stat(empirical_track("administrative_rule"))
        self.assertEqual((administrative.count, administrative.accepted), (428, 61))

    def test_prior_mean_matches_the_reported_rate(self) -> None:
        for track in EMPIRICAL_TRACKS:
            prior = acceptance_prior(track.key)
            stat = EMPIRICAL_BASELINE.track_stat(track)
            self.assertAlmostEqual(prior.probability.mean(), stat.acceptance_rate, places=4)
            self.assertTrue(prior.source.strip())

    def test_prior_handles_a_zero_acceptance_row(self) -> None:
        # The National Court Administration accepted 0 of 36 proposals; a beta
        # prior must stay inside (0, 1) rather than becoming degenerate.
        self.assertEqual(EMPIRICAL_BASELINE.ministries.row("ncoa").accepted, 0)
        prior = prior_from_counts(0, 36)
        self.assertGreater(prior.probability.mean(), 0.0)
        self.assertLess(prior.probability.mean(), 0.03)
        rng = random.Random(3)
        samples = [prior.probability.sample(rng) for _ in range(200)]
        self.assertTrue(all(0.0 <= value <= 1.0 for value in samples))

    def test_prior_from_counts_matches_the_rate(self) -> None:
        prior = prior_from_counts(143, 1131)
        self.assertAlmostEqual(prior.probability.mean(), 143 / 1131, places=4)

    def test_outcome_mix_is_a_distribution(self) -> None:
        mix = dict(outcome_mix())
        self.assertNotIn("accepted", mix)
        self.assertAlmostEqual(sum(mix.values()), 1.0, places=6)
        self.assertIn("rejected_hard", mix)
        self.assertIn("delayed", mix)

    def test_unknown_track_is_reported_with_options(self) -> None:
        with self.assertRaises(KeyError) as context:
            empirical_track("ordinance")
        self.assertIn("statute", str(context.exception))

    def test_baseline_summary_is_json_ready(self) -> None:
        payload = baseline_summary()
        json.dumps(payload)
        self.assertEqual(payload["baseline"]["sample_size"], 3091)
        self.assertEqual(len(payload["tracks"]), 3)
        self.assertIn("logit_effects", payload["baseline"])
        self.assertIn("joint_tests", payload["baseline"])

    def test_logit_effects_are_transcribed_with_their_significance(self) -> None:
        effects = EMPIRICAL_BASELINE.logit_effects
        self.assertGreaterEqual(len(effects), 14)
        for effect in effects:
            self.assertGreater(effect.odds_ratio, 0.0, effect.outcome_key)
            self.assertTrue(effect.p_text.strip(), effect.outcome_key)
            self.assertTrue(effect.reference.strip(), effect.outcome_key)
        significant = {effect.outcome_key for effect in effects if effect.significant}
        self.assertIn("ministry:mcst", significant)
        self.assertIn("policy_area:transport", significant)
        self.assertNotIn("ministry:mohw", significant)

    def test_legal_form_is_not_significant(self) -> None:
        # H5 was rejected: the legal-form gradient is descriptive only, and the
        # dataset must say so rather than implying the tracks are separable.
        legal_form = [
            test for test in EMPIRICAL_BASELINE.joint_tests if test.term == "legal_form"
        ]
        self.assertEqual(len(legal_form), 2)
        for test in legal_form:
            self.assertFalse(test.significant)
        self.assertEqual(dict(EMPIRICAL_BASELINE.model_fit)["N"], "3,091")

    def test_acceptance_prior_rejects_a_bad_mix(self) -> None:
        with self.assertRaises(ValueError):
            AcceptancePrior(probability=beta(0.13, 100), outcome_mix=(("a", 0.5),))

    def test_acceptance_prior_needs_a_source_in_a_scenario(self) -> None:
        prior = AcceptancePrior(probability=beta(0.13, 100), outcome_mix=())
        with self.assertRaises(ValueError):
            PolicyAlternative(
                key="unsourced",
                name="Unsourced",
                summary="",
                mechanism="",
                admin_burden=constant(1.0),
                profiles=tuple(
                    StakeholderProfile(
                        stakeholder=stakeholder,
                        annual_benefit=constant(1.0),
                        compliance_rate=constant(1.0),
                    )
                    for stakeholder in Stakeholder
                ),
                acceptance=prior,
            )


class EmpiricalSimulationTests(unittest.TestCase):
    """The empirical preset must behave like the priors say it should."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.scenario = EMPIRICAL_3091
        cls.config = SimulationConfig(runs=3000, seed=424242)
        cls.result = simulate_scenario(cls.scenario, cls.config)

    def test_scenario_is_registered_and_flagged_empirical(self) -> None:
        self.assertIs(get_scenario("empirical_3091"), self.scenario)
        self.assertTrue(self.scenario.is_empirical)
        self.assertFalse(get_scenario("sandbox_pilot").is_empirical)

    def test_baseline_is_a_zero_status_quo(self) -> None:
        baseline = self.result.baseline
        self.assertFalse(baseline.has_acceptance)
        self.assertEqual(baseline.npv.mean, 0.0)
        self.assertEqual(baseline.npv.high, 0.0)

    def test_each_track_carries_an_empirical_prior(self) -> None:
        for key in self.scenario.reform_keys:
            alternative = self.result.alternative(key)
            self.assertTrue(alternative.has_acceptance, key)
            prior = acceptance_prior(key)
            self.assertAlmostEqual(
                alternative.acceptance_prior, prior.probability.mean(), places=9
            )

    def test_simulated_acceptance_matches_the_prior(self) -> None:
        for key in self.scenario.reform_keys:
            alternative = self.result.alternative(key)
            realised = alternative.realised_acceptance
            assert realised is not None
            self.assertAlmostEqual(realised.mean, alternative.acceptance_prior, delta=0.003)
            self.assertLess(realised.low, realised.mean)
            self.assertGreater(realised.high, realised.mean)

    def test_outcome_shares_partition_the_runs(self) -> None:
        for key in self.scenario.reform_keys:
            shares = self.result.alternative(key).outcome_shares
            assert shares is not None
            self.assertAlmostEqual(sum(shares.values()), 1.0, places=6)
            self.assertGreater(shares["accepted"], 0.0)
            self.assertGreater(shares["rejected_hard"], shares["delayed"])

    def test_rejected_runs_change_nothing(self) -> None:
        alternative = self.result.alternative("statute")
        shares = alternative.outcome_shares or {}
        zeros = sum(1 for value in alternative.npv_samples if value == 0.0)
        expected = self.config.runs * (1.0 - shares.get("accepted", 0.0))
        self.assertAlmostEqual(zeros, expected, delta=2)

    def test_expected_npv_is_the_acceptance_weighted_reform_npv(self) -> None:
        for key in self.scenario.reform_keys:
            alternative = self.result.alternative(key)
            shares = alternative.outcome_shares or {}
            accepted = [value for value in alternative.npv_samples if value != 0.0]
            self.assertTrue(accepted)
            conditional_mean = sum(accepted) / len(accepted)
            self.assertAlmostEqual(
                alternative.npv.mean,
                conditional_mean * shares["accepted"],
                delta=1e-9,
            )

    def test_acceptance_ordering_follows_the_reported_rates(self) -> None:
        statute = self.result.alternative("statute").acceptance_prior
        administrative = self.result.alternative("administrative_rule").acceptance_prior
        assert statute is not None and administrative is not None
        self.assertLess(statute, administrative)
        self.assertGreater(self.result.alternative("administrative_rule").npv.mean, 0)

    def test_empirical_run_is_reproducible(self) -> None:
        repeat = simulate_scenario(self.scenario, SimulationConfig(runs=300, seed=424242))
        reference = simulate_scenario(self.scenario, SimulationConfig(runs=300, seed=424242))
        for key in repeat.order:
            self.assertAlmostEqual(
                repeat.alternative(key).npv.mean,
                reference.alternative(key).npv.mean,
                places=12,
            )


class EmpiricalReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = simulate_scenario(EMPIRICAL_3091, SimulationConfig(runs=400, seed=99))

    def test_html_shows_the_baseline_banner(self) -> None:
        document = render_html([self.result])
        self.assertIn("3,091건 실증 기준선", document)
        self.assertIn("13.26%", document)
        self.assertIn("49.63%", document)
        self.assertIn("12.64%", document)
        self.assertIn("이기영", document)

    def test_html_has_the_acceptance_card(self) -> None:
        document = render_html([self.result])
        self.assertIn("수용·반려·지연 리스크", document)
        self.assertIn("Prior overlap", document)
        self.assertIn("empirical-baseline", document)

    def test_illustrative_report_has_no_banner(self) -> None:
        illustrative = simulate_scenario(
            get_scenario("sandbox_pilot"), SimulationConfig(runs=80, seed=2)
        )
        document = render_html([illustrative])
        self.assertNotIn("3,091건 실증 기준선", document)
        self.assertTrue(document.startswith("<!doctype html>"))

    def test_terminal_report_states_the_baseline(self) -> None:
        text = render_terminal(self.result, color=False)
        self.assertIn("Empirical acceptance", text)
        self.assertIn("baseline 13.26%", text)
        self.assertIn("rejection mix", text)

    def test_json_carries_the_baseline(self) -> None:
        payload = json.loads(render_json([self.result]))
        self.assertEqual(payload["format_version"], 2)
        baseline = payload["empirical_baseline"]["baseline"]
        self.assertEqual(baseline["sample_size"], 3091)
        alternative = payload["scenarios"][0]["alternatives"][1]
        self.assertIsNotNone(alternative["acceptance"])
        self.assertGreater(alternative["acceptance"]["prior_mean"], 0.0)


class ConfidentialityTests(unittest.TestCase):
    """Guard rails: no contact details, and empirical numbers must be cited."""

    EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
    PHONE = re.compile(r"\b01[016789][-\s]?\d{3,4}[-\s]?\d{4}\b")

    def test_sources_contain_no_contact_details(self) -> None:
        for path in sorted(PACKAGE_DIR.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(self.EMAIL.search(text), f"email-like string in {path.name}")
            self.assertIsNone(self.PHONE.search(text), f"phone-like string in {path.name}")

    def test_empirical_statistics_carry_their_source(self) -> None:
        self.assertIn("이기영", EMPIRICAL_BASELINE.citation)
        self.assertIn("2026", EMPIRICAL_BASELINE.citation)
        self.assertTrue(EMPIRICAL_BASELINE.citation_en.strip())
        for track in EMPIRICAL_TRACKS:
            prior = EMPIRICAL_BASELINE.track_prior(track)
            self.assertIn("이기영", prior.source)

    def test_report_has_no_personal_identifiers(self) -> None:
        result = simulate_scenario(get_scenario("local_business_reform"), SimulationConfig(runs=50))
        document = render_html([result])
        self.assertIsNone(self.EMAIL.search(document))
        self.assertIsNone(self.PHONE.search(document))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
