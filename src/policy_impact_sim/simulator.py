"""Monte Carlo simulation engine.

The engine draws uncertain parameters for every alternative, computes the
discounted cash-flow profile of each stakeholder group, and reports
distributions rather than single numbers: a mean, a percentile confidence
interval, and the probability that an option beats the status quo.

Runs are *paired*: one macro shock is drawn per iteration and reused across all
alternatives in the scenario, so alternatives are compared under the same
economic weather.  This keeps the uncertainty of the ranking honest while making
the incremental comparison sharper.

Model mechanics (also summarised in the README):

* ``annual_benefit * macro * phase_in * realisation`` where ``realisation`` is
  the group's compliance rate, unless the profile sets
  ``benefit_scales_with_compliance=False`` (for example incumbency rents, which
  do not depend on the incumbent's own adherence).
* ``annual_cost * macro * phase_in`` -- recurring costs are committed once the
  regime exists and are not avoided by non-compliance.
* ``admin_burden * macro * phase_in`` -- the regulator's cost of running the
  regime; reported separately and counted as a cost to society.
* Conflict events are Bernoulli draws per stakeholder per year, with the annual
  probability conditioned on the phase-in; the cost of an event is drawn from a
  heavy-tailed distribution.
* When an alternative carries an :class:`~policy_impact_sim.models.AcceptancePrior`
  (an empirical prior that the proposal is accepted at all), one acceptance draw
  is made per run *before* the money flows.  A rejected run changes nothing: all
  benefits, costs, administrative burden and conflict are zero, and the run is
  labelled with the rejection type (수용곤란, 중장기검토, 기시행, ...) drawn from
  the prior's outcome mix.  Expected NPV is therefore the reform's NPV weighted
  by the empirical probability of acceptance.
* Net present value discounts years ``1..horizon`` at ``discount_rate``; setup
  costs fall in year 0 and are not discounted.
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from .models import (
    PolicyAlternative,
    PolicyScenario,
    Stakeholder,
)

__all__ = [
    "SimulationConfig",
    "Estimate",
    "IncrementalResult",
    "StakeholderResult",
    "AlternativeResult",
    "ScenarioResult",
    "simulate_scenario",
    "simulate_scenarios",
    "percentile",
    "summarise",
    "histogram",
]


# ---------------------------------------------------------------------------
# configuration and summary statistics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SimulationConfig:
    """How many iterations to run and how to discount them."""

    runs: int = 2000
    seed: int = 20261206
    discount_rate: float = 0.045
    confidence_level: float = 0.95
    horizon: int | None = None

    def __post_init__(self) -> None:
        if self.runs < 10:
            raise ValueError("runs must be at least 10")
        if not 0.0 <= self.discount_rate < 1.0:
            raise ValueError("discount_rate must lie in [0, 1)")
        if not 0.5 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must lie in (0.5, 1)")
        if self.horizon is not None and self.horizon < 1:
            raise ValueError("horizon must be at least 1 year")

    def horizon_for(self, scenario: PolicyScenario) -> int:
        """Evaluation horizon, defaulting to the scenario's own."""
        return self.horizon if self.horizon is not None else scenario.horizon

    def discount_factors(self, horizon: int) -> tuple[float, ...]:
        """Discount factors for years 1..horizon (index 0 is year 1)."""
        rate = self.discount_rate
        return tuple(1.0 / (1.0 + rate) ** year for year in range(1, horizon + 1))


@dataclass(frozen=True)
class Estimate:
    """Summary of a simulated quantity."""

    mean: float
    median: float
    low: float
    high: float
    stdev: float
    count: int

    @property
    def half_width(self) -> float:
        return (self.high - self.low) / 2.0

    def as_dict(self, digits: int = 3) -> dict[str, Any]:
        return {
            "mean": round(self.mean, digits),
            "median": round(self.median, digits),
            "low": round(self.low, digits),
            "high": round(self.high, digits),
            "stdev": round(self.stdev, digits),
            "count": self.count,
        }


def percentile(sorted_values: Sequence[float], fraction: float) -> float:
    """Linear-interpolated percentile of an already sorted sequence."""
    if not sorted_values:
        raise ValueError("percentile of an empty sequence")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must lie in [0, 1]")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[int(position)])
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def summarise(values: Sequence[float], confidence_level: float = 0.95) -> Estimate:
    """Mean, median, standard deviation and a percentile confidence interval."""
    if not values:
        raise ValueError("cannot summarise an empty sample")
    ordered = sorted(float(value) for value in values)
    count = len(ordered)
    mean = sum(ordered) / count
    if count > 1:
        variance = sum((value - mean) ** 2 for value in ordered) / (count - 1)
        stdev = math.sqrt(variance)
    else:
        stdev = 0.0
    tail = (1.0 - confidence_level) / 2.0
    return Estimate(
        mean=mean,
        median=percentile(ordered, 0.5),
        low=percentile(ordered, tail),
        high=percentile(ordered, 1.0 - tail),
        stdev=stdev,
        count=count,
    )


def histogram(samples: Sequence[float], bins: int = 24) -> tuple[tuple[float, float, int], ...]:
    """Bin ``samples`` into equal-width intervals as ``(start, end, count)``."""
    if bins < 1:
        raise ValueError("bins must be at least 1")
    if not samples:
        return ()
    low = min(samples)
    high = max(samples)
    if high <= low:
        return ((low, high, len(samples)),)
    width = (high - low) / bins
    counts = [0] * bins
    for value in samples:
        index = int((value - low) / width)
        if index >= bins:  # the maximum falls into the last bin
            index = bins - 1
        counts[index] += 1
    return tuple((low + i * width, low + (i + 1) * width, counts[i]) for i in range(bins))


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IncrementalResult:
    """Paired comparison of an alternative against the baseline."""

    baseline_key: str
    delta: Estimate
    prob_better: float

    def as_dict(self, digits: int = 3) -> dict[str, Any]:
        return {
            "baseline_key": self.baseline_key,
            "prob_better": round(self.prob_better, 4),
            "delta": self.delta.as_dict(digits),
        }


@dataclass(frozen=True)
class StakeholderResult:
    """One group's simulated position under one alternative."""

    stakeholder: Stakeholder
    benefit_pv: Estimate
    cost_pv: Estimate
    conflict_cost_pv: Estimate
    welfare_pv: Estimate
    compliance: Estimate
    conflict_probability: float
    welfare_weight: float

    @property
    def label(self) -> str:
        return self.stakeholder.label

    def as_dict(self, digits: int = 3) -> dict[str, Any]:
        return {
            "label": self.label,
            "benefit_pv": self.benefit_pv.as_dict(digits),
            "cost_pv": self.cost_pv.as_dict(digits),
            "conflict_cost_pv": self.conflict_cost_pv.as_dict(digits),
            "welfare_pv": self.welfare_pv.as_dict(digits),
            "compliance": self.compliance.as_dict(digits),
            "conflict_probability": round(self.conflict_probability, 4),
            "welfare_weight": self.welfare_weight,
        }


@dataclass(frozen=True)
class AlternativeResult:
    """Everything the report needs about one policy alternative."""

    key: str
    name: str
    summary: str
    mechanism: str
    npv: Estimate
    npv_samples: tuple[float, ...]
    prob_positive: float
    prob_best: float
    annual_net_benefit: tuple[float, ...]
    stakeholders: Mapping[str, StakeholderResult]
    admin_burden_pv: Estimate
    admin_burden_per_entity_year: float
    """Levelised annual administrative cost per regulated entity, in the
    scenario's currency unit (the HTML report prints it in thousands of it)."""
    overall_compliance: Estimate
    conflict_probability_at_least_one: float
    expected_conflict_cost_pv: Estimate
    benefit_cost_ratio: float
    worst_off_stakeholder: str
    incremental: IncrementalResult | None = None
    acceptance_prior: float | None = None
    """Mean of the acceptance prior (analytic, not simulated); ``None`` when the
    alternative is treated as certain to be implemented."""
    realised_acceptance: Estimate | None = None
    """Simulated share of runs in which the proposal was accepted."""
    outcome_shares: Mapping[str, float] | None = None
    """Simulated share of runs by outcome label, including ``accepted``."""
    acceptance_samples: tuple[float, ...] | None = None
    """Acceptance probability drawn in each run, in run order."""

    @property
    def has_acceptance(self) -> bool:
        return self.acceptance_prior is not None

    @property
    def worst_off_label(self) -> str:
        result = self.stakeholders.get(self.worst_off_stakeholder)
        return result.label if result else self.worst_off_stakeholder

    def stakeholder(self, key: Stakeholder | str) -> StakeholderResult:
        return self.stakeholders[Stakeholder(key).value]

    def histogram(self, bins: int = 24) -> tuple[tuple[float, float, int], ...]:
        return histogram(self.npv_samples, bins)

    def as_dict(self, digits: int = 3) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "summary": self.summary,
            "mechanism": self.mechanism,
            "npv": self.npv.as_dict(digits),
            "prob_positive": round(self.prob_positive, 4),
            "prob_best": round(self.prob_best, 4),
            "annual_net_benefit": [round(value, digits) for value in self.annual_net_benefit],
            "admin_burden_pv": self.admin_burden_pv.as_dict(digits),
            "admin_burden_per_entity_year": round(self.admin_burden_per_entity_year, digits),
            "overall_compliance": self.overall_compliance.as_dict(digits),
            "conflict_probability_at_least_one": round(
                self.conflict_probability_at_least_one, 4
            ),
            "expected_conflict_cost_pv": self.expected_conflict_cost_pv.as_dict(digits),
            "benefit_cost_ratio": (
                round(self.benefit_cost_ratio, digits)
                if math.isfinite(self.benefit_cost_ratio)
                else None
            ),
            "worst_off_stakeholder": self.worst_off_stakeholder,
            "stakeholders": {
                name: value.as_dict(digits) for name, value in self.stakeholders.items()
            },
            "incremental": self.incremental.as_dict(digits) if self.incremental else None,
            "acceptance": (
                {
                    "prior_mean": round(self.acceptance_prior, 6),
                    "simulated": (
                        self.realised_acceptance.as_dict(4)
                        if self.realised_acceptance
                        else None
                    ),
                    "outcome_shares": (
                        {key: round(share, 4) for key, share in self.outcome_shares.items()}
                        if self.outcome_shares
                        else None
                    ),
                }
                if self.acceptance_prior is not None
                else None
            ),
        }


@dataclass(frozen=True)
class ScenarioResult:
    """The full simulation output for one scenario."""

    scenario: PolicyScenario
    config: SimulationConfig
    alternatives: Mapping[str, AlternativeResult]
    order: tuple[str, ...]
    generated_at: datetime
    elapsed_seconds: float = 0.0

    @property
    def baseline_key(self) -> str:
        return self.scenario.baseline_key

    @property
    def baseline(self) -> AlternativeResult:
        return self.alternatives[self.baseline_key]

    def alternative(self, key: str) -> AlternativeResult:
        return self.alternatives[key]

    @property
    def ranking(self) -> tuple[AlternativeResult, ...]:
        """Alternatives ordered by mean NPV, best first."""
        return tuple(sorted(self.alternatives.values(), key=lambda alt: alt.npv.mean, reverse=True))

    @property
    def best(self) -> AlternativeResult:
        return self.ranking[0]

    def as_dict(self, digits: int = 3) -> dict[str, Any]:
        return {
            "scenario": {
                "key": self.scenario.key,
                "title": self.scenario.title,
                "summary": self.scenario.summary,
                "jurisdiction": self.scenario.jurisdiction,
                "regulated_entities": self.scenario.regulated_entities,
                "horizon": self.config.horizon_for(self.scenario),
                "unit_label": self.scenario.unit_label,
                "baseline_key": self.baseline_key,
            },
            "config": {
                "runs": self.config.runs,
                "seed": self.config.seed,
                "discount_rate": self.config.discount_rate,
                "confidence_level": self.config.confidence_level,
            },
            "generated_at": self.generated_at.isoformat(),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "alternatives": [self.alternatives[key].as_dict(digits) for key in self.order],
        }


# ---------------------------------------------------------------------------
# the engine
# ---------------------------------------------------------------------------
@dataclass
class _RunOutcome:
    """One iteration of one alternative."""

    npv: float
    welfare: dict[str, float]
    benefits: dict[str, float]
    costs: dict[str, float]
    conflict_costs: dict[str, float]
    compliance: dict[str, float]
    admin_pv: float
    setup_total: float
    conflict_event: bool
    annual_net: tuple[float, ...]
    total_benefit_pv: float
    total_cost_pv: float
    acceptance: float | None = None
    outcome: str = "accepted"


def _zero_outcome(
    scenario: PolicyScenario,
    alternative: PolicyAlternative,
    config: SimulationConfig,
    probability: float,
    outcome: str,
) -> _RunOutcome:
    """A run in which the proposal was not accepted: nothing changes."""
    horizon = config.horizon_for(scenario)
    zeros = {profile.stakeholder.value: 0.0 for profile in alternative.profiles}
    return _RunOutcome(
        npv=0.0,
        welfare=dict(zeros),
        benefits=dict(zeros),
        costs=dict(zeros),
        conflict_costs=dict(zeros),
        compliance=dict(zeros),
        admin_pv=0.0,
        setup_total=0.0,
        conflict_event=False,
        annual_net=tuple([0.0] * horizon),
        total_benefit_pv=0.0,
        total_cost_pv=0.0,
        acceptance=probability,
        outcome=outcome,
    )


def _simulate_run(
    scenario: PolicyScenario,
    alternative: PolicyAlternative,
    config: SimulationConfig,
    rng: random.Random,
    macro: float,
) -> _RunOutcome:
    horizon = config.horizon_for(scenario)
    factors = config.discount_factors(horizon)

    acceptance = None
    outcome = "accepted"
    if alternative.acceptance is not None:
        acceptance, outcome = alternative.acceptance.draw(rng)
        if outcome != "accepted":
            return _zero_outcome(scenario, alternative, config, acceptance, outcome)

    benefits: dict[str, float] = {}
    costs: dict[str, float] = {}
    welfare: dict[str, float] = {}
    compliance: dict[str, float] = {}
    conflict_costs: dict[str, float] = {}
    annual_net = [0.0] * horizon
    setup_total = 0.0
    conflict_event = False

    for profile in alternative.profiles:
        name = profile.stakeholder.value
        benefit_draw = profile.annual_benefit.sample(rng)
        cost_draw = profile.annual_cost.sample(rng) if profile.annual_cost else 0.0
        setup_draw = profile.setup_cost.sample(rng)
        setup_total += setup_draw
        rate = min(1.0, max(0.0, profile.compliance_rate.sample(rng)))
        conflict_probability = (
            min(1.0, max(0.0, profile.conflict.probability.sample(rng)))
            if profile.conflict
            else 0.0
        )
        realisation = rate if profile.benefit_scales_with_compliance else 1.0

        benefit_pv = 0.0
        cost_pv = 0.0
        conflict_pv = 0.0
        for index, discount in enumerate(factors):
            phase = alternative.phase_factor(index + 1, horizon)
            shock = macro * phase
            benefit = benefit_draw * shock * realisation
            cost = cost_draw * shock
            benefit_pv += benefit * discount
            cost_pv += cost * discount
            annual_net[index] += benefit - cost
            if profile.conflict:
                # Conflict becomes more likely once the policy actually bites.
                probability = conflict_probability * (0.5 + 0.5 * phase)
                if rng.random() < probability:
                    conflict_event = True
                    event_cost = profile.conflict.cost_if_triggered.sample(rng)
                    conflict_pv += event_cost * discount
                    annual_net[index] -= event_cost

        benefits[name] = benefit_pv
        costs[name] = cost_pv
        conflict_costs[name] = conflict_pv
        compliance[name] = rate
        welfare[name] = benefit_pv - cost_pv - conflict_pv - setup_draw

    admin_draw = alternative.admin_burden.sample(rng)
    admin_pv = 0.0
    for index, discount in enumerate(factors):
        phase = alternative.phase_factor(index + 1, horizon)
        flow = admin_draw * macro * phase
        admin_pv += flow * discount
        annual_net[index] -= flow

    total_benefit_pv = sum(benefits.values())
    total_cost_pv = (
        sum(costs.values())
        + admin_pv
        + sum(conflict_costs.values())
        + setup_total
    )
    return _RunOutcome(
        npv=total_benefit_pv - total_cost_pv,
        welfare=welfare,
        benefits=benefits,
        costs=costs,
        conflict_costs=conflict_costs,
        compliance=compliance,
        admin_pv=admin_pv,
        setup_total=setup_total,
        conflict_event=conflict_event,
        annual_net=tuple(annual_net),
        total_benefit_pv=total_benefit_pv,
        total_cost_pv=total_cost_pv,
        acceptance=acceptance,
        outcome=outcome,
    )


def _weighted_compliance(
    alternative: PolicyAlternative, compliance: Mapping[str, float]
) -> float:
    """Benefit-weighted compliance across non-regulator stakeholders."""
    weights = [
        (profile.annual_benefit.mean(), compliance[profile.stakeholder.value])
        for profile in alternative.profiles
        if profile.stakeholder is not Stakeholder.REGULATOR
        and profile.annual_benefit.mean() > 0
    ]
    denominator = sum(weight for weight, _ in weights)
    if denominator <= 0:
        return 0.0
    return sum(weight * rate for weight, rate in weights) / denominator


def simulate_scenario(
    scenario: PolicyScenario,
    config: SimulationConfig | None = None,
) -> ScenarioResult:
    """Run the Monte Carlo simulation for one scenario."""
    config = config or SimulationConfig()
    horizon = config.horizon_for(scenario)
    confidence = config.confidence_level
    rng = random.Random(config.seed)
    started = time.perf_counter()
    generated_at = datetime.now(timezone.utc)

    alternatives = list(scenario.alternatives)
    keys = [alt.key for alt in alternatives]
    runs: list[dict[str, _RunOutcome]] = []
    best_counts = {key: 0.0 for key in keys}

    for _ in range(config.runs):
        # One macro shock shared by every alternative: paired comparison.
        macro = max(0.0, rng.gauss(1.0, scenario.macro_uncertainty))
        outcomes = {
            alt.key: _simulate_run(scenario, alt, config, rng, macro) for alt in alternatives
        }
        runs.append(outcomes)
        best_value = max(outcome.npv for outcome in outcomes.values())
        winners = [
            key for key, outcome in outcomes.items() if outcome.npv >= best_value - 1e-9
        ]
        share = 1.0 / len(winners)
        for key in winners:
            best_counts[key] += share

    discount_sum = sum(config.discount_factors(horizon))

    results: dict[str, AlternativeResult] = {}
    for alternative in alternatives:
        key = alternative.key
        npv_samples = [run[key].npv for run in runs]
        admin_samples = [run[key].admin_pv for run in runs]

        stakeholders: dict[str, StakeholderResult] = {}
        for profile in alternative.profiles:
            name = profile.stakeholder.value
            stakeholders[name] = StakeholderResult(
                stakeholder=profile.stakeholder,
                benefit_pv=summarise([run[key].benefits[name] for run in runs], confidence),
                cost_pv=summarise([run[key].costs[name] for run in runs], confidence),
                conflict_cost_pv=summarise(
                    [run[key].conflict_costs[name] for run in runs], confidence
                ),
                welfare_pv=summarise([run[key].welfare[name] for run in runs], confidence),
                compliance=summarise([run[key].compliance[name] for run in runs], confidence),
                conflict_probability=(
                    profile.conflict.probability.mean() if profile.conflict else 0.0
                ),
                welfare_weight=profile.welfare_weight,
            )

        annual_net = [
            sum(run[key].annual_net[index] for run in runs) / config.runs
            for index in range(horizon)
        ]
        total_benefit = [run[key].total_benefit_pv for run in runs]
        total_cost = [run[key].total_cost_pv for run in runs]
        total_benefit_mean = sum(total_benefit) / config.runs
        total_cost_mean = sum(total_cost) / config.runs
        ratio = total_benefit_mean / total_cost_mean if total_cost_mean > 0 else math.inf

        worst = min(stakeholders.values(), key=lambda item: item.welfare_pv.mean)

        realised_acceptance: Estimate | None = None
        outcome_shares: dict[str, float] | None = None
        acceptance_samples: tuple[float, ...] | None = None
        if alternative.acceptance is not None:
            acceptance_samples = tuple(
                run[key].acceptance for run in runs if run[key].acceptance is not None
            )
            # The prior's own spread, not the 0/1 acceptance flag: the question is
            # "how sure are we about the acceptance probability?", and a 0/1 sample
            # would answer it with a [0%, 100%] interval.
            realised_acceptance = summarise(acceptance_samples, confidence)
            counts = Counter(run[key].outcome for run in runs)
            labels = ["accepted"] + [
                name for name, _ in alternative.acceptance.outcome_mix if name != "accepted"
            ]
            outcome_shares = {name: counts.get(name, 0) / config.runs for name in labels}

        results[key] = AlternativeResult(
            key=key,
            name=alternative.name,
            summary=alternative.summary,
            mechanism=alternative.mechanism,
            npv=summarise(npv_samples, confidence),
            npv_samples=tuple(npv_samples),
            prob_positive=sum(1 for value in npv_samples if value > 0) / config.runs,
            prob_best=best_counts[key] / config.runs,
            annual_net_benefit=tuple(annual_net),
            stakeholders=stakeholders,
            admin_burden_pv=summarise(admin_samples, confidence),
            admin_burden_per_entity_year=(
                sum(admin_samples) / config.runs / discount_sum / scenario.regulated_entities
            ),
            overall_compliance=summarise(
                [_weighted_compliance(alternative, run[key].compliance) for run in runs],
                confidence,
            ),
            conflict_probability_at_least_one=(
                sum(1 for run in runs if run[key].conflict_event) / config.runs
            ),
            expected_conflict_cost_pv=summarise(
                [sum(run[key].conflict_costs.values()) for run in runs], confidence
            ),
            benefit_cost_ratio=ratio,
            worst_off_stakeholder=worst.stakeholder.value,
            incremental=None,
            acceptance_prior=(
                alternative.acceptance.probability.mean()
                if alternative.acceptance is not None
                else None
            ),
            realised_acceptance=realised_acceptance,
            outcome_shares=outcome_shares,
            acceptance_samples=acceptance_samples,
        )

    baseline_samples = results[scenario.baseline_key].npv_samples
    for alternative in alternatives:
        if alternative.key == scenario.baseline_key:
            continue
        result = results[alternative.key]
        deltas = [value - base for value, base in zip(result.npv_samples, baseline_samples, strict=True)]
        results[alternative.key] = replace(
            result,
            incremental=IncrementalResult(
                baseline_key=scenario.baseline_key,
                delta=summarise(deltas, confidence),
                prob_better=sum(1 for value in deltas if value > 0) / config.runs,
            ),
        )

    elapsed = time.perf_counter() - started
    order = tuple(alt.key for alt in alternatives)
    return ScenarioResult(
        scenario=scenario,
        config=config,
        alternatives=results,
        order=order,
        generated_at=generated_at,
        elapsed_seconds=elapsed,
    )


def simulate_scenarios(
    scenarios: Sequence[PolicyScenario],
    config: SimulationConfig | None = None,
) -> tuple[ScenarioResult, ...]:
    """Simulate several scenarios with the same configuration."""
    config = config or SimulationConfig()
    return tuple(simulate_scenario(scenario, config) for scenario in scenarios)
