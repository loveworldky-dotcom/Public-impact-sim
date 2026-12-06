"""Data model for :mod:`policy_impact_sim`.

The model describes a policy problem as a *scenario*: a jurisdiction, a stock of
regulated entities, and a set of mutually exclusive *policy alternatives* (the
status quo plus one or more reforms).  Every alternative is described from the
point of view of four stakeholder groups -- business, small and medium-sized
enterprises (SMEs), citizens, and the regulator -- using uncertain parameters
expressed as probability distributions rather than point estimates.

Units and conventions
---------------------
* Monetary values are expressed **per year**, in the scenario's currency unit
  (by default billions of Korean won, ``KRW bn``).  Year 0 is "today"; flows
  occur in years ``1 .. horizon``.
* ``annual_benefit`` is the gross benefit the group would receive in a year if
  the policy were fully realised *for that group* (see
  ``benefit_scales_with_compliance``).
* ``annual_cost`` is the recurring cost the group carries (compliance,
  systems, staffing).  Costs are treated as committed once the regime is in
  place and are therefore **not** reduced by non-compliance.
* ``admin_burden`` on an alternative is the regulator's annual cost of running
  the regime (permits, inspections, IT, casework).  It is kept on the
  alternative rather than on the regulator's profile so that a single number per
  alternative can be reported and compared.
* Benefit and cost values are illustrative, expert-elicited inputs for
  demonstration, not official statistics, and carry no legal authority.  The
  exception is an :class:`AcceptancePrior`, whose counts come from a cited
  published study (see :mod:`policy_impact_sim.empirical_priors`).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum

__all__ = [
    "DistributionKind",
    "Distribution",
    "constant",
    "uniform",
    "normal",
    "triangular",
    "lognormal",
    "beta",
    "AcceptancePrior",
    "Stakeholder",
    "ConflictProfile",
    "StakeholderProfile",
    "PolicyAlternative",
    "PolicyScenario",
]


class DistributionKind(str, Enum):
    """Supported parametric families for uncertain inputs."""

    CONSTANT = "constant"
    UNIFORM = "uniform"
    NORMAL = "normal"
    TRIANGULAR = "triangular"
    LOGNORMAL = "lognormal"
    BETA = "beta"


@dataclass(frozen=True)
class Distribution:
    """A parametric distribution sampled with :class:`random.Random`.

    Parameters by kind (``params``):

    ============ ==========================================================
    kind         params
    ============ ==========================================================
    constant     ``(value,)``
    uniform      ``(low, high)``
    normal       ``(mean, sd)``  -- truncated at zero when sampled
    triangular   ``(low, mode, high)``
    lognormal    ``(median, sigma)``
    beta         ``(mean, concentration)`` with ``0 < mean < 1``
    ============ ==========================================================
    """

    kind: DistributionKind
    params: tuple[float, ...]

    def __post_init__(self) -> None:
        if isinstance(self.kind, str):
            object.__setattr__(self, "kind", DistributionKind(self.kind))
        if not self.params:
            raise ValueError("Distribution requires at least one parameter")
        values = tuple(float(p) for p in self.params)
        for value in values:
            if not math.isfinite(value):
                raise ValueError(f"Distribution parameters must be finite: {values!r}")
        object.__setattr__(self, "params", values)

        kind = self.kind
        if kind is DistributionKind.CONSTANT:
            _require_shape(kind, values, 1)
        elif kind is DistributionKind.UNIFORM:
            _require_shape(kind, values, 2)
            if values[0] > values[1]:
                raise ValueError(f"uniform: low > high in {values!r}")
        elif kind is DistributionKind.NORMAL:
            _require_shape(kind, values, 2)
            if values[1] < 0:
                raise ValueError(f"normal: sd must be >= 0 in {values!r}")
        elif kind is DistributionKind.TRIANGULAR:
            _require_shape(kind, values, 3)
            low, mode, high = values
            if not low <= mode <= high:
                raise ValueError(f"triangular: require low <= mode <= high in {values!r}")
        elif kind is DistributionKind.LOGNORMAL:
            _require_shape(kind, values, 2)
            if values[0] <= 0:
                raise ValueError(f"lognormal: median must be > 0 in {values!r}")
            if values[1] < 0:
                raise ValueError(f"lognormal: sigma must be >= 0 in {values!r}")
        elif kind is DistributionKind.BETA:
            _require_shape(kind, values, 2)
            mean, concentration = values
            if not 0.0 < mean < 1.0:
                raise ValueError(f"beta: mean must be in (0, 1) in {values!r}")
            if concentration <= 0:
                raise ValueError(f"beta: concentration must be > 0 in {values!r}")

    # -- sampling ---------------------------------------------------------
    def sample(self, rng: random.Random) -> float:
        """Draw one value from the distribution."""
        kind = self.kind
        p = self.params
        if kind is DistributionKind.CONSTANT:
            return p[0]
        if kind is DistributionKind.UNIFORM:
            return rng.uniform(p[0], p[1])
        if kind is DistributionKind.NORMAL:
            return max(0.0, rng.gauss(p[0], p[1]))
        if kind is DistributionKind.TRIANGULAR:
            return rng.triangular(p[0], p[2], p[1])
        if kind is DistributionKind.LOGNORMAL:
            return p[0] * math.exp(rng.gauss(0.0, p[1]))
        if kind is DistributionKind.BETA:
            mean, concentration = p
            a = mean * concentration
            b = (1.0 - mean) * concentration
            return min(1.0, max(0.0, rng.betavariate(a, b)))
        raise AssertionError(f"unhandled distribution kind: {kind}")  # pragma: no cover

    # -- summaries --------------------------------------------------------
    def mean(self) -> float:
        """Analytic mean of the distribution."""
        kind = self.kind
        p = self.params
        if kind is DistributionKind.CONSTANT:
            return p[0]
        if kind is DistributionKind.UNIFORM:
            return (p[0] + p[1]) / 2.0
        if kind is DistributionKind.NORMAL:
            # Sampling truncates at zero; report the untruncated mean.
            return p[0]
        if kind is DistributionKind.TRIANGULAR:
            return (p[0] + p[1] + p[2]) / 3.0
        if kind is DistributionKind.LOGNORMAL:
            return p[0] * math.exp(p[1] ** 2 / 2.0)
        if kind is DistributionKind.BETA:
            return p[0]
        raise AssertionError(f"unhandled distribution kind: {kind}")  # pragma: no cover

    def describe(self, digits: int = 1) -> str:
        """Short human-readable form, e.g. ``triangular(40/62/95)``."""
        kinds = {
            DistributionKind.CONSTANT: "constant",
            DistributionKind.UNIFORM: "uniform",
            DistributionKind.NORMAL: "normal",
            DistributionKind.TRIANGULAR: "triangular",
            DistributionKind.LOGNORMAL: "lognormal",
            DistributionKind.BETA: "beta",
        }
        body = "/".join(f"{value:,.{digits}f}" for value in self.params)
        return f"{kinds[self.kind]}({body})"


def _require_shape(kind: DistributionKind, values: tuple[float, ...], count: int) -> None:
    if len(values) != count:
        raise ValueError(
            f"{kind.value}: expected {count} parameter(s), got {len(values)}: {values!r}"
        )


# -- convenience constructors ---------------------------------------------
def constant(value: float) -> Distribution:
    """A degenerate distribution, useful for settled inputs."""
    return Distribution(DistributionKind.CONSTANT, (value,))


def uniform(low: float, high: float) -> Distribution:
    """Uniform between ``low`` and ``high``."""
    return Distribution(DistributionKind.UNIFORM, (low, high))


def normal(mean: float, sd: float) -> Distribution:
    """Normal, truncated at zero (monetary values cannot be negative)."""
    return Distribution(DistributionKind.NORMAL, (mean, sd))


def triangular(low: float, mode: float, high: float) -> Distribution:
    """Three-point elicitation: minimum, most likely, maximum."""
    return Distribution(DistributionKind.TRIANGULAR, (low, mode, high))


def lognormal(median: float, sigma: float) -> Distribution:
    """Right-skewed positive distribution, e.g. the cost of a conflict event."""
    return Distribution(DistributionKind.LOGNORMAL, (median, sigma))


def beta(mean: float, concentration: float) -> Distribution:
    """Rate or probability in (0, 1) with the given mean and tightness."""
    return Distribution(DistributionKind.BETA, (mean, concentration))


@dataclass(frozen=True)
class AcceptancePrior:
    """Probability that a proposed reform is accepted, from an empirical baseline.

    ``probability`` is a bounded distribution on [0, 1] -- in practice a Beta
    whose mean and concentration come from reported counts (for example 143
    accepted of 1,131 statute-amendment proposals).  When a run draws "not
    accepted", the proposal changes nothing, and the run is labelled with one of
    the rejection types in ``outcome_mix`` so the report can show what kind of
    failure is more likely.

    ``source`` records where the counts come from.  A prior is only as good as
    its citation: an :class:`AcceptancePrior` without a source is a guess wearing
    a distribution.
    """

    probability: Distribution
    outcome_mix: tuple[tuple[str, float], ...] = ()
    source: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        mean = self.probability.mean()
        if not 0.0 <= mean <= 1.0:
            raise ValueError(f"acceptance probability mean must lie in [0, 1], got {mean}")
        seen: set[str] = set()
        for key, share in self.outcome_mix:
            if not key:
                raise ValueError("outcome_mix keys cannot be empty")
            if key in seen:
                raise ValueError(f"outcome_mix repeats {key!r}")
            seen.add(key)
            if share < 0:
                raise ValueError(f"outcome_mix share for {key!r} cannot be negative")
        if self.outcome_mix:
            total = sum(share for _, share in self.outcome_mix)
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"outcome_mix shares must sum to 1, got {total!r}")

    def mix(self) -> dict[str, float]:
        """Rejection-type shares as a mapping, in declared order."""
        return {key: share for key, share in self.outcome_mix}

    def draw(self, rng: random.Random) -> tuple[float, str]:
        """Draw the acceptance probability and the outcome label for one run."""
        probability = min(1.0, max(0.0, self.probability.sample(rng)))
        if rng.random() < probability:
            return probability, "accepted"
        if not self.outcome_mix:
            return probability, "not_accepted"
        threshold = rng.random()
        cumulative = 0.0
        for key, share in self.outcome_mix:
            cumulative += share
            if threshold <= cumulative:
                return probability, key
        return probability, self.outcome_mix[-1][0]


class Stakeholder(str, Enum):
    """The four stakeholder groups every alternative is assessed for."""

    BUSINESS = "business"
    SME = "sme"
    CITIZENS = "citizens"
    REGULATOR = "regulator"

    @property
    def label(self) -> str:
        return {
            Stakeholder.BUSINESS: "Business",
            Stakeholder.SME: "SMEs",
            Stakeholder.CITIZENS: "Citizens",
            Stakeholder.REGULATOR: "Regulator",
        }[self]

    @property
    def description(self) -> str:
        return {
            Stakeholder.BUSINESS: "Established firms and incumbents",
            Stakeholder.SME: "Small businesses, self-employed, new entrants",
            Stakeholder.CITIZENS: "Households, consumers, residents",
            Stakeholder.REGULATOR: "The implementing agency and its staff",
        }[self]


@dataclass(frozen=True)
class ConflictProfile:
    """Stakeholder conflict: litigation, protest, or political reversal.

    Each year an event occurs with probability ``probability`` (conditioned on
    the policy's phase-in), and if it occurs it costs the group
    ``cost_if_triggered``.  The cost is unbounded above by design: conflict
    losses are heavy-tailed.
    """

    probability: Distribution
    cost_if_triggered: Distribution

    def __post_init__(self) -> None:
        if self.probability.mean() < 0:
            raise ValueError("conflict probability cannot be negative")
        if self.probability.mean() >= 1:
            raise ValueError("conflict probability must be below 1")
        if self.cost_if_triggered.mean() < 0:
            raise ValueError("conflict cost cannot be negative")


@dataclass(frozen=True)
class StakeholderProfile:
    """One stakeholder group's position under one policy alternative."""

    stakeholder: Stakeholder
    annual_benefit: Distribution
    annual_cost: Distribution | None = None
    setup_cost: Distribution = field(default_factory=lambda: constant(0.0))
    compliance_rate: Distribution = field(default_factory=lambda: constant(1.0))
    benefit_scales_with_compliance: bool = True
    conflict: ConflictProfile | None = None
    welfare_weight: float = 1.0
    description: str = ""

    def __post_init__(self) -> None:
        if self.annual_benefit.mean() < 0:
            raise ValueError(f"{self.stakeholder.value}: annual_benefit cannot be negative")
        if self.annual_cost is not None and self.annual_cost.mean() < 0:
            raise ValueError(f"{self.stakeholder.value}: annual_cost cannot be negative")
        if self.setup_cost.mean() < 0:
            raise ValueError(f"{self.stakeholder.value}: setup_cost cannot be negative")
        rate = self.compliance_rate
        if rate.kind not in (
            DistributionKind.CONSTANT,
            DistributionKind.BETA,
            DistributionKind.UNIFORM,
            DistributionKind.TRIANGULAR,
        ):
            raise ValueError(
                f"{self.stakeholder.value}: compliance_rate must be bounded "
                f"(constant, uniform, triangular or beta), got {rate.kind.value}"
            )
        if rate.kind is DistributionKind.BETA:
            if not 0.0 < rate.params[0] < 1.0:
                raise ValueError(
                    f"{self.stakeholder.value}: a beta compliance_rate needs 0 < mean < 1"
                )
        else:
            for value in rate.params:
                if not 0.0 <= value <= 1.0:
                    raise ValueError(
                        f"{self.stakeholder.value}: compliance_rate parameters "
                        "must lie in [0, 1]"
                    )
        if self.welfare_weight < 0:
            raise ValueError(f"{self.stakeholder.value}: welfare_weight cannot be negative")


@dataclass(frozen=True)
class PolicyAlternative:
    """A complete, mutually exclusive policy option for a scenario."""

    key: str
    name: str
    summary: str
    mechanism: str
    admin_burden: Distribution
    profiles: tuple[StakeholderProfile, ...]
    phase_in: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0)
    tags: tuple[str, ...] = ()
    acceptance: AcceptancePrior | None = None
    """Chance that the reform is accepted at all, when the alternative is a
    *proposal* rather than a decision already taken.  ``None`` means the
    alternative is treated as certain to be implemented."""

    def __post_init__(self) -> None:
        if not self.key or not self.key.replace("_", "").isalnum():
            raise ValueError(f"alternative key must be a simple slug: {self.key!r}")
        if not self.profiles:
            raise ValueError(f"alternative {self.key!r} has no stakeholder profiles")
        seen: set[Stakeholder] = set()
        for profile in self.profiles:
            if profile.stakeholder in seen:
                raise ValueError(
                    f"alternative {self.key!r} repeats stakeholder "
                    f"{profile.stakeholder.value!r}"
                )
            seen.add(profile.stakeholder)
        if self.admin_burden.mean() < 0:
            raise ValueError(f"alternative {self.key!r}: admin_burden cannot be negative")
        if not self.phase_in:
            raise ValueError(f"alternative {self.key!r}: phase_in cannot be empty")
        for factor in self.phase_in:
            if not 0.0 <= factor <= 1.0:
                raise ValueError(
                    f"alternative {self.key!r}: phase_in factors must lie in [0, 1]"
                )
        if self.acceptance is not None and not self.acceptance.source:
            raise ValueError(
                f"alternative {self.key!r}: an acceptance prior needs a source; "
                "cite the study the counts come from"
            )

    @property
    def stakeholders(self) -> tuple[Stakeholder, ...]:
        return tuple(profile.stakeholder for profile in self.profiles)

    def profile(self, stakeholder: Stakeholder | str) -> StakeholderProfile:
        """Return the profile for ``stakeholder``."""
        wanted = Stakeholder(stakeholder)
        for profile in self.profiles:
            if profile.stakeholder is wanted:
                return profile
        raise KeyError(f"alternative {self.key!r} has no profile for {wanted.value!r}")

    def phase_factor(self, year: int, horizon: int) -> float:
        """Realisation multiplier for ``year`` (1-based), ramping with phase-in."""
        if year < 1:
            raise ValueError("year must be >= 1")
        index = min(year, len(self.phase_in)) - 1
        return self.phase_in[index]


@dataclass(frozen=True)
class PolicyScenario:
    """A policy decision problem: one jurisdiction, one set of alternatives."""

    key: str
    title: str
    summary: str
    context: str
    jurisdiction: str
    regulated_entities: int
    alternatives: tuple[PolicyAlternative, ...]
    baseline_key: str = "baseline"
    horizon: int = 5
    currency: str = "KRW"
    unit_label: str = "KRW bn"
    macro_uncertainty: float = 0.12
    caveats: tuple[str, ...] = ()
    references: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("horizon must be at least 1 year")
        if self.regulated_entities <= 0:
            raise ValueError("regulated_entities must be positive")
        if not 0.0 <= self.macro_uncertainty < 1.0:
            raise ValueError("macro_uncertainty must lie in [0, 1)")
        if not self.alternatives:
            raise ValueError(f"scenario {self.key!r} has no alternatives")
        keys = [alt.key for alt in self.alternatives]
        if len(set(keys)) != len(keys):
            raise ValueError(f"scenario {self.key!r} has duplicate alternative keys: {keys}")
        if self.baseline_key not in keys:
            raise ValueError(
                f"scenario {self.key!r}: baseline_key {self.baseline_key!r} "
                f"is not among {keys}"
            )
        coverage = {alt.key: set(alt.stakeholders) for alt in self.alternatives}
        reference = coverage[self.baseline_key]
        for key, stakeholders in coverage.items():
            if stakeholders != reference:
                raise ValueError(
                    f"scenario {self.key!r}: alternative {key!r} covers a different "
                    "stakeholder set than the baseline; comparisons would be invalid"
                )
        for alt in self.alternatives:
            if len(alt.phase_in) < self.horizon:
                raise ValueError(
                    f"scenario {self.key!r}: alternative {alt.key!r} needs at least "
                    f"{self.horizon} phase_in factors"
                )
        if self.baseline.acceptance is not None:
            raise ValueError(
                f"scenario {self.key!r}: the baseline is the status quo and cannot "
                "carry an acceptance prior"
            )

    @property
    def baseline(self) -> PolicyAlternative:
        return self.alternative(self.baseline_key)

    def alternative(self, key: str) -> PolicyAlternative:
        for alt in self.alternatives:
            if alt.key == key:
                return alt
        raise KeyError(f"scenario {self.key!r} has no alternative {key!r}")

    @property
    def reform_keys(self) -> tuple[str, ...]:
        """All alternative keys other than the baseline, in declared order."""
        return tuple(alt.key for alt in self.alternatives if alt.key != self.baseline_key)

    @property
    def is_empirical(self) -> bool:
        """True when at least one alternative carries an empirical acceptance prior."""
        return any(alt.acceptance is not None for alt in self.alternatives)

