# policy-impact-sim

**A Monte Carlo policy and regulatory impact simulator for multi-stakeholder
cost–benefit and risk analysis.**

[![tests](https://github.com/loveworldky-dotcom/policy-impact-sim/actions/workflows/tests.yml/badge.svg)](https://github.com/loveworldky-dotcom/policy-impact-sim/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Regulatory decisions are made under uncertainty, and they distribute gains and
losses unevenly. `policy-impact-sim` makes both facts explicit. You describe a
policy problem as a set of alternatives and a set of uncertain parameters
elicited for four stakeholder groups — business, SMEs, citizens and the
regulator — and the simulator returns distributions: expected net present value,
confidence intervals, the probability that one option beats the status quo, who
gains and who pays, and how much compliance, administrative burden and conflict
risk each option carries.

It runs on the Python standard library alone. No numpy, no internet connection,
no build step.

```text
Local Business Regulation Reform · 2,000 runs · 5 years · 4.5% discount · KRW bn

Alternative                          NPV        95% interval    P(NPV>0)  Δ vs status quo
Status quo (permit review)        -175.6   [-249.7, -113.0]        0%          —
Negative-list reform               521.5   [ 356.0,  693.0]      100%     +697.1
Pilot: waivers for 300 firms       123.2   [  65.7,  186.7]      100%     +298.8
```

Three questions the table answers at a glance: how much value each option
creates, how confident the estimate is, and whether the reform beats the status
quo often enough to act on.

## Why this exists

Regulatory impact assessment (RIA) usually reports a single point estimate: one
number for compliance cost, one number for benefit, one ratio. That hides the
three questions decision-makers actually ask:

1. **How sure are we?** A rule whose benefit is 100 ± 5 is a different decision
   from one whose benefit is 100 ± 80.
2. **Who bears the risk?** A reform can raise total welfare and still push small
   businesses under. That is a political fact, not a rounding error.
3. **What does non-compliance do?** If only 60 % of firms adopt a new regime, the
   benefit shrinks but the enforcement bill does not.

This tool answers those three questions with simulation instead of point
estimates. It is deliberately small and readable: the whole engine is a few
hundred lines of Python you can audit, adapt, and cite in a methods note.

## What it does

- Compares a status quo with two or more policy alternatives in one scenario.
- Simulates years 1–5 (configurable) with discounting and phase-in ramps.
- Draws uncertain inputs from triangular, beta, lognormal, uniform or normal
  distributions, using one macro shock per run shared across alternatives
  (paired comparison).
- Reports per alternative: NPV with a percentile confidence interval, the
  probability of a positive NPV, the probability of being the best option, the
  incremental gain over the status quo and the probability that gain is real.
- Reports per stakeholder group: discounted welfare, benefits, costs, conflict
  losses, compliance rate and the group that ends up worst off.
- Tracks compliance, administrative burden (total and per regulated entity) and
  conflict risk — litigation, protest, or political reversal.
- Produces a standalone interactive HTML report (inline SVG and JavaScript, no
  CDN, works offline) and JSON for further analysis.

## Quick start

```bash
# 1. Run directly from the checkout — nothing to install
PYTHONPATH=src python3 -m policy_impact_sim

# 2. Or install it
pip install -e .
policy-impact-sim
```

Useful options:

```bash
policy-impact-sim --list-scenarios
policy-impact-sim --scenario sandbox_pilot --runs 5000 --seed 7
policy-impact-sim --output-html report.html --output-json results.json
policy-impact-sim --discount-rate 0.035 --horizon 7
```

`--scenario` can be repeated. `--quiet` suppresses the terminal table when you
only want files. `report.html` opens directly in any browser, offline.

### Python API

```python
from policy_impact_sim import SimulationConfig, get_scenario, simulate_scenario

result = simulate_scenario(get_scenario("sandbox_pilot"), SimulationConfig(runs=5000, seed=7))
best = result.best
print(best.name, round(best.npv.mean, 1), best.prob_best)
for name, group in best.stakeholders.items():
    print(name, round(group.welfare_pv.mean, 1), round(group.compliance.mean, 2))
```

## Built-in scenarios

All three are illustrative models, not official estimates, and contain no
personal or unpublished data.

| Key | Scenario | Decision on the table |
| --- | --- | --- |
| `local_business_reform` | Local Business Regulation Reform | Keep permit-and-location review, move to a negative list with single-window registration, or pilot waivers for 300 businesses. |
| `sandbox_pilot` | Regulatory Sandbox Pilot | Keep full ex-ante licensing for an emerging digital service, run a 24-month waiver programme, or create a standing sandbox with statutory safeguards and consumer redress. |
| `platform_co_regulation` | Digital Platform Penalty and Co-Regulation | Keep self-regulation, impose administrative fines, or combine a risk-based penalty schedule with a certified co-regulatory code. |

Each scenario defines three alternatives and the same four stakeholder groups,
with three-point elicitations for benefits and costs, beta-distributed compliance
rates and heavy-tailed conflict costs. The parameters are visible in
[`scenarios.py`](src/policy_impact_sim/scenarios.py) and each scenario states its
own caveats.

## How the model works

For one run and one alternative, every stakeholder group draws its parameters
once (benefit, cost, setup cost, compliance rate, conflict probability), then the
flows are accumulated over the horizon:

```
benefit_t   = annual_benefit × macro × phase_in_t × realisation
cost_t      = annual_cost    × macro × phase_in_t
admin_t     = admin_burden   × macro × phase_in_t
conflict_t  = Σ_events cost_of_event        ~ Bernoulli(p × (0.5 + 0.5·phase_in_t))
NPV         = Σ_t (Σ_groups benefit_t − cost_t − conflict_t − admin_t) / (1+r)^t − setup
```

Key behaviours:

- **Compliance matters for benefits, not for costs.** Benefits are realised only
  to the extent a group actually adheres or participates; recurring compliance
  and enforcement costs are committed once the regime exists. That asymmetry is
  what makes non-compliance expensive.
- **One macro shock per run** (`macro ~ N(1, σ)`, σ = 0.12 by default) is shared
  by all alternatives in that run, so alternatives are compared under the same
  economic weather. Incremental deltas are paired, which narrows their intervals
  and makes "does this reform beat the status quo?" a sharper question.
- **Phase-in ramps** model the lag between passing a rule and feeling it. The
  sandbox waiver alternative even tapers in year 5 to represent a sunset.
- **Conflict is a cost, not a footnote.** Each group faces an annual probability
  of litigation, protest or reversal, with a lognormal cost; probabilities rise
  as the policy bites. This is why a fines-only option can lose to co-regulation
  even with similar compliance.
- **Intervals are percentile intervals** (2.5th–97.5th by default) over the
  simulated runs, not normal approximations — the NPV distribution is skewed by
  design.
- **Fines and fees are excluded as transfers.** Only administrative cost is
  counted, so a penalty regime does not "earn" revenue in the welfare accounts.

### What the model deliberately does not do

No general-equilibrium effects (rents, wages, land prices), no dynamic market
entry beyond the compliance rate, no game between regulator and firms, no
political-economy model of who wins the vote. The point is to structure
uncertainty about a decision that is already framed; it is a scoping and teaching
tool, not a substitute for a statutory RIA or a legal review.

## Outputs

### Metrics

| Metric | Meaning |
| --- | --- |
| NPV | Five-year net present value, discounted, in the scenario's unit |
| 95% interval | 2.5th–97.5th percentile of simulated NPV |
| P(NPV > 0) | Share of runs in which the alternative creates net value |
| Δ vs status quo | Mean paired difference in NPV against the baseline |
| P(Δ > 0) | Share of paired runs in which the reform beats the baseline |
| P(best) | Share of runs in which this alternative has the highest NPV |
| Compliance | Benefit-weighted adherence across business, SMEs and citizens |
| Admin PV / per entity | Regulator's cost of running the regime, total and levelised per regulated entity-year |
| Conflict risk / cost | Probability of at least one event over the horizon; expected discounted cost |
| Benefit–cost ratio | Discounted benefits ÷ discounted costs (including admin and conflict) |
| Worst-off group | Stakeholder with the lowest mean welfare under the alternative |

### HTML report

`--output-html report.html` writes one self-contained file: KPI cards, an
interval plot (with a toggle for absolute NPV or Δ vs status quo), outcome
distributions, a stakeholder welfare chart, and full decision, risk and
stakeholder tables. All charts are SVG generated in Python; the only JavaScript
switches tabs and chart views, so the report still reads correctly with
JavaScript disabled. No fonts, scripts or images are loaded from the network.

### JSON

`--output-json results.json` writes every summary statistic with the run
configuration and seed, suitable for a paper appendix or a dashboard.

## Using your own scenario

```python
from policy_impact_sim import (
    PolicyAlternative, PolicyScenario, SimulationConfig, Stakeholder,
    StakeholderProfile, beta, constant, simulate_scenario, triangular,
)

def group(stakeholder, benefit, cost, compliance):
    return StakeholderProfile(
        stakeholder=stakeholder,
        annual_benefit=triangular(*benefit),
        annual_cost=triangular(*cost),
        compliance_rate=beta(compliance, 30),
    )

scenario = PolicyScenario(
    key="my_reform",
    title="My reform",
    summary="One-line description of the decision.",
    context="Why the decision is on the table.",
    jurisdiction="Anywhere",
    regulated_entities=10_000,
    alternatives=(
        PolicyAlternative(
            key="baseline",
            name="Status quo",
            summary="Keep current rules.",
            mechanism="Existing permits.",
            admin_burden=constant(5.0),
            profiles=(
                group(Stakeholder.BUSINESS, (40, 50, 60), (30, 35, 42), 0.85),
                group(Stakeholder.SME, (12, 16, 20), (18, 22, 26), 0.80),
                group(Stakeholder.CITIZENS, (25, 30, 36), (0, 0, 0), 0.90),
                group(Stakeholder.REGULATOR, (8, 10, 12), (0, 0, 0), 0.99),
            ),
            phase_in=(1, 1, 1, 1, 1),
        ),
        PolicyAlternative(
            key="reform",
            name="Reform",
            summary="Remove the permit requirement.",
            mechanism="Registration plus risk-based inspection.",
            admin_burden=constant(3.5),
            profiles=(
                group(Stakeholder.BUSINESS, (80, 100, 125), (18, 22, 27), 0.75),
                group(Stakeholder.SME, (40, 50, 62), (12, 15, 19), 0.70),
                group(Stakeholder.CITIZENS, (45, 55, 68), (0, 0, 0), 0.90),
                group(Stakeholder.REGULATOR, (10, 13, 17), (0, 0, 0), 0.99),
            ),
            phase_in=(0.3, 0.7, 0.9, 1, 1),
        ),
    ),
    baseline_key="baseline",
)

result = simulate_scenario(scenario, SimulationConfig(runs=3000, seed=1))
print(result.best.name, round(result.best.npv.mean, 1))
```

Notes for building a scenario: every alternative must cover the same stakeholder
set as the baseline, `phase_in` needs at least `horizon` entries, compliance
rates must be fractions in [0, 1], and costs cannot be negative. The validation
messages name the exact field that is wrong.

## Project layout

```
policy-impact-sim/
├── src/policy_impact_sim/
│   ├── models.py      # distributions, stakeholders, alternatives, scenarios
│   ├── simulator.py   # Monte Carlo engine and result objects
│   ├── scenarios.py   # three built-in scenarios
│   ├── report.py      # terminal table, standalone HTML, JSON
│   ├── cli.py         # argument parsing and the command entry point
│   └── __main__.py    # python -m policy_impact_sim
├── tests/test_simulator.py
├── pyproject.toml
├── LICENSE
└── README.md
```

The engine is pure standard library (`random`, `math`, `dataclasses`), which
keeps it portable and easy to audit. A default run of all three scenarios with
2,000 iterations takes about one second on a laptop.

## Testing

```bash
python -m pytest              # or: PYTHONPATH=src python -m unittest discover -s tests
```

The suite covers distribution sampling and validation, model invariants,
reproducibility under a fixed seed, interval and probability sanity, paired
incremental statistics, JSON/HTML generation, escaping of untrusted text, and a
guard that no contact details or private dataset figures ever enter the package.

## Responsible use

- Every number shipped in `scenarios.py` is an illustrative elicitation for
  demonstration. Replace them with documented evidence before advising anyone.
- Report the assumptions next to the results. The HTML report already prints the
  caveats, the seed and the run count so a reader can reproduce the figures.
- Simulation is not consultation. Stakeholders who were never asked will not
  feel bound by a distribution.

## 한국어 요약

`policy-impact-sim`은 정책·규제 대안의 효과를 **몬테카를로 시뮬레이션**으로
비교하는 오픈소스 도구입니다.

- **무엇을 하나**: 현행 유지, 규제 완화, 규제샌드박스 같은 대안을 기업·중소기업·
  시민·규제기관 네 집단의 비용과 편익, 순응률, 갈등 리스크로 나누어 5개년 순현재가치
  (NPV)와 신뢰구간, 현행 대비 개선 확률을 계산합니다.
- **내장 시나리오 3종**: ① 지자체 영업·입지 규제 완화 ② 규제샌드박스 실증특례
  ③ 디지털 플랫폼 과징금·자율규제 조합. 모두 가상의 예시 수치이며 개인정보나
  비공개 연구자료는 포함하지 않습니다.
- **실행**: `PYTHONPATH=src python3 -m policy_impact_sim` (설치 없이 바로 실행),
  또는 `pip install -e .` 후 `policy-impact-sim`.
  `--output-html report.html`을 붙이면 외부 인터넷 연결 없이 열리는 인터랙티브
  HTML 보고서를 만듭니다.
- **설계 원칙**: 편익은 순응률에 비례하지만 비용은 고정되어, 순응률이 낮을수록
  정책 효과가 줄어드는 구조를 반영합니다. 갈등(소송·반발·정치적 번복)은 확률과
  비용을 함께 시뮬레이션해 리스크로 계상합니다.
- **한계**: 일반균형 효과, 시장 진입의 동태적 변화, 정치경제 모형은 다루지 않습니다.
  법정 규제영향분석이나 법률 검토를 대체하지 않는 **기획·교육용 도구**입니다.
- **라이선스**: MIT. 인용 시 저장소 URL과 사용한 시드·실행 횟수를 함께 적어 주세요.

## License

MIT © 2026 Kiyoung Lee. See [LICENSE](LICENSE).

If you use this in research or a policy memo, cite the repository:

```
Lee, K. (2026). policy-impact-sim: Monte Carlo policy and regulatory impact
simulator (Version 0.1.0) [Computer software].
https://github.com/loveworldky-dotcom/policy-impact-sim
```
