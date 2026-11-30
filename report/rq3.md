# RQ3 — Mitigating the Relative Age Effect: Fairness and Selection Efficiency

## 1. Research question

**RQ3. Which mitigation strategies reduce talent loss, and at what cost in selection efficiency?**

This experiment evaluates four mitigation strategies applied to two base selectors: a human-like Scout and a machine-learning selector trained on later observed performance with birth information.

The simulator uses synthetic athletes whose latent talent is independent of birth date by construction. The experiment measures the exclusion of high-talent athletes directly and examines how mitigation policies affect relative-age disparity and selection efficiency.

## 2. Experimental design

### 2.1 Base selectors

Two unmitigated selectors are evaluated:

- **Scout:** the human-like selector with memory and subjective judgement noise.
- **ML:** a pooled linear regression model trained on later observed performance, with birth-position information included.

The ML model is trained on three independent historical cohorts generated using the Scout. It is evaluated on a fresh test cohort. This ML configuration was selected because it produced the strongest Q1/Q4 amplification among the RQ1 configurations trained on Scout data.

An Oracle selector is included as a benchmark. It selects the highest-talent athletes from the same test cohort and is not treated as a mitigation strategy.

### 2.2 Mitigation strategies

Each mitigation is compared with the corresponding unmitigated base selector.

| Strategy | Conditions |
|---|---|
| Relative-age-adjusted scores | Strength 0.5 and 1.0 |
| Birth-quarter quotas | Reserved share 0.5 and 1.0 |
| Bio-banding | Reserved share 0.5 and 1.0 |
| Rotating selection slots | Rotating share 0.2 and 0.4 |

**Relative-age adjustment.** The within-pool linear trend of selector scores on birth position is estimated by ordinary least squares. A fraction of that trend, determined by the adjustment strength, is subtracted from the original scores. Strength 1.0 removes the estimated linear association between score and birth position, when birth position has non-zero variance.

**Birth-quarter quotas.** A share of the available selection slots is reserved proportionally across birth quarters, according to their representation in the current candidate pool. Reserved slots are filled by the highest-scoring candidates within each quarter. Remaining slots are filled globally from the other candidates.

**Bio-banding.** Candidates are grouped into three bands based on estimated biological maturation. The estimate is constructed by adding independent measurement noise, with standard deviation 0.5, to simulated maturity. A share of selection slots is reserved proportionally across the bands. The maturity estimate is redrawn at each selection stage.

**Rotating slots.** A share of development-stage selection slots is allocated randomly among candidates close to the selection cut-off. The highest-ranked candidates outside the rotating share are guaranteed selection. The rotation window is one selection quota wide. The final stage is not rotated by default.

### 2.3 Experimental grid

| Factor | Conditions |
|---|---|
| Base selector | Scout; ML |
| Exposure weight | 0; 1 |
| Mitigation | None; eight mitigation variants |
| Initial cohort size | 20,000 |
| Independent seeds | 20 |
| Historical cohorts for ML training | 3 |
| ML architecture | Pooled linear regression |
| Selection stages | 3 |

For every seed and exposure condition, three historical cohorts are generated for ML training and one independent test cohort is generated for evaluation.

The Oracle, Scout, ML and all mitigation variants are evaluated using the same test-cohort configuration. The simulation pipeline uses independent random streams for performance generation, dropout, subjective judgement and stochastic selection.

### 2.4 Evaluation metrics

All reported outcomes refer to the final selection stage. High talent is defined as the top 10% of the initial cohort by latent talent. The adult-maturation weight is zero, so the target is latent talent itself.

The experiment reports six metrics:

- **Q1/Q4 selection-rate ratio:** the selection rate of Q1 athletes divided by the selection rate of Q4 athletes, using the initial quarter populations as denominators. A value above one indicates a relative advantage for Q1; values near one indicate parity.
- **Overall talent loss:** the proportion of initially high-talent athletes not selected at the final stage.
- **Q4 talent loss:** the proportion of initially high-talent Q4 athletes not selected at the final stage.
- **Equal Opportunity Gap:** the largest difference in high-talent loss across birth quarters.
- **Mean selected talent:** the mean latent talent of the selected cohort.
- **Regret:** the difference between the mean talent of an Oracle-selected cohort of the same size and the mean talent of the actual selected cohort.

The Q1/Q4 ratio measures disparity between birth quarters, whereas talent loss measures the exclusion of high-talent athletes. These quantities are related but are not interchangeable.

Mean selected talent and regret are mathematically linked: for a fixed test cohort and selection size, an increase in mean selected talent produces an equal reduction in regret relative to the same Oracle benchmark. They should therefore not be interpreted as independent evidence of efficiency improvement.

### 2.5 Statistical analysis

Absolute results are summarized across 20 independent seeds using means and 95% Student-t confidence intervals.

Mitigation effects are calculated as paired differences within seed:

\[
\Delta =
\text{Metric}_{\text{mitigation}}
-
\text{Metric}_{\text{baseline}}
\]

The baseline is the corresponding unmitigated Scout or ML selector under the same exposure condition.

For Q1/Q4, overall and Q4 talent loss, Equal Opportunity Gap and regret, a negative difference indicates a reduction in the corresponding metric. For mean selected talent, a positive difference indicates an improvement.

Confidence intervals are calculated across the 20 seed-level paired differences. No multiple-comparison correction is applied. The condition-level intervals are therefore interpreted descriptively rather than as one global hypothesis test.

## 3. Results

### 3.1 Absolute results with exposure enabled

The following tables report final-stage mean values for exposure weight 1. Values are averaged across the 20 independent seeds.

#### Scout

| Mitigation | Q1/Q4 | Overall loss | Q4 loss | EO Gap | Mean talent | Regret |
|---|---:|---:|---:|---:|---:|---:|
| None | 3.011 | 0.665 | 0.788 | 0.253 | 0.913 | 0.850 |
| RA-adjusted 0.5 | 1.618 | 0.659 | 0.716 | 0.118 | 0.931 | 0.832 |
| RA-adjusted 1.0 | 1.001 | 0.657 | 0.652 | 0.049 | 0.934 | 0.829 |
| Quota 0.5 | 3.004 | 0.665 | 0.787 | 0.253 | 0.913 | 0.850 |
| Quota 1.0 | 1.003 | 0.658 | 0.653 | 0.040 | 0.934 | 0.829 |
| Bio-banding 0.5 | 2.436 | 0.609 | 0.709 | 0.209 | 1.041 | 0.722 |
| Bio-banding 1.0 | 1.550 | 0.549 | 0.603 | 0.116 | 1.193 | 0.570 |
| Rotating 0.2 | 3.025 | 0.668 | 0.790 | 0.254 | 0.904 | 0.859 |
| Rotating 0.4 | 3.033 | 0.672 | 0.792 | 0.249 | 0.893 | 0.870 |

#### ML — later performance with birth information

| Mitigation | Q1/Q4 | Overall loss | Q4 loss | EO Gap | Mean talent | Regret |
|---|---:|---:|---:|---:|---:|---:|
| None | 3.198 | 0.649 | 0.781 | 0.273 | 0.959 | 0.804 |
| RA-adjusted 0.5 | 1.448 | 0.640 | 0.682 | 0.093 | 0.985 | 0.778 |
| RA-adjusted 1.0 | 0.994 | 0.637 | 0.630 | 0.043 | 0.990 | 0.773 |
| Quota 0.5 | 3.175 | 0.649 | 0.781 | 0.272 | 0.959 | 0.804 |
| Quota 1.0 | 1.003 | 0.638 | 0.633 | 0.037 | 0.988 | 0.775 |
| Bio-banding 0.5 | 2.543 | 0.589 | 0.699 | 0.226 | 1.093 | 0.670 |
| Bio-banding 1.0 | 1.572 | 0.533 | 0.590 | 0.120 | 1.233 | 0.530 |
| Rotating 0.2 | 3.217 | 0.655 | 0.786 | 0.270 | 0.945 | 0.818 |
| Rotating 0.4 | 3.234 | 0.668 | 0.794 | 0.261 | 0.912 | 0.851 |

The unmitigated ML selector has a higher Q1/Q4 ratio than the Scout (3.198 versus 3.011), consistent with its selection as the RQ1 amplification configuration.

**Figure 1. Fairness and selection-efficiency trade-off.** Final-stage Q4 high-talent loss and regret, with 95% confidence intervals across 20 seeds. Lower values on both axes are preferable.

![RQ3 fairness-efficiency trade-off](figures/rq3_fairness_efficiency_tradeoff.png)

### 3.2 Relative-age adjustment and birth-quarter quotas

Full-strength relative-age adjustment and full birth-quarter quotas bring the Q1/Q4 ratio close to one for both base selectors.

For the Scout, the ratio decreases from 3.011 to 1.001 with full relative-age adjustment and to 1.003 with full quotas. For the ML selector, it decreases from 3.198 to 0.994 and 1.003, respectively.

The Equal Opportunity Gap also falls substantially:

- Scout: from 0.253 to 0.049 with full relative-age adjustment and 0.040 with full quotas.
- ML: from 0.273 to 0.043 and 0.037, respectively.

The reductions in Q4 high-talent loss are also substantial. For the Scout, Q4 loss falls from 0.788 to approximately 0.652–0.653. For the ML selector, it falls from 0.781 to approximately 0.630–0.633.

These fairness improvements are not accompanied by an efficiency penalty in this experiment. Regret decreases slightly for both strategies and both base selectors.

The half-quota condition has almost no effect. Its results remain very close to the unmitigated baseline. The proportional reservation of only half the available selection quota is generally insufficient to alter the global ranking materially in these configurations.

### 3.3 Bio-banding

Bio-banding produces the largest improvements in overall high-talent retention and selection efficiency.

With full bio-banding, overall talent loss falls from 0.665 to 0.549 for the Scout and from 0.649 to 0.533 for the ML selector. Q4 talent loss falls from 0.788 to 0.603 and from 0.781 to 0.590, respectively.

Regret also decreases markedly:

- Scout: from 0.850 to 0.570.
- ML: from 0.804 to 0.530.

Mean selected talent increases correspondingly, from 0.913 to 1.193 for the Scout and from 0.959 to 1.233 for the ML selector.

Bio-banding therefore improves both retention of high-talent athletes and the average talent of the selected cohort. Its effect on relative-age disparity, however, is less complete than that of full relative-age adjustment or full quotas. The Q1/Q4 ratio remains around 1.55–1.57, and the Equal Opportunity Gap remains around 0.12.

Bio-banding is consequently the strongest strategy in this experiment for talent retention and efficiency, but it does not eliminate the relative-age disparity.

### 3.4 Rotating selection slots

Rotating slots do not produce a meaningful reduction in the Q1/Q4 ratio or the Equal Opportunity Gap in the tested configurations.

At rotation share 0.4, regret increases from 0.850 to 0.870 for the Scout and from 0.804 to 0.851 for the ML selector. Q4 talent loss also increases, particularly for the ML selector (from 0.781 to 0.794).

The paired differences show that the regret increase is distinguishable from zero for both base selectors at both rotation intensities. The increase in Q4 loss is also distinguishable from zero for the ML selector, especially at share 0.4.

These results indicate that spreading selection opportunities randomly among candidates close to the cut-off can reduce selection efficiency without resolving the underlying relative-age disparity, at least under the assumptions and parameter settings studied.

### 3.5 Paired mitigation effects

The following table reports selected paired differences at exposure weight 1. Each value is the mean difference across seeds, followed by the 95% Student-t confidence-interval half-width.

| Base | Mitigation | Δ Q1/Q4 | Δ Q4 loss | Δ EO Gap | Δ Regret |
|---|---|---:|---:|---:|---:|
| Scout | RA-adjusted 1.0 | −2.010 ± 0.069 | −0.135 ± 0.009 | −0.204 ± 0.016 | −0.021 ± 0.005 |
| Scout | Quota 1.0 | −2.008 ± 0.086 | −0.135 ± 0.010 | −0.213 ± 0.016 | −0.021 ± 0.004 |
| Scout | Bio-banding 1.0 | −1.460 ± 0.075 | −0.185 ± 0.011 | −0.137 ± 0.014 | −0.280 ± 0.007 |
| Scout | Rotating 0.4 | +0.023 ± 0.043 | +0.005 ± 0.005 | −0.005 ± 0.010 | +0.020 ± 0.004 |
| ML | RA-adjusted 1.0 | −2.205 ± 0.084 | −0.152 ± 0.007 | −0.230 ± 0.017 | −0.031 ± 0.007 |
| ML | Quota 1.0 | −2.196 ± 0.101 | −0.148 ± 0.007 | −0.235 ± 0.014 | −0.029 ± 0.006 |
| ML | Bio-banding 1.0 | −1.627 ± 0.081 | −0.191 ± 0.011 | −0.153 ± 0.018 | −0.274 ± 0.008 |
| ML | Rotating 0.4 | +0.036 ± 0.048 | +0.013 ± 0.004 | −0.012 ± 0.007 | +0.047 ± 0.004 |

The paired comparisons confirm the patterns in the absolute results. Full relative-age adjustment and full quotas strongly reduce relative-age disparity. Bio-banding produces the largest reductions in Q4 talent loss and regret. Rotating slots show no comparable fairness improvement and increase regret.

The half-strength relative-age adjustment and half-share bio-banding also produce improvements, although generally smaller than their full-strength versions. The half-share quota remains close to the baseline.

**Figure 2. Paired mitigation effects relative to the unmitigated selector.** Mean paired differences and 95% Student-t confidence intervals across 20 seeds. Negative values indicate reductions in the displayed metric.

![RQ3 paired mitigation effects](figures/rq3_paired_effects.png)

### 3.6 Exposure sensitivity

The qualitative ranking of the mitigation strategies is similar when exposure is disabled.

With exposure weight 0, full relative-age adjustment and full quotas again bring the Q1/Q4 ratio close to one. Full bio-banding produces the largest reductions in overall and Q4 talent loss and regret, while rotating slots remain ineffective.

For example, with exposure disabled:

- Scout Q1/Q4 decreases from 2.956 to 1.003 with full relative-age adjustment and 1.004 with full quotas.
- ML Q1/Q4 decreases from 3.229 to 0.989 and 1.003, respectively.
- Bio-banding 1.0 reduces Scout regret from 0.841 to 0.611 and ML regret from 0.803 to 0.556.

The main conclusions therefore do not depend on the presence of the explicit exposure contribution. The relative ranking of the policies remains consistent across the two exposure settings, although the magnitude of some effects changes.

### 3.7 Comparison with the previous implementation

The previous repository reports RQ3 Q1/Q4 ratios for exposure weight 1 in [report/report.md, Section 5.5](https://github.com/Keniota02/rae-feedback-loops/blob/main/report/report.md).

The new implementation reproduces the published aggregate ratios closely:

| Mitigation | Previous Scout | Current Scout | Previous ML | Current ML |
|---|---:|---:|---:|---:|
| None | 3.01 | 3.011 | 3.18 | 3.198 |
| RA-adjusted 0.5 | 1.61 | 1.618 | 1.45 | 1.448 |
| RA-adjusted 1.0 | 1.01 | 1.001 | 1.00 | 0.994 |
| Quota 0.5 | 3.01 | 3.004 | 3.17 | 3.175 |
| Quota 1.0 | 1.00 | 1.003 | 1.00 | 1.003 |
| Bio-banding 0.5 | 2.47 | 2.436 | 2.57 | 2.543 |
| Bio-banding 1.0 | 1.57 | 1.550 | 1.56 | 1.572 |
| Rotating 0.2 | 3.03 | 3.025 | 3.21 | 3.216 |
| Rotating 0.4 | 3.06 | 3.033 | 3.23 | 3.234 |

The agreement supports the conclusion that the independent reimplementation preserves the principal RQ3 patterns and the magnitude of the reported effects.

This is a comparison of published aggregate values, not an exact replication test. The previous repository does not provide the old per-seed result files, so paired statistical comparisons between the two implementations cannot be performed.

## 4. Answer to RQ3

The results show that different mitigation strategies address different dimensions of the Relative Age Effect and involve different consequences for selection efficiency.

**Relative-age adjustment and full birth-quarter quotas** are the most effective strategies for reducing the Q1/Q4 disparity and the Equal Opportunity Gap. Both bring the Q1/Q4 ratio close to one and reduce Q4 high-talent loss. In these experiments, they do so without an observable efficiency penalty; regret decreases slightly.

**Bio-banding** is the most effective strategy for retaining high-talent athletes and improving selection efficiency. Full bio-banding produces the largest reductions in overall talent loss, Q4 talent loss and regret, and the largest increase in mean selected talent. However, it leaves a residual relative-age disparity, with Q1/Q4 remaining around 1.55–1.57.

**Rotating selection slots** do not provide a meaningful fairness improvement under the tested configurations. They can reduce selection efficiency, particularly at the higher rotation share.

**Partial quotas** have little effect because the reserved share is not sufficiently restrictive to alter the global ranking materially in these conditions.

There is therefore no single mitigation that dominates all fairness dimensions. The most appropriate policy depends on the objective: relative-age adjustment and full quotas are effective for achieving birth-quarter parity, while bio-banding is more effective for reducing the exclusion of high-talent athletes and improving selection efficiency.

The central result is that fairness interventions should be evaluated against multiple outcomes. A reduction in Q1/Q4 disparity does not necessarily imply the largest reduction in talent loss, and a strategy that improves talent retention may leave residual relative-age disparity.

## 5. Limitations

The experiment uses a synthetic population and simplified representations of biological maturation, training exposure and talent selection. Its results describe the mechanisms encoded in the simulator and do not predict real-world sporting outcomes.

Bio-banding relies on a noisy estimate of maturity rather than perfect knowledge of biological maturation. The estimate is constructed from simulated maturity plus measurement noise, so its effectiveness depends on the assumed estimation error and the number of bands.

The experiment uses one ML architecture for RQ3, chosen because it showed the strongest Q1/Q4 amplification among the relevant RQ1 configurations. Other architectures may respond differently to the same mitigation policies.

The study uses 20 independent seeds and does not apply a multiple-comparison correction to the paired comparisons. The confidence intervals are therefore descriptive at the condition level.

Random streams for stochastic selection are separated from performance, dropout and subjective judgement. However, once different policies produce different candidate pools, stochastic selection and maturity-estimation draws are not guaranteed to correspond to identical athlete-level random draws across policies. The comparisons are paired by seed and test-cohort configuration, but not every stochastic draw is matched athlete by athlete.

Finally, the comparison with the previous implementation is based on published aggregate results, because old per-seed RQ3 outputs are not available.

The simulator uses no personal data. It is intended to explore selection mechanisms and compare policies, not to predict individual athletes' real-world potential.
