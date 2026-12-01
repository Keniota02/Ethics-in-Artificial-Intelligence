# Relative Age Effect and Feedback Loops in Youth Talent Selection

## A Simulation Study of Bias Amplification, Feedback Mechanisms, and Mitigation Strategies

**Course:** Ethics in Artificial Intelligence  
**Institution:** University of Bologna  
**Student:** Samuele Gasbarro  
**Academic year:** 2025/2026  

---

## Abstract

Youth sport organisations commonly group athletes by chronological age and select them through successive development stages. Although this structure is intended to support fair competition, small age differences within an annual group can be associated with differences in biological maturation and observed performance. The resulting Relative Age Effect (RAE) may influence selection decisions and the distribution of subsequent training opportunities. When machine-learning (ML) systems are trained on historical decisions or outcomes, they may reproduce or alter these disparities.

This project develops a reproducible Python simulator of multi-stage youth talent selection. Synthetic athletes have latent talent that is independent of birth date by construction, while biological maturation is correlated with relative age. Observed performance combines latent talent, maturation, accumulated selection-related exposure, and random noise. Since the simulator retains the latent talent of every athlete, it can measure the exclusion of high-talent individuals directly. Three research questions are investigated: whether ML selectors amplify historical RAE; whether exposure and repeated retraining create feedback effects across stages and cohorts; and how different mitigation strategies affect fairness and selection efficiency.

The experiments show that ML does not amplify RAE uniformly. ML selectors improve overall high-talent retention in the tested configurations, but fairness outcomes depend on the training target, feature availability, and model architecture. Exposure can increase disparity and talent loss across stages, while the experiments do not detect additional cumulative deterioration during repeated retraining on independent cohorts. Relative-age adjustment and full birth-quarter quotas reduce selection disparity, whereas bio-banding provides the largest improvements in talent retention and regret. These findings illustrate that fairness and selection efficiency are related but distinct objectives. The simulator explores mechanisms under explicit assumptions; it is not a predictor of real-world athlete outcomes.

## Contents

1. [Introduction](#1-introduction)
2. [Background and related work](#2-background-and-related-work)
3. [Simulation model](#3-simulation-model)
4. [Selection systems and machine-learning models](#4-selection-systems-and-machine-learning-models)
5. [Fairness and selection-efficiency metrics](#5-fairness-and-selection-efficiency-metrics)
6. [Experimental design and statistical analysis](#6-experimental-design-and-statistical-analysis)
7. [Implementation and software architecture](#7-implementation-and-software-architecture)
8. [RQ1 results](#8-results-rq1--historical-bias-and-machine-learning)
9. [RQ2 results](#9-results-rq2--feedback-across-stages-and-successive-cohorts)
10. [RQ3 results](#10-results-rq3--mitigation-strategies)
11. [Integrated discussion and ethical implications](#11-integrated-discussion-and-ethical-implications)
12. [Limitations and threats to validity](#12-limitations-and-threats-to-validity)
13. [Further research and recommended extensions](#13-further-research-and-recommended-extensions)
14. [Reproducibility](#14-reproducibility)
15. [Conclusions](#15-conclusions)
16. [References](#references)

---

## 1. Introduction

### 1.1 Context and motivation

Artificial intelligence increasingly supports decisions that affect access to opportunities. In sport, machine-learning systems can be used to analyse performance data, support talent identification, and inform progression through development programmes. Such applications can influence which young athletes receive coaching, facilities, competition time, and access to higher-level pathways. A selection system is therefore not only a technical ranking mechanism: it also distributes opportunities that may shape future performance and development.

An important source of inequality in youth sport is the **Relative Age Effect (RAE)**. When athletes are grouped by annual age categories, individuals born near the beginning of the selection year are chronologically older than those born near the end. Even when their chronological ages differ by less than twelve months, they may differ in physical development and biological maturation. These differences can influence observed performance and selection probability. A meta-analytic review of annual age-grouping found RAE patterns across several sports and identified age category, skill level, and sporting context as relevant moderators [1]. The literature also stresses the importance of using precise terminology and distinguishing relative age from the mechanisms through which it can affect participation and attainment [2].

A potential consequence is a self-reinforcing process. Athletes selected at an early stage may receive more coaching and playing opportunities. These opportunities can improve their subsequent observed performance, making them more likely to be selected again. Athletes excluded early may lose access to the same development resources, even when their underlying potential is high. A model trained on historical selection outcomes may learn these patterns and reproduce them in later decisions.

This issue connects directly to the ethical evaluation of AI systems. A model may improve aggregate predictive performance while distributing opportunities unequally across groups. Conversely, a fairness intervention may reduce group disparities while affecting the composition or measured quality of the selected cohort. Fairness, transparency, and the well-being of affected individuals must therefore be considered alongside technical performance.

### 1.2 Research problem

Real youth-sport data are difficult to use for studying this mechanism in a controlled way. True long-term talent is not directly observable, and historical records often contain only outcomes for athletes who remained in a development pathway. It is consequently difficult to determine how many talented athletes were excluded or what their performance would have been under different selection decisions.

This project addresses that limitation with a **synthetic simulation**. Each athlete has a known latent-talent value generated independently of birth date. The simulator then introduces a controlled relationship between relative age and biological maturation, and allows maturation and training exposure to influence observed performance. Because latent talent is retained internally, the experiment can measure high-talent loss directly rather than treating observed performance or historical selection as ground truth.

The simulation is deliberately simplified. It is designed to isolate mechanisms and compare policies under controlled assumptions. It does not estimate the real prevalence or magnitude of RAE in a particular sport, and it does not predict the potential of real athletes.

### 1.3 Research questions

The project investigates three research questions:

- **RQ1 — Historical bias and machine learning.** How much does a selector trained on historical outcomes amplify the Relative Age Effect, compared with the bias already present in the data?
- **RQ2 — Feedback loops.** Does the training-exposure feedback loop increase talent loss across successive selection stages and cohorts?
- **RQ3 — Mitigation.** Which mitigation strategies reduce talent loss, and what is their cost in terms of selection efficiency?

The questions are related but not identical. RQ1 examines how different ML learning targets and features affect the bias of a historical selection process. RQ2 separates the effect of exposure within a multi-stage pathway from the effect of repeatedly retraining a selector on successive cohorts. RQ3 compares interventions intended to reduce selection disparity or the exclusion of high-talent athletes.

### 1.4 Contributions and scope

The main contributions are:

1. A configurable, seeded simulator for multi-stage selection with known latent talent and an explicit maturation mechanism.
2. A comparison between human-like selectors and ML selectors trained either on historical decisions or on later observed performance.
3. An analysis of exposure effects across selection stages and retraining effects across independent cohorts.
4. An evaluation of four mitigation families: relative-age-adjusted scores, birth-quarter quotas, bio-banding, and rotating selection slots.
5. A multi-metric evaluation that distinguishes selection-rate disparity, high-talent loss, equality of opportunity across birth quarters, and selection efficiency.

The study is limited to synthetic athletes, four birth quarters, three selection stages, and a specified set of selectors and interventions. It does not model all relevant sources of inequality in sport, including sex, socioeconomic background, ethnicity, geographic access, injuries, coaching quality, or differences between sports.

---

## 2. Background and related work

### 2.1 Relative age and biological maturation

The RAE describes differences in participation or attainment associated with relative age within an annual age group. It is not simply a claim that older athletes are inherently more talented. Rather, relative age can be associated with physical and developmental differences at a particular point in youth development. The meta-analysis by Cobley et al. examined 38 studies covering 253 independent samples across 14 sports and 16 countries. It found a consistent prevalence of RAE, with small overall effect sizes and variation across age category, skill level, and sport context [1].

The distinction between relative age and biological maturation is important for this project. Two athletes born in the same year may be at different stages of maturation. An early maturer can temporarily display physical advantages that influence selection, even if those advantages do not represent greater long-term potential. In the simulator, this distinction is represented by generating latent talent independently of birth date while linking biological maturation to relative age.

### 2.2 Bio-banding and maturity-informed development

Bio-banding groups young athletes according to attributes associated with biological growth and maturation rather than chronological age alone. Cumming et al. describe its possible applications to competition, talent identification, and youth-athlete development, while also discussing practical limitations [3]. More recent reviews continue to identify uncertainty about the extent to which bio-banding improves actual selection decisions. A 2026 systematic review of maturity-bias interventions identified bio-banding and player labelling among the approaches studied, but concluded that further research is required to establish their effects on selection bias [5].

This distinction is relevant to the interpretation of RQ3. In the simulator, bio-banding is an explicit selection policy: it reserves part of the selection quota proportionally across groups defined by estimated maturation. It is not a full simulation of a maturity-banded competition or training environment. Its results should therefore be interpreted as the effect of a simplified selection intervention, not as evidence that any particular real-world bio-banding programme will achieve the same outcomes.

### 2.3 Machine learning in youth talent identification

Machine learning can represent relationships between multiple performance indicators and selection outcomes. However, the quality of a model depends on the data available, the definition of its target, and the validation procedure. A 2026 systematic review of ML in team-sport talent identification identified 27 eligible studies from 228 records. It reported heterogeneous validation practices, limited external validation, and high risk of bias in 59% of the included studies [4]. The review argues that ML should complement rather than replace expert judgement and highlights the importance of transparent reporting and validation.

The present project does not attempt to train a real talent-identification system. Instead, it studies how models trained on synthetic historical decisions or later observed performance can behave when the data-generation process already contains maturation-related disparities. Its purpose is to investigate mechanisms of bias amplification, not to maximize predictive accuracy on real athletes.

### 2.4 Ethical perspective

The ethical problem is not limited to whether an algorithm uses birth date as an explicit feature. Historical performance and selection records can contain information correlated with relative age, maturation, and previous access to development opportunities. Removing a sensitive or potentially unfair feature does not necessarily remove the information it represents.

The project therefore treats fairness as a multi-dimensional evaluation problem. It measures both selection-rate differences between birth quarters and the exclusion of high-talent athletes. It also examines whether changes in these outcomes are accompanied by changes in regret and mean selected talent. These measures are not interchangeable, and no single metric can fully represent the interests of athletes or the broader social goals of a sport organisation.

Two established AI-ethics frameworks provide a broader normative context for these choices. The AI4People framework identifies five ethical principles for AI: beneficence, non-maleficence, autonomy, justice, and explicability [6]. The European Commission's Ethics Guidelines for Trustworthy AI identify seven requirements: human agency and oversight, technical robustness and safety, privacy and data governance, transparency, diversity, non-discrimination and fairness, societal and environmental well-being, and accountability [7].

The present project addresses these principles primarily through the evaluation of fairness, unequal exclusion, and the potential harm caused by opportunity-related feedback. Transparency is supported by explicitly documenting the simulator's assumptions, experimental conditions, and limitations, as well as by providing reproducible code and statistical analyses. However, the study does not implement a real-world decision-support system and therefore does not directly evaluate operational human oversight, accountability mechanisms, or privacy governance for athlete data. These remain important requirements for any future deployment.

---

## 3. Simulation model

### 3.1 Population generation

Each simulation begins with an initial cohort of synthetic athletes. Athlete $i$ has latent talent $T_i$, a continuous birth position $B_i$, a birth quarter $Q_i$, and biological maturation $M_i$.

Latent talent is generated independently of birth position:

$$
T_i \sim \mathcal{N}(0,1), \qquad B_i \sim \mathcal{U}(0,1).
$$

Birth position is mapped to one of four equally sized calendar-year quarters in expectation. A value close to zero represents an athlete born early in the selection year; a value close to one represents an athlete born late in the selection year. Standardised relative age is defined as:

$$
A_i = \frac{0.5-B_i}{\sqrt{1/12}}.
$$

Biological maturation is generated as:

$$
M_i = \rho A_i + \sqrt{1-\rho^2}\ \epsilon_i^M,
\qquad \epsilon_i^M \sim \mathcal{N}(0,1),
$$

where $\rho$ controls the relationship between relative age and maturation. The default value is $\rho=0.3$. This construction creates a maturation-related advantage for athletes born earlier in the year without creating an initial difference in latent talent.

### 3.2 Observed performance and exposure

At selection stage $s$, observed performance is:

$$
P_{i,s} = w_T T_i + \beta_m d^s M_i + \lambda_E E_{i,s} + \epsilon_{i,s}^P,
$$

where:

- $w_T$ is the weight of latent talent;
- $\beta_m$ is the initial weight of biological maturation;
- $d$ is the stage-wise maturation decay factor;
- $E_{i,s}$ is accumulated selection-related exposure before stage $s$;
- $\lambda_E$ is the exposure weight;
- $\epsilon_{i,s}^P$ is random performance noise.

Exposure is determined by previous selections:

$$
E_{i,s} = g N_{i,s}^{\mathrm{previous}},
$$

where $g$ is the exposure gain and $N_{i,s}^{\mathrm{previous}}$ is the number of earlier stages at which the athlete was selected. The exposure contribution is zero at the first stage. It increases observed performance at later stages for athletes previously selected.

This is an additive proxy for the effect of additional coaching and playing opportunities. It does not permanently change latent talent, and it does not model skill acquisition as a separate dynamic state. That simplification is important when interpreting the results: the model represents an opportunity-related performance contribution, not a fully specified biological or developmental process.

### 3.3 Selection stages and dropout

The default simulation uses three selection stages. The number of athletes selected at each stage is determined by a fraction of the **initial** cohort:

| Stage | Fraction of initial cohort | Number selected when $N_0=20,000$ |
|---|---:|---:|
| 0 | 0.30 | 6,000 |
| 1 | 0.20 | 4,000 |
| 2 | 0.10 | 2,000 |

At each stage, candidates are ranked by the active selector and the required quota is selected from the current pool. After each stage, every unselected athlete independently has probability 0.2 of leaving the system. Selected athletes remain eligible for the next stage. The dropout process makes selection decisions consequential beyond the immediate stage.

The quotas are based on the initial population rather than being percentages of the remaining pool. This keeps the selection capacity comparable across selectors and experimental conditions.

### 3.4 Simulation parameters

The principal default parameters are summarised below. Experimental runners override the exposure weight and the number of seeds as specified in the corresponding research-question design.

| Parameter | Default | Meaning |
|---|---:|---|
| Initial cohort size | 20,000 | Synthetic athletes per cohort |
| Selection stages | 3 | Successive selection decisions |
| Stage fractions | 0.30, 0.20, 0.10 | Fractions of the initial cohort selected |
| Talent weight | 1.0 | Contribution of latent talent to observed performance |
| Initial maturation weight | 2.0 | Contribution of biological maturation at stage 0 |
| Maturation decay | 0.7 | Multiplicative decay across stages |
| Relative-age/maturity parameter | 0.3 | Correlation parameter in the maturation model |
| Adult-maturation weight | 0.0 | Maturation contribution to the final talent target |
| Exposure gain | 1.0 | Exposure units gained per previous selection |
| Performance-noise standard deviation | 1.0 | Random noise in observed performance |
| Unselected-athlete dropout probability | 0.2 | Probability of leaving after not being selected |
| High-talent fraction | 0.10 | Top decile of initial latent talent |

The adult-maturation weight is zero in the reported experiments. Consequently, the target used to define high talent and evaluate selection efficiency is latent talent itself, rather than a target that rewards current biological maturity.

---

## 4. Selection systems and machine-learning models

### 4.1 Historical human-like selectors

Two historical selectors are used to generate training data and provide baselines.

**Scout.** The Scout averages observed performance over the current and previous stages using geometrically decreasing lag weights. In the reported configuration, its memory parameter is 1.0, so past observations receive equal weights. It also includes subjective judgement noise with standard deviation 0.5.

**Biased Scout.** The Biased Scout uses the same memory and judgement-noise settings, but adds an explicit preference for biological maturation with weight 0.5. It represents a selector whose score is influenced by current observed performance and a direct maturation preference.

The two selectors allow the study to distinguish bias that emerges through the performance and selection process from an additional explicit preference for maturation.

### 4.2 Performance and Oracle selectors

The **memoryless performance selector** ranks candidates using only current observed performance. It is used in RQ2 as a contrast to the Scout with memory.

The **Oracle selector** ranks candidates using latent adult potential:

$$
O_i = T_i + w_A M_i,
$$

where $w_A$ is the adult-maturation weight. Since $w_A=0$ in the reported experiments, the Oracle selects athletes by latent talent. The Oracle is an idealised benchmark: it has access to information that a real selector or ML model cannot observe. It is not a feasible practical policy and is not counted as a mitigation strategy.

### 4.3 Machine-learning training targets

The project evaluates two learning regimes.

1. **Historical decisions.** The model learns whether an athlete was selected at a given stage. Logistic regression and gradient-boosting classification are used for this binary target.
2. **Later observed performance.** The model learns to predict the same athlete's observed performance at the next stage. Regression models are used for this continuous target. Only athletes with a recorded next-stage observation can contribute a training label.

The second regime has **selective labels**: athletes who leave the pathway do not have a later-stage performance record in the simulation. The model is therefore trained on the next-stage outcomes of athletes who remain observable, not on counterfactual outcomes for everyone in the original cohort.

### 4.4 Features and model architectures

The standard observable feature set contains:

- current observed performance;
- mean observed performance across the athlete's available history;
- number of previous selections;
- current selection stage.

Birth position can be appended as an additional feature. The experiment therefore compares models with and without explicit birth information. Latent talent and true biological maturation are not supplied as ML input features.

Three model architectures are evaluated:

- **Linear:** pooled logistic regression for decision labels and linear regression for later-performance labels, with feature standardisation.
- **Linear by stage:** separate linear models are trained for each stage. If a stage-specific model cannot be fitted, prediction uses the closest available fitted stage model.
- **Gradient boosting:** histogram-based gradient boosting classifier or regressor, according to the target.

For decision models, predicted selection probabilities are used as ranking scores. For later-performance models, predicted next-stage performance is used as the score.

---

## 5. Fairness and selection-efficiency metrics

All metrics are computed from the known latent talent and selection records. Unless otherwise stated, high talent is defined as the top 10% of the initial cohort by latent talent.

### 5.1 Overall high-talent loss

Overall talent loss measures the fraction of initially high-talent athletes who are not selected at a given stage:

$$
L_{\mathrm{overall},s} = 1 -
\frac{\text{number of initially high-talent athletes selected at stage }s}
{\text{number of initially high-talent athletes in the initial cohort}}.
$$

This metric measures exclusion relative to the original high-talent population. It does not condition the denominator on the athletes who remain in the system at a later stage.

### 5.2 High-talent loss by birth quarter and Equal Opportunity Gap

The same loss calculation is performed separately for each birth quarter. The **Equal Opportunity Gap (EO Gap)** is defined as the largest difference in high-talent loss between any two birth quarters:

$$
\mathrm{EOGap}_s = \max_q L_{q,s} - \min_q L_{q,s}.
$$

A larger value indicates a larger difference in the exclusion of high-talent athletes across birth quarters. A value of zero indicates equal high-talent loss across the four groups, but does not imply that overall talent loss is low.

### 5.3 Q1/Q4 selection-rate ratio

The Q1/Q4 ratio compares the selection rate of athletes born in the first quarter with the selection rate of athletes born in the fourth quarter. Each quarter's selection rate uses the **initial quarter population** as its denominator:

$$
R_{Q1/Q4,s} =
\frac{N_{Q1,\mathrm{selected},s}/N_{Q1,\mathrm{initial}}}
{N_{Q4,\mathrm{selected},s}/N_{Q4,\mathrm{initial}}}.
$$

A value above one indicates a relative selection advantage for Q1; a value close to one indicates parity between Q1 and Q4. The ratio focuses on the two extreme quarters and does not describe the complete distribution across all four quarters.

### 5.4 Mean selected talent and regret

Mean selected talent is the mean latent talent of athletes selected at the evaluated stage. **Regret** compares this value with the mean latent talent of an Oracle-selected cohort of the same size:

$$
\mathrm{Regret}_s =
\overline{T}_{\mathrm{Oracle},s} - \overline{T}_{\mathrm{selected},s}.
$$

Lower regret indicates a selected cohort closer to the Oracle benchmark. For a fixed test cohort and selection size, mean selected talent and regret are mathematically linked: an increase in mean selected talent produces an equal reduction in regret. They should not be interpreted as independent evidence of efficiency improvement.

### 5.5 Why multiple metrics are required

The Q1/Q4 ratio measures disparity in selection rates, while talent loss measures exclusion of athletes known to have high latent talent. The EO Gap measures whether this exclusion is uneven across birth quarters. Mean selected talent and regret assess selection efficiency relative to an idealised benchmark.

These metrics answer different questions. A selector can reduce overall talent loss while increasing the EO Gap. It can bring the Q1/Q4 ratio close to one while leaving some high-talent athletes unselected. A policy can improve talent retention without eliminating relative-age disparity. The results are therefore interpreted across the metric set rather than using a single score as a complete definition of fairness.

---

## 6. Experimental design and statistical analysis

### 6.1 Shared experimental protocol

The main experiments use deterministic random seeds. Within each seed and experimental condition, the historical cohorts and test cohorts are generated using reproducible seed assignments. Where selectors or policies are compared, the same test-cohort configuration is used. The simulation uses deterministic seed assignments. Within the multi-stage pipeline, random streams are separated for stage-specific performance noise, subjective judgement, dropout, and stochastic selection. This supports paired comparisons and prevents a change in one stochastic component from unnecessarily changing all other pipeline-level random draws.

The RQ3 stochastic interventions can nevertheless change the candidate pools presented at subsequent stages. As a result, random draws used for maturity estimation and stochastic selection are not guaranteed to correspond to the same athlete identities across policies. This is discussed as a limitation in Section 11.

### 6.2 RQ1 experimental grid

RQ1 evaluates two historical selectors, two exposure settings, two training targets, two birth-information settings, and three model architectures.

| Factor | Conditions |
|---|---|
| Historical selector | Scout; Biased Scout |
| Exposure weight | 0; 1 |
| ML training target | Historical decisions; later observed performance |
| Birth information | Withheld; included |
| Model architecture | Linear; linear by stage; gradient boosting |
| Historical cohorts per training condition | 3 |
| Initial athletes per cohort | 20,000 |
| Independent seeds | 20 |

For every seed and historical-selector condition, three independent historical cohorts are generated. ML selectors are trained on those cohorts and evaluated on a fresh cohort. The historical selector and the ML selectors are evaluated on the same test-cohort configuration. All reported RQ1 metrics refer to the final selection stage.

### 6.3 RQ2 experimental grid

RQ2 contains two parts because feedback within a cohort and feedback mediated by repeated model retraining are distinct mechanisms.

**Part A — Across selection stages.** This experiment compares the memoryless performance selector and the Scout with memory across four exposure weights.

| Factor | Conditions |
|---|---|
| Exposure weight | 0; 0.5; 1; 2 |
| Selector | Memoryless performance; Scout with memory |
| Initial athletes | 20,000 |
| Independent seeds | 10 |
| Selection stages | 0, 1, 2 |

The same seed is used across exposure settings, supporting paired comparisons of exposure changes relative to the zero-exposure condition. Q1/Q4 ratio, overall talent loss, and EO Gap are measured at every stage.

**Part B — Across successive cohorts.** Generation 0 consists of two independent cohorts selected by the historical Scout. An ML model is trained on their logs and deployed on two new cohorts in generation 1. It is then retrained on the immediately preceding generation's logs and deployed on two further cohorts. The process continues through generation 5.

| Factor | Conditions |
|---|---|
| Exposure weight | 0; 1 |
| Training target | Historical decisions; later observed performance |
| Birth information | Withheld; included |
| Model architecture | Linear; linear by stage; gradient boosting |
| Initial athletes per cohort | 20,000 |
| Independent seeds | 10 |
| Cohorts per generation | 2 |
| Generations | 0 through 5 |

Each generation consists of newly generated, independent athlete cohorts. Athlete identities and individual histories are not transferred between generations. Only the selector is carried forward, and retraining uses the immediately preceding generation's logs rather than a cumulative archive. Part B reports final-stage Q1/Q4 ratio, overall talent loss, and regret.

### 6.4 RQ3 experimental grid

RQ3 compares a human-like Scout and a pooled linear ML selector trained on later observed performance with birth information. The ML configuration was selected because it showed the strongest Q1/Q4 amplification among the RQ1 configurations trained on Scout data. Three independent historical Scout cohorts are used to train the ML selector for each seed and exposure condition.

| Factor | Conditions |
|---|---|
| Base selector | Scout; ML later-performance model with birth information |
| Exposure weight | 0; 1 |
| Mitigation | None; eight mitigation variants |
| Initial athletes per cohort | 20,000 |
| Independent seeds | 20 |
| ML historical cohorts | 3 |
| Reported ML architecture | Pooled linear regression |
| Selection stages | 3 |

The eight variants are relative-age adjustment at strengths 0.5 and 1.0; birth-quarter quotas at reserved shares 0.5 and 1.0; bio-banding at reserved shares 0.5 and 1.0; and rotating selection slots at shares 0.2 and 0.4. The Oracle is evaluated as a benchmark, not as a mitigation. The Oracle, both base selectors, and all mitigation variants are evaluated on the same test-cohort configuration.

### 6.5 Mitigation mechanisms

The four mitigation families are implemented as follows.

**Relative-age-adjusted scores.** At each stage, an ordinary least-squares linear trend between the selector's scores and birth position is estimated within the current candidate pool. A fraction of this trend, controlled by the adjustment strength, is subtracted from the original scores. Strength 1.0 removes the estimated linear association between score and birth position when birth position has non-zero variance.

**Birth-quarter quotas.** A share of the available selection slots is reserved proportionally across birth quarters, based on their representation in the current candidate pool. Reserved slots are filled by the highest-scoring athletes within each quarter; remaining slots are filled globally from candidates not already selected.

**Bio-banding.** Athletes are assigned to three bands using estimated maturation. The estimate is simulated maturity plus independent measurement noise with standard deviation 0.5. A share of selection slots is reserved proportionally across the bands. The estimate is redrawn at each selection stage.

**Rotating selection slots.** A share of development-stage slots is allocated randomly among candidates near the selection cut-off. The rotation window is one selection quota wide. The highest-ranked candidates outside the rotating share are guaranteed selection. By default, the final stage is not rotated.

### 6.6 Statistical analysis

For each condition, the reported mean and 95% confidence interval are calculated across independent random seeds using the Student-t distribution. For paired comparisons, the metric difference is computed within each seed before calculating the mean and confidence interval of the differences.

For RQ2 Part B, the two cohorts belonging to the same seed and generation are first averaged. Generation contrasts are then calculated within seed, and confidence intervals are computed across the ten seed-level paired differences. The two cohorts are not treated as 20 independent observations.

The RQ1 and RQ3 experiments use 20 seeds; RQ2 uses 10 seeds. No multiple-comparison correction is applied. Counts of confidence intervals excluding zero are therefore descriptive condition-level summaries, not a single global hypothesis test. In particular, failure to detect a difference is not proof of exact equivalence or absence of an effect.

---

## 7. Implementation and software architecture

### 7.1 Technologies

The simulator is implemented in Python 3.11. The main scientific and data-processing dependencies are NumPy, pandas, scikit-learn, SciPy, and Matplotlib. The package is installed in editable mode using pip, and the project includes development dependencies for pytest and Ruff.

### 7.2 Architecture

The implementation separates the model, simulation process, and experimental analysis into modules.

| Module | Responsibility |
|---|---|
| `src/rae/config.py` | Central simulation configuration and parameter validation |
| `src/rae/population.py` | Generation of synthetic athletes, relative age, quarters, talent, and maturation |
| `src/rae/performance.py` | Generation of observed performance |
| `src/rae/selection.py` | Common top-k selection utilities |
| `src/rae/selectors.py` | Performance, Scout, Oracle, and selector interfaces |
| `src/rae/pipeline.py` | Multi-stage simulation, exposure, dropout, and random-stream management |
| `src/rae/learning.py` | Training data construction, ML models, and ML selector interface |
| `src/rae/generations.py` | Repeated retraining across successive independent cohorts |
| `src/rae/mitigations.py` | RQ3 mitigation strategies |
| `src/rae/metrics.py` | Fairness and selection-efficiency metrics |
| `experiments/` | RQ1, RQ2, and RQ3 experiment runners, analysis, and plotting |
| `tests/` | Unit and experiment-workflow tests |

The selector interface supports both score-based selectors and selectors that directly allocate selection slots. This allows mitigation policies such as quotas and rotating slots to be evaluated through the same multi-stage pipeline as ordinary ranked selectors.

### 7.3 Reproducibility and validation practices

Simulation configuration is centralised in `SimConfig`, and each experiment assigns deterministic seeds to historical and test cohorts. The pipeline uses separate random streams for stage-specific performance noise, subjective judgement, dropout, and stochastic selection. The result is a reproducible simulation protocol with paired experimental comparisons.

The project uses pytest for automated tests and Ruff for linting and formatting checks. The Makefile defines an aggregate `make check` target that runs the checks and test suite. GitHub Actions executes this target on pushes to `main` and on pull requests. At the final integration checkpoint, the project test suite contained 371 passing tests, and the CI check for the documentation-cleanup commit completed successfully.

The test suite verifies core simulation components, selectors, metrics, learning-data construction, generation retraining, mitigation strategies, and experiment workflows. Automated tests support implementation reliability, but they do not prove that the simulator's assumptions are empirically correct or that its conclusions generalise to real sport settings.

---

## 8. Results: RQ1 — Historical bias and machine learning

### 8.1 Historical selector baseline

The historical selectors already show substantial relative-age disparity before ML is introduced. The table reports final-stage means and 95% Student-t confidence-interval half-widths across 20 seeds.

| Historical selector | Exposure | Q1/Q4 ratio | Overall talent loss | Q4 talent loss | EO Gap | Mean selected talent | Regret |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scout | 0 | 2.956 ± 0.073 | 0.661 ± 0.004 | 0.781 ± 0.007 | 0.250 ± 0.007 | 0.922 ± 0.008 | 0.841 ± 0.006 |
| Biased Scout | 0 | 3.373 ± 0.089 | 0.715 ± 0.004 | 0.832 ± 0.006 | 0.245 ± 0.008 | 0.762 ± 0.009 | 1.001 ± 0.009 |
| Scout | 1 | 3.011 ± 0.086 | 0.665 ± 0.004 | 0.787 ± 0.009 | 0.253 ± 0.011 | 0.913 ± 0.008 | 0.850 ± 0.007 |
| Biased Scout | 1 | 3.374 ± 0.091 | 0.717 ± 0.004 | 0.833 ± 0.006 | 0.244 ± 0.009 | 0.757 ± 0.010 | 1.006 ± 0.009 |

The historical Scout produces a Q1/Q4 ratio close to three. Adding an explicit maturation preference increases it to approximately 3.37 and is associated with higher overall and Q4 talent loss, lower mean selected talent, and higher regret. This establishes that a substantial selection disparity is already present in the historical process.

The Oracle provides an idealised upper benchmark: because adult-maturation weight is zero, it selects athletes by latent talent and has zero talent loss and zero regret. Its Q1/Q4 ratio is close to one, with small finite-sample deviations.

### 8.2 RAE amplification is not uniform

The paired Q1/Q4 results show that ML selectors do not amplify RAE uniformly. The direction and magnitude of the change depend on the historical selector, training target, availability of birth information, and model architecture.

When the historical source is the Scout, decision-trained models generally increase the Q1/Q4 ratio slightly. Later-performance models without birth information also produce small positive differences. With birth information included in the later-performance regime, the pooled linear model increases the ratio substantially, while the stage-specific model reduces it and the gradient-boosting result is inconclusive.

When the historical source is the Biased Scout, models trained without birth information generally reduce the Q1/Q4 ratio relative to the historical selector. Adding birth information changes this behaviour: decision-trained models increase the ratio, whereas all three later-performance model types reduce it.

The findings therefore do not support the claim that training on historical outcomes necessarily amplifies RAE. They instead show that model behaviour depends on what the model is asked to learn and on which observable features it can use.

![RQ1 Q1/Q4 paired differences — Scout](figures/rq1_q1q4_scout.png)

*Figure 1. Paired Q1/Q4 differences for ML selectors trained on Scout-generated historical data. Positive values indicate a higher Q1/Q4 ratio than the historical Scout baseline. Error bars show paired 95% Student-t confidence intervals; exposure is disabled.*

![RQ1 Q1/Q4 paired differences — Biased Scout](figures/rq1_q1q4_biased_scout.png)

*Figure 2. Paired Q1/Q4 differences for ML selectors trained on Biased-Scout-generated historical data. Positive values indicate a higher Q1/Q4 ratio than the historical baseline. Error bars show paired 95% Student-t confidence intervals; exposure is disabled.*

### 8.3 Talent retention and selection efficiency

Across the 48 paired ML-versus-historical comparisons (three model architectures, four training configurations, two historical selectors, and two exposure settings):

- Overall talent loss is lower in all 48 comparisons, with all paired 95% confidence intervals below zero.
- Mean selected talent is higher in all 48 comparisons, with all paired 95% confidence intervals above zero.
- Regret is lower in all 48 comparisons, with all paired 95% confidence intervals below zero.
- Q4 talent loss is lower in all 48 point estimates; 34 confidence intervals exclude zero and 14 include zero.

Averaging the 48 paired differences, ML selectors reduce overall talent loss by approximately 0.038, or 3.8 percentage points, and increase mean selected talent by approximately 0.113 latent-talent units. The average regret reduction is also approximately 0.113. This is not an independent efficiency result, because mean selected talent and regret are mathematically linked for a fixed cohort and selection size.

### 8.4 Fairness is not guaranteed by better efficiency

The EO Gap point estimate is positive in 45 of the 48 paired comparisons. In 36 comparisons, the paired 95% confidence interval is entirely above zero; in the remaining 12, it includes zero. No comparison has a confidence interval entirely below zero.

The Q1/Q4 ratio has a mixed pattern: 20 paired confidence intervals indicate a decrease, 21 indicate an increase, and seven include zero. The result is therefore not a uniform improvement or deterioration in relative-age disparity.

These outcomes illustrate an important ethical distinction. ML selectors generally retain more high-talent athletes and improve the mean talent of the selected cohort, but those gains do not consistently reduce disparities between birth quarters. A reduction in Q4 talent loss also does not necessarily reduce the EO Gap, which depends on the difference in talent loss across all four quarters.

![RQ1 fairness and efficiency trade-off](figures/rq1_fairness_efficiency_tradeoff.png)

*Figure 3. Paired changes in overall talent loss and EO Gap for ML selectors relative to their historical baselines. Negative horizontal values indicate lower overall talent loss; positive vertical values indicate a larger EO Gap. Error bars show paired 95% confidence intervals.*

### 8.5 Effect of training exposure

Changing exposure weight from zero to one has a modest but measurable effect on the historical Scout. Its Q1/Q4 ratio increases by approximately 0.055, overall talent loss by approximately 0.0033, and Q4 talent loss by approximately 0.0062. The paired confidence intervals for these three changes are above zero. The EO Gap change is not distinguishable from zero at the 95% level.

For the Biased Scout, exposure increases overall talent loss by approximately 0.0018, with a paired confidence interval above zero. Changes in Q1/Q4, Q4 talent loss, and EO Gap are not distinguishable from zero at the 95% level.

### 8.6 Answer to RQ1

The experiments show that ML selectors trained on historical outcomes do **not** amplify the Relative Age Effect in a uniform or inevitable way. The historical selection process already contains substantial RAE, and an explicit maturation preference increases the disparity and high-talent loss. ML selectors improve overall high-talent retention and selection efficiency in the tested configurations, but fairness outcomes depend on the target, available birth information, and model architecture. Improved efficiency should therefore not be treated as evidence of improved fairness.

---

## 9. Results: RQ2 — Feedback across stages and successive cohorts

### 9.1 Feedback across selection stages without exposure

With exposure disabled, the Q1/Q4 ratio increases across the three selection stages for both selectors. The increase is much larger for the Scout with memory.

| Selector | Q1/Q4 ratio, stages 0 / 1 / 2 | Talent loss, stages 0 / 1 / 2 | EO Gap, stages 0 / 1 / 2 |
|---|---|---|---|
| Memoryless performance | 2.165 / 2.287 / 2.305 | 0.417 / 0.480 / 0.628 | 0.256 / 0.248 / 0.195 |
| Scout with memory | 2.135 / 2.502 / 2.997 | 0.425 / 0.512 / 0.665 | 0.252 / 0.254 / 0.230 |

Relative-age disparity can therefore accumulate across stages even when the explicit exposure contribution is disabled. For the Scout, memory of earlier observed performance carries early-stage differences into later selection decisions. The EO Gap does not follow the same monotonic pattern as the Q1/Q4 ratio, reinforcing that the two metrics measure different fairness dimensions.

![RQ2 selection outcomes across stages](figures/rq2_stages_trajectories.png)

*Figure 4. Selection outcomes across stages. Mean values and 95% Student-t confidence intervals across 10 seeds, shown by selector and exposure weight.*

### 9.2 Feedback across selection stages with stronger exposure

At exposure weight 2, the stage trajectories are:

| Selector | Q1/Q4 ratio, stages 0 / 1 / 2 | Talent loss, stages 0 / 1 / 2 | EO Gap, stages 0 / 1 / 2 |
|---|---|---|---|
| Memoryless performance | 2.165 / 2.520 / 2.810 | 0.417 / 0.498 / 0.635 | 0.256 / 0.268 / 0.230 |
| Scout with memory | 2.135 / 2.554 / 3.046 | 0.425 / 0.519 / 0.668 | 0.252 / 0.258 / 0.235 |

The paired final-stage changes when exposure increases from zero to two are:

| Selector | Δ Q1/Q4 | Δ Talent loss | Δ EO Gap |
|---|---:|---:|---:|
| Memoryless performance | +0.505 ± 0.096 | +0.0072 ± 0.0051 | +0.0344 ± 0.0209 |
| Scout with memory | +0.048 ± 0.066 | +0.0031 ± 0.0017 | +0.0053 ± 0.0075 |

For the memoryless selector, all three confidence intervals are above zero. Stronger exposure therefore increases final-stage Q1/Q4 disparity, talent loss, and EO Gap in this condition. For the Scout with memory, the increase in talent loss is distinguishable from zero, while the paired intervals for Q1/Q4 and EO Gap include zero. The incremental exposure effect is comparatively small relative to the disparity already carried by the Scout's memory-based scoring process.

![RQ2 paired exposure effects](figures/rq2_stages_paired_exposure.png)

*Figure 5. Paired exposure effects at the final selection stage relative to exposure weight zero. Error bars show paired 95% Student-t confidence intervals across 10 seeds.*

### 9.3 Retraining across successive independent cohorts

Part B studies a different mechanism: a selector is repeatedly retrained on the immediately preceding generation's logs and evaluated on new independent cohorts.

Averaged descriptively over the eight Part B experimental configurations (two exposure weights, two training targets, and two birth-information settings), the generation-level outcomes are:

| Model | Generation | Q1/Q4 ratio | Overall talent loss | Regret |
|---|---:|---:|---:|---:|
| Linear | 0 | 2.978 | 0.6674 | 0.8505 |
| Linear | 1 | 3.090 | 0.6509 | 0.8047 |
| Linear | 2 | 3.113 | 0.6528 | 0.8081 |
| Linear | 3 | 3.125 | 0.6509 | 0.8015 |
| Linear | 4 | 3.164 | 0.6514 | 0.8184 |
| Linear | 5 | 3.096 | 0.6486 | 0.8057 |
| Linear by stage | 0 | 2.978 | 0.6674 | 0.8505 |
| Linear by stage | 1 | 3.005 | 0.6505 | 0.8031 |
| Linear by stage | 2 | 3.002 | 0.6516 | 0.8052 |
| Linear by stage | 3 | 3.023 | 0.6502 | 0.7988 |
| Linear by stage | 4 | 3.059 | 0.6505 | 0.8154 |
| Linear by stage | 5 | 3.006 | 0.6474 | 0.8019 |
| Gradient boosting | 0 | 2.978 | 0.6674 | 0.8505 |
| Gradient boosting | 1 | 3.026 | 0.6513 | 0.8058 |
| Gradient boosting | 2 | 3.031 | 0.6537 | 0.8112 |
| Gradient boosting | 3 | 3.047 | 0.6525 | 0.8060 |
| Gradient boosting | 4 | 3.109 | 0.6534 | 0.8238 |
| Gradient boosting | 5 | 3.042 | 0.6510 | 0.8120 |

The first ML deployment is associated with lower average talent loss and regret than the historical Scout baseline. Q1/Q4 disparity changes less consistently and can increase. Subsequent generation-level averages fluctuate rather than showing a consistently increasing trajectory. These values are descriptive averages across experimental settings, not pooled estimates with a common confidence interval.

![RQ2 generation trajectories, exposure zero](figures/rq2_generations_exposure_0.png)

*Figure 6. Retraining trajectories with exposure disabled. Each row represents an ML architecture; columns show Q1/Q4 ratio, overall high-talent loss, and regret. Lines distinguish training target and birth-information availability.*

![RQ2 generation trajectories, exposure one](figures/rq2_generations_exposure_1.png)

*Figure 7. Retraining trajectories with exposure enabled. Panel and line encodings are the same as in Figure 6.*

### 9.4 First deployment and additional change during retraining

Across all three model architectures and all eight experimental configurations, the paired 95% confidence intervals for overall talent loss and regret are below zero for generation 1 minus generation 0:

- Overall talent loss: 24 of 24 comparisons show a statistically distinguishable reduction.
- Regret: 24 of 24 comparisons show a statistically distinguishable reduction.
- Q1/Q4 ratio: only 1 of 24 comparisons has a confidence interval excluding zero; that comparison indicates an increase.

The central test of progressive cross-cohort amplification is generation 5 minus generation 1. Across all models, conditions, and metrics, **none of the 72 condition-level 95% confidence intervals excludes zero**. Mean paired changes averaged over the eight conditions for each model are:

| Model | Mean Δ Q1/Q4 | Mean Δ talent loss | Mean Δ regret |
|---|---:|---:|---:|
| Linear | +0.006 | −0.0023 | +0.0010 |
| Linear by stage | +0.001 | −0.0031 | −0.0012 |
| Gradient boosting | +0.016 | −0.0002 | +0.0062 |

The point estimates are small and do not form a consistent pattern across architectures. This experiment does not detect a statistically distinguishable cumulative change from generation 1 to generation 5. It does not prove that the effect is exactly zero; smaller effects may not be resolved by ten-seed comparisons.

![RQ2 paired retraining differences](figures/rq2_generations_retraining_differences.png)

*Figure 8. Paired change during retraining, generation 5 minus generation 1. Each point is a mean paired difference across 10 seeds; error bars show 95% Student-t confidence intervals.*

### 9.5 Total change from generation 0 to generation 5

Relative to the historical baseline, the final generation retains lower talent loss and regret:

- Overall talent loss has a confidence interval below zero in all 24 model/configuration comparisons.
- Regret has a confidence interval below zero in all 24 comparisons.
- The Q1/Q4 ratio has a confidence interval excluding zero in 6 of 24 comparisons: five indicate an increase and one a decrease.

The results distinguish the first-deployment shift from additional retraining drift. ML deployment changes the selection process relative to the historical Scout, but the experiment does not find a statistically distinguishable additional deterioration during the four subsequent retraining cycles.

### 9.6 Answer to RQ2

The answer depends on which feedback mechanism is considered.

**Across selection stages, the answer is yes, with qualifications.** Relative-age disparity increases across stages even without explicit exposure, especially for the Scout with memory. Increasing exposure adds a further effect. At the final stage, exposure from zero to two significantly increases Q1/Q4 disparity, talent loss, and EO Gap for the memoryless selector. For the Scout with memory, the incremental increase in talent loss is small but distinguishable from zero, while the Q1/Q4 and EO Gap intervals include zero.

**Across successive independent cohorts, the experiment does not find evidence of progressive amplification after the first ML deployment.** The first deployment is associated with lower overall talent loss and regret than the historical Scout, but the generation-5-versus-generation-1 comparisons show no statistically distinguishable additional change in Q1/Q4, talent loss, or regret. This conclusion is specific to the design in which new independent cohorts are generated each generation and only the selector is transferred and retrained.

---

## 10. Results: RQ3 — Mitigation strategies

### 10.1 Absolute results with exposure enabled

The tables report final-stage mean values across 20 seeds at exposure weight 1. Both the Scout and the ML base selector are evaluated without mitigation and with all eight mitigation variants.

**Scout base selector**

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

**ML base selector: later performance with birth information**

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

![RQ3 fairness-efficiency trade-off](figures/rq3_fairness_efficiency_tradeoff.png)

*Figure 9. Final-stage Q4 high-talent loss and regret, with 95% confidence intervals across 20 seeds. Lower values on both axes are preferable.*

### 10.2 Relative-age adjustment and birth-quarter quotas

Full-strength relative-age adjustment and full birth-quarter quotas bring the Q1/Q4 ratio close to one for both base selectors.

For the Scout, the ratio decreases from 3.011 to 1.001 with full relative-age adjustment and to 1.003 with full quotas. For the ML selector, it decreases from 3.198 to 0.994 and 1.003, respectively. The EO Gap also falls substantially:

- Scout: from 0.253 to 0.049 with full relative-age adjustment and 0.040 with full quotas.
- ML: from 0.273 to 0.043 and 0.037, respectively.

Q4 high-talent loss decreases from 0.788 to approximately 0.652–0.653 for the Scout and from 0.781 to approximately 0.630–0.633 for the ML selector. Regret decreases slightly for both strategies and both base selectors. Thus, within these settings, the fairness gains are not accompanied by an observed efficiency penalty as measured by regret.

The half-quota condition has almost no effect. Reserving only half of the selection quota proportionally across quarters is generally insufficient to alter the global ranking materially in these configurations.

### 10.3 Bio-banding

Bio-banding produces the largest improvements in overall high-talent retention and selection efficiency. With full bio-banding, overall talent loss falls from 0.665 to 0.549 for the Scout and from 0.649 to 0.533 for the ML selector. Q4 talent loss falls from 0.788 to 0.603 and from 0.781 to 0.590, respectively.

Regret decreases from 0.850 to 0.570 for the Scout and from 0.804 to 0.530 for the ML selector. Mean selected talent increases correspondingly. However, full bio-banding does not eliminate relative-age disparity: the Q1/Q4 ratio remains around 1.55–1.57, and the EO Gap remains around 0.12.

Bio-banding is therefore the strongest tested strategy for retaining high-talent athletes and improving selection efficiency, but it does not achieve the same birth-quarter parity as full relative-age adjustment or full quotas.

### 10.4 Rotating selection slots

Rotating slots do not produce a meaningful reduction in the Q1/Q4 ratio or the EO Gap in the tested configurations. At rotation share 0.4, regret increases from 0.850 to 0.870 for the Scout and from 0.804 to 0.851 for the ML selector. Q4 talent loss also increases, particularly for the ML selector.

The paired comparisons show that the regret increase is distinguishable from zero for both base selectors at both rotation intensities. The increase in Q4 loss is also distinguishable from zero for the ML selector, especially at share 0.4. Under the assumed selection window and parameters, randomising opportunities near the cut-off can reduce selection efficiency without resolving the underlying relative-age disparity.

### 10.5 Paired mitigation effects

Selected paired differences at exposure weight 1 are shown below. Each value is the mean mitigation-minus-baseline difference across seeds, followed by the 95% Student-t confidence-interval half-width. Negative values indicate a reduction in the metric.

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

![RQ3 paired mitigation effects](figures/rq3_paired_effects.png)

*Figure 10. Paired mitigation effects relative to the corresponding unmitigated selector. Mean paired differences and 95% Student-t confidence intervals across 20 seeds.*

### 10.6 Exposure sensitivity

The qualitative ranking of the mitigation strategies is similar when exposure is disabled. Full relative-age adjustment and full quotas again bring the Q1/Q4 ratio close to one. Full bio-banding produces the largest reductions in overall and Q4 talent loss and regret, while rotating slots remain ineffective.

For example, with exposure disabled, the Scout Q1/Q4 ratio decreases from 2.956 to 1.003 with full relative-age adjustment and to 1.004 with full quotas. For the ML selector, it decreases from 3.229 to 0.989 and 1.003, respectively. Full bio-banding reduces Scout regret from 0.841 to 0.611 and ML regret from 0.803 to 0.556. The main qualitative conclusions therefore do not depend on the explicit exposure contribution, although the magnitude of some effects changes.

### 10.7 Answer to RQ3

The experiments show that different mitigation strategies address different dimensions of the RAE and have different implications for selection efficiency.

- **Relative-age adjustment and full birth-quarter quotas** are the most effective strategies for reducing Q1/Q4 disparity and the EO Gap. In the tested settings, they do so without an observed regret penalty.
- **Bio-banding** is the most effective tested strategy for reducing overall and Q4 talent loss and regret. It improves high-talent retention and selection efficiency but leaves residual relative-age disparity.
- **Rotating selection slots** do not provide a meaningful fairness improvement under the tested configurations and can reduce selection efficiency.
- **Partial quotas** have little effect because the reserved share is not sufficiently restrictive to alter the global ranking materially in these conditions.

There is no single mitigation that dominates all fairness dimensions. The appropriate policy depends on the objective and on which outcomes an organisation considers most important. These findings are conditional on the simulated selection process, the chosen parameter values, and the operational definitions of the interventions.

---

## 11. Integrated discussion and ethical implications

### 11.1 Historical data are not neutral descriptions of talent

The RQ1 results show that historical selection decisions and observed outcomes can encode existing selection preferences. A model trained on these records does not simply learn an objective definition of talent; it learns relationships present in the historical labels. When the label is a selection decision, the model imitates past decisions. When the label is later observed performance, it predicts an outcome that is itself affected by maturation, earlier selection, exposure, and continued participation.

The two learning regimes answer different questions. Decision imitation can reproduce historical selection patterns directly. Later-performance prediction may improve measured talent retention in the simulator, but its labels are available only for athletes who remain in the pathway. The model cannot learn the later performance that excluded athletes would have achieved under different development opportunities. This is a form of selective-label problem and is an important limitation of data-driven selection.

### 11.2 Fairness and efficiency are distinct objectives

The experiments demonstrate that a selector can improve overall talent retention while increasing an inequality measure. This is not a contradiction: the metrics describe different properties of the selected cohort. Overall talent loss asks how many initially high-talent athletes are excluded; the EO Gap asks whether that exclusion differs between birth quarters; the Q1/Q4 ratio asks whether early- and late-born athletes have different selection rates.

The same distinction appears in RQ3. Full quotas and relative-age adjustment bring Q1/Q4 close to one, while bio-banding achieves larger reductions in overall talent loss and regret but leaves a residual disparity. A policy that performs well according to one fairness definition may not be optimal according to another.

This matters ethically because a single aggregate accuracy or efficiency score can conceal unequal opportunity. Evaluation should report multiple outcomes and make the value choices behind a mitigation policy explicit.

### 11.3 Feedback loops and opportunity allocation

Within a cohort, a selection decision affects the exposure that an athlete receives at the next stage. Exposure then contributes to observed performance and can affect later ranking. The RQ2 Part A results show that this mechanism can increase disparity and talent loss, although its incremental effect depends on the selector.

The inter-cohort retraining experiment gives a more qualified result. The first ML deployment changes the selection process relative to the historical Scout, but the experiment does not detect a further cumulative change from generation 1 to generation 5. This is not evidence that feedback loops are harmless. It shows that, in the chosen design, repeated retraining on new independent cohorts does not produce a detectable additional drift after the first deployment.

The difference between these findings is informative. A system can exhibit reinforcement through repeated decisions within an athlete's own pathway without necessarily showing progressive amplification when only a model is transferred between otherwise independent cohorts.

### 11.4 Birth information, proxies, and transparency

The RQ1 results show that explicitly supplying birth position can change model behaviour, but withholding it does not guarantee fairness. Current performance, performance history, previous selections, and stage may carry information correlated with relative age or maturation. The ethical question is therefore not only whether a model receives a birth-date feature, but also what information can be reconstructed from its other inputs.

The project compares linear models and gradient boosting, but it does not implement a dedicated explainability or feature-attribution analysis. The results show outcome differences between model configurations; they do not fully explain the internal reasons for each model's predictions. A real decision-support system would need further work on interpretability, documentation, monitoring, and meaningful human oversight [7].

### 11.5 Ethical trade-offs in mitigation

Each mitigation encodes a different choice about what fairness should mean.

- Relative-age adjustment removes an estimated linear score association with birth position. Its rationale is strongest where birth-position effects are not considered legitimate measures of long-term potential.
- Birth-quarter quotas enforce proportional representation of birth quarters among selected candidates. This directly changes the distribution of selection opportunities and requires an explicit policy justification.
- Bio-banding uses estimated biological maturation to group candidates. In practice, maturity estimates can be uncertain and may involve sensitive information about minors. Measurement error, data governance, and the risk of treating a temporary developmental state as a fixed athlete characteristic must be considered.
- Rotating slots distribute some opportunities randomly near the cut-off. This may provide additional chances to some candidates, but the tested configuration does not show a corresponding fairness improvement and can reduce measured selection efficiency.

These policies should not be described as universally fair or unfair on the basis of this simulation alone. Their acceptability depends on the purpose of selection, the definition of relevant opportunity, the quality of measurements, and the consequences for the athletes involved.

### 11.6 Well-being and limits of the measured outcomes

The simulator measures selection outcomes, high-talent exclusion, and an efficiency benchmark. It does not directly measure athlete well-being, psychological effects of deselection, injury risk, educational impact, or the long-term social consequences of access to sport. The proposal's broader concern with societal well-being is therefore addressed indirectly through the analysis of opportunity and exclusion, not through a direct welfare model.

Similarly, the synthetic study does not compare sex, socioeconomic status, ethnicity, disability, or different sports. A real system could produce intersecting inequalities that are not visible in birth-quarter metrics. The absence of those dimensions from the simulator should not be interpreted as evidence that they are unimportant.

---

## 12. Limitations and threats to validity

### 12.1 Synthetic population and external validity

The simulator assumes that latent talent is independent of birth date by construction and uses a simplified maturation equation. This is useful for isolating the consequences of a controlled maturation-related performance advantage, but it does not reproduce the full complexity of athlete development. The parameter values are not calibrated against a particular sport, league, country, age group, or academy dataset. Results describe the mechanisms encoded in the simulator and do not estimate real-world effect sizes.

### 12.2 Simplified exposure mechanism

Exposure is an additive contribution to observed performance determined by previous selections. The model does not separately represent training volume, coaching quality, playing time, skill acquisition, injuries, motivation, or changes in latent ability. It therefore captures an opportunity-related performance advantage in a deliberately compact form, not the full causal dynamics of long-term athlete development.

### 12.3 RQ2 inter-cohort design

In Part B, every generation consists of newly generated, independent cohorts. Athlete identities and individual histories do not persist; only the selector is transferred and retrained. Training uses the immediately preceding generation's logs rather than all historical logs. The experiment therefore addresses feedback mediated by repeated model retraining across successive independent cohorts, not a fully longitudinal system in which athletes, clubs, and organisations persist across years.

### 12.4 Sample sizes and statistical inference

RQ1 and RQ3 use 20 independent seeds, while RQ2 uses 10. Confidence intervals are calculated separately for many condition-level comparisons, and no multiple-comparison correction is applied. Counts of intervals excluding zero are descriptive. In particular, the absence of a statistically distinguishable generation-1-to-generation-5 difference does not establish exact equivalence or rule out smaller effects.

### 12.5 Selective labels

The later-performance training regime uses next-stage performance only for athletes with an observed next-stage record. Athletes who leave the pathway do not provide labels. Since remaining in the system depends on earlier selection and dropout, the training data are selective. The model cannot learn counterfactual later performance for athletes who were not retained.

### 12.6 Fairness scope

The main group metrics use birth quarters. Q1/Q4 compares only the first and fourth quarters, while EO Gap uses the maximum difference in high-talent loss across all four quarters. Neither metric captures every possible fairness concern. The study does not assess intersectional fairness or other protected and socially relevant characteristics.

### 12.7 Mitigation implementation and paired randomness

The relative-age correction is a within-pool linear adjustment; it does not test non-linear corrections or other forms of calibration. Birth-quarter quotas enforce proportional representation based on the current candidate pool. Bio-banding depends on the assumed maturity-estimation noise and the choice of three bands. Rotating slots use one specific window and do not rotate the final stage by default. Different operational choices could produce different results.

For RQ3, stochastic selection uses random streams separated from performance, dropout, and subjective judgement. However, policies can create different candidate pools. Maturity-estimation and stochastic-selection draws are therefore not guaranteed to match identical athlete-level random draws across policies. Comparisons are paired by seed and test-cohort configuration, but not every stochastic draw is matched athlete by athlete.

### 12.8 Computational reproducibility

The project provides deterministic seed handling, experiment scripts, tests, and a CI workflow. Raw experiment CSV files are written to `results/`, which is ignored by Git; the scripts, reports, and figures are tracked. The dependency declarations use minimum supported versions rather than a fully locked environment. Re-running the experiments with the same seeds is supported, but exact numerical identity across all future dependency versions is not guaranteed without a version lock or containerised environment.

---

## 13. Further research and recommended extensions

The following extensions would strengthen the study. They are **recommendations for future work**, not experiments completed in this project.

### 13.1 A fully longitudinal feedback model

The most important extension would be to simulate the same athletes over multiple seasons. Athlete identities, training histories, exposure, selection status, and dropout would persist over time. Selection policies would determine access to coaching and playing opportunities; those opportunities would influence future skill development and performance; and the selector could be retrained using the longitudinal data it helped generate.

A factorial design could distinguish four conditions:

| Condition | Exposure affects later performance | Selector is retrained |
|---|---|---|
| Baseline | No | No |
| Exposure only | Yes | No |
| Retraining only | No | Yes |
| Full feedback | Yes | Yes |

This would allow the main effects and interaction between individual-level exposure and model retraining to be estimated in a single coherent longitudinal system. It would also more closely represent the original idea of a feedback process across athletes' development pathways.

### 13.2 Parameter sensitivity analysis

A systematic sensitivity analysis should vary the maturation correlation, initial maturation weight, maturation decay, performance-noise level, exposure gain, exposure weight, and dropout probability. This would identify the conditions under which RAE and feedback effects become stronger or weaker, and whether the ranking of mitigation strategies is robust to alternative assumptions.

A suitable design could combine one-at-a-time parameter sweeps for interpretation with a factorial or Latin-hypercube design for interactions. Results should report not only mean outcomes but also uncertainty across seeds and sensitivity to the selected parameter ranges.

### 13.3 More complete mitigation trade-off curves

The current RQ3 experiments use two strengths for each intervention. Future work could evaluate more values between zero and one for relative-age adjustment, quotas, and bio-banding, and more rotation shares and windows. Bio-banding should also be tested under multiple maturity-estimation error levels and alternative numbers of bands.

Such experiments could identify Pareto frontiers between selection disparity, high-talent loss, and regret, rather than selecting a single intervention intensity. They could also introduce operational measures, such as the data collection burden and measurement uncertainty associated with maturity assessment.

### 13.4 Stronger statistical design

Future experiments should consider more independent seeds, pre-specified primary comparisons, and an appropriate correction or hierarchical model for multiple condition-level comparisons. For RQ2, a formal equivalence or non-inferiority framework could help distinguish evidence of negligible retraining drift from a simple failure to detect a difference.

### 13.5 Broader fairness dimensions and human oversight

A more comprehensive model could include multiple sports, sex, socioeconomic context, geographic access, injuries, and other factors that influence development opportunities. It should also evaluate the role of human review, contestability, and explanations for selection recommendations. In real deployments, fairness audits should be accompanied by governance of sensitive athlete data and clear accountability for final decisions.

---

## 14. Reproducibility

### 14.1 Environment setup

The project requires Python 3.11. With Conda installed, create and activate the environment from the repository root:

```powershell
conda env create -f environment.yml
conda activate rae-rebuild
python -m pip install -e ".[dev]"
```

### 14.2 Running code-quality checks and tests

The repository defines an aggregate Makefile target:

```bash
make check
```

On Windows PowerShell, or on systems without GNU Make, run the underlying commands directly:

```powershell
python -m ruff check src tests experiments
python -m ruff format --check src tests experiments
python -m pytest
```

To format the code rather than only check it:

```powershell
python -m ruff format src tests experiments
```

### 14.3 Reproducing RQ1

Run each model architecture separately:

```powershell
python -m experiments.run_rq1 --seeds 20 --model linear --athletes 20000
python -m experiments.run_rq1 --seeds 20 --model linear_by_stage --athletes 20000
python -m experiments.run_rq1 --seeds 20 --model gbm --athletes 20000
```

Then compute summary statistics and paired differences and generate figures:

```powershell
python -m experiments.analyze_rq1
python -m experiments.plot_rq1
```

### 14.4 Reproducing RQ2

Part A — across selection stages:

```powershell
python -m experiments.run_rq2 --part stages --seeds 10 --athletes 20000
```

Part B — across successive cohorts, run each model separately:

```powershell
python -m experiments.run_rq2 --part generations --model linear --seeds 10 --athletes 20000
python -m experiments.run_rq2 --part generations --model linear_by_stage --seeds 10 --athletes 20000
python -m experiments.run_rq2 --part generations --model gbm --seeds 10 --athletes 20000
```

After Part A and all three Part B runs have completed, generate the RQ2 figures:

```powershell
python -m experiments.plot_rq2
```

If raw generation CSV files already exist and only the summary and paired-comparison files need to be regenerated, use the relevant `--analyze-existing` option for each model.

### 14.5 Reproducing RQ3

Run the reported RQ3 experiment and generate its figures:

```powershell
python -m experiments.run_rq3 --seeds 20 --model linear --athletes 20000
python -m experiments.plot_rq3 --model linear
```

Summary and paired-difference files can be regenerated from an existing raw CSV without rerunning the simulation:

```powershell
python -m experiments.run_rq3 --model linear --analyze-existing
```

### 14.6 Experiment outputs

Experiment runners write raw results and summary tables under `results/`. This directory is ignored by Git, so raw CSV files are not versioned. The scripts, tests, methodology, and report figures needed to reproduce and interpret the study are tracked in the repository. Generated raw CSV files should be retained locally when reproducing or extending the analysis.

---

## 15. Conclusions

This project developed a controlled simulation of relative-age bias and feedback mechanisms in youth talent selection. By generating latent talent independently of birth date, it separates the underlying potential of athletes from the maturation-related differences that can influence observed performance and selection. The model then allows historical selectors, ML models, exposure mechanisms, and mitigation policies to be compared under reproducible conditions.

The RQ1 experiments show that ML selectors do not inevitably amplify the Relative Age Effect. Their behaviour depends on the training target, feature availability, and architecture. In the tested configurations, ML improves overall retention of high-talent athletes and measured selection efficiency, but it does not consistently improve fairness across birth quarters. This demonstrates why selection quality cannot be assessed through aggregate efficiency alone.

The RQ2 experiments show that disparity can accumulate across selection stages and that exposure can add to this effect. The magnitude depends on the selector: explicit exposure has a larger impact on the memoryless performance selector than on the Scout with memory. In the separate retraining experiment, the first ML deployment changes outcomes relative to the historical baseline, but no statistically distinguishable additional deterioration is detected from generation 1 to generation 5. This conclusion applies to repeated retraining on independent cohorts with selector state transferred between generations; it does not rule out cumulative feedback in a persistent longitudinal system.

The RQ3 experiments show that mitigation strategies target different fairness dimensions. Full relative-age adjustment and full birth-quarter quotas are most effective at reducing Q1/Q4 disparity and the EO Gap. Bio-banding produces the largest gains in high-talent retention and regret, but leaves residual relative-age disparity. Rotating slots do not improve the tested fairness measures and can reduce selection efficiency.

The broader conclusion is that fairness in algorithmic talent selection cannot be reduced to a single metric or a single intervention. Models trained on historical decisions and outcomes operate within systems that distribute opportunities, and those opportunities can affect the data available for future decisions. Responsible use would require transparent targets, subgroup audits, attention to selective labels, careful measurement of maturation, human oversight, and evaluation across multiple dimensions of fairness and well-being.

The simulation provides a reproducible framework for exploring these mechanisms. Its conclusions remain conditional on its assumptions, and the next research step should be a fully longitudinal model in which athlete histories and development opportunities persist over time. Until then, the project should be understood as a mechanism-oriented simulation study, not as an empirical assessment or predictive tool for real-world athletes.

---

## References

[1] S. Cobley, J. Baker, N. Wattie, and J. McKenna, “Annual age-grouping and athlete development: a meta-analytical review of relative age effects in sport,” *Sports Medicine*, vol. 39, no. 3, pp. 235–256, 2009. https://doi.org/10.2165/00007256-200939030-00005

[2] N. Wattie, S. Cobley, and J. Baker, “Towards a unified understanding of relative age effects,” *Journal of Sports Sciences*, vol. 26, no. 13, pp. 1403–1409, 2008. https://doi.org/10.1080/02640410802233034

[3] S. P. Cumming, R. S. Lloyd, J. L. Oliver, J. C. Eisenmann, and R. M. Malina, “Bio-banding in sport: applications to competition, talent identification, and strength and conditioning of youth athletes,” *Strength & Conditioning Journal*, vol. 39, no. 2, pp. 34–47, 2017. https://doi.org/10.1519/SSC.0000000000000281

[4] Q. Tang, X. Wei, and B. Tan, “The role of machine learning in talent identification for team sports: a systematic review,” *Journal of Sports Science & Medicine*, vol. 25, no. 1, pp. 58–83, 2026. https://doi.org/10.52082/jssm.2026.58

[5] C. Butcher, J. O'Brien-Smith, J. Fransen, and M. Smith, “Reducing the influence of biological maturity on talent selection and development in youth team sports: A systematic review of interventions,” *International Journal of Sports Science & Coaching*, vol. 21, no. 5, pp. 3468–3481, 2026. https://doi.org/10.1177/17479541261466494

[6] L. Floridi, J. Cowls, M. Beltrametti, R. Chatila, P. Chazerand, V. Dignum, C. Luetge, R. Madelin, U. Pagallo, F. Rossi, B. Schafer, P. Valcke, and E. Vayena, “AI4People—An Ethical Framework for a Good AI Society: Opportunities, Risks, Principles, and Recommendations,” *Minds and Machines*, vol. 28, pp. 689–707, 2018. https://doi.org/10.1007/s11023-018-9482-5

[7] European Commission, High-Level Expert Group on Artificial Intelligence, *Ethics Guidelines for Trustworthy AI*, 2019. https://doi.org/10.2759/346720

---
