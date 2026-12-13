# Flood Risk Prediction Across Regions of Bangladesh Using Classical Machine Learning
### A Leave-One-Region-Out (LORO) Evaluation of Spatial Generalization, Leakage Mechanisms, and Post-Hoc Remedies

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple.svg)](https://shap.readthedocs.io/)
[![Track](https://img.shields.io/badge/Phitron%20AI%2FML%20Thesis-Group%20AIMS%20(2026)-lightgrey.svg)](#authors--contributions)

> **Thesis Track:** Phitron — AI/ML Thesis Track (Group AIMS, October 2026)  
> **Supervisor:** Arif Shakil  
> **Authors:** **Tanjip Surait Mahdin**<sup>1</sup>, **Md. Akhlakur Rahman Zowarder**<sup>2</sup>, Iftikar Rahaman<sup>3</sup>, Md. Shariyar Akbar<sup>4</sup>, Hridoy Das<sup>5</sup>

---

## Executive Summary (For Quick Academic Review)

Machine-learning studies on Bangladesh flood occurrence routinely report **94.9%–97.6% accuracy** on the widely used **Gauhar et al. (2021)** meteorological station dataset (`20,544` station-month records, `33` BMD stations, `1948–2013`). However, prior work pools all stations together and evaluates on **random 80/20 splits or random *k*-fold CV**, meaning a model predicting a flood at a given station in one month has already seen other months of **that exact same station** and **nearby stations** during training.

This thesis rigorously audits how much of that headline performance survives when a model must predict floods in an **unseen administrative division (Leave-One-Region-Out, LORO)** or an **unseen weather station (Leave-One-Station-Out, LOSO)**, and diagnoses the underlying mechanism:

1. **Significant Generalization Gap:** Across four classical classifiers (Logistic Regression, Random Forest, XGBoost, LightGBM), moving from a 10-repeat random 80/20 split (`F1 ≈ 0.94`, `ROC-AUC = 0.996` for boosted trees) to LORO drops mean F1 by **0.11–0.15** (`0.724–0.827`), significant across all four models at division level (`n = 8`, Wilcoxon $p \le 0.0156$) and for all tree-based models at station level (`n = 31`, $p \le 0.0115$). Because ROC-AUC sits near its ceiling (`0.971–0.978`), it masks the severity of the loss—**PR-AUC falls from `0.985` to `0.844–0.880`** for boosted trees.
2. **Inflation is Spatial (Station Memory), Not Temporal or Regional:** A temporal holdout (train $\le 2000$, test $> 2000$) costs only `~0.01` F1, and a joint space-time block is no worse than LORO (`Pooled F1 = 0.865` vs. `0.860` for LightGBM). Dropping static coordinates (`Latitude`, `Longitude`, `Altitude`) lowers random-split F1 by `0.02–0.07`, confirming coordinate fingerprinting, yet leaves an `0.08–0.11` gap. Crucially, a **leakage ladder on identical rows** proves the entire loss happens when a station's own history is removed (**Random $\rightarrow$ LOSO: `-0.107` F1**), whereas removing same-division neighbours adds zero further loss (**LOSO $\rightarrow$ LORO: `+0.007` F1**).
3. **Cheap Post-Hoc Remedies Fail for Boosted Trees:** Validation-tuned thresholds from other regions, group-aware `OOFThr`, Platt calibration, and Saerens-style EM prior-shift correction each change LORO F1 by less than `0.02` (closing at most a few percent of the gap). Even an **oracle threshold** using held-out labels closes only **16–18%** of the division-level gap for XGBoost/LightGBM. Only a threshold learned from half of a **station's own labels** recovers **51–67%** of the station-level gap—showing that useful thresholds are station-specific, not regional.
4. **Refuting Initial Hypotheses & Isolating Label-Quality Suspects:** The coastal-versus-inland flood-mechanism hypothesis was **not supported** (coastal divisions actually scored higher, largely driven by Dhaka). Weather-only adversarial validation (`StratifiedGroupKFold` by station) showed marginal covariate shift does not predict division damage (Spearman $\rho = -0.04$). Instead, Dhaka's poor division score (`F1 = 0.624` mean; `0.663` LightGBM) is driven by a **single anomalous station** (`Dhaka`: `732` rows, `10` floods, `Rain AUC = 0.697`, random-split `F1 = 0.087`, LORO `F1 = 0.014`), whereas the other three Dhaka-division stations score `0.81–0.85` under LORO. Removing `Dhaka` and `Srimangal` cuts the normalized PR-AUC gap roughly in half.
5. **Structure-Aware Uncertainty & Reliability Rules:** Because `64.3%` of flagged station-months fall in months where $\ge 50\%$ of stations are simultaneously flagged, station errors are clustered. Division-cluster bootstrap intervals are **1.54–1.63× wider** than naive station bootstrap intervals. We also establish a **minimum-30-positive reliability rule** for group-level metrics.

---

## Table of Contents

1. [Problem Statement & Research Questions](#problem-statement--research-questions)
2. [Dataset, Preprocessing & Feature Engineering](#dataset-preprocessing--feature-engineering)
3. [Models & Experimental Design](#models--experimental-design)
4. [Key Empirical Results](#key-empirical-results)
   - [4.1 Random-Split Baseline vs. LORO & LOSO](#41-random-split-baseline-vs-loro--loso)
   - [4.2 Statistical Significance & Cluster Bootstrap Intervals](#42-statistical-significance--cluster-bootstrap-intervals)
   - [4.3 Reference Predictors & Decomposing the Score](#43-reference-predictors--decomposing-the-score)
   - [4.4 Regional Variation & Coastal Hypothesis Test](#44-regional-variation--coastal-hypothesis-test)
   - [4.5 Post-Hoc Thresholding, Calibration & Prior-Shift Correction](#45-post-hoc-thresholding-calibration--prior-shift-correction)
   - [4.6 Mechanism: Station Memory, Covariate Shift & Anomalous Stations](#46-mechanism-station-memory-covariate-shift--anomalous-stations)
   - [4.7 SHAP Model-Behavior Analysis](#47-shap-model-behavior-analysis)
5. [Limitations & Future Work](#limitations--future-work)
6. [Repository Structure (Modular Research Pipeline)](#repository-structure-modular-research-pipeline)
7. [Reproducibility & How to Run](#reproducibility--how-to-run)
8. [Authors & Contributions](#authors--contributions)
9. [Citation & References](#citation--references)

---

## Problem Statement & Research Questions

Prior Bangladesh flood-classification work on the Gauhar et al. (2021) station dataset reports accuracies between **85.8% and 97.6%**, creating the impression that meteorological flood occurrence prediction is nearly solved. Yet **every prior study shuffles rows across all stations**, allowing temporal autocorrelation and static station coordinates to leak station identity between train and test splits. For national disaster management, an early-warning model is most needed where monitoring is sparse or absent—an unseen district or division.

This research systematically answers **six research questions**:

| ID | Research Question | Verdict Summary |
| :--- | :--- | :--- |
| **RQ1** | How much do Accuracy, F1, PR-AUC, and ROC-AUC drop from random 80/20 to LORO? | Mean F1 drops **0.11–0.15** (`0.94` $\rightarrow$ `0.72–0.83`); PR-AUC drops **0.06–0.14** (`0.94–0.98` $\rightarrow$ `0.84–0.88`); ROC-AUC drops only **0.01–0.03** due to ceiling effects. |
| **RQ2** | Is the generalization gap statistically significant, and does it persist at station level (LOSO)? | **Yes.** Significant at division level (`n=8`, $p_W \le 0.0156$) for all 4 models and at station level (`n=31`, $p_W \le 0.0115$) for all 3 tree models. Division-cluster CIs are **1.5–1.6× wider** than naive CIs. |
| **RQ3** | Is inflation caused by spatial leakage, temporal leakage, or coordinate shortcuts? | **Spatial (specifically station memory).** Temporal holdout costs `~0.01` F1; space-time block equals LORO; coordinates explain `0.02–0.07` F1; leakage ladder proves **Random $\rightarrow$ LOSO (`-0.107` F1)** carries all the loss. |
| **RQ4** | Which divisions generalize worst, and is it driven by coastal mechanisms or flood prevalence? | **Dhaka** is worst (`F1=0.624`), **Chittagong** (`0.892`) & **Mymensingh** (`0.868`) best. Coastal hypothesis **not supported**. Prevalence-controlled gap does not scale with flood rate. Dhaka is driven by one anomalous station (`Dhaka`). |
| **RQ5** | Can post-hoc threshold tuning, Platt calibration, or Saerens EM prior correction close the gap? | **No for boosted trees.** Deployable fixes change LORO F1 by `<0.02`; division oracle closes only `16–18%`. Local station labels (cross-fitted oracle) recover `51–67%` at station level. |
| **RQ6** | What do SHAP attributions reveal in the best- vs. worst-generalizing divisions? | **Rainfall** dominates identically in both Dhaka (`3.65`) and Mymensingh (`3.87`) by an order of magnitude; failure stems from a shifted weather-to-label relationship, not missing input features. |

---

## Dataset, Preprocessing & Feature Engineering

* **Source:** Public station-level meteorological dataset compiled by **Gauhar et al. (2021)** ([`n-gauhar/Flood-prediction`](https://github.com/n-gauhar/Flood-prediction)), merging Bangladesh Meteorological Department (BMD) monthly weather records with historical flood event labels from newspapers, annual reports, and research literature.
* **Scale:** `20,544` station-month records across `33` BMD stations in `8` administrative divisions over `65` years (`1948–2013`, `792` unique year-months).
* **Critical Label Correction:** In the raw CSV, non-flood months are left blank (`NaN`, `79.9%` of rows) rather than recorded as `0`. Dropping `NaN` rows would discard 78% of the dataset and invert class balance. Treating `NaN` as `0` yields **4,132 flood rows (20.1%)** and **16,412 non-flood rows (79.9%)**, giving an always-no-flood accuracy floor of **79.9%**.
* **Division Mapping & Coastal Flag:** Every station is explicitly mapped to one of Bangladesh's 8 divisions (`0` unmapped stations verified programmatically). `Barisal`, `Chittagong`, and `Khulna` are flagged as coastal solely for post-hoc hypothesis testing. Division and station identifiers are **strictly excluded** from model features.

| Division | Stations | Rows | Flood Rows | Flood Rate | Coastal Flag |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Barisal** | 4 | 2,328 | 569 | 24.4% | Yes |
| **Chittagong** | 13 | 7,428 | 1,953 | 26.3% | Yes |
| **Dhaka** | 4 | 2,292 | 189 | 8.2% | No |
| **Khulna** | 4 | 2,676 | 312 | 11.7% | Yes |
| **Mymensingh** | 1 | 792 | 123 | 15.5% | No |
| **Rajshahi** | 3 | 2,028 | 302 | 14.9% | No |
| **Rangpur** | 2 | 1,512 | 407 | 26.9% | No |
| **Sylhet** | 2 | 1,488 | 277 | 18.6% | No |
| **All** | **33** | **20,544** | **4,132** | **20.1%** | — |

* **12 Model Features:**
  * *Atmospheric (7):* `Max Temp`, `Min Temp`, `Rainfall`, `Relative Humidity`, `Wind Speed`, `Cloud Coverage`, `Bright Sunshine`.
  * *Static Station Geography (3):* `Latitude`, `Longitude`, `Altitude` (retained to match prior work, then explicitly ablated in Section 4.3).
  * *Cyclic Seasonality (2):* `Month_sin` $= \sin(2\pi m / 12)$, `Month_cos` $= \cos(2\pi m / 12)$.
  * *Collinearity Check:* All 12 features are retained (trees tolerate collinearity; LR uses L2 regularization). Only one pair exceeds $|r| > 0.8$: `Min Temp` and `Cloud Coverage` ($r = 0.828$).

---

## Models & Experimental Design

* **Classifiers & Imbalance Handling:** To avoid minority-row duplication leakage noted in prior oversampling studies, class imbalance is handled strictly via **class weighting** (no SMOTE/ROS):
  * **Logistic Regression** (L2, standardized per training split, `class_weight="balanced"`, tuned `C = 100`, CV F1 = `0.8335`)
  * **Random Forest** (`class_weight="balanced_subsample"`, tuned `200` trees, `max_depth = 16`, `min_samples_leaf = 2`, CV F1 = `0.9301`)
  * **XGBoost** (`scale_pos_weight = (1-p)/p`, tuned `300` trees, `max_depth = 8`, `lr = 0.05`, `subsample = 0.85`, CV F1 = `0.9354`)
  * **LightGBM** (`class_weight="balanced"`, tuned `200` trees, `num_leaves = 63`, `lr = 0.05`, CV F1 = `0.9360`)
* **Hyperparameter Tuning:** 12-iteration `RandomizedSearchCV` (5-fold stratified CV, F1 scoring) on the pooled training split (`RANDOM_STATE = 42`), plus a **nested 3-fold `GroupKFold` re-tuning** control inside every LORO fold to prove the gap is not an artifact of random-fold tuning.
* **Reliability Rule (`MIN_RELIABLE_POSITIVES = 30`):** Groups with fewer than 30 flood-positive rows produce unstable F1 noise (e.g., `Dhaka` station with 10 positives scores `F1 = 0.016`, while `Chittagong (City-Ambagan)` with 15 positives scores `0.991`). All `8` divisions satisfy $\ge 30$ positives; `31` of `33` stations satisfy it for LOSO headline averages.

---

## Key Empirical Results

### 4.1 Random-Split Baseline vs. LORO & LOSO

| Model | Protocol | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | PR<sub>n</sub> | MCC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Random 80/20 (10×) | `.9246 ± .003` | `.7474 ± .009` | `.9439 ± .006` | `.8342 ± .005` | `.9830 ± .001` | `.9409` | `.9260` | `.7953` |
| | **LORO** (`n=8`) | `.884 ± .032` | `.628 ± .157` | `.906 ± .099` | `.7235 ± .106` | `.9729 ± .020` | `.8833` | `.8590` | `.6828` |
| | **LOSO** (`n=31`) | `.910 ± .079` | `.729 ± .235` | `.942 ± .113` | `.7895 ± .166` | `.9933 ± .007` | `.9746` | — | — |
| **Random Forest** | Random 80/20 (10×) | `.9731 ± .002` | `.9274 ± .009` | `.9397 ± .008` | `.9334 ± .004` | `.9944 ± .001` | `.9807` | `.9758` | `.9166` |
| | **LORO** (`n=8`) | `.930 ± .032` | `.817 ± .154` | `.819 ± .159` | `.7962 ± .092` | `.9765 ± .014` | `.8683` | `.8434` | `.7684` |
| | **LOSO** (`n=31`) | `.946 ± .053` | `.888 ± .155` | `.866 ± .179` | `.8510 ± .142` | `.9899 ± .014` | `.9534` | — | — |
| **XGBoost** | Random 80/20 (10×) | `.9761 ± .002` | `.9290 ± .008` | `.9539 ± .006` | `.9412 ± .004` | `.9955 ± .001` | `.9849` | `.9811` | `.9263` |
| | **LORO** (`n=8`) | `.921 ± .037` | `.748 ± .177` | `.869 ± .070` | `.7898 ± .106` | `.9706 ± .022` | `.8438` | `.8172` | `.7539` |
| | **LOSO** (`n=31`) | `.939 ± .053` | `.841 ± .205` | `.881 ± .145` | `.8359 ± .158` | `.9852 ± .031` | `.9383` | — | — |
| **LightGBM** | Random 80/20 (10×) | `.9753 ± .002` | `.9267 ± .007` | `.9525 ± .006` | `.9394 ± .004` | `.9955 ± .001` | `.9849` | `.9812` | `.9241` |
| | **LORO** (`n=8`) | `.937 ± .027` | `.787 ± .133` | `.889 ± .070` | **.8269 ± .082** | **.9778 ± .013** | `.8802` | `.8593` | `.7951` |
| | **LOSO** (`n=31`) | `.947 ± .043` | `.863 ± .169` | `.898 ± .135` | **.8593 ± .123** | `.9911 ± .012` | `.9646` | — | — |

> **Key Observation:** Notice the **ranking flip** across metrics—under random split, XGBoost leads (`F1 = 0.9412`); under LORO, LightGBM leads by F1 (`0.8269`), while Logistic Regression ties/edges out LightGBM on PR-AUC (`0.8833` vs. `0.8802`). More flexible tree models lose the most transferable skill.

![F1 Random Split vs Leave-One-Region-Out](results/loro_vs_baseline_f1.png)

---

### 4.2 Statistical Significance & Cluster Bootstrap Intervals

Because flood labels behave as regional events (`64.3%` of flagged station-months occur in year-months where $\ge 50\%$ of stations are flagged; multi-station division-months agree `75.1%` of the time; 1-month persistence is `0.526` vs. `0.119`), stations are **not independent**. We report both one-sample parametric/nonparametric tests and **5,000-draw division-cluster & year-block bootstrap CIs**:

| Level | Model | $n$ | Base F1 | Group F1 | F1 Gap (95% Bootstrap CI) | $t$-test $p$ | Wilcoxon $p$ | Naive vs. Cluster Width Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LORO** | Logistic Regression | 8 | `.8342` | `.7235` | `.111` `[.049, .182]` | `.0208` | `.0078` | — |
| **LORO** | Random Forest | 8 | `.9334` | `.7962` | `.137` `[.079, .197]` | `.0040` | `.0156` | — |
| **LORO** | XGBoost | 8 | `.9412` | `.7898` | `.151` `[.088, .227]` | `.0050` | `.0078` | — |
| **LORO** | LightGBM | 8 | `.9394` | `.8269` | `.113` `[.064, .168]` | `.0062` | `.0078` | — |
| **LOSO** | Logistic Regression | 31 | `.8342` | `.7895` | `.045` `[-.025, .153]` | `.1440` | `.2990` | `1.54×` |
| **LOSO** | Random Forest | 31 | `.9334` | `.8510` | `.082` `[.030, .185]` | `.0031` | `.0115` | `1.59×` |
| **LOSO** | XGBoost | 31 | `.9412` | `.8359` | `.105` `[.041, .219]` | `.0008` | `.0002` | `1.63×` |
| **LOSO** | LightGBM | 31 | `.9394` | `.8593` | `.080` `[.031, .165]` | `.0010` | `.0008` | `1.60×` |

---

### 4.3 Reference Predictors & Decomposing the Score

1. **Reference Predictors (No Weather Features):**
   - `Majority (never flood)`: Random Acc `0.799`, F1 `0.000`; LORO Acc `0.817`, F1 `0.000`.
   - `Persistence (last month's flag)`: Random F1 `0.525` (`AUC 0.703`); LORO F1 `0.446` (`AUC 0.666`).
   - `Month Climatology`: Random F1 `0.651` (`AUC 0.896`); LORO F1 `0.578` (`AUC 0.886`).
   - `Station-Month Climatology` (random OOF): `ROC-AUC = 0.930`, best-threshold `F1 = 0.695` (`+0.038` AUC over month-only climatology).
   - *Takeaway:* Seasonality gives a high floor, and LightGBM's LORO F1 (`0.827`) adds substantial real skill above climatology (`0.578`).
2. **Coordinate Ablation (Removing `Latitude`, `Longitude`, `Altitude`):**
   - Random-split F1 drops `0.06–0.07` for trees (`0.939` $\rightarrow$ `0.869` LightGBM) and `0.021` for LR, proving static coordinates act as station fingerprints.
   - LORO F1 also drops slightly for trees (`0.827` $\rightarrow$ `0.762` LightGBM), leaving an `0.08–0.11` gap. Thus, coordinates explain part—but not all—of the inflation.
3. **Temporal vs. Space-Time Block (Cutoff Year `2000`):**
   - `Temporal-only` (train $\le 2000$, test $> 2000$, all stations): LightGBM `F1 = 0.931` (`AUC = 0.991`), costing only `~0.01` F1.
   - `Space-time block` (unseen division AND unseen future $> 2000$): LightGBM `Pooled F1 = 0.865` (`PR-AUC = 0.908`), matching `Pooled LORO F1 = 0.860`. **Withholding the future costs nothing beyond holding out the region.**
4. **Nested Group-Aware Hyperparameter Tuning (`GroupKFold`):**
   - Re-tuning inside each LORO fold gives LightGBM `0.8194` vs. original `0.8269` (paired Wilcoxon $p = 0.461$), and fixing `scale_pos_weight` to training rows only changes XGBoost by `0.002`. **The gap is not a tuning artifact.**

---

### 4.4 Regional Variation & Coastal Hypothesis Test

| Division | Rows | Flood Rate | Coastal? | F1 (Random) | F1 (LORO, 4-Model Mean) | F1 Gap | PR<sub>n</sub> (Rand $\rightarrow$ LORO) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dhaka** | 2,292 | `.082` | No | `.795` | **.624** | `.171` | `.862` $\rightarrow$ **`.532`** |
| **Khulna** | 2,676 | `.117` | Yes | `.810` | `.761` | `.049` | `.938` $\rightarrow$ `.916` |
| **Rajshahi** | 2,028 | `.149` | No | `.857` | `.733` | `.124` | `.938` $\rightarrow$ `.808` |
| **Mymensingh** | 792 | `.155` | No | `.923` | **.868** | `.055` | `.991` $\rightarrow$ `.977` |
| **Sylhet** | 1,488 | `.186` | No | `.898` | `.799` | `.100` | `.977` $\rightarrow$ `.854` |
| **Barisal** | 2,328 | `.244` | Yes | `.896` | `.836` | `.061` | `.953` $\rightarrow$ `.906` |
| **Chittagong** | 7,428 | `.263` | Yes | `.959` | **.892** | `.067` | `.989` $\rightarrow$ `.929` |
| **Rangpur** | 1,512 | `.269` | No | `.913` | `.761` | `.152` | `.949` $\rightarrow$ `.836` |

* **Coastal Hypothesis Rejected:** Coastal divisions scored **higher** than inland divisions on every model (e.g., LightGBM `0.854` coastal vs. `0.810` inland; dropping Dhaka reduces the difference to `0.007`).
* **Prevalence-Controlled Gap:** Comparing identical division rows under random split vs. LORO shows the F1 gap does **not** correlate with flood prevalence (Spearman $\rho \in [-0.14, +0.43]$, all non-significant).

![Per-division LORO F1 by model](results/per_division_loro_f1.png)

---

### 4.5 Post-Hoc Thresholding, Calibration & Prior-Shift Correction

We tested region-aware `OOFThr`, out-of-fold Platt scaling (`Cal@0.5`), deployable Saerens EM prior correction (`CalEM@ExpF1`), known-prior upper bound (`CalKnown@ExpF1`), and an oracle threshold—plus an **oracle optimism null** on random-split OOF predictions:

| Level | Model | Default | OOFThr | Cal@0.5 | CalEM@ExpF1 | CalKnown@ExpF1 | Oracle (In-Sample) | Cross-Fit Oracle (% Gap Closed) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LORO** | Logistic Regression | `.723` | `.772` | `.786` | `.778` | `.810` | `.838` | `.826` *(baseline artifact)* |
| **LORO** | Random Forest | `.796` | `.795` | `.803` | `.783` | `.811` | `.843` | `.833` (`27%`) |
| **LORO** | XGBoost | `.790` | `.776` | `.783` | `.794` | `.796` | `.818` | `.808` (`12%`) |
| **LORO** | **LightGBM** | `.827` | `.819` | `.828` | `.823` | `.830` | `.845` | `.833` (**`5%`**) |
| **LOSO** | **LightGBM** | `.859` | `.851` | `.859` | `.852` | `.871` | `.931` | `.913` (**`67%`**) |

* **Why Boosted-Tree Remedies Fail:** Reliability curves show calibration errors differ in **sign** by region (Dhaka and Sylhet are over-confident at high probabilities; Chittagong is under-confident). A global Platt fit increases LightGBM's mean ECE (`0.0484` $\rightarrow$ `0.0615`), and Saerens EM cannot repair regional misranking.
* **Why Logistic Regression Looks Fixable (and Why It's Misleading):** The no-shift null reveals LR's class-weighted `0.5` threshold loses `0.087–0.119` F1 even with **no shift**; only `0.026` (division) / `0.032` (station) is shift-attributable.
* **Local Labels Help, Regional Labels Do Not:** A cross-fitted threshold learned from half of a **station's own months** recovers **51–67%** of the station-level gap for boosted trees (`0.054` F1 gain vs. `≤ 0` null), whereas a division-level cross-fitted oracle closes only `5–27%`.

---

### 4.6 Mechanism: Station Memory, Covariate Shift & Anomalous Stations

1. **The Leakage Ladder (on all `20,544` identical rows):**
   * **Random OOF** (same station seen): Mean F1 = **`0.885`**, Normalized PR-AUC = **`0.946`**, AUC = **`0.990`**.
   * **LOSO** (same-region neighbours seen, station unseen): Mean F1 = **`0.777`**, PR<sub>n</sub> = **`0.814`**, AUC = **`0.968`** $\rightarrow$ **Station Memory = `0.107` F1** (`0.116` LightGBM, `0.130` RF, `0.146` XGB, `0.039` LR).
   * **LORO** (neither seen): Mean F1 = **`0.784`**, PR<sub>n</sub> = **`0.845`**, AUC = **`0.974`** $\rightarrow$ **Region Shift = `-0.007` F1**.
   * *Conclusion:* Administrative divisions are not the unit of transfer—models rely on **station-specific memory** that regional neighbours do not supply.
2. **Weather-Only Adversarial Validation (`StratifiedGroupKFold` by station):**
   * Chittagong is the most distinguishable division by weather (`AdvAUC = 0.770`) yet generalizes best (`F1 = 0.892`), while Dhaka is indistinguishable (`AdvAUC = 0.439`) yet fails worst (`F1 = 0.624`). Correlation between adversarial AUC and F1 gap is $\rho = -0.04$.
3. **One Anomalous Station Drives the Dhaka Result:**
   * `Dhaka` station (`732` rows, `10` flood months, `1.4%` prevalence) scores **Rain AUC = `0.697`** (vs. `≥ 0.977` at all other 32 stations; median `0.996`) and fails even under random split (`F1 = 0.087`, LORO `F1 = 0.014`).
   * The other three Dhaka-division stations (`Faridpur`, `Madaripur`, `Tangail`) achieve **LORO F1 = `0.807–0.850`** (LightGBM).
   * Removing `Dhaka` station drops LightGBM's normalized PR-AUC gap from **`0.108` $\rightarrow$ `0.051`** (XGBoost `0.150` $\rightarrow$ `0.076`); removing both `Dhaka` and `Srimangal` cuts it to **`0.040`** (XGBoost `0.063`).

---

### 4.7 SHAP Model-Behavior Analysis

Following **Ford et al. (2026)**, `TreeExplainer` SHAP values on held-out division rows of LightGBM are interpreted strictly as **model-behavior evidence**:

| Rank | Feature | Mean \|SHAP\| — Dhaka (Worst, `F1=0.663`) | Mean \|SHAP\| — Mymensingh (Best, `F1=0.930`) |
| :---: | :--- | :---: | :---: |
| 1 | `Rainfall` | **3.653** | **3.867** |
| 2 | `Min Temp` | 0.311 | 0.326 |
| 3 | `Cloud Coverage` | 0.208 | 0.262 |
| 4 | `Longitude` | 0.196 | 0.240 |
| 5 | `Bright Sunshine` | 0.152 | 0.155 |
| 6 | `Relative Humidity` / `Max Temp` | 0.147 / 0.136 | 0.084 / 0.185 |

The model uses the exact same feature hierarchy in both divisions, dominated by `Rainfall` by an order of magnitude—confirming the failure in Dhaka reflects a shifted rainfall-to-label correspondence at the anomalous station rather than missing input signals.

![SHAP feature importance: Dhaka vs Mymensingh](results/shap_worst_vs_best_region.png)

---

## Limitations & Future Work

* **Monthly Resolution & Unverified Event Stamping:** Records are monthly aggregates compiled from secondary sources (`1948–2013`), with `64.3%` of flood flags occurring in multi-station regional surges; future work should evaluate daily records and event-blocked folds.
* **Atmospheric-Only Features:** No river discharge, water level (e.g., BWDB), soil moisture, DEM terrain slope, or tidal/storm-surge features are included—preventing a definitive physical test of coastal flooding.
* **Small Number of Divisions (`n = 8`):** Mymensingh contains only 1 station, giving wide division-level CIs that overlap across models; future studies should benchmark multi-basin datasets and test sequence architectures (LSTM/GRU) under strict LORO.
* **Local Adaptation vs. Global Recalibration:** Testing temporal-blocked fine-tuning or station-specific threshold calibration from short local records is a promising operational direction.

---

## Repository Structure (Modular Research Pipeline)

Rather than a single monolithic script, the research pipeline is organized into clean, sequential modules inside [`src/`](src/):

```text
.
├── README.md                                  # Complete thesis overview, methodology, results & authorship
├── requirements.txt                           # Reproducible Python dependencies
├── .gitignore                                 # Excludes original local PDF/notebook and large intermediate caches
├── data/                                      # Dataset instructions & verified 33-station metadata
│   ├── README.md                              # Source link, schema, and download instructions for FloodPrediction.csv
│   └── station_division_mapping.csv           # 33 BMD stations mapped to 8 divisions with coastal flags & flood rates
├── results/                                   # Verified thesis tables, tuned params, and figures (plus full-run outputs)
│   ├── README.md                              # Catalog of exported CSVs, JSON artifacts, and PNG figures
│   ├── tuned_hyperparameters.json             # 5-fold CV selected hyperparameters
│   ├── *.csv                                  # Summary metrics, CIs, ablations, adversarial shift & station gap tables
│   └── *.png                                  # Correlation, LORO vs. baseline, per-division F1, reliability & SHAP plots
└── src/                                       # Modular, part-by-part research pipeline
    ├── __init__.py                            # Package marker
    ├── config.py                              # Paths, seed (42), BMD station-to-division map, feature lists, grids
    ├── utils.py                               # Shared evaluation metrics, probability shifts, Platt/EM & bootstrap helpers
    ├── 01_data_preparation.py                 # Load raw CSV, NaN->0 label fix, division mapping, correlation matrix
    ├── 02_baselines_and_tuning.py             # Phase 2: RandomizedSearchCV (5-fold) + single & 10-seed random 80/20 baselines
    ├── 03_loro_loso_evaluation.py             # Phase 3: LORO (8-fold), LOSO (33/31-fold), significance tests & PR/Brier metrics
    ├── 04_ablations_and_reference.py          # Label structure, dumb baselines, coordinate ablation, temporal & space-time block, nested GroupKFold
    ├── 05_calibration_and_thresholds.py       # Val-tuned/OOFThr/Oracle thresholds, Platt + Saerens EM, ECE reliability plots, oracle null
    ├── 06_leakage_ladder_and_diagnostics.py   # Cluster/year bootstraps, adversarial weather validation, leakage ladder, Dhaka/Srimangal sensitivity
    ├── 07_shap_and_visualizations.py          # Phase 4: TreeExplainer SHAP comparison (Dhaka vs Mymensingh) & summary plots
    └── run_all.py                             # End-to-end CLI orchestrator to reproduce all CSVs and figures
```

---

## Reproducibility & How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Download the public dataset:**
   Download `FloodPrediction.csv` from [`github.com/n-gauhar/Flood-prediction`](https://github.com/n-gauhar/Flood-prediction) and place it at `data/FloodPrediction.csv` (or pass `--data path/to/FloodPrediction.csv`).
3. **Run the full pipeline or run part-by-part:**
   ```bash
   # Run every phase sequentially (note: nested GroupKFold tuning in step 04 is compute-intensive)
   python -m src.run_all --data data/FloodPrediction.csv

   # Or run individual research stages:
   python -m src.01_data_preparation --data data/FloodPrediction.csv
   python -m src.02_baselines_and_tuning
   python -m src.03_loro_loso_evaluation
   python -m src.04_ablations_and_reference
   python -m src.05_calibration_and_thresholds
   python -m src.06_leakage_ladder_and_diagnostics
   python -m src.07_shap_and_visualizations
   ```
   All tables (`.csv`), tuned parameter artifacts (`.json`), and diagnostic plots (`.png`) are automatically written to `results/`.

---

## Authors & Contributions

**Group AIMS** | **Supervisor:** Arif Shakil | **Track:** Phitron — AI/ML Thesis Track (October 2026)

| Author | Role & Primary Research Contributions |
| :--- | :--- |
| **Tanjip Surait Mahdin** | Problem formulation (RQ1–RQ6); end-to-end LORO/LOSO architecture & `>=30`-positive reliability rule; `Random → LOSO → LORO` leakage ladder; $t$/Wilcoxon tests & 5,000-draw division-cluster/year-block bootstraps; oracle optimism null, Saerens EM prior-shift analysis & `Dhaka`/`Srimangal` anomaly sensitivity; `TreeExplainer` SHAP analysis; primary thesis writing & synthesis (Abstract, Ch. 1, 3, 4, 5). |
| **Md. Akhlakur Rahman Zowarder** | Data cleaning (`NaN → 0` fix) & 33-station-to-8-division BMD mapping; cyclic seasonal features & collinearity audit; 4-classifier suite, `RandomizedSearchCV` & nested `GroupKFold` tuning control; 10-seed random baseline, reference predictors (`Majority`, `MonthClimatology`, `StationMonthClimatology`, `Persistence`), coordinate ablation & temporal/space-time block (`2000` cutoff); Ch. 3–4 drafting & modular pipeline engineering. |
| **Iftikar Rahaman** | Systematic literature synthesis across 25 Bangladesh flood-ML, ungauged-basin hydrology, and spatial-CV studies (Ch. 2 comparative tables, methodology taxonomy & research gap framing); designed and executed the coastal-vs-inland regionalization hypothesis tests (with and without Dhaka exclusions); led regional flood-rate divergence and Spearman prevalence-controlled gap analyses (`F1`, `PR_AUC_norm`, `ROC-AUC` across matched division subsets and 31 reliable stations); cross-checked model-ranking flips across metrics, assisted with regional SHAP interpretation, and co-authored Ch. 2 & Ch. 4. |
| **Md. Shariyar Akbar** | Engineered the threshold-free and prevalence-robust evaluation suite (`PR-AUC`, normalized `PR-AUC`, `MCC`, `Brier score`, `Brier skill score`, 10-bin uniform `ECE`); implemented inner `GroupKFold` Platt scaling, `OOFThr`, and `Val-tuned` vs. `Oracle` threshold experiments; designed the 5-bin uniform reliability curves and probability-distribution histograms (`raw shifted` vs. `OOF Platt`); led weather-only adversarial validation (`HistGradientBoostingClassifier` with `StratifiedGroupKFold` by station) and per-division Kolmogorov–Smirnov & standardized Wasserstein shift diagnostics; co-authored Ch. 3 & Ch. 4 calibration and shift sections. |
| **Hridoy Das** | Dataset integrity and event-level label-structure auditing across 792 year-months (`64.3%` multi-station co-occurrence, `75.1%` within-division agreement, `0.526` vs. `0.119` 1-month persistence); per-station label–rainfall consistency screening (`RainAUC` & median rainfall across all 33 BMD stations) and per-station LORO F1 gap ranking; reproducibility packaging (seed `42`, CSV/JSON artifact schema, environment specs), LaTeX bibliography curation, limitations audit, and manuscript proofreading. |

### CRediT Contribution Matrix

| Research Activity | Tanjip S. Mahdin | Md. Akhlakur R. Zowarder | Iftikar Rahaman | Md. Shariyar Akbar | Hridoy Das |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Conceptualization & Research Questions** | **Lead** | Supporting | Supporting | Supporting | — |
| **Data Curation & BMD Division Mapping** | Supporting | **Lead** | — | — | Supporting |
| **Core Modeling & Reference Baselines** | Supporting | **Lead** | Supporting | Supporting | — |
| **Coordinate Ablation & Space-Time Block** | Supporting | **Lead** | — | Supporting | — |
| **LORO/LOSO, Leakage Ladder & Cluster Stats** | **Lead** | Supporting | Supporting | Supporting | Supporting |
| **Oracle Optimism Null & Anomaly Sensitivity** | **Lead** | Supporting | — | Supporting | Supporting |
| **Literature Review & Gap Positioning** | Supporting | — | **Lead** | — | Supporting |
| **Coastal Hypothesis & Prevalence Controls** | Supporting | — | **Lead** | — | — |
| **Calibration, PR/Brier & Reliability Curves** | Supporting | — | — | **Lead** | Supporting |
| **Adversarial & Covariate-Shift Validation** | Supporting | — | Supporting | **Lead** | — |
| **Label-Structure Audit & Reproducibility** | Supporting | Supporting | — | — | **Lead** |
| **SHAP Interpretability & Visualizations** | **Lead** | Supporting | Supporting | Supporting | Supporting |
| **Manuscript Drafting & Synthesis** | **Lead** | **Co-Lead** | Supporting | Supporting | Supporting |

---

## Citation & References

If you reference this codebase or methodology in academic work, please cite:

```bibtex
@mastersthesis{mahdin2026floodloro,
  title  = {Flood Risk Prediction Across Regions of Bangladesh Using Classical Machine Learning: A Leave-One-Region-Out Evaluation of Generalization},
  author = {Mahdin, Tanjip Surait and Zowarder, Md. Akhlakur Rahman and Rahaman, Iftikar and Akbar, Md. Shariyar and Das, Hridoy},
  year   = {2026},
  month  = {October},
  school = {Phitron — AI/ML Thesis Track (Group AIMS)},
  note   = {Supervisor: Arif Shakil}
}
```

### Key Literature Cited
* Gauhar, N., Das, S., & Moury, K. S. (2021). Prediction of flood in Bangladesh using k-nearest neighbors algorithm. *ICREST*.
* Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929.
* Ploton, P., et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications*, 11, 4540.
* Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation*, 14(1), 21–41.
* Ford, E., Brunner, M. I., Christensen, H., & Slater, L. J. (2026). Interpretable feature incorporation machine-learning framework for flood magnitude estimation. *Hydrology and Earth System Sciences*, 30, 2135–2160.
* Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
