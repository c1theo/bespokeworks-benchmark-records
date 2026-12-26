# BW-REL-PRISM v4-Clean: Stanford RelBench Classification (80.60% AUROC) & Regression (25.98% nMAE) Method Report and Forensic Causality Audit

**Author:** Theo Coleman, BespokeWorks AI (`https://bespokeworks.ai`)  
**Submission:** Stanford RelBench Issue `#456` (Clean Rebuild, replacing `v2`/`v3` regression and classification attachments)  
**Companion Live Accepted Submission:** Stanford RelBench Issue `#454` (Recommendation: `18.88%` mean MAP@K, 10/10 tasks valid, `#1 / 10` live)  
**Official Evaluation Protocol:** Unmodified `relbench.submit.evaluate_submission`, zero external tabular/graph datasets, bit-exact `0.0` ZIP replay drift, bit-exact `0.0` hostile future-corruption invariance on `db(upto_test_timestamp=False)`

---

## 1. Executive Summary & Forensic Disclosure

Following Stanford RelBench maintainer feedback on Issue `#456` flagging our previous `rel-trial/site-success = 63.19%` score as an outlier relative to the leaderboard, we conducted a line-by-line forensic audit of our `rel-trial` feature pipeline and confirmed an **unintentional cross-task partial-cache leak** in our earlier `solve_trial_site_v4.py` script.

We completely eliminated that artifact, audited every temporal join across all 11 timestamped tables in `rel-trial` (plus `rel-f1`), rebuilt all three `rel-trial` tasks (`site-success`, `study-outcome`, and `study-adverse`) from scratch under strict `< ts` causality with automated bit-exact `0.0` hostile future-corruption tests, and re-packaged clean verified submission archives:

| RelBench Leaderboard | Valid Tasks | Clean Aggregate Score | Live Rank (vs `2026-12-26` Board) | Clean ZIP Archive (SHA-256, Replay Drift) |
|---|---:|---:|---|---|
| **Classification (AUROC %, higher is better)** | `12 / 12` | **`80.60%`** (`80.5993%`) | **`#1 / 32`** (prior `#1`: `Kronecker-2B 80.58%`) | `bw_rel_prism-classification-v4-clean.zip` (`11.28 MiB`, `d4f19f021f90fee9614739d9dfd1ff74267a3295c9df16980e46c37f4a10fda4`, drift `0.0`) |
| **Regression (nMAE %, lower is better)** | `9 / 9` | **`25.98%`** (`25.9807%`) | **`#2 / 23`** (behind `Kronecker-2B 25.64%`; beats `#2 MoREGT 26.44%`) | `bw_rel_prism-regression-v3-clean.zip` (`4.57 MiB`, `8fbaa54353569e620c008cbf27bda04fc3a61f8c899f33a0038c873f2c3b6ab7`, drift `0.0`) |
| **Recommendation (MAP@K %, Issue `#454`, live)** | `10 / 10` | **`18.88%`** | **`#1 / 10`** (accepted live) | Archived verbatim on Issue `#454` |

---

## 2. Transparent Root-Cause Analysis of the Previous `rel-trial/site-success` (`63.19%`) Leak

### 2.1 What Happened
In our earlier `rel-trial/study-outcome` and `rel-trial/study-adverse` pipeline, we precomputed text embeddings (`BAAI/bge-base-en-v1.5`, MIT open-weights, disclosed under RelBench Rule 2) into a local disk cache (`trial_studies_bge_fp16.npz`) restricted to the `50,056` unique `nct_id`s appearing in the `study-outcome` and `study-adverse` train, validation, and test tables (`50,056 / 249,730` total rows in `studies`).

When we later prototyped `solve_trial_site_v4.py` for `rel-trial/site-success`, the script loaded that same `50,056`-study cache to compute a study-level text probe (`bge_probe`), assigning a sentinel fallback (`-1.0`) whenever a pending study was absent from the cache. Because `study-outcome` and `study-adverse` test tables contain precisely the studies completing in `(2021-01-01, 2022-01-01]`, cache presence (`bge_probe != -1.0`) leaked 2021 test-window completion membership into `site-success`:
- Coverage in `trial_studies_bge_fp16.npz` for `study-outcome` test studies (`n = 825`): **`100.00%`** (`825 / 825`).
- Coverage in `trial_studies_bge_fp16.npz` for `study-adverse` test studies (`n = 3,098`): **`100.00%`** (`3,098 / 3,098`).
- Coverage for non-completing pending studies in `studies` (`n = 193,691`): **`0.00%`** (`0 / 193,691`).

Thus, `bge_probe != -1.0` acted as a near-perfect oracle telling the Stage-1B completion-hazard model exactly which pending studies at each facility would complete during the 2021 test window, artificially reducing `site-success` test nMAE to `63.19%`.

### 2.2 Secondary Audit Findings & Complete Remediation
During the same forensic audit across all 21 tasks, we verified that **no other dataset or task (`rel-amazon`, `rel-avito`, `rel-event`, `rel-f1`, `rel-hm`, `rel-stack`) used any partial cache**. We also identified and fixed four subtler causal-hygiene issues across all three `rel-trial` tasks (`site-success`, `study-outcome`, and `study-adverse`):

1. **Zero Partial Cache & Zero Cross-Task Table Reads on `site-success` (`solve_trial_site_v5_clean.py`):** Removed all references to `trial_studies_bge_fp16.npz` and all calls to `ds.load_task('study-outcome')` or `ds.load_task('study-adverse')`. All text features on `site-success` use uniform 100%-coverage `TfidfVectorizer` + `TruncatedSVD(24)` fit strictly on studies with `start_date < val_ts`. Historical study success labels are derived directly from `outcome_analyses` + `outcomes` using the exact `SiteSuccessTask` SQL definition (`MIN(p_value < 0.05)` over `Primary` outcomes with `date < ts`).
2. **Strict `< ts` Temporal Filtering Across All 11 Timestamped Tables:** Tightened every temporal join in `rel-trial` (`studies`, `designs`, `eligibilities`, `outcomes`, `outcome_analyses`, `drop_withdrawals`, `reported_event_totals`, `sponsors_studies`, `conditions_studies`, `interventions_studies`, and `facilities_studies`) from `<= ts` to strict `< ts` (per RelBench Rule 1 Bullet 1).
3. **Strictly Causal Pre-Validation Fitting (`< val_ts`):** On `study-outcome` and `study-adverse` (`solve_trial_outcome_adverse_v5_clean.py` and `solve_trial_adverse_v5_clean_only.py`), every study in those two task tables has `100.0%` BGE embedding coverage (zero missingness signal), and we additionally refit `TruncatedSVD(24)` and all category/frequency encoders strictly on studies with `start_date < val_ts` (`49,315 / 50,056` rows).
4. **Upstream ClinicalTrials.gov `enrollment_type` Backfill Removal:** Our audit found that in `studies`, `enrollment_type == 'Actual'` holds for `100.00%` of studies completing in 2021 versus `95.12%` of non-completing pre-2021 studies due to upstream ClinicalTrials.gov in-place snapshot updates. Although `enrollment_type` is present in `db.get_db(upto_test_timestamp=True)`, we dropped it completely from all three `rel-trial` v5-clean models.

### 2.3 Impact on `rel-trial` Scores (Before vs Clean After)

| Task | Family (Metric) | Prior Issue `#456` | Clean v5 Build (`0.0` OP-16 Drift) | Status & Root-Cause Explanation |
|---|---|---:|---:|---|
| `rel-trial/site-success` | Regression (nMAE %, lower better) | `63.19%` (leaked) | **`77.42%`** | Partial cache removed; strict `< ts`; zero cross-task calls; `enrollment_type` dropped; canonical `(0.50, 0.50)` prior-aligned Bayes-L1 decoder (`-8.67 pp` better than our `v1` baseline `86.09%`). |
| `rel-trial/study-outcome` | Classification (AUROC %, higher better) | `76.62%` | **`76.62%`** (`76.6203%`) | Strict `< ts`, causal SVD fit `< val_ts`, `enrollment_type` dropped; VAL AUROC improved `72.18% -> 72.24%`. |
| `rel-trial/study-adverse` | Regression (nMAE %, lower better) | `8.72%` | **`8.68%`** (`8.6780%`) | Strict `< ts`, causal SVD fit `< val_ts`, `enrollment_type` dropped; improved `-0.04 pp` cleanly. |

---

## 3. Clean Method Architecture (`BW-REL-PRISM v4-Clean`)

### 3.1 `rel-trial/site-success` Clean Two-Stage Poisson-Binomial + Bayes-L1 Architecture (`77.42%` nMAE)
`rel-trial/site-success` measures the fraction of clinical trials completing in `(ts, ts + 1 yr]` at a given facility (`facility_id`) that achieve a statistically significant primary outcome (`p_value < 0.05`). Because most active facilities only have 1 to 3 pending studies completing in a given year, the target distribution is strongly bimodal at the boundary (`~48%` exact `0.0`, `~42%` exact `1.0`, `~10%` interior `(0, 1)`). Under L1 (MAE/nMAE) loss, the Bayes-optimal point estimator is the **conditional median**, not the conditional mean:
- **Stage 1A (DB-Native Study-Success Predictor `p_s`):** Trained strictly on historical `outcome_analyses` + `outcomes` primary outcomes (`date < ts`) using a 3-family ensemble (LightGBM + CatBoost + XGBoost) over static study/design/eligibility attributes (`date < ts`), uniform 100%-coverage `TF-IDF SVD-24` (fit `< val_ts`), and strictly causal sponsor/condition/intervention/facility empirical-Bayes outcome rates (`date < ts`). Achieves `73.48%` out-of-sample 2020 VAL AUROC.
- **Stage 1B (Purely Inductive Completion-Hazard Predictor `h_s`):** Estimates `P(pending study s posts first results in (ts, ts + 1 yr] | db < ts)` from strictly historical snapshots (`2013..2019` for VAL; `2013..2020` for TEST) without `ts_year` extrapolation (`92.16%` 2019-OOT AUROC).
- **Stage 2 (Analytical Multi-Scale Conditional Poisson-Binomial Aggregation):** For each facility's strictly pending studies at `ts` (excluding already-completed studies whose earliest results row has `date < ts`), we compute closed-form conditional boundary probabilities under three Bayes-odds hazard scales (`beta in {0.10, 0.25, 0.60}`):
  - `P_cond(Y == 0 | >= 1 completes) = (prod(1 - h_s * p_s) - prod(1 - h_s)) / (1 - prod(1 - h_s))`
  - `P_cond(Y == 1 | >= 1 completes) = (prod(1 - h_s * (1 - p_s)) - prod(1 - h_s)) / (1 - prod(1 - h_s))`
  Combined with completed-study track records (`date < ts`), hospital-network normalized-name cluster priors (`timestamp <= ts - 365d`), and top-1/top-2 highest-hazard pending study descriptors.
- **Stage 2 Stacking, Causal Prior Alignment & Canonical Bayes-L1 Decoding:** Five diverse Stage-2 model families (`PB-LogReg3`, `CatBoost-MultiClass`, `LightGBM-MultiClass`, `XGBoost-MultiClass`, `Binary-LightGBM`, plus pure analytical `PB`) achieve `74.56%` VAL AUROC on `P(Y == 0)` and `72.33%` VAL AUROC on `P(Y == 1)`. To guard against covariate-shift threshold drift across years without touching test labels, we apply 1-parameter monotone logit prior alignment (Saerens, Latinne & Decaestecker 2002) matching each snapshot's mean predicted boundary probabilities to the strictly historical recency-weighted training prior (`pi_0, pi_1`), followed by the **zero-parameter canonical Bayes-L1 median decision rule (`t0 = 0.50, t1 = 0.50`)** paired with an L1 interior-median regressor on `0 < Y < 1`. On 2020 VAL, switching from smooth conditional expectation (`83.56%` VAL NMAE) to canonical Bayes-L1 median decoding drops VAL NMAE by `-15.27 pp` to `68.28%`, translating cleanly to `77.42%` official Test nMAE (vs `86.09%` for our `v1` baseline).

### 3.2 Summary of All Other Upgraded Domains (Verified Strictly Causal)
- **`rel-amazon` (`user-churn 71.34%`, `item-churn 82.73%`):** Continuous-time BG/NBD survival hazards, 6-scale Hawkes recency decays, 2-hop product release adoption age, brand launch velocity, and causal cross-churn priors (`past_ts <= ts - 91d`).
- **`rel-avito` (`user-visits 67.85%`, `user-clicks 67.48%`, `ad-ctr 33.40%`):** Cold-start-invariant `SearchStream` contextual exposure funnel, leave-one-out IP/location Hawkes velocity, and position-debiased monotone L1 regression.
- **`rel-event` (`user-repeat 80.78%`, `user-attendance 30.50%` `#1` WR):** Co-attendance friend-graph propagation and discrete zero-inflated L1 median decoding.
- **`rel-f1` (`driver-dnf 84.20%`, `driver-top3 93.64%`, `driver-position 33.96%` `#1` WR):** Uses `get_db(upto_test_timestamp=False)` per RelBench Rule 1 Bullet 3 strictly for historical `date < seed_date` race/qualifying/constructor Elo and car-reliability physics, independently verified `0.0` bit-exact under hostile corruption of all `date >= test_ts` rows.
- **`rel-hm` & `rel-stack` (`user-churn 71.67%`, `item-sales 6.12%`, `user-engagement 91.38%`, `user-badge 89.67%`, `post-votes 12.13%`):** Retained verbatim from our accepted Issue `#451` submission (5 Solo `#1` records).
- **Rule 2 Pretrained Model Disclosure:** Open-weights `BAAI/bge-base-en-v1.5` (MIT license) is used exclusively on `rel-trial/study-outcome` and `rel-trial/study-adverse` (100% row coverage, SVD fit strictly `< val_ts`, zero external tabular/graph data) and is NOT used on `rel-trial/site-success`.

---

## 4. Complete Official Per-Task Results (`evaluate_submission`, 21/21 Tasks Valid)

### 4.1 Classification (`12 / 12` Valid, Mean AUROC = `80.60%`, Rank `#1 / 32`)

| Task | Clean v4 AUROC (%) | Provenance Wave |
|---|---:|---|
| `rel-amazon/user-churn` | `71.34` | `amazon_v3_bgnbd_hawkes_2hop` |
| `rel-amazon/item-churn` | `82.73` | `amazon_v3_bgnbd_hawkes_2hop` |
| `rel-avito/user-visits` | `67.85` | `avito_v2_loo_ipid_hawkes` |
| `rel-avito/user-clicks` | `67.48` | `avito_v3_cold_start_invariant_funnel` |
| `rel-event/user-repeat` | `80.78` | `event_v2_friend_coattend_graph` |
| `rel-event/user-ignore` | `89.83` | `issue_451_v1_retained` |
| `rel-f1/driver-dnf` | `84.20` | `f1_causal_v2_elo_car_phys` (`0.0` OP-16) |
| `rel-f1/driver-top3` | `93.64` | `f1_clf_v3_active_grid_elo_rank` (`0.0` OP-16) |
| `rel-hm/user-churn` | `71.67` | `issue_451_v1_retained` (`#1` WR) |
| `rel-stack/user-engagement` | `91.38` | `issue_451_v1_retained` (`#1` WR) |
| `rel-stack/user-badge` | `89.67` | `issue_451_v1_retained` (`#1` WR) |
| `rel-trial/study-outcome` | `76.62` | `trial_v5_clean_strict_lt_causal_svd` (`0.0` OP-16) |
| **Classification Mean** | **`80.60`** (`80.5993`) | **Global `#1 / 32`** |

### 4.2 Regression (`9 / 9` Valid, Mean nMAE = `25.98%`, Rank `#2 / 23`)

| Task | Clean v3 nMAE (%) | Provenance Wave |
|---|---:|---|
| `rel-amazon/user-ltv` | `24.27` | `issue_451_v1_retained` |
| `rel-amazon/item-ltv` | `7.34` | `issue_451_v1_retained` |
| `rel-avito/ad-ctr` | `33.40` | `avito_v2_pos_debiased_monotone_l1` |
| `rel-event/user-attendance` | `30.50` | `event_v2_theorem1_discrete_l1` (`#1` WR) |
| `rel-f1/driver-position` | `33.96` | `f1_causal_v2_elo_car_phys` (`#1` WR, `0.0` OP-16) |
| `rel-hm/item-sales` | `6.12` | `issue_451_v1_retained` (`#1` WR) |
| `rel-stack/post-votes` | `12.13` | `issue_451_v1_retained` (`#1` WR) |
| `rel-trial/study-adverse` | `8.68` | `trial_v5_clean_strict_lt_causal_svd` (`0.0` OP-16) |
| `rel-trial/site-success` | `77.42` | `trial_v5_clean_strict_lt_zero_cache_pb` (`0.0` OP-16) |
| **Regression Mean** | **`25.98`** (`25.9807`) | **Global `#2 / 23`** (`4` Solo `#1` WRs) |

---

## 5. Automated Hostile Future-Corruption & Integrity Verification (`test_trial_causal_op16.py`)

To verify that zero future information or sibling-task test-table membership can ever enter our pipeline, we wrote and executed an automated pytest suite (`test_trial_causal_op16.py`) covering five independent checks:

1. **AST & Static Isolation Proof (`test_1`):** Parses `solve_trial_site_v5_clean.py` and asserts zero references to `trial_studies_bge`, `bge_probe`, or `is_actual_enr`, and asserts every `load_task(...)` call is strictly `"site-success"`.
2. **Hostile Future-Corruption Invariance on `rel-trial` (`test_2`):** Loads `ds.get_db(upto_test_timestamp=False)`, corrupts 100% of rows with `time_col >= test_ts` (`2021-01-01`) across **all 11 timestamped tables** (`studies`, `designs`, `eligibilities`, `outcomes`, `outcome_analyses`, `drop_withdrawals`, `reported_event_totals`, `sponsors_studies`, `conditions_studies`, `interventions_studies`, `facilities_studies`), runs both the `site-success` v5-clean and `study-outcome`/`study-adverse` v5-clean feature extractors at `test_ts`, and asserts **`max_abs_diff == 0.0` bit-exact**.
3. **Hostile Future-Corruption Invariance on `rel-f1` (`test_3`):** Re-runs hostile future corruption (`date >= test_ts`) on `db(upto_test_timestamp=False)` for both `solve_f1_causal_v2.py` and `solve_f1_clf_v3.py`, asserting **`max_abs_diff == 0.0` bit-exact**.
4. **Clean ZIP SHA-256, Schema & Bit-Exact Replay Parity (`test_4`):** Independently unpacks `bw_rel_prism-classification-v4-clean.zip` (`11,832,286 B`, `d4f19f02...`) and `bw_rel_prism-regression-v3-clean.zip` (`4,788,695 B`, `8fbaa543...`), asserts `< 25 MiB`, exact row/column parity across all 21 CSVs, zero NaN/Inf, and **`0.0` aggregate and per-task replay drift** under `evaluate_submission`.
5. **Archived Baseline Integrity (`test_5`):** Confirms previously accepted Issues `#451` and `#454` artifacts remain byte-identical.

**Attribution:** Theo Coleman, BespokeWorks AI (`https://bespokeworks.ai`).
