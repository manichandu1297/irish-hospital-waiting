# Irish Hospital Waiting Lists — analysis and retrospective high-pressure prototype

**Question:** How did Irish public-hospital waiting lists (outpatient OP
and inpatient/day-case IPDC, Adult and Child) evolve from 2019 to 2025,
where is long-wait pressure concentrated, and can a hospital cohort's
entry into a relatively high-pressure state be estimated three months
ahead from its recent history?

Eight notebooks take the waiting-list data through ingestion,
transformation, exploration, feature engineering, preprocessing
exploration, modelling and a SQL star schema with 18 analytical queries.
The modelling is a **retrospective prototype**, not a deployed service:
it has no prospective or operational validation.

## Data

- Grain: one row per hospital name x Adult/Child x OP/IPDC x month.
  `Total` and the four waiting bands (0-6, 6-12, 12-18, 18+ months) are
  **waiting-list entries in that month's snapshot**, not unique
  patients. Summing `Total` over months gives a sum of monthly
  snapshots — OP 48,907,398 and IPDC 5,866,053 over Jan 2019-Nov 2025 —
  and must not be quoted as patient counts. There is no specialty
  dimension.
- **Canonical dataset:** `data/Processed_OP_IPDC_by_Hospital.csv` —
  11,227 rows x 28 columns, Jan 2019-Nov 2025 (82 months; Dec 2025
  absent), 50 hospital names (one is the "Small Volume Hospitals"
  aggregate), 45 HIPE codes (5 shared by two names each), 7 hospital
  groups, 178 cohorts. `Processed_OP_IPDC_by_Hospital_updated.csv`
  (11,227 x 19) is the pre-transformation version with identical keys;
  `feature_engineered_hospital_data.csv` (10,696 x 44) is the
  row-filtered feature-exploration derivative (Notebook 05). See
  `data/README.md`.
- **Provenance:** the two 2025 open-data files
  (`OpenData_OPNational01_2025.csv`, 855 rows;
  `OpenData_IPDCNational01_2025.csv`, 784 rows; Jan-Nov 2025) are in
  `data/`. The historical backbone arrived as a pre-cleaned Excel file
  and is not committed; no source URL or access date was recorded for
  it, so its cleaning rules are undocumented and the NTPF attribution
  cannot be verified from this repository alone.
- **Ingestion:** the historical file already contained all of 2025
  (1,639 rows), so appending the 2025 files and deduplicating on
  cohort-month returned the same 11,227 rows with 2025 values
  refreshed, rather than extending coverage. A genuinely new month
  follows the same code path after hospital-name mapping.
- **Normalised pressure** is the band-weighted score (weights 1, 2, 3, 4
  for the 0-6, 6-12, 12-18, 18+ month bands) divided by `Total`,
  rounded to 3 decimals for every year including 2025. In 2025 it
  averages 1.449, with pressure levels (full-period quartiles) of
  575 Low / 952 Medium / 112 High records.

## Pipeline / run order

```bash
pip install -r requirements.txt
# run notebooks 01 -> 08 in order (01 also needs the historical Excel in data/)
export PGPASSWORD='<your local postgres password>'   # Notebook 08 only, optional
python scripts/modelling_validation.py   # validation + modelling, writes scripts/modelling_results.json
```

1. `01_Data_Ingestion_Pipeline` — combine OP/IPDC files, pressure features
2. `02_Data_Transformation` — monthly change, COVID phase, pressure levels
3. `03_Data_Exploration`, `04_Exploratory_Data_Analysis` — distributions,
   trends, group/hospital comparisons, clustering (descriptive)
4. `05_Feature_Engineering`, `06_Preprocessing` — lag/rolling feature and
   encoding/scaling exploration
5. `07_Model_Development_Evaluation` — calendar-aligned modelling frame,
   four models, persistence/rule baselines, out-of-time evaluation
6. `08_SQL_Database_Queries` — star schema (3 dimensions, 1 fact of
   11,227 rows) and 18 analytical queries

**Notebook 08 engine selection:** if `PGPASSWORD` is set, it connects to
a local PostgreSQL server (database `irish_hospital_db`, password from
the environment — never hard-coded). If `PGPASSWORD` is not set — the
normal case in Google Colab — it falls back to embedded **DuckDB** and
runs the same SQL in-process. The setup cells print which engine ran;
DuckDB output is never labelled as PostgreSQL. The fact table joins on
HIPE + hospital name + group (5 HIPE codes are shared by two names), so
it holds exactly 11,227 rows. Rate columns are already percentages and
are averaged directly; snapshot sums are labelled as sums of monthly
snapshots, not unique patients.

## Running the notebooks (Colab or local)

Every notebook starts with a small bootstrap cell instead of hard-coding
`../data/...`. Colab runtime uploads are per-session, so the bootstrap
uses Google Drive as the persistent source:

- **Google Colab:** just **Run all**. If no CSVs are in the runtime, the
  bootstrap mounts Google Drive automatically — approve the mount
  **once per runtime** — and `data_path("file.csv")` then finds each
  file anywhere in My Drive (exact filename, preferring the
  `Irish Hospital` project / `data/` folders). **No uploads needed**, as
  long as the CSVs exist somewhere in Drive.
- **Local clone:** keep the repo layout (`notebooks/` beside `data/`),
  `pip install -r requirements.txt`, run 01 → 08. No Drive code runs
  locally. Notebook 01 additionally needs the historical Excel file in
  `data/`; Notebooks 02-08 run from the committed CSVs.

Reads go through `data_path("file.csv")`; writes go to
`DATA_DIR / "file.csv"`.

## Headline findings

- Waiting-list entries per cohort-month record are heavily
  right-skewed: mean 4,879, median 1,135. Galway University Hospitals
  averages 15,871 entries per record; its summed monthly snapshot grows
  by about +144 entries/month on a calendar axis (descriptive,
  unadjusted).
- Delay rates peaked in 2021 (average long-wait rate 27.3%,
  severe-delay 16.0% across records) and fell to about 10.4% / 4.2% by
  2024 and 10.8% / 4.4% in 2025 (record-level averages, not
  population-weighted national rates).
- Average normalised pressure by year: 1.647 (2019), 1.820 (2020),
  1.890 (2021), 1.677 (2022), 1.509 (2023), 1.444 (2024), 1.449 (2025).
- The Low/Medium/High split (25.0% / 50.0% / 24.9%) follows from
  full-period quartiles by construction; it is a descriptive labelling,
  not an observed prevalence. High-pressure records fall from 728 in
  2021 to 112 in 2025 on that labelling.
- Band-sum check: 21.7% of records have waiting bands summing to
  something other than `Total`, by at most 2 entries.
- Hospital-group differences are structural and unadjusted for
  population, capacity or case mix; Notebook 04 tests ignore
  repeated-measures autocorrelation and are descriptive only.

## Modelling results

Method (Notebook 07; reproduced by `scripts/modelling_validation.py`):
cohorts calendar-reindexed monthly before lags/target; High = pressure
above the **train-only 2019-2022 75th percentile (2.094)**; target High
at t+3; temporal split train 2019-22 (n=5,650, prevalence 24.8%) /
validation 2023-24 (n=3,356, 2.1%) / test 2025 (n=1,169, 2.8%, only 33
positives — test metrics are fragile). Fixed hyperparameters, no
validation tuning; duplicate features and numeric HIPE excluded.

**Framing (a) current-state + persistence** — F1 / precision / recall /
ROC-AUC / PR-AUC at threshold 0.5:

| Model | Validation 2023-24 | Test 2025 |
|---|---|---|
| logistic regression | 0.574 / 0.418 / 0.917 / 0.960 / 0.866 | 0.765 / 0.646 / 0.939 / 0.997 / 0.917 |
| random forest | 0.727 / 0.615 / 0.889 / 0.990 / 0.892 | 0.896 / 0.882 / 0.909 / 0.999 / 0.969 |
| xgboost | 0.713 / 0.616 / 0.847 / 0.985 / 0.872 | 0.857 / 0.811 / 0.909 / 0.999 / 0.957 |
| lightgbm | 0.650 / 0.508 / 0.903 / 0.981 / 0.876 | 0.835 / 0.717 / 1.000 / 0.999 / 0.957 |
| persistence baseline (High at t -> High at t+3) | **0.759** / 0.670 / 0.875 / - / - | 0.814 / 0.923 / 0.727 / - / - |
| rule baseline (severe-delay rate > 15%) | 0.307 / 0.187 / 0.861 / - / - | 0.575 / 0.489 / 0.697 / - / - |

**Framing (b) strict lag-only** — same metrics:

| Model | Validation 2023-24 | Test 2025 |
|---|---|---|
| logistic regression | 0.422 / 0.274 / 0.917 / 0.962 / 0.753 | 0.688 / 0.524 / 1.000 / 0.997 / 0.921 |
| random forest | 0.656 / 0.530 / 0.861 / 0.987 / 0.863 | 0.789 / 0.737 / 0.848 / 0.998 / 0.927 |
| xgboost | 0.670 / 0.555 / 0.847 / 0.983 / 0.857 | 0.849 / 0.775 / 0.939 / 0.999 / 0.960 |
| lightgbm | 0.552 / 0.400 / 0.889 / 0.976 / 0.855 | 0.800 / 0.681 / 0.970 / 0.999 / 0.957 |
| persistence baseline | **0.759** / 0.670 / 0.875 / - / - | 0.814 / 0.923 / 0.727 / - / - |
| rule baseline | 0.307 / 0.187 / 0.861 / - / - | 0.575 / 0.489 / 0.697 / - / - |

Reading: at threshold 0.5 the **persistence baseline beats every model
on validation** (F1 0.759); models score higher on the small 2025 test
set. Strict lag-only is weaker on validation, as expected. A 75% recall
target with the threshold chosen on train out-of-fold predictions only
(framing a threshold 0.963) gives validation recall 0.722 and test
recall 0.424, so it does not hold out of time — predicted probabilities
do not transport across the prevalence fall from about 25% to 2-3%. Any
operational use would need recalibration and a threshold agreed on
recent data, validated prospectively.

## Limitations

- Provenance: no source URL/access date recorded; the historical file
  arrived pre-cleaned with undocumented rules. Counts are snapshot
  entries, not unique patients; no specialty, capacity, population or
  case-mix adjustment.
- "High pressure" is a relative statistical label (pressure above a
  train-period quartile), not a clinical or policy standard; prevalence
  shifts sharply after 2022, so F1 must be read with prevalence and
  PR-AUC.
- Prototype only: no prospective validation, calibration assessment,
  agreed alert threshold, or operational evaluation. Group/hospital
  comparisons are descriptive workload comparisons.
- Missing cohort-months (530 within cohort spans) mean some cohorts
  have sparse histories; modelling calendar-reindexes and drops
  gap-affected rows explicitly.

## Roadmap

Planned enhancements, not yet built:

- **Power BI dashboard** — hospital/group waiting-list and pressure
  views built from the SQL exports, with snapshot sums labelled as
  monthly snapshots.
- **Azure data pipeline** — Azure Data Factory ingesting monthly
  waiting-list releases into ADLS Gen2 (bronze/silver/gold), modelled
  into a SQL warehouse feeding the dashboard.
- **Automated monthly refresh** — scheduled pipeline runs with
  data-quality checks (band sums, name mapping, coverage) as new
  monthly files are published.
- **API / app** — the pressure model served behind a FastAPI endpoint
  with a small explorer app, after recalibration on recent data and
  prospective validation.
