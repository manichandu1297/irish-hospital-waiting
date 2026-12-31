# Data files

| File | Shape | Role |
|---|---|---|
| `Processed_OP_IPDC_by_Hospital.csv` | 11,227 x 28 | **Canonical dataset.** Jan 2019-Nov 2025, 50 hospital names (incl. "Small Volume Hospitals" aggregate), 45 HIPE codes, 7 groups, 178 hospital x Adult/Child x OP/IPDC cohorts. |
| `Processed_OP_IPDC_by_Hospital_updated.csv` | 11,227 x 19 | Pre-transformation version (Notebook 01 output); identical keys and snapshot sums to canonical. |
| `feature_engineered_hospital_data.csv` | 10,696 x 44 | Row-filtered feature-exploration derivative (Notebook 05 output). |
| `OpenData_OPNational01_2025.csv` | 855 x 8 | 2025 outpatient monthly file (Jan-Nov 2025). |
| `OpenData_IPDCNational01_2025.csv` | 784 x 8 | 2025 inpatient/day-case monthly file (Jan-Nov 2025). |

Normalised pressure in the processed files is the band-weighted score
(weights 1-4) divided by `Total`, rounded to 3 decimals in every year
including 2025 (2025 average 1.449; 575 Low / 952 Medium / 112 High
records on full-period quartiles).

Not included: the pre-cleaned historical Excel
(`OP_IPDC (2019-25) by Hospital Complete Cleaned.xlsx`; provenance and
cleaning rules undocumented, needed only to rerun Notebook 01) and
`preprocessed_data.pkl` (Notebook 06 exploration artefact, regenerated
locally).

Counts are waiting-list entries in monthly snapshots, not unique
patients; sums over months are sums of monthly snapshots. There is no
specialty dimension. No source URL or access date was recorded for the
historical file, so the NTPF attribution cannot be verified from this
repository alone.
