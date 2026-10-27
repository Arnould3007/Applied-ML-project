# Evidence: understanding the distribution

Point 1 of the project brief. Everything below comes from `notebooks/02_evidence_and_imbalance.ipynb`.

## What we did

1. Measured the fraud rate and how precisely it is known (95% confidence interval).
2. Showed why accuracy fails on this data, measured the score of a model with no skill, and checked that stratified folds keep the fraud share stable.
3. Compared the fraud rate across the groups of every column, each with its confidence interval. A group is called "clearly different" when its whole interval lies above or below the overall rate.
4. Tested every column against fraud with a chi-squared test of independence, measured the strength of each link with Cramér's V, and corrected the p-values for the 30 tests (Benjamini-Hochberg, 5%).

## Key numbers

| Question | Answer |
|---|---|
| How rare is fraud? | 923 of 15,420 claims = 5.99% (95% interval 5.62% to 6.37%), about 1 claim in 17 |
| Always answer "no fraud" | 94.0% accuracy, 0 of the 923 frauds found |
| Flag every claim | all frauds found, but 14,497 wasted investigations (precision 6.0%) |
| Average Precision of a model with no skill | 0.0598, equal to the fraud rate (DummyClassifier, 5 stratified folds) |
| Data split | locked test 3,084 claims (185 frauds); development 12,336 claims (738 frauds) |
| Frauds per validation fold | 147 or 148 with `StratifiedKFold` (136 to 156 with a plain `KFold`) |
| Columns whose groups differ the most | `PolicyType`, `BasePolicy`, `VehicleCategory`, `Fault` |
| Coverage type | Liability 0.7%, Collision 7.3%, All Perils 10.2% |
| Who is at fault | third party 0.9%, policyholder 7.9% |
| Groups clearly different from the average | 50 of 184 (about 9 would be flagged by chance alone) |
| Columns linked to fraud (chi-squared, corrected) | 20 of the 30 testable columns |
| Strength of the links (Cramér's V) | `PolicyType` 0.168, `BasePolicy` 0.162, `VehicleCategory` 0.137, `Fault` 0.131; every other column 0.07 or below |
| Columns with no evidence of a link | `RepNumber`, `DayOfWeek`, `DayOfWeekClaimed`, `PoliceReportFiled`, `WeekOfMonthClaimed`, `WeekOfMonth`, `NumberOfCars`, `DriverRating`, `WitnessPresent`, `MaritalStatus` |

## What it means for evaluation

- Do not use accuracy: a useless model already scores 94%.
- Use Average Precision, and always compare a model with the no-skill floor of about 0.06.
- Use the same stratified folds for every model, so scores are comparable.
- Fold scores are noisy (about 150 frauds per fold): report the five scores, their mean and their spread, never one number.
- The locked test set is not used to choose models.

## What it means for modelling

- Most of the signal sits in the coverage columns. `PolicyType` contains `BasePolicy`, so these columns overlap and are not independent signals.
- `VehicleCategory` ranks high mostly because of the contradiction found in the audit: every "Sedan - Liability" claim is labelled "Sport", and those claims are rarely fraud. It should not be read as a real vehicle effect.
- The least informative columns (spread of 0.1 point or less): `WitnessPresent`, `MaritalStatus`, `Days:Policy-Claim`, `NumberOfCars`, `Days:Policy-Accident`.

## Limits and open points

- These are associations, not causes.
- Many groups are examined, so small differences (for example by month) may be chance.
- With 15,420 claims even a very weak link can be significant (a Cramér's V of 0.02 passes). Judge how much a column matters with V, not with the p-value.
- `Days:Policy-Claim` could not be tested: only one of its groups has enough claims. Groups too small for a reliable test were pooled or left out (the notebook reports how many claims).
- We still need to confirm which columns are known when a claim is filed (for example `Fault`). A column filled in after the claim would leak the outcome. This is an open question for the teacher.
- Numeric columns are treated as categories, and `Age` is grouped into brackets.
