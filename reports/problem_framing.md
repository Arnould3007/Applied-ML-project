# Problem framing: how the score supports a decision

Draft. The file has no claim amounts, so every cost below is an **illustrative assumption** to be confirmed or replaced by the team (and the teacher). The structure and the break-even logic hold whatever the numbers.

## The decision

A European insurer receives claims. Claims handlers can open an **investigation** on a claim, but they cannot investigate all of them. The model gives each new claim a fraud score at the moment the claim is filed, so the handlers can **choose which claims to investigate first**.

- **Unit:** one claim. **Target:** `FraudFound` (1 = fraud, 5.99% of claims).
- **Prediction moment:** when the claim is filed. Only columns known at that moment may be used (open question: `Fault`, `PoliceReportFiled`, `NumberOfSuppliments`, `RepNumber` must be checked).
- **Action:** open an investigation on the claims with the highest scores.
- **Capacity (assumption):** handlers can investigate at most 10% of claims, about 1,542 claims over the whole file.

## What each outcome means (positive = fraud)

| | Not investigated | Investigated |
|---|---|---|
| **Not fraud** | True negative: nothing happens | **False positive:** an investigation costs `c` for nothing, and annoys an honest customer |
| **Fraud** | **False negative:** the fraud is paid, a loss `L` | True positive: costs `c`, and the loss `L` is avoided |

The two errors do not weigh the same. A missed fraud costs `L`, an unnecessary investigation costs `c`.

## Break-even rule

Investigating a claim pays off when its probability of fraud `p` satisfies `p x L > c`, that is `p > c / L`. This gives the **decision threshold**, and it needs **calibrated probabilities**, not just a good ranking. The base rate is 5.99%, so a model is only useful if it can find groups of claims whose fraud rate is clearly above `c / L`.

## Three cost scenarios (illustrative, with L = 5,000)

Total cost = investigations x `c` + missed frauds x `L`, assuming every investigated fraud is detected (a simplification, as in the Telco case).

| Scenario | `c` | Threshold `c / L` | Lift needed over 5.99% | Never investigate | Investigate everything |
|---|---|---|---|---|---|
| Costly investigations | 1,000 | 20% | 3.3 | 4,615,000 | 15,420,000 |
| Balanced | 500 | 10% | 1.7 | 4,615,000 | 7,710,000 |
| Cheap investigations | 200 | 4% | 0.7 | 4,615,000 | 3,084,000 |

- When investigations are costly or balanced, doing nothing beats investigating everything: the model has to **select**.
- When investigations are cheap, investigating everything is cheaper than doing nothing, and only the **capacity limit** (10%) forces a choice.
- At 10% capacity, a model with 15% precision in the flagged claims finds about 231 of the 923 frauds (25% recall).

## How we measure success

- **Model selection:** Average Precision on five fixed stratified folds, compared with the no-skill floor of 0.06 and the Logistic Regression reference (about 0.155). The locked test set is not used to choose models.
- **Decision quality:** net saving against "never investigate", computed with the chosen threshold on out-of-fold predictions, for each cost scenario, within the capacity limit.

## Limits and open points

- The label is `FraudFound`: fraud that investigators **found**. Fraud that went undetected is labelled "No", so the model may inherit the blind spots of the past process.
- The costs and the capacity are assumptions. To confirm with the teacher: which costs to use, since the file has no amounts.
- The data covers 1994 to 1996, and some fields are ambiguous (see `reports/data_audit.md`).
