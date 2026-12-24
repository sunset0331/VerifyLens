# Name matching: cut-offs and test results

5,200 test pairs (400 per kind); cut-offs chosen on 5,200 separate dev pairs. Names are synthetic (Faker) plus hand-compiled lists of real spelling variants and look-alikes.

Assumed costs: review 1, wrong approval 200, wrong rejection 20; 2% of document pairs belong to different people.

| Method | AUC | Reject below | Approve from | Same person sent to review | Same person rejected | Different people approved | Cost per application |
|---|---|---|---|---|---|---|---|
| exact | 0.562 | 0.00 | 1.00 | 50.0% | 0.00% | 0.0% | 0.510 |
| token_sort | 0.886 | 0.38 | 0.96 | 38.5% | 0.02% | 1.4% | 0.450 |
| name_matcher | 0.981 | 0.40 | 0.83 | 5.8% | 0.04% | 4.3% | 0.239 |

Rates are weighted by the assumed mix of name variations. AUC counts every kind equally.

## The name matcher, by kind of pair

| Kind | Truth | Approve | Review | Reject |
|---|---|---|---|---|
| identical | same | 100.0% | 0.0% | 0.0% |
| reordered | same | 100.0% | 0.0% | 0.0% |
| first name initial | same | 98.2% | 1.8% | 0.0% |
| middle part dropped | same | 99.8% | 0.2% | 0.0% |
| title added | same | 100.0% | 0.0% | 0.0% |
| parts joined | same | 100.0% | 0.0% | 0.0% |
| spelling variant | same | 93.5% | 6.5% | 0.0% |
| one ocr error | same | 35.2% | 64.2% | 0.5% |
| unrelated | different | 0.0% | 0.0% | 100.0% |
| same surname | different | 0.0% | 8.0% | 92.0% |
| same first name | different | 0.0% | 8.2% | 91.8% |
| look alike first name | different | 28.5% | 71.5% | 0.0% |
| initial wrong | different | 0.0% | 0.0% | 100.0% |

## How the cut-offs move with the assumptions

| Cost of a wrong approval | Different-people rate | Reject below | Approve from |
|---|---|---|---|
| 50 | 1% | 0.40 | 0.71 |
| 50 | 2% | 0.40 | 0.71 |
| 50 | 5% | 0.40 | 0.83 |
| 200 | 1% | 0.40 | 0.83 |
| 200 | 2% | 0.40 | 0.83 |
| 200 | 5% | 0.40 | 0.83 |
| 500 | 1% | 0.40 | 0.83 |
| 500 | 2% | 0.40 | 0.83 |
| 500 | 5% | 0.40 | 0.90 |
