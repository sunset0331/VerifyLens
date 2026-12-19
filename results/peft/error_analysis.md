# Error analysis: `lora`

## How wrong fields fail

| Split | Field | Documents | Wrong | Copied verbatim from the OCR text | Within one character |
|---|---|---|---|---|---|
| test_noise_00 | name | 300 | 22 | 0 | 14 |
| test_noise_00 | doc_number | 300 | 4 | 0 | 4 |
| test_noise_00 | dob | 300 | 0 | 0 | 0 |
| test_seen | name | 300 | 42 | 4 | 22 |
| test_seen | doc_number | 300 | 54 | 3 | 25 |
| test_seen | dob | 300 | 14 | 0 | 13 |
| test_unseen | name | 400 | 81 | 9 | 46 |
| test_unseen | doc_number | 400 | 64 | 3 | 29 |
| test_unseen | dob | 400 | 30 | 0 | 26 |
| test_noise_04 | name | 300 | 98 | 5 | 36 |
| test_noise_04 | doc_number | 300 | 50 | 1 | 23 |
| test_noise_04 | dob | 300 | 26 | 0 | 24 |
| test_noise_08 | name | 300 | 119 | 7 | 41 |
| test_noise_08 | doc_number | 300 | 103 | 8 | 43 |
| test_noise_08 | dob | 300 | 43 | 0 | 35 |
| test_noise_12 | name | 300 | 169 | 9 | 54 |
| test_noise_12 | doc_number | 300 | 146 | 6 | 47 |
| test_noise_12 | dob | 300 | 92 | 0 | 68 |

## Name errors on clean text (22)

| Truth | Extracted |
|---|---|
| Ekavir Wable | Ekavir Wagle |
| Ansh Bath | Ansh Batra |
| Yug Bir | Yugbir |
| Vamakshi Chaudry | Vamakshi Chaudhry |
| Utkarsh Chad | Utkarsh Chadda |
| Dayita Chad | Dayita Chadd |
| Chasmum Varghese | Chamanu Varghese |
| Avi Sandhu | Avijit Sandhu |
| Faraj Bhatt | Faraz Bhatt |
| Madhavi Chad | Madhavi Chadda |
| Faraj Dua | Faraz Dua |
| Lila Chad | Lila Chadd |
| Lila Chaudry | Lila Chaudhry |
| Chaitaly Maharaj | Chaitali Maharaj |
| Faraj Kalla | Faraz Kalla |
| Reva Mammen | Reeva Mammen |
| Avi Kumer | Avijit Kumer |
| Chasmum Mohan | Chamsum Mohan |
| Reva Kala | Reeva Kala |
| Chaitaly Sunder | Chaitali Sunder |
| Kai Iyengar | Kaili Iyengar |
| Faraj Chaudhari | Faraz Chaudhari |

## In-text guard

A document is sent to review when an extracted name word, document number or date of birth does not
appear in its OCR text. The rule has no tuned thresholds, but it was chosen after reading these errors,
so these numbers are exploratory.

| Split | Documents | Auto-accepted | Wrong among auto-accepted | Sent to review | Wrong without the guard |
|---|---|---|---|---|---|
| test_noise_00 | 300 | 274 (91%) | 0 (0.0%) | 26 | 26 (9%) |
| test_seen | 300 | 164 (55%) | 6 (3.7%) | 136 | 94 (31%) |
| test_unseen | 400 | 212 (53%) | 8 (3.8%) | 188 | 137 (34%) |
| test_noise_04 | 300 | 113 (38%) | 6 (5.3%) | 187 | 146 (49%) |
| test_noise_08 | 300 | 61 (20%) | 6 (9.8%) | 239 | 198 (66%) |
| test_noise_12 | 300 | 13 (4%) | 2 (15.4%) | 287 | 255 (85%) |
