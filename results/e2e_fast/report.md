# End-to-end run

- **mode**: full
- **profile**: fast
- **commit**: d6fa081
- **cpu**: Intel(R) Xeon(R) CPU @ 2.20GHz
- **cores_used**: 2
- **threads_per_library**: 2
- **python**: 3.13.18
- **server_peak_rss_mb**: 3073
- **install_minutes**: 9.5
- **model_download_minutes**: 0.5
- **serving_minutes**: 55.2

120 applications, 0 server errors. Verdict as expected: 83.3% (100/120) [76–89]. Brackets are Wilson 95% intervals.

## Verdicts

| Kind | n | Approved | Review | Rejected | As expected | Expected reason found |
|---|---|---|---|---|---|---|
| genuine | 60 | 41 | 17 | 2 | 68.3% (41/60) [56–79] | – |
| face_impostor | 20 | 0 | 0 | 20 | 100.0% (20/20) [84–100] | 100.0% (20/20) [84–100] |
| name_mismatch | 15 | 0 | 0 | 15 | 100.0% (15/15) [80–100] | 100.0% (15/15) [80–100] |
| bad_checksum | 15 | 0 | 14 | 1 | 93.3% (14/15) [70–99] | 100.0% (15/15) [80–100] |
| underage | 10 | 0 | 0 | 10 | 100.0% (10/10) [72–100] | 100.0% (10/10) [72–100] |

Genuine applicants approved without a person: 68.3% (41/60) [56–79].
Reasons on the genuine applications that were not approved: FACE_UNCERTAIN (12), PAN_FORMAT_INVALID (3), NUMBER_NOT_IN_TEXT (3), FACE_MISMATCH (2), SAME_DOCUMENT_TWICE (2), NAME_DIFFERS (1), NAME_NOT_IN_TEXT (1), AADHAAR_CHECKSUM_INVALID (1).

## Fields read through the API

Aadhaar numbers come back masked, so they count as right when the last four digits match.

| Card | name | dob | doc_number | doc_type | all four |
|---|---|---|---|---|---|
| aadhaar | 99.2% (119/120) [95–100] | 100.0% (120/120) [97–100] | 98.3% (118/120) [94–100] | 96.7% (116/120) [92–99] | 94.2% (113/120) [88–97] |
| pan | 99.2% (119/120) [95–100] | 100.0% (120/120) [97–100] | 95.8% (115/120) [91–98] | 100.0% (120/120) [97–100] | 95.0% (114/120) [90–98] |

Document type read from the text (no image classifier) right about the first card: 99.2% (119/120) [95–100].

## OCR text joined with spaces or with " | "

The same OCR blocks, given to the fine-tuned model two ways.

| Joined with | documents | all four fields | name | dob | doc_number | doc_type |
|---|---|---|---|---|---|---|
| ` ` | 40 | 60.0% (24/40) [45–74] | 100.0% (40/40) [91–100] | 100.0% (40/40) [91–100] | 92.5% (37/40) [80–97] | 65.0% (26/40) [50–78] |
| ` | ` | 40 | 92.5% (37/40) [80–97] | 100.0% (40/40) [91–100] | 100.0% (40/40) [91–100] | 97.5% (39/40) [87–100] | 95.0% (38/40) [84–99] |

The check that every value read is printed on the card, applied to the same readings:

| Joined with | flagged for review | wrong among the rest |
|---|---|---|
| ` ` | 1 | 38.5% (15/39) [25–54] |
| ` | ` | 0 | 7.5% (3/40) [3–20] |

## Faces

| Selfie | n | median score | 95th percentile | not detected |
|---|---|---|---|---|
| same person | 100 | 0.8 | 0.9 | 0 |
| different person | 20 | 0.0 | 0.2 | 0 |

## Time

First request, including model loading: 37365.2 ms.

| Step | p50 ms | p95 ms | max ms |
|---|---|---|---|
| whole application (client) | 24049.3 | 24637.3 | 25079.7 |
| decision | 0.9 | 1.0 | 1.4 |
| doc1_llm | 7998.7 | 8358.4 | 8489.3 |
| doc1_ocr | 4009.2 | 4782.4 | 4973.9 |
| doc2_llm | 7803.5 | 8153.1 | 8258.4 |
| doc2_ocr | 4399.5 | 4733.2 | 5552.8 |
| face | 4595.2 | 5373.9 | 5633.7 |
| total | 24035.8 | 24622.7 | 25065.9 |
