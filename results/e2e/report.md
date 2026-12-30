# End-to-end run

- **mode**: full
- **commit**: 614b774
- **cpu**: Intel(R) Xeon(R) CPU @ 2.20GHz
- **cores_used**: 2
- **threads_per_library**: 2
- **python**: 3.13.18
- **server_peak_rss_mb**: 11080
- **install_minutes**: 12.2
- **model_download_minutes**: 1.8
- **serving_minutes**: 183.1

120 applications, 0 server errors. Verdict as expected: 81.7% (98/120) [74–88]. Brackets are Wilson 95% intervals.

## Verdicts

| Kind | n | Approved | Review | Rejected | As expected | Expected reason found |
|---|---|---|---|---|---|---|
| genuine | 60 | 39 | 19 | 2 | 65.0% (39/60) [52–76] | – |
| face_impostor | 20 | 0 | 0 | 20 | 100.0% (20/20) [84–100] | 100.0% (20/20) [84–100] |
| name_mismatch | 15 | 0 | 0 | 15 | 100.0% (15/15) [80–100] | 100.0% (15/15) [80–100] |
| bad_checksum | 15 | 0 | 14 | 1 | 93.3% (14/15) [70–99] | 93.3% (14/15) [70–99] |
| underage | 10 | 0 | 0 | 10 | 100.0% (10/10) [72–100] | 100.0% (10/10) [72–100] |

Genuine applicants approved without a person: 65.0% (39/60) [52–76].
Reasons on the genuine applications that were not approved: FACE_UNCERTAIN (12), NAME_NOT_IN_TEXT (7), PAN_FORMAT_INVALID (4), NUMBER_NOT_IN_TEXT (3), FACE_MISMATCH (2), NAME_DIFFERS (2), SAME_DOCUMENT_TWICE (2).

## Fields read through the API

Aadhaar numbers come back masked, so they count as right when the last four digits match.

| Card | name | dob | doc_number | doc_type | all four |
|---|---|---|---|---|---|
| aadhaar | 89.2% (107/120) [82–94] | 100.0% (120/120) [97–100] | 100.0% (120/120) [97–100] | 95.8% (115/120) [91–98] | 86.7% (104/120) [79–92] |
| pan | 95.8% (115/120) [91–98] | 100.0% (120/120) [97–100] | 95.8% (115/120) [91–98] | 100.0% (120/120) [97–100] | 91.7% (110/120) [85–95] |

Image classifier (CLIP) right about the first card: 57.5% (69/120) [49–66].

## OCR text joined with spaces or with " | "

The same OCR blocks, given to the fine-tuned model two ways.

| Joined with | documents | all four fields | name | dob | doc_number | doc_type |
|---|---|---|---|---|---|---|
| ` ` | 40 | 47.5% (19/40) [33–62] | 87.5% (35/40) [74–95] | 100.0% (40/40) [91–100] | 95.0% (38/40) [84–99] | 52.5% (21/40) [38–67] |
| ` | ` | 40 | 85.0% (34/40) [71–93] | 87.5% (35/40) [74–95] | 100.0% (40/40) [91–100] | 97.5% (39/40) [87–100] | 97.5% (39/40) [87–100] |

The check that every value read is printed on the card, applied to the same readings:

| Joined with | flagged for review | wrong among the rest |
|---|---|---|
| ` ` | 5 | 45.7% (16/35) [30–62] |
| ` | ` | 4 | 5.6% (2/36) [2–18] |

## Faces

| Selfie | n | median score | 95th percentile | not detected |
|---|---|---|---|---|
| same person | 100 | 0.8 | 0.9 | 0 |
| different person | 20 | 0.0 | 0.2 | 0 |

## Time

First request, including model loading: 112427.2 ms.

| Step | p50 ms | p95 ms | max ms |
|---|---|---|---|
| whole application (client) | 85986.6 | 95342.3 | 112535.5 |
| decision | 1.1 | 1.7 | 3.1 |
| doc1_classify | 1986.5 | 2195.0 | 2761.2 |
| doc1_llm | 24318.2 | 28602.3 | 36718.5 |
| doc1_ocr | 17051.7 | 18556.6 | 24333.4 |
| doc2_classify | 1787.9 | 1940.9 | 4387.0 |
| doc2_llm | 24339.9 | 28388.4 | 33587.4 |
| doc2_ocr | 17084.8 | 18867.5 | 20629.2 |
| face | 706.2 | 810.3 | 1015.9 |
| total | 85970.9 | 95324.4 | 112515.8 |
