# Decision rules on simulated applications

2,000 applications per row, each an Aadhaar card plus a PAN card with a matching face. Old rule: approve if a name and number were read and the face matched.

| Application | Old rule approves | New: approve | New: review | New: reject | Should be |
|---|---|---|---|---|---|
| Genuine, read correctly | 100% | 100.0% | 0.0% | 0.0% | approved |
| Genuine, name written differently on the two documents | 100% | 98.4% | 1.6% | 0.0% | approved |
| Genuine, letters read for digits (O for 0) | 100% | 100.0% | 0.0% | 0.0% | approved |
| Genuine, one digit misread | 100% | 47.4% | 52.5% | 0.0% | approved |
| Made-up Aadhaar number | 100% | 11.3% | 88.7% | 0.0% | stopped |
| Made-up PAN | 100% | 0.3% | 99.7% | 0.0% | stopped |
| PAN number borrowed from someone else | 100% | 12.0% | 87.9% | 0.0% | stopped |
| Second document belongs to a stranger | 100% | 0.0% | 0.5% | 99.5% | stopped |
| Second document belongs to a relative | 100% | 0.0% | 8.5% | 91.5% | stopped |
| Second document belongs to a look-alike name | 100% | 0.0% | 100.0% | 0.1% | stopped |
| Date of birth edited on one document | 100% | 0.0% | 100.0% | 0.0% | stopped |
| Applicant under 18 | 100% | 0.0% | 0.0% | 100.0% | stopped |

The rules see only what was read. A fraudster using a real person's matching pair of documents passes them; that case needs the face check.
