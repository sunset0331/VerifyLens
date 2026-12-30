# VerifyLens

**Multimodal KYC verification pipeline combining document intelligence, OCR-to-JSON language modeling, direct Vision-Language Models (VLMs), and facial verification.**

VerifyLens automates identity document verification and KYC (Know Your Customer) workflows. Real-world document extraction is often brittle due to noisy OCR (Optical Character Recognition) resulting from poor lighting, blur, and low-resolution uploads. VerifyLens solves this by offering a dual-extraction backend: 
1. **Approach 1 (OCR + LLM):** Feeds raw, noisy PaddleOCR output into a locally-hosted, fine-tuned Language Model (Qwen2.5-1.5B) that acts as an intelligent parser.
2. **Approach 2 (Direct VLM):** Bypasses OCR entirely, reading document pixels directly via a Vision-Language Model (Qwen2.5-VL) to emit structured JSON.

A parallel facial verification pipeline independently confirms the user's identity.

---

## Architecture

```text
Input: [ID Document Image(s)] + [Selfie Image]
         │                        │
         ▼                        ▼
  ┌─────────────┐         ┌──────────────┐
  │ Doc Pipeline│         │ Face Pipeline│
  │ (Dynamic)   │         │              │
  │             │         │ MTCNN        │
  │ ┌─────────┐ │         │ (detection)  │
  │ │VLM Extr.│ │         │              │
  │ └────┬────┘ │         │              │
  │      OR     │         │ Inception    │
  │ ┌─────────┐ │         │ ResnetV1     │
  │ │OCR+LLM  │ │         │ (embeddings) │
  │ └────┬────┘ │         └──────┬───────┘
  └──────┼──────┘                │
         └─────────┬─────────────┘
                   ▼
     ┌───────────────────────────┐
     │      Decision engine      │
     │ ID-number rules, age,     │
     │ two-document matching,    │
     │ face score                │
     └─────────────┬─────────────┘
                   ▼
 APPROVED / MANUAL_REVIEW / REJECTED
        with reason codes
```

## Key Components

1. **Document Extraction Router**: Dynamically routes document processing to either the `vlm` or `ocr_llm` backend based on configuration.
2. **Vision-Language Model (VLM)**: Qwen2.5-VL extracts identity fields directly from document images with robust layout understanding (Approach 2).
3. **OCR-to-JSON Language Model**: PaddleOCR 3.7.0 combined with a fine-tuned Qwen2.5-1.5B model to act as a resilient OCR parser (Approach 1).
4. **Face Verification**: MTCNN for bounding box detection followed by InceptionResnetV1 for high-dimensional facial embeddings, compared via cosine similarity.
5. **Decision Engine**: Deterministic rules that turn the extracted fields and face score into a verdict with reason codes (see [below](#the-decision)).
6. **REST API**: A FastAPI backend that runs these steps and returns the verdict, its reasons and masked fields.

## The decision

Reading a document is not the same as trusting it. [`src/decision/`](src/decision/) checks what was read and returns a verdict with reason codes:

| Check | Catches |
|---|---|
| Aadhaar format and Verhoeff check digit | any single wrong digit, any two neighbouring digits swapped |
| PAN format, individual holder type, surname initial | made-up PANs, PANs of companies or other people |
| Passport and driving-licence formats, date of birth, age 18+ | impossible or under-age applications |
| Two documents: name, date of birth, gender | documents that belong to different people |
| Face score | a different person, or a face that could not be found |

**It rejects automatically only when a misread document cannot explain the problem** (clearly different names, a clear face mismatch, two documents agreeing the applicant is under age). Everything else doubtful goes to a person.

### Results

2,000 simulated applications per row, each an Aadhaar card plus a PAN card with a matching face. "Before" is the rule this engine replaced: approve if a name and number were read and the face matched. Full table: [`results/decision/decisions.md`](results/decision/decisions.md).

| Application | Approved before | Approved now |
|---|---|---|
| Genuine, read correctly | 100 % | 100 % |
| Genuine, name written differently on the two documents | 100 % | 98.4 % |
| Genuine, one digit misread | 100 % | 47.4 % (the rest go to a person) |
| Made-up Aadhaar number | 100 % | 11.3 % |
| Made-up PAN | 100 % | 0.3 % |
| PAN borrowed from someone else | 100 % | 12.0 % |
| Second document from a stranger, a relative or a look-alike name | 100 % | 0 % |
| Date of birth edited on one document, or applicant under 18 | 100 % | 0 % |

About one random number in ten has a valid Aadhaar check digit, and some people share a surname initial, so those two rows cannot reach zero without a registry lookup. These are tests of the rules on synthetic data, given what was read; they do not measure reading accuracy or face matching.

**Name matching** copes with reordered or dropped parts, initials, titles and spelling (Lakshmi / Laxmi). On 5,200 held-out pairs its AUC is 0.981, against 0.886 for sorted-word string similarity, and it sends 5.8 % of same-person pairs to review against 38.5 %. Names such as Kiran and Karan are still hard: 28.5 % of look-alike pairs pass on the name alone, and the date of birth has to catch them. Cut-offs are chosen by cost on separate pairs: [`results/decision/name_matching.md`](results/decision/name_matching.md).

**Privacy.** Aadhaar numbers are returned with only the last four digits, and the decision log stores reason codes and scores, never names, numbers or dates of birth.

```json
{
  "verdict": "MANUAL_REVIEW",
  "decision_id": "5f0c…",
  "reasons": [{"code": "AADHAAR_CHECKSUM_INVALID", "severity": "REVIEW", "source": "document_1",
               "message": "The Aadhaar number fails its check digit."}],
  "extracted_fields": {"name": "Ravi Sharma", "doc_number": "XXXX XXXX 2341"}
}
```

Reproduce: `python scripts/evaluate_decisions.py` and `python scripts/evaluate_name_matching.py` (seconds on a laptop, no models needed).

## Model Details

| Pipeline | Role | Model | Framework |
|----------|------|-------|-----------|
| Document | VLM Extractor | Qwen2.5-VL-3B-Instruct-4bit | MLX (mlx-vlm) |
| Document | OCR Backend | PaddleOCR 3.7.0 | PaddlePaddle |
| Document | OCR-LLM Extractor | Qwen2.5-1.5B-Instruct-4bit | MLX (mlx-lm) |
| Face | Detector | MTCNN | PyTorch |
| Face | Embedder | InceptionResnetV1 | PyTorch |

## Training & Fine-Tuning Approach

The OCR-LLM extractor is Qwen2.5-1.5B-Instruct fine-tuned with LoRA to turn noisy OCR text into a fixed JSON record.

- **GPU pipeline (the reported results):** QLoRA with Hugging Face PEFT and bitsandbytes (4-bit NF4, double quantisation). LoRA rank 16, alpha 32, dropout 0.05 on all seven attention and MLP projections (18.5M trainable parameters). 2 epochs over 4,000 rows: 500 optimizer steps at batch 8 × accumulation 2, learning rate 2e-4. The loss covers only the answer tokens. It runs on a free Kaggle T4 from a packaged commit ([`kaggle/`](kaggle/)), and every result records the commit that produced it.
- **Apple Silicon:** `src/training/train.py` trains with MLX for local inference on a Mac.

### Synthetic Data Generation
Due to the highly sensitive nature of PII (Personally Identifiable Information) on identity documents, the entire dataset is generated synthetically with the Python `Faker` library (`en_IN` locale) to mimic Aadhaar, PAN, passports and driving licences. `python -m src.training.dataset` builds every split from one seed. Training and test names come from disjoint pools, so the held-out splits measure names the model has never seen.

### OCR Noise Augmentation
To bridge the gap between pristine synthetic text and real mobile scans, an OCR degradation step injects character-level noise: visually similar characters are swapped (e.g., `0` vs `O`, `8` vs `B`) and whitespace is dropped or added. Training uses 4% noise with one document in five left clean; the noise splits test 0%, 4%, 8% and 12%.

## Evaluation Methodology & Results

Full run: commit `20f5de9`, Kaggle T4, 1,900 test documents in six splits, greedy decoding. A document counts as correct when all four fields (name, date of birth, document number, document type) match exactly after normalising case, spacing and date separators. Brackets are Wilson 95% intervals. Three systems share the same 4-bit weights:

- **base**: the base model with the training prompt;
- **base + schema prompt**: the base model told the four keys, the date format and the allowed document types. This is the fair baseline: the training prompt never names the keys, so the plain base model invents its own (`dateOfBirth`, `aadharNumber`) and scores 0%;
- **fine-tuned**: the LoRA adapter with the training prompt.

**All four fields correct**

| Test split | Documents | base | base + schema prompt | fine-tuned |
|---|---|---|---|---|
| Training-pool names, 4% noise (1 in 5 clean) | 300 | 0.0% | 33.3% [28.2–38.9] | **68.7%** [63.2–73.7] |
| Held-out names, 4% noise (1 in 5 clean) | 400 | 0.0% | 32.8% [28.3–37.5] | **65.8%** [61.0–70.2] |
| Held-out names, clean text | 300 | 0.0% | 62.0% [56.4–67.3] | **91.3%** [87.6–94.0] |
| Held-out names, 4% noise on every document | 300 | 0.0% | 23.7% [19.2–28.8] | **51.3%** [45.7–56.9] |
| Held-out names, 8% noise | 300 | 0.0% | 11.7% [8.5–15.8] | **34.0%** [28.9–39.5] |
| Held-out names, 12% noise | 300 | 0.0% | 4.3% [2.5–7.3] | **15.0%** [11.4–19.5] |

**Per field, held-out names (400 documents)**

| Field | base + schema prompt | fine-tuned |
|---|---|---|
| Name | 74.8% [70.3–78.8] | 79.8% [75.5–83.4] |
| Date of birth | 86.5% [82.8–89.5] | 92.5% [89.5–94.7] |
| Document number | 66.8% [62.0–71.2] | 84.0% [80.1–87.3] |
| Document type | 64.2% [59.4–68.8] | 100.0% [99.1–100.0] |
| Valid JSON | 100.0% | 100.0% |

What this shows:
- **Fine-tuning doubles full-document accuracy** over the schema-prompted base model on held-out names (65.8% against 32.8%; the intervals do not overlap). The largest gains are document type and document number.
- **No sign of memorised names:** held-out names score 65.8% against 68.7% for training-pool names, and the intervals overlap.
- **Noise is the limit.** Accuracy falls from 91% on clean text to 15% at 12% noise. Exact match is strict: about half the wrong fields are within one character of the truth.

**Failure mode: confident rewriting.** On clean text the fine-tuned model gets 22 of 300 names wrong, and each one is a rare spelling replaced by a common one: Chad → Chadda, Bath → Batra, Chaudry → Chaudhry, Faraj → Faraz. It also inserts a digit into 4 PAN numbers (KQUAL1562S → KQUAL15628S). For KYC this is the dangerous kind of error, because the output is a different, valid-looking identity.

**A cheap guard (exploratory).** Sending a document to review whenever an extracted name word, document number or date of birth does not appear in its OCR text catches all 26 wrong documents on clean text, without flagging a correct one. On held-out names with 4% noise, it accepts 53% of documents automatically, and 3.8% of those are wrong; with no guard, 34% of all documents are wrong. The rule has no tuned thresholds, but it was chosen after reading these errors, so these numbers are exploratory. Details: [`results/peft/error_analysis.md`](results/peft/error_analysis.md), reproduced by `scripts/analyse_extraction_errors.py`.

All metrics, the training log and the run settings are in [`results/peft/`](results/peft/). An earlier README figure (80% on 50 samples) came from a small, differently built sample and is superseded by this run.

### End to end, on two CPU cores

The whole service, tested the way a user reaches it: 120 applications sent over HTTP to the API server, pinned to two CPU cores (the size of a free Hugging Face Space). Each application is an Aadhaar card, a PAN card and a selfie. The cards are rendered with synthetic identities (held-out names, valid check digits, marked SPECIMEN) and real LFW face photos, then photographed (tilt, blur, lighting). Commit `614b774`, Kaggle CPU kernel `kaggle/e2e_cpu`. Brackets are Wilson 95% intervals.

| Application | n | Verdict as expected | Expected reason found |
|---|---|---|---|
| genuine | 60 | 65.0% [52–76] approved | – |
| selfie of someone else | 20 | 100% [84–100] rejected | 100% |
| PAN card with another name | 15 | 100% [80–100] rejected | 100% |
| Aadhaar number with a broken check digit | 15 | 93.3% [70–99] sent to review | 93.3% |
| under 18 | 10 | 100% [72–100] rejected | 100% |

- **Every application gets a verdict:** 120 of 120, no server errors; 81.7% [74–88] match the verdict the true fields give.
- **Why genuine applicants are not approved** (21 of 60; one can have several reasons): an uncertain face match (12), a value the model read that is not printed in the OCR text (9: 7 names, 3 numbers), and a PAN number that fails its format check (4). The not-in-text check is the guard from the evaluation above, now in the decision engine. On its own it holds up 3 genuine applications (5 points of automatic approval). On 40 cards read again offline it flags 4, and 2 of the 36 it lets through are wrong (5.6% [2–18]).
- **Fields through the API:** all four right on 86.7% of Aadhaar cards and 91.7% of PAN cards.
- **The OCR text has to look like the training text:** joined with " | ", as the model was trained, all four fields are right on 85% of cards; joined with spaces, on 48%.
- **Time:** 86 s per application at the median. Each card spends about 24 s in the language model, 17 s in OCR and 2 s in the CLIP classifier, which names the document type correctly only 57.5% of the time (the language model: 96–100%). The server peaks at 11 GB of memory.

Full report: [`results/e2e/report.md`](results/e2e/report.md); reproduce with `kaggle/e2e_cpu/run.py`.

### Faster on CPU

A speed study on 60 of the same cards ([`results/speed/`](results/speed/speed_report.md), `scripts/speed_study.py`) measured each language-model precision and OCR setting on the same two cores:

| Language model | All four fields | Document type | s per card | Peak memory |
|---|---|---|---|---|
| float32 + LoRA adapter (before) | 86.7% | 96.7% | 21.5 | 9.3 GB |
| GGUF Q8_0 | 91.7% | 95.0% | 9.8 | 2.2 GB |
| **GGUF Q5_K_M** | **91.7%** | **96.7%** | **7.9** | **1.7 GB** |
| GGUF Q4_K_M | 76.7% | 83.3% | 6.2 | 2.1 GB |

Q4_K_M is the fastest, but it types 10 of 60 cards wrong, and an Aadhaar card typed as anything else skips its checksum, so the service uses Q5_K_M (the adapter merged into the base model, then quantized with llama.cpp). PaddleOCR's mobile models without page preprocessing read a card in 4.4 s instead of 16.0 s, with every true field still in the text (60/60). These are now the defaults, and CLIP is off: the document type comes from the language model.

The same 120 applications with these settings ([`results/e2e_fast/`](results/e2e_fast/report.md)):

| | before | now |
|---|---|---|
| Time per application (median) | 86.0 s | **24.0 s** |
| Cold start | 112 s | **37 s** |
| Peak memory | 11.1 GB | **3.1 GB** |
| Verdict as expected | 81.7% [74–88] | **83.3%** [76–89] |
| Genuine applicants approved automatically | 65.0% [52–76] | **68.3%** [56–79] |
| All four fields right, Aadhaar / PAN | 86.7% / 91.7% | **94.2% / 95.0%** |
| Document type right | 57.5% (CLIP) | **99.2%** (from the text) |

Impostor selfies, name mismatches and minors are still all rejected, and 14 of 15 broken check digits still go to review. Cleaner OCR text also means fewer readings the not-in-text check has to stop: it holds up 4 genuine applications instead of 10. To serve the GGUF model, set `VERIFYLENS_EXTRACTION_MODE=ocr_llm_gguf` and `VERIFYLENS_GGUF_MODEL` to the file (local, or `owner/repo/file.gguf` on the Hub).

## Example OCR → JSON Flow

Here is a real example of the pipeline running successfully:

**Raw OCR Output (from PaddleOCR):**
```text
PASSPORT Name: Kai Gole PHOTO Date of Birth: 30/05/2007 Passport No.: D1419610
```

**Fine-Tuned Extractor Output (Qwen2.5 + LoRA):**
```json
{
    "name": "Kai Gole",
    "dob": "30/05/2007",
    "doc_number": "D1419610"
}
```
*(PaddleOCR Confidence: 0.996)*

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sunset0331/VerifyLens.git
   cd VerifyLens
   ```

2. **Create a Python 3.12 environment:**
   ```bash
   python -m venv .venv312
   source .venv312/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the unit tests
The unit tests mock every model call, so they need only the light, pinned set in `requirements-dev.txt` (no MLX, PaddleOCR or PyTorch):
```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```
Tests that load real model weights are marked `integration` and are skipped by default.

## Usage Instructions

### Running Training and Evaluation
On a CUDA GPU (the reported results):
```bash
python -m src.training.dataset --output data/v2
python -m src.training.train_peft --data-dir data/v2 --output-dir outputs/train
python -m src.training.eval_peft --data-dir data/v2 --adapter outputs/train/adapter --out outputs/eval
```
On a free Kaggle T4, package the committed code and push the runner (see [`kaggle/package_code.sh`](kaggle/package_code.sh)):
```bash
KAGGLE_OWNER=<your-kaggle-username> kaggle/package_code.sh
kaggle datasets create -p dist/verifylens-src
kaggle kernels push -p kaggle/train_eval --accelerator NvidiaTeslaT4
```
On Apple Silicon with MLX:
```bash
python -m src.training.train --iters 600 --batch-size 4
python -m src.training.evaluate
```

### Running the API
Boot the FastAPI server for end-to-end KYC verification:
```bash
uvicorn src.api.server:app --reload
```
You can then POST form data (`id_image`, `selfie_image`, and optionally `second_id_image` to cross-check a second document) to `http://localhost:8000/verify`.

## Project Structure

```text
VerifyLens/
├── src/
│   ├── document/
│   │   ├── ocr.py              # PaddleOCR wrapper
│   │   └── field_extractor.py  # Qwen2.5 OCR-to-JSON extractor via mlx_lm
│   ├── face/
│   │   ├── detector.py         # MTCNN face detection
│   │   ├── embedder.py         # InceptionResnetV1 embedding model
│   │   └── matcher.py          # Cosine similarity logic
│   ├── decision/
│   │   ├── engine.py           # Verdict, thresholds and audit record
│   │   ├── id_numbers.py       # Aadhaar / PAN / passport / licence rules
│   │   ├── name_match.py       # Name matching across documents
│   │   ├── masking.py          # Aadhaar masking
│   │   └── reasons.py          # Reason codes
│   ├── training/
│   │   ├── train.py            # MLX QLoRA fine-tuning script
│   │   └── evaluate.py         # Diagnostic evaluation script
│   └── api/
│       ├── server.py           # FastAPI app routes
│       └── pipeline.py         # Concurrent orchestration pipeline
├── checkpoints/
│   └── verifylens-adapter/     # Fine-tuned LoRA weights
└── data/                       # Synthetic data pipelines
```

## Limitations

- **Synthetic Validation:** The current validation dataset is entirely synthetic. Real-world physical documents possess distinct photometric distortions (glare, holograms) that this dataset may not perfectly capture.
- **Name rewriting:** the fine-tuned model sometimes replaces a rare surname with a common one, even on clean text (see Evaluation). Route outputs that do not appear in the OCR text to review.
- **OCR Distribution Shift:** Real-world OCR error distributions may differ from the programmatic 4% character-swap noise applied during training.
- **Field Performance Variation:** Model performance is not uniform across fields: on held-out names, names are the weakest (79.8%) and document type the strongest (100%).
- **Face Verification Baseline:** The facial verification backend currently uses MTCNN + InceptionResnetV1, which is effective but serves as a baseline compared to modern ArcFace/RetinaFace architectures.
- **Decision Thresholds:** The face thresholds are provisional until face matching is evaluated on real pairs. ID numbers are checked for form, not looked up in any registry.
- **Platform Constraints:** the MLX back ends run only on Apple Silicon. On Linux, the PyTorch and GGUF back ends run on CPU (the GGUF one is the measured CPU setup above).

## Future Improvements

1. **ArcFace/RetinaFace Upgrade**: Replace the MTCNN/InceptionResnetV1 pipeline with state-of-the-art RetinaFace detection and ArcFace embeddings to increase facial recognition robustness under severe poses and varied lighting.
2. **Hybrid VLM + LoRA Architecture**: **IMPLEMENTED.** We successfully fused Approach 1 and Approach 2. The VLM executes spatial layout classification (`doc_type` = 100%), while OCR+LoRA excels at high-fidelity identity string extraction. The Hybrid pipeline achieved a 75.5% exact-match rate on a 200-sample synthetic benchmark, proving the complementary strengths of the two architectures.
3. **Hardware Agnosticism**: Standardize the extraction pipeline utilizing PyTorch/vLLM so the API can scale seamlessly across Linux/CUDA environments in production.
