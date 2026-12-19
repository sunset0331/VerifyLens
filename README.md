# VerifyLens

**Multimodal KYC verification pipeline combining document intelligence, OCR-to-JSON language modeling, direct Vision-Language Models (VLMs), and facial verification.**

VerifyLens automates identity document verification and KYC (Know Your Customer) workflows. Real-world document extraction is often brittle due to noisy OCR (Optical Character Recognition) resulting from poor lighting, blur, and low-resolution uploads. VerifyLens solves this by offering a dual-extraction backend: 
1. **Approach 1 (OCR + LLM):** Feeds raw, noisy PaddleOCR output into a locally-hosted, fine-tuned Language Model (Qwen2.5-1.5B) that acts as an intelligent parser.
2. **Approach 2 (Direct VLM):** Bypasses OCR entirely, reading document pixels directly via a Vision-Language Model (Qwen2.5-VL) to emit structured JSON.

A parallel facial verification pipeline independently confirms the user's identity.

---

## Architecture

```text
Input: [ID Document Image] + [Selfie Image]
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
         └─────────┬─────────────┘
                   ▼
          ┌─────────────────┐
          │     Fusion      │
          │(Cosine matching,│
          │ field validation)│
          └─────────────────┘
                   ▼
           [Final KYC Verdict]
```

## Key Components

1. **Document Extraction Router**: Dynamically routes document processing to either the `vlm` or `ocr_llm` backend based on configuration.
2. **Vision-Language Model (VLM)**: Qwen2.5-VL extracts identity fields directly from document images with robust layout understanding (Approach 2).
3. **OCR-to-JSON Language Model**: PaddleOCR 3.7.0 combined with a fine-tuned Qwen2.5-1.5B model to act as a resilient OCR parser (Approach 1).
4. **Face Verification**: MTCNN for bounding box detection followed by InceptionResnetV1 for high-dimensional facial embeddings, compared via cosine similarity.
5. **REST API**: A FastAPI backend that orchestrates the execution of these pipelines to return a standardized verification verdict.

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
You can then POST form data (`id_image`, `selfie_image`) to `http://localhost:8000/verify`.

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
- **Platform Constraints:** This repository is heavily optimized for Apple Silicon (macOS) via MLX and currently assumes it as the intended local inference environment.

## Future Improvements

1. **ArcFace/RetinaFace Upgrade**: Replace the MTCNN/InceptionResnetV1 pipeline with state-of-the-art RetinaFace detection and ArcFace embeddings to increase facial recognition robustness under severe poses and varied lighting.
2. **Hybrid VLM + LoRA Architecture**: **IMPLEMENTED.** We successfully fused Approach 1 and Approach 2. The VLM executes spatial layout classification (`doc_type` = 100%), while OCR+LoRA excels at high-fidelity identity string extraction. The Hybrid pipeline achieved a 75.5% exact-match rate on a 200-sample synthetic benchmark, proving the complementary strengths of the two architectures.
3. **Hardware Agnosticism**: Standardize the extraction pipeline utilizing PyTorch/vLLM so the API can scale seamlessly across Linux/CUDA environments in production.
