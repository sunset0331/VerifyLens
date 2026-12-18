"""
Kaggle GPU runner: build the dataset, QLoRA-train the extractor, evaluate base vs LoRA.

The code comes from the private dataset `<owner>/verifylens-src`, made by
kaggle/package_code.sh from a specific commit (recorded in COMMIT). Everything
the run produces is written to /kaggle/working/out:

  out/data_manifest.json   dataset seed, name-pool sizes, row counts
  out/train/adapter/       LoRA adapter + tokenizer
  out/train/train_log.json training and validation loss
  out/train/run_info.json  arguments, library versions, runtime
  out/eval/metrics.json    base vs LoRA, every split, Wilson 95 % intervals
  out/eval/metrics.md      the same as tables
  out/eval/predictions/    every prediction, for error analysis
  out/pip_freeze.txt       exact environment
  out/kernel_run.json      mode, commit, wall time

MODE = "smoke" runs the whole pipeline on a handful of rows in ~10 minutes to
catch errors cheaply; MODE = "full" is the real run.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

MODE = "smoke"  # "smoke" or "full"

OUT = "/kaggle/working/out"
CODE = "/tmp/VerifyLens"
DATA = f"{CODE}/data/v2"

SETTINGS = {
    "smoke": {
        "data": "--train-docs 64 --valid-docs 16 --test-seen-docs 16 --test-unseen-docs 16 --noise-docs 16",
        "train": "--max-steps 8 --batch-size 4 --grad-accum 1 --max-valid 16",
        "eval": "--limit 16 --batch-size 16 --splits test_unseen test_noise_12",
    },
    "full": {"data": "", "train": "", "eval": ""},
}


def sh(cmd: str) -> None:
    print(f"\n$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def fetch_code() -> str:
    """Unpack the code dataset into CODE; return the commit it was made from."""
    if os.path.exists(CODE):
        shutil.rmtree(CODE)
    tars = glob.glob("/kaggle/input/**/verifylens-src.tar.gz", recursive=True)
    if tars:
        os.makedirs(CODE)
        with tarfile.open(tars[0]) as t:
            try:
                t.extractall(CODE, filter="data")
            except TypeError:
                t.extractall(CODE)
    else:
        # Kaggle may have unpacked the archive on upload.
        hits = glob.glob("/kaggle/input/**/src/training/dataset.py", recursive=True)
        if not hits:
            raise SystemExit("Code dataset not found: attach <owner>/verifylens-src to this kernel.")
        shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hits[0]))), CODE)
    commits = glob.glob("/kaggle/input/**/COMMIT", recursive=True)
    return open(commits[0]).read().strip() if commits else "unknown"


def main() -> None:
    start = time.time()
    settings = SETTINGS[MODE]
    os.makedirs(OUT, exist_ok=True)

    sh(f"{sys.executable} -m pip install -q peft bitsandbytes faker==40.69.0")
    commit = fetch_code()
    print(f"mode={MODE} commit={commit}", flush=True)
    os.chdir(CODE)

    sh(f"{sys.executable} -m src.training.dataset --output {DATA} {settings['data']}")
    shutil.copy(f"{DATA}/manifest.json", f"{OUT}/data_manifest.json")
    sh(f"{sys.executable} -m src.training.train_peft --data-dir {DATA} --output-dir {OUT}/train {settings['train']}")
    shutil.rmtree(f"{OUT}/train/checkpoints", ignore_errors=True)
    sh(
        f"{sys.executable} -m src.training.eval_peft --data-dir {DATA} "
        f"--adapter {OUT}/train/adapter --out {OUT}/eval {settings['eval']}"
    )
    sh(f"{sys.executable} -m pip freeze > {OUT}/pip_freeze.txt")

    with open(f"{OUT}/kernel_run.json", "w") as f:
        json.dump({"mode": MODE, "commit": commit, "minutes": round((time.time() - start) / 60, 1)}, f, indent=2)
    print(f"done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
