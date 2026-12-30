"""
Kaggle CPU runner: the whole VerifyLens service, end to end, on two CPU cores.

What it does:
  1. installs the Docker image's pinned packages (requirements-docker.txt) into a
     fresh virtual environment, as the Dockerfile does;
  2. builds the test applications: rendered cards with real LFW faces
     (src/evaluation/e2e_cases.py);
  3. starts the API server with the fine-tuned adapter, pinned to two cores with
     two threads per library, the size of a free Hugging Face Space;
  4. sends every application over HTTP, one at a time (scripts/run_e2e.py send);
  5. stops the server, then gives the model the same OCR blocks joined with spaces
     and with " | " (scripts/e2e_ablation.py);
  6. writes the report (scripts/run_e2e.py report).

Inputs: <owner>/verifylens-src (the code, from kaggle/package_code.sh), the LFW
dataset, and the output of the <owner>/verifylens-qlora kernel (the adapter).
Everything is written to /kaggle/working/out.

MODE = "smoke" sends one application of each kind (about 25 minutes); MODE = "full"
sends 120 and compares separators on 40 cards (about 5.5 hours: on two cores an
application takes about two minutes with this baseline).
"""

import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time

MODE = "full"  # "smoke" or "full"
# "fast": the speed study's choices (Q5_K_M GGUF from the verifylens-speed-cpu kernel, mobile
# OCR without page preprocessing, no CLIP). "baseline": the float32 model with its adapter,
# PaddleOCR's default models with page preprocessing, and CLIP, as the run before them.
PROFILE = "fast"

OUT = "/kaggle/working/out"
CODE = "/tmp/VerifyLens"
VENV = "/tmp/venv"
PY = f"{VENV}/bin/python"
CASES = "/tmp/e2e"
CORES, THREADS = "0,1", 2
SETTINGS = {"smoke": {"size": "smoke", "ablation_docs": 4}, "full": {"size": "full", "ablation_docs": 40}}


WARM = """
import json, sys
from pathlib import Path
from PIL import Image
sys.path.insert(0, ".")
from src.api.pipeline import pipeline

pipeline._init_document_models()
pipeline._init_face_models()
cases = Path(sys.argv[1])
case = json.loads((cases / "cases.jsonl").read_text().splitlines()[0])
text = pipeline._extractor.read_text(Image.open(cases / case["files"]["pan"]))
print("OCR check:", text)
if not text.strip():
    raise SystemExit("OCR read nothing from a test card")
"""


def sh(cmd: str, env=None) -> None:
    print(f"\n$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, env=env, cwd=CODE if os.path.exists(CODE) else None)


def fetch_code() -> str:
    """Unpack the code dataset into CODE; return the commit it was made from."""
    if os.path.exists(CODE):
        shutil.rmtree(CODE)
    tars = glob.glob("/kaggle/input/**/verifylens-src.tar.gz", recursive=True)
    if tars:
        os.makedirs(CODE)
        with tarfile.open(tars[0]) as t:
            t.extractall(CODE, filter="data")
    else:  # Kaggle may have unpacked the archive on upload
        hits = glob.glob("/kaggle/input/**/src/api/server.py", recursive=True)
        if not hits:
            raise SystemExit("Code dataset not found: attach <owner>/verifylens-src to this kernel.")
        shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hits[0]))), CODE)
    commits = glob.glob("/kaggle/input/**/COMMIT", recursive=True)
    return open(commits[0]).read().strip() if commits else "unknown"


def find_one(pattern: str, what: str) -> str:
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise SystemExit(f"{what} not found ({pattern})")
    return hits[0]


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def peak_rss_mb(pid: int):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024)
    except OSError:
        return None


def main() -> None:
    start = time.time()
    settings = SETTINGS[MODE]
    os.makedirs(OUT, exist_ok=True)
    commit = fetch_code()
    print(f"mode={MODE} profile={PROFILE} commit={commit} python={platform.python_version()} cpu={cpu_model()} "
          f"cores={os.cpu_count()}", flush=True)

    # 1. The Docker image's packages, in a clean environment on the image's Python (3.12;
    # Kaggle's own is newer and has no ensurepip). uv fetches that Python if needed.
    sh(f"{sys.executable} -m pip install -q uv")
    sh(f"{sys.executable} -m uv venv --clear --seed --python 3.12 {VENV}")
    sh(f"{PY} -m pip install -q --extra-index-url https://download.pytorch.org/whl/cpu "
       f"--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu -r requirements-docker.txt")
    sh(f"{PY} -m pip install -q --no-deps facenet-pytorch==2.6.0")
    sh(f"{PY} -m pip install -q faker==40.69.0 httpx==0.29.0")  # test-only: case builder and client
    installed = time.time()

    # 2. Test applications.
    adapter = os.path.dirname(find_one("/kaggle/input/**/adapter/adapter_config.json", "Fine-tuned adapter"))
    faces = os.path.dirname(os.path.dirname(find_one("/kaggle/input/**/AJ_Cook/AJ_Cook_0001.jpg", "LFW faces")))
    sh(f"{PY} -m src.evaluation.e2e_cases --faces {faces} --out {CASES} --size {settings['size']}")
    shutil.copy(f"{CASES}/manifest.json", f"{OUT}/cases_manifest.json")
    shutil.copy(f"{CASES}/cases.jsonl", f"{OUT}/cases.jsonl")

    env = {**os.environ, "VERIFYLENS_CPU_THREADS": str(THREADS), "OMP_NUM_THREADS": str(THREADS),
           "MKL_NUM_THREADS": str(THREADS), "VERIFYLENS_AUDIT_LOG": f"{OUT}/decisions.jsonl", "HF_HOME": "/tmp/hf",
           "PYTHONUNBUFFERED": "1"}
    if PROFILE == "fast":
        gguf = find_one("/kaggle/input/**/verifylens-q5_k_m.gguf", "Q5_K_M GGUF (verifylens-speed-cpu output)")
        env.update(VERIFYLENS_EXTRACTION_MODE="ocr_llm_gguf", VERIFYLENS_GGUF_MODEL=gguf)
    else:
        env.update(VERIFYLENS_EXTRACTION_MODE="ocr_llm_hf", VERIFYLENS_HF_ADAPTER=adapter,
                   VERIFYLENS_OCR_DOC_PREPROCESS="1", VERIFYLENS_OCR_MODELS="default", VERIFYLENS_DOC_CLASSIFIER="clip")

    # Download every model once, so the server's cold start is loading from disk, as it
    # would be in an image with the models baked in, not downloading.
    # Then read one card, and stop here if OCR returns nothing: an hour of empty reads
    # would otherwise look like a run.
    t0 = time.time()
    with open("/tmp/warm.py", "w") as f:
        f.write(WARM)
    sh(f"{PY} /tmp/warm.py {CASES}", env=env)
    download_minutes = round((time.time() - t0) / 60, 1)

    # 3-4. The server on two cores, and every application over HTTP.
    pin = ["taskset", "-c", CORES] if shutil.which("taskset") else []  # without it, all cores, and the report says so
    log = open(f"{OUT}/server.log", "w")
    server = subprocess.Popen(
        [*pin, PY, "-m", "uvicorn", "src.api.server:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT)
    rss = None
    try:
        sh(f"{PY} scripts/run_e2e.py send --cases {CASES} --url http://127.0.0.1:8000 --out {OUT}", env=env)
        rss = peak_rss_mb(server.pid)
    finally:
        server.terminate()
        server.wait(timeout=60)
        log.close()
    served = time.time()

    # 5. Spaces against " | ", on the same OCR blocks.
    sh(f"{' '.join(pin)} {PY} scripts/e2e_ablation.py --cases {CASES} --out {OUT}/ablation.jsonl "
       f"--documents {settings['ablation_docs']}", env=env)

    # 6. Report.
    run = {"mode": MODE, "profile": PROFILE, "commit": commit[:7], "cpu": cpu_model(), "cores_used": len(CORES.split(",")) if pin else os.cpu_count(),
           "threads_per_library": THREADS, "python": platform.python_version(),
           "server_peak_rss_mb": rss, "install_minutes": round((installed - start) / 60, 1),
           "model_download_minutes": download_minutes,
           "serving_minutes": round((served - installed) / 60, 1)}
    with open(f"{OUT}/run_info.json", "w") as f:
        json.dump(run, f, indent=2)
    sh(f"{PY} scripts/run_e2e.py report --cases {CASES} --out {OUT} --ablation {OUT}/ablation.jsonl "
       f"--run-info {OUT}/run_info.json")
    sh(f"{PY} -m pip freeze > {OUT}/pip_freeze.txt")
    print(f"done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
