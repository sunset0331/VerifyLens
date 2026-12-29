"""
Kaggle CPU runner: the speed study (scripts/speed_study.py) on two pinned cores.

What it does:
  1. installs the Docker image's pinned packages into a fresh environment, as
     kaggle/e2e_cpu/run.py does, plus llama-cpp-python and llama.cpp's GGUF converter;
  2. builds the end-to-end test cards (same size and seed as the end-to-end run);
  3. merges the fine-tuned adapter into the base model, converts it to an F16 GGUF and
     quantizes that to Q8_0, Q5_K_M and Q4_K_M;
  4. reads N cards with each OCR setting;
  5. gives each language-model back end the default OCR text, and the GGUF models the
     text of the other OCR settings;
  6. writes the report, and keeps the quantized files for the next end-to-end run.

Every timed step runs in its own process, pinned to cores 0 and 1 with two threads per
library: the size of a free Hugging Face Space, and the end-to-end run's setting.

Inputs: <owner>/verifylens-src (kaggle/package_code.sh), the LFW dataset and the output of
the <owner>/verifylens-qlora kernel (the adapter). Everything goes to /kaggle/working/out.

MODE = "smoke": 4 cards, two OCR settings, two back ends (about 40 minutes, most of it
installing and converting). MODE = "full": 60 cards and every setting (about 2.5 hours).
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

MODE = "smoke"  # "smoke" or "full"

OUT = "/kaggle/working/out"
CODE = "/tmp/VerifyLens"
VENV = "/tmp/venv"
PY = f"{VENV}/bin/python"
CASES = "/tmp/e2e"
MERGED = "/tmp/merged"
GGUF = "/tmp/gguf"
LLAMA_CPP = "/tmp/llama.cpp"
BASE = "Qwen/Qwen2.5-1.5B-Instruct"
CORES, THREADS = "0,1", 2

SETTINGS = {
    "smoke": {"cards": 4, "ocr": ["default", "no_page_preprocess_mobile"],
              "llm": ["hf_peft", "gguf_q4_k_m"], "llm_on_other_ocr": ["gguf_q4_k_m"]},
    "full": {"cards": 60, "ocr": ["default", "no_page_preprocess", "no_page_preprocess_mobile"],
             "llm": ["hf_peft", "hf_merged", "gguf_f16", "gguf_q8_0", "gguf_q5_k_m", "gguf_q4_k_m"],
             "llm_on_other_ocr": ["gguf_q8_0", "gguf_q4_k_m"]},
}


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


def backend_args(name: str, adapter: str) -> str:
    if name == "hf_peft":
        return f"--backend hf_peft --adapter {adapter}"
    if name == "hf_merged":
        return f"--backend hf_merged --model {MERGED}"
    return f"--backend gguf --model {GGUF}/verifylens-{name.split('_', 1)[1]}.gguf"


def main() -> None:
    start = time.time()
    settings = SETTINGS[MODE]
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(GGUF, exist_ok=True)
    commit = fetch_code()
    print(f"mode={MODE} commit={commit} python={platform.python_version()} cpu={cpu_model()} "
          f"cores={os.cpu_count()}", flush=True)

    # 1. The Docker image's packages on Python 3.12, plus llama.cpp's pieces.
    sh(f"{sys.executable} -m pip install -q uv")
    sh(f"{sys.executable} -m uv venv --clear --seed --python 3.12 {VENV}")
    sh(f"{PY} -m pip install -q --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-docker.txt")
    sh(f"{PY} -m pip install -q --no-deps facenet-pytorch==2.6.0")
    sh(f"{PY} -m pip install -q faker==40.69.0")  # test-only: the case builder
    sh(f"{PY} -m pip install -q llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu")
    sh(f"git clone -q --depth 1 https://github.com/ggml-org/llama.cpp {LLAMA_CPP}")
    sh(f"{PY} -m pip install -q {LLAMA_CPP}/gguf-py sentencepiece protobuf")
    installed = time.time()

    env = {**os.environ, "VERIFYLENS_CPU_THREADS": str(THREADS), "OMP_NUM_THREADS": str(THREADS),
           "MKL_NUM_THREADS": str(THREADS), "HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"}

    # 2. Test cards.
    adapter = os.path.dirname(find_one("/kaggle/input/**/adapter/adapter_config.json", "Fine-tuned adapter"))
    faces = os.path.dirname(os.path.dirname(find_one("/kaggle/input/**/AJ_Cook/AJ_Cook_0001.jpg", "LFW faces")))
    sh(f"{PY} -m src.evaluation.e2e_cases --faces {faces} --out {CASES} --size full")

    # 3. Merge, convert, quantize (all cores: not timed).
    t0 = time.time()
    sh(f"{PY} scripts/speed_study.py merge --base {BASE} --adapter {adapter} --out {MERGED}", env=env)
    sh(f"{PY} {LLAMA_CPP}/convert_hf_to_gguf.py {MERGED} --outtype f16 --outfile {GGUF}/verifylens-f16.gguf", env=env)
    sh(f"{PY} scripts/speed_study.py quantize --f16 {GGUF}/verifylens-f16.gguf --out {GGUF}", env=env)
    convert_minutes = round((time.time() - t0) / 60, 1)

    # 4-5. Timed steps, each in its own process on two cores.
    pin = f"taskset -c {CORES} " if shutil.which("taskset") else ""
    for setting in settings["ocr"]:
        sh(f"{pin}{PY} scripts/speed_study.py ocr --cases {CASES} --cards {settings['cards']} --setting {setting} "
           f"--out {OUT}/ocr__{setting}.jsonl", env=env)
    first = settings["ocr"][0]
    runs = [(name, first) for name in settings["llm"]]
    runs += [(name, other) for other in settings["ocr"][1:] for name in settings["llm_on_other_ocr"]]
    for name, setting in runs:
        sh(f"{pin}{PY} scripts/speed_study.py llm --texts {OUT}/ocr__{setting}.jsonl --name {name} "
           f"{backend_args(name, adapter)} --base {BASE} --out {OUT}/llm__{name}__{setting}.jsonl", env=env)
    measured = time.time()

    # 6. Report, and the quantized files for the end-to-end run.
    os.makedirs(f"{OUT}/gguf", exist_ok=True)
    sizes = {}
    for path in sorted(glob.glob(f"{GGUF}/*.gguf")):
        sizes[os.path.basename(path)] = round(os.path.getsize(path) / 2**20)
        if not path.endswith("f16.gguf"):
            shutil.copy(path, f"{OUT}/gguf/")
    run = {"mode": MODE, "commit": commit[:7], "cpu": cpu_model(), "cores_used": len(CORES.split(",")) if pin else os.cpu_count(),
           "threads_per_library": THREADS, "python": platform.python_version(), "cards": settings["cards"],
           "gguf_mib": sizes, "install_minutes": round((installed - start) / 60, 1),
           "convert_minutes": convert_minutes, "measure_minutes": round((measured - installed) / 60, 1) - convert_minutes}
    with open(f"{OUT}/run_info.json", "w") as f:
        json.dump(run, f, indent=2)
    sh(f"{PY} scripts/speed_study.py report --dir {OUT} --run-info {OUT}/run_info.json")
    sh(f"{PY} -m pip freeze > {OUT}/pip_freeze.txt")
    print(f"done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
