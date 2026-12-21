"""Send the end-to-end applications to a running VerifyLens server, then score the answers.

Usage (from the repo root):
    python scripts/run_e2e.py send   --cases <dir> --url http://127.0.0.1:8000 --out <dir>
    python scripts/run_e2e.py report --cases <dir> --out <dir> [--ablation <file>] [--run-info <file>]

`send` posts each application (two cards and a selfie) to /verify, one at a time, the
way a user's browser would. The first application is sent once more before the
others: that first request includes loading the models and is kept as the cold start.
Responses go to <out>/responses.jsonl as they arrive, so a stopped run keeps its work.

`report` writes <out>/metrics.json (with one row per application) and <out>/report.md.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import e2e_report  # noqa: E402


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _post(client, url: str, cases_dir: Path, case: dict) -> dict:
    first, second = case["order"]
    paths = {"id_image": case["files"][first], "second_id_image": case["files"][second],
             "selfie_image": case["files"]["selfie"]}
    files = {field: (Path(p).name, (cases_dir / p).read_bytes(), "image/jpeg") for field, p in paths.items()}
    t0 = time.perf_counter()
    res = client.post(f"{url}/verify", files=files)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    try:
        body = res.json()
    except ValueError:
        body = None
    return {"id": case["id"], "status_code": res.status_code, "client_ms": ms, "body": body}


def _wait_until_healthy(client, url: str, seconds: int) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            if client.get(f"{url}/health").status_code == 200:
                return
        except Exception:
            pass
        time.sleep(2)
    raise SystemExit(f"server at {url} was not healthy within {seconds} s")


def send(args) -> None:
    import httpx

    cases = _read_jsonl(args.cases / "cases.jsonl")[: args.limit or None]
    args.out.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=args.timeout) as client:
        _wait_until_healthy(client, args.url, args.wait)
        cold = _post(client, args.url, args.cases, cases[0])
        print(f"cold start: {cold['client_ms'] / 1000:.1f} s (status {cold['status_code']})", flush=True)
        (args.out / "cold_start.json").write_text(json.dumps(cold, indent=2))
        with open(args.out / "responses.jsonl", "w") as f:
            for i, case in enumerate(cases, start=1):
                res = _post(client, args.url, args.cases, case)
                f.write(json.dumps(res) + "\n")
                f.flush()
                verdict = (res["body"] or {}).get("verdict")
                print(f"[{i}/{len(cases)}] {case['id']}: {verdict} (expected {case['expected_verdict']}), "
                      f"{res['client_ms'] / 1000:.1f} s", flush=True)


def report(args) -> None:
    cases = _read_jsonl(args.cases / "cases.jsonl")
    responses = _read_jsonl(args.out / "responses.jsonl")
    cold_path = args.out / "cold_start.json"
    cold = json.loads(cold_path.read_text())["client_ms"] if cold_path.exists() else None
    ablation = _read_jsonl(args.ablation) if args.ablation and args.ablation.exists() else None
    run = json.loads(args.run_info.read_text()) if args.run_info and args.run_info.exists() else None
    metrics = e2e_report.summarise(cases, responses, cold, ablation)
    (args.out / "metrics.json").write_text(json.dumps({"run": run, **metrics}, indent=2))
    (args.out / "report.md").write_text(e2e_report.markdown(metrics, run))
    print((args.out / "report.md").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("send")
    s.add_argument("--cases", type=Path, required=True)
    s.add_argument("--url", default="http://127.0.0.1:8000")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--timeout", type=float, default=900, help="seconds per request")
    s.add_argument("--wait", type=int, default=300, help="seconds to wait for /health")
    r = sub.add_parser("report")
    r.add_argument("--cases", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--ablation", type=Path)
    r.add_argument("--run-info", type=Path)
    args = parser.parse_args()
    {"send": send, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
