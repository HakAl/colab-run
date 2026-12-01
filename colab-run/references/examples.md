# Worked examples

Self-contained templates showing how to pair `colab-run` with a project policy and a resumable job script.

## 1. Project policy layer (`AGENTS.md` or project skill)

`colab-run` holds rules that apply to every project. A project-specific policy supplies the ceilings, allowed GPUs, and data boundary:

```markdown
## Colab policy (project layer)

- **Allowed data:** Only synthetic benchmarks and public evaluation sets under `eval/public/`. Never upload customer data, credentials, or `.env` files.
- **Approved GPUs and fallback order:** `L4 T4` for smoke runs (cap: 2 units); `H100 G4` for full runs (cap: 40 units, max rate: 25 units/hr).
- **Receipts:** Write acquire receipt, hold log, session log, and pulled archives under `runs/<run-id>/`.
- **Gate:** Every allocation still requires the operator's go-ahead for that specific run.
```

## 2. Minimal resumable job skeleton

Key invariants for `colabrun.py hold` and `vm_pull_loop.sh`:
- Verify the assigned GPU and pick a real (non-emulated) dtype.
- Skip completed items so a new VM can resume from pulled outputs.
- Write `status.json` atomically **last**, only after all output files are flushed.

```python
#!/usr/bin/env python3
"""Minimal resumable GPU job compatible with colabrun.py hold + vm_pull_loop.sh."""
import argparse
import json
import os
import pathlib
import time
import torch


def choose_dtype():
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return "bf16", torch.bfloat16
    return "fp16", torch.float16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-minutes", type=float, default=540.0)
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    status_path = out / "status.json"

    start = time.monotonic()
    deadline = start + args.max_minutes * 60.0

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
    dtype_name, _dtype = choose_dtype()

    meta = {
        "source_commit": os.environ.get("SOURCE_COMMIT", "unknown"),
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "dtype": dtype_name,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    done_ids = set()
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])

    items = list(range(100))
    stopped_early = False
    with rows_path.open("a") as f:
        for item_id in items:
            if item_id in done_ids:
                continue
            if time.monotonic() >= deadline:
                stopped_early = True
                break
            # Replace with actual work:
            result = {"id": item_id, "ok": True}
            f.write(json.dumps(result) + "\n")
            f.flush()
            done_ids.add(item_id)
            print(f"completed item {item_id}/{len(items)}", flush=True)

    # Write status.json atomically last so vm_pull_loop.sh packages all outputs.
    tmp = out / ".status.json.tmp"
    state = "budget_stop" if stopped_early else "completed"
    tmp.write_text(json.dumps({"state": state, "done": len(done_ids), **meta}) + "\n")
    os.replace(tmp, status_path)


if __name__ == "__main__":
    main()
```

## 3. End-to-end host wrapper pattern

```bash
set -euo pipefail

SKILL=/path/to/colab-run
RUN_DIR=runs/exp-20261130-1800
SESSION=exp-auto-20261130-1800
COMMIT=$(git rev-parse HEAD)
mkdir -p "$RUN_DIR"

R() { python3 "$SKILL/scripts/colabrun.py" "$@"; }

# 1. Acquire within rate and unit caps. Do not arm the release trap until acquire
#    exits 0, so a refusal on an existing session name (exit 3) or an unclear
#    state (exit 4) never stops a session this run did not acquire.
R acquire --session "$SESSION" --gpus "H100 G4" --rounds 6 --wait 600 \
  --max-rate 25 --max-units 40 --plan-minutes 600 \
  --receipt "$RUN_DIR/acquire.json"

cleanup() {
  R release --session "$SESSION" --log "$RUN_DIR/session_log.jsonl" || true
}
trap cleanup EXIT

# 2. Upload named files (record sha256 locally) and launch detached services
colab ssh -s "$SESSION" -- mkdir -p /content/job/out </dev/null
colab upload -s "$SESSION" "$SKILL/scripts/vm_pull_loop.sh" /content/job/vm_pull_loop.sh
colab upload -s "$SESSION" "$SKILL/scripts/vm_deadline.py" /content/job/vm_deadline.py
colab upload -s "$SESSION" run.py /content/job/run.py

colab ssh -s "$SESSION" -- \
  'cd /content/job && { CR_DEADLINE_MINUTES=630 nohup python3 vm_deadline.py > deadline.err 2>&1 < /dev/null & }' </dev/null
colab ssh -s "$SESSION" -- \
  'cd /content/job && { CR_OUT=/content/job/out CR_STATUS_FILE=/content/job/out/status.json CR_PULL_EXTRA=/content/job/run.log nohup bash vm_pull_loop.sh > pull_loop.err 2>&1 < /dev/null & }' </dev/null
colab ssh -s "$SESSION" -- \
  "cd /content/job && { SOURCE_COMMIT=$COMMIT nohup python3 run.py --out out --max-minutes 540 > run.log 2>&1 < /dev/null & }" </dev/null

colab ssh -s "$SESSION" -- 'pgrep -af "[v]m_pull_loop|[v]m_deadline|[r]un.py"' </dev/null
colab ssh -s "$SESSION" -- 'cat /content/deadline.log' </dev/null

# 3. Hold kernel, renew host lease, enforce caps, and fetch verified archives
R hold --session "$SESSION" --job-pattern "run.py --out out" \
  --status-file /content/job/out/status.json --progress-log /content/job/run.log \
  --log "$RUN_DIR/hold.log" --pull-dir "$RUN_DIR/pulls" \
  --max-minutes 600 --max-units 40 --receipt "$RUN_DIR/acquire.json" \
  --release-at-limit
```
