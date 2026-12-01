# colab-run

An agent skill and zero-dependency helper suite for running GPU jobs safely on Google Colab via the `colab` CLI (`google-colab-cli`).

## What is included

```text
colab-run/
  SKILL.md                  Shared operational rules, gates, and long-run pattern
  references/
    scripts.md              Helper script invocation, exit codes, cap math, and lease timing
    examples.md             Self-contained templates (project policy, resumable job, launch flow)
  scripts/
    colabrun.py             Host-side acquire, hold, and release CLI (Python 3 stdlib)
    vm_keepalive.py         Sliced kernel keepalive and status/custody reporter
    vm_pull_loop.sh         Detached VM archive-and-hash custody loop
    vm_deadline.py          VM-side hard deadline and host-lease dead-man's switch
  tests/
    fake_colab.py           Stand-in `colab` CLI for offline testing (no spend)
    test_colabrun.py        Unit tests for acquire, hold, release, pull loop, and deadline
```

## Design highlights

- **Fail-closed spending controls:** Refuses to allocate or send data without an explicit operator go-ahead, a unit cap, and a data ruling. Cross-checks `colab sessions` against `colab usage` before and after every assignment or stop.
- **Ordered GPU fallback:** Retries only on capacity errors (`503 Service Unavailable`), stops on ambiguous state (timeouts or possible orphans), and releases automatically if the assigned rate or planned spend exceeds limits.
- **Long-run resilience and custody:** Runs jobs detached on the VM, holds a single sliced kernel keepalive, periodically tars and SHA-256 hashes outputs for verified host downloads, and renews a host lease over SSH.
- **Defense in depth for billing:** Enforces host-side wall-time and unit caps alongside a VM-side dead-man's switch (`vm_deadline.py`) that unassigns the VM directly if the hard deadline expires or the host stops renewing its lease.

## Requirements

- Python 3.9+ (standard library only) and Bash
- [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) (`colab`, checked against 0.8.0)

## Usage

Install or symlink the `colab-run/` folder into your agent's skills directory, then follow [colab-run/SKILL.md](colab-run/SKILL.md).

## Running tests

Tests run entirely offline against `tests/fake_colab.py` with no network calls or compute-unit spend:

```bash
python3 colab-run/tests/test_colabrun.py
```
