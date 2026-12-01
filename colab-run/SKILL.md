---
name: colab-run
description: "Use when running GPU jobs on Google Colab via `colab` (google-colab-cli): GPU fallback, keeping long unattended runs alive, verified archive pulls, unit caps, and session release. Shared operational rules for any project; `colab skill` covers CLI mechanics and project policy covers data and budget."
---

# Colab run (shared layer)

## The gate

Never allocate a VM (`colab new`, `colab run`, or session-creating `colab ssh`) or send local code/data (`colab upload`, `colab exec`, `colab run`, `colab install -r`) without all three:
1. Operator go-ahead for this run (or an approved plan naming it).
2. A compute-unit cap.
3. A ruling on what files may be sent.

A project policy sets ceilings and rules; it is not standing permission to spend. This skill authorizes nothing.

## Layers

1. **Mechanics:** run `colab skill` first. In CLI 0.8.0 it lags the code (wrong `--auth` default; claims unknown `--gpu` becomes A100 when the CLI rejects it). `colab <cmd> --help` wins.
2. **This file:** checked against CLI 0.8.0 (Nov 2026); single-account observations are marked "observed".
3. **Project policy:** project skill or `AGENTS.md` wins on caps, allowed data, GPU lists, and paths, but never disables the gate or long-run rules (overrides older "detached and poll" rules unless the operator says otherwise).

## Never from an agent

`colab auth`, `colab drivemount`, `colab repl`, `colab pay`, `colab edit`, `colab update --install`, `colab url --open`, and any session-creating `colab ssh` (bare, or `-s` naming a nonexistent session, including `--proxy-mode`). Use `colab ssh -s <existing> -- CMD` only.

Never paste `~/.config/colab-cli/colab.log` (contains auth tokens).

## Before anything is spent

- Run `colab usage` and `colab sessions`; expect none or only accountable sessions.
- Everything sent leaves to an outside service (`upload`, `exec -f`, `run`, piped code, requirements). Send only named allowed files, sha256 recorded; never upload a directory.
- Keep a laptop awake and on power (macOS: `caffeinate -is`).
- Smoke first: local static checks, then a capped smoke on the cheapest GPU that fits, then full run. Never debug on H100.
- `colab run` (new+exec+stop; only command propagating script exit code): same gate/receipt; short single-script jobs only.

## Sessions

- Name: `colab new -s <task>-<gpu|auto>-<yyyymmdd-hhmm>` (concise so `colab sessions` does not wrap).
- `colab new` assigns before recording locally; after any failed or timed-out `new`, check `colab sessions` and `colab usage` for orphans before retrying.
- Stop every session on every exit path; verify with `colab sessions`, `colab usage` (`0.00/hr` when nothing else is authorized), and `colab log -s <name> -o <file>.jsonl` after stop.
- One session at a time unless the operator authorized concurrent ones. If concurrent: share default CLI state, own session name, stagger starts 10-15s after a sibling's first `exec` (`colab sessions` in that window can wipe its kernel id). CLI 0.8.0 locks `sessions.json`, so siblings show by name; a `[?]` is never a sibling (orphan, browser tab, other machine, or other `--config`), so report it and do not start beside it. Never use `colab --config` to isolate agents.
- `colab usage` is account-wide; size caps for concurrent sessions together.

## GPU choice and fallback

- Observed: L4/A100/H100 often return 503 (no capacity); T4 is usually available. CLI: 400 = no quota/entitlement; 412 = refused (too many sessions or temporary limit).
- Use an ordered fallback list decided before launch (from plan/operator, never improvised mid-drought): try each once, wait, repeat for fixed rounds with `COLAB_CLI_ASSIGN_RETRIES=1` and `COLAB_CLI_RETRY_BACKOFF=5`. Pinned-GPU protocols have no fallback.
- Retry only 503 (`Service Unavailable`); any other failure stops the loop.
- Assert device name and memory inside the job (`torch.cuda.get_device_name(0)`); add a GPU to a fallback list only after observing its exact device-name string.
- Qualify stand-ins with smoke checks and label them in outputs. Observed: A100 is 40 GB (not a drop-in for 80 GB H100); G4 is "NVIDIA RTX PRO 6000 Blackwell Server Edition", ~95 GB, ~10 units/hr.
- After assignment, verify the `colab usage` rate fits the cap for planned wall time before sending work; count spend from just before `colab new`.
- PyTorch: use `torch.cuda.is_bf16_supported(including_emulation=False)` (bf16 on L4/A100/H100; fp16 + `GradScaler` on T4; emulation slows T4 badly). Log dtype.

## Long unattended runs

Observed: detached jobs with an idle kernel have been lost after ~30 minutes of silence (cause unproven; no published idle limit). This pattern reduces risk and limits loss; it guarantees nothing.

- **Run detached** (`nohup`, log to file) so drops cannot kill the job.
- **Hold one sliced kernel execution** (1 line/min of machine + job state, re-attaching between slices; log on host).
- **Only kernel use:** `colab exec` runs `chdir` with no timeout, so a second `exec` behind a busy kernel hangs forever; run `colab install` before starting keepalive.
- **Work around the kernel:** `colab ssh -s <name> -- CMD </dev/null` (needs positive balance and ed25519/ecdsa key, not RSA; watch 429) and `colab download`.
- `colab exec --timeout` limits silence between messages (30s default); print more often or pass `--timeout 0`.
- **`colab exec` exits 0 even on remote errors.** Read the job's status file, never the exit code.
- **Pull hashed archives from minute 1** (`vm_pull_loop.sh`, host sha256 check) and **arm `vm_deadline.py`** on the VM as the billing backstop if the host sleeps or dies.
- **Lost session** shows as "pruned", 404, or 401 (unrecoverable). On 401, check `colab sessions` and `colab whoami`: gone session = lost VM (re-create within remaining cap and resume); bad credentials (or any 403) = stop and ask operator.
- Make jobs resumable (append per item, skip finished items).

## Scripts

`scripts/` holds stdlib Python + Bash helpers (`colabrun.py` `acquire`/`hold`/`release`, `vm_keepalive.py`, `vm_pull_loop.sh`, `vm_deadline.py`; 82 offline tests in `tests/test_colabrun.py`), under the same gate. Read `references/scripts.md` (or `colabrun.py <subcmd> --help`) before running them for commands, exit codes, cap arithmetic, lease timing, and smoke-test scope. See `references/examples.md` for policy, job, and wrapper templates.

## Job shape

- Scripts, not notebooks; pinned requirements; verify uploads with `colab ls`.
- No `.git` on VM: pass source commit via env and record it in outputs.
- One monotonic deadline for setup, work, eval, export. Write status file last after every output exists; never rewrite after hashing.
- PyTorch: `multiprocessing_context="spawn"` when `num_workers > 0` (fork after CUDA can deadlock).
- Label smoke/reduced outputs provisional.

## Receipt

Record beside outputs: session name, requested/observed GPU, `colab version`, `colab usage` before/after, units spent, wall time, sha256 of all uploads and downloads, source commit, VM `pip freeze`, and session log. Note GPU runs are not byte-reproducible unless tested.
