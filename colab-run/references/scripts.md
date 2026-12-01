# Helper scripts reference

`scripts/` implements the acquire, keepalive/custody hold, VM deadline, and release loops in Python 3 standard library and Bash so they are not rewritten per project. They fall under the same gate in `SKILL.md` as the `colab` commands they wrap.

## Verification status

Tested offline against a stand-in CLI (`python3 tests/test_colabrun.py`, 82 tests, no spend). Run twice on real Colab on 2026-11-30: smoke jobs of 4 and 2.5 minutes on a T4 (acquire, detached launch over ssh, hold with every archive fetched, release; 0.07 and 0.15 units for the whole account, the second beside another agent's sessions with `--allow-others`). No long run, no GPU fallback, no lost session, and no cap stop has been seen on the real service yet.

`vm_deadline.py` was seen on a real VM once (T4, 2026-11-30, second smoke run): started over ssh, it found `TBE_RUNTIME_ADDR` from the other processes (the ssh shell does not carry it) and armed; `hold` renewed the lease six times beside the held kernel and it stayed quiet; with a 2-minute host-gone time it ended the VM about two minutes after the last renewal, and `colab sessions` showed the session pruned. The hard deadline uses the same request and has not fired on a real VM. Not seen on a real VM: the default 30-minute lease timeout, a real host loss, or a long run.

## Standard invocation sequence

`<skill>` is this skill folder. Check `python3 <skill>/scripts/colabrun.py <subcmd> --help` for all flags.

```bash
S=<task>-auto-<yyyymmdd-hhmm>; R() { python3 <skill>/scripts/colabrun.py "$@"; }

# 1. Acquire one session from the plan's ordered list. Retries only on 503,
#    refuses beside another session, stops if a failed attempt may have left an orphan.
#    --max-units is the operator's cap; the plan must fit it at the assigned rate.
R acquire --session $S --gpus "H100 G4" --rounds 6 --wait 600 --max-rate 25 \
  --max-units <cap> --plan-minutes 600 --receipt out/acquire.json

# 2. Create folders, upload named files, install packages, then launch detached
#    services and the job. The braces make a failed cd show up.
colab ssh -s $S -- mkdir -p /content/job/out </dev/null
colab upload -s $S <skill>/scripts/vm_pull_loop.sh /content/job/vm_pull_loop.sh
colab upload -s $S <skill>/scripts/vm_deadline.py /content/job/vm_deadline.py

#    The VM ends its own billing at the deadline or when the host has been gone
#    30 minutes. Set the deadline later than --max-minutes below.
colab ssh -s $S -- 'cd /content/job && { CR_DEADLINE_MINUTES=630 \
  nohup python3 vm_deadline.py > deadline.err 2>&1 < /dev/null & }' </dev/null
colab ssh -s $S -- 'cd /content/job && { CR_OUT=/content/job/out CR_STATUS_FILE=/content/job/out/status.json \
  CR_PULL_EXTRA=/content/job/run.log nohup bash vm_pull_loop.sh > pull_loop.err 2>&1 < /dev/null & }' </dev/null
colab ssh -s $S -- 'cd /content/job && { nohup python3 run.py --out out > run.log 2>&1 < /dev/null & }' </dev/null
colab ssh -s $S -- 'pgrep -af "[v]m_pull_loop|[v]m_deadline|[r]un.py"' </dev/null   # all three must be listed
colab ssh -s $S -- 'cat /content/deadline.log' </dev/null                           # must say ARMED, not REFUSED

# 3. Hold the kernel, renew the host lease, enforce caps, and fetch verified archives.
R hold --session $S --job-pattern "run.py --out out" --status-file /content/job/out/status.json \
  --progress-log /content/job/run.log --log out/hold.log --pull-dir out/pulls --max-minutes 600 \
  --max-units <cap> --receipt out/acquire.json --release-at-limit

# 4. Always release after acquire succeeded, whatever step 3 returned.
R release --session $S --log out/session_log.jsonl
```

## Exit codes

### `colabrun.py acquire`

| Code | Meaning | Machine assigned? |
| --- | --- | --- |
| `0` | Assigned; prints JSON receipt (GPU, endpoint, attempts, rate, spend start epoch) on stdout | Yes |
| `2` | Non-capacity failure (only 503 is retried) | No |
| `3` | Active sessions already present (or unnamed `[?]` present even with `--allow-others`) | No |
| `4` | Unclear state (including any `colab new` timeout): check `colab sessions` and `colab usage` by hand | Maybe |
| `5` | Account state unreadable, or machine shows no rate while a rate/unit limit was requested (released) | No |
| `6` | Released because rate exceeded `--max-rate` or `--plan-minutes` at account rate exceeded `--max-units` | No |
| `7` | No capacity across all GPUs and rounds | No |
| `64` | Bad arguments or unwritable `--receipt` path | No |

### `colabrun.py hold`

Stops the session only on `5` or `7` and only when `--release-at-limit` is passed; on every other exit except `2`, the VM is still billed when `hold` returns. Decide, then run `release`. Pass `--pull-log ''` only when intentionally running without a pull loop.

| Code | Meaning |
| --- | --- |
| `0` | Job wrote its status file and the final archive arrived with matching SHA-256 (up to 3 tries) |
| `2` | Session lost |
| `3` | No keepalive output across consecutive slices |
| `4` | Job process not running and no status file |
| `5` | `--max-minutes` reached |
| `6` | Job finished but no intact final archive arrived (including when the pull loop never ran) |
| `7` | `--max-units` reached (or no usable rate in 3 readings) |
| `64` | Bad arguments or missing/invalid `--receipt` for `--max-units` |

### `colabrun.py release`

| Code | Meaning |
| --- | --- |
| `0` | Session confirmed gone; without `--allow-others`, account shows no sessions and `0.00/hr` |
| `1` | Not confirmed gone (including when the session had no local record and a `[?]` remains) |
| `64` | Bad arguments |

## Cap check arithmetic (`hold --max-units`)

Every `--usage-every` seconds (default 120), including while waiting to reattach or draining downloads, `hold` reads `colab usage` and estimates spend as the larger of:
1. The account balance drop since `acquire`'s receipt.
2. The account usage rate integrated over time since `spend_counts_from_epoch` (counting each interval at the higher of the start and end rate).

Both measures are account-wide, so concurrent siblings count against the same cap. `hold` stops one interval early by adding a safety margin of `rate * (usage_every + 60) / 3600`, and also stops if no usable rate can be read for three consecutive readings. Because this is an estimate from two-minute polling rather than a real-time meter, leave headroom under the real cap. For tight smoke-run caps (where `rate * 180 / 3600` can exceed a small cap on the first reading), leave headroom above that margin or pass a smaller `--usage-every`. On the observed smoke run, balance first moved about four minutes in, so early on the integrated rate is what governs.

## Host-gone lease and `vm_deadline.py`

Host-side checks stop working if the laptop sleeps, loses network, or the agent dies. `vm_deadline.py` runs detached on the VM as the billing backstop and sends the same direct `POST http://$TBE_RUNTIME_ADDR/unassign` request that `google.colab.runtime.unassign()` makes when either limit fires:
- **Hard deadline:** `CR_DEADLINE_MINUTES` from `vm_deadline.py`'s own monotonic start time.
- **Host-gone timeout:** `CR_HOST_GONE_MINUTES` (default 30; `0` disables) since the last renewal of the lease file (`CR_LEASE`, default `/content/.colab-run-lease`).

`hold` renews the lease file over SSH every `--lease-every` seconds (default 120) for as long as it runs, downloads included; kernel output alone does not renew the lease. Before the first renewal, the timeout runs from `vm_deadline.py`'s start, so start `hold` within `CR_HOST_GONE_MINUTES` of arming, and finish fetching and `release` within it after `hold` exits. Everything on the VM is lost when it fires; only archives already fetched survive, and a laptop that sleeps longer than `CR_HOST_GONE_MINUTES` loses the run. `LEASE ... FAILED` lines in `hold.log` mean renewals are not landing.

A `pgrep` hit does not prove `vm_deadline.py` is armed: `/content/deadline.log` must say `ARMED` (not `REFUSED`). `vm_deadline.py` holds a non-blocking `flock` lock on `CR_DEADLINE_LOCK` (default `<CR_DEADLINE_LOG>.lock`) and refuses a second concurrent instance.

## Concurrent sessions (`--allow-others`)

Pass `--allow-others` only when the operator authorized concurrent sessions. It covers sessions that show by name in the shared CLI state; `acquire` still refuses beside any `[?]`. If sibling sessions start or stop during `acquire`, the new machine's individual rate delta cannot be measured, so `--max-rate` releases (exit `5`) instead of guessing.

## Custody archive loop (`vm_pull_loop.sh`)

The job must write its status file **last**, only after every output is flushed. `vm_pull_loop.sh` tars and gzips `CR_OUT` (plus optional `CR_PULL_EXTRA`) every `CR_PULL_INTERVAL` seconds (default 900), verifies `gzip -t`, logs SHA-256 to `CR_PULL_LOG`, and writes one `final` archive when `CR_STATUS_FILE` appears.

Each archive is a full snapshot of `CR_OUT` (keeping the newest `CR_PULL_KEEP`, default 3), so do not place multi-GB static checkpoints inside `CR_OUT` unless VM disk space and download time are sized for full snapshots. If reusing a VM for a second job, clear `CR_PULL_LOG` and `CR_STATUS_FILE` first.
