#!/usr/bin/env python3
"""Host-side helpers for the colab-run skill. Python 3 standard library only.

  colabrun.py acquire  get one GPU session from an ordered fallback list
  colabrun.py hold     keep a detached job's session alive and fetch its archives
  colabrun.py release  stop a session and confirm it is gone

These spend compute units and are covered by the gate in SKILL.md: run them
only with the operator's go-ahead, a unit cap and a data ruling. Each fails
closed: when the server state cannot be read or is not what was expected, it
stops and says so instead of asking for another machine.

COLAB_BIN names the CLI (default `colab`). `--config FILE` is passed through,
but sessions under another config show as [?] and `acquire` refuses beside them.
"""
import argparse
import hashlib
import json
import math
import os
import queue
import re
import selectors
import shutil
import signal
import subprocess
import sys
import threading
import time

GPUS = ("T4", "L4", "G4", "A100", "H100")
SESSION_LINE = re.compile(r"^\[([^\]]+)\] (\S+) \| Hardware: ")
NO_SESSIONS = "No active sessions found on server."
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
SHA256 = re.compile(r"[0-9a-f]{64}")
HERE = os.path.dirname(os.path.abspath(__file__))


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(text):
    print(text, file=sys.stderr, flush=True)


def flat(text, tail=300):
    return " ".join((text or "").split())[-tail:]


def not_positive(a, *names):
    """The named numeric options that were given and are not finite numbers above zero."""
    return ["--" + n.replace("_", "-") for n in names
            if getattr(a, n) is not None and not (math.isfinite(getattr(a, n)) and getattr(a, n) > 0)]


def not_non_negative(a, *names):
    """The named numeric options that were given and are not finite numbers >= 0."""
    return ["--" + n.replace("_", "-") for n in names
            if getattr(a, n) is not None and not (math.isfinite(getattr(a, n)) and getattr(a, n) >= 0)]


def parent_dir(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def _kill_tree(p):
    """Kill p and its process group. Refuses to signal once p has been reaped."""
    if p.returncode is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except OSError:
        if p.returncode is not None:
            return
        try:
            os.kill(p.pid, signal.SIGKILL)
        except OSError:
            pass


def _leader_exited(p, use_waitid=None):
    """True if p has exited, without reaping p (keeps pgid == p.pid owned until wait())."""
    if p.returncode is not None:
        return True
    if use_waitid is None:
        use_waitid = hasattr(os, "waitid") and hasattr(os, "WNOWAIT")
    if use_waitid:
        try:
            return os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        except ChildProcessError:
            return True
    # macOS Python 3.9 lacks os.waitid; check zombie state via ps without reaping p.
    ps_bin = shutil.which("ps") or "/bin/ps"
    try:
        r = subprocess.run([ps_bin, "-o", "state=", "-p", str(p.pid)],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return False
    state = r.stdout.strip()
    return r.returncode != 0 or not state or state.startswith("Z")


class Colab:
    def __init__(self, config=None, pause=2.0):
        self.pause = pause   # before the one second look when the two readings disagree
        self.base = [os.environ.get("COLAB_BIN", "colab")]
        if config:
            self.base += ["--config", config]
        self._lock = threading.Lock()
        self._active = []   # dicts: p, kill, lock, reaped
        self._closed = False

    def close(self):
        """Stop accepting new commands and terminate any in-flight subprocess trees."""
        with self._lock:
            self._closed = True
            active = list(self._active)
        for entry in active:
            entry["kill"].set()
            with entry["lock"]:
                if not entry["reaped"] and entry["p"].returncode is None:
                    _kill_tree(entry["p"])

    def run(self, args, timeout, env=None):
        """Returns (exit status or None on timeout/close, combined output)."""
        with self._lock:
            if self._closed:
                return None, "stopped"
        p = subprocess.Popen(self.base + args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, start_new_session=True, env=env)
        kill_event = threading.Event()
        reap_lock = threading.Lock()
        entry = {"p": p, "kill": kill_event, "lock": reap_lock, "reaped": False}
        sel = None
        try:
            with self._lock:
                if self._closed:
                    return None, "stopped"
                self._active.append(entry)
            chunks = []
            aborted = False
            eof = False
            deadline = time.monotonic() + timeout
            sel = selectors.DefaultSelector()
            fd = p.stdout.fileno()
            sel.register(fd, selectors.EVENT_READ)
            while True:
                if kill_event.is_set():
                    aborted = True
                    break
                rem = deadline - time.monotonic()
                if rem <= 0:
                    aborted = True
                    break
                if sel.select(min(0.05, rem)):
                    data = os.read(fd, 65536)
                    if not data:
                        eof = True
                        break
                    chunks.append(data)
            if kill_event.is_set():
                aborted = True
            if not aborted:
                while True:
                    # Keep cancellation check, final group kill, and leader reaping in one
                    # reap_lock transition so an in-group descendant with redirected stdio
                    # cannot survive retirement and no PGID is ever signaled after wait().
                    with reap_lock:
                        if kill_event.is_set() or time.monotonic() >= deadline:
                            aborted = True
                            break
                        if _leader_exited(p):
                            if not entry["reaped"] and p.returncode is None:
                                _kill_tree(p)
                                try:
                                    p.wait()
                                finally:
                                    if p.returncode is not None:
                                        entry["reaped"] = True
                            if kill_event.is_set():
                                aborted = True
                            break
                    time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
            if aborted:
                # Re-kill the owned process group while p is still unreaped (no PGID reuse)
                # until stdout hits EOF or a bounded grace window expires.
                grace = time.monotonic() + 2.0
                while True:
                    with reap_lock:
                        if not entry["reaped"] and p.returncode is None:
                            _kill_tree(p)
                    if eof:
                        break
                    rem = grace - time.monotonic()
                    if rem <= 0:
                        break
                    if sel.select(min(0.05, rem)):
                        try:
                            data = os.read(fd, 65536)
                        except OSError:
                            break
                        if not data:
                            eof = True
                            break
                        chunks.append(data)
            out = b"".join(chunks).decode(errors="replace").replace("\r\n", "\n")
            return (None if aborted else p.returncode), out
        finally:
            if sel is not None:
                try:
                    sel.close()
                except OSError:
                    pass
            if p.stdout is not None:
                try:
                    p.stdout.close()
                except OSError:
                    pass
            with self._lock:
                if entry in self._active:
                    self._active.remove(entry)
            with reap_lock:
                if p.returncode is not None:
                    entry["reaped"] = True
                if not entry["reaped"]:
                    _kill_tree(p)
                    try:
                        p.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        _kill_tree(p)
                        p.wait()
                    finally:
                        if p.returncode is not None:
                            entry["reaped"] = True

    def usage(self):
        """{'balance', 'rate', 'assigned'} for the whole account, or None if unreadable."""
        rc, out = self.run(["usage"], 30)
        b = re.search(r"Current balance: ([\d.]+)", out or "")
        r = re.search(r"Usage rate: ([\d.]+)/hr", out or "")
        a = re.search(r"Active assignments: (\d+)", out or "")
        if rc != 0 or not (b and r and a):
            return None
        return {"balance": float(b.group(1)), "rate": float(r.group(1)), "assigned": int(a.group(1))}

    def look(self):
        """(sessions, usage). sessions maps endpoint to name ('?' has no local record) and is None
        when the list is unreadable or disagrees with the usage count. `colab sessions` alone is not
        trusted: with an empty local store CLI 0.8.0 prints "no sessions" even when the call failed."""
        found, use = self._look_once()
        if found is None and use is not None:
            # usage and sessions are two calls; right after an assignment or a stop they can lag each other
            time.sleep(self.pause)
            found, use = self._look_once()
        return found, use

    def _look_once(self):
        use = self.usage()
        rc, out = self.run(["sessions"], 30)
        if rc != 0 or use is None:
            return None, use
        if NO_SESSIONS in out:
            found = {}
        else:
            found = {m.group(2): m.group(1) for m in map(SESSION_LINE.match, out.splitlines()) if m}
            if not found:
                return None, use
        return (found if len(found) == use["assigned"] else None), use


def do_release(colab, session, allow_others, settle=5.0, tries=3):
    """Stop SESSION and confirm. Returns (ok, why, sessions left or None, usage or None)."""
    first, _ = colab.look()
    mine = [e for e, n in (first or {}).items() if n == session]
    left, use, why = None, None, "the session list is unreadable or disagrees with `colab usage`"
    stopped = False   # the first look can be unreadable; the CLI's own word that it stopped one also counts
    for _ in range(tries):
        _, out = colab.run(["stop", "-s", session], 90)
        stopped = stopped or "Session terminated" in (out or "")
        time.sleep(settle)
        left, use = colab.look()
        if left is not None and session not in left.values() and not set(mine) & set(left):
            break
    if left is None:
        return False, why, left, use
    if session in left.values() or set(mine) & set(left):
        return False, "the session is still listed after the stop attempts", left, use
    if not allow_others:
        idle = not left and use["rate"] == 0 and use["assigned"] == 0
        return idle, "" if idle else "other sessions or a non-zero rate remain on the account", left, use
    if not mine and not stopped and "?" in left.values():
        return False, (f"'{session}' had no local record to stop and an unnamed [?] assignment is on the "
                       "account; it may be this session, started under another --config"), left, use
    return True, "", left, use


def acquire(a):
    gpus = [g.upper() for g in a.gpus.replace(",", " ").split()]
    bad = [g for g in gpus if g not in GPUS]
    if not gpus or bad:
        say(f"refused: --gpus must list any of {' '.join(GPUS)}; got {a.gpus!r}")
        return 64
    if a.receipt:
        try:
            parent_dir(a.receipt)
            existed = os.path.exists(a.receipt)
            open(a.receipt, "a").close()
            if not existed:
                os.remove(a.receipt)
        except OSError as exc:
            say(f"refused: cannot write --receipt {a.receipt}: {exc}; nothing was requested")
            return 64
    wrong = not_positive(a, "max_units", "plan_minutes", "max_rate", "rounds", "new_timeout")
    wrong += not_non_negative(a, "wait", "settle")
    if (a.max_units is None) != (a.plan_minutes is None) or wrong:
        say(f"refused: --max-units and --plan-minutes go together, and numbers must be valid "
            f"({wrong}); nothing was requested")
        return 64
    colab = Colab(a.config, min(a.settle, 2.0))
    env = dict(os.environ)
    env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "1")
    env.setdefault("COLAB_CLI_RETRY_BACKOFF", "5")
    attempts = []
    for rnd in range(1, a.rounds + 1):
        for gpu in gpus:
            before, before_use = colab.look()
            if before is None:
                say("refused: `colab sessions` and `colab usage` are unreadable or disagree; "
                    "no (further) machine was requested")
                return 5
            if "?" in before.values():
                say("refused: an unnamed [?] assignment is on the account. Sessions of this machine show by "
                    "name, so it is an orphan, a browser tab, another machine or another --config. Report it; "
                    "--allow-others does not cover it.")
                return 3
            if a.session in before.values() or (not a.allow_others and (before or before_use["rate"] > 0)):
                say(f"refused: already on the account: {sorted(before.values())} at {before_use['rate']}/hr. "
                    "Pass --allow-others only if the operator authorized concurrent sessions.")
                return 3
            started = time.time()
            rc, out = colab.run(["new", "-s", a.session, "--gpu", gpu], a.new_timeout, env)
            if rc is None:
                time.sleep(a.settle)
            now, use = colab.look()
            if rc == 0:
                try:
                    return assigned(a, colab, gpu, gpus, rnd, attempts, started, before, before_use, now, use)
                except Exception as exc:  # a session is up: never let this look like "nothing assigned"
                    say(f"{gpu} was ASSIGNED as '{a.session}' and then this script failed: {exc!r}. "
                        "The session is billed; release it or check by hand.")
                    return 4
            capacity = rc is not None and "Service Unavailable" in " ".join(out.split())
            result = "no capacity" if capacity else ("timed out" if rc is None else "failed")
            attempts.append({"round": rnd, "gpu": gpu, "result": result, "at": stamp()})
            say(f"round {rnd} {gpu}: {result}: {flat(out)}")
            # `colab new` assigns before it records, so a failed or cut-off attempt can leave a billed orphan.
            fresh = None if now is None else set(now) - set(before)
            if rc is None or now is None or fresh or a.session in now.values():
                say(f"server state is unclear after the {result} attempt (new assignments: "
                    f"{'unreadable' if fresh is None else sorted(fresh)}); a machine MAY be assigned. "
                    "Not asking again. Check `colab sessions` and `colab usage` by hand.")
                return 4
            if not capacity:
                say("not a capacity answer; stopping. Only 'Service Unavailable' (503) is retried.")
                return 2
        if rnd < a.rounds:
            time.sleep(a.wait)
    say(f"no capacity on any of {gpus} after {a.rounds} round(s)")
    return 7


def assigned(a, colab, gpu, gpus, rnd, attempts, started, before, before_use, now, use):
    attempts.append({"round": rnd, "gpu": gpu, "result": "assigned", "at": stamp()})
    ours = [e for e, n in (now or {}).items() if n == a.session]
    if len(ours) != 1:
        say(f"`colab new` reported success but '{a.session}' is not listed once "
            f"({'unreadable' if now is None else sorted(now.values())}); check by hand")
        return 4
    # The rate of this machine is the account's rise, which is only known if nothing else changed.
    steady = set(now) - set(ours) == set(before)
    def unpriced():
        # A machine is assigned. No rate, or no rise beside the same siblings, is a reading that has not
        # caught up; it is not a price, and a sibling's rate must not stand in for it.
        return use["rate"] <= 0 or (steady and use["rate"] - before_use["rate"] <= 0)

    for _ in range(3):
        if not unpriced():
            break
        time.sleep(a.settle)
        use = colab.usage() or use
    free = unpriced()
    delta = round(use["rate"] - before_use["rate"], 2) if steady and not free else None
    if free and a.max_rate is None and a.max_units is None:
        say(f"{gpu} is assigned but `colab usage` shows no rate for it; the receipt has no usable rate")
    # The cap is account wide, as `hold` counts it: the plan is priced at the whole account's rate.
    planned = None if a.plan_minutes is None else round(use["rate"] * a.plan_minutes / 60, 2)
    over_rate = a.max_rate is not None and (delta is None or delta > a.max_rate)
    over_cap = a.max_units is not None and (planned > a.max_units or free)
    if over_rate or over_cap:
        ok, why, left, _ = do_release(colab, a.session, a.allow_others, a.settle)
        say(f"{gpu} assigned at {delta} units/hr; account at {use['rate']}/hr is {planned} units for "
            f"--plan-minutes {a.plan_minutes}: over --max-rate {a.max_rate} or --max-units {a.max_units}, or the "
            f"rate is not measurable because other sessions changed. Release confirmed={ok} {why}")
        return (6 if delta is not None or (over_cap and not free) else 5) if ok else 4
    receipt = {"session": a.session, "endpoint": ours[0], "gpu": gpu, "requested": gpus, "attempts": attempts,
               "plan_minutes": a.plan_minutes, "max_units": a.max_units, "planned_units": planned,
               "spend_counts_from_epoch": int(started), "usage_before": before_use,
               "usage_after_assign": use, "rate_delta": delta}
    text = json.dumps(receipt, indent=2)
    print(text, flush=True)
    if a.receipt:
        try:
            with open(a.receipt, "w") as f:
                f.write(text + "\n")
        except OSError as exc:
            say(f"ASSIGNED, but the receipt could not be written to {a.receipt} ({exc}); it is on stdout")
    return 0


def release(a):
    wrong = not_non_negative(a, "settle")
    if wrong:
        say(f"refused: {wrong} must be finite and >= 0")
        return 64
    colab = Colab(a.config, min(a.settle, 2.0))
    ok, why, left, use = do_release(colab, a.session, a.allow_others, a.settle)
    if a.log:
        try:
            parent_dir(a.log)
            rc, out = colab.run(["log", "-s", a.session, "-o", a.log], 120)
            say(f"session log export to {a.log}: {'ok' if rc == 0 else 'FAILED ' + flat(out, 200)}")
        except OSError as exc:
            say(f"session log export to {a.log}: FAILED {exc}")
    print(json.dumps({"session": a.session, "released": ok, "why_not": why,
                      "sessions_left": None if left is None else sorted(left.values()), "usage": use, "at": stamp()}))
    if not ok:
        say(f"NOT confirmed released: {why}. Check `colab sessions` and `colab usage` by hand before leaving.")
    return 0 if ok else 1


def hold(a):
    colab = Colab(a.config)
    bg_colab = Colab(a.config)
    budget = None
    wrong = not_positive(a, "max_units", "usage_every", "max_minutes", "lease_every",
                         "interval", "silence", "slice_lines", "idle_limit", "lost_limit",
                         "drop_limit", "fetch_tries")
    wrong += not_non_negative(a, "reattach", "final_wait", "fetch_backoff")
    if wrong:
        say(f"refused: invalid numeric options {wrong}")
        return 64
    if a.interval >= a.silence:
        say(f"refused: --interval ({a.interval}) must be less than --silence ({a.silence})")
        return 64
    if a.max_units is not None:
        # Spend is the larger of two readings, both account wide: the balance drop since the receipt, and
        # the usage rate summed over time since the receipt (the balance may be slow to move).
        try:
            with open(a.receipt or "") as f:
                r = json.load(f)
            budget = {"before": float(r["usage_before"]["balance"]), "t": float(r["spend_counts_from_epoch"]),
                      "rate": float(r["usage_after_assign"]["rate"]), "ledger": 0.0, "next": 0.0, "blind": 0}
            if not all(math.isfinite(budget[k]) for k in ("before", "t", "rate")):
                raise ValueError("a number in the receipt is not finite")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            say(f"refused: --max-units needs --receipt with the JSON `acquire` wrote ({exc!r})")
            return 64
    os.makedirs(a.pull_dir, exist_ok=True)
    parent_dir(a.log)
    seen, state, lock = set(), {"final": None}, threading.Lock()
    stop = threading.Event()
    deadline = time.time() + a.max_minutes * 60 if a.max_minutes else None

    def note(text):
        with lock, open(a.log, "a") as f:
            f.write(text + "\n")

    def over_budget():
        now, use = time.time(), colab.usage()
        rate, drop = budget["rate"], None   # unreadable: the ledger goes on at the last rate seen
        if use is not None:
            drop = round(budget["before"] - use["balance"], 2)
            if use["rate"] > 0 or use["assigned"] == 0:   # a zero rate with machines assigned is not believed
                rate = use["rate"]
        # the rate may have risen at any time since the last reading: count the interval at the higher one
        budget["ledger"] += max(budget["rate"], rate) * max(0.0, now - budget["t"]) / 3600
        budget["t"], budget["next"], budget["rate"] = now, now + a.usage_every, rate
        # No rate was ever known (a receipt written at zero) and the account is not shown empty: the spend
        # cannot be estimated, which is not the same as no spend. Three such readings end the hold.
        empty = use is not None and use["assigned"] == 0
        budget["blind"] = 0 if rate > 0 or empty else budget["blind"] + 1
        if budget["blind"] >= 3:
            note(f"SPEND {stamp()} UNKNOWN: no usable rate in {budget['blind']} readings; treated as the cap")
            return True
        spent = max(budget["ledger"], drop or 0.0)
        margin = budget["rate"] * (a.usage_every + 60) / 3600   # what the next interval and the stop will cost
        note(f"SPEND {stamp()} by_rate={budget['ledger']:.2f} balance_drop={drop} rate={budget['rate']}/hr "
             f"cap={a.max_units}")
        return spent + margin >= a.max_units

    fg = None
    fg_sel = None

    def stop_fg():
        nonlocal fg, fg_sel
        p, sel = fg, fg_sel
        fg = fg_sel = None
        if sel is not None:
            try:
                sel.close()
            except OSError:
                pass
        if p is not None:
            if p.returncode is None:
                _kill_tree(p)
                try:
                    p.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    _kill_tree(p)
                    p.wait()
            if p.stdout is not None:
                try:
                    p.stdout.close()
                except OSError:
                    pass

    def at_limit(p, code, what):
        stop.set()
        bg_colab.close()
        if p is not None and p is fg:
            stop_fg()
        elif p is not None:
            if p.returncode is None:
                _kill_tree(p)
                p.wait()
        note(f"{what} {stamp()}")
        if a.release_at_limit:
            ok, why, _, _ = do_release(colab, a.session, True)
            say(f"hold: {what} reached; --release-at-limit: session released={ok} {why}. Run `release` to confirm.")
        else:
            say(f"hold: {what} reached; the job and the session are untouched and still billed")
        return code

    def limit(p=None):
        """An exit status if --max-minutes or --max-units is reached, else None. Asked wherever hold waits."""
        if deadline and time.time() > deadline:
            return at_limit(p, 5, "--max-minutes")
        if budget and time.time() >= budget["next"]:
            if over_budget():
                return at_limit(p, 7, "--max-units")
            if deadline and time.time() > deadline:
                return at_limit(p, 5, "--max-minutes")
        return None

    def reap(p):
        """The output ended; that does not prove the client did. Wait for it with the limits still asked."""
        until = time.time() + 30
        while not _leader_exited(p):
            code = limit(p)
            if code is not None:
                return code
            if time.time() > until:
                _kill_tree(p)
            time.sleep(0.1)
        if p.returncode is None:
            _kill_tree(p)
            p.wait()
        return None

    def fetch(custody):
        # custody: PULL <time> <file> <sha256> bytes=<n> [final]. It comes from the VM: trust nothing in it.
        parts = custody.split()
        if len(parts) < 5 or parts[0] != "PULL" or parts[2] in seen:
            return
        name, sha, final = parts[2], parts[3], parts[-1] == "final"
        if not SAFE_NAME.fullmatch(name) or ".." in name or not SHA256.fullmatch(sha):
            note(f"FETCH REFUSED {stamp()} bad archive name or digest: {custody[:200]!r}")
            return
        if not final and not jobs.empty():
            return   # newer custody lines are waiting: an interim archive must not hold up the final one
        local = os.path.join(a.pull_dir, name)
        part = local + ".part"
        tries = a.fetch_tries if final else 1   # an interim archive is asked for again by the next line
        for n in range(1, tries + 1):
            if stop.is_set():
                return
            left = 600.0 if deadline is None else min(600.0, deadline - time.time())
            if left <= 0:
                note(f"FETCH {stamp()} {name} not tried: --max-minutes reached")
                return
            rc, _ = bg_colab.run(["download", "-s", a.session, f"{a.remote_pull_dir}/{name}", part], left)
            if stop.is_set():
                if os.path.exists(part):
                    os.remove(part)
                return
            got = None
            if rc == 0 and os.path.isfile(part):
                digest = hashlib.sha256()
                with open(part, "rb") as f:
                    for block in iter(lambda: f.read(1 << 20), b""):
                        digest.update(block)
                got = digest.hexdigest()
            note(f"FETCH {stamp()} {name} vm_sha256={sha} local_sha256={got} match={got == sha} try={n}/{tries}")
            if got == sha:
                os.replace(part, local)
                seen.add(name)
                if final:
                    state["final"] = name
                return
            if os.path.exists(part):
                os.remove(part)
            if n < tries and stop.wait(a.fetch_backoff * n):
                return

    # Downloads run beside the keepalive, so a slow one cannot delay the next attach.
    pending, jobs = set(), queue.Queue()

    def fetch_loop():
        while not stop.is_set():
            custody = jobs.get()
            if custody is None:
                break
            try:
                fetch(custody)
            except Exception as exc:
                note(f"FETCH ERROR {stamp()} {exc!r}")
            with lock:
                pending.discard(custody)

    def ask(custody):
        with lock:
            if not custody or custody in pending:
                return
            pending.add(custody)
        jobs.put(custody)

    def drain():
        """Wait for the downloads asked for. Returns an exit status if a limit is reached first."""
        while True:
            code = limit()
            if code is not None:
                return code
            with lock:
                done_pending = not pending
            if done_pending:
                if deadline and time.time() > deadline:
                    return at_limit(None, 5, "--max-minutes")
                return None
            time.sleep(0.1)

    bg_threads = []
    t_fetch = threading.Thread(target=fetch_loop, daemon=True)
    t_fetch.start()
    bg_threads.append(t_fetch)

    def lease_loop():
        # The host's own sign of life on the VM, around the kernel, for as long as hold runs: while attached,
        # between attaches and while downloading. What the VM prints by itself proves nothing about the host.
        fails = 0
        while not stop.is_set():
            try:
                rc, out = bg_colab.run(["ssh", "-s", a.session, "--", "touch", a.lease], 60)
            except Exception as exc:   # the process could not even be started: a failure like any other
                rc, out = 1, repr(exc)
            if stop.is_set():
                break
            fails = 0 if rc == 0 else fails + 1
            note(f"LEASE {stamp()} " + ("renewed" if rc == 0 else f"FAILED {fails} in a row: {flat(out, 160)}"))
            if fails == 3:
                say(f"hold: the lease {a.lease} could not be renewed 3 times in a row ({flat(out, 160)}). If "
                    "vm_deadline.py is armed it ends the VM once its host-gone time has passed without a renewal.")
            if stop.wait(a.lease_every):
                break

    if a.lease:
        t_lease = threading.Thread(target=lease_loop, daemon=True)
        t_lease.start()
        bg_threads.append(t_lease)

    cmd = colab.base + ["exec", "-s", a.session, "--timeout", str(a.silence)]
    for key, value in (("CR_JOB_PATTERN", a.job_pattern), ("CR_STATUS_FILE", a.status_file),
                       ("CR_PROGRESS_LOG", a.progress_log), ("CR_PULL_LOG", a.pull_log),
                       ("CR_SLICE_LINES", str(a.slice_lines)), ("CR_INTERVAL", str(a.interval)),
                       ("CR_FINAL_WAIT", str(a.final_wait))):
        cmd += ["--env", f"{key}={value}"]
    cmd += ["-f", a.vm_script]
    lost = drops = idle = 0
    try:
        while True:
            note(f"ATTACH {stamp()}")
            fg = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, start_new_session=True)
            fg_sel = selectors.DefaultSelector()
            fg_fd = fg.stdout.fileno()
            fg_sel.register(fg_fd, selectors.EVENT_READ)
            buf, pending_lines, fg_eof = b"", [], False
            count, gone, done, other, pause, heard = 0, False, None, "", a.reattach, time.time()
            while True:
                code = limit(fg)
                if code is not None:
                    return code
                if not pending_lines:
                    if fg_eof:
                        break
                    if time.time() - heard >= a.silence + 30:
                        _kill_tree(fg)
                        note(f"DROP {stamp()} no line for {a.silence + 30:g} s; exec killed")
                        # Killing the client does not stop the slice in the kernel, and an exec behind a busy
                        # kernel hangs. Let the slice run out before attaching again.
                        pause = max(a.reattach, a.slice_lines * a.interval)
                        break
                    wait_s = min(0.5, max(0.05, a.silence + 30 - (time.time() - heard)))
                    if fg_sel.select(wait_s):
                        data = os.read(fg_fd, 65536)
                        if not data:
                            fg_eof = True
                            if buf:
                                pending_lines.append(buf.decode(errors="replace").rstrip("\r"))
                                buf = b""
                            else:
                                break
                        else:
                            buf += data
                            while b"\n" in buf:
                                raw, buf = buf.split(b"\n", 1)
                                pending_lines.append(raw.decode(errors="replace").rstrip("\r"))
                            if not pending_lines:
                                continue
                    else:
                        continue
                heard = time.time()
                line = pending_lines.pop(0)
                if not line.startswith("KEEPALIVE"):
                    other = (other + " " + line.strip())[-300:]
                    if "appears to be lost" in line or ("Session" in line and "not found" in line):
                        gone = True
                    continue
                count += 1
                note(line)
                custody = line.rsplit("| custody:", 1)[-1].strip() if "| custody:" in line else ""
                ask(custody)
                if line.startswith("KEEPALIVE-DONE"):
                    done = custody
                elif line.startswith("KEEPALIVE "):
                    job = re.search(r" job=(\d+) ", line)
                    idle = idle + 1 if job and job.group(1) == "0" else 0
                    if idle >= a.idle_limit:
                        stop_fg()
                        code = drain()
                        if code is not None:
                            return code
                        say(f"hold: no process matching {a.job_pattern!r} for {idle} checks and no status file; "
                            "the job died or never started. The session is still up and billed.")
                        return 4
            code = reap(fg)
            if code is not None:
                return code
            stop_fg()
            if done is not None:
                code = drain()
                if code is not None:
                    return code
                if deadline and time.time() > deadline:
                    return at_limit(None, 5, "--max-minutes")
                if a.pull_log and state["final"] is None:
                    say("hold: the job finished but no final archive arrived intact (last custody line: "
                        f"{done[:120]!r}). Is the pull loop running? Download the outputs by hand before releasing.")
                    return 6
                say("hold: the job wrote its status file" + (f"; final archive {state['final']}" if a.pull_log else "")
                    + ". Release the session now.")
                return 0
            if gone:
                lost += 1
                note(f"SESSION LOST {stamp()} {other!r}")
                if lost >= a.lost_limit:
                    say("hold: the session is gone. Run `colab sessions` and `colab whoami`: if the credentials are "
                        "bad, stop and ask the operator; if the VM is lost, re-create within the cap and resume.")
                    return 2
            elif count == 0:
                drops += 1
                note(f"DROP {stamp()} slice gave no keepalive line; {other!r}")
                if drops >= a.drop_limit:
                    say(f"hold: {drops} slices in a row gave no keepalive line; last output: {other!r}. "
                        "The session may still be up and billed.")
                    return 3
            else:
                lost = drops = 0
            wake = time.time() + pause
            while True:   # the limits are asked during the pause too, before another exec is started
                code = limit()
                if code is not None:
                    return code
                if time.time() >= wake:
                    break
                time.sleep(min(0.5, max(0.0, wake - time.time())))
    finally:
        stop.set()
        bg_colab.close()
        stop_fg()
        jobs.put(None)
        for t in bg_threads:
            t.join(timeout=5.0)
            if t.is_alive():
                note(f"CLEANUP {stamp()} background worker did not exit within 5s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="passed to colab --config; other configs' sessions then show as [?]")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("acquire", help="exit 0 assigned (receipt on stdout); 4 UNCLEAR, a machine may be "
                       "assigned, check by hand; nothing assigned by this call for: 2 non-capacity failure, "
                       "3 sessions present, 5 state unreadable, 6 over --max-rate or --max-units and released, "
                       "7 no capacity, 64 bad arguments")
    s.add_argument("--session", required=True)
    s.add_argument("--gpus", required=True, help="ordered fallback list from the plan, e.g. 'H100 G4'")
    s.add_argument("--rounds", type=int, default=1)
    s.add_argument("--wait", type=float, default=600, help="seconds between rounds")
    s.add_argument("--new-timeout", type=float, default=240)
    s.add_argument("--max-rate", type=float, help="release if the assigned rate is above this (units/hr)")
    s.add_argument("--max-units", type=float, help="the unit cap; with --plan-minutes, release if the plan "
                   "does not fit it at the assigned rate")
    s.add_argument("--plan-minutes", type=float, help="planned wall time of the whole run")
    s.add_argument("--allow-others", action="store_true", help="operator authorized concurrent sessions; they "
                   "must show by name (same CLI state), never as [?]")
    s.add_argument("--receipt", help="also write the JSON receipt here")
    s.add_argument("--settle", type=float, default=5.0, help="seconds to wait before re-reading the server")
    s.set_defaults(fn=acquire)

    s = sub.add_parser("release", help="exit 0 confirmed gone (and account idle unless --allow-others); 1 not")
    s.add_argument("--session", required=True)
    s.add_argument("--allow-others", action="store_true")
    s.add_argument("--log", help="export the session history here after the stop (.jsonl, .md, .ipynb)")
    s.add_argument("--settle", type=float, default=5.0, help="seconds to wait before re-reading the server")
    s.set_defaults(fn=release)

    s = sub.add_parser("hold", help="exit 0 job done and final archive fetched; 2 session lost; 3 no keepalive "
                       "output; 4 job not running; 5 --max-minutes; 6 done but no intact final archive; 7 --max-units. "
                       "It stops the session only at 5 or 7 with --release-at-limit: on every other exit "
                       "but 2 the session may still be billed")
    s.add_argument("--session", required=True)
    s.add_argument("--job-pattern", required=True, help="text found in the job's command line on the VM")
    s.add_argument("--status-file", required=True, help="VM path the job writes last, when it is done")
    s.add_argument("--log", required=True, help="local file for keepalive and fetch lines")
    s.add_argument("--pull-dir", required=True, help="local folder for fetched archives")
    s.add_argument("--progress-log", default="", help="VM path of the job's log; its last line is shown")
    s.add_argument("--pull-log", default="/content/pull.log", help="'' if no pull loop runs (no archives)")
    s.add_argument("--remote-pull-dir", default="/content/pulls")
    s.add_argument("--lease", default="/content/.colab-run-lease", help="VM file this host touches over ssh "
                   "for as long as hold runs; vm_deadline.py ends the VM when it stops changing. '' for none")
    s.add_argument("--lease-every", type=float, default=120, help="seconds between lease renewals")
    s.add_argument("--vm-script", default=os.path.join(HERE, "vm_keepalive.py"))
    s.add_argument("--max-minutes", type=float)
    s.add_argument("--max-units", type=float, help="the unit cap, counted account wide from --receipt")
    s.add_argument("--receipt", help="the JSON `acquire` wrote; needed by --max-units")
    s.add_argument("--release-at-limit", action="store_true", help="stop the session when --max-minutes or "
                   "--max-units is reached (outputs not yet fetched are lost)")
    s.add_argument("--usage-every", type=float, default=120, help="seconds between `colab usage` readings")
    s.add_argument("--fetch-tries", type=int, default=3, help="download attempts for the final archive")
    s.add_argument("--fetch-backoff", type=float, default=10, help=argparse.SUPPRESS)
    s.add_argument("--slice-lines", type=int, default=9)
    s.add_argument("--interval", type=float, default=60, help="seconds between keepalive lines")
    s.add_argument("--silence", type=float, default=150, help="colab exec --timeout")
    s.add_argument("--final-wait", type=float, default=600, help="seconds to wait for the final archive")
    s.add_argument("--idle-limit", type=int, default=3)
    s.add_argument("--lost-limit", type=int, default=3)
    s.add_argument("--drop-limit", type=int, default=5)
    s.add_argument("--reattach", type=float, default=2.0, help=argparse.SUPPRESS)
    s.set_defaults(fn=hold)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
