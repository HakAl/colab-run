#!/usr/bin/env python3
"""A stand-in for the `colab` CLI, for tests of scripts/colabrun.py. Spends
nothing and calls nothing. State lives under $FAKE_DIR:
  sessions.json  the "server": a list of names or [name, endpoint] pairs
                 ("?" is an assignment with no local record)
  new_plan       one outcome per line, consumed by each `new`:
                 ok, 503, 503w (wrapped as Rich wraps it), 400, hang (nothing assigned),
                 hang_assign (assigned, then the client hangs), orphan (assigned, then 503),
                 orphan_swap (the first sibling ends, an orphan appears, then 503),
                 ok_sibling_gone (assigned while a sibling ends)
  stop_plan      one outcome per line, consumed by each `stop`: ok, fail
  download_plan  one outcome per line, consumed by each `download`: ok, fail, slow (4 s)
  ssh_fail       if present: `ssh` fails
  balance        the balance `usage` reports (default 1000.00)
  rate_zero      if present: `usage` reports a rate of 0.00 whatever is assigned
  rate_sessions  a number: `usage` prices that many sessions whatever is assigned
  exec_plan      one outcome per line, consumed by each `exec`: run, lost, silent,
                 eof_alive (closes its output and stays alive for 20 s)
  lag            a number: that many `usage` calls still report one assignment fewer
  auth_bad       if present: `usage` fails, and `sessions` says "none" with status 0,
                 as CLI 0.8.0 does when its local store is empty and the call fails
  calls.txt      every call
Texts follow google-colab-cli 0.8.0 as read in its source and in real logs.
`exec` runs the given file locally with the --env values and, like the real
one, exits 0 whatever the code did; `download` copies a local path.
FAKE_RATE is units an hour for each session."""
import json, os, pathlib, shlex, shutil, subprocess, sys, time

D = pathlib.Path(os.environ["FAKE_DIR"])
args = sys.argv[1:]
if args[:1] == ["--config"]:
    args = args[2:]
cmd, rest = args[0], args[1:]
with open(D / "calls.txt", "a") as f:
    f.write(" ".join(args) + "\n")


def load():
    p = D / "sessions.json"
    rows = json.loads(p.read_text()) if p.exists() else []
    return [r if isinstance(r, list) else [r, f"gpu-pre-{i}"] for i, r in enumerate(rows)]


def save(rows):
    (D / "sessions.json").write_text(json.dumps(rows))


def endpoint():
    p = D / "counter"
    n = int(p.read_text()) + 1 if p.exists() else 1
    p.write_text(str(n))
    return f"gpu-new-{n}"


def plan(name, default):
    p = D / name
    rows = p.read_text().split() if p.exists() else []
    if not rows:
        return default
    p.write_text("\n".join(rows[1:]))
    return rows[0]


def opt(flag, default=None):
    return rest[rest.index(flag) + 1] if flag in rest else default


rows = load()
names = [r[0] for r in rows]
auth_bad = (D / "auth_bad").exists()
if cmd == "sessions":
    if not rows or auth_bad:
        print("[colab] No active sessions found on server.")
    else:
        for name, ep in rows:
            print(f"[{name}] {ep} | Hardware: T4 | Shape: Standard | Variant: GPU")
elif cmd == "usage":
    if auth_bad:
        print("[colab] Warning: failed to fetch compute-unit info: 401", file=sys.stderr)
        sys.exit(1)
    uhow = plan("usage_plan", "ok")
    if uhow.startswith("sleep:"):
        time.sleep(float(uhow.split(":", 1)[1]))
    lag, n = D / "lag", len(rows)
    if lag.exists() and int(lag.read_text() or 0) > 0 and n:
        lag.write_text(str(int(lag.read_text()) - 1))
        n -= 1
    priced = int((D / "rate_sessions").read_text()) if (D / "rate_sessions").exists() else n
    rate = 0.0 if (D / "rate_zero").exists() else float(os.environ.get("FAKE_RATE", "10.05")) * priced
    bal = float((D / "balance").read_text()) if (D / "balance").exists() else 1000.0
    print(f"Current balance: {bal:.2f} compute units\nUsage rate: {rate:.2f}/hr\nActive assignments: {n}")
elif cmd == "new":
    s, gpu, how = opt("-s"), opt("--gpu"), plan("new_plan", "ok")
    print(f"[colab] Creating session '{s}'...")
    if how == "hang_assign":
        save(rows + [["?", endpoint()]])
    if how in ("hang", "hang_assign"):
        time.sleep(30)
        sys.exit(1)
    if how == "orphan":
        save(rows + [["?", endpoint()]])
    if how == "orphan_swap":
        save(rows[1:] + [["?", endpoint()]])
    if how in ("503", "503w", "orphan", "orphan_swap"):
        gap = "\n" if how == "503w" else " "
        print(f"ColabRequestError: Failed to issue request POST\nhttps://colab.research.google.com/tun/m/assign?"
              f"nbh=x&variant=GPU&accelerator={gpu}: Service{gap}Unavailable", file=sys.stderr)
        sys.exit(1)
    if how == "400":
        print(f"[colab] Backend rejected accelerator '{gpu}'. You may not have quota or entitlement for this "
              "accelerator on your account.", file=sys.stderr)
        sys.exit(1)
    if how == "ok_sibling_gone":
        rows = rows[1:]
    save(rows + [[s, endpoint()]])
    print("[colab] Session READY.")
elif cmd == "stop":
    s = opt("-s")
    if plan("stop_plan", "ok") == "fail":
        sys.exit(1)
    if s not in names:
        print(f"[colab] Session '{s}' not found.")
    else:
        save([r for r in rows if r[0] != s])
        print(f"[colab] Stopping session '{s}'...\n[colab] Session terminated.")
elif cmd == "exec":
    s, how = opt("-s"), plan("exec_plan", "run")
    if s not in names:
        print(f"[colab] Session '{s}' not found.")
        sys.exit(1)
    if how == "lost":
        save([r for r in rows if r[0] != s])
        print(f"[colab] Session '{s}' appears to be lost (404/401). Cleaning up.")
        sys.exit(1)
    if how == "silent":
        sys.exit(0)
    if how == "eof_alive":
        os.close(1)
        os.close(2)
        time.sleep(20)
        os._exit(0)
    if how == "sleep_pid":
        (D / "exec.pid").write_text(str(os.getpid()))
        time.sleep(30)
        sys.exit(0)
    if how == "escaped_writer":
        esc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                               start_new_session=True)
        (D / "escaped.pid").write_text(str(esc.pid))
        (D / "exec.pid").write_text(str(os.getpid()))
        time.sleep(30)
        sys.exit(0)
    if how == "partial_flood":
        end = time.time() + 10.0
        while time.time() < end:
            sys.stdout.write("x" * 100)
            sys.stdout.flush()
            time.sleep(0.005)
        sys.exit(0)
    env = dict(os.environ)
    for i, a in enumerate(rest):
        if a == "--env":
            k, v = rest[i + 1].split("=", 1)
            env[k] = v
    subprocess.run([sys.executable, opt("-f")], env=env)
elif cmd == "download":
    pos = [a for i, a in enumerate(rest) if a != "-s" and (i == 0 or rest[i - 1] != "-s")]
    if opt("-s") not in names:
        print(f"[colab] Session '{opt('-s')}' not found.")
        sys.exit(1)
    how = plan("download_plan", "ok")
    if how == "fail":
        print("[colab] download failed", file=sys.stderr)
        sys.exit(1)
    if how == "slow":
        time.sleep(4)
    shutil.copyfile(pos[0], pos[1])
elif cmd == "ssh":   # matches colab_cli: 1 arg is a shell command line; several are an exact argv
    if opt("-s") not in names or (D / "ssh_fail").exists():
        print("[colab] ssh: connection failed (429)", file=sys.stderr)
        sys.exit(1)
    remote = rest[rest.index("--") + 1:]
    line = remote[0] if len(remote) == 1 else shlex.join(remote)
    sys.exit(subprocess.run(line, shell=True).returncode)
elif cmd == "log":
    pathlib.Path(opt("-o")).write_text("{}\n")
else:
    print(f"fake colab: unknown command {cmd}", file=sys.stderr)
    sys.exit(2)
