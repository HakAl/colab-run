"""VM-side deadline for the colab-run skill. Start it detached, once, with the
pull loop. It ends this VM's own assignment (and so its billing) when either
limit is reached, whatever the host is doing:

  CR_DEADLINE_MINUTES   hard limit, counted from the start of this script (required)
  CR_HOST_GONE_MINUTES  end when the host's lease has not been renewed for this
                        long (default 30; 0 switches this limit off). Until the
                        first renewal it counts from the start of this script.

The lease is a file the host touches over ssh while `colabrun.py hold` runs
(CR_LEASE, default /content/.colab-run-lease). A renewal is a change of that
file seen by this script; time since the last one is measured on the monotonic
clock, so a step of the wall clock neither fires it nor holds it off.

Everything on the VM is lost when it fires; only archives the host already
fetched survive. It is a backstop, set later than the host's own limits.

It does what google.colab.runtime.unassign() does: one POST to
http://$TBE_RUNTIME_ADDR/unassign, the runtime's own management address, with
no proxy and no redirect followed. The address is taken from this process's
environment, or, when it was started without it, from the other processes on
the VM if they all agree on one. It sends nothing else and reads no job file.

Other environment: CR_DEADLINE_LOG (default /content/deadline.log),
CR_DEADLINE_STEP (seconds between looks, default 15), CR_DEADLINE_RETRY
(seconds between failed requests, default 30). Python 3 standard library only."""
import fcntl
import http.client
import math
import os
import re
import sys
import time

E = os.environ.get
LEASE = E("CR_LEASE", "/content/.colab-run-lease")
LOG = E("CR_DEADLINE_LOG", "/content/deadline.log")
LOCK = E("CR_DEADLINE_LOCK", LOG + ".lock")
ADDRESS = re.compile(r"([A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?):([0-9]{1,5})")


def say(text):
    line = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + text
    print(line, flush=True)
    try:
        with open(LOG, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def number(name, default=None, zero_ok=False):
    try:
        value = float(E(name, default))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and (value > 0 or (zero_ok and value == 0)) else None


def parse(addr):
    """(host, port) for a plain host:port, else None."""
    m = ADDRESS.fullmatch(addr or "")
    return (m.group(1), int(m.group(2))) if m and 0 < int(m.group(2)) < 65536 else None


def address():
    """((host, port) or None, where it came from)."""
    own = E("TBE_RUNTIME_ADDR", "")
    if own:
        return parse(own), "this process's environment"
    found = set()
    if os.path.isdir("/proc"):   # an ssh shell may not carry it; the kernel and its parents do
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open(f"/proc/{pid}/environ", "rb") as f:
                    for item in f.read().split(b"\0"):
                        if item.startswith(b"TBE_RUNTIME_ADDR=") and len(item) > 17:
                            found.add(item[17:].decode(errors="replace"))
            except OSError:
                pass
    if len(found) != 1:   # none, or processes that disagree: not guessed
        return None, f"{len(found)} different values in other processes"
    return parse(found.pop()), "the other processes on this machine"


def lease_mark():
    try:
        st = os.stat(LEASE)
        return (st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        return None


def main():
    limit, gone = number("CR_DEADLINE_MINUTES"), number("CR_HOST_GONE_MINUTES", "30", zero_ok=True)
    step, retry = number("CR_DEADLINE_STEP", "15"), number("CR_DEADLINE_RETRY", "30")
    addr, source = address()
    if None in (limit, gone, step, retry):
        say("REFUSED: CR_DEADLINE_MINUTES must be a number above zero (and the other numbers valid); not armed")
        return 1
    if addr is None:
        say(f"REFUSED: no usable host:port in TBE_RUNTIME_ADDR ({source}); not armed. Is this a Colab VM?")
        return 1
    try:
        parent = os.path.dirname(os.path.abspath(LOCK))
        if parent:
            os.makedirs(parent, exist_ok=True)
        lock_file = open(LOCK, "a+")
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.seek(0)
        old = lock_file.read().strip() or "unknown"
        lock_file.close()
        say(f"REFUSED: another vm_deadline.py (pid {old}) is already armed for {LOCK}")
        return 1
    except OSError as exc:
        say(f"REFUSED: cannot acquire lock {LOCK}: {exc!r}; not armed")
        return 1
    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(f"{os.getpid()}\n")
    lock_file.flush()
    start = renewed = time.monotonic()
    mark = lease_mark()   # a file left from before is where we start, not a renewal
    say(f"ARMED deadline_minutes={limit:g} host_gone_minutes={gone:g} pid={os.getpid()} address from {source}")
    while True:
        now, seen = time.monotonic(), lease_mark()
        if seen is not None and seen != mark:
            renewed = now
        mark = seen
        if now - start >= limit * 60:
            why = f"deadline of {limit:g} minutes reached"
            break
        if gone and now - renewed >= gone * 60:
            why = f"host lease not renewed for {gone:g} minutes"
            break
        time.sleep(step)
    say(f"UNASSIGN {why}")
    while True:   # until it works: when it does, this machine goes away
        try:
            conn = http.client.HTTPConnection(addr[0], addr[1], timeout=30)   # direct: no proxy, no redirect
            try:
                conn.request("POST", "/unassign", body=b"")
                status = conn.getresponse().status
            finally:
                conn.close()
            say(f"UNASSIGN answered {status}")
            if status == 200:
                return 0
        except Exception as exc:
            say(f"UNASSIGN failed: {exc!r}")
        time.sleep(retry)


if __name__ == "__main__":
    sys.exit(main())
