"""Kernel keepalive for the colab-run skill. Sent by `colabrun.py hold` with
`colab exec -f`; it is meant to be the ONLY kernel execution while a detached
job runs. Every CR_INTERVAL seconds it prints one line of machine and job
state, for CR_SLICE_LINES lines, then ends so the host can re-attach. When the
job's status file exists it waits for the pull loop's final archive, printing
a KEEPALIVE-WAIT line at least every 30 seconds, then prints KEEPALIVE-DONE
and ends. It opens no job output and sends nothing.

Environment: CR_JOB_PATTERN, CR_STATUS_FILE, CR_PROGRESS_LOG, CR_SLICE_LINES,
CR_INTERVAL, CR_PULL_LOG (empty: no pull loop, do not wait), CR_FINAL_WAIT
(seconds to wait for the final archive)."""
import os
import shutil
import subprocess
import time

E = os.environ.get
PATTERN, STATUS, PROGRESS = E("CR_JOB_PATTERN", ""), E("CR_STATUS_FILE", ""), E("CR_PROGRESS_LOG", "")
PULL_LOG = E("CR_PULL_LOG", "/content/pull.log")
LINES, INTERVAL, FINAL_WAIT = int(E("CR_SLICE_LINES", "9")), float(E("CR_INTERVAL", "60")), float(E("CR_FINAL_WAIT", "600"))


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def last_line(path, limit=160):
    """The last line of a file, on one line. '|' is replaced so job text cannot pose as a field."""
    if not path:
        return ""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4096))
            rows = f.read().decode(errors="replace").strip().splitlines()
        return " ".join(rows[-1].split())[:limit].replace("|", "/") if rows else ""
    except OSError:
        return ""


def job_count():
    """Processes whose command line contains PATTERN, read from /proc (or ps where there is none).
    A command line that passes the pattern along as an option is the watcher, not the job."""
    if not PATTERN:
        return 0
    me = str(os.getpid())
    if os.path.isdir("/proc/1"):
        rows = []
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    rows.append((pid, f.read().replace(b"\0", b" ").decode(errors="replace")))
            except OSError:
                pass
    else:
        out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
        rows = [tuple(row.strip().split(None, 1)) for row in out.splitlines() if len(row.split(None, 1)) == 2]
    return sum(1 for pid, line in rows if pid != me and PATTERN in line
               and "CR_JOB_PATTERN=" not in line and "--job-pattern" not in line)


def machine():
    mem = ""
    try:
        with open("/proc/meminfo") as f:
            mem = [row.split()[1] for row in f if row.startswith("MemAvailable")][0]
    except (OSError, IndexError):
        pass
    disk = shutil.disk_usage("/content" if os.path.isdir("/content") else "/").free // 1024
    gpu = "none"
    if shutil.which("nvidia-smi"):
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip().replace(" ", "").replace("\n", ";") or "none"
    return f"mem_kB={mem} disk_kB={disk} gpu_MiB,util={gpu}"


for _ in range(LINES):
    if STATUS and os.path.exists(STATUS):
        waited, beat = 0.0, min(max(INTERVAL, 1.0), 30.0)
        while PULL_LOG and not last_line(PULL_LOG, 400).endswith(" final") and waited < FINAL_WAIT:
            print("KEEPALIVE-WAIT", now(), f"for the final archive, {waited:.0f} of {FINAL_WAIT:.0f} s", flush=True)
            time.sleep(min(beat, FINAL_WAIT - waited))
            waited += beat
        print("KEEPALIVE-DONE", now(), "status:", last_line(STATUS), "| custody:", last_line(PULL_LOG, 400), flush=True)
        break
    print("KEEPALIVE", now(), machine(), f"job={job_count()}", "| step:", last_line(PROGRESS),
          "| custody:", last_line(PULL_LOG, 400), flush=True)
    time.sleep(INTERVAL)
