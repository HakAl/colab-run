"""Tests of scripts/colabrun.py, vm_keepalive.py and vm_pull_loop.sh against
tests/fake_colab.py. Nothing here reaches Colab. Scratch files stay inside
the skill folder (tests/.scratch), never the system temp directory.
Run: python3 tests/test_colabrun.py"""
import hashlib, http.server, json, os, pathlib, re, shutil, signal, stat, subprocess, sys, tempfile, threading, time, unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "colabrun.py"
SCRATCH = ROOT / "tests" / ".scratch"
ZERO = "0" * 64


class Base(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(exist_ok=True)
        self.d = pathlib.Path(tempfile.mkdtemp(dir=SCRATCH))
        self.addCleanup(shutil.rmtree, self.d, True)
        fake = self.d / "colab"
        fake.write_text(f"#!/bin/sh\nexec {sys.executable} {ROOT / 'tests' / 'fake_colab.py'} \"$@\"\n")
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        self.env = dict(os.environ, COLAB_BIN=str(fake), FAKE_DIR=str(self.d))

    def run_cli(self, *args, timeout=90):
        return subprocess.run([sys.executable, str(SCRIPT), *args], env=self.env, text=True,
                              capture_output=True, timeout=timeout)

    def spawn(self, *args, **kw):
        p = subprocess.Popen(*args, **kw)
        self.addCleanup(lambda: (p.kill(), p.wait()))
        return p

    def calls(self, verb):
        p = self.d / "calls.txt"
        return [c for c in (p.read_text().splitlines() if p.exists() else []) if c.split()[0] == verb]

    def names(self):
        p = self.d / "sessions.json"
        return [r[0] if isinstance(r, list) else r for r in (json.loads(p.read_text()) if p.exists() else [])]

    def put(self, name, text):
        (self.d / name).write_text(text)


class Acquire(Base):
    def acquire(self, *extra):
        return self.run_cli("acquire", "--session", "s1", "--wait", "0", "--settle", "0", *extra)

    def test_falls_back_on_capacity_only(self):
        self.put("new_plan", "503\nok\n")
        receipt_file = self.d / "not-yet" / "there" / "r.json"   # parents are made before anything is spent
        r = self.acquire("--gpus", "H100 G4", "--receipt", str(receipt_file))
        self.assertEqual(r.returncode, 0, r.stderr)
        receipt = json.loads(receipt_file.read_text())
        self.assertEqual(receipt, json.loads(r.stdout))
        self.assertEqual(receipt["gpu"], "G4")
        self.assertEqual([a["result"] for a in receipt["attempts"]], ["no capacity", "assigned"])
        self.assertEqual(receipt["rate_delta"], 10.05)
        self.assertEqual(self.calls("new"), ["new -s s1 --gpu H100", "new -s s1 --gpu G4"])

    def test_capacity_answer_is_recognized_when_the_cli_wraps_it(self):
        self.put("new_plan", "503w\nok\n")
        r = self.acquire("--gpus", "H100 G4")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["gpu"], "G4")

    def test_unwritable_receipt_is_refused_before_any_call(self):
        self.put("blocker", "a file, not a folder")
        r = self.acquire("--gpus", "L4", "--receipt", str(self.d / "blocker" / "r.json"))
        self.assertEqual(r.returncode, 64)
        self.assertEqual(self.calls("new"), [])

    def test_failed_acquire_does_not_leave_an_empty_receipt_file(self):
        self.put("sessions.json", '["other"]')
        receipt_file = self.d / "out" / "r.json"
        r = self.acquire("--gpus", "L4", "--receipt", str(receipt_file))
        self.assertEqual(r.returncode, 3)
        self.assertFalse(receipt_file.exists())

    def test_bad_numeric_options_are_refused(self):
        for extra in (("--rounds", "0"), ("--wait", "-1"), ("--new-timeout", "0"), ("--settle", "-1")):
            with self.subTest(extra=extra):
                r = self.run_cli("acquire", "--session", "s1", "--gpus", "L4", *extra)
                self.assertEqual(r.returncode, 64)
        self.assertEqual(self.calls("new"), [])

    def test_refuses_beside_an_active_session(self):
        self.put("sessions.json", '["other"]')
        r = self.acquire("--gpus", "L4")
        self.assertEqual(r.returncode, 3)
        self.assertEqual(self.calls("new"), [])

    def test_unreadable_account_is_refused_even_when_sessions_says_none(self):
        self.put("sessions.json", '["other"]')
        self.put("auth_bad", "")
        r = self.acquire("--gpus", "L4")
        self.assertEqual(r.returncode, 5)
        self.assertEqual(self.calls("new"), [])

    def test_allow_others_starts_beside_a_named_sibling(self):
        self.put("sessions.json", '["sib"]')
        r = self.acquire("--gpus", "L4", "--allow-others", "--max-rate", "11")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["rate_delta"], 10.05)

    def test_allow_others_does_not_cover_an_unnamed_assignment(self):
        self.put("sessions.json", '["sib", "?"]')
        r = self.acquire("--gpus", "L4", "--allow-others")
        self.assertEqual(r.returncode, 3)
        self.assertIn("[?]", r.stderr)
        self.assertEqual(self.calls("new"), [])

    def test_plan_that_does_not_fit_the_cap_is_released(self):
        r = self.acquire("--gpus", "H100", "--max-units", "5", "--plan-minutes", "60")   # 10.05 units planned
        self.assertEqual(r.returncode, 6, r.stderr)
        self.assertEqual(self.names(), [])
        r = self.acquire("--gpus", "H100", "--max-units", "5", "--plan-minutes", "20")   # 3.35
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["planned_units"], 3.35)
        self.assertEqual(self.acquire("--gpus", "H100", "--max-units", "5").returncode, 64)
        for units, minutes in (("0", "20"), ("5", "0"), ("-1", "20"), ("5", "nan"), ("nan", "20"), ("inf", "20")):
            self.assertEqual(self.acquire("--gpus", "H100", "--max-units", units, "--plan-minutes", minutes).returncode, 64)

    def test_a_machine_with_no_rate_is_unpriced_not_free(self):
        self.put("rate_zero", "")
        for limit in (("--max-units", "5", "--plan-minutes", "60"), ("--max-rate", "25")):
            r = self.acquire("--gpus", "H100", *limit)
            self.assertEqual(r.returncode, 5, r.stderr)
            self.assertEqual(self.names(), [])
        r = self.acquire("--gpus", "H100")   # no limit asked: assigned, and said to be unpriced
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIsNone(json.loads(r.stdout)["rate_delta"])
        self.assertIn("no rate", r.stderr)

    def test_a_sibling_rate_does_not_stand_in_for_an_unpriced_machine(self):
        for limit in (("--max-units", "12", "--plan-minutes", "60"), ("--max-rate", "25")):
            self.put("sessions.json", '["sib"]')
            self.put("rate_sessions", "1")   # the account rate stays at the sibling's after the assignment
            r = self.acquire("--gpus", "H100", "--allow-others", *limit)
            self.assertEqual(r.returncode, 5, r.stderr)
            self.assertEqual(self.names(), ["sib"])

    def test_plan_is_priced_at_the_account_rate_beside_a_sibling(self):
        self.put("sessions.json", '["sib"]')   # 10.05 already running; the new one makes 20.10 an hour
        r = self.acquire("--gpus", "H100", "--allow-others", "--max-units", "12", "--plan-minutes", "60")
        self.assertEqual(r.returncode, 6, r.stderr)
        self.assertEqual(self.names(), ["sib"])

    def test_a_brief_lag_after_new_is_looked_at_again(self):
        self.put("lag", "1")   # the first usage reading after the assignment has not caught up
        r = self.acquire("--gpus", "L4")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(self.calls("usage")), 3)   # before, after (lagging), after again
        self.assertEqual(json.loads(r.stdout)["rate_delta"], 10.05)

    def test_a_lasting_disagreement_after_new_is_unclear(self):
        self.put("lag", "99")
        r = self.acquire("--gpus", "L4")
        self.assertEqual(r.returncode, 4)
        self.assertEqual(len(self.calls("new")), 1)
        self.assertEqual(self.names(), ["s1"])

    def test_non_capacity_failure_stops_the_loop(self):
        self.put("new_plan", "400\nok\n")
        r = self.acquire("--gpus", "H100 G4", "--rounds", "3")
        self.assertEqual(r.returncode, 2)
        self.assertEqual(len(self.calls("new")), 1)

    def test_orphan_after_a_failed_attempt_stops_the_loop(self):
        self.put("new_plan", "orphan\nok\n")
        r = self.acquire("--gpus", "H100 G4")
        self.assertEqual(r.returncode, 4)
        self.assertEqual(len(self.calls("new")), 1)

    def test_orphan_is_seen_when_a_sibling_ends_at_the_same_time(self):
        self.put("sessions.json", '["sib"]')
        self.put("new_plan", "orphan_swap\nok\n")
        r = self.acquire("--gpus", "H100 G4", "--allow-others")
        self.assertEqual(r.returncode, 4, r.stderr)
        self.assertEqual(len(self.calls("new")), 1)

    def test_timed_out_new_is_unclear_and_not_retried(self):
        for how in ("hang", "hang_assign"):
            with self.subTest(how):
                self.put("new_plan", how + "\nok\n")
                self.put("calls.txt", "")
                self.put("sessions.json", "[]")
                r = self.acquire("--gpus", "H100 G4", "--new-timeout", "1")
                self.assertEqual(r.returncode, 4)
                self.assertIn("MAY be assigned", r.stderr)
                self.assertEqual(len(self.calls("new")), 1)

    def test_rounds_then_gives_up(self):
        self.put("new_plan", "503\n503\n503\n503\n")
        r = self.acquire("--gpus", "H100 G4", "--rounds", "2")
        self.assertEqual(r.returncode, 7)
        self.assertEqual(len(self.calls("new")), 4)
        self.assertEqual(self.names(), [])

    def test_unknown_gpu_is_refused_before_any_call(self):
        r = self.acquire("--gpus", "H100 V100")
        self.assertEqual(r.returncode, 64)
        self.assertFalse((self.d / "calls.txt").exists())

    def test_over_max_rate_is_released(self):
        r = self.acquire("--gpus", "H100", "--max-rate", "5")
        self.assertEqual(r.returncode, 6)
        self.assertEqual(self.names(), [])
        self.assertEqual(len(self.calls("stop")), 1)

    def test_over_max_rate_with_a_failed_release_is_unclear(self):
        self.put("stop_plan", "fail\nfail\nfail\n")
        r = self.acquire("--gpus", "H100", "--max-rate", "5")
        self.assertEqual(r.returncode, 4)
        self.assertEqual(self.names(), ["s1"])

    def test_rate_is_not_trusted_when_a_sibling_changed(self):
        self.put("sessions.json", '["sib"]')
        self.put("new_plan", "ok_sibling_gone\n")
        r = self.acquire("--gpus", "H100", "--allow-others", "--max-rate", "100")
        self.assertEqual(r.returncode, 5, r.stderr)   # delta would read 0.00; released instead of trusted
        self.assertEqual(self.names(), [])


class Release(Base):
    def release(self, *extra):
        return self.run_cli("release", "--session", "s1", "--settle", "0", *extra)

    def test_release_confirms_and_exports_the_log(self):
        self.put("sessions.json", '["s1"]')
        log = self.d / "new-folder" / "log.jsonl"
        r = self.release("--log", str(log))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(json.loads(r.stdout)["released"])
        self.assertTrue(log.exists())

    def test_release_reports_a_stop_that_never_works(self):
        self.put("sessions.json", '["s1"]')
        self.put("stop_plan", "fail\nfail\nfail\n")
        r = self.release()
        self.assertEqual(r.returncode, 1)
        self.assertEqual(len(self.calls("stop")), 3)

    def test_release_retries_a_failed_stop(self):
        self.put("sessions.json", '["s1"]')
        self.put("stop_plan", "fail\nok\n")
        self.assertEqual(self.release().returncode, 0)

    def test_release_is_not_confirmed_while_an_unexpected_session_remains(self):
        self.put("sessions.json", '["s1", "?"]')
        self.assertEqual(self.release().returncode, 1)
        self.put("sessions.json", '["s1", "?"]')
        self.assertEqual(self.release("--allow-others").returncode, 0)

    def test_release_of_a_session_with_no_local_record_is_not_confirmed(self):
        self.put("sessions.json", '["?"]')   # `colab stop -s s1` says "not found" and exits 0
        r = self.release("--allow-others")
        self.assertEqual(r.returncode, 1)
        self.assertIn("no local record", r.stderr)

    def test_release_beside_an_unnamed_assignment_survives_an_unreadable_first_look(self):
        self.put("sessions.json", '["s1", "?"]')
        self.put("lag", "2")   # both readings of the first look disagree; the stop then says "terminated"
        r = self.release("--allow-others")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.names(), ["?"])

    def test_release_is_not_confirmed_when_the_account_is_unreadable(self):
        self.put("auth_bad", "")
        for extra in ((), ("--allow-others",)):
            self.assertEqual(self.release(*extra).returncode, 1)


class VmCase(Base):
    def setUp(self):
        super().setUp()
        self.put("sessions.json", '["s1"]')
        self.vm = self.d / "vm"
        self.vm.mkdir()
        self.out = self.vm / "out"
        self.status = self.out / "status.json"

    def hold(self, *extra, pattern="no-such-job-xyz", pull_log=None):
        return self.run_cli("hold", "--session", "s1", "--job-pattern", pattern, "--status-file", str(self.status),
                            "--log", str(self.d / "logs" / "hold.log"), "--pull-dir", str(self.d / "pulled"),
                            "--pull-log", str(self.vm / "pull.log") if pull_log is None else pull_log,
                            "--remote-pull-dir", str(self.vm / "pulls"), "--interval", "0.2", "--reattach", "0",
                            "--lease", str(self.vm / "lease"), "--lease-every", "0.3",
                            "--slice-lines", "3", "--final-wait", "3", "--fetch-backoff", "0", *extra)

    def receipt(self, balance_before=1000.0, rate=10.05):
        self.put("receipt.json", json.dumps({"usage_before": {"balance": balance_before},
                                             "usage_after_assign": {"rate": rate},
                                             "spend_counts_from_epoch": int(time.time())}))
        return ("--receipt", str(self.d / "receipt.json"), "--usage-every", "0.3")

    def log(self):
        return (self.d / "logs" / "hold.log").read_text()

    def pull_loop(self, **env):
        base = dict(CR_OUT=str(self.out), CR_STATUS_FILE=str(self.status), CR_PULL_DIR=str(self.vm / "pulls"),
                    CR_PULL_LOG=str(self.vm / "pull.log"), CR_PULL_INTERVAL="1", CR_PULL_STEP="1")
        return self.spawn(["bash", str(ROOT / "scripts" / "vm_pull_loop.sh")], env={**os.environ, **base, **env},
                          stdout=subprocess.DEVNULL)

    def job(self, mark, seconds):
        """A job that makes its output folder late, works, then writes its status file last."""
        code = ("import sys,time,pathlib; o=pathlib.Path(sys.argv[1]); time.sleep(1); o.mkdir(exist_ok=True); "
                "(o/'rows.jsonl').write_text('{}\\n'); time.sleep(float(sys.argv[2])); "
                "(o/'status.json').write_text('completed all steps')")
        return self.spawn([sys.executable, "-c", code, str(self.out), str(seconds), mark])


class Hold(VmCase):
    def test_done_job_ends_the_hold_with_the_final_archive(self):
        loop = self.pull_loop()
        self.job("jobmark-77", 2)
        r = self.hold("--max-units", "500", *self.receipt(), pattern="jobmark-77")   # a cap far away changes nothing
        self.assertEqual(r.returncode, 0, r.stderr + self.log())
        self.assertIn("SPEND", self.log())
        self.assertEqual(loop.wait(timeout=10), 0)
        rows = (self.vm / "pull.log").read_text().splitlines()
        self.assertTrue(rows[-1].endswith(" final"))
        name, sha = rows[-1].split()[2:4]
        self.assertEqual(hashlib.sha256((self.d / "pulled" / name).read_bytes()).hexdigest(), sha)
        self.assertIn("job=1", self.log())
        self.assertIn("KEEPALIVE-DONE", self.log())
        self.assertIn(f"ssh -s s1 -- touch {self.vm / 'lease'}", self.calls("ssh"))   # the host renews its lease
        self.assertIn("LEASE", self.log())
        self.assertEqual(list((self.d / "pulled").glob("*.part")), [])

    def test_short_job_on_a_fresh_vm_still_delivers_its_final_archive(self):
        # The loop starts before the job has made its folder, and the job ends long before the first interval.
        loop = self.pull_loop(CR_PULL_INTERVAL="900")
        self.job("jobmark-55", 0.5)
        r = self.hold(pattern="jobmark-55", *("--final-wait", "20"))
        self.assertEqual(r.returncode, 0, r.stderr + self.log())
        self.assertEqual(loop.wait(timeout=10), 0)
        name = (self.vm / "pull.log").read_text().splitlines()[-1].split()[2]
        self.assertTrue((self.d / "pulled" / name).exists())

    def test_done_job_without_a_pull_loop_is_not_a_clean_end(self):
        self.out.mkdir()
        self.status.write_text("completed")
        r = self.hold()
        self.assertEqual(r.returncode, 6)
        self.assertIn("KEEPALIVE-WAIT", self.log())   # the wait for the archive is never silent

    def test_custody_can_be_switched_off_on_purpose(self):
        self.out.mkdir()
        self.status.write_text("completed")
        self.assertEqual(self.hold(pull_log="").returncode, 0)

    def test_damaged_final_archive_is_reported_and_not_kept(self):
        self.out.mkdir()
        (self.vm / "pulls").mkdir()
        (self.vm / "pulls" / "pull-x-1.tar.gz").write_bytes(b"not what was hashed")
        self.put("vm/pull.log", f"PULL t pull-x-1.tar.gz {ZERO} bytes=19 final\n")
        self.status.write_text("completed")
        r = self.hold()
        self.assertEqual(r.returncode, 6)
        self.assertEqual(len(self.calls("download")), 3)   # the final archive is tried three times
        self.assertEqual(list((self.d / "pulled").iterdir()), [])

    def test_final_archive_survives_one_failed_download(self):
        self.out.mkdir()
        (self.vm / "pulls").mkdir()
        (self.vm / "pulls" / "pull-x-1.tar.gz").write_bytes(b"whole")
        self.put("vm/pull.log", f"PULL t pull-x-1.tar.gz {hashlib.sha256(b'whole').hexdigest()} bytes=5 final\n")
        self.status.write_text("completed")
        self.put("download_plan", "fail\n")
        r = self.hold()
        self.assertEqual(r.returncode, 0, r.stderr + self.log())
        self.assertEqual((self.d / "pulled" / "pull-x-1.tar.gz").read_bytes(), b"whole")

    def test_unit_cap_ends_the_hold_by_balance_drop(self):
        self.spawn([sys.executable, "-c", "import time; time.sleep(30)", "jobmark-91"])
        self.put("balance", "960")
        r = self.hold("--max-units", "30", *self.receipt(), pattern="jobmark-91")
        self.assertEqual(r.returncode, 7, r.stderr + self.log())
        self.assertIn("still billed", r.stderr)
        self.assertEqual(self.names(), ["s1"])   # without --release-at-limit the session is left alone

    def test_unit_cap_ends_the_hold_by_rate_and_releases_when_asked(self):
        self.spawn([sys.executable, "-c", "import time; time.sleep(30)", "jobmark-92"])
        self.env["FAKE_RATE"] = "36000"   # 10 units a second; the balance never moves in the stand-in
        r = self.hold("--max-units", "650", "--release-at-limit", *self.receipt(rate=36000), pattern="jobmark-92")
        self.assertEqual(r.returncode, 7, r.stderr + self.log())
        self.assertIn("balance_drop=0.0", self.log())
        self.assertEqual(self.names(), [])

    def test_unit_cap_is_checked_while_waiting_to_attach_again(self):
        self.put("exec_plan", "silent\n")
        self.env["FAKE_RATE"] = "36000"
        began = time.time()
        r = self.hold("--max-units", "650", "--reattach", "40", *self.receipt(rate=36000))
        self.assertEqual(r.returncode, 7, r.stderr + self.log())
        self.assertLess(time.time() - began, 25)
        self.assertEqual(len(self.calls("exec")), 1)   # no further exec was started on the way out

    def test_a_zero_rate_with_a_machine_assigned_does_not_stop_the_count(self):
        self.spawn([sys.executable, "-c", "import time; time.sleep(30)", "jobmark-93"])
        self.put("rate_zero", "")
        r = self.hold("--max-units", "650", "--max-minutes", "0.4", *self.receipt(rate=36000), pattern="jobmark-93")
        self.assertEqual(r.returncode, 7, r.stderr + self.log())

    def test_a_receipt_with_no_rate_ends_a_capped_hold_instead_of_counting_nothing(self):
        self.spawn([sys.executable, "-c", "import time; time.sleep(30)", "jobmark-94"])
        self.put("rate_zero", "")
        r = self.hold("--max-units", "650", "--max-minutes", "0.4", *self.receipt(rate=0), pattern="jobmark-94")
        self.assertEqual(r.returncode, 7, r.stderr + self.log())
        self.assertIn("UNKNOWN", self.log())

    def test_limits_are_asked_while_a_client_that_closed_its_output_stays_alive(self):
        self.put("exec_plan", "eof_alive\n")
        began = time.time()
        r = self.hold("--max-minutes", "0.02")
        self.assertEqual(r.returncode, 5, r.stderr)
        self.assertLess(time.time() - began, 10)

    def test_a_lease_that_cannot_be_renewed_is_said(self):
        self.spawn([sys.executable, "-c", "import time; time.sleep(30)", "jobmark-95"])
        self.put("ssh_fail", "")
        r = self.hold("--max-minutes", "0.04", pattern="jobmark-95")
        self.assertEqual(r.returncode, 5)
        self.assertIn("could not be renewed", r.stderr)
        self.assertIn("FAILED 3 in a row", self.log())

    def test_a_lease_renewal_that_cannot_start_is_counted_and_tried_again(self):
        self.out.mkdir()
        self.status.write_text("completed")
        self.put("download_plan", "slow\n")
        (self.vm / "pulls").mkdir()
        (self.vm / "pulls" / "pull-x-1.tar.gz").write_bytes(b"whole")
        self.put("vm/pull.log", f"PULL t pull-x-1.tar.gz {hashlib.sha256(b'whole').hexdigest()} bytes=5 final\n")
        # hold in a child of its own, as the CLI runs it, with the first start of an ssh process failing
        driver = ("import sys; sys.path.insert(0, sys.argv[1]); import colabrun\n"
                  "run, n = colabrun.Colab.run, [0]\n"
                  "def flaky(this, args, timeout, env=None):\n"
                  "    if args[0] == 'ssh':\n"
                  "        n[0] += 1\n"
                  "        if n[0] == 1:\n"
                  "            raise BlockingIOError(35, 'Resource temporarily unavailable')\n"
                  "    return run(this, args, timeout, env)\n"
                  "colabrun.Colab.run = flaky\n"
                  "sys.exit(colabrun.main(sys.argv[2:]))\n")
        r = subprocess.run([sys.executable, "-B", "-c", driver, str(ROOT / "scripts"), "hold", "--session", "s1",
                            "--job-pattern", "none-xyz", "--status-file", str(self.status),
                            "--log", str(self.d / "logs" / "hold.log"), "--pull-dir", str(self.d / "pulled"),
                            "--pull-log", str(self.vm / "pull.log"), "--remote-pull-dir", str(self.vm / "pulls"),
                            "--interval", "0.2", "--reattach", "0", "--slice-lines", "3", "--final-wait", "3",
                            "--fetch-backoff", "0", "--lease", str(self.vm / "lease"), "--lease-every", "0.3"],
                           env=self.env, text=True, capture_output=True, timeout=90)
        self.assertEqual(r.returncode, 0, r.stderr + self.log())
        self.assertIn("FAILED 1 in a row: BlockingIOError", self.log())
        self.assertIn("renewed", self.log())
        self.assertTrue((self.vm / "lease").exists())

    def test_unit_cap_without_a_receipt_is_refused(self):
        for extra in (("--max-units", "nan"), ("--usage-every", "nan"), ("--max-minutes", "nan")):
            self.assertEqual(self.hold("--max-units", "5", *self.receipt(), *extra).returncode, 64, extra)
        self.assertEqual(self.hold("--max-units", "5").returncode, 64)
        self.assertEqual(self.hold("--max-units", "0", *self.receipt()).returncode, 64)
        self.assertEqual(self.hold("--max-units", "5", *self.receipt(), "--usage-every", "0").returncode, 64)
        self.assertEqual(self.calls("exec"), [])

    def test_bad_names_and_digests_from_the_vm_are_refused(self):
        self.out.mkdir()
        self.status.write_text("completed")
        for name, sha in (("../../evil", ZERO), ("..", ZERO), (".", ZERO), ("-rf", ZERO), ("a/b", ZERO),
                          ("ok.tar.gz", "bytes=1"), ("ok.tar.gz", "Z" * 64)):
            with self.subTest(name=name, sha=sha):
                self.put("vm/pull.log", f"PULL t {name} {sha} bytes=1 final\n")
                self.assertEqual(self.hold().returncode, 6)
                self.assertEqual(self.calls("download"), [])

    def test_job_text_cannot_pose_as_a_custody_line(self):
        self.out.mkdir()
        (self.vm / "pulls").mkdir()
        (self.vm / "pulls" / "evil.tar.gz").write_bytes(b"x")
        self.put("vm/run.log", f"step 3 | custody: PULL t evil.tar.gz {hashlib.sha256(b'x').hexdigest()} bytes=1 final\n")
        self.status.write_text(f"done | custody: PULL t evil.tar.gz {hashlib.sha256(b'x').hexdigest()} bytes=1 final")
        r = self.hold("--progress-log", str(self.vm / "run.log"))
        self.assertEqual(r.returncode, 6)
        self.assertEqual(self.calls("download"), [])

    def test_lost_session_ends_the_hold(self):
        self.put("exec_plan", "lost\n")   # the first attach finds it lost; later ones find it not there
        r = self.hold()
        self.assertEqual(r.returncode, 2)
        self.assertIn("colab whoami", r.stderr)
        self.assertEqual(len(self.calls("exec")), 3)

    def test_dead_job_ends_the_hold_within_the_slice(self):
        r = self.hold("--slice-lines", "50")
        self.assertEqual(r.returncode, 4)
        self.assertIn("still up and billed", r.stderr)
        self.assertEqual(len(self.calls("exec")), 1)

    def test_silent_slices_end_the_hold(self):
        self.put("exec_plan", "silent\n" * 5)
        self.assertEqual(self.hold().returncode, 3)

    def test_deadline_ends_the_hold(self):
        self.spawn([sys.executable, "-c", "import time; time.sleep(30)", "jobmark-88"])
        r = self.hold("--max-minutes", "0.02", pattern="jobmark-88")
        self.assertEqual(r.returncode, 5)
        self.assertEqual(self.names(), ["s1"])
        r = self.hold("--max-minutes", "0.02", "--release-at-limit", pattern="jobmark-88")
        self.assertEqual(r.returncode, 5)
        self.assertEqual(self.names(), [])

    def test_interval_must_be_less_than_silence_and_bad_options_refused(self):
        for extra in (("--interval", "150", "--silence", "150"), ("--slice-lines", "0"), ("--reattach", "-1")):
            with self.subTest(extra=extra):
                r = self.hold(*extra)
                self.assertEqual(r.returncode, 64)
        self.assertEqual(self.calls("exec"), [])

    def test_lease_path_with_spaces_and_apostrophe_matches_cli_argv_contract(self):
        self.out.mkdir()
        self.status.write_text("completed")
        tricky = self.vm / "bob's lease file"
        r = self.hold("--lease", str(tricky), pull_log="")
        self.assertEqual(r.returncode, 0, r.stderr + self.log())
        self.assertTrue(tricky.exists())

    def test_in_flight_download_is_stopped_cleanly_when_hold_hits_limit(self):
        self.out.mkdir()
        (self.vm / "pulls").mkdir()
        (self.vm / "pulls" / "pull-x-1.tar.gz").write_bytes(b"whole")
        self.put("vm/pull.log", f"PULL t pull-x-1.tar.gz {hashlib.sha256(b'whole').hexdigest()} bytes=5 final\n")
        self.status.write_text("completed")
        self.put("download_plan", "slow\n")
        self.put("balance", "960")
        began = time.time()
        r = self.hold("--max-units", "30", *self.receipt())
        self.assertEqual(r.returncode, 7, r.stderr + self.log())
        self.assertLess(time.time() - began, 3.0)
        self.assertEqual(list((self.d / "pulled").glob("*.part")), [])

    def test_deadline_during_download_reports_deadline_not_missing_archive(self):
        self.out.mkdir()
        (self.vm / "pulls").mkdir()
        (self.vm / "pulls" / "pull-x-1.tar.gz").write_bytes(b"whole")
        self.put("vm/pull.log", f"PULL t pull-x-1.tar.gz {hashlib.sha256(b'whole').hexdigest()} bytes=5 final\n")
        self.status.write_text("completed")
        self.put("download_plan", "slow\n")
        began = time.time()
        r = self.hold("--max-minutes", "0.015")   # 0.9 s, well before the 4 s slow download ends
        self.assertEqual(r.returncode, 5, r.stderr + self.log())
        self.assertLess(time.time() - began, 3.5)
        self.assertEqual(list((self.d / "pulled").glob("*.part")), [])

    def test_slow_usage_crossing_deadline_at_drain_still_triggers_wall_limit_and_release(self):
        self.out.mkdir()
        (self.vm / "pulls").mkdir()
        (self.vm / "pulls" / "pull-x-1.tar.gz").write_bytes(b"whole")
        self.put("vm/pull.log", f"PULL t pull-x-1.tar.gz {hashlib.sha256(b'whole').hexdigest()} bytes=5 final\n")
        self.status.write_text("completed")
        self.put("download_plan", "slow\n")
        self.put("usage_plan", "ok\nsleep:1.5\n")   # first check passes, second crosses the 1.2 s deadline
        r = self.hold("--max-minutes", "0.02", "--max-units", "500", "--release-at-limit", *self.receipt())
        self.assertEqual(r.returncode, 5, r.stderr + self.log())
        self.assertEqual(self.names(), [])
        self.assertIn("--max-minutes", self.log())

    def test_foreground_exec_is_terminated_on_parent_sigint(self):
        self.put("exec_plan", "sleep_pid\n")
        p = self.spawn([sys.executable, str(SCRIPT), "hold", "--session", "s1", "--job-pattern", "none-xyz",
                        "--status-file", str(self.status), "--log", str(self.d / "logs" / "hold.log"),
                        "--pull-dir", str(self.d / "pulled"), "--pull-log", "", "--lease", ""],
                       env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        pid_file = self.d / "exec.pid"
        until = time.time() + 10
        while time.time() < until and not pid_file.exists():
            time.sleep(0.05)
        self.assertTrue(pid_file.exists(), "fake exec did not start")
        exec_pid = int(pid_file.read_text().strip())
        os.kill(p.pid, signal.SIGINT)
        p.wait(timeout=10)
        if p.stdout:
            p.stdout.close()
        if p.stderr:
            p.stderr.close()
        deadline = time.time() + 3
        alive = True
        while time.time() < deadline:
            try:
                os.kill(exec_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        if alive:
            os.kill(exec_pid, signal.SIGKILL)
        self.assertFalse(alive, f"foreground exec pid {exec_pid} survived parent SIGINT")

    def test_close_kills_descendant_tree_and_bounds_escaped_pipe(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import colabrun
        child_pid_file = self.d / "child.pid"
        tree_bin = self.d / "tree_cli"
        tree_bin.write_text(
            f"#!{sys.executable}\n"
            "import os, pathlib, subprocess, sys, time\n"
            "mode = sys.argv[1]\n"
            "kw = {'start_new_session': True} if mode == 'escaped' else {}\n"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], **kw)\n"
            f"pathlib.Path({str(child_pid_file)!r}).write_text(str(c.pid))\n"
            "time.sleep(30)\n"
        )
        tree_bin.chmod(tree_bin.stat().st_mode | stat.S_IEXEC)
        for mode in ("in_group", "escaped"):
            with self.subTest(mode=mode):
                if child_pid_file.exists():
                    child_pid_file.unlink()
                c = colabrun.Colab()
                c.base = [str(tree_bin)]
                result = []
                t = threading.Thread(target=lambda: result.append(c.run([mode], 30)))
                t.start()
                until = time.time() + 5
                while time.time() < until and not child_pid_file.exists():
                    time.sleep(0.05)
                self.assertTrue(child_pid_file.exists())
                child_pid = int(child_pid_file.read_text().strip())
                began = time.time()
                c.close()
                t.join(timeout=5.0)
                elapsed = time.time() - began
                self.assertFalse(t.is_alive(), "run thread did not finish after close()")
                self.assertEqual(result[0][0], None)
                if mode == "in_group":
                    self.assertLess(elapsed, 2.0)
                    # Wait briefly for PID 1 to reap the reparented zombie; a surviving child sleeps 30 s.
                    reap_by = time.time() + 2.0
                    alive = True
                    while time.time() < reap_by:
                        try:
                            os.kill(child_pid, 0)
                        except ProcessLookupError:
                            alive = False
                            break
                        time.sleep(0.05)
                    if alive:
                        os.kill(child_pid, signal.SIGKILL)
                    self.assertFalse(alive, f"descendant pid {child_pid} survived close()")
                else:
                    self.assertLess(elapsed, 4.0)
                    try:
                        os.kill(child_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_eof_to_reap_handoff_kills_redirected_in_group_child(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import colabrun
        child_pid_file = self.d / "redir_child.pid"
        leader_bin = self.d / "redir_cli"
        leader_bin.write_text(
            f"#!{sys.executable}\n"
            "import pathlib, subprocess, sys\n"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'],\n"
            "                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            f"pathlib.Path({str(child_pid_file)!r}).write_text(str(c.pid))\n"
        )
        leader_bin.chmod(leader_bin.stat().st_mode | stat.S_IEXEC)
        entered = threading.Event()
        release_gate = threading.Event()
        orig_exited = colabrun._leader_exited

        def gated(p):
            if not entered.is_set():
                entered.set()
                release_gate.wait(timeout=5.0)
            return orig_exited(p)

        colabrun._leader_exited = gated
        self.addCleanup(setattr, colabrun, "_leader_exited", orig_exited)
        c = colabrun.Colab()
        c.base = [str(leader_bin)]
        result = []
        t_run = threading.Thread(target=lambda: result.append(c.run([], 30)))
        t_run.start()
        self.assertTrue(entered.wait(timeout=5.0), "run() did not reach gated reap_lock handoff")
        t_close = threading.Thread(target=c.close)
        t_close.start()
        until = time.time() + 5.0
        while time.time() < until and (not c._active or not c._active[0]["kill"].is_set()):
            time.sleep(0.01)
        release_gate.set()
        t_run.join(timeout=5.0)
        t_close.join(timeout=5.0)
        self.assertFalse(t_run.is_alive())
        self.assertFalse(t_close.is_alive())
        self.assertEqual(result[0][0], None)
        child_pid = int(child_pid_file.read_text().strip())
        reap_by = time.time() + 2.0
        alive = True
        while time.time() < reap_by:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        if alive:
            os.kill(child_pid, signal.SIGKILL)
        self.assertFalse(alive, f"redirected in-group child {child_pid} survived EOF-to-reap close()")

    def test_foreground_exec_with_escaped_writer_exits_promptly_on_sigint(self):
        self.put("exec_plan", "escaped_writer\n")
        p = self.spawn([sys.executable, str(SCRIPT), "hold", "--session", "s1", "--job-pattern", "none-xyz",
                        "--status-file", str(self.status), "--log", str(self.d / "logs" / "hold.log"),
                        "--pull-dir", str(self.d / "pulled"), "--pull-log", "", "--lease", ""],
                       env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        pid_file = self.d / "exec.pid"
        esc_file = self.d / "escaped.pid"
        until = time.time() + 10
        while time.time() < until and not (pid_file.exists() and esc_file.exists()):
            time.sleep(0.05)
        self.assertTrue(pid_file.exists() and esc_file.exists())
        exec_pid = int(pid_file.read_text().strip())
        esc_pid = int(esc_file.read_text().strip())

        def kill_escaped():
            try:
                os.kill(esc_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        self.addCleanup(kill_escaped)
        began = time.time()
        os.kill(p.pid, signal.SIGINT)
        p.wait(timeout=3.0)
        elapsed = time.time() - began
        if p.stdout:
            p.stdout.close()
        if p.stderr:
            p.stderr.close()
        self.assertLess(elapsed, 2.5, "hold blocked on escaped stdout writer during SIGINT cleanup")
        reap_by = time.time() + 2.0
        alive = True
        while time.time() < reap_by:
            try:
                os.kill(exec_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        if alive:
            os.kill(exec_pid, signal.SIGKILL)
        self.assertFalse(alive, f"foreground exec pid {exec_pid} survived parent SIGINT")

    def test_selector_allocation_failure_cleans_up_child_and_registry(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import colabrun
        pid_file = self.d / "sel_child.pid"
        sleeper = self.d / "sel_cli"
        sleeper.write_text(
            f"#!{sys.executable}\n"
            "import os, pathlib, time\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
            "time.sleep(30)\n"
        )
        sleeper.chmod(sleeper.stat().st_mode | stat.S_IEXEC)
        orig_sel = colabrun.selectors.DefaultSelector

        def boom():
            until = time.time() + 2.0
            while time.time() < until and not pid_file.exists():
                time.sleep(0.01)
            raise OSError(24, "Too many open files")

        colabrun.selectors.DefaultSelector = boom
        self.addCleanup(setattr, colabrun.selectors, "DefaultSelector", orig_sel)
        c = colabrun.Colab()
        c.base = [str(sleeper)]
        with self.assertRaises(OSError):
            c.run([], 30)
        self.assertEqual(c._active, [])
        if pid_file.exists():
            child_pid = int(pid_file.read_text().strip())
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

    def test_leader_exited_ps_fallback_observes_exit_without_reaping(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import colabrun
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, start_new_session=True)
        self.addCleanup(lambda: (sleeper.kill(), sleeper.wait()) if sleeper.returncode is None else None)
        self.assertFalse(colabrun._leader_exited(sleeper, use_waitid=False))
        sleeper.kill()
        sleeper.wait()

        quick = subprocess.Popen([sys.executable, "-c", "pass"],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
        self.addCleanup(lambda: quick.wait() if quick.returncode is None else None)
        until = time.time() + 5.0
        while time.time() < until and not colabrun._leader_exited(quick, use_waitid=False):
            time.sleep(0.02)
        self.assertTrue(colabrun._leader_exited(quick, use_waitid=False))
        self.assertIsNone(quick.returncode)   # must NOT have been reaped
        self.assertEqual(quick.poll(), 0)

    def test_interrupt_after_wait_never_signals_reaped_pgid(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import colabrun
        ok_cli = self.d / "ok_cli"
        ok_cli.write_text(f"#!{sys.executable}\nprint('ok')\n")
        ok_cli.chmod(ok_cli.stat().st_mode | stat.S_IEXEC)
        c = colabrun.Colab()
        c.base = [str(ok_cli)]
        signals = []
        orig_killpg = colabrun.os.killpg
        orig_kill = colabrun.os.kill
        active_p = []

        def spy_killpg(pgid, sig):
            rc = active_p[0].returncode if active_p else None
            signals.append(("killpg", pgid, rc))
            if rc is not None:
                return   # do not actually signal a retired PGID
            return orig_killpg(pgid, sig)

        def spy_kill(pid, sig):
            rc = active_p[0].returncode if active_p else None
            signals.append(("kill", pid, rc))
            if rc is not None:
                return
            return orig_kill(pid, sig)

        colabrun.os.killpg = spy_killpg
        colabrun.os.kill = spy_kill
        self.addCleanup(setattr, colabrun.os, "killpg", orig_killpg)
        self.addCleanup(setattr, colabrun.os, "kill", orig_kill)

        fired = [False]

        def tracer(frame, event, arg):
            if frame.f_code.co_name == "run" and event == "line":
                p = frame.f_locals.get("p")
                if p is not None and not active_p:
                    active_p.append(p)
                if p is not None and p.returncode is not None and not fired[0]:
                    fired[0] = True
                    raise KeyboardInterrupt("injected right after wait()")
            return tracer

        sys.settrace(tracer)
        try:
            with self.assertRaises(KeyboardInterrupt):
                c.run([], 10)
        finally:
            sys.settrace(None)
        self.assertTrue(fired[0], "trace did not fire after wait()")
        self.assertEqual(c._active, [])
        post_reap = [s for s in signals if s[2] is not None]
        self.assertEqual(post_reap, [], f"signaled after reap: {post_reap}")

    def test_continuous_unterminated_output_triggers_no_line_watchdog(self):
        self.put("exec_plan", "partial_flood\n")
        driver = (
            "import sys, time; sys.path.insert(0, sys.argv[1]); import colabrun\n"
            "t0, real_time = time.time(), time.time\n"
            "colabrun.time.time = lambda: t0 + (real_time() - t0) * 60.0\n"
            "sys.exit(colabrun.main(sys.argv[2:]))\n"
        )
        began = time.time()
        r = subprocess.run([sys.executable, "-B", "-c", driver, str(ROOT / "scripts"), "hold", "--session", "s1",
                            "--job-pattern", "none-xyz", "--status-file", str(self.status),
                            "--log", str(self.d / "logs" / "hold.log"), "--pull-dir", str(self.d / "pulled"),
                            "--pull-log", "", "--lease", "", "--interval", "0.1", "--silence", "0.2",
                            "--slice-lines", "1", "--reattach", "0", "--drop-limit", "1"],
                           env=self.env, text=True, capture_output=True, timeout=30)
        elapsed = time.time() - began
        self.assertEqual(r.returncode, 3, r.stderr + self.log())
        self.assertLess(elapsed, 4.0, "no-line watchdog waited for flood EOF instead of killing exec")
        self.assertIn("exec killed", self.log())

    def test_example_wrapper_refusal_preserves_existing_session(self):
        self.put("sessions.json", '["existing-s1"]')
        md = (ROOT / "references" / "examples.md").read_text()
        m = re.search(r"## 3\. End-to-end host wrapper pattern.*?```bash\n(.*?)\n```", md, re.S)
        self.assertIsNotNone(m)
        script = m.group(1)
        script = script.replace("SKILL=/path/to/colab-run", f"SKILL={ROOT}")
        script = script.replace("RUN_DIR=runs/exp-20261130-1800", f"RUN_DIR={self.d / 'run'}")
        script = script.replace("SESSION=exp-auto-20261130-1800", "SESSION=existing-s1")
        script = script.replace("COMMIT=$(git rev-parse HEAD)", "COMMIT=deadbeef")
        wrapper = self.d / "wrapper.sh"
        wrapper.write_text(script + "\n")
        r = subprocess.run(["bash", str(wrapper)], env=self.env, text=True, capture_output=True, timeout=30)
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertEqual(self.calls("stop"), [])
        self.assertEqual(self.names(), ["existing-s1"])


class PullLoop(VmCase):
    def test_second_pull_loop_is_refused_and_a_stale_lock_is_taken_over(self):
        self.out.mkdir()
        self.pull_loop()
        time.sleep(1)
        self.assertEqual(self.pull_loop().wait(timeout=10), 1)
        other = self.vm / "pulls2"
        (other / ".loop.lock").mkdir(parents=True)
        (other / ".loop.lock" / "pid").write_text("999999\n")
        self.status.write_text("completed")
        third = self.pull_loop(CR_PULL_DIR=str(other), CR_PULL_LOG=str(self.vm / "pull2.log"))
        self.assertEqual(third.wait(timeout=10), 0)
        self.assertTrue((self.vm / "pull2.log").read_text().strip().endswith(" final"))

    def test_a_lock_with_no_pid_yet_is_not_taken_at_once(self):
        self.out.mkdir()
        lock = self.vm / "pulls" / ".loop.lock"
        lock.mkdir(parents=True)   # a first loop has made the lock and not yet written its pid
        second = self.pull_loop()
        time.sleep(1)
        (lock / "pid").write_text(f"{os.getpid()}\n")
        self.assertEqual(second.wait(timeout=10), 1)
        self.assertTrue(lock.exists())

    def test_pruning_keeps_the_newest_and_the_final_archive(self):
        self.out.mkdir()
        (self.out / "rows.jsonl").write_text("{}\n")
        loop = self.pull_loop(CR_PULL_KEEP="1")
        time.sleep(3.5)
        self.status.write_text("completed")
        self.assertEqual(loop.wait(timeout=15), 0)
        rows = (self.vm / "pull.log").read_text().splitlines()
        self.assertGreaterEqual(len(rows), 3)
        self.assertEqual([p.name for p in (self.vm / "pulls").glob("pull-*.tar.gz")], [rows[-1].split()[2]])
        self.assertEqual(sorted(r.split()[2] for r in rows), [r.split()[2] for r in rows])   # name order is age order

    def test_missing_output_folder_at_the_end_is_a_failure_not_an_empty_final(self):
        self.status.parent.mkdir()
        self.status.write_text("completed")
        loop = self.pull_loop(CR_OUT=str(self.vm / "never-made"))
        self.assertEqual(loop.wait(timeout=15), 1)
        self.assertFalse((self.vm / "pull.log").exists())

    def test_tar_error_diagnostics_are_logged(self):
        self.out.mkdir()
        fake_bin = self.d / "fakebin"
        fake_bin.mkdir()
        fake_tar = fake_bin / "tar"
        fake_tar.write_text("#!/bin/sh\necho 'tar: No space left on device' >&2\nexit 2\n")
        fake_tar.chmod(fake_tar.stat().st_mode | stat.S_IEXEC)
        self.status.write_text("completed")
        loop = self.pull_loop(CR_PULL_STEP="1", PATH=f"{fake_bin}:{os.environ.get('PATH', '')}")
        self.assertEqual(loop.wait(timeout=15), 1)
        err_log = (self.vm / "pull.log.err").read_text()
        self.assertIn("tar status 2", err_log)
        self.assertIn("No space left on device", err_log)


class Deadline(VmCase):
    """scripts/vm_deadline.py against a local stand-in for the runtime's management address."""

    def setUp(self):
        super().setUp()
        posts, answers = [], []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                posts.append((self.path, time.time()))
                code = answers.pop(0) if answers else 200
                self.send_response(code)
                if code == 302:
                    self.send_header("Location", "/elsewhere")
                self.end_headers()

            def do_GET(self):
                posts.append(("GET " + self.path, time.time()))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.posts, self.answers = posts, answers
        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def deadline(self, **env):
        base = dict(TBE_RUNTIME_ADDR=f"127.0.0.1:{self.server.server_port}", CR_DEADLINE_MINUTES="5",
                    CR_HOST_GONE_MINUTES="0", CR_LEASE=str(self.vm / "lease"),
                    CR_DEADLINE_LOG=str(self.vm / "deadline.log"), CR_DEADLINE_STEP="0.2", CR_DEADLINE_RETRY="0.3")
        return self.spawn([sys.executable, str(ROOT / "scripts" / "vm_deadline.py")], env={**os.environ, **base, **env},
                          stdout=subprocess.DEVNULL)

    def dlog(self):
        return (self.vm / "deadline.log").read_text()

    def test_the_hard_deadline_unassigns_once(self):
        p = self.deadline(CR_DEADLINE_MINUTES="0.02")
        self.assertEqual(p.wait(timeout=15), 0)
        self.assertEqual([path for path, _ in self.posts], ["/unassign"])
        self.assertIn("deadline of 0.02 minutes reached", self.dlog())

    def test_nothing_is_sent_before_a_limit(self):
        p = self.deadline(CR_HOST_GONE_MINUTES="5")
        time.sleep(2)
        self.assertIsNone(p.poll())
        self.assertEqual(self.posts, [])
        self.assertIn("ARMED", self.dlog())

    def test_a_host_that_stops_renewing_the_lease_is_gone(self):
        beat = self.vm / "lease"
        p = self.deadline(CR_HOST_GONE_MINUTES="0.03")   # 1.8 s
        until = time.time() + 4
        while time.time() < until:   # an attached host: well past the limit, nothing is sent
            beat.touch()
            time.sleep(0.2)
        self.assertEqual(self.posts, [])
        self.assertEqual(p.wait(timeout=15), 0)
        self.assertEqual(len(self.posts), 1)
        self.assertGreaterEqual(self.posts[0][1] - until, 1.0)
        self.assertIn("host lease not renewed", self.dlog())

    def test_a_renewal_is_a_change_of_the_lease_whatever_date_it_carries(self):
        beat = self.vm / "lease"
        beat.touch()
        p = self.deadline(CR_HOST_GONE_MINUTES="0.03")
        until, n = time.time() + 4, 0
        while time.time() < until:   # an attached host whose dates are an hour behind: nothing is sent
            n += 1
            os.utime(beat, (time.time() - 3600 + n, time.time() - 3600 + n))
            time.sleep(0.2)
        self.assertEqual(self.posts, [])
        os.utime(beat, (time.time() + 3600, time.time() + 3600))   # a last date in the future holds nothing off
        self.assertEqual(p.wait(timeout=15), 0)
        self.assertEqual(len(self.posts), 1)

    def test_hold_keeps_the_lease_through_a_slow_final_download(self):
        self.out.mkdir()
        (self.vm / "pulls").mkdir()
        (self.vm / "pulls" / "pull-x-1.tar.gz").write_bytes(b"whole")
        self.put("vm/pull.log", f"PULL t pull-x-1.tar.gz {hashlib.sha256(b'whole').hexdigest()} bytes=5 final\n")
        self.status.write_text("completed")
        self.put("download_plan", "slow\n")
        p = self.deadline(CR_HOST_GONE_MINUTES="0.03")   # 1.8 s, less than the 4 s download
        r = self.hold()
        self.assertEqual(r.returncode, 0, r.stderr + self.log())
        self.assertEqual(self.posts, [])   # the host was there all along
        self.assertEqual(p.wait(timeout=15), 0)   # and once hold has ended, it is gone
        self.assertEqual(len(self.posts), 1)

    def test_what_the_vm_prints_is_not_a_lease(self):
        self.job("jobmark-96", 4)
        self.pull_loop()
        p = self.deadline(CR_HOST_GONE_MINUTES="0.03")
        r = self.hold("--lease", "", pattern="jobmark-96")   # keepalive lines flow, the host renews nothing
        self.assertEqual(r.returncode, 0, r.stderr + self.log())
        self.assertEqual(len(self.posts), 1)
        self.assertLess(self.posts[0][1], time.time() - 1.5)   # it fired while hold was still attached
        self.assertEqual(p.wait(timeout=15), 0)

    def test_a_host_that_never_attached_is_gone_too(self):
        p = self.deadline(CR_HOST_GONE_MINUTES="0.02")
        self.assertEqual(p.wait(timeout=15), 0)
        self.assertEqual(len(self.posts), 1)

    def test_a_refused_request_is_sent_again(self):
        self.answers[:] = [500, 500]
        p = self.deadline(CR_DEADLINE_MINUTES="0.02")
        self.assertEqual(p.wait(timeout=15), 0)
        self.assertEqual(len(self.posts), 3)

    def test_a_redirect_is_not_followed_and_not_a_success(self):
        self.answers[:] = [302]
        p = self.deadline(CR_DEADLINE_MINUTES="0.02")
        self.assertEqual(p.wait(timeout=15), 0)
        self.assertEqual([path for path, _ in self.posts], ["/unassign", "/unassign"])

    def test_it_does_not_arm_without_an_address_or_with_bad_numbers(self):
        for env in (dict(TBE_RUNTIME_ADDR="evil.example/x?"), dict(TBE_RUNTIME_ADDR="127.0.0.1:notaport"),
                    dict(TBE_RUNTIME_ADDR="127.0.0.1"), dict(TBE_RUNTIME_ADDR="127.0.0.1:70000"),
                    dict(CR_DEADLINE_MINUTES="nan"),
                    dict(CR_DEADLINE_MINUTES="0"), dict(CR_DEADLINE_MINUTES=""), dict(CR_HOST_GONE_MINUTES="-1")):
            with self.subTest(env):
                self.assertEqual(self.deadline(**env).wait(timeout=15), 1)
                self.assertIn("REFUSED", self.dlog())
        if not os.path.isdir("/proc"):   # where another process could lend the address, an empty one is not final
            self.assertEqual(self.deadline(TBE_RUNTIME_ADDR="").wait(timeout=15), 1)
        self.assertEqual(self.posts, [])

    def test_second_concurrent_deadline_is_refused_and_lock_releases_on_exit(self):
        first = self.deadline(CR_DEADLINE_MINUTES="5")
        deadline_t = time.time() + 5
        while time.time() < deadline_t and (not (self.vm / "deadline.log").exists() or "ARMED" not in self.dlog()):
            time.sleep(0.1)
        self.assertIn("ARMED", self.dlog())
        second = self.deadline(CR_DEADLINE_MINUTES="5")
        self.assertEqual(second.wait(timeout=15), 1)
        self.assertIn("already armed", self.dlog())
        first.kill()
        first.wait(timeout=5)
        third = self.deadline(CR_DEADLINE_MINUTES="0.02")
        self.assertEqual(third.wait(timeout=15), 0)
        self.assertEqual(len(self.posts), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
