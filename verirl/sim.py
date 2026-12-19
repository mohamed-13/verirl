"""Compile + simulate a candidate TopModule against RefModule (own work).

Statuses: no_code, cheat, compile_error, timeout, runtime_error, fail, pass.
"""
import os
import random
import re
import shutil
import subprocess
import tempfile

IVERILOG = os.environ.get("IVERILOG", "iverilog")
VVP = os.environ.get("VVP", "vvp")
YOSYS = os.environ.get("YOSYS", "yosys")
COMPILE_FLAGS = ["-Wall", "-Winfloop", "-Wno-timescale", "-g2012", "-s", "tb"]

_MISMATCH = re.compile(r"^Mismatches: (\d+) in (\d+) samples\s*$", re.M)
_ALLOWED_SYS = {"signed", "unsigned", "clog2", "bits"}
_SYS = re.compile(r"\$(\w+)")
_FORBIDDEN_NAMES = re.compile(r"\b(RefModule|stimulus_gen|tb)\b")
_INITIAL = re.compile(r"\binitial\b")
_DELAY = re.compile(r"#\s*\d")


def strip_comments(code):
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    return re.sub(r"//[^\n]*", "", code)


def cheat_reason(code):
    """Reasons a candidate is rejected in strict (training) mode."""
    c = strip_comments(code)
    if _FORBIDDEN_NAMES.search(c):
        return "uses testbench/reference names"
    bad = [s for s in _SYS.findall(c) if s not in _ALLOWED_SYS]
    if bad:
        return "system task $" + bad[0]
    if _INITIAL.search(c):
        return "initial block"
    if _DELAY.search(c):
        return "delay"
    return None


def _run(cmd, cwd, timeout):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def run_sim(code, ref_sv, test_sv, strict=True, seed=None, compile_timeout=30, sim_timeout=20,
            keep_log_chars=2000):
    res = dict(status=None, mismatches=None, samples=None, log="", cheat=None)
    if not code:
        res["status"] = "no_code"
        return res
    reason = cheat_reason(code)
    res["cheat"] = reason
    if strict and reason:
        res["status"] = "cheat"
        return res
    d = tempfile.mkdtemp(prefix="verirl_")
    try:
        for name, txt in (("test.sv", test_sv), ("TopModule.sv", code), ("ref.sv", ref_sv)):
            with open(os.path.join(d, name), "w") as f:
                f.write(txt)
        try:
            c = _run([IVERILOG, *COMPILE_FLAGS, "-o", "sim", "test.sv", "TopModule.sv", "ref.sv"], d, compile_timeout)
        except subprocess.TimeoutExpired:
            res["status"] = "compile_error"
            res["log"] = "compile timeout"
            return res
        if c.returncode != 0 or not os.path.exists(os.path.join(d, "sim")):
            res["status"] = "compile_error"
            res["log"] = (c.stdout + c.stderr)[-keep_log_chars:]
            return res
        seed = random.randrange(1, 2 ** 31 - 1) if seed is None else seed
        try:
            r = _run([VVP, "-n", "sim", f"+seed={seed}"], d, sim_timeout)
        except subprocess.TimeoutExpired:
            res["status"] = "timeout"
            return res
        out = r.stdout + r.stderr
        res["log"] = out[-keep_log_chars:]
        if "TIMEOUT" in out:
            res["status"] = "timeout"
            return res
        m = _MISMATCH.findall(out)
        if len(m) != 1:
            res["status"] = "runtime_error"
            return res
        mism, samples = int(m[0][0]), int(m[0][1])
        res["mismatches"], res["samples"] = mism, samples
        res["status"] = "pass" if (mism == 0 and samples > 0) else "fail"
        return res
    finally:
        shutil.rmtree(d, ignore_errors=True)


def synth_ok(code, timeout=60):
    """True if Yosys can synthesize TopModule (rejects non-hardware code)."""
    d = tempfile.mkdtemp(prefix="verirl_ys_")
    try:
        with open(os.path.join(d, "TopModule.sv"), "w") as f:
            f.write(code)
        try:
            r = _run([YOSYS, "-q", "-p", "read_verilog -sv TopModule.sv; synth -top TopModule"], d, timeout)
        except subprocess.TimeoutExpired:
            return False
        return r.returncode == 0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def cell_count(code, timeout=60):
    """Number of cells after generic synthesis (for the optional area experiment)."""
    d = tempfile.mkdtemp(prefix="verirl_ys_")
    try:
        with open(os.path.join(d, "TopModule.sv"), "w") as f:
            f.write(code)
        r = _run([YOSYS, "-p", "read_verilog -sv TopModule.sv; synth -top TopModule; stat"], d, timeout)
        m = re.findall(r"Number of cells:\s+(\d+)", r.stdout)
        return int(m[-1]) if (r.returncode == 0 and m) else None
    finally:
        shutil.rmtree(d, ignore_errors=True)
