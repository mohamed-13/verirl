"""Automatic testbench generator (own work).

Given a port list, emits a self-checking SystemVerilog testbench `tb` that
instantiates RefModule and TopModule side by side, drives random inputs
(fresh each run via +seed=N), and prints exactly one line:

    Mismatches: <errors> in <samples> samples

which is the same pass/fail line VerilogEval's testbenches print, so one
parser handles both.

Port dict keys: name, dir ('input'/'output'), width, and for inputs optional
'p1' (probability a 1-bit input is 1) and 'role' ('clock' / 'reset').
"""


def _rng(p):
    return f"[{p['width'] - 1}:0] " if p["width"] > 1 else ""


def _rand_expr(p):
    w = p["width"]
    if w == 1 and "p1" in p:
        thr = max(1, min(255, int(round(p["p1"] * 256))))
        return f"((($random(seed) & 255) < {thr}) ? 1'b1 : 1'b0)"
    n = (w + 31) // 32
    if n == 1:
        return "$random(seed)"
    return "{" + ", ".join(["$random(seed)"] * n) + "}"


def make_testbench(ports, clock=None, reset=None, reset_active_high=True,
                   reset_p=0.05, n=200):
    ins = [p for p in ports if p["dir"] == "input" and p["name"] != clock]
    outs = [p for p in ports if p["dir"] == "output"]
    assert outs, "module needs at least one output"

    L = ["`timescale 1ns/1ps", "module tb;"]
    if clock:
        L.append(f"  reg {clock} = 1'b0;")
        L.append(f"  always #5 {clock} = ~{clock};")
    for p in ins:
        L.append(f"  reg {_rng(p)}{p['name']};")
    for p in outs:
        L.append(f"  wire {_rng(p)}{p['name']}_ref;")
        L.append(f"  wire {_rng(p)}{p['name']}_dut;")

    in_conns = ([f".{clock}({clock})"] if clock else []) + [f".{p['name']}({p['name']})" for p in ins]
    ref_conns = ", ".join(in_conns + [f".{p['name']}({p['name']}_ref)" for p in outs])
    dut_conns = ", ".join(in_conns + [f".{p['name']}({p['name']}_dut)" for p in outs])
    L.append(f"  RefModule ref_i ({ref_conns});")
    L.append(f"  TopModule dut_i ({dut_conns});")

    L.append("  integer errors = 0;")
    L.append("  integer samples = 0;")
    L.append("  integer i;")
    L.append("  integer seed;")

    refcat = "{" + ", ".join(p["name"] + "_ref" for p in outs) + "}"
    dutcat = "{" + ", ".join(p["name"] + "_dut" for p in outs) + "}"
    # X in the reference matches anything; X in the DUT only matches X (VerilogEval rule).
    L.append("  task check;")
    L.append("    begin")
    L.append("      samples = samples + 1;")
    L.append(f"      if (({refcat} ^ {dutcat} ^ {refcat}) !== {refcat}) errors = errors + 1;")
    L.append("    end")
    L.append("  endtask")

    act = "1'b1" if reset_active_high else "1'b0"
    inact = "1'b0" if reset_active_high else "1'b1"
    L.append("  task randomize_inputs;")
    L.append("    begin")
    for p in ins:
        if reset and p["name"] == reset:
            thr = max(1, int(round(reset_p * 256)))
            L.append(f"      {p['name']} = (($random(seed) & 255) < {thr}) ? {act} : {inact};")
        else:
            L.append(f"      {p['name']} = {_rand_expr(p)};")
    L.append("    end")
    L.append("  endtask")

    L.append("  initial begin")
    L.append('    if (!$value$plusargs("seed=%d", seed)) seed = 1;')
    L.append("    randomize_inputs;")
    if clock:
        if reset:
            L.append(f"    {reset} = {act};")
        L.append(f"    @(posedge {clock});")
        L.append(f"    @(posedge {clock});")
        L.append(f"    for (i = 0; i < {n}; i = i + 1) begin")
        L.append(f"      @(negedge {clock});")
        L.append("      randomize_inputs;")
        L.append("      #1 check;")
        L.append(f"      @(posedge {clock});")
        L.append("      #1 check;")
        L.append("    end")
    else:
        L.append(f"    for (i = 0; i < {n}; i = i + 1) begin")
        L.append("      randomize_inputs;")
        L.append("      #2 check;")
        L.append("      #3;")
        L.append("    end")
    L.append('    $display("Mismatches: %0d in %0d samples", errors, samples);')
    L.append("    $finish;")
    L.append("  end")
    L.append("endmodule")
    return "\n".join(L) + "\n"
