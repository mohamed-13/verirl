"""Parameterized training-problem generator (own work).

Each family samples parameters and returns a problem with a plain-English
spec (VerilogEval-style wording), a correct reference RefModule, and an
auto-generated testbench. Difficulty: 1 = simple combinational, 2 = harder
combinational / simple sequential, 3 = FSM-like sequential.
"""
import random

from .tbgen import make_testbench

HEADER = ("I would like you to implement a module named TopModule with the following\n"
          "interface. All input and output ports are one bit unless otherwise\n"
          "specified.\n\n")


def I(name, width=1, **kw):
    return dict(name=name, dir="input", width=width, **kw)


def O(name, width=1):
    return dict(name=name, dir="output", width=width)


def port_lines(ports):
    out = []
    for p in ports:
        s = f" - {p['dir']:<6} {p['name']}"
        if p["width"] > 1:
            s += f" ({p['width']} bits)"
        out.append(s)
    return "\n".join(out)


def header(ports, regs=()):
    items = []
    for p in ports:
        r = f"[{p['width'] - 1}:0] " if p["width"] > 1 else ""
        kind = "output reg" if (p["dir"] == "output" and p["name"] in regs) else p["dir"]
        items.append(f"  {kind} {r}{p['name']}")
    return "module RefModule (\n" + ",\n".join(items) + "\n);\n"


def clog2(x):
    return max(1, (x - 1).bit_length())


# ---------------------------------------------------------------- reset helper

def pick_reset(rng, allow_async=True):
    """Returns (name, active_high, is_async, sentence)."""
    kind = rng.choice(["sync_h", "sync_l", "async_h", "async_l"] if allow_async else ["sync_h", "sync_l"])
    if kind == "sync_h":
        return "reset", True, False, "reset is an active-high synchronous reset"
    if kind == "sync_l":
        return "resetn", False, False, "resetn is an active-low synchronous reset"
    if kind == "async_h":
        return "areset", True, True, "areset is an active-high asynchronous reset"
    return "aresetn", False, True, "aresetn is an active-low asynchronous reset"


def always_ff(rst, act_high, is_async):
    if is_async:
        edge = "posedge" if act_high else "negedge"
        return f"always @(posedge clk or {edge} {rst})"
    return "always @(posedge clk)"


def rst_cond(rst, act_high):
    return rst if act_high else f"!{rst}"


# ------------------------------------------------------------ combinational

def fam_mux(rng):
    n = rng.choice([2, 4])
    w = rng.choice([1, 4, 8, 16])
    names = ["a", "b", "c", "d"][:n]
    selw = 1 if n == 2 else 2
    ports = [I(x, w) for x in names] + [I("sel", selw), O("out", w)]
    desc = (f"The module should implement a {n}-to-1 multiplexer. "
            + "; ".join(f"when sel is {i}, out should be {names[i]}" for i in range(n)) + ".")
    if n == 2:
        body = header(ports) + "  assign out = sel ? b : a;\nendmodule\n"
    else:
        body = (header(ports, regs={"out"}) + "  always @(*) begin\n    case (sel)\n"
                + "".join(f"      2'd{i}: out = {names[i]};\n" for i in range(n))
                + "    endcase\n  end\nendmodule\n")
    return dict(family="mux", difficulty=1, ports=ports, desc=desc, ref=body,
                key=(n, w))


def fam_decoder(rng):
    n = rng.choice([2, 3, 4])
    en = rng.random() < 0.5
    m = 2 ** n
    ports = [I("in", n)] + ([I("en", p1=0.8)] if en else []) + [O("out", m)]
    desc = f"The module should implement a {n}-to-{m} decoder: out[i] should be 1 if and only if in equals i"
    if en:
        desc += " and en is 1. When en is 0, out should be all zeros."
        expr = f"en ? ({m}'d1 << in) : {m}'d0"
    else:
        desc += "."
        expr = f"{m}'d1 << in"
    body = header(ports) + f"  assign out = {expr};\nendmodule\n"
    return dict(family="decoder", difficulty=1, ports=ports, desc=desc, ref=body, key=(n, en))


def fam_addsub(rng):
    w = rng.choice([4, 8, 16])
    if rng.random() < 0.5:
        ports = [I("a", w), I("b", w), I("cin"), O("sum", w), O("cout")]
        desc = (f"The module should add the unsigned numbers a, b and cin. sum should be "
                f"the lower {w} bits of the result and cout the carry out.")
        body = header(ports) + "  assign {cout, sum} = a + b + cin;\nendmodule\n"
        key = ("add", w)
    else:
        ports = [I("a", w), I("b", w), O("diff", w), O("borrow")]
        desc = (f"The module should compute diff = a - b modulo 2^{w}, treating a and b as "
                f"unsigned numbers. borrow should be 1 if and only if a is less than b.")
        body = header(ports) + "  assign diff = a - b;\n  assign borrow = (a < b);\nendmodule\n"
        key = ("sub", w)
    return dict(family="addsub", difficulty=2, ports=ports, desc=desc, ref=body, key=key)


def fam_compare(rng):
    w = rng.choice([4, 8, 16])
    signed = rng.random() < 0.5
    ports = [I("a", w), I("b", w), O("eq"), O("gt"), O("lt")]
    kind = "signed two's complement" if signed else "unsigned"
    desc = (f"The module should compare a and b as {kind} numbers. eq should be 1 if a equals b, "
            f"gt should be 1 if a is greater than b, and lt should be 1 if a is less than b.")
    if signed:
        body = (header(ports) + "  assign eq = (a == b);\n"
                "  assign gt = ($signed(a) > $signed(b));\n"
                "  assign lt = ($signed(a) < $signed(b));\nendmodule\n")
    else:
        body = header(ports) + "  assign eq = (a == b);\n  assign gt = (a > b);\n  assign lt = (a < b);\nendmodule\n"
    return dict(family="compare", difficulty=2, ports=ports, desc=desc, ref=body, key=(w, signed))


def fam_popcount(rng):
    w = rng.choice([3, 4, 7, 8, 16])
    ow = w.bit_length()
    ports = [I("in", w), O("out", ow)]
    desc = "The module should output the number of bits of in that are 1 (a population count)."
    body = (header(ports, regs={"out"}) + "  integer i;\n  always @(*) begin\n    out = 0;\n"
            f"    for (i = 0; i < {w}; i = i + 1) out = out + in[i];\n  end\nendmodule\n")
    return dict(family="popcount", difficulty=1, ports=ports, desc=desc, ref=body, key=(w,))


def fam_parity(rng):
    w = rng.choice([2, 4, 8, 9, 16])
    odd = rng.random() < 0.5
    ports = [I("in", w), O("out")]
    if odd:
        desc = "The module should set out to 1 if and only if the number of 1 bits in in is odd."
        expr = "^in"
    else:
        desc = "The module should set out to 1 if and only if the number of 1 bits in in is even."
        expr = "~^in"
    body = header(ports) + f"  assign out = {expr};\nendmodule\n"
    return dict(family="parity", difficulty=1, ports=ports, desc=desc, ref=body, key=(w, odd))


def fam_prienc(rng):
    w = rng.choice([4, 8, 16])
    high = rng.random() < 0.5
    pw = clog2(w)
    ports = [I("in", w), O("pos", pw), O("valid")]
    which = "most" if high else "least"
    desc = (f"The module should implement a priority encoder. pos should be the index of the "
            f"{which} significant bit of in that is 1, and valid should be 1 if any bit of in is 1. "
            f"If in is zero, pos should be 0 and valid should be 0.")
    loop = (f"for (i = 0; i < {w}; i = i + 1)" if high else f"for (i = {w - 1}; i >= 0; i = i - 1)")
    body = (header(ports, regs={"pos", "valid"}) + "  integer i;\n  always @(*) begin\n"
            "    pos = 0;\n    valid = 1'b0;\n"
            f"    {loop}\n      if (in[i]) begin\n        pos = i;\n        valid = 1'b1;\n      end\n"
            "  end\nendmodule\n")
    return dict(family="prienc", difficulty=2, ports=ports, desc=desc, ref=body, key=(w, high))


def fam_bitops(rng):
    w = rng.choice([4, 8, 16, 32])
    if rng.random() < 0.5:
        ports = [I("in", w), O("out_and"), O("out_or"), O("out_xor")]
        desc = ("The module should output the AND of all bits of in on out_and, the OR of all bits "
                "on out_or, and the XOR of all bits on out_xor.")
        body = header(ports) + "  assign out_and = &in;\n  assign out_or = |in;\n  assign out_xor = ^in;\nendmodule\n"
        key = ("reduce", w)
    else:
        ports = [I("in", w), O("out", w)]
        desc = (f"The module should reverse the bit order of in: out[i] should equal in[{w - 1}-i] "
                f"for every i.")
        body = (header(ports, regs={"out"}) + "  integer i;\n  always @(*) begin\n"
                f"    for (i = 0; i < {w}; i = i + 1) out[i] = in[{w - 1} - i];\n  end\nendmodule\n")
        key = ("reverse", w)
    return dict(family="bitops", difficulty=1, ports=ports, desc=desc, ref=body, key=key)


ALU_OPS = {
    "add": ("a + b (modulo 2^W)", "a + b"),
    "sub": ("a - b (modulo 2^W)", "a - b"),
    "and": ("the bitwise AND of a and b", "a & b"),
    "or": ("the bitwise OR of a and b", "a | b"),
    "xor": ("the bitwise XOR of a and b", "a ^ b"),
    "nor": ("the bitwise NOR of a and b", "~(a | b)"),
}


def fam_alu(rng):
    w = rng.choice([4, 8, 16])
    ops = rng.sample(list(ALU_OPS), 4)
    ports = [I("a", w), I("b", w), I("op", 2), O("y", w), O("zero")]
    parts = [f"when op is {i}, y = {ALU_OPS[o][0].replace('W', str(w))}" for i, o in enumerate(ops)]
    desc = ("The module should implement a small ALU. " + "; ".join(parts)
            + ". zero should be 1 if and only if y is all zeros.")
    body = (header(ports, regs={"y"}) + "  always @(*) begin\n    case (op)\n"
            + "".join(f"      2'd{i}: y = {ALU_OPS[o][1]};\n" for i, o in enumerate(ops))
            + "    endcase\n  end\n  assign zero = (y == 0);\nendmodule\n")
    return dict(family="alu", difficulty=3, ports=ports, desc=desc, ref=body, key=(w, tuple(ops)))


def fam_shifter(rng):
    w = rng.choice([8, 16])
    aw = clog2(w)
    mode = rng.choice(["shl", "shr", "sra", "rotl", "rotr"])
    ports = [I("in", w), I("amt", aw), O("out", w)]
    descs = {
        "shl": "shift in left by amt bit positions, filling with zeros",
        "shr": "shift in right by amt bit positions (logical shift, filling with zeros)",
        "sra": "shift in right by amt bit positions (arithmetic shift, filling with copies of the sign bit in[%d])" % (w - 1),
        "rotl": "rotate in left by amt bit positions (bits shifted out on the left re-enter on the right)",
        "rotr": "rotate in right by amt bit positions (bits shifted out on the right re-enter on the left)",
    }
    desc = f"The module should {descs[mode]}, and output the result on out."
    if mode == "shl":
        b = "  assign out = in << amt;\n"
    elif mode == "shr":
        b = "  assign out = in >> amt;\n"
    elif mode == "sra":
        b = f"  wire signed [{w - 1}:0] s = in;\n  assign out = s >>> amt;\n"
    elif mode == "rotl":
        b = f"  wire [{2 * w - 1}:0] d = {{in, in}} << amt;\n  assign out = d[{2 * w - 1}:{w}];\n"
    else:
        b = f"  wire [{2 * w - 1}:0] d = {{in, in}} >> amt;\n  assign out = d[{w - 1}:0];\n"
    body = header(ports) + b + "endmodule\n"
    return dict(family="shifter", difficulty=2, ports=ports, desc=desc, ref=body, key=(w, mode))


# ------------------------------------------------------------- sequential

CLK_SENT = "All sequential logic is triggered on the positive edge of clk."


def fam_register(rng):
    w = rng.choice([1, 4, 8, 16])
    rst, ah, asy, rs = pick_reset(rng)
    en = rng.random() < 0.6
    rv = rng.randrange(2 ** w) if rng.random() < 0.5 else 0
    ports = [I("clk", role="clock"), I(rst, role="reset")] + ([I("en", p1=0.7)] if en else []) + [I("d", w), O("q", w)]
    desc = (f"The module should implement a {w}-bit register. {CLK_SENT} {rs[0].upper() + rs[1:]}, which sets q to {rv}. "
            + ("Otherwise, when en is 1, q should load d; when en is 0, q keeps its value." if en
               else "Otherwise, q should load d on every clock edge."))
    load = "else if (en) q <= d;" if en else "else q <= d;"
    body = (header(ports, regs={"q"}) + f"  {always_ff(rst, ah, asy)} begin\n"
            f"    if ({rst_cond(rst, ah)}) q <= {w}'d{rv};\n    {load}\n  end\nendmodule\n")
    return dict(family="register", difficulty=1, ports=ports, desc=desc, ref=body,
                clock="clk", reset=rst, reset_ah=ah, key=(w, rst, en, rv))


def fam_counter(rng):
    w = rng.choice([3, 4, 8])
    rst, ah, asy, rs = pick_reset(rng)
    up = rng.random() < 0.6
    en = rng.random() < 0.5
    mod = None
    if rng.random() < 0.5:
        mod = rng.randrange(3, 2 ** w) if w < 8 else rng.randrange(20, 251)
    ports = [I("clk", role="clock"), I(rst, role="reset")] + ([I("en", p1=0.7)] if en else []) + [O("q", w)]
    if mod:
        rng_txt = (f"counts up from 0 to {mod - 1} and then wraps back to 0" if up
                   else f"counts down from {mod - 1} to 0 and then wraps back to {mod - 1}")
        step = (f"(q == {w}'d{mod - 1}) ? {w}'d0 : q + 1'b1" if up
                else f"(q == {w}'d0) ? {w}'d{mod - 1} : q - 1'b1")
    else:
        rng_txt = f"counts {'up' if up else 'down'} by one, wrapping around naturally at {w} bits"
        step = "q + 1'b1" if up else "q - 1'b1"
    desc = (f"The module should implement a {w}-bit counter that {rng_txt}. {CLK_SENT} "
            f"{rs[0].upper() + rs[1:]}, which sets q to 0. "
            + ("The counter only changes when en is 1; when en is 0 it holds its value." if en
               else "The counter changes on every clock edge."))
    upd = f"else if (en) q <= {step};" if en else f"else q <= {step};"
    body = (header(ports, regs={"q"}) + f"  {always_ff(rst, ah, asy)} begin\n"
            f"    if ({rst_cond(rst, ah)}) q <= {w}'d0;\n    {upd}\n  end\nendmodule\n")
    return dict(family="counter", difficulty=2, ports=ports, desc=desc, ref=body,
                clock="clk", reset=rst, reset_ah=ah, key=(w, rst, up, en, mod))


def fam_shiftreg(rng):
    w = rng.choice([4, 8, 16])
    left = rng.random() < 0.5
    load = rng.random() < 0.5
    ports = [I("clk", role="clock"), I("reset", role="reset")] + ([I("load", p1=0.15), I("d", w)] if load else []) + [I("sin"), O("q", w)]
    if left:
        dir_txt = f"shift q left by one bit each clock edge, with sin entering at q[0] (q[{w - 1}] is discarded)"
        sh = f"{{q[{w - 2}:0], sin}}"
    else:
        dir_txt = f"shift q right by one bit each clock edge, with sin entering at q[{w - 1}] (q[0] is discarded)"
        sh = f"{{sin, q[{w - 1}:1]}}"
    desc = (f"The module should implement a {w}-bit shift register. {CLK_SENT} reset is an active-high "
            f"synchronous reset that sets q to 0. "
            + ("Otherwise, if load is 1, q should load d. Otherwise, the module should " if load
               else "Otherwise, the module should ") + dir_txt + ".")
    lines = "    if (reset) q <= 0;\n"
    if load:
        lines += "    else if (load) q <= d;\n"
    lines += f"    else q <= {sh};\n"
    body = header(ports, regs={"q"}) + "  always @(posedge clk) begin\n" + lines + "  end\nendmodule\n"
    return dict(family="shiftreg", difficulty=2, ports=ports, desc=desc, ref=body,
                clock="clk", reset="reset", reset_ah=True, key=(w, left, load))


def fam_edge(rng):
    w = rng.choice([1, 4, 8])
    kind = rng.choice(["rising", "falling", "any"])
    ports = [I("clk", role="clock"), I("in", w), O("out", w)]
    what = {"rising": "changes from 0 to 1", "falling": "changes from 1 to 0", "any": "changes value"}[kind]
    expr = {"rising": "in & ~prev", "falling": "~in & prev", "any": "in ^ prev"}[kind]
    bit = "For each bit i, out[i]" if w > 1 else "out"
    sig = "in[i]" if w > 1 else "in"
    desc = (f"The module should detect edges. {CLK_SENT} {bit} should become 1 at a clock edge "
            f"if {sig} {what} between the previous clock edge and this one, and 0 otherwise. "
            f"(out is registered: it updates only on clock edges.)")
    r = f"[{w - 1}:0] " if w > 1 else ""
    body = (header(ports, regs={"out"}) + f"  reg {r}prev;\n  always @(posedge clk) begin\n"
            f"    prev <= in;\n    out <= {expr};\n  end\nendmodule\n")
    return dict(family="edge", difficulty=2, ports=ports, desc=desc, ref=body,
                clock="clk", reset=None, key=(w, kind))


def fam_tick(rng):
    n = rng.randrange(3, 13)
    cw = clog2(n)
    show = rng.random() < 0.5
    ports = [I("clk", role="clock"), I("reset", role="reset"), O("tick")] + ([O("count", cw)] if show else [])
    desc = (f"The module should generate a periodic tick. {CLK_SENT} An internal {cw}-bit counter "
            + ("(output on count) " if show else "")
            + f"counts 0, 1, ..., {n - 1}, 0, 1, ... advancing on every clock edge. reset is an active-high "
            f"synchronous reset that sets the counter to 0. tick should be 1 whenever the counter equals {n - 1}, "
            f"and 0 otherwise.")
    cnt = "count" if show else "cnt"
    decl = "" if show else f"  reg [{cw - 1}:0] cnt;\n"
    body = (header(ports, regs={"count"} if show else set()) + decl
            + "  always @(posedge clk) begin\n"
            f"    if (reset) {cnt} <= 0;\n    else if ({cnt} == {cw}'d{n - 1}) {cnt} <= 0;\n"
            f"    else {cnt} <= {cnt} + 1'b1;\n  end\n"
            f"  assign tick = ({cnt} == {cw}'d{n - 1});\nendmodule\n")
    return dict(family="tick", difficulty=3, ports=ports, desc=desc, ref=body,
                clock="clk", reset="reset", reset_ah=True, key=(n, show))


def fam_seqdet(rng):
    L = rng.choice([3, 4])
    while True:
        pat = [rng.randrange(2) for _ in range(L)]
        if 0 < sum(pat) < L:
            break
    pat_s = "".join(map(str, pat))
    ports = [I("clk", role="clock"), I("reset", role="reset"), I("in"), O("out")]
    desc = (f"The module should detect the bit sequence {', '.join(pat_s)} on the serial input in. {CLK_SENT} "
            f"One bit of in is received at each clock edge. reset is an active-high synchronous reset. "
            f"out should be 1 if and only if the last {L} bits received since reset, from oldest to newest, "
            f"are {', '.join(pat_s)} (overlapping occurrences count). Fewer than {L} bits received since "
            f"reset never counts as a match.")
    body = (header(ports) + f"  reg [{L - 1}:0] hist;\n  reg [2:0] cnt;\n"
            "  always @(posedge clk) begin\n"
            "    if (reset) begin\n      hist <= 0;\n      cnt <= 0;\n    end else begin\n"
            f"      hist <= {{hist[{L - 2}:0], in}};\n      if (cnt < {L}) cnt <= cnt + 1'b1;\n    end\n  end\n"
            f"  assign out = (cnt == {L}) && (hist == {L}'b{pat_s});\nendmodule\n")
    return dict(family="seqdet", difficulty=3, ports=ports, desc=desc, ref=body,
                clock="clk", reset="reset", reset_ah=True, key=(pat_s,))


def fam_accum(rng):
    wi = rng.choice([4, 8])
    w = rng.choice([8, 12, 16])
    en = rng.random() < 0.5
    ports = [I("clk", role="clock"), I("reset", role="reset")] + ([I("en", p1=0.7)] if en else []) + [I("in", wi), O("acc", w)]
    desc = (f"The module should implement a {w}-bit accumulator. {CLK_SENT} reset is an active-high "
            f"synchronous reset that sets acc to 0. Otherwise, "
            + ("when en is 1, " if en else "on every clock edge, ")
            + f"acc should become acc + in (in is unsigned; the sum wraps around at {w} bits)"
            + ("; when en is 0, acc holds its value." if en else "."))
    upd = "else if (en) acc <= acc + in;" if en else "else acc <= acc + in;"
    body = (header(ports, regs={"acc"}) + "  always @(posedge clk) begin\n"
            f"    if (reset) acc <= 0;\n    {upd}\n  end\nendmodule\n")
    return dict(family="accum", difficulty=2, ports=ports, desc=desc, ref=body,
                clock="clk", reset="reset", reset_ah=True, key=(wi, w, en))


def fam_satcnt(rng):
    w = rng.choice([2, 3])
    mx = 2 ** w - 1
    rv = rng.randrange(mx + 1)
    ports = [I("clk", role="clock"), I("reset", role="reset"), I("inc", p1=0.5), I("dec", p1=0.5), O("q", w)]
    desc = (f"The module should implement a {w}-bit saturating counter. {CLK_SENT} reset is an active-high "
            f"synchronous reset that sets q to {rv}. Otherwise, if inc is 1 and dec is 0, q increments by one "
            f"unless it is already {mx}; if dec is 1 and inc is 0, q decrements by one unless it is already 0; "
            f"in all other cases q holds its value.")
    body = (header(ports, regs={"q"}) + "  always @(posedge clk) begin\n"
            f"    if (reset) q <= {w}'d{rv};\n"
            f"    else if (inc && !dec && q != {w}'d{mx}) q <= q + 1'b1;\n"
            f"    else if (dec && !inc && q != {w}'d0) q <= q - 1'b1;\n  end\nendmodule\n")
    return dict(family="satcnt", difficulty=3, ports=ports, desc=desc, ref=body,
                clock="clk", reset="reset", reset_ah=True, key=(w, rv))


FAMILIES = [fam_mux, fam_decoder, fam_addsub, fam_compare, fam_popcount, fam_parity,
            fam_prienc, fam_bitops, fam_alu, fam_shifter,
            fam_register, fam_counter, fam_shiftreg, fam_edge, fam_tick, fam_seqdet,
            fam_accum, fam_satcnt]


def finalize(p):
    spec = HEADER + port_lines(p["ports"]) + "\n\n" + p["desc"] + "\n"
    clock = p.get("clock")
    test = make_testbench(p["ports"], clock=clock, reset=p.get("reset"),
                          reset_active_high=p.get("reset_ah", True))
    pid = p["family"] + "_" + "_".join(str(k).replace(" ", "") for k in p["key"])
    return dict(id=pid, family=p["family"], difficulty=p["difficulty"], sequential=bool(clock),
                spec=spec, ref_sv=p["ref"], test_sv=test, source="template")


def unique_pool(fam, rng, max_unique=400, tries=3000):
    seen, out = set(), []
    for _ in range(tries):
        p = finalize(fam(rng))
        if p["id"] not in seen:
            seen.add(p["id"])
            out.append(p)
            if len(out) >= max_unique:
                break
    return out


def make_splits(n_train=3000, n_val=150, seed=0):
    """Family-balanced splits. Val and train never share a problem. Some families
    have only a handful of distinct problems, so train repeats problems to give
    every family an equal share (repeats are fine for RL: each is resampled)."""
    rng = random.Random(seed)
    per_fam_train = -(-n_train // len(FAMILIES))
    per_fam_val = -(-n_val // len(FAMILIES))
    train, val = [], []
    for fam in FAMILIES:
        pool = unique_pool(fam, rng)
        rng.shuffle(pool)
        k = min(per_fam_val, max(1, len(pool) // 4))
        val += pool[:k]
        rest = pool[k:]
        reps = [rest[i % len(rest)] for i in range(per_fam_train)]
        train += reps
    rng.shuffle(train)
    rng.shuffle(val)
    return train[:n_train], val
