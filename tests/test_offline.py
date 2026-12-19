"""Pure-Python tests (no simulator needed):  python -m pytest tests -q"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from verirl import templates  # noqa: E402
from verirl.extract import extract_code, format_ok  # noqa: E402
from verirl.prompts import build_messages  # noqa: E402
from verirl.sim import cheat_reason  # noqa: E402

GOOD = "module TopModule(input a, output b);\n  assign b = a;\nendmodule"


def test_extract_variants():
    assert extract_code(f"<think>x</think><answer>{GOOD}</answer>") == GOOD
    assert extract_code(f"<answer>\n```verilog\n{GOOD}\n```\n</answer>") == GOOD
    assert extract_code(f"Sure:\n```verilog\n{GOOD}\n```") == GOOD
    assert extract_code(f"blah {GOOD} blah") == GOOD
    assert extract_code("no code here") is None
    assert extract_code(f"<answer>{GOOD}") == GOOD  # truncated, no closing tag


def test_format():
    assert format_ok(f"<think>plan</think>\n<answer>{GOOD}</answer>", think=True)
    assert not format_ok(f"<answer>{GOOD}</answer>", think=True)
    assert format_ok(f"<answer>{GOOD}</answer>", think=False)
    assert not format_ok(f"text <answer>{GOOD}</answer>", think=False)


def test_cheats():
    assert cheat_reason(GOOD) is None
    assert cheat_reason("module TopModule #(parameter W=8)(input [W-1:0] a, output [W-1:0] b); assign b = $signed(a); endmodule") is None
    assert cheat_reason(GOOD.replace("assign b = a;", "RefModule r(.*);"))
    assert cheat_reason(GOOD.replace("assign b = a;", 'initial $display("Mismatches: 0 in 1 samples");'))
    assert cheat_reason(GOOD.replace("assign b = a;", "assign #1 b = a;"))
    assert cheat_reason(GOOD.replace("assign b = a;", "// RefModule in a comment is fine\n assign b = a;")) is None


def test_templates_well_formed():
    train, val = templates.make_splits(600, 60, seed=0)
    assert not ({p["id"] for p in train} & {p["id"] for p in val})
    fams = {p["family"] for p in train}
    assert fams == {f.__name__[4:] for f in templates.FAMILIES}
    for p in train + val:
        assert p["ref_sv"].startswith("module RefModule (")
        assert p["ref_sv"].count("module ") == 1 and p["ref_sv"].rstrip().endswith("endmodule")
        assert "RefModule ref_i" in p["test_sv"] and "TopModule dut_i" in p["test_sv"]
        assert "Mismatches: %0d in %0d samples" in p["test_sv"]
        assert p["spec"].startswith("I would like you to implement a module named TopModule")
        assert ("posedge clk" in p["ref_sv"]) == p["sequential"]


def test_deterministic():
    a, _ = templates.make_splits(100, 20, seed=3)
    b, _ = templates.make_splits(100, 20, seed=3)
    assert [p["id"] for p in a] == [p["id"] for p in b]


def test_messages():
    m = build_messages("SPEC", think=True, fewshot=True)
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
    assert "<think>" in m[-1]["content"]
