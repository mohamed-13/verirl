"""Chat prompts. The same builder is used for every baseline and RL run so the
only thing that changes between rows of the results table is the method."""

SYSTEM = ("You are a Verilog RTL designer that only writes code using correct Verilog syntax.\n"
          "Rules: name the module TopModule with exactly the ports given; for combinational "
          "always blocks use always @(*); a synchronous reset must not appear in the sensitivity "
          "list; do not use initial blocks, delays, or system tasks such as $display.")

THINK_SUFFIX = ("\n\nFirst think step by step about the design inside <think> </think> tags. "
                "Then give the complete Verilog module inside <answer> </answer> tags.")
NOTHINK_SUFFIX = ("\n\nGive the complete Verilog module inside <answer> </answer> tags, "
                  "with no explanation.")

# One worked example for the few-shot baseline (not taken from the test set).
FEWSHOT_SPEC = ("I would like you to implement a module named TopModule with the following\n"
                "interface. All input and output ports are one bit unless otherwise\nspecified.\n\n"
                " - input  in_ (8 bits)\n - output out (8 bits)\n\n"
                "The module should implement an incrementer which increments the input by\n"
                "one and writes the result to the output.\n")
FEWSHOT_THINK = ("<think>\nThis is purely combinational: out = in_ + 1, wrapping at 8 bits. "
                 "A continuous assign is enough.\n</think>\n")
FEWSHOT_ANSWER = ("<answer>\nmodule TopModule (\n  input  [7:0] in_,\n  output [7:0] out\n);\n"
                  "  assign out = in_ + 8'd1;\nendmodule\n</answer>")


def build_messages(spec, think=True, fewshot=False):
    suffix = THINK_SUFFIX if think else NOTHINK_SUFFIX
    msgs = [{"role": "system", "content": SYSTEM}]
    if fewshot:
        msgs.append({"role": "user", "content": FEWSHOT_SPEC + suffix})
        msgs.append({"role": "assistant", "content": (FEWSHOT_THINK if think else "") + FEWSHOT_ANSWER})
    msgs.append({"role": "user", "content": spec.rstrip() + suffix})
    return msgs


def repair_message(result):
    """Feedback turn for the compiler/simulator repair-loop baseline."""
    st = result["status"]
    if st == "compile_error":
        log = "\n".join(result["log"].strip().splitlines()[:25])
        return f"Your code failed to compile with these errors:\n{log}\nPlease fix it."
    if st == "fail":
        return (f"Your code compiled, but simulation found {result['mismatches']} mismatches out of "
                f"{result['samples']} samples against the specification. Please fix the design.")
    if st == "no_code":
        return "I could not find a Verilog module in your answer. Please provide it."
    return f"Your design did not pass ({st}). Please fix it."
