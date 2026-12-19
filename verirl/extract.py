"""Pull Verilog code out of a model response (lenient, so baselines aren't
punished for formatting) and check the requested output format (strict)."""
import re

_ANSWER = re.compile(r"<answer>(.*?)(?:</answer>|$)", re.S)
_FENCE = re.compile(r"```(?:verilog|systemverilog|sv|v)?\s*\n(.*?)```", re.S)
_MODULE = re.compile(r"(module\s+TopModule\b.*endmodule)", re.S)


def extract_code(text):
    m = _ANSWER.findall(text)
    if m:
        body = m[-1]
        f = _FENCE.findall(body)
        body = f[-1] if f else body
        if "module" in body:
            return body.strip()
    f = [b for b in _FENCE.findall(text) if "module" in b]
    if f:
        return f[-1].strip()
    m = _MODULE.search(text)
    if m:
        return m.group(1).strip()
    return None


_THINK_FMT = re.compile(r"^\s*<think>.+?</think>\s*<answer>.+?</answer>\s*$", re.S)
_ANS_FMT = re.compile(r"^\s*<answer>.+?</answer>\s*$", re.S)


def format_ok(text, think):
    return bool((_THINK_FMT if think else _ANS_FMT).match(text))
