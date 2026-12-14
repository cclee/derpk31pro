"""k31_engine/effort.py: the thinking effort "medium" served as "high" in vLLM's Kimi K3 renderer, CPU only (the image's
vLLM; with a checkpoint folder, its own chat template too).

  1. hook.py's patch table installs it on vllm.renderers.kimi_k3 (the API server's process imports that module).
  2. The renderer's handling with the patch: reasoning_effort "medium" and chat_template_kwargs' thinking_effort "medium"
     reach the template as "high"; low, high and max as sent; none turns thinking off; an unknown value is still refused
     (vLLM's validation error, HTTP 400), as without the patch.
  3. With MODEL_DIR (the stripped checkpoint or the official one): its chat template refuses "medium" (the HTTP 500 the
     patch avoids) and takes "high", the value the patch sends.
  python3 engine/tests/test_effort_cpu.py [MODEL_DIR]      (in the image)      ("EFFORT CPU: ALL PASS")"""
import importlib
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
fails = []


def check(name, cond, info=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name} {info}", flush=True)
    if not cond:
        fails.append(name)


src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "k31_engine", "hook.py")).read()
check("hook.py's table installs effort.patch on vllm.renderers.kimi_k3",
      re.search(r'PATCHES\["vllm\.renderers\.kimi_k3"\] = lambda m: __import__\("k31_engine\.effort"', src) is not None)

kimi = importlib.import_module("vllm.renderers.kimi_k3")
from k31_engine import effort  # noqa: E402
effs = kimi._K31_THINKING_EFFORTS
effort.patch(kimi)
effort.patch(kimi)                                       # (twice: installed once)
check("installed once", getattr(kimi._apply_k3_thinking_kwargs, "_k31_effort", False))


def run(kw):
    kw = dict(kw)
    try:
        kimi._apply_k3_thinking_kwargs(kw, effs)
        return kw
    except Exception as ex:                              # noqa: BLE001
        return type(ex).__name__


r = run({"reasoning_effort": "medium"})
check("reasoning_effort medium -> thinking_effort high", r == {"thinking_effort": "high"}, r)
r = run({"thinking_effort": "medium"})
check("chat_template_kwargs' thinking_effort medium -> high", r == {"thinking_effort": "high"}, r)
for v in ("low", "high", "max"):
    r = run({"reasoning_effort": v})
    check(f"reasoning_effort {v}: as sent", r == {"thinking_effort": v}, r)
r = run({"reasoning_effort": "none"})
check("reasoning_effort none: no thinking", r == {"thinking": False}, r)
r = run({"reasoning_effort": "minimal"})
check("an unknown effort: still vLLM's validation error", isinstance(r, str) and "Validation" in r, r)
check("counted", effort.STATS["mapped"] == 2, effort.STATS)

model = sys.argv[1] if len(sys.argv) > 1 else ""
if model and os.path.exists(os.path.join(model, "encoding_k3.py")):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    msgs = [{"role": "user", "content": "Say hello."}]

    def tmpl(**kw):
        try:
            ids = tok.apply_chat_template(msgs, tokenize=True, thinking=True, **kw)
            return len(ids)
        except AssertionError as ex:
            return f"AssertionError: {ex}"
    r = tmpl(thinking_effort="medium")
    check("the checkpoint's template refuses medium (the HTTP 500 the patch avoids)", isinstance(r, str), r)
    r = tmpl(thinking_effort="high")
    check("the checkpoint's template takes high", isinstance(r, int) and r > 0, r)
else:
    print("SKIP  the checkpoint's own template (no MODEL_DIR with encoding_k3.py given)", flush=True)
print(f"EFFORT CPU: {'ALL PASS' if not fails else f'{len(fails)} FAILED: ' + ', '.join(fails)}", flush=True)
sys.exit(1 if fails else 0)
