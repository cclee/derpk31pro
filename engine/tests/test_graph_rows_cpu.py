"""CPU check of the largest CUDA graph's bound (hook._check_graph_rows, since 1.13), no GPU: the engine refuses to start
when the largest captured graph holds more rows than K31_DECODE_SPLIT_MAX, or, with the RTX band and its bulk prompt
chunks, K31_BAND_BULK_MIN rows or more (a MoE call of that many rows inside a graph runs the one-round plan instead of
the prompt path); it starts, with one line, within them, and checks nothing without graphs (EAGER) or in MODE hbm.
vLLM's CompilationConfig takes the field k31.sh passes ({"max_cudagraph_capture_size": N}).
  python3 tests/test_graph_rows_cpu.py      (in the image: torch on CPU; /engine on sys.path)
"""
import json
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from k31_engine import hook  # noqa: E402

fails = []
LOG = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def runner(sizes=None, mx=0):
    cc = types.SimpleNamespace(cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=mx)
    return types.SimpleNamespace(vllm_config=types.SimpleNamespace(compilation_config=cc))


def attempt(r, **over):
    """(refused, its message or the line) with the module's settings in `over` for the call."""
    keep = {k: getattr(hook, k) for k in ("MODE", "SPLIT_MAX", "BAND_N", "BAND_BULK", "BAND_BULK_MIN", "_LOG")}
    base = {"MODE": "staged", "SPLIT_MAX": 40, "BAND_N": 118, "BAND_BULK": True, "BAND_BULK_MIN": 48}
    base.update(over)
    LOG.clear()
    try:
        for k, v in base.items():
            setattr(hook, k, v)
        hook._LOG = LOG.append
        hook._check_graph_rows(r)
        return False, " / ".join(LOG)
    except RuntimeError as ex:
        return True, str(ex)
    finally:
        for k, v in keep.items():
            setattr(hook, k, v)


A = [1, 2, 4, 5, 8, 10, 16, 20, 24, 32, 40]                   # 4 conversations at 4 drafts (vLLM's default, 1.12)
B = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]                  # at 7 drafts
B40 = [1, 2, 4, 8, 16, 24, 32, 40]                            # at 7 drafts, held at 40
refused, msg = attempt(runner(A))
check("1. 4 drafts (40 rows): starts, one line", not refused and "CUDA graphs up to 40 rows" in msg, msg[:120])
refused, msg = attempt(runner(B40))
check("2. 7 drafts held at 40: starts", not refused, msg[:120])
refused, msg = attempt(runner(B))
check("3. 7 drafts at vLLM's default (64 rows): refused, naming both bounds",
      refused and "above K31_DECODE_SPLIT_MAX=40" in msg and "at or above K31_BAND_BULK_MIN=48" in msg
      and '"max_cudagraph_capture_size":40' in msg, msg[:160])
refused, msg = attempt(runner(B[:9]), SPLIT_MAX=48)
check("4. 48 rows with K31_DECODE_SPLIT_MAX=48: refused for the band's bulk chunks only, 47 suggested",
      refused and "K31_BAND_BULK_MIN=48" in msg and "above K31_DECODE_SPLIT_MAX" not in msg
      and '"max_cudagraph_capture_size":47' in msg, msg[:200])
refused, msg = attempt(runner(B[:9]), SPLIT_MAX=48, BAND_N=0)
check("5. the same without the RTX band (K31_BAND_N=0): starts", not refused, msg[:120])
refused, msg = attempt(runner(B[:9]), SPLIT_MAX=48, BAND_BULK=False)
check("6. the same with the band but no bulk chunks (K31_BAND_BULK=0): starts", not refused, msg[:120])
refused, msg = attempt(runner([], 0))
check("7. no graphs (EAGER): nothing checked, no line", not refused and not msg, repr(msg))
refused, msg = attempt(runner(None, 64))
check("8. no size list, max_cudagraph_capture_size 64: refused", refused, msg[:120])
refused, msg = attempt(runner(B), MODE="hbm")
check("9. MODE hbm (no staging, no band): nothing checked", not refused and not msg, repr(msg))
refused, msg = attempt(types.SimpleNamespace())
check("10. a runner without a config: nothing checked", not refused and not msg, repr(msg))
try:
    from vllm.config import CompilationConfig
    c = CompilationConfig(**json.loads('{"max_cudagraph_capture_size":40}'))
    check("11. vLLM's CompilationConfig takes k31.sh's field", int(c.max_cudagraph_capture_size) == 40,
          f"max_cudagraph_capture_size {c.max_cudagraph_capture_size}")
except Exception as ex:                                       # noqa: BLE001
    check("11. vLLM's CompilationConfig takes k31.sh's field", False, f"{type(ex).__name__}: {ex}")
print("GRAPH ROWS CPU: ALL PASS" if not fails else f"GRAPH ROWS CPU: FAIL {fails}")
sys.exit(1 if fails else 0)
