"""The thinking effort "medium" served as "high" (MEDIUM_AS), in vLLM's Kimi K3 renderer (the API server's process).

Kimi K3.1's chat template (the checkpoint's encoding_k3.py) takes the efforts low, high and max. vLLM's renderer
(vllm/renderers/kimi_k3.py) lists low, medium, high and max for K3.1, so a request with reasoning_effort "medium" (the
default of agent tools such as pi and Hermes Agent), or with chat_template_kwargs' thinking_effort "medium", passed its
check and then failed in the template's assertion: HTTP 500. Here both keys of the template's arguments are mapped
before the renderer's own handling (_apply_k3_thinking_kwargs, which every chat request's template goes through); other
values are left to it as before (none: no thinking; unknown ones: HTTP 400)."""

MEDIUM_AS = "high"
STATS = {"mapped": 0}


def patch(module) -> None:
    """vllm.renderers.kimi_k3: _apply_k3_thinking_kwargs with "medium" as MEDIUM_AS."""
    orig = getattr(module, "_apply_k3_thinking_kwargs", None)
    if orig is None or getattr(orig, "_k31_effort", False):
        return

    def _apply_k3_thinking_kwargs(kwargs, *a, **kw):
        hit = False
        for key in ("reasoning_effort", "thinking_effort"):
            if kwargs.get(key) == "medium":
                kwargs[key] = MEDIUM_AS
                hit = True
        if hit:
            STATS["mapped"] += 1
        return orig(kwargs, *a, **kw)

    _apply_k3_thinking_kwargs._k31_effort = True
    module._apply_k3_thinking_kwargs = _apply_k3_thinking_kwargs
