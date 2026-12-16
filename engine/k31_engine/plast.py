"""K31_RES_PROMPT_PRICE's signals for a step, from vLLM's scheduler output alone (no GPU, no model state).

A step is a prompt step when some request reads `rows` or more of its prompt in it (a prompt chunk: the prompt path
takes it, and the residency ticks inside its forward). It is its prompt's last when some such request has fewer than
`rows` rows of its prompt left after it: the promotions decided there are what the answer's first rows find, so the
residency keeps its usual order for that step (the price order would trade the answer's experts for prompt rows).

PromptEnds(rows).update(scheduler_output) -> (prompt, last), once per step, before the forward:
  - a new request (scheduled_new_reqs) brings its prompt's length (len(prompt_token_ids)) and its computed tokens (the
    prefix-cache hit); a running one (scheduled_cached_reqs) its computed tokens, the length remembered from its first
    chunk;
  - prompt is set when a request reads `rows` or more in this step; last when such a request leaves fewer than `rows`
    rows of its prompt after it, or its length is unknown (resumed after preemption without its first chunk seen): the
    usual order kept for the answer is the safe side;
  - finished requests are forgotten.
"""


class PromptEnds:
    def __init__(self, rows: int):
        self.rows = int(rows)
        self.n = {}                                  # request id -> prompt tokens
        self.n_prompt = self.n_last = self.n_unknown = 0

    def update(self, so) -> tuple:
        comp = {}
        for r in getattr(so, "scheduled_new_reqs", None) or ():
            ids = getattr(r, "prompt_token_ids", None)
            if ids is not None:
                self.n[r.req_id] = len(ids)
            comp[r.req_id] = int(getattr(r, "num_computed_tokens", 0) or 0)
        cached = getattr(so, "scheduled_cached_reqs", None)
        if cached is not None:
            rids = getattr(cached, "req_ids", None) or ()
            for rid, c in zip(rids, getattr(cached, "num_computed_tokens", None) or ()):
                comp[rid] = int(c)
        prompt = last = False
        nst = getattr(so, "num_scheduled_tokens", None) or {}
        for rid, k in (nst.items() if isinstance(nst, dict) else ()):
            k = int(k)
            if k < self.rows:                        # (not a prompt chunk)
                continue
            prompt = True
            n = self.n.get(rid)
            if n is None:
                self.n_unknown += 1
                last = True
            elif n - (comp.get(rid, 0) + k) < self.rows:
                last = True
        for rid in getattr(so, "finished_req_ids", None) or ():
            self.n.pop(rid, None)
        self.n_prompt += int(prompt)
        self.n_last += int(prompt and last)
        return prompt, last
