"""CPU checks of K31_RES_PROMPT_PRICE (residency.price_table, Residency._swaps_price, the tick's branch, plast.py and
the hook's flag):
  1. the shipped table (profiles/price-prompt-2bit.json) is the sensitivity study's g_2bit by layer scaled to a mean of
     1,024 (docs/sensitivity/data/model2.json); a missing layer or a value that is not an integer in 1 .. 2^19 - 1 is
     refused; the setting is off unset, empty or 0
  2. _swaps_price on random states (scores with ties, credits, rows in flight, a small room) against a plain reference:
     the same swaps in the same order (value = price x gain descending, then layer, then k), the same row bookkeeping
     and credits (a layer with a swap still on offer keeps its credit, the others keep at most one swap's)
  3. with one price for every layer, credit weights of 1 and at most one swap's credit a layer, _swaps_price takes what
     one call of _swaps_all takes, in its order, with the same credits after
  4. the tick: a prompt step with the table takes its promotions by price, every other tick the rounds as before (the
     credit accrues first; K31_BULK_RES_PAUSE's "swaps" holds both)
  5. plast.PromptEnds: prompt chunks, a prompt's last chunk, prefix-cache hits, decode steps, mixed steps, requests of
     unknown length, finished requests forgotten
  6. the hook sets the residency's flag from plast before the step's forward (the ticks inside it read it), only with
     the table
  python3 tests/test_res_price_cpu.py      (in the image: numpy and torch on CPU; /engine on sys.path)
"""
import importlib
import inspect
import json
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..")
REPO = os.path.join(ENGINE, "..")
sys.path.insert(0, ENGINE)
os.environ.pop("K31_RES_PROMPT_PRICE", None)
os.environ.pop("K31_PROMOTE_BAND_MARGIN", None)
from k31_engine import residency as R  # noqa: E402
from k31_engine import plast  # noqa: E402

fails = []


def _ok(cond) -> bool:
    return bool(cond) if isinstance(cond, (bool, np.bool_)) else False   # a truth value, nothing else


def check(what, cond, info=""):
    good = _ok(cond)
    print(f"  {'ok  ' if good else 'FAIL'} {what} {info}".rstrip())
    if not good:
        fails.append(what)


if not (_ok(True) and _ok(np.bool_(True)) and not _ok(False) and not _ok(np.bool_(False)) and not _ok("text")):
    print("RES PRICE CPU: FAIL (the check helper)")
    sys.exit(1)


# 1. the table and the setting
TABLE = os.path.join(ENGINE, "profiles", "price-prompt-2bit.json")
g = json.load(open(os.path.join(REPO, "docs", "sensitivity", "data", "model2.json")))["g_2bit"]
tot = sum(g[1:93])
want = np.array([round(g[L] / tot * 92 * 1024) for L in range(1, 93)], dtype=np.int64)
price = R.price_table(TABLE, list(range(1, 93)))
check("the shipped table is g_2bit scaled to a mean of 1,024", price.dtype == np.int64 and (price == want).all(),
      f"({price.min()}-{price.max()}, mean {price.mean():.1f}, "
      f"layers 48-92 {100 * price[47:].sum() / price.sum():.1f}%)")
check("a table for some layers only, in their order", (R.price_table(TABLE, [60, 3]) == want[[59, 2]]).all())
tmp = tempfile.mkdtemp()
for name, tab, why in (("missing", {str(L): 5 for L in range(1, 92)}, "layer 92 missing"),
                       ("zero", {**{str(L): 5 for L in range(1, 93)}, "7": 0}, "a price of 0"),
                       ("big", {**{str(L): 5 for L in range(1, 93)}, "7": 1 << 19}, "a price of 2^19"),
                       ("float", {**{str(L): 5 for L in range(1, 93)}, "7": 3.5}, "a float"),
                       ("bool", {**{str(L): 5 for L in range(1, 93)}, "7": True}, "a bool"),
                       ("text", {**{str(L): 5 for L in range(1, 93)}, "7": "9"}, "a string")):
    p = os.path.join(tmp, name + ".json")
    json.dump({"layers": tab}, open(p, "w"))
    try:
        R.price_table(p, list(range(1, 93)))
        check(f"refused: {why}", False)
    except ValueError:
        check(f"refused: {why}", True)
flat = os.path.join(tmp, "flat.json")
json.dump({str(L): 9 for L in range(1, 93)}, open(flat, "w"))
check("a table without the 'layers' wrapper", (R.price_table(flat, [1, 92]) == 9).all())
for val, exp in ((None, ""), ("", ""), ("0", ""), ("/engine/profiles/price-prompt-2bit.json",
                                                      "/engine/profiles/price-prompt-2bit.json")):
    if val is None:
        os.environ.pop("K31_RES_PROMPT_PRICE", None)
    else:
        os.environ["K31_RES_PROMPT_PRICE"] = val
    importlib.reload(R)
    check(f"K31_RES_PROMPT_PRICE={val!r}: PRICE_FILE {exp!r}", R.PRICE_FILE == exp)
os.environ.pop("K31_RES_PROMPT_PRICE", None)
importlib.reload(R)
check("off by default", R.PRICE_FILE == "")

# 2. _swaps_price against a reference
E = 896


def state(rng, L, nres, levels, credit_hi, flight, room_cap, free=None):
    r = types.SimpleNamespace()
    r.resident = np.zeros((L, E), dtype=bool)
    r.row_of, r.res = [], []
    for j in range(L):
        ex = rng.choice(E, nres, replace=False)
        r.resident[j, ex] = True
        ro = np.full(E, -1, dtype=np.int64)
        ro[ex] = np.arange(nres)
        r.row_of.append(ro)
        r.res.append({int(row): int(e) for e, row in zip(ex, range(nres))})
    r.coming_m = np.zeros((L, E), dtype=bool)
    for j in range(L):                                      # promotions in flight: their rows hold no resident
        for e in rng.choice(np.nonzero(~r.resident[j])[0], rng.integers(0, 3), replace=False):
            r.coming_m[j, e] = True
    r.credit = rng.uniform(0, credit_hi, L)
    r.credit[rng.random(L) < 0.2] = 0.5                     # some layers without a swap's credit
    r.price = rng.integers(1, 4000, L).astype(np.int64)
    r.price[rng.random(L) < 0.3] = 1024                     # equal prices: ties in value
    r.cw = np.ones(L)
    r.flight = {i: None for i in range(flight)}
    r.free = list(range(64 if free is None else free))
    r.band_slot = None
    r.n_price_swaps = 0
    r._caps = lambda: (room_cap, 0)
    r._price_scores = lambda scores, cl: R.Residency._price_scores(r, scores, cl)
    scores = (rng.integers(0, levels, (L, E)) * 0.37).astype(np.float32)   # few levels: many ties
    return r, scores


def reference(r, scores, room):
    L = scores.shape[0]
    cands = []
    for j in range(L):
        if r.credit[j] < 1:
            continue
        ent = [e for e in range(E) if not r.resident[j, e] and not r.coming_m[j, e]]
        mem = [e for e in range(E) if r.resident[j, e]]
        ent.sort(key=lambda e: (-float(scores[j, e]), e))
        mem.sort(key=lambda e: (float(scores[j, e]), e))
        for k in range(min(len(ent), len(mem), int(r.credit[j]), room)):
            gain = scores[j, ent[k]] - scores[j, mem[k]]
            if not gain > 0:
                break
            cands.append((-(float(gain) * float(r.price[j])), j, k, ent[k], mem[k]))
    cands.sort()
    return cands[:room]


rng = np.random.default_rng(1215)
n_cases = n_sw = n_multi = 0
ok_all = True
for case in range(60):
    L = int(rng.integers(3, 12))
    nres = int(rng.integers(4, 40))
    flight = int(rng.integers(0, 6))
    cap = int(rng.integers(1, 30))
    free = int(rng.integers(0, 40)) if case % 7 == 3 else None
    r, scores = state(rng, L, nres, int(rng.integers(3, 60)), float(rng.choice([1.5, 3.0, 9.0])), flight, cap, free)
    room = min(cap - flight, len(r.free))
    before = (r.resident.copy(), r.coming_m.copy(), r.credit.copy(), [x.copy() for x in r.row_of],
              [dict(x) for x in r.res])
    ref = reference(r, scores, room) if room > 0 else []
    upd, jobs = [], []
    R.Residency._swaps_price(r, scores, upd, jobs)
    res0, com0, cr0, ro0, rs0 = before
    exp_jobs = [(j, e, int(ro0[j][v]), v) for _, j, _, e, v in ref]
    exp_upd = [(j, v, -1) for _, j, _, e, v in ref]
    good = jobs == exp_jobs and upd == exp_upd and r.n_price_swaps == len(ref)
    # bookkeeping
    exp_res, exp_com, exp_cr = res0.copy(), com0.copy(), cr0.copy()
    for _, j, _, e, v in ref:
        exp_res[j, v] = False
        exp_com[j, e] = True
        exp_cr[j] -= 1
        good &= r.row_of[j][v] == -1 and int(ro0[j][v]) not in r.res[j]
    good &= (r.resident == exp_res).all() and (r.coming_m == exp_com).all()
    if room > 0:
        cl = np.nonzero(cr0 >= 1)[0]
        for j in cl:
            held = exp_res[j] | exp_com[j]
            best = scores[j][~held].max() if (~held).any() else -np.inf
            worst = scores[j][exp_res[j]].min() if exp_res[j].any() else np.inf
            if not (best > worst):
                exp_cr[j] = min(exp_cr[j], 1.0)
    good &= np.allclose(r.credit, exp_cr, rtol=0, atol=1e-12)
    per = {}
    for _, j, _, _, _ in ref:
        per[j] = per.get(j, 0) + 1
    good &= all(per[j] <= int(cr0[j]) for j in per)
    n_cases += 1
    n_sw += len(ref)
    n_multi += sum(1 for c in per.values() if c > 1)
    if not good:
        ok_all = False
        print(f"    case {case}: L {L}, room {room}: got {jobs[:6]} want {exp_jobs[:6]}")
check("_swaps_price = the reference (swaps, order, rows, credits)", ok_all,
      f"({n_cases} states, {n_sw} swaps, {n_multi} layers with several in one call)")

# the credits after a call, case by case: layer 0's residents outscore every outsider (no offer: its credit drops to
# one swap's); layer 1 has two outsiders above its two weakest residents (both taken, then no offer: one swap's); layer 2
# offers more than the room leaves it (it keeps what it has left); layer 3 has a credit under one swap (untouched)
r = types.SimpleNamespace(cw=np.ones(4), flight={}, free=list(range(64)), band_slot=None, n_price_swaps=0,
                          coming_m=np.zeros((4, E), dtype=bool))
r._caps = lambda: (5, 0)
r._price_scores = lambda scores, cl: R.Residency._price_scores(r, scores, cl)
scores = np.tile(np.arange(E, dtype=np.float32)[::-1] * 0.5, (4, 1))     # expert e scores (895 - e) / 2
res = np.zeros((4, E), dtype=bool)
res[0, :8] = True                         # layer 0: experts 0-7, the best eight
res[1, [0, 1, 2, 3, 4, 5, 20, 21]] = True  # layer 1: only outsiders 6 and 7 outscore its weakest residents 21, 20
scores[1, 8:20] = -1.0                    # (8-19 score under every resident; 22 and later under expert 5)
res[2, 100:108] = True                    # layer 2: experts 0-99 outscore all of its residents
res[3, 200:208] = True
r.resident = res
r.row_of = []
r.res = []
for j in range(4):
    ro = np.full(E, -1, dtype=np.int64)
    ex = np.nonzero(res[j])[0]
    ro[ex] = np.arange(ex.size)
    r.row_of.append(ro)
    r.res.append({int(k): int(e) for k, e in enumerate(ex)})
r.credit = np.array([5.0, 5.0, 5.0, 0.7])
r.price = np.array([1024, 3000, 100, 1024], dtype=np.int64)       # layer 1's two swaps outrank layer 2's
upd, jobs = [], []
R.Residency._swaps_price(r, scores, upd, jobs)
got = [(j, e, v) for j, e, _, v in jobs]
want_j = [(1, 6, 21), (1, 7, 20), (2, 0, 107), (2, 1, 106), (2, 2, 105)]
check("credits after a call: no offer -> one swap's; offers cut by the room -> kept; under one swap -> untouched",
      got == want_j and np.allclose(r.credit, [1.0, 1.0, 2.0, 0.7]), f"({got}; credits {r.credit.tolist()})")

# a band member's margin (K31_PROMOTE_BAND_MARGIN, as _swaps_all): its score counts / margin
r, scores = state(np.random.default_rng(7), 4, 10, 40, 9.0, 0, 20)
r.band_slot = np.full((4, E), -1, dtype=np.int64)
r.band_slot[:, ::3] = 5
R.PROMOTE_BAND_MARGIN = 2.0
S = R.Residency._price_scores(r, scores, np.arange(4))
R.PROMOTE_BAND_MARGIN = 1.0
check("band members count at score / K31_PROMOTE_BAND_MARGIN", np.allclose(S[:, ::3], scores[:, ::3] / 2) and
      np.allclose(S[:, 1::3], scores[:, 1::3]))

# 3. one price, credit weights 1, one swap's credit a layer: the same as one call of _swaps_all
ok3 = True
for case in range(40):
    rng3 = np.random.default_rng(100 + case)
    L = int(rng3.integers(3, 14))
    r1, scores = state(rng3, L, int(rng3.integers(4, 30)), 10 ** 6, 1.0, int(rng3.integers(0, 4)),
                       int(rng3.integers(2, 20)))
    r1.credit = rng3.uniform(0, 1.999, L)
    r1.price[:] = 1024
    r2 = types.SimpleNamespace(**{k: v for k, v in vars(r1).items()})
    r2.resident, r2.coming_m, r2.credit = r1.resident.copy(), r1.coming_m.copy(), r1.credit.copy()
    r2.row_of, r2.res = [x.copy() for x in r1.row_of], [dict(x) for x in r1.res]
    u1, j1, u2, j2 = [], [], [], []
    R.Residency._swaps_price(r1, scores, u1, j1)
    R.Residency._swaps_all(r2, scores, u2, j2)
    if not (j1 == j2 and u1 == u2 and np.allclose(r1.credit, r2.credit) and (r1.resident == r2.resident).all()):
        ok3 = False
        print(f"    case {case}: price {j1[:5]} rounds {j2[:5]}; credits {r1.credit[:4]} {r2.credit[:4]}")
check("one price and one swap's credit a layer: _swaps_price takes what _swaps_all takes", ok3)

# 4. the tick's branch
src = inspect.getsource(R.Residency._tick)
i_cr = src.find("self.credit = np.minimum")
i_pr = src.find('if self.price is not None and self.prompt_price and "swaps" not in pause:')
i_ca = src.find("self._swaps_price(scores, upd, jobs)")
i_lp = src.find('0 if "swaps" in pause else min(4, int(self.credit.max()))')
i_al = src.find("self._swaps_all(scores, upd, jobs)")
check("the tick: the credit accrues, then a prompt step with the table by price, else the rounds",
      0 <= i_cr < i_pr < i_ca < i_lp < i_al, f"({i_cr}, {i_pr}, {i_ca}, {i_lp}, {i_al})")
init = inspect.getsource(R.Residency.__init__)
check("the residency reads the table only with the setting", "price_table(PRICE_FILE, self.idx) if PRICE_FILE else None"
      in init and "self.prompt_price = False" in init)
check("start_serving clears the flag", "self.prompt_price = False" in inspect.getsource(R.Residency.start_serving))

# 5. plast.PromptEnds
NS = types.SimpleNamespace


def so(new=(), cached=(), nst=None, fin=()):
    return NS(scheduled_new_reqs=[NS(req_id=a, prompt_token_ids=[0] * n, num_computed_tokens=c) for a, n, c in new],
              scheduled_cached_reqs=NS(req_ids=[a for a, _ in cached], num_computed_tokens=[c for _, c in cached]),
              num_scheduled_tokens=dict(nst or {}), finished_req_ids=set(fin))


pe = plast.PromptEnds(R.PRICE_ROWS)
seq = [(so(new=[("a", 32768, 0)], nst={"a": 8192}), (True, False), "a 32K prompt's first chunk"),
       (so(cached=[("a", 8192)], nst={"a": 8192}), (True, False), "its second"),
       (so(cached=[("a", 16384)], nst={"a": 8192}), (True, False), "its third"),
       (so(cached=[("a", 24576)], nst={"a": 8192}), (True, True), "its last"),
       (so(cached=[("a", 32768)], nst={"a": 5}), (False, False), "a decode step (5 rows)"),
       (so(new=[("b", 64, 0)], cached=[("a", 32773)], nst={"a": 5, "b": 64}), (True, True),
        "a 64-token prompt in one chunk beside a's decode rows: its last"),
       (so(new=[("c", 40000, 16384)], nst={"c": 8192}), (True, False), "a prefix-cache hit of 16K, then 8K of 40K"),
       (so(cached=[("c", 24576)], nst={"c": 8192}), (True, False), "8K more (7,232 left)"),
       (so(new=[("d", 20000, 0)], cached=[("c", 32768)], nst={"c": 7232, "d": 960}), (True, True),
        "c's last beside d's first: last (the safe side)"),
       (so(cached=[("d", 960)], nst={"d": 19030}), (True, True), "d leaves 10 rows (fewer than 17): its last"),
       (so(cached=[("d", 19990)], nst={"d": 10}), (False, False), "d's 10 remaining rows: not a prompt chunk"),
       (so(new=[("e", 9000, 0)], nst={"e": 4000}, fin=["a", "b", "c"]), (True, False),
        "e's first chunk (a, b, c finished)"),
       (so(cached=[("z", 4096)], nst={"z": 4096}), (True, True), "a request of unknown length: last")]
okp = True
for s_, exp, what in seq:
    got = pe.update(s_)
    if got != exp:
        okp = False
        print(f"    {what}: {got}, want {exp}")
check("plast.PromptEnds: prompt chunks and a prompt's last", okp,
      f"({pe.n_prompt} prompt steps, {pe.n_last} last, {pe.n_unknown} unknown)")
check("plast: the counts", pe.n_prompt == 11 and pe.n_last == 5 and pe.n_unknown == 1)
check("plast: finished requests forgotten", set(pe.n) == {"d", "e"}, f"({sorted(pe.n)})")
check("plast: a list of scheduled tokens (not a dict) reads as no prompt", plast.PromptEnds(17).update(
    NS(scheduled_new_reqs=[], scheduled_cached_reqs=None, num_scheduled_tokens=[8192], finished_req_ids=())) ==
    (False, False))

# 6. the hook's flag (the hook's source: importing it needs vLLM)
hook = open(os.path.join(ENGINE, "k31_engine", "hook.py")).read()
i_set = hook.find("_RES[0].prompt_price = _p and not _l")
i_if = hook.find('if _RES and getattr(_RES[0], "price", None) is not None:')
i_mk = hook.find("_PEND[0] = plast.PromptEnds(PRICE_ROWS)")
i_ex = hook.find("out = orig_exec(self, *args, **kwargs)", i_set)
i_tk = hook.find("_RES[0].tick(pend[0])", i_ex)
check("the hook: only with the table, PromptEnds(PRICE_ROWS), the flag set before the forward and the tick after it",
      0 <= i_if < i_mk < i_set < i_ex < i_tk, f"({i_if}, {i_mk}, {i_set}, {i_ex}, {i_tk})")
check("PRICE_ROWS = 17 (the prompt path's chunks: more than 16 rows)", R.PRICE_ROWS == 17)
print(f"RES PRICE CPU: {'PASS' if not fails else 'FAIL (' + ', '.join(fails) + ')'}")
sys.exit(1 if fails else 0)
