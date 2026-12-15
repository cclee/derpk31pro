"""The band sidecar's record reads keep a flat number of open files (CPU only, no GPU). band/sidecar.py's read_records is
driven the way main() drives it: the band's load reads every layer's file on the main thread, then BAND_READAHEAD=8
reader threads read the posted entries' records ahead while the main loop completes them in order (a third of the
entries come from the record ring and read nothing). The store is laid out as the sidecar's (L01-L92.hi2), as sparse
files of 4 KiB records: what is counted is files x threads, not bytes. O_DIRECT reads, as the sidecar's.
  1. At least 300,000 entries under the container's default soft limit of 1,024 open files: no EMFILE, and
     /proc/self/fd, sampled every 10,000 entries, stays flat after the first 30,000 (every file open once) and within
     one fd per file and mode.
  2. Forced failures in the same run: layer 60's file is missing and layer 7's file is short (its reads past record
     100 come back short). Those entries raise, so main's loop reports them failed (status 3) and enters nothing; a
     failed open leaves no fd.
  3. The control: the sidecar's per-thread readers before 1.10.1 (one fd per file and thread, never closed), the same
     entries: with BAND_READAHEAD=8 they hold one fd per file and thread (the load's and the eight readers'), close to
     the limit; with 12 reader threads they pass 1,000 and the reads fail with EMFILE (the test sees the leak it guards
     against).
  4. raise_nofile lifts the soft limit (the margin the sidecar takes at start).
    python3 tests/test_fd_flat_cpu.py [ROOT]     (from sidecar/, in the image; ROOT: where the sparse store goes, default
    ../out/fd-store, removed after; FD_ENTRIES: entries, default 300000; "FD FLAT CPU: ALL PASS")"""
import collections
import mmap
import os
import resource
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
os.environ.setdefault("K31_STOREIO", os.path.join(REPO, "engine", "k31_engine", "storeio.py"))
os.environ["K31_ODIRECT"] = "1"
os.environ.setdefault("K31_REC_FMT", "hi2-k2")
sys.path.insert(0, os.path.join(HERE, ".."))
from band import sidecar as S  # noqa: E402

REC, E, RA = 4096, 896, 8
LAYERS = range(1, 93)
MISSING, SHORT, SHORT_RECS = 60, 7, 100
N_ENTRIES = int(os.environ.get("FD_ENTRIES", "300000"))
S.HI2_REC = REC                                             # (records of 4 KiB here: read_records' offsets e x REC)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        fails.append(name)


def aligned(rows: int, cols: int) -> np.ndarray:
    """Page-aligned rows (the sidecar's are pinned pages): O_DIRECT reads need 4 KiB alignment."""
    return np.frombuffer(mmap.mmap(-1, rows * cols), dtype=np.uint8).reshape(rows, cols)


def make_store(root: str) -> list:
    made = []
    for L in LAYERS:
        if L == MISSING:
            continue
        p = os.path.join(root, f"L{L:02d}.hi2")
        with open(p, "wb") as f:
            f.truncate((SHORT_RECS if L == SHORT else E) * REC)
        made.append(p)
    return made


def kind(ex: OSError, L: int) -> str:
    if ex.errno == 24:
        return "EMFILE"
    if L == MISSING and ex.errno == 2:
        return "missing file"
    if L == SHORT and "short read" in str(ex):
        return "short file"
    return f"other {ex}"


def drive(root: str, want: int, seed: int, ra: int, stop_on_emfile: bool = False, budget_s: float = 900.0,
          count=S.open_fds):
    """main(): the band's load (one read of every layer's file on the main thread), then its read-ahead loop without the
    GPU: up to `ra` entries read ahead, completed in order. count(): the open fds (the control counts its readers' own:
    at the limit /proc/self/fd cannot be listed)."""
    rng = np.random.default_rng(seed)
    bnp = aligned(ra, REC)
    threads = set()
    errs = collections.Counter()
    for L in LAYERS:                                        # the load (main's thread)
        try:
            S.read_records(os.path.join(root, f"L{L:02d}.hi2"), [0], bnp[0:1])
        except OSError as ex:
            errs["load: " + kind(ex, L)] += 1

    def pool_read(L, e, row):
        threads.add(threading.get_ident())
        S.read_records(os.path.join(root, f"L{L:02d}.hi2"), [e], bnp[row:row + 1])

    pool = ThreadPoolExecutor(ra)
    q, free = collections.deque(), list(range(ra))
    n = 0
    samples = []
    t0 = time.time()
    while n < want and time.time() - t0 < budget_s:
        while free:
            L, e = int(rng.integers(1, 93)), int(rng.integers(0, E))
            row = free.pop()
            fut = "ring" if rng.random() < 1 / 3 else pool.submit(pool_read, L, e, row)
            q.append((L, e, row, fut))
        L, e, row, fut = q.popleft()
        try:
            if fut != "ring":
                fut.result()
        except OSError as ex:
            errs[kind(ex, L)] += 1
        free.append(row)
        n += 1
        if n % 10000 == 0:
            samples.append(count())
            if stop_on_emfile and errs["EMFILE"] > 100:
                break
    for _, _, _, fut in q:                                  # (the reads still in flight)
        if fut != "ring":
            try:
                fut.result()
            except OSError:
                pass
    pool.shutdown(wait=True)
    return n, errs, samples, len(threads), time.time() - t0


def legacy(root: str, seed: int, ra: int):
    """The per-thread readers of before 1.10.1, the same reads (one Reader per thread, the main thread's included)."""
    tls, readers = threading.local(), []

    def legacy_read_records(path, experts, out):
        r = getattr(tls, "reader", None)
        if r is None:
            r = tls.reader = S._storeio().Reader(timed=False)
            readers.append(r)
        for j, e in enumerate(experts):
            r.read(path, out[j], int(e) * S.HI2_REC)

    shared = S.read_records
    S.read_records = legacy_read_records
    try:
        base = S.open_fds()
        out = drive(root, N_ENTRIES, seed=seed, ra=ra, stop_on_emfile=True,
                    count=lambda: base + sum(len(r.fds) for r in readers))
    finally:
        S.read_records = shared
        for r in readers:
            r.close()
    return out


root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "out", "fd-store"))
made_root = not os.path.isdir(root)
os.makedirs(root, exist_ok=True)
made = make_store(root)
nfiles = len(made)
soft0, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(1024, hard), hard))       # docker's default soft limit
try:
    # ---- 1 + 2: the shared reader
    base = S.open_fds()
    n, errs, samples, nthr, dt = drive(root, N_ENTRIES, seed=1, ra=RA)
    late = samples[3:]
    print(f"     shared reader: {n:,} entries in {dt:.0f} s on {nthr} reader threads + the main loop; fds {base} before, "
          f"every 10,000 entries: {samples[:4]} ... {samples[-3:]}; errors {dict(errs)}", flush=True)
    check("1. at least 300,000 entries, 8 reader threads", n >= N_ENTRIES and nthr == RA, f"({n:,}, {nthr} threads)")
    check("1. no EMFILE under a soft limit of 1,024", errs["EMFILE"] == 0, f"({errs['EMFILE']})")
    check("1. /proc/self/fd flat after the first 30,000 entries", len(late) >= 20 and max(late) - min(late) <= 2,
          f"(min {min(late) if late else '-'}, max {max(late) if late else '-'} over {len(late)} samples)")
    check("1. at most one fd per file and mode", max(samples) <= base + 2 * nfiles + 4,
          f"(max {max(samples)}, {base} + {nfiles} files)")
    check("2. forced failures raise (main's loop: status 3, nothing entered): a missing file, a short file",
          errs["missing file"] > 1000 and errs["short file"] > 1000 and not [k for k in errs if "other" in k],
          f"{dict(errs)}")
    rd = S.shared_reader()
    check("2. the missing file left no fd, the short one has one",
          not [k for k in rd.fds if k[0].endswith(f"L{MISSING:02d}.hi2")] and
          len([k for k in rd.fds if k[0].endswith(f"L{SHORT:02d}.hi2")]) == 1, f"({len(rd.fds)} fds cached)")
    rd.close()

    # ---- 3: the control, the per-thread readers of before 1.10.1
    n2, errs2, samples2, nthr2, dt2 = legacy(root, seed=2, ra=RA)
    print(f"     control, per-thread readers, {nthr2} reader threads: {n2:,} entries in {dt2:.0f} s, fds every 10,000 "
          f"entries: {samples2[:4]} ... {samples2[-2:]}; errors {dict(errs2)}", flush=True)
    check("3. control: with 8 reader threads the per-thread readers hold one fd per file and thread",
          max(samples2, default=0) >= (RA + 1) * nfiles - 2 and errs2["EMFILE"] == 0,
          f"(max {max(samples2, default=0)} fds, {nfiles} files)")
    n3, errs3, samples3, nthr3, dt3 = legacy(root, seed=3, ra=12)
    print(f"     control, per-thread readers, {nthr3} reader threads: {n3:,} entries in {dt3:.0f} s, fds every 10,000 "
          f"entries: {samples3[:4]}; errors {dict(errs3)}", flush=True)
    check("3. control: with 12 reader threads they pass 1,000 fds and fail with EMFILE",
          max(samples3, default=0) > 1000 and errs3["EMFILE"] > 0,
          f"(max {max(samples3, default=0)} fds, {errs3['EMFILE']} EMFILE)")

    # ---- 4: the sidecar's start
    before, now = S.raise_nofile()
    check("4. raise_nofile lifts the soft limit", before == min(1024, hard) and now == min(65536, hard) and
          resource.getrlimit(resource.RLIMIT_NOFILE)[0] == now, f"({before} -> {now}, hard {hard})")
finally:
    resource.setrlimit(resource.RLIMIT_NOFILE, (soft0, hard))
    for p in made:
        os.remove(p)
    if made_root:
        os.rmdir(root)
print("FD FLAT CPU: " + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"), flush=True)
sys.exit(1 if fails else 0)
