
import numpy as np, hashlib, csv, collections, time
from scipy.ndimage import convolve, label, binary_dilation

# ---- UNCERTAIN VALUES: tune these ----
GRID = 64                 # board side length
N_RUNS = 200              # boards per density (scale up later)
DENSITIES = [0.1, 0.2, 0.3, 0.4, 0.5]
MAX_GEN = 2000            # generation cap before calling a board "unsettled"
TORUS = True              # wrap edges (True) or dead edges (False)
DILATE_ITERS = 1          # merge nearby pieces into one object before labeling
CONNECTIVITY = np.ones((3, 3), int)   # 8-connectivity
MIN_OBJ_CELLS = 1         # ignore objects smaller than this
SEED = 439
OUT_RUNS = "runs.csv"
OUT_OBJS = "objects.csv"
OUT_FREQ = "pattern_freq.csv"
# --------------------------------------

K = np.ones((3, 3), int); K[1, 1] = 0
MODE = "wrap" if TORUS else "constant"

def step(b):
    n = convolve(b, K, mode=MODE, cval=0)
    return ((n == 3) | ((b == 1) & (n == 2))).astype(np.uint8)

def h(b):
    return hashlib.md5(b.tobytes()).digest()

def simulate(b):
    seen = {h(b): 0}
    for g in range(1, MAX_GEN + 1):
        b = step(b)
        k = h(b)
        if k in seen:
            return b, seen[k], g - seen[k], g   # board, first-seen gen, period, gen
        seen[k] = g
        if not b.any():
            return b, g, 1, g
    return b, None, None, MAX_GEN

def canon(p):
    forms = []
    for r in range(4):
        q = np.rot90(p, r)
        forms += [q, np.fliplr(q)]
    keys = [(f.shape, f.tobytes()) for f in forms]
    return min(keys)

def extract(b):
    lab, n = label(binary_dilation(b, CONNECTIVITY, DILATE_ITERS) if DILATE_ITERS else b, CONNECTIVITY)
    lab = lab * b
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(ys) < MIN_OBJ_CELLS: continue
        patch = (lab[ys.min():ys.max()+1, xs.min():xs.max()+1] == i).astype(np.uint8)
        out.append(patch)
    return out

def run():
    rng = np.random.default_rng(SEED)
    freq = collections.Counter(); store = {}
    with open(OUT_RUNS, "w", newline="") as fr, open(OUT_OBJS, "w", newline="") as fo:
        wr = csv.writer(fr); wo = csv.writer(fo)
        wr.writerow(["run","density","init_pop","settled","settle_gen","period","final_pop","n_objects"])
        wo.writerow(["run","pattern_id","cells","h","w"])
        rid = 0
        for d in DENSITIES:
            for _ in range(N_RUNS):
                b0 = (rng.random((GRID, GRID)) < d).astype(np.uint8)
                b, first, per, g = simulate(b0)
                objs = extract(b)
                wr.writerow([rid, d, int(b0.sum()), first is not None, first, per, int(b.sum()), len(objs)])
                for p in objs:
                    k = canon(p); pid = hashlib.md5(repr(k).encode()).hexdigest()[:10]
                    freq[(d, pid)] += 1; store[pid] = p
                    wo.writerow([rid, pid, int(p.sum()), *p.shape])
                rid += 1
    with open(OUT_FREQ, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["density","pattern_id","count","cells"])
        for (d, pid), c in sorted(freq.items()): w.writerow([d, pid, c, int(store[pid].sum())])
    return freq

if __name__ == "__main__":
    t = time.time(); run(); print("done", round(time.time() - t, 1), "s")
