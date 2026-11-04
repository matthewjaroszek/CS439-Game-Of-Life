"""Catagolue apgcodes (extended Wechsler format).

Each phase is split into horizontal strips of 5 rows. Every column of a strip becomes one base-32 character
(top row = bit 0). Strips are joined with 'z'. Trailing zeros of a strip are dropped and runs of zeros are
compressed: 'w' = 00, 'x' = 000, 'y?' = 4..39 zeros. The canonical code is the shortest string over all phases
and all 8 orientations, ties broken alphabetically. Prefix: xs<pop> still life, xp<period> oscillator,
xq<period> spaceship.
"""
import numpy as np

CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"


def _compress_zeros(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        if s[i] != '0':
            out.append(s[i])
            i += 1
            continue
        j = i
        while j < len(s) and s[j] == '0':
            j += 1
        n = j - i
        while n > 0:
            if n >= 4:
                k = min(n, 39)
                out.append('y' + CHARS[k - 4])
                n -= k
            elif n == 3:
                out.append('x'); n = 0
            elif n == 2:
                out.append('w'); n = 0
            else:
                out.append('0'); n = 0
        i = j
    return ''.join(out)


def wechsler(a: np.ndarray) -> str:
    """Encode one cropped phase."""
    strips = []
    for r0 in range(0, a.shape[0], 5):
        block = a[r0:r0 + 5].astype(np.int64)
        weights = (1 << np.arange(block.shape[0]))[:, None]
        vals = (block * weights).sum(axis=0)
        s = ''.join(CHARS[v] for v in vals).rstrip('0')
        strips.append(_compress_zeros(s))
    return 'z'.join(strips)


def orientations(a: np.ndarray):
    for k in range(4):
        r = np.rot90(a, k)
        yield r
        yield np.fliplr(r)


def canonical(phases):
    """Return (code_without_prefix, best_array) over all phases and orientations."""
    best, best_arr = None, None
    for ph in phases:
        for o in orientations(ph):
            s = wechsler(o)
            if best is None or len(s) < len(best) or (len(s) == len(best) and s < best):
                best, best_arr = s, np.ascontiguousarray(o)
    return best, best_arr


def apgcode(kind: str, period: int, phases):
    """kind: 'still' | 'osc' | 'ship'. Returns (apgcode, canonical_phase_array)."""
    code, arr = canonical(phases)
    if kind == 'still':
        prefix = f"xs{int(phases[0].sum())}"
    elif kind == 'osc':
        prefix = f"xp{period}"
    else:
        prefix = f"xq{period}"
    return f"{prefix}_{code}", arr
