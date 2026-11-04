"""Low-level Life helpers on small numpy arrays (rule B3/S23)."""
import numpy as np


def neighbor_counts(p: np.ndarray) -> np.ndarray:
    """Neighbor counts for p[1:-1, 1:-1] (p must already be padded by at least 1)."""
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
            + p[1:-1, :-2] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:])


def rule(n: np.ndarray, center: np.ndarray) -> np.ndarray:
    return ((n == 3) | ((n == 2) & (center == 1))).astype(np.uint8)


def crop(a: np.ndarray):
    """Crop to the bounding box of live cells. Returns (cropped, row_offset, col_offset) or (empty, 0, 0)."""
    ra = a.any(axis=1)
    if not ra.any():
        return np.zeros((0, 0), np.uint8), 0, 0
    ca = a.any(axis=0)
    r0 = int(ra.argmax()); r1 = len(ra) - int(ra[::-1].argmax())
    c0 = int(ca.argmax()); c1 = len(ca) - int(ca[::-1].argmax())
    return a[r0:r1, c0:c1], r0, c0


def step_free(a: np.ndarray):
    """One generation of a cropped pattern on an empty infinite plane.
    Returns (new_cropped, d_row, d_col): offset of the new array's origin relative to the old one."""
    h, w = a.shape
    p = np.zeros((h + 4, w + 4), np.uint8)
    p[2:-2, 2:-2] = a
    new = rule(neighbor_counts(p), p[1:-1, 1:-1])   # covers a padded by 1 -> origin (-1, -1)
    c, r0, c0 = crop(new)
    return c, r0 - 1, c0 - 1


def parse_rle(text: str) -> np.ndarray:
    """Parse RLE (LifeWiki format) into a uint8 array (rows = y)."""
    lines = [l for l in text.strip().splitlines() if not l.startswith('#') and not l.strip().startswith('x')]
    body = ''.join(lines)
    pts, x, y, num = [], 0, 0, ''
    for ch in body:
        if ch.isdigit():
            num += ch
            continue
        n = int(num) if num else 1
        num = ''
        if ch in 'b.':
            x += n
        elif ch == '$':
            y += n
            x = 0
        elif ch == '!':
            break
        elif ch.isalpha():
            pts.extend((x + i, y) for i in range(n))
            x += n
    if not pts:
        return np.zeros((0, 0), np.uint8)
    w = max(p[0] for p in pts) + 1
    h = max(p[1] for p in pts) + 1
    a = np.zeros((h, w), np.uint8)
    for px, py in pts:
        a[py, px] = 1
    return a


def to_rle(a: np.ndarray) -> str:
    a, _, _ = crop(a)
    if a.size == 0:
        return '!'
    rows = []
    for r in a:
        s, i = '', 0
        while i < len(r):
            j = i
            while j < len(r) and r[j] == r[i]:
                j += 1
            run = j - i
            if r[i] or j < len(r):   # drop trailing dead cells
                s += (str(run) if run > 1 else '') + ('o' if r[i] else 'b')
            i = j
        rows.append(s)
    return '$'.join(rows) + '!'
