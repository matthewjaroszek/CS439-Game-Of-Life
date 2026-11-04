"""Informal names for common objects. Codes are computed from the patterns, so they always match the encoder.
Add more (name, RLE) pairs here; anything not listed gets name = None."""
from functools import lru_cache

KNOWN_PATTERNS = [
    # still lifes
    ("block", "2o$2o!"), ("beehive", "b2o$o2bo$b2o!"), ("loaf", "b2o$o2bo$bobo$2bo!"), ("boat", "2o$obo$bo!"),
    ("ship", "2o$obo$b2o!"), ("tub", "bo$obo$bo!"), ("pond", "b2o$o2bo$o2bo$b2o!"), ("barge", "bo$obo$bobo$2bo!"),
    ("long boat", "bo$obo$bobo$2b2o!"), ("eater 1", "2o$obo$2bo$2b2o!"), ("snake", "2obo$ob2o!"),
    ("aircraft carrier", "2o$o2bo$2b2o!"), ("mango", "b2o$o2bo$bo2bo$2b2o!"), ("ship-tie", "2o$obo$b2o$3b2o$3bobo$4b2o!"),
    ("long barge", "bo$obo$bobo$2bobo$3bo!"), ("long ship", "2o$obo$bobo$2b2o!"), ("integral sign", "2o$obo$2bo$2bobo$3b2o!"),
    ("boat-tie", "2o$obo$b2o$3b2o$3bobo$4bo!"),
    # oscillators
    ("blinker", "3o!"), ("toad", "b3o$3o!"), ("beacon", "2o$2o$2b2o$2b2o!"), ("clock", "2bo$obo$bobo$bo!"),
    ("pulsar", "2b3o3b3o2$o4bobo4bo$o4bobo4bo$o4bobo4bo$2b3o3b3o2$2b3o3b3o$o4bobo4bo$o4bobo4bo$o4bobo4bo2$2b3o3b3o!"),
    ("pentadecathlon", "2bo4bo$2ob4ob2o$2bo4bo!"),
    # spaceships
    ("glider", "bo$2bo$3o!"), ("LWSS", "bo2bo$o$o3bo$4o!"), ("MWSS", "3bo$bo3bo$o$o4bo$5o!"),
    ("HWSS", "3b2o$bo4bo$o$o5bo$6o!"),
]


@lru_cache(maxsize=1)
def _table() -> dict:
    from .classifier import Classifier
    from .life import parse_rle
    import numpy as np
    c = Classifier(classify_gens=64, max_obj_cells=1000, max_obj_span=200)
    table = {}
    for name, rle in KNOWN_PATTERNS:
        a = parse_rle(rle)
        ys, xs = np.nonzero(a)
        res = c.classify(xs, ys)
        if res is not None:
            table.setdefault(res.otype.apgcode, name)
    return table


def name_for(apgcode: str):
    return _table().get(apgcode)
