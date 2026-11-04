import numpy as np

from gol.classifier import Classifier
from gol.life import parse_rle


def cl(rle, **kw):
    a = parse_rle(rle)
    ys, xs = np.nonzero(a)
    return Classifier(**kw).classify(xs, ys)


def test_block_still():
    r = cl("2o$2o!")
    assert r.otype.kind == "still" and r.otype.period == 1


def test_blinker_p2():
    r = cl("3o!")
    assert r.otype.kind == "osc" and r.otype.period == 2


def test_glider():
    r = cl("bo$2bo$3o!")
    assert r.otype.kind == "ship" and r.otype.period == 4
    assert (r.dx, r.dy) == (1, 1)
    assert r.otype.speed == "c/4" and r.otype.direction == "diagonal"
    assert len(r.phases) == 4


def test_lwss_speed():
    r = cl("bo2bo$o$o3bo$4o!")
    assert r.otype.speed == "c/2" and r.otype.direction == "orthogonal"


def test_methuselah_is_active():
    assert cl("b2o$2o$bo!") is None


def test_quick_vs_deep():
    c = Classifier(classify_gens=64, quick_gens=8)
    a = parse_rle("2bo4bo$2ob4ob2o$2bo4bo!")    # P15
    ys, xs = np.nonzero(a)
    assert c.classify(xs, ys, deep=False) is None
    assert c.classify(xs, ys, deep=True).otype.period == 15
