import numpy as np
import pytest

from gol.classifier import Classifier
from gol.life import parse_rle
from gol.names import name_for

# Known Catagolue apgcodes
KNOWN = {
    "2o$2o!": "xs4_33",                       # block
    "b2o$o2bo$b2o!": "xs6_696",               # beehive
    "b2o$o2bo$bobo$2bo!": "xs7_2596",         # loaf
    "2o$obo$bo!": "xs5_253",                  # boat
    "2o$obo$b2o!": "xs6_356",                 # ship
    "bo$obo$bo!": "xs4_252",                  # tub
    "b2o$o2bo$o2bo$b2o!": "xs8_6996",         # pond
    "3o!": "xp2_7",                           # blinker
    "b3o$3o!": "xp2_7e",                      # toad
    "2o$2o$2b2o$2b2o!": "xp2_318c",           # beacon
    "2bo4bo$2ob4ob2o$2bo4bo!": "xp15_4r4z4r4",  # pentadecathlon
    "bo$2bo$3o!": "xq4_153",                  # glider
    "bo2bo$o$o3bo$4o!": "xq4_6frc",           # LWSS
}


def classify(rle):
    a = parse_rle(rle)
    ys, xs = np.nonzero(a)
    return Classifier(max_obj_cells=1000, max_obj_span=200).classify(xs, ys)


@pytest.mark.parametrize("rle,code", KNOWN.items())
def test_known_codes(rle, code):
    assert classify(rle).otype.apgcode == code


def test_orientation_and_phase_independent():
    g = parse_rle("bo$2bo$3o!")
    c = Classifier()
    codes = set()
    for k in range(4):
        for flip in (False, True):
            a = np.rot90(g, k)
            a = np.fliplr(a) if flip else a
            ys, xs = np.nonzero(a)
            codes.add(c.classify(xs, ys).otype.apgcode)
    assert codes == {"xq4_153"}


def test_names():
    assert name_for("xs4_33") == "block"
    assert name_for("xq4_153") == "glider"
    assert name_for("xs99_doesnotexist") is None
