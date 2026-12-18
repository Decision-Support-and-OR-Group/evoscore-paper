from strip_packing.environment.item import RectangularItem


def test_item_creation():
    item = RectangularItem(width=5, height=3, uid=1)
    assert item.width == 5
    assert item.height == 3
    assert item.uid == 1


def test_item_area():
    item = RectangularItem(width=4, height=6)
    assert item.area == 24


def test_item_rotation():
    item = RectangularItem(width=4, height=6, uid=7)
    rotated = item.rotated()
    assert rotated.width == 6
    assert rotated.height == 4
    assert rotated.uid == 7


def test_item_default_uid():
    item = RectangularItem(width=2, height=3)
    assert item.uid == 0
