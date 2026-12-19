import unittest
from ice_auto import white_rectangle6


class WhiteRectangleTest(unittest.TestCase):
    grid = [(234,10,26,0,7), (234,10,26,0,7), (234,10,26,0,6),
            (145,84,141,66,34), (233,10,26,0,6), (144,83,142,66,35)]
    jewels = [(1,1), (1,2)]

    def test_real_grid(self):
        self.assertTrue(white_rectangle6(self.grid, self.jewels))

    def test_missing_tiles(self):
        for index in range(6):
            grid = self.grid.copy()
            grid[index] = (155,8,84,0,3)
            self.assertFalse(white_rectangle6(grid, self.jewels), index)

    def test_wrong_anchors(self):
        for anchors in ([(1,1),(1,1)], [(0,0),(1,2)], [(1,1),(1,3)]):
            self.assertFalse(white_rectangle6(self.grid, anchors))
