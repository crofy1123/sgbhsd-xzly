import unittest
from itertools import combinations
from ice_auto import white_column5


class WhiteColumnTest(unittest.TestCase):
    blank = (191, 3, 52, 0, 1)
    ice = (233, 10, 25, 0, 6)
    gem = (195, 50, 150, 60, 25)

    def grid(self, rows):
        grid = [self.blank] * 25
        for row in range(5):
            grid[row*5+2] = self.gem if row in rows else self.ice
        return grid

    def test_positions(self):
        for n in (2, 3):
            for rows in combinations(range(5), n):
                with self.subTest(rows=rows):
                    self.assertTrue(white_column5(self.grid(rows), rows))

    def test_missing_or_extra_tile(self):
        rows = (1, 2, 4)
        for i in range(25):
            if i % 5 in (1, 2, 3):
                grid = self.grid(rows)
                grid[i] = self.blank if i % 5 == 2 else self.ice
                self.assertFalse(white_column5(grid, rows), i)

    def test_conflicting_anchors(self):
        grid = self.grid((1, 2, 4))
        for rows in ((1, 2), (0, 2, 4), (1, 1, 4), (1, 2, 5)):
            self.assertFalse(white_column5(grid, rows))
