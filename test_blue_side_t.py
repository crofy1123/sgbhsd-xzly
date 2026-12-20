import unittest
from ice_auto import blue_side_T


class BlueSideTTest(unittest.TestCase):
    grid = [
        [189, 7, 53, 0, 3], [186, 22, 86, 0, 13],
        [140, 72, 146, 68, 35], [140, 71, 146, 68, 34],
        [156, 5, 80, 0, 2], [187, 21, 86, 0, 12],
    ]
    jewels = [(0, 1), (1, 1)]
    cells = [(1, 0), (0, 1), (1, 1), (1, 2)]

    def test_real_grid(self):
        self.assertEqual(blue_side_T(self.grid, self.jewels), self.cells)

    def test_missing_ice_or_gem(self):
        for index, value in ((1, (189, 7, 53, 0, 3)), (2, (186, 22, 86, 0, 13)),
                             (3, (186, 22, 86, 0, 13)), (5, (156, 5, 80, 0, 2))):
            bad = list(self.grid)
            bad[index] = value
            self.assertIsNone(blue_side_T(bad, self.jewels), index)

    def test_extra_background_tile_or_wrong_anchors(self):
        bad = list(self.grid)
        bad[0] = (186, 22, 86, 0, 13)
        bad[4] = (187, 21, 86, 0, 12)
        self.assertIsNone(blue_side_T(bad, self.jewels))
        self.assertIsNone(blue_side_T(self.grid, [(0, 1)]))


if __name__ == '__main__':
    unittest.main()
