import unittest
from ice_auto import white_elbow


class WhiteElbowTest(unittest.TestCase):
    grid = [
        [192, 4, 62, 0, 2], [202, 13, 49, 0, 4], [213, 3, 37, 0, 1], [213, 8, 36, 0, 2], [212, 5, 38, 0, 2],
        [202, 5, 43, 0, 2], [227, 22, 35, 0, 9], [227, 22, 35, 0, 9], [227, 22, 35, 0, 9], [193, 6, 52, 0, 2],
        [181, 7, 61, 0, 2], [168, 71, 131, 52, 48], [172, 7, 70, 0, 2], [171, 8, 70, 0, 3], [169, 8, 71, 0, 3],
        [158, 9, 81, 0, 3], [188, 45, 147, 52, 37], [149, 7, 89, 0, 3], [146, 9, 92, 0, 3], [146, 6, 91, 0, 4],
        [135, 3, 101, 0, 3], [137, 6, 97, 0, 3], [135, 8, 99, 0, 3], [132, 7, 101, 0, 2], [130, 8, 104, 0, 2],
    ]
    jewels = [(0, 1), (0, 2)]

    def test_real_grid(self):
        self.assertEqual(white_elbow(self.grid, self.jewels),
                         [(0, 0), (1, 0), (2, 0), (0, 1), (0, 2)])

    def test_missing_tile_or_gem(self):
        for index in (6, 7, 8, 11, 16):
            bad = list(self.grid)
            bad[index] = (150, 8, 90, 0, 3)
            self.assertIsNone(white_elbow(bad, self.jewels), index)

    def test_extra_outer_tile(self):
        bad = list(self.grid)
        bad[0] = (230, 20, 30, 0, 7)
        self.assertIsNone(white_elbow(bad, self.jewels))


if __name__ == '__main__':
    unittest.main()
