import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import advice as plan
from ice_auto import Checkpoint


BOARD = [
    [0, 1, 1, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 1, 1, 1],
    [1, 1, 1, 0, 0, 1, 1, 1],
    [1, 1, 1, 1, 0, 0, 0, 1],
    [0, 0, 0, 1, 0, 0, 0, 1],
    [0, 0, 1, 0, 0, 0, 0, 1],
    [0, 0, 1, 0, 0, 0, 0, 1],
]


class DiagonalRestoreTest(unittest.TestCase):
    def checkpoint(self, *extra):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cp = Checkpoint(Path(tmp.name) / 'ice_checkpoint.json')
        predicted = plan.apply(BOARD, [[1, 0], [0, 1], [1, 1]], 6, 0)[0]
        cp.data = dict(phase='sent', board=BOARD, index=0, attempt=1,
                       pieces=[[[1, 0], [0, 1], [1, 1]], [[0, 0], [0, 1], [0, 2]],
                               [[2, 0], [2, 1], [0, 2], [1, 2], [2, 2]]],
                       batch=[[[1, 0], [0, 1], [1, 1]], [[0, 0], [0, 1], [0, 2]],
                              [[2, 0], [2, 1], [0, 2], [1, 2], [2, 2]]],
                       predicted=predicted,
                       left=[[[0, 0], [0, 1], [0, 2]], [[0, 2], [1, 2], [2, 0], [2, 1], [2, 2]]],
                       steps=57)
        actual = plan.apply(BOARD, [[1, 0], [0, 1]], 6, 0)[0]
        state = (actual, [{'cells': [(0, 0), (0, 1), (0, 2)]},
                          {'cells': [(2, 0), (2, 1), (0, 2), (1, 2), (2, 2)]}],
                 (0, 0, 540, 541))
        return cp, state, extra

    def test_misread_l_with_false_clear_restores_step(self):
        cp, state, _ = self.checkpoint()
        self.assertEqual(cp.classify(state), 'diagonal2')
        self.assertEqual(cp.restore(state, None)[1], 58)

    def test_unrelated_board_change_rejected(self):
        cp, state, _ = self.checkpoint()
        state[0][0][0] = 1
        self.assertIsNone(cp.classify(state))


if __name__ == '__main__':
    unittest.main()
