import math
import unittest
from runners.orders import halving_pairs, halving_triples


class HalvingOrderTests(unittest.TestCase):
    def test_manuscript_levels(self):
        levels = [1 / n for n in (100, 150, 200, 300, 400, 600, 800)]
        pairs = list(halving_pairs(levels))
        triples = list(halving_triples(levels))
        self.assertEqual(len(pairs), 5)
        self.assertEqual([round(1 / row[0]) for row in triples], [100, 150, 200])
        for a, b, c in triples:
            for order in (4, 6):
                rate = math.log2((a ** order - b ** order) / (b ** order - c ** order))
                self.assertAlmostEqual(rate, order)

    def test_no_adjacent_unequal_pairs(self):
        self.assertEqual(list(halving_pairs([1 / 100, 1 / 150])), [])
        self.assertEqual(list(halving_triples([1 / 100, 1 / 200])), [])

    def test_smoke_levels(self):
        self.assertEqual(list(halving_triples([0.01, 0.005, 0.0025])), [(0.01, 0.005, 0.0025)])


if __name__ == "__main__":
    unittest.main()
