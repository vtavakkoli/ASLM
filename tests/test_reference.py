import math
import unittest
from aslm.math import dct_rows, tiers, accepted_prefix
from aslm.config import Config
from aslm.data import split_for


class ReferenceTests(unittest.TestCase):
    def test_dct_orthogonality(self):
        for size in (2, 4, 8, 16):
            rows = dct_rows(size)
            for i, a in enumerate(rows):
                for j, b in enumerate(rows):
                    self.assertAlmostEqual(sum(x*y for x,y in zip(a,b)), float(i==j), places=10)

    def test_tiers(self):
        self.assertEqual(tiers(4, 20), [4,8,16,20])
        self.assertEqual(tiers(16, 16), [16])
        with self.assertRaises(ValueError):
            tiers(0, 5)

    def test_accepted_prefix(self):
        self.assertEqual(accepted_prefix([1,2,3], [1,9,3]), 1)
        self.assertEqual(accepted_prefix([1,2], [1,2]), 2)
        self.assertEqual(accepted_prefix([], []), 0)

    def test_config(self):
        with self.assertRaises(ValueError):
            Config(tile=8, k=65)
        with self.assertRaises(ValueError):
            Config(d_model=64, heads=3)
        self.assertTrue(Config(variant="native").native)

    def test_document_split(self):
        self.assertEqual(split_for(" story "), split_for("story"))
        self.assertEqual(set(split_for(str(i)) for i in range(1000)), {"train","val","test"})
