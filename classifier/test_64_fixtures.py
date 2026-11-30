import unittest

import numpy as np

from build_64_fixtures import ROOT, load_dataset, sample


class LargerFixtureTests(unittest.TestCase):
    def test_letter_128_references_and_all_features(self):
        x, y, train, test, _ = load_dataset("letter16", 16)
        tasks = sample(x, y, test, 3, "letter16", 42, references=128)
        self.assertEqual(tasks["context_x"].shape, (3, 1, 128, 16))
        self.assertEqual(tasks["target_x"].shape, (3, 1, 4, 16))
        self.assertTrue(all(len(np.unique(row)) == 132 for row in tasks["row_ids"]))
        self.assertTrue(np.isin(tasks["row_ids"], test).all())
        self.assertFalse(np.intersect1d(train, tasks["row_ids"]).size)
        for labels in tasks["context_y"][:, 0, :, 0]:
            np.testing.assert_array_equal(np.bincount(labels.astype(int), minlength=16),
                                          np.full(16, 8))

    def test_real_pools_are_disjoint_and_tasks_have_fixed_shape(self):
        for kind in ("binary", "letter16", "airfoil", "energy"):
            with self.subTest(kind=kind):
                x, y, train, test, _ = load_dataset(kind)
                self.assertFalse(np.intersect1d(train, test).size)
                tasks = sample(x, y, test, 3, kind, 42)
                self.assertEqual(tasks["context_x"].shape, (3, 1, 64, 8))
                self.assertEqual(tasks["context_y"].shape, (3, 1, 64, 1))
                self.assertEqual(tasks["target_x"].shape, (3, 1, 4, 8))
                self.assertTrue(all(len(np.unique(row)) == 68 for row in tasks["row_ids"]))
                self.assertTrue(np.isin(tasks["row_ids"], test).all())
                if kind == "letter16":
                    for labels in tasks["context_y"][:, 0, :, 0]:
                        np.testing.assert_array_equal(np.bincount(labels.astype(int), minlength=16),
                                                      np.full(16, 4))
                if kind == "airfoil":
                    np.testing.assert_array_equal(tasks["context_x"][..., 5:], 0)
                    np.testing.assert_array_equal(tasks["target_x"][..., 5:], 0)
                if kind == "energy":
                    self.assertTrue(np.all(x[train].std(axis=0) > 0))
                    split = ROOT.parent / "regressor" / "benchmark-building-energy" / "split.npz"
                    with np.load(split, allow_pickle=False) as archive:
                        groups = archive["feature_groups"]
                    self.assertFalse(np.intersect1d(groups[train], groups[test]).size)
                    tasks = sample(x, y, train, 3, kind, 42, query_pool=test)
                    self.assertTrue(np.isin(tasks["row_ids"][:, :64], train).all())
                    self.assertTrue(np.isin(tasks["row_ids"][:, 64:], test).all())
                    self.assertFalse(np.intersect1d(tasks["row_ids"][:, :64],
                                                    tasks["row_ids"][:, 64:]).size)


if __name__ == "__main__":
    unittest.main()
