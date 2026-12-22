import random
import unittest
from fractions import Fraction
from itertools import permutations, product

from prophetpack.core import (
    adversarial_order,
    best_order,
    expected_random_order,
    ffd_bins,
    harmonic,
    home_pack,
    iid_expectations,
    linear_group,
    lower_bound,
    opt_bins,
    pack,
    prophet_expectations,
    slot_pack,
)

C = 12


def brute_opt(items, C):
    best = len(items)
    for assign in product(range(len(items)), repeat=len(items)):
        loads = {}
        ok = True
        for s, b in zip(items, assign):
            loads[b] = loads.get(b, 0) + s
            if loads[b] > C:
                ok = False
                break
        if ok:
            best = min(best, len(loads))
    return best


class TestOptAndRules(unittest.TestCase):
    def test_opt_vs_brute(self):
        rng = random.Random(3)
        for _ in range(40):
            items = [rng.randint(1, C) for _ in range(rng.randint(1, 7))]
            self.assertEqual(opt_bins(items, C), brute_opt(items, C))

    def test_opt_empty_and_full(self):
        self.assertEqual(opt_bins([], C), 0)
        self.assertEqual(opt_bins([C, C, C], C), 3)
        self.assertEqual(opt_bins([6, 6, 6, 6], C), 2)

    def test_rules_known(self):
        seq = [4, 4, 4, 8, 8, 8]  # small-first: BF wastes, OPT pairs
        self.assertEqual(opt_bins(seq, C), 3)
        self.assertEqual(pack(seq, C, "bf"), 4)
        self.assertEqual(pack(sorted(seq, reverse=True), C, "bf"), 3)
        self.assertEqual(pack([8, 8, 4, 4], C, "nf"), 3)
        self.assertEqual(pack([6, 6, 6], C, "wf"), 2)

    def test_pack_rejects_oversize(self):
        with self.assertRaises(ValueError):
            pack([C + 1], C, "bf")
        with self.assertRaises(ValueError):
            harmonic([0], C)

    def test_harmonic_classes(self):
        # 8,8,8 are class 1 (own bins); 4,4,4 class 3 share one bin
        self.assertEqual(harmonic([8, 4, 8, 4, 8, 4], C), 4)
        # 6,6 class 2 share; 3x4 class 4 share
        self.assertEqual(harmonic([6, 3, 6, 3, 3, 3], C), 2)

    def test_ffd_bins_valid(self):
        rng = random.Random(5)
        sizes = [rng.randint(1, C) for _ in range(30)]
        bins = ffd_bins(sizes, C)
        flat = sorted(i for b in bins for i in b)
        self.assertEqual(flat, list(range(30)))
        for b in bins:
            self.assertLessEqual(sum(sizes[i] for i in b), C)

    def test_lower_bound(self):
        self.assertEqual(lower_bound([8, 4, 8, 4], C), 2)
        self.assertEqual(lower_bound([8, 8], C), 2)


class TestPlanPolicies(unittest.TestCase):
    def test_linear_group_rounds_up(self):
        sample = [12, 11, 6, 5, 4, 1]
        grouped = linear_group(sample, 3)
        self.assertEqual(len(grouped), len(sample))
        self.assertEqual(sorted(grouped, reverse=True), [12, 12, 6, 6, 4, 4])
        self.assertGreaterEqual(sum(grouped), sum(sample))
        self.assertEqual(linear_group(sample, 6), sorted(sample, reverse=True))

    def test_slot_pack_exact_plan_is_optimal_here(self):
        items = [8, 4] * 4
        self.assertEqual(slot_pack(items, items, C), opt_bins(items, C))
        # small-first arrival still fits the reserved pattern
        self.assertEqual(slot_pack([4] * 4 + [8] * 4, items, C), 4)
        self.assertEqual(pack([4] * 4 + [8] * 4, C, "bf"), 5)

    def test_slot_pack_counts_reserved_bins(self):
        # plan reserves 2 bins, only one small item arrives
        self.assertEqual(slot_pack([4], [8, 8], C), 2)

    def test_home_pack_needs_matching_length(self):
        with self.assertRaises(ValueError):
            home_pack([4, 4], [8], C)

    def test_home_vs_slot_same_plan(self):
        # sample pattern pairs (8,4)x2; actual arrives 4,4,8,8
        plan = [8, 4, 8, 4]
        actual = [4, 4, 8, 8]
        self.assertEqual(slot_pack(actual, plan, C), 2)


class TestOrderDP(unittest.TestCase):
    def test_random_order_vs_permutations(self):
        items = [8, 8, 4, 4, 6]
        perms = set(permutations(items))
        expect = sum(Fraction(pack(list(p), C, "bf")) for p in perms) / len(perms)
        self.assertEqual(expected_random_order(items, C, "bf"), expect)

    def test_adversarial_and_best_vs_permutations(self):
        items = [8, 8, 4, 4, 6, 6]
        vals = [pack(list(p), C, "bf") for p in set(permutations(items))]
        self.assertEqual(adversarial_order(items, C, "bf"), max(vals))
        self.assertEqual(best_order(items, C, "bf"), min(vals))
        self.assertEqual(best_order(items, C, "bf"), opt_bins(items, C))

    def test_random_order_between_best_and_worst(self):
        items = [8, 4] * 4
        e = expected_random_order(items, C, "bf")
        self.assertGreater(e, opt_bins(items, C))
        self.assertLess(e, adversarial_order(items, C, "bf"))


class TestProphet(unittest.TestCase):
    def test_deterministic_distributions(self):
        dists = [[(8, Fraction(1))], [(4, Fraction(1))]] * 2
        t = prophet_expectations(dists, C)
        self.assertEqual(t["opt"], 2)
        self.assertEqual(t["sample_slot"], 2)
        self.assertEqual(t["sample_home"], 2)
        self.assertEqual(t["mean_slot"], 2)

    def test_expectations_are_fractions_and_ordered(self):
        dist = [(8, Fraction(1, 2)), (4, Fraction(1, 2))]
        t = prophet_expectations([dist] * 6, C)
        for v in t.values():
            self.assertIsInstance(v, Fraction)
        self.assertLessEqual(t["opt"], t["bf"])
        self.assertLessEqual(t["opt"], t["sample_slot"])
        self.assertLessEqual(t["oracle_slot"], t["sample_slot"] + 1)

    def test_iid_matches_prophet_without_sample(self):
        dist = [(8, Fraction(1, 3)), (4, Fraction(2, 3))]
        a = iid_expectations(dist, 5, C)
        b = prophet_expectations([dist] * 5, C)
        for k in a:
            self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
