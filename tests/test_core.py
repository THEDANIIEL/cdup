import unittest

from cdup_reference import bottleneck_report, mark_bottleneck_states, allocate_visits


class CDUPReferenceTests(unittest.TestCase):
    def test_reach_is_cumulative_and_cutoff_is_first_stage_below_threshold(self):
        episodes = [
            {"furthest_stage": "purchase"},
            {"furthest_stage": "product"},
            {"furthest_stage": "results"},
            {"furthest_stage": "results"},
        ]
        report = bottleneck_report(episodes, ["search", "results", "product", "purchase"], threshold=0.75)
        self.assertEqual(report["reach_counts"], [4, 4, 2, 1])
        self.assertEqual(report["bottleneck_index"], 2)
        self.assertEqual(report["bottleneck_stage"], "product")

    def test_threshold_comparison_is_strict(self):
        episodes = [{"furthest_stage": "a"}, {"furthest_stage": "b"}]
        report = bottleneck_report(episodes, ["a", "b"], threshold=0.50001)
        self.assertEqual(report["bottleneck_index"], 1)

    def test_states_at_and_after_cutoff_are_bottleneck_states(self):
        states = [
            {"state_id": "1", "stage": "search"},
            {"state_id": "2", "stage": "product"},
            {"state_id": "3", "stage": "purchase"},
        ]
        marked = mark_bottleneck_states(states, ["search", "results", "product", "purchase"], 2)
        self.assertEqual([row["bottleneck"] for row in marked], [False, True, True])

    def test_allocation_preserves_total_and_upsamples_bottleneck_group(self):
        ids = [f"s{i}" for i in range(10)]
        flags = [True, True] + [False] * 8
        visits = allocate_visits(ids, flags, total_passes=20, ratio=8)
        self.assertEqual(sum(visits), 20)
        self.assertEqual(sum(visits[:2]), 12)
        self.assertTrue(all(count >= 1 for count in visits))

    def test_no_bottleneck_falls_back_to_uniform(self):
        ids = ["a", "b", "c"]
        visits = allocate_visits(ids, [False] * 3, total_passes=9, ratio=8)
        self.assertEqual(visits, [3, 3, 3])

    def test_allocator_is_deterministic_and_keeps_each_group_near_even(self):
        ids = ["c", "b", "a", "d", "e"]
        flags = [True, True, True, False, False]
        first = allocate_visits(ids, flags, total_passes=17, ratio=3, seed=9)
        second = allocate_visits(ids, flags, total_passes=17, ratio=3, seed=9)
        self.assertEqual(first, second)
        self.assertLessEqual(max(first[:3]) - min(first[:3]), 1)
        self.assertLessEqual(max(first[3:]) - min(first[3:]), 1)

    def test_invalid_reach_and_allocation_inputs_fail(self):
        with self.assertRaises(ValueError):
            bottleneck_report([], ["a"])
        with self.assertRaises(ValueError):
            bottleneck_report([{"furthest_stage": "z"}], ["a", "b"])
        with self.assertRaises(ValueError):
            allocate_visits(["a", "a"], [True, False], 4)
        with self.assertRaises(ValueError):
            allocate_visits(["a", "b"], [True, False], 1)


if __name__ == "__main__":
    unittest.main()
