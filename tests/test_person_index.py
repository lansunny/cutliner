import unittest

import numpy as np

from mini_agent.video.person_index import Track, merged, summarize


def face(shot, spans, feature, label, count=3):
    t = Track(shot)
    for i, span in enumerate(spans):
        t.add(i, span, (0, 0, 40, 40), np.array(feature, dtype=np.float32), .9, lambda: label)
    t.count = count
    return t


class PersonIndexTest(unittest.TestCase):
    def test_cross_shot_aggregation_keeps_short_reappearances(self):
        a = face(0, [(0, 10)], [1, 0], "a")
        later = face(2, [(30, 30.25)], [.98, .2], "a", count=1)
        alone = face(4, [(50, 50.25)], [0, 1], "noise", count=1)
        people = summarize([alone, later, a], 100)
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0]["ranges"], [[0, 10], [30, 30.25]])
        self.assertAlmostEqual(people[0]["share"], .1025)

    def test_simultaneous_faces_keep_separate_groups(self):
        a = face(0, [(10, 20)], [1, 0], "a")
        lookalike = face(0, [(15, 23)], [.99, .1], "b")
        people = summarize([a, lookalike], 100)
        self.assertEqual([p["ranges"] for p in people], [[[10, 20]], [[15, 23]]])
        self.assertAlmostEqual(sum(p["share"] for p in people), .18)

    def test_union_does_not_count_blind_gaps(self):
        self.assertEqual(merged([[0, .2], (0, .25), (.25, .5), (2, 2.25), (2.1, 2.5), (4, 4)]),
                         [[0, .5], [2, 2.5]])

    def test_adjacent_shots_stay_separate_but_count_once(self):
        a = face(0, [(0, 2)], [1, 0], "a")
        b = face(1, [(2, 3)], [1, 0], "a")
        result = summarize([a, b], 10)[0]
        self.assertEqual(result["ranges"], [[0, 2], [2, 3]])
        self.assertEqual(result["visible_seconds"], 3)


if __name__ == "__main__":
    unittest.main()
