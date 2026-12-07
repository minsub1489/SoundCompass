import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_streams import compare  # noqa: E402


def msg(src, events):
    return {"v": 1, "src": src, "mode": "ground_truth" if src == "ue" else "stereo", "t": 0, "events": events}


def ev(i, cls, az, fb=1):
    return {"id": i, "cls": cls, "conf": 1, "az": az, "fb": fb, "level": 0.5}


def rec(recv, src, events):
    return {"recv": recv, "msg": msg(src, events)}


class CompareTest(unittest.TestCase):
    def test_perfect_pairing(self):
        records = []
        for k, (cls, az) in enumerate([("Gunshot", 0), ("Door", 90), ("Voice", -90)]):
            records.append(rec(10.0 * k, "ue", [ev(k, cls, az)]))
            records.append(rec(10.0 * k + 0.15, "model", [ev(100 + k, cls, az + 5)]))
        r = compare(records)
        self.assertEqual(r["recall"], 1.0)
        self.assertEqual(r["class_acc"], 1.0)
        self.assertAlmostEqual(r["az_mae"], 5.0)
        self.assertAlmostEqual(r["latency_ms_median"], 150.0)

    def test_late_is_missed(self):
        r = compare([rec(0.0, "ue", [ev(1, "Door", 0)]), rec(1.2, "model", [ev(9, "Door", 0)])])
        self.assertEqual(r["recall"], 0.0)

    def test_wrong_class_counted(self):
        r = compare([rec(0.0, "ue", [ev(1, "Door", 30)]), rec(0.2, "model", [ev(9, "Gunshot", 30)])])
        self.assertEqual(r["recall"], 1.0)
        self.assertEqual(r["class_acc"], 0.0)
        self.assertNotEqual(r["latency_ms_median"], r["latency_ms_median"])  # NaN: no same-class pair

    def test_front_back(self):
        r = compare([rec(0.0, "ue", [ev(1, "Door", 150)]), rec(0.2, "model", [ev(9, "Door", 30)])], max_az_err=180.0)
        self.assertEqual(r["front_back_rate"], 1.0)

    def test_folded_stereo_pairs_by_mirror(self):
        # A stereo model folds 150 to 30 (fb 0): it is found, and counted as a front/back confusion.
        r = compare([rec(0.0, "ue", [ev(1, "Door", 150)]), rec(0.2, "model", [ev(9, "Door", 30, fb=0)])])
        self.assertEqual(r["recall"], 1.0)
        self.assertEqual(r["front_back_rate"], 1.0)
        self.assertAlmostEqual(r["az_mae"], 120.0)

    def test_trusted_azimuth_does_not_use_mirror(self):
        r = compare([rec(0.0, "ue", [ev(1, "Door", 150)]), rec(0.2, "model", [ev(9, "Door", 30, fb=1)])])
        self.assertEqual(r["recall"], 0.0)

    def test_repeated_frames_are_one_onset(self):
        records = [rec(0.03 * k, "ue", [ev(1, "Door", 0)]) for k in range(10)]
        records.append(rec(0.1, "model", [ev(5, "Door", 0)]))
        r = compare(records)
        self.assertEqual(r["n_truth"], 1)
        self.assertEqual(r["recall"], 1.0)

    def test_two_pass_prefers_exact_class_and_computes_precision_f1_fragmentation(self):
        records = [
            rec(0.0, "ue", [{**ev(1, "Door", 0), "dist_bin": "near"}]),
            rec(0.1, "model", [ev(10, "Gunshot", 5)]),
            rec(0.2, "model", [{**ev(11, "Door", 0), "dist_bin": "near"}]),
            rec(0.3, "model", [ev(12, "Door", 0)]),
        ]
        r = compare(records)
        self.assertEqual(r["recall"], 1.0)
        self.assertEqual(r["class_acc"], 1.0)
        self.assertAlmostEqual(r["precision"], 1.0 / 3.0)
        self.assertAlmostEqual(r["f1"], 0.5)
        self.assertAlmostEqual(r["fragmentation"], 3.0)
        self.assertEqual(r["dist_bin_acc"], 1.0)
        self.assertAlmostEqual(r["per_class"]["Door"]["f1"], 2.0 / 3.0)

    def test_dist_bin_precision_and_two_stage_promotion(self):
        truth_ev = {**ev(1, "Footstep", 45), "dist_bin": "near"}
        dir_ev = {**ev(10, "Unknown", 42), "stage": "direction"}
        cls_ev = {**ev(10, "Footstep", 44), "stage": "classified", "dist_bin": "near"}
        extra_fp = ev(11, "Gunshot", -90)
        records = [
            rec(1.00, "webtestbed", [truth_ev]),
            rec(1.04, "model", [dir_ev]),
            rec(1.22, "model", [cls_ev, extra_fp]),
        ]
        r = compare(records, truth_src="webtestbed")
        self.assertEqual(r["recall"], 1.0)
        self.assertAlmostEqual(r["precision"], 0.5)
        self.assertEqual(r["class_acc"], 1.0)
        self.assertEqual(r["dist_bin_acc"], 1.0)
        self.assertAlmostEqual(r["direction_latency_ms_median"], 40.0)
        self.assertAlmostEqual(r["latency_ms_median"], 220.0)
        self.assertEqual(r["per_class"]["Footstep"]["correct"], 1)


if __name__ == "__main__":
    unittest.main()
