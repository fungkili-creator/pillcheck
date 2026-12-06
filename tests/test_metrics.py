import math

from pillcheck.metrics import (count_mae, false_alarm_rate, mismatch_detection_rate, selective_accuracy,
                               target_check)


def test_count_mae():
    assert count_mae([10, 12, 8], [10, 11, 10]) == 1.0


def test_tray_rates_follow_plan_formulas():
    has_mismatch = [True, True, True, True, False, False, False, False, False]
    flagged = [True, True, True, False, True, False, False, False, False]
    assert mismatch_detection_rate(has_mismatch, flagged) == 0.75   # 3 of 4 mismatched trays flagged
    assert false_alarm_rate(has_mismatch, flagged) == 0.2           # 1 of 5 matching trays flagged


def test_flag_everything_is_caught_by_false_alarm_rate():
    hm = [True, False, False]
    assert mismatch_detection_rate(hm, [True] * 3) == 1.0
    assert false_alarm_rate(hm, [True] * 3) == 1.0


def test_rates_nan_when_no_trays_of_that_kind():
    assert math.isnan(mismatch_detection_rate([False], [True]))


def test_selective_accuracy():
    r = selective_accuracy(["a", "b", "c", "d"], ["a", "b", "x", "y"], [0.9, 0.8, 0.95, 0.3], 0.5)
    assert r["coverage"] == 0.75
    assert abs(r["accepted_accuracy"] - 2 / 3) < 1e-9
    assert r["wrong_and_accepted"] == 1


def test_target_check():
    assert target_check("count_mae", 0.6) == "MET"
    assert target_check("count_mae", 1.2) == "NOT MET"
    assert target_check("mismatch_detection_rate", 0.9) == "MET"
    assert target_check("classification_accuracy", None) == "not measured"
