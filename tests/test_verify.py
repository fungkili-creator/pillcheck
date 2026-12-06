from pillcheck.results import Classification, Detection, PillStatus, TrayStatus
from pillcheck.verify import MESSAGES, verify_tray


def det():
    return Detection((0, 0, 10, 10), 0.9)


def cls(k, conf=0.95, margin=0.9):
    return Classification(k, conf, margin, [(k, conf)])


def run(preds, expected=None, thr=0.7, margin=0.0):
    return verify_tray([det() for _ in preds], preds, expected_class=expected, conf_threshold=thr,
                       margin_threshold=margin)


def test_all_match_with_expected():
    r = run([cls("A")] * 4, expected="A")
    assert r.status == TrayStatus.MATCH
    assert r.message == "All pills match -- pharmacist verification required"
    assert r.count == 4 and not r.flagged and r.note == ""


def test_confident_mismatch_with_expected():
    r = run([cls("A"), cls("A"), cls("B")], expected="A")
    assert r.status == TrayStatus.MISMATCH
    assert r.message == "Mismatch found -- please verify"
    assert [p.status for p in r.pills] == [PillStatus.MATCH, PillStatus.MATCH, PillStatus.MISMATCH]
    assert r.flagged


def test_every_pill_differs_from_expected():
    r = run([cls("B")] * 3, expected="A")
    assert r.status == TrayStatus.MISMATCH
    assert all(p.status == PillStatus.MISMATCH for p in r.pills)


def test_low_confidence_gives_uncertain():
    r = run([cls("A"), cls("A", conf=0.4)], expected="A")
    assert r.status == TrayStatus.UNCERTAIN
    assert r.message == "Uncertain identification -- manual verification required"
    assert r.pills[1].display_name == "Uncertain"
    assert r.flagged


def test_mismatch_takes_priority_over_uncertain():
    r = run([cls("A"), cls("B"), cls("A", conf=0.3)], expected="A")
    assert r.status == TrayStatus.MISMATCH


def test_low_confidence_wrong_class_is_uncertain_not_mismatch():
    r = run([cls("A"), cls("B", conf=0.5)], expected="A")
    assert r.status == TrayStatus.UNCERTAIN


def test_margin_threshold():
    r = run([cls("A", conf=0.8, margin=0.05)], expected="A", margin=0.2)
    assert r.status == TrayStatus.UNCERTAIN


def test_no_expected_uses_majority_and_adds_note():
    r = run([cls("A"), cls("A"), cls("B")])
    assert r.status == TrayStatus.MISMATCH
    assert r.reference_class == "A"
    assert r.pills[2].status == PillStatus.MISMATCH
    assert "only checked" in r.note


def test_no_expected_all_consistent():
    r = run([cls("C")] * 5)
    assert r.status == TrayStatus.MATCH and r.reference_class == "C"


def test_majority_tie_broken_by_confidence():
    r = run([cls("A", 0.8), cls("B", 0.99)])
    assert r.reference_class == "B"
    assert r.status == TrayStatus.MISMATCH


def test_no_pills():
    r = run([], expected="A")
    assert r.status == TrayStatus.NO_PILLS and r.count == 0 and not r.flagged


def test_messages_match_plan_wording():
    assert MESSAGES[TrayStatus.MATCH] == "All pills match -- pharmacist verification required"
    assert MESSAGES[TrayStatus.MISMATCH] == "Mismatch found -- please verify"
    assert MESSAGES[TrayStatus.UNCERTAIN] == "Uncertain identification -- manual verification required"


def test_describe_used_for_names():
    lookup = {"A": {"drug_name": "Metformin", "active_ingredient": "Metformin HCl", "strength": "500 mg"}}
    r = verify_tray([det()], [cls("A")], "A", 0.7, describe=lambda k: lookup[k])
    assert r.pills[0].display_name == "Metformin"
    assert r.pills[0].active_ingredient == "Metformin HCl"
    assert r.counts_by_name() == {"Metformin": 1}


def _emb(v):
    import numpy as np
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_tray_consistency_rescues_lookalike_but_not_foreign_pill():
    a = [Classification("A", 0.99, 0.9, [("A", 0.99)], embedding=_emb([1, 0.05, 0])) for _ in range(3)]
    same = Classification("A", 0.6, 0.3, [("A", 0.6)], embedding=_emb([1, 0.1, 0]))      # low conf, looks like tray
    foreign = Classification("A", 0.6, 0.3, [("A", 0.6)], embedding=_emb([0, 1, 0]))     # low conf, looks different
    r = verify_tray([det() for _ in range(4)], a + [same], "A", 0.9, tray_consistency_threshold=0.1)
    assert r.status == TrayStatus.MATCH and r.pills[3].tray_matched
    r = verify_tray([det() for _ in range(4)], a + [foreign], "A", 0.9, tray_consistency_threshold=0.1)
    assert r.status == TrayStatus.UNCERTAIN and not r.pills[3].tray_matched


def test_tray_consistency_never_rescues_other_class_or_without_anchors():
    other = Classification("B", 0.6, 0.3, [("B", 0.6)], embedding=_emb([1, 0, 0]))
    a = [Classification("A", 0.99, 0.9, [("A", 0.99)], embedding=_emb([1, 0, 0])) for _ in range(3)]
    r = verify_tray([det() for _ in range(4)], a + [other], "A", 0.9, tray_consistency_threshold=0.5)
    assert r.status == TrayStatus.UNCERTAIN
    lone = [Classification("A", 0.6, 0.3, [("A", 0.6)], embedding=_emb([1, 0, 0])) for _ in range(3)]
    r = verify_tray([det() for _ in range(3)], lone, "A", 0.9, tray_consistency_threshold=0.5)
    assert r.status == TrayStatus.UNCERTAIN
