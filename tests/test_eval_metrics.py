import pytest

from eval.run_triage_eval import metrics


def test_metrics_small_example():
    gold = ["emergency", "emergency", "soon", "home"]
    pred = ["emergency", "home", "emergency", None]  # None = unparsed, counted as "soon"
    m = metrics(gold, pred)
    assert m["n"] == 4
    assert m["accuracy"] == 0.25
    assert m["under_triage_rate"] == 0.25  # emergency -> home
    assert m["over_triage_rate"] == 0.5  # soon -> emergency, home -> soon
    assert m["emergency_recall"] == 0.5
    # only "emergency" has a non-zero F1 (0.5); home and soon are 0
    assert m["macro_f1"] == pytest.approx(0.5 / 3)
    assert m["confusion"]["home->soon"] == 1


def test_metrics_perfect_predictions():
    gold = ["home", "soon", "emergency"]
    m = metrics(gold, list(gold))
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert m["under_triage_rate"] == 0.0 and m["over_triage_rate"] == 0.0


def test_emergency_recall_is_none_without_emergencies():
    assert metrics(["home", "soon"], ["home", "soon"])["emergency_recall"] is None
