"""Ranking scores must use probabilities and remain separate from selection."""
import numpy as np
import pandas as pd
import pytest

from sms_spam.model import metrics, select_threshold
from sms_spam.reporting import aggregate_scores, robustness_changes


def test_ap_known_ranking_and_threshold_independence():
    y = np.array([1, 0, 1, 0])
    probability = np.array([0.9, 0.8, 0.7, 0.1])
    first = metrics(y, probability >= 0.5, probability)
    second = metrics(y, probability >= 0.85, probability)
    assert first['spam_ap'] == pytest.approx((1 + 2 / 3) / 2)
    assert second['spam_ap'] == first['spam_ap']
    assert first['spam_f1'] != second['spam_f1']
    _, selected = select_threshold(y, probability, [0.5, 0.85])
    assert 'spam_ap' not in selected  # threshold search remains the original F1 rule
    assert selected['spam_f1'] == first['spam_f1']


@pytest.mark.parametrize('probability', [[0.1], [np.nan, 0.2], [0.1, np.inf],
                                        [-0.1, 0.2], [0.1, 1.1], [[0.1, 0.2]]])
def test_invalid_probability_vectors_rejected(probability):
    with pytest.raises(ValueError, match='probabilities'):
        metrics([0, 1], [0, 1], probability)


def test_ap_without_positive_examples_is_missing():
    assert np.isnan(metrics([0, 0], [0, 1], [0.1, 0.9])['spam_ap'])
    assert np.isnan(metrics([], [], [])['spam_ap'])


def test_ap_aggregation_and_changes_have_correct_units():
    scores = pd.DataFrame([
        dict(model='word_baseline', condition=condition, seed=seed,
             spam_ap=ap, spam_f1=f1)
        for seed, ap, f1 in [(42, 0.8, 0.7), (43, 0.9, 0.8)]
        for condition, ap, f1 in [('clean', ap, f1), ('space', ap - 0.1, f1 - 0.2)]
    ])
    summary = aggregate_scores(scores, ['model', 'condition']).set_index('condition')
    assert summary.loc['clean', 'spam_ap_mean'] == pytest.approx(0.85)
    assert summary.loc['clean', 'spam_ap_std'] == pytest.approx(np.std([0.8, 0.9], ddof=1))
    changes = robustness_changes(scores)
    assert np.allclose(changes.spam_ap_change_pp, -10)
    assert np.allclose(changes.f1_drop_pp, 20)
