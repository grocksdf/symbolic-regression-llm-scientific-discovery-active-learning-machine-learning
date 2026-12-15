import numpy as np
import pytest

from scripts.r2_abstention import select_supported_mechanism


@pytest.mark.parametrize('power', (2, 3))
def test_abstains_without_support_and_keeps_identifiable_mechanism(power):
    rng = np.random.default_rng(216)
    for low, high, expected in ((.99, 1.01, None), (.1, 1.9, str(power))):
        x = rng.uniform(low, high, size=128)
        predictions = {'parent':x, '2':x + (x-1)**2, '3':x + (x-1)**3}
        y = predictions[str(power)] + rng.normal(0, .04, size=x.shape)
        assert select_supported_mechanism(y, predictions, parent='parent')['selected'] == expected


def test_abstains_when_rivals_both_beat_parent_but_make_identical_predictions():
    x = np.full(64, 2.)
    predictions = {'parent':x, '2':x+(x-1)**2, '3':x+(x-1)**3}
    outcome = select_supported_mechanism(predictions['2'], predictions, parent='parent')
    assert outcome['status'] == 'abstain'
    assert all(r['passed'] for r in outcome['comparisons'] if r['rival'] == 'parent')
