"""A fixed abstention rule for IID paired validation rows and frozen hypotheses."""
from itertools import permutations

import numpy as np
from scipy.stats import binom


ALPHA = 0.05


def select_supported_mechanism(targets, predictions, *, parent):
    """Return a candidate only if it beats each frozen comparison.

    Uses squared-error improvement and a one-sided paired sign test, with ties
    counted as non-wins and Bonferroni over all directed comparisons. Inputs
    must be frozen before an IID validation split is observed. The sign test
    tests frequency of improvement, not the expected squared-error gain.
    """
    y = np.asarray(targets, dtype=float)
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError('finite nonempty validation targets required')
    if parent not in predictions or len(predictions) < 3:
        raise ValueError('include a frozen parent and at least two rival candidates')
    errors = {}
    with np.errstate(over='raise', invalid='raise'):
        for name, value in predictions.items():
            prediction = np.asarray(value, dtype=float)
            if prediction.shape != y.shape or not np.isfinite(prediction).all():
                raise ValueError('validation predictions must be finite and aligned')
            errors[name] = (prediction - y) ** 2
        pairs = list(permutations(errors, 2))
        evidence = []
        for candidate, rival in pairs:
            gain = errors[rival] - errors[candidate]
            wins = int(np.count_nonzero(gain > 0))
            p_adjusted = min(1., len(pairs) * float(binom.sf(wins - 1, len(y), .5)))
            mean_gain = float(np.mean(gain))
            evidence.append({'candidate':candidate, 'rival':rival, 'wins':wins,
                             'mean_gain':mean_gain, 'adjusted_p':p_adjusted,
                             'passed':mean_gain > 0 and p_adjusted <= ALPHA})
    winners = [name for name in errors if name != parent
               and all(r['passed'] for r in evidence if r['candidate'] == name)]
    return {'selected':winners[0] if winners else None,
            'status':'supported' if winners else 'abstain', 'comparisons':evidence}
