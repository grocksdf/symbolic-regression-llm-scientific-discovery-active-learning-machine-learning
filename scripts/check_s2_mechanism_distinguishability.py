"""Response-free synthetic check of cross-fitted mechanism scores."""
import argparse
import json
from pathlib import Path

import numpy as np


def scores(x, z, y, folds):
    candidates = {'null':np.zeros_like(x), 'square':x*x, 'interaction':x*z,
                  'fractional_power':x**(1/3), 'logarithm':np.log(x)}
    losses = {}
    for name, term in candidates.items():
        design = np.column_stack([np.ones(len(x)), term]) if name != 'null' else np.ones((len(x),1))
        predicted = np.empty(len(x))
        for test in folds:
            train = np.ones(len(x), dtype=bool)
            train[test] = False
            coefficients = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
            predicted[test] = design[test] @ coefficients
        losses[name] = float(np.mean((y-predicted)**2))
    return losses


def run():
    rows = []
    for size in (48,192):
        for seed in range(12):
            rng = np.random.default_rng(seed)
            x,z = rng.uniform(.25,4,(2,size))
            folds = np.array_split(rng.permutation(size),4)
            error = rng.normal(size=size)
            for noise in (.02,.10,.25):
                signals = {'square':x*x,'interaction':x*z,'fractional_power':x**(1/3),
                           'logarithm':np.log(x),'out_of_library':np.sin(4*x),'null':np.zeros(size)}
                for truth, signal in signals.items():
                    target = (signal-signal.mean())/signal.std() if truth!='null' else signal
                    loss = scores(x,z,target+noise*error,folds)
                    rows.append({'n':size,'seed':seed,'noise':noise,'truth':truth,
                                 'winner':min(loss,key=loss.get),'mse':loss})
            # Under x == z the square and interaction columns are identical.
            alias = scores(x,x,x*x,folds)
            assert alias['square']==alias['interaction']
    return {'scope':'synthetic correctness only','aliased_checks':24,'rows':rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = run()
    with args.output.open('x',encoding='utf-8') as file:
        json.dump(result,file,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
