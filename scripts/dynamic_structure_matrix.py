"""Predictive Bank adapter and two-round A/B/C/D experiment orchestration."""
from dataclasses import dataclass

import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.predictive_bank_expansion import ExpansionDesign, PredictiveExpansionSession
from hypothesis_mvp.discovery.r2_structural_analysis import _design, logpdf
from scripts.structured_feedback_loop import (
    Law, REFERENCE_BACKEND, compile_fixed_formula_support, design_matrix, digest,
    fit_stacking_weights, local_context, mixture_log_density, UnsupportedReferenceRegression,
)

ARMS = ('A', 'B', 'C', 'D')
ROLE_NAMES = ('fit', 'baseline_calibration', 'calibration_0', 'calibration_1',
              'admission_0', 'admission_1', 'diagnosis')


@dataclass(frozen=True)
class GaussianExpert:
    support: tuple
    coefficients: tuple
    sigma: float

    def location(self, x):
        return _design(self.support, x) @ self.coefficients


class CalibratedEngineBank:
    """Reconstitute E0 and the direct E2E location with exactly the frozen weights."""

    backend = REFERENCE_BACKEND

    def __init__(self, e0, winner, sigma, weights):
        self.core = e0
        self.expert = GaussianExpert(tuple(winner['support']), tuple(winner['coefficients']), float(sigma))
        self.weights = tuple(float(w) for w in weights)
        if (self.expert.sigma <= 0 or not np.isfinite(self.expert.sigma)
                or len(self.weights) != len(e0.reference_components) + 1
                or min(self.weights) < 0 or not np.isfinite(self.weights).all()
                or abs(sum(self.weights) - 1.) > 1e-12):
            raise ValueError('Invalid frozen Engine + E2E calibration')
        self.rows = [*e0.rows, {'expression':winner['expression'], 'source':'frozen_direct_e2e'}]
        self.identity = digest(self.snapshot_payload())

    def snapshot_payload(self):
        return {'core': self.core.identity, 'weights': self.weights, 'catalog_rows': self.rows,
                'gaussian': {'support':self.expert.support, 'coefficients':self.expert.coefficients,
                             'sigma':self.expert.sigma}}

    def snapshot(self):
        if digest(self.snapshot_payload()) != self.identity:
            raise ValueError('Frozen baseline identity changed')
        return {'identity':self.identity, **self.snapshot_payload()}

    def logpdf(self, data):
        self.snapshot()
        weights = np.asarray(self.weights)
        columns = [m.logpdf(design_matrix(data.X, s), data.y)
                   for (s, m), w in zip(self.core.reference_components, weights[:-1], strict=True) if w > 0]
        if weights[-1] > 0:
            columns.append(logpdf(data.y, self.expert.location(data.X), self.expert.sigma))
        return mixture_log_density(np.column_stack(columns), weights[weights > 0])

    def atoms(self, x, log_mass=0.):
        self.snapshot()
        atoms = []
        for (support, model), weight in zip(self.core.reference_components, self.weights[:-1], strict=True):
            if weight > 0:
                loc, scale, df = model.location_scale(design_matrix(x, support))
                atoms.append((loc, scale, df, log_mass + np.log(weight)))
        if self.weights[-1] > 0:
            loc = self.expert.location(x)
            atoms.append((loc, np.full(len(x), self.expert.sigma), np.inf, log_mass + np.log(self.weights[-1])))
        return atoms


def run_coordinate(*, baseline, fit, read_role, roles, generate, publish, seed, capacity=2):
    """Generate via an injected provider; publish commitments before each holdout."""
    if set(roles) != set(ROLE_NAMES):
        raise ValueError('Every role must be explicitly registered')
    ids = {name:tuple(map(str, roles[name])) for name in ROLE_NAMES}
    all_ids = sum(ids.values(), ())
    if not all(ids.values()) or len(set(all_ids)) != len(all_ids) or len(ids['fit']) != len(fit.X):
        raise ValueError('Registered role IDs overlap or do not match fit')
    if fit.role is not DataRole.DEVELOPMENT or type(capacity) is not int or capacity < 1:
        raise ValueError('Expected development fit and positive candidate capacity')
    seen = set(fit.row_fingerprints)

    def read(name):
        data = read_role(name)
        if (data.role is not DataRole.VALIDATION or len(data.X) != len(ids[name])
                or seen & data.row_fingerprints):
            raise ValueError(f'{name} row role, size or fingerprint overlap')
        seen.update(data.row_fingerprints)
        return data

    def candidates(rows, base):
        supports = {tuple(compile_fixed_formula_support(r['expression'],fit.X.shape[1])) for r in base.rows}
        laws, audit = [], []
        for row in rows:
            try:
                law = Law([row],fit,ids['fit'],backend=REFERENCE_BACKEND)
                support = law.reference_components[0][0]
                if support in supports:
                    audit.append({'row':row, 'status':'duplicate'})
                    continue
                supports.add(support)
                laws.append(law)
                audit.append({'row':row, 'status':'fitted', 'identity':law.identity})
            except (UnsupportedReferenceRegression, FloatingPointError, ValueError, SyntaxError, OverflowError) as error:
                audit.append({'row':row, 'status':'rejected', 'reason':str(error)})
        return laws, audit

    def propose(arm, cycle, base):
        context = local_context(base, fit, ids['fit'], blind=arm=='B')
        rows, telemetry = generate(arm, cycle, context, tuple(base.rows), capacity)
        if len(rows) > capacity:
            raise ValueError('Generation exceeded frozen candidate capacity')
        publish(f'{arm}_{cycle}_GENERATION', {'context':context, 'bank_identity':base.identity,
                                                'rows':rows, 'telemetry':telemetry})
        return rows

    def calibrate(components, data):
        matrix = np.column_stack([law.logpdf(data) for law in components])
        weights, audit = fit_stacking_weights(matrix, seed=seed)
        return matrix, weights, audit

    def mix(components, weights):
        return Law(children=components, weights=weights) if len(components)>1 else components[0]

    read('baseline_calibration')  # verify the provenance boundary before opening any other role
    publish('INITIAL_BANK', {arm:baseline.snapshot() for arm in ARMS})
    history = {arm:[] for arm in ('B','C')}
    deployed = baseline
    final = {'A':baseline}
    for cycle in range(2):
        history['B'].extend(propose('B', cycle, baseline))
        shared = propose('C', cycle, baseline)
        history['C'].extend(shared)
        dynamic = shared if cycle == 0 else propose('D', cycle, deployed)
        groups, audits = {}, {}
        for arm, base, rows in (('B',baseline,history['B']), ('C',baseline,history['C']),
                                ('D',deployed,dynamic)):
            leaves, audits[arm] = candidates(rows,base)
            groups[arm] = [base,*leaves]
        publish(f'CYCLE_{cycle}_CANDIDATES_FROZEN',
                {'arms':audits, 'C_D_shared_generation':cycle==0, 'D_base':deployed.identity})
        cal_name, admit_name = f'calibration_{cycle}', f'admission_{cycle}'
        cal = read(cal_name)
        current = {}
        for arm, components in groups.items():
            matrix, weights, optimizer = calibrate(components,cal)
            current[arm] = (matrix,weights)
            publish(f'{arm}_{cycle}_WEIGHTS',{'weights':weights.tolist(),'optimizer':optimizer,
                                              'components':[law.identity for law in components]})
            if arm != 'D':
                final[arm] = mix(components,weights)
        dynamic_models = groups['D']
        matrix, weights = current['D']
        prior_roles = ('fit','baseline_calibration') if cycle == 0 else (
            'fit','baseline_calibration','calibration_0','admission_0')
        design = ExpansionDesign(sum((ids[k] for k in prior_roles), ()),ids[cal_name],ids[admit_name],
                                 ids['diagnosis'], (0,)*len(ids[admit_name]),(0,),tested_mixture_count=2)
        identities = tuple(law.identity for law in dynamic_models)
        session = PredictiveExpansionSession(design, identities)
        publish(f'D_{cycle}_ADMISSION_INPUT',session.freeze(
            matrix,weights,row_ids=ids[cal_name],component_ids=identities))
        admission = read(admit_name)
        decision = session.admit(np.column_stack([law.logpdf(admission) for law in dynamic_models]),
                                 row_ids=ids[admit_name],component_ids=identities)
        if decision['passed'] and len(dynamic_models)>1 and np.any(weights[1:]>0):
            deployed = mix(dynamic_models, weights)
        publish(f'D_{cycle}_ADMISSION',{'decision':decision,'deployed_bank':deployed.snapshot()})
    final['D'] = deployed
    publish('ALL_ARMS_FROZEN',{arm:law.snapshot() for arm,law in final.items()})
    diagnosis = read('diagnosis')
    scores = {arm:float(np.mean(law.logpdf(diagnosis))) for arm,law in final.items()}
    return {'scores':scores,'contrasts':{f'{a}-{b}':scores[a]-scores[b]
                                         for a,b in ('DA','BA','CB','DC')}}
