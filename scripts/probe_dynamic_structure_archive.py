"""Exercise the dynamic matrix with archival candidates, without an API or effects inference."""
from collections import Counter
from pathlib import Path
import argparse

import h5py
import numpy as np

from scripts import dynamic_structure_matrix as matrix
from scripts.run_r2_five_arm_matrix import prior
from scripts.run_r2_structural_analysis import file_hash, write

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / 'registrations/stacking_reevaluation_r2_20261201'
BASE = ROOT / 'outputs/stacking_reevaluation_r2_20261201/engine_direct'
FIVE = ROOT / 'outputs/r2_five_arm_run0007_20261130'


def main(output):
    manifest = prior.read(REG / 'EVALUATED_STATIC_E2E_BASELINE.json')
    for name, sha in manifest['files'].items():
        if file_hash(name) != sha:
            raise ValueError('Evaluated baseline archive changed')
    replay = prior.read(REG / 'REPLAY_CONTRACT.json')
    source = Path(prior.read(FIVE/'RESEARCH_SUPERVISOR_RECEIPT.json')['contract'])
    freeze_path = Path(prior.read(source)['freeze'])
    parent = prior.read(freeze_path)
    for path in (freeze_path, FIVE/'ALL_DECISIONS_FROZEN.json'):
        if file_hash(path) != replay['inputs'][str(path)]:
            raise ValueError('Frozen E2E identity changed')
    historical = prior.read(parent['source'])
    if (file_hash(parent['source']) != parent['inputs'][parent['source']]
            or file_hash(historical['hdf5']) != historical['hdf5_sha256']):
        raise ValueError('Source alignment changed')
    audit = prior.read(ROOT/'outputs/dynamic_e2e_baseline_archive_audit_r2_20261201.json')
    weights = prior.read(BASE/'STACKING_FROZEN.json')['rows']
    scored = prior.read(BASE/'RESULT.json')['rows']
    stamps = prior.read(FIVE/'ALL_DECISIONS_FROZEN.json')['decisions']
    output.mkdir(exist_ok=False)
    cases = []
    with h5py.File(historical['hdf5'], 'r') as h:
        for i, (b, trace, w) in enumerate(zip(parent['blocks'],audit['coordinates'],weights,strict=True)):
            if w['status'] != 'calibration_frozen':
                continue
            if len(cases) == 2:
                break
            coordinates = [(source['task'],source['seed']) for source in (b,trace,w)]
            if len(set(coordinates)) != 1:
                raise ValueError('Coordinates do not agree')
            old_folder = Path(trace['loop_path']).parent
            old_roles = prior.read(old_folder/'PLAN.json')['row_ids']
            decision_path = FIVE/f'DECISION_{i:03d}.json'
            if (file_hash(decision_path) != stamps[decision_path.name]
                    or file_hash(b['bank_path']) != b['bank_sha256']):
                raise ValueError('Candidate or Bank archive changed')
            d = prior.read(decision_path)['D']
            idx = b['indices']
            roles = {'fit':idx['fit'], 'baseline_calibration':idx['calibration'],
                     'calibration_0':idx['selection'][::2], 'calibration_1':idx['selection'][1::2],
                     'admission_0':list(map(int,old_roles['admission'][0])),
                     'admission_1':list(map(int,old_roles['admission'][1])),
                     'diagnosis':idx['diagnosis']}
            ds = h[b['dataset']]
            fit = prior.load(ds,roles['fit'],'fit')
            law = matrix.Law(prior.read(b['bank_path'])['shared']['E0_rows'],fit,
                              tuple(map(str,roles['fit'])),backend=matrix.REFERENCE_BACKEND)
            if law.identity != b['bank_identity']:
                raise ValueError('Engine fit identity changed')
            baseline = matrix.CalibratedEngineBank(law, d['winner'],w['sigma'],
                                                  w['weights']['static_plus_direct_e2e'])
            folder = output / f'coordinate_{i:03d}'
            folder.mkdir()
            events = []
            calls = Counter()
            archives = {'B':'blind_static_random','C':'local_static_random','D':'local_feedback_random'}

            def publish(label,payload):
                events.append(label)
                write(folder/f'{label}.json',payload)

            def read_role(name):
                if name.startswith('admission'):
                    assert f'D_{name[-1]}_ADMISSION_INPUT' in events
                if name == 'diagnosis':
                    assert 'ALL_ARMS_FROZEN' in events
                events.append('read_'+name)
                return prior.load(ds, roles[name], name)

            def generate(arm,cycle,context,rows,capacity):
                calls[arm,cycle] += 1
                assert bool(context['regions']) == (arm!='B')
                path = old_folder/archives[arm]/f'cycle_{cycle:02d}'/'EXECUTION_FROZEN.json'
                data = prior.read(path)['events']
                candidates = [e['candidate'] for e in data
                              if e['slot_role']=='primary' and e['status']=='scored'][:capacity]
                return candidates, {'archive_sha256':file_hash(path),'api_calls':0}

            result = matrix.run_coordinate(baseline=baseline,fit=fit,read_role=read_role,
                                           roles=roles,generate=generate,publish=publish,seed=b['seed'])
            assert set(result['scores']) == set(matrix.ARMS)
            np.testing.assert_allclose(result['scores']['A'],
                                       scored[i]['scores']['static_plus_direct_e2e'], atol=1e-10, rtol=0.)
            assert calls == {('B',0):1,('C',0):1,('B',1):1,('C',1):1,('D',1):1}
            initial = prior.read(folder/'INITIAL_BANK.json')
            assert len({x['identity'] for x in initial.values()})==1
            assert prior.read(folder/'CYCLE_0_CANDIDATES_FROZEN.json')['C_D_shared_generation']
            cases.append({'task':b['task'],'seed':b['seed'],'archive_slots':len(calls),
                          'role_order':events,'admitted_round0':prior.read(
                              folder/'D_0_ADMISSION.json')['decision']['passed']})
    write(output/'SUMMARY.json',{'cases':cases,'api_calls':0,'effect_estimation_authorized':False})
    print({'coordinates':len(cases),'api_calls':0},flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,required=True)
    main(p.parse_args().output_root)
