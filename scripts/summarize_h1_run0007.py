"""Summarize the frozen H1 comparisons and excluded R2 repair provenance."""
from collections import Counter
from pathlib import Path
from scripts.run_r2_run0007_matrix import read, file_hash, write

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/h1_run0007_development_20261202'
REPAIR = ROOT/'outputs/r2_run0007_coverage_repair_20261127'


def main():
    diagnosis = OUT/'DIAGNOSIS_FROZEN.json'
    summary = read(OUT/'SUMMARY.json')
    if file_hash(diagnosis)!=summary['diagnosis_sha256']:
        raise ValueError('Frozen diagnosis changed')
    paired = Counter()
    gaps = Counter()
    blocked = Counter()
    for row in read(diagnosis)['rows']:
        pcpi = row.get('pcpi',{})
        if 'structures' not in pcpi:
            blocked[pcpi.get('reason',row.get('h1_failure','unavailable'))]+=1
            continue
        membership = {a['candidate_id']:s['class_id'] for s in pcpi['structures'] for a in s['aliases']}
        for p in row['h1']['pairs']:
            tag = 'pcpi_same_class' if membership[p['left']]==membership[p['right']] else 'pcpi_distinct_classes'
            paired[tag]+=1
            descriptor=p.get('raw_check_mean_gap')
            if descriptor:
                gaps[tag] += 1
    supplemental = []
    for stamp in read(REPAIR/'CALIBRATION_FROZEN.json'):
        path = REPAIR/stamp['path']
        if file_hash(path)!=stamp['sha256']:
            raise ValueError('R2 repair decision differs')
        record = read(path)
        supplemental.append({'task':record['task'],'seed':record['seed'], 'artifact':str(path),
            'sha256':stamp['sha256'],'proposals':record.get('raw',[]),'winner':record.get('offsets',{}).get('winner'),
            'status':'bank_dependent_offset_not_standalone_structure'})
    refs=read(OUT/'REFERENCE_COVERAGE.json')
    topology_coords=[r for r in refs if any(c['assessment']['topology_match'] is True for c in r.get('candidates',[]))]
    write(OUT/'METHOD_COMPARISON.json',{'pcpi_pair_counts':paired,'pcpi_blocked_reasons':blocked,
          'point_rms_available_by_pcpi_class':gaps,
          'raw_units_not_comparable_across_tasks':True,'budget_one_pcpi_descriptive_only':True,
          'topology_coordinates':len(topology_coords),'topology_tasks':len({r['task'] for r in topology_coords}),
          'r2_coverage_repair_inventory':supplemental,'api_calls':0,'query_authorized':False})
    print(dict(paired), len(topology_coords), len(blocked))


if __name__=='__main__':
    main()
