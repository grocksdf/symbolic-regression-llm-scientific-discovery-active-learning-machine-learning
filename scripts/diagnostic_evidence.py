"""Typed diagnostic provenance, not proof of structural or predictive repair."""
from hypothesis_mvp.discovery.region_site_attribution import digest

CLAIMS=('location_direction','scale_direction','interaction_pattern','structural_deficit','exploratory')

def evidence_catalog(diagnostic):
    if diagnostic.get('identity')!=digest({k:v for k,v in diagnostic.items() if k!='identity'}):
        raise ValueError('diagnostic identity mismatch')
    records=[]
    for i,region in enumerate(diagnostic.get('regions',[])):
        records.append({'id':f'region:{i}','kind':'one_axis_summary','value':region,
            'supports':['location_direction','scale_direction'],
            'limitation':'One-axis summaries do not establish joint interactions or AST utility.'})
    for i,probe in enumerate(diagnostic.get('probe_evidence',[])):
        supports=['location_direction'] if probe['advisory_location_signal'] else []
        if probe['advisory_location_signal'] and '*' in probe['probe']:supports.append('interaction_pattern')
        records.append({'id':f'probe:{i}','kind':'crossfit_probe','value':probe,'supports':supports,
            'limitation':'Exploratory predictive-score pattern; not proof of missing topology.'})
    records.append({'id':'global:0','kind':'global_summary','value':diagnostic['global_evidence'],
        'supports':['location_direction','scale_direction'],'limitation':'Directional summary only.'})
    payload={'schema':'diagnostic-evidence-catalog-v1','diagnostic_identity':diagnostic['identity'],
        'bank_identity':diagnostic['bank_identity'],'records':records,'claims':list(CLAIMS),
        'structural_deficit_proven':False}
    return {**payload,'identity':digest(payload)}

def audit_claim(catalog,claim,refs):
    if catalog.get('identity')!=digest({k:v for k,v in catalog.items() if k!='identity'}):
        raise ValueError('evidence catalogue identity mismatch')
    if claim not in CLAIMS or not isinstance(refs,list) or len(set(refs))!=len(refs):
        raise ValueError('typed claim and unique evidence IDs required')
    lookup={r['id']:r for r in catalog['records']}
    if any(not isinstance(r,str) or r not in lookup for r in refs):
        raise ValueError('unknown diagnostic evidence reference')
    matched=[r for r in refs if claim in lookup[r]['supports']]
    status=('declared_exploration' if claim=='exploratory' else
        'unsupported_structural_deficit_claim' if claim=='structural_deficit' else
        'no_evidence_cited' if not refs else
        'evidence_type_matches_claim' if matched else 'evidence_type_mismatch')
    return {'catalog_identity':catalog['identity'],'diagnostic_identity':catalog['diagnostic_identity'],
        'claim':claim,'evidence_ids':refs,'matching_ids':matched,'status':status,
        'claim_verified':False,'candidate_rejected':False,'admission_authority':False,
        'interpretation':'Type compatibility only, not correctness of rationale or causal evidence.'}
