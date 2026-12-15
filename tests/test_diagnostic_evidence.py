"""Typed evidence provenance checks, no efficacy experiment."""
import pytest
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.diagnostic_evidence import evidence_catalog,audit_claim

def catalog():
    d={'bank_identity':'b','regions':[{'axis':0,'side':'le','cut':0}],
       'probe_evidence':[{'probe':'x0*x1','advisory_location_signal':True},
                         {'probe':'x0*x2','advisory_location_signal':False}],
       'global_evidence':{'log_scale_direction':'decrease'}}
    d['identity']=digest(d);return evidence_catalog(d)

@pytest.mark.parametrize('claim,refs,status',[
    ('interaction_pattern',['region:0'],'evidence_type_mismatch'),
    ('interaction_pattern',['probe:0'],'evidence_type_matches_claim'),
    ('interaction_pattern',['probe:1'],'evidence_type_mismatch'),
    ('structural_deficit',['probe:0'],'unsupported_structural_deficit_claim'),
    ('exploratory',[],'declared_exploration'),
    ('location_direction',[],'no_evidence_cited')])
def test_type_compatibility_has_no_admission_authority(claim,refs,status):
    r=audit_claim(catalog(),claim,refs)
    assert r['status']==status and not r['claim_verified']
    assert not r['candidate_rejected'] and not r['admission_authority']

def test_unknown_references_and_changed_catalog_fail_closed():
    c=catalog()
    with pytest.raises(ValueError):audit_claim(c,'location_direction',['reporting:0'])
    c['records'][0]['supports'].append('interaction_pattern')
    with pytest.raises(ValueError):audit_claim(c,'interaction_pattern',['region:0'])
