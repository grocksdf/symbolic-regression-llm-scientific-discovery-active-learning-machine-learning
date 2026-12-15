import pytest
from scripts.run_h1_structure_utility import METHODS, priorities, coverage_curve, pool_bounds


def row(task,label,missing=None):
    return {'task':task,'seed':1,'priorities':{m:None if m==missing else 0. for m in METHODS},
            'missing_topology_label':label}


def test_equal_coverage_keeps_unknowns_and_ineligible_rows():
    report=coverage_curve([row('a',True),row('b',False),row('c',None),row('d',False,'PCPI')])
    assert report['common_feature_coordinates']==3
    assert report['native_feature_coverage']['point_distance']==4
    for method in METHODS:
        full=report['curves'][method][-1]
        assert full['decisions']==3 and full['actual_registered_coverage']==.75
        assert full['labelled_decisions']==2 and full['unknown_labels']==1
        assert full['false_gap_rate_bounds']==pytest.approx([1/3,2/3])
    assert report['curves']['PCPI']==report['curves']['H1_descriptive']


def test_unknown_noise_features_are_descriptive_and_stable():
    h={'pairs':[{'raw_check_mean_gap':{'full_fit_rms':2.,'refit_min_rms':1.,'refit_max_rms':4.}}]}
    p={'operational_classes':[{'probability':.5},{'probability':.5}]}
    scores=priorities(h,p,2.)
    assert scores==pytest.approx({'point_distance':-1.,'PCPI':1.,'H1_descriptive':.75})
    assert priorities(h,{},0.)['point_distance'] is None
    assert priorities({}, {}, 1.)==dict.fromkeys(METHODS)
    assert pool_bounds([{'topology_match':False},{'topology_match':None}])==[0,1]
    assert pool_bounds([{'topology_match':True},{'topology_match':None}])==[1,1]
