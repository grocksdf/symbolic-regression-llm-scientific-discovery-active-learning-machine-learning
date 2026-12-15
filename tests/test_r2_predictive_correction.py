"""Correctness of translation, expansion and the calibration barrier."""
import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import norm, t

from hypothesis_mvp.data.roles import DataRole, RoleDataset
from hypothesis_mvp.discovery.r2_predictive_correction import StudentBank, calibrate, predict
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts import run_r2_predictive_correction as runner
from scripts.structured_feedback_loop import Law, REFERENCE_BACKEND


def test_analytic_mixture_and_noop():
    weight = np.array([.25,.75])
    locations = np.array([[-1.,3.],[-2.,4.]])
    scales = np.array([[.5,2.],[1.,3.]])
    degrees = np.array([4.,8.])
    bank = StudentBank(locations,scales,degrees,np.log(weight))
    y, delta = np.array([.3,1.]), np.array([1.,-.7])
    mu, base = predict(bank,y,delta,'bank',{})
    shifted, translated = predict(bank,y,delta,'translated_residual',{'beta':.75,'scale_multiplier':2.})
    np.testing.assert_allclose(shifted,mu+.75*delta)
    exact = logsumexp(t.logpdf(y[:,None],degrees,loc=locations+.75*delta[:,None],scale=2*scales)+np.log(weight),axis=1)
    np.testing.assert_allclose(translated,exact)
    expanded, density = predict(bank,y,delta,'expanded_residual',{'alpha':.25,'sigma':.5})
    np.testing.assert_allclose(expanded,mu+.25*delta)
    np.testing.assert_allclose(np.exp(density),.75*np.exp(base)+.25*norm.pdf(y,mu+delta,.5))
    for arm,params in (('translated_residual',{'beta':0.,'scale_multiplier':1.}),
                       ('expanded_residual',{'alpha':0.,'sigma':.5})):
        p,l = predict(bank,y,delta,arm,params)
        np.testing.assert_array_equal(p,mu)
        np.testing.assert_array_equal(l,base)
    np.testing.assert_array_equal(bank.locations,locations)


def test_calibration_recovers_known_shift_and_retains_scale_controls():
    n = 120
    bank = StudentBank(np.zeros((n,1)),np.full((n,1),.1),[8.],[0.])
    delta = np.tile([-2.,2.],n//2)
    y = delta + np.linspace(-.05,.05,n)
    arms = calibrate(bank,y,delta,sigma_anchor=1.,sigma_floor=1e-6)
    assert arms['translated_residual']['beta']==1
    assert arms['translated_residual']['calibration_gain'] > arms['translated_scale']['calibration_gain']
    assert arms['expanded_residual']['alpha'] > 0
    assert arms['expanded_residual']['calibration_gain'] > arms['expanded_scale']['calibration_gain']
    missing = calibrate(bank,y,None,sigma_anchor=1.,sigma_floor=1e-6)
    assert missing['translated_residual'] is missing['expanded_residual'] is None
    assert missing['translated_scale']==arms['translated_scale']
    with pytest.raises(ValueError):
        predict(bank,y,delta,'translated_scale',{'beta':1.,'scale_multiplier':1.})


def test_runner_freezes_calibration_before_opening_diagnosis(tmp_path, monkeypatch):
    roles = {}
    for i,name in enumerate(('fit','left','diagnosis')):
        x = np.linspace(.5,2.,45)[:,None] + .001*i
        y = x[:,0] + .02*np.sin(17*x[:,0]) + (.1 if i else 0.)
        scope = DataRole.DEVELOPMENT if i==0 else DataRole.VALIDATION
        roles[name] = (tuple(f'{name}:{j}' for j in range(len(x))),RoleDataset(scope,x,y))
    fit_ids,fit = roles['fit']
    law = Law([{'expression':'x0'}],fit,fit_ids,backend=REFERENCE_BACKEND)
    bank_path = tmp_path/'bank.json'
    runner.write(bank_path,{'law':law.snapshot()})
    block = {'task':'fixture','seed':0,'bank_path':str(bank_path),'bank_sha256':runner.file_hash(bank_path),
             'roles':{name:name for name in roles},'correction':{'support':['intercept'],'coefficients':[.1]}}
    frozen = {'prior':'fixture','blocks':[block]}
    monkeypatch.setattr(runner,'prepare',lambda _:frozen)
    output = tmp_path/'run'

    def open_role(name, scope):
        if name=='diagnosis':
            assert (output/'CALIBRATION_FROZEN.json').is_file()
        assert roles[name][1].role is scope
        return roles[name]

    monkeypatch.setattr(runner,'_load_role',open_role)
    runner.execute(frozen,output)
    result = runner.read(output/'RESULT.json')
    assert result['calibration_sha256']==runner.file_hash(output/'CALIBRATION_FROZEN.json')
    assert result['rows'][0]['arms']['bank']['logscore_gain']==pytest.approx(0.,abs=1e-12)
    assert result['contrasts']['translated_center_increment']['matched_coordinates']==1
    record = runner.read(output/'CALIBRATION_FROZEN.json')[0]
    assert record['correction_identity']==digest(block['correction'])
