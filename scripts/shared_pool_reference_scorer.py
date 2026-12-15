"""Budgeted search-only scorer adapter; no independent response readers."""
from dataclasses import dataclass
import time
import numpy as np
from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.structured_feedback_loop import Law,crossfit_gain,REFERENCE_BACKEND
from scripts.bank_conditional_search import ScoreObservation


@dataclass(frozen=True)
class Fidelity:
    left:object
    right:object
    left_ids:tuple
    right_ids:tuple
    cost_units:int

    def __post_init__(self):
        ids=self.left_ids+self.right_ids
        if (type(self.left_ids) is not tuple or type(self.right_ids) is not tuple
                or not self.left_ids or not self.right_ids or len(set(ids))!=len(ids)
                or any(not isinstance(i,str) or not i for i in ids)
                or self.left.role is not DataRole.VALIDATION or self.right.role is not DataRole.VALIDATION
                or len(self.left_ids)!=len(self.left.X) or len(self.right_ids)!=len(self.right.X)
                or self.left.row_fingerprints & self.right.row_fingerprints
                or type(self.cost_units) is not int or self.cost_units<=0):
            raise ValueError('disjoint identified search folds and positive cost required')


class SharedPoolReferenceScorer:
    def __init__(self,*,pool,base,fit,fit_ids,low,full,seed,max_low,max_full):
        if (fit.role is not DataRole.DEVELOPMENT or tuple(fit_ids)!=pool.fingerprint_row_ids
                or len(fit_ids)!=len(fit.X) or base.backend!=REFERENCE_BACKEND
                or base.identity!=pool.bank_identity or fit.fingerprint!=pool.fitting_identity
                or type(seed) is not int or seed<0
                or any(type(n) is not int or n<=0 for n in (max_low,max_full))):
            raise ValueError('identified shared fitting data, reference Bank and budgets required')
        if not set(low.left_ids)<set(full.left_ids) or not set(low.right_ids)<set(full.right_ids):
            raise ValueError('nested fidelity folds required')
        for side in ('left','right'):
            small=getattr(low,side);large=getattr(full,side)
            index={v:i for i,v in enumerate(getattr(full,side+'_ids'))}
            order=[index[v] for v in getattr(low,side+'_ids')]
            if not np.array_equal(small.X,large.X[order]) or not np.array_equal(small.y,large.y[order]):
                raise ValueError('low-fidelity rows do not match full-fidelity identities')
        for fold in (low,full):
            if (not set(fold.left_ids+fold.right_ids)<=set(pool.search_row_ids)
                    or set(fold.left_ids+fold.right_ids)&set(pool.forbidden_row_ids)
                    or fit.row_fingerprints & (fold.left.row_fingerprints|fold.right.row_fingerprints)):
                raise ValueError('search role overlap or unauthorized rows')
        self.pool=pool;self.base=base;self.fit=fit;self.fit_ids=tuple(fit_ids);self.seed=seed
        self.folds={'low':low,'full':full};self.limits={'low':max_low,'full':max_full}
        self.identities={k:digest({'pool':pool.identity,'base':base.identity,'fit':fit.fingerprint,
            'left':f.left.fingerprint,'right':f.right.fingerprint,'rows':f.left_ids+f.right_ids,
            'cost':f.cost_units,'seed':seed,'fidelity':k}) for k,f in self.folds.items()}
        self.used=set();self.ledger=[];self.failed=False

    def __call__(self,candidate,fidelity):
        if self.failed:raise RuntimeError('scorer is terminal after a failed attempt')
        if fidelity not in self.folds or candidate not in self.pool.candidates:
            raise ValueError('unknown candidate or fidelity')
        key=(candidate.candidate_id,fidelity)
        if key in self.used or sum(r['fidelity']==fidelity for r in self.ledger)>=self.limits[fidelity]:
            raise ValueError('duplicate request or exhausted scoring quota')
        if fidelity=='full' and (candidate.candidate_id,'low') not in self.used:
            raise ValueError('full score requires prior low-fidelity observation')
        self.used.add(key);fold=self.folds[fidelity]
        event={'candidate':candidate.candidate_id,'fidelity':fidelity,'cost_units':fold.cost_units,'status':'attempted'}
        self.ledger.append(event);started=time.perf_counter()
        try:
            law=Law([{'expression':candidate.expression}],self.fit,self.fit_ids,backend=REFERENCE_BACKEND)
            gains=crossfit_gain(self.base,law,fold.left,fold.right,self.seed)
            event.update(status='scored',model_fits=1,optimizer_fits=2,density_evaluations=4,fold_gains=gains)
            return ScoreObservation(candidate.candidate_id,self.pool.identity,self.identities[fidelity],
                fidelity,fold.left_ids+fold.right_ids,float(np.mean(gains)),fold.cost_units)
        except Exception as error:
            self.failed=True
            event.update(status='failed',error_type=type(error).__name__)
            raise
        finally:event['wall_seconds']=time.perf_counter()-started
