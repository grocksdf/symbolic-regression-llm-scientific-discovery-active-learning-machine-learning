import unittest
from audit24 import H,save,sha
import numpy as np
from nested import *

class Correctness(unittest.TestCase):
    def test_domain_nodes_and_recursion(self):
        D=core.universal(2)
        for expr in ('log(1+x0**2)', 'sin(x0+x1**2)', '1/exp(x1)', 'sqrt(x0**2)'):
            self.assertTrue(checked(expr,D,Ledger()))
        for expr in ('1/x0','log(x0)','sqrt(x0)','(x0)**0.5'):
            self.assertIsNone(checked(expr,D,Ledger()))
        self.assertIsNone(checked('sin('*20+'x0'+')'*20,D,Ledger()))
        self.assertTrue(any('sin' in a and 'cos' in a for a in recursive_edits('cos(x0+x1)', ['x0'])))

    def test_bounded_calibration(self):
        X=np.linspace(-3,3,100)[:,None];y=1+2*np.sin(1.28*X[:,0])
        a=Ledger();b=Ledger()
        q,c=fit('sin(p*x0)',X,y,core.universal(1),a,True)
        s,d=fit('sin(p*x0)',X,y,core.universal(1),b,False)
        self.assertLess(np.linalg.norm(design(q,X,a)@c-y),np.linalg.norm(design(s,X,b)@d-y))
        self.assertEqual(a.count['optimizer'],len(STARTS))
        self.assertLessEqual(a.count['objective_calls'],len(STARTS)*CALLS_PER_START)
        self.assertEqual(a.count['svd'],a.count['objective_calls'])
        self.assertEqual(b.count['optimizer'],0)

    def test_rank_and_local_credit(self):
        X=np.linspace(-2,2,90)[:,None];z=X[:,0];y=z+z*z
        a=Ledger();d=core.universal(1)
        with self.assertRaises(ValueError):fit('1',X,y,d,a,False)
        self.assertEqual(projection_credit('x0','(2*x0)',[0.,1.],X,y,a),0.)
        self.assertGreater(projection_credit('x0','x0+x0**2',[0.,1.],X,y,a),0.)

    def test_duplicate_groups_and_column_mapping(self):
        r=np.random.default_rng(212)
        X=r.normal(size=(60,2));X[8]=X[0];t=np.sin(X[:,0]+X[:,1]**2)
        a=make_folds(X,35)
        self.assertEqual(a[8],a[0])
        D=core.universal(2)
        e,_=folded('sin(x0+x1**2)',X,t,D,a,Ledger(),False)
        f,_=folded('sin(x1+x0**2)',X[:,::-1],t,D,a,Ledger(),False)
        self.assertAlmostEqual(e,f,places=20)

    def test_strict_quota(self):
        x=Ledger(dict(LIMITS,ast_attempts=1))
        checked('x0',core.universal(1),x)
        with self.assertRaises(BudgetExceeded):checked('x0',core.universal(1),x)
        self.assertEqual(x.count['ast_attempts'],1)

def preflight():
    # Controlled correctness fixture, no benchmark inputs or responses.
    rng=np.random.default_rng(643)
    X=rng.uniform(-1,1,size=(150,8))
    y=rng.normal(size=150)
    D=core.universal(8)
    dic,_=core.conditional_dictionary(X,D)
    result={}
    for a in ARMS:
        r=search(X,y,D,dic,910,a)
        assert r['status']=='COMPLETE' and r['candidates']
        assert all(core.proved(i['expression'],D) and i['nodes']<=NODE_CAP for i in r['candidates'])
        result[a]=dict(status=r['status'],n=len(r['candidates']),cost=r['cost'],elapsed=r['elapsed'])
    save(H/'TECHNICAL_PREFLIGHT.json',dict(status='PASS',search_sha=sha(H/'nested.py'),arms=result,limits=LIMITS))
    print({a:(r['n'],round(r['elapsed']['cpu_seconds'],2)) for a,r in result.items()})

if __name__=='__main__':
    run=unittest.main(exit=False)
    if not run.result.wasSuccessful():raise SystemExit(1)
    preflight()
