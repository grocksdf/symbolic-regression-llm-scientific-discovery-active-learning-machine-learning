import unittest
from worker import *
def identity(p):return hashlib.sha256(p).hexdigest()
class Tests(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(92)
 def test_projection(self):
  for dim in (1,5):
   A=self.rng.normal(size=(150,dim));A[:,0]=1
   y=self.rng.normal(size=150);Z=self.rng.normal(size=(150,21))
   a,b=A[:100],A[100:];u,v=y[:100],y[100:]
   base=v-b@np.linalg.lstsq(a,u,rcond=None)[0]
   values,_=gains(a,b,u,v,Z[:100],Z[100:])
   for j,z in enumerate(Z.T):
    F=np.column_stack((A,z));err=v-F[100:]@np.linalg.lstsq(F[:100],u,rcond=None)[0]
    np.testing.assert_allclose(values[j],base@base-err@err,rtol=1e-10,atol=1e-10)
 def test_singular(self):
  z=np.linspace(-1,1,150);A=np.column_stack((np.ones(150),z))
  B=np.column_stack((z,z+1e-7*z*z,np.zeros_like(z)))
  x,k=gains(A[:100],A[100:],z[:100]**2,z[100:]**2,B[:100],B[100:])
  assert k==2 and np.isnan(x[[0,2]]).all() and np.isfinite(x[1])
 def test_groups(self):
  a=np.repeat(self.rng.normal(size=(50,4)),3,axis=0);g=folds(a,0)
  assert np.all(g[::3]==g[1::3]) and np.all(g[1::3]==g[2::3])
  assert set(g)=={0,1,2}
 def test_mechanism(self):
  from itertools import product
  X=np.array(list(product([-2.,-1.,1.,2.],repeat=3))*3);y=np.prod(X,axis=1)
  D=m.universal(3);rows,_=m.conditional_dictionary(X,D)
  assert max(abs(y@r['values']) for r in rows)<1e-9
  sel,st,b=score_fit(X,y,rows,D,SEED)
  assert len({len(o) for o in sel.values()})==1
  assert all(any(np.allclose(r['values'],y) for r in sel[a]) for a in 'DE')
  for a in sel:
   assert all(b['common'][r['group']] for r in sel[a])
  again=score_fit(X,y,rows,D,SEED)[2]
  np.testing.assert_allclose(again['score'],b['score'],equal_nan=True)
  assert len(set(b['group']))<len(b['pairs'])
  for perm in ([0,1,2],[2,0,1]):
   V=X[:,perm];rr,_=m.conditional_dictionary(V,D)
   assert any(np.allclose(r['values'],y) for r in score_fit(V,y,rr,D,SEED)[0]['E'])
 def test_boundary(self):
  X=self.rng.normal(size=(150,2));rows,_=m.conditional_dictionary(X,m.universal(2))
  assert not opportunities(rows).size
  assert not m.proved('x0*x1/x2',m.universal(3))
  assert not m.certified('x0*exp(--x1)','x0/exp(x1)')
  assert m.certified('x0*exp(--x1)','x0/exp(-x1)')
  with self.assertRaises(ArithmeticError):m.pred('exp(x0)',np.array([[1e9]]))
  with self.assertRaises(AssertionError):
   x=dict(task_id='bad',domain=[[1]],provenance='bad',fit={},selection={},reference='forbidden')
   inputs(x)
 def test_full_search(self):
  X=self.rng.normal(size=(150,3));y=np.prod(X,axis=1)
  D=m.universal(3);rows,_=m.conditional_dictionary(X,D)
  pick,stats,arc=score_fit(X,y,rows,D,10)
  cache={};caps=[16]*5
  orig,_=run_arm(X,y,D,rows,[],cache,caps)
  again,stats=run_arm(X,y,D,rows,[],cache,caps)
  assert orig==again and stats['render_hits']>0
  ext=pick['E']
  b,c=run_arm(X,y,D,rows,ext,cache,caps)
  fresh,_=run_arm(X,y,D,rows,ext,{},caps)
  assert fresh==b and c['svds']<=sum(caps)
  assert b['dictionary_size']==len(rows)+len(ext)
  assert any(max(s['support'])>=len(rows) for s in b['supports'])
  before=repr(b);w=finish(b,X,y)[0]
  finish(b,X,-y)
  assert before==repr(b) and w['nodes']<=20 and w['selection_mse']<1e-20
 def test_additive(self):
  X=self.rng.normal(size=(150,3));y=1+X[:,0]-X[:,1]
  B=np.column_stack((np.ones(150),X));V=np.prod(X,axis=1)[:,None]
  val,_=gains(B[:100],B[100:],y[:100],y[100:],V[:100],V[100:])
  assert abs(val[0])<1e-18
if __name__=='__main__':
 result=unittest.main(exit=False,verbosity=2)
 if not result.result.wasSuccessful():sys.exit(1)
 cert=dict(code={k:sha(H/k) for k in ['worker.py','interaction.py','checks.py']},passed=result.result.testsRun)
 if not (H/'tests.json').exists():write(H/'tests.json',cert)
 else:assert read(H/'tests.json')==cert
