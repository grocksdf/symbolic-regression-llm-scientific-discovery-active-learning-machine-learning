"""One round of interaction screening. No reference or benchmark readers."""
import os,sys,time,hashlib,math,itertools
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
 os.environ[key]='1'
H=Path(__file__).resolve().parent
CORE=H.parent/'rmi_reciprocal_repair_20261215'/'corrected'
sys.path.insert(0,str(CORE))
import external_declared_runner as m
import numpy as np
from collections import Counter
assert __debug__ and m.ARM_SPECS['coupled5']==(2,5,False) and m.CAP==20
BLOCK=512
SLOTS=16
SEED=2601
def folds(X,seed):
 # Keep identical inputs in one fold. Balance group sizes without labels.
 _,inv,count=np.unique(X,axis=0,return_inverse=True,return_counts=True)
 if len(count)<3: raise ValueError('insufficient distinct fit groups')
 rng=np.random.default_rng(seed)
 ids=sorted(rng.permutation(len(count)),key=lambda j:-count[j])
 tags=np.zeros(len(count),int);loads=np.zeros(3,int)
 for j in ids:
  k=int(loads.argmin());tags[j]=k;loads[k]+=count[j]
 return tags[inv.reshape(-1)]

def coordinates(A,y):
 norm=np.linalg.norm(A,axis=0)
 if np.any(norm<=1e-290) or not np.isfinite(norm).all():raise ValueError('invalid opponent')
 U,d,V=np.linalg.svd(A/norm,full_matrices=False)
 if d[-1]<=m.RCOND*d[0]:raise ValueError('rank deficient opponent')
 pinv=(V.T/d)@U.T/norm[:,None]
 return U,pinv,pinv@y

def gains(A,T,y,t,H,W):
 """FWL held-out SSE gains, columns of H,W are candidate values."""
 Q,P,beta=coordinates(A,y)
 scale=np.linalg.norm(H,axis=0)
 invalid=(scale<=1e-290)|~np.isfinite(scale)
 with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
  V=H/scale
  Z=V-Q@(Q.T@V)
  norm=np.sum(Z*Z,axis=0)
  baseline=t-T@beta
  coef=((y-Q@(Q.T@y))@Z)/norm
  pred=(W/scale-T@(P@V))*coef
  gain=baseline@baseline-np.sum((baseline[:,None]-pred)**2,axis=0)
  gain[invalid|~np.isfinite(gain)]=np.nan
  near=np.flatnonzero((norm<=1e-12)&~invalid)
 for j in near:
  try:
   col=np.column_stack((A,H[:,j]));dest=np.column_stack((T,W[:,j]))
   _,_,b=coordinates(col,y)
   err=t-dest@b;v=baseline@baseline-err@err
   gain[j]=v if np.isfinite(v) else np.nan
  except (ValueError,np.linalg.LinAlgError):gain[j]=np.nan
 return gain,len(near)

def opponent(V,y):
 # Fit-only greedy orthogonal least squares. Intercept and <=4 added columns.
 n=len(y);I=[0];assert np.all(V[:,0]==1)
 scale=np.linalg.norm(V,axis=0);W=V/scale
 for _ in range(4):
  Q,_,_=coordinates(V[:,I],y)
  z=W-Q@(Q.T@W);d=np.sum(z*z,axis=0);r=y-Q@(Q.T@y)
  good=d>1e-22;good[I]=False
  if not good.any():break
  val=np.full(len(d),-np.inf);val[good]=(r@z[:,good])**2/d[good]
  j=int(val.argmax())
  if not np.isfinite(val[j]) or val[j]<=0:break
  try:coordinates(V[:,I+[j]],y)
  except ValueError:break
  I.append(j)
 return I

def opportunities(rows):
 # Different supports with union beyond the original maximum input arity.
 masks=np.array([v['mask'] for v in rows],dtype=int)
 sizes=np.array([i.bit_count() for i in range(256)])
 cap=max(sizes[masks])
 if np.bitwise_or.reduce(masks).item().bit_count()<=cap:return np.empty((0,2),int)
 a,b=np.triu_indices(len(masks),1)
 good=sizes[masks[a]|masks[b]]>cap
 return np.column_stack((a[good],b[good])).astype(np.int32)

def dedup(rows,pairs):
 # Exact multiset of opaque product factors, identical to the original cp.factors.
 keys=[tuple(row['key']) for row in rows]
 ids={v:k+1 for k,v in enumerate(sorted(set(itertools.chain.from_iterable(keys))))}
 mat=np.zeros((len(rows),max(map(len,keys))),dtype=np.uint16)
 for k,key in enumerate(keys):mat[k,:len(key)]=[ids[t] for t in key]
 terms=np.sort(np.column_stack((mat[pairs[:,0]],mat[pairs[:,1]])),axis=1)
 _,index,inv=np.unique(terms,axis=0,return_index=True,return_inverse=True)
 return index,inv.reshape(-1)

def score_fit(X,y,rows,D,seed):
 clock=time.monotonic
 stats={};start=clock()
 pairs=opportunities(rows)
 if not len(pairs):return {},dict(opportunities=0),{}
 tags=folds(X,seed)
 sub=[];keep=set(a['expression'] for a in rows)
 for k in range(3):
  tr=tags!=k
  subrows,_=m.conditional_dictionary(X[tr],D)
  keep.intersection_update(a['expression'] for a in subrows)
  sub.append(tr)
 ok=np.array([a['expression'] in keep for a in rows])
 stats.update(opportunities=len(pairs))
 pairs=pairs[ok[pairs].all(axis=1)]
 if not len(pairs):return {},stats,dict(tags=tags)
 idx,inv=dedup(rows,pairs)
 V=np.column_stack([a['values'] for a in rows])
 valid=np.nonzero(ok)[0]
 # Build low order supports independently in each training fold; use the
 # original inner training dictionary, not an intersection chosen by validation.
 ctx=[];history=[];parent=np.zeros(V.shape[1]);opp_secs=0
 for tr in sub:
  start_o=clock()
  rr,_=m.conditional_dictionary(X[tr],D)
  U=np.column_stack([a['values'] for a in rr])
  factor=float(np.sqrt(np.mean(y[tr]**2)))
  if not np.isfinite(factor) or not factor:raise ValueError('bad inner response scale')
  I=opponent(U,y[tr]/factor);A=U[:,I]
  T=np.column_stack([m.pred(rr[i]['expression'],X[~tr]) for i in I])
  history.append([rr[i]['expression'] for i in I])
  opp_secs+=clock()-start_o
  Y,B=y[tr]/factor,y[~tr]/factor
  c1=np.ones((len(Y),1));c2=np.ones((len(B),1))
  vals,n=gains(c1,c2,Y,B,V[tr][:,valid],V[~tr][:,valid])
  parent[valid]+=vals*factor**2
  ctx.append((tr,A,T,Y,B,c1,c2,factor))
 stats.update(common_pairs=len(pairs),unique=len(idx),opponents=history,opponent_seconds=opp_secs)
 reps=pairs[idx]
 N=len(reps)
 C=np.full(N,-np.inf)
 cp=np.minimum(parent[pairs[:,0]],parent[pairs[:,1]])
 np.maximum.at(C,inv,np.where(np.isfinite(cp),cp,-np.inf))
 scores=np.zeros((N,2));retry=[0,0];secs=[0.,0.];bad=0
 for lo in range(0,N,BLOCK):
  a,b=reps[lo:lo+BLOCK].T
  with np.errstate(all='ignore'):
   Z=V[:,a]*V[:,b]
   norm=np.linalg.norm(Z,axis=0)
   usable=np.all(np.isfinite(Z),axis=0)&np.isfinite(norm)&(norm>1e-290)&(np.std(Z,axis=0)/norm>1e-12)
   for tr,A,T,Y,B,c1,c2,factor in ctx:
    U=Z[tr];W=Z[~tr]
    den=np.linalg.norm(U,axis=0)
    usable &= (den>1e-290)&np.isfinite(den)&(np.std(U,axis=0)/den>1e-12)
    for j,(u,v) in enumerate(((c1,c2),(A,T))):
     ts=clock()
     val,n=gains(u,v,Y,B,U,W)
     secs[j]+=clock()-ts;retry[j]+=n
     scores[lo:lo+len(a),j]+=val*factor**2
   scores[lo:lo+len(a)][~usable]=np.nan
   bad+=int((~usable).sum())
 score=np.column_stack((np.random.default_rng(seed).random(N),C/len(y),scores/len(y)))
 common=np.isfinite(score).all(axis=1)
 stats.update(invalid_values=bad,common=int(sum(common)),fallback_svd=retry,projection_seconds=secs)
 ranks={a:np.argsort(-np.where(common,score[:,i],-np.inf),kind='stable')[:stats['common']] for i,a in enumerate('BCDE')}
 selected={};seen={};rejections=Counter()
 for arm,order in ranks.items():
  chosen=[]
  for j in order:
   if j not in seen:
    l,r=[rows[i] for i in reps[j]]
    e='('+l['expression']+')*('+r['expression']+')'
    seen[j]=None
    try:
     t,n,vs=m.parse(e,len(D))
     assert m.proved(e,D) and len(vs)>2
     v=m.evaluator(t,X)
     assert np.array_equal(v,l['values']*r['values'])
     assert m.key(e)==tuple(sorted(l['key']+r['key']))
     seen[j]=dict(expression=e,nodes=n,variables=sorted(vs),level=2,composition_depth=1,
      carriers=[],values=v,norm=float(np.linalg.norm(v)),key=list(m.key(e)),mask=l['mask']|r['mask'],group=int(j),parents=reps[j].tolist())
    except (ArithmeticError,ValueError,SyntaxError) as exc:rejections[str(exc)]+=1
   if seen[j] is not None:chosen.append(seen[j])
   if len(chosen)==SLOTS:break
  selected[arm]=chosen
 assert len({len(o) for o in selected.values()})==1
 stats.update(rejected=dict(rejections),seconds=clock()-start)
 return selected,stats,dict(tags=tags,pairs=pairs,representative=idx,group=inv,score=score,common=common,parent=parent/len(y))
