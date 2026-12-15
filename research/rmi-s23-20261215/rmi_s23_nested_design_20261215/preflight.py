"""Availability of matched inner terms only. No response, task labels, new expressions or scoring."""
from pathlib import Path
import csv,gzip,json,hashlib,sys,collections,statistics
OUT=Path(__file__).resolve().parent
R=OUT.parent/'rmi_s23_interaction_20261215'
CORE=OUT.parent/'rmi_reciprocal_repair_20261215'/'corrected'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def main():
 c=read(R/'RUN_CONTRACT.json')
 lock=read(R/'FROZEN.json')
 assert sha(R/'RUN_CONTRACT.json')==lock['contract']=='d6178eb991a4985ded9c4a09354eaa1ba84c9bb8f0376f5d55c8175738211344'
 for k,v in c['core'].items():assert sha(CORE/k)==v
 sys.path.insert(0,str(CORE))
 import conditioned_induction as m
 rows=[]
 for q,h in lock['records'].items():
  d=R/'runs'/q;assert sha(d/'terminal.json')==h
  p=d/'dictionary.json.gz';assert sha(p)==read(d/'terminal.json')['files'][p.name]
  with gzip.open(p) as fd:atoms=json.load(fd)['rows']
  info=c['inputs'][q];assert len(atoms)==info['width']
  types=collections.Counter()
  for atom in atoms:
   if not atom['mask']:continue
   e=atom['expression'];cert=m.proof_on(e,m.universal(info['n']))
   assert cert['status']=='PROVEN_ON_DOMAIN' and m.parse(e,info['n'])[1]==atom['nodes']
   types[atom['nodes'],atom['mask'],tuple(cert['output_signs'])]+=1
  def pairs(predicate):return sum(k*(k-1)//2 for (n,b,s),k in types.items() if predicate(n,b,s))
  a=pairs(lambda n,b,s:True);b=pairs(lambda n,b,s:b.bit_count()>=2)
  nz=pairs(lambda n,b,s:0 not in s)
  rows.append(dict(q=q,n=info['n'],pairs=a,multivar=b,nonzero=nz,positive=pairs(lambda n,b,s:s==(1,)),multivar_nonzero=pairs(lambda n,b,s:b.bit_count()>=2 and 0 not in s)))
 assert len(rows)==240
 stats={k:dict(total=sum(r[k] for r in rows),tasks=sum(bool(r[k]) for r in rows),median=statistics.median(r[k] for r in rows)) for k in list(rows[0])[2:]}
 with (OUT/'dictionary_pairs.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
 with (OUT/'dictionary_summary.json').open('x') as f:json.dump(dict(algorithm=sha(Path(__file__)),freeze=sha(R/'FROZEN.json'),stats=stats),f,indent=2)
 print(stats)
if __name__=='__main__':main()
