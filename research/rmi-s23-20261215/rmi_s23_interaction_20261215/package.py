"""Package only signed records, source, generated candidates and logs. No vault or raw benchmark files."""
from control import *
import zipfile
def package(path,files):
 assert not path.exists()
 manifest={}
 with zipfile.ZipFile(path,'x',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for name,p in sorted(files.items()):
   assert p.is_file() and '..' not in Path(name).parts and name not in manifest
   manifest[name]=sha(p)
   z.write(p,name,compress_type=zipfile.ZIP_STORED if p.suffix in {'.gz','.npz'} else zipfile.ZIP_DEFLATED)
  z.writestr('SHA256SUMS.json',json.dumps(manifest,ensure_ascii=False,indent=2))
 with zipfile.ZipFile(path) as z:
  chk=json.loads(z.read('SHA256SUMS.json'))
  assert chk==manifest and len(z.namelist())==len(manifest)+1
  for k,v in chk.items():
   with z.open(k) as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()==v
 return dict(path=path.name,sha256=sha(path),files_verified=len(manifest),bytes=path.stat().st_size)
def main():
 c=verify();full={};light={}
 fr=read(H/'FROZEN.json');ee=read(H/'EVALUATION_COMPLETE.json')
 assert ee['freeze']==sha(H/'FROZEN.json') and fr['contract']==sha(F)
 assert len(fr['records'])==len(ee['results'])==240
 assert read(H/'EVALUATION_STARTED.json')['code']==sha(H/'score.py')
 assert read(H/'SUMMARY.json')['analysis']==sha(H/'analysis_tables.py')
 for q,v in fr['records'].items():
  root=H/'runs'/q;d=H/'evaluation'/q
  assert sha(root/'terminal.json')==v and sha(d/'done.json')==ee['results'][q]
  for p in (root/'terminal.json',d/'done.json'):
   light[p.relative_to(H).as_posix()]=p
  for name,digest in read(root/'terminal.json')['files'].items():
   p=root/name;assert sha(p)==digest
   rec=full if p.suffix in {'.gz','.npz'} else light
   rec[p.relative_to(H).as_posix()]=p
  for name,digest in read(d/'done.json')['sha'].items():
   p=d/name;assert sha(p)==digest
   light[p.relative_to(H).as_posix()]=p
 for k in c['core']:light['source/corrected/'+k]=CORE/k
 original=ROOT/'rmi_v93_external_20261210'
 for k in ['strict_top1.py','original_evaluator/scripts/formula_discovery_evaluator.py']:
  light['source/reference/'+k]=original/k
 for k in ['adapter.py','eval_worker.py','metadata/CORE_SHA256SUMS.json']:
  light['source/adapter/'+k]=ROOT/'experiments_rmi_llm_srbench_v1'/k
 light['source/previous_audit.py']=H.parent/'rmi_pool_attribution_20261215/audit.py'
 light['PROPOSAL.md']=H.parent/'RMI_S23_INTERACTION_PROPOSAL_20261215.md'
 assert (H/'README_zh.md').is_file() and (H/'MECHANISM.json').is_file()
 for p in H.iterdir():
  if p.is_file() and p.suffix in {'.py','.md','.log','.json','.csv'} and p.name!='PACK_VERIFIED.json':
   light[p.name]=p
 name='RMI_S23_FIVE_ARM_'
 ext=package(H.parent/(name+'TRACES_20261215.zip'),full)
 write(H/'TRACE_ARCHIVE.json',ext);light['TRACE_ARCHIVE.json']=H/'TRACE_ARCHIVE.json'
 res=package(H.parent/(name+'RESULTS_20261215.zip'),light)
 write(H/'PACK_VERIFIED.json',dict(results=res,trace=ext))
 print(res,ext)
if __name__=='__main__':main()
