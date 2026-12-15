import zipfile
from inventory import H,O,R,P,sha,read,verify
import json
def build():
    key={'README_zh.md','ADAPTER_DESIGN_zh.md','inventory.py','fixtures.py','pysr_backend_fixture.jl',
         'RECIPROCAL_TESTS.log','S24_VERIFY.json','FIXTURE_RESULTS.json','FIXTURES.log',
         'PROOF_CHECK.json','LOCAL_INVENTORY.json','UPSTREAM_SOURCE.json','UPSTREAM_SHA256.json',
         'PILOT30_CONTRACT.json','FINAL_PREFLIGHT.json','PYSR_BACKEND.log','package_preflight.py',
         'dag_fixture.py','DAG_FIXTURE_RESULTS.json'}
    files={name:H/name for name in key}
    files.update({p.name:p for p in H.glob('PYSR_WRAPPER*.log')})
    files.update({f'upstream_handoff/{p.name}':p for p in P.iterdir() if p.is_file()})
    for path in ('proof.patch','tests_passed.json','repair/contract.json','repair/freeze.json','original/contract.json',
                 'original/freeze.json','postfreeze/repairs.json'):
        files[f'reciprocal/{path}']=R/path
    final=read(H/'FINAL_PREFLIGHT.json')
    verify(H,final['pinned_files'])
    out=O/'RMI_PCFSS_COMPARATOR_PREFLIGHT.zip'
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
        manifest={k:sha(p) for k,p in sorted(files.items())}
        for n,p in sorted(files.items()): z.write(p,n)
        z.writestr('SHA256SUMS.json',json.dumps(manifest,indent=2))
    import hashlib
    with zipfile.ZipFile(out) as z:
        assert len(z.namelist())==len(manifest)+1
        for k,v in manifest.items():
            with z.open(k) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==v
    print(len(manifest),sha(out),out.stat().st_size)
if __name__=='__main__':build()
