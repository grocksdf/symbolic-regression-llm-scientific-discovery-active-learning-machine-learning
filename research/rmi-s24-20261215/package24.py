from audit24 import *
import zipfile
def build():
    full=read(H/'FULL_FROZEN.json');receipt=read(H/'EVALUATION_RECEIPT.json')
    assert sha(H/'FULL_FROZEN.json')==receipt['assessment_freeze']
    assert len(full['terminals'])==len(receipt['rows'])==240
    terminal_index={}
    paths={}
    for q,h in full['terminals'].items():
        d=H/'runs'/q
        assert h==sha(d/'DONE.json')
        t=read(d/'DONE.json')
        verify(d,t['outputs'])
        ev=receipt['rows'][q]
        assert sha(H/ev['path'])==ev['sha256']
        terminal_index[q]=dict(directory=str(d),terminal_sha256=h,files=t['outputs'])
        for k in ('DONE.json','SELECTION.json'):
            paths[f'runs/{q}/{k}']=d/k
        paths[ev['path']]=H/ev['path']
    save(H/'STORED_ARTIFACTS.json',terminal_index)
    for f in H.iterdir():
        if f.is_file() and f.name!='RESULTS.json':
            paths[f.name]=f
    for f in P.iterdir():
        if f.is_file():paths[f'handoff/{f.name}']=f
    for dir,names in [
        (R,('proof.patch','tests_passed.json','repair/contract.json','repair/freeze.json',
            'original/contract.json','original/freeze.json','postfreeze/repairs.json','interaction/interaction.csv','interaction/lock.json')),
        (S,('PACK_VERIFIED.json','RUN_CONTRACT.json','FROZEN.json')),
        (O/'rmi_s23_boundary_20261215',('ATTRIBUTION.csv','SUMMARY.json','LOCK.json')),
        (O/'rmi_s23_nested_design_20261215',('GITHUB_SOURCES.json',))]:
        for n in names:paths[f'prior/{dir.name}/{n}']=dir/n
    paths['handoff/README_REPLAY.txt']=H/'README_zh.md'
    output=O/'RMI_S24_RESEARCH_EVIDENCE.zip'
    hashes={k:sha(v) for k,v in sorted(paths.items())}
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name,p in sorted(paths.items()):z.write(p,name)
        z.writestr('SHA256SUMS.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(output) as z:
        assert len(z.namelist())==len(hashes)+1
        for k,v in hashes.items():
            with z.open(k) as fd:assert hashlib.file_digest(fd,'sha256').hexdigest()==v
    print(len(hashes),sha(output),output.stat().st_size)
if __name__=='__main__':build()
