"""Response-free validation and resource inventory."""
import csv, hashlib, json, re, sys
from collections import Counter
from pathlib import Path
from fixtures import available_memory

H=Path(__file__).resolve().parent
O=H.parent
ROOT=O.parent
P=H/'RMI_S24_CLOSEOUT_AND_FSS_NEXT_PLAN'
R=O/'rmi_reciprocal_repair_20261215'
V=ROOT/'rmi_v93_external_20261210'
S=O/'rmi_s24_20261215'

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(p.read_bytes())
def verify(root,manifest):
    for k,v in manifest.items():
        if sha(root/k)!=v:
            raise ValueError('SHA256 mismatch '+k)
def save(name,o):
    with (H/name).open('x',encoding='utf-8') as f: json.dump(o,f,ensure_ascii=False,indent=2)

def proof():
    verify(P,read(P/'SHA256SUMS.json'))
    manifest=read(S/'RMI_S24_RESEARCH_SYNC_AND_SOLUTION/CORE_SHA256SUMS.json')
    verify(V,manifest)
    assert len(manifest)==717
    c=read(R/'repair/contract.json')
    verify(R/'corrected',c['source'])
    assert [k for k in c['source'] if sha(V/k)!=c['source'][k]]==['budget_induction.py']
    checks={}
    for role in ('original','repair'):
        d=R/role
        frozen=read(d/'freeze.json')
        assert frozen['contract']==sha(d/'contract.json')
        assert read(d/'contract.json')['requests']==c['requests']
        assert set(frozen['records'])==set(c['requests'])
        checks[role]={}
        for q,row in frozen['records'].items():
            verify(d/q,row['files'])
            checks[role][q]=dict(status=row['status'],input_sha256=c['requests'][q],outputs=row['files'])
    return dict(core_files=len(manifest),repaired_files=len(c['source']),cases=checks,patch_sha256=sha(R/'proof.patch'))

def inventory():
    wanted={'numpy','torch','scipy','sympy','pandas','pysr','juliacall','vllm','isalsr','nestynet-sr'}
    env={}
    for v in sorted((ROOT/'.venvs').iterdir()):
        packages={}
        site=v/'Lib/site-packages'
        if not site.exists():continue
        for p in site.glob('*.dist-info'):
            package,_,version=p.name.removesuffix('.dist-info').rpartition('-')
            package=package.lower().replace('_','-')
            if package in wanted:packages[package]=version
        cv=v/'pyvenv.cfg'
        pyversion=None
        if cv.exists():
            for line in cv.read_text(encoding='utf-8').splitlines():
                if line.startswith('version = '):pyversion=line.split('=',1)[1].strip()
        env[v.name]=dict(python=pyversion,packages=packages)
    installed={k for v in env.values() for k in v['packages']}
    manifest=ROOT/'.venvs/llm_srbench_metadata_py312/julia_env/Manifest.toml'
    st=manifest.read_text()
    jl=re.search(r'julia_version = "([^"]+)"',st)[1]
    block=st.split('[[deps.SymbolicRegression]]')[1].split('[[deps.')[0]
    sr=re.search(r'version = "([^"]+)"',block)[1]
    pkg=re.search(r'git-tree-sha1 = "([^"]+)"',block)[1]
    memory=available_memory()
    source_scopes=[ROOT,ROOT/'.external',ROOT/'下载',Path.home()/'.cache'/'huggingface'/'hub']
    hints={}
    for d in source_scopes:
        if d.exists():
            hints[str(d)]=[p.name for p in d.iterdir() if re.search('nesty|isal|hybrid|restart|qwen',p.name,re.I)]
    wrapper=H/'PYSR_WRAPPER_LOCAL_TEMP.log'
    tested=wrapper.exists() and 'WRAPPER_OK' in wrapper.read_text(errors='replace')
    return dict(env=env,python=sys.version,available_bytes=memory,memory_minimum=4*2**30,
        local_artifact_hints=hints,source_audits=read(H/'UPSTREAM_SOURCE.json'),
        comparator=dict(NestyNet=dict(status='UNAVAILABLE_LOCAL',reason='Official public source pinned, local checkout and runnable dependency set not found in inspected locations.'),
          PySR=dict(status='WRAPPER_CONSTRUCTED_BACKEND_FIXTURE_PASS' if tested else 'BACKEND_FIXTURE_PASS_WRAPPER_PENDING',
                    python_package=env['llm_srbench_metadata_py312']['packages'].get('pysr'),
                    julia=jl,symbolicregression=sr,package_tree=pkg,manifest_sha256=sha(manifest)),
          RESTART=dict(status='UNAVAILABLE',reason='Official sources inspected remotely. Local Qwen3-8B weights and vLLM not located.',
                       vllm_installed='vllm'in installed),
          HybridSR=dict(status='SOURCE_NOT_READY',reason='Public main shows a single README at inspected commit.'),
          IsalSR=dict(status='NOT_RUN',installed='isalsr'in installed,
                      reason='No installed official canonicalizer located. Static API audit only.')))

def candidate_contract(inventory):
    seed='RMI-S24-pilot-v1|'
    frozen=read(S/'RUN_CONTRACT.json')
    source=ROOT/'experiments_rmi_llm_srbench_v1/metadata/BENCHMARK_CONTRACT.json'
    meta={row['coordinate']:row for row in read(source)['tasks']}
    priority={}
    for q,m in meta.items():
        dimension=frozen['jobs'][q]['dimension']
        family=m['family']
        group=('Transform:'+str(dimension)) if family=='lsr_transform' else family
        priority.setdefault(group,[]).append((hashlib.sha256((seed+m['task']).encode()).hexdigest(),q))
    rows=[]
    for k,items in sorted(priority.items()):
        for rank,q in sorted(items)[:1 if k.startswith('Transform:') else 6]:
            j=frozen['jobs'][q]
            rows.append(dict(q=q,family=meta[q]['family'],stratum=k,dimension=j['dimension'],
                             fit_seed=j['seed'],ordering_hash=rank,request=j['input'],baseline_files=j['base']))
    assert len(rows)==30 and {r['q'] for r in rows}==set(frozen['pilot'])
    assert {r['dimension'] for r in rows if r['stratum'].startswith('Transform:')}=={2,3,4,5,6,8}
    counts=Counter(r['family'] for r in rows)
    assert len(counts)==5 and set(counts.values())=={6}
    plan=read(P/'NEXT_EXPERIMENT_CONTRACT.json')
    return dict(status='FROZEN_ROSTER_NOT_AUTHORIZED_TO_RUN',
        gates=dict(memory=('PASS' if inventory['available_bytes']>=4*2**30 else 'RESOURCE_HOLD'),
                   production_runner='NOT_READY',production_firewall='NOT_VERIFIED',
                   developer_review='PENDING',comparator_health='PARTIAL'),
        upstream_plan=sha(P/'NEXT_EXPERIMENT_CONTRACT.json'),historical_inputs=sha(S/'RUN_CONTRACT.json'),
        data_identity=sha(source),budget=plan['budget'],arms=plan['arms'],selection_rows=50,
        fit_rows=150,folds=5,node_cap=20,generator_inputs=['anonymous fit X','fit y','declared domain','seed'],
        preserved_baseline='Set union of full A and proved new candidates after sealed generation',
        placebo='Matched random allocation and frozen within-stratum permutation auxiliaries required before F2/F3 efficacy claims.',
        historical_development=True,independent={'qualified':0,'required':8,'status':'NOT_RUN'},
        roster=rows)
if __name__=='__main__':
    save('PROOF_CHECK.json',proof())
    result=inventory()
    save('LOCAL_INVENTORY.json',result)
    save('PILOT30_CONTRACT.json',candidate_contract(result))
    print(result['available_bytes'],result['comparator'])
