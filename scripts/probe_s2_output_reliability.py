"""Fixed-cap JSON delivery probe using generated arithmetic examples only."""
import argparse
from collections import Counter
import json
from pathlib import Path

import requests

from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.discovery.proposal_runtime import strict_json_loads
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.provider_transport_preflight import _key
from scripts.run_regional_structural_matrix import hash_file, write
from scripts.s2_diagnostic_matrix import direct_request
from scripts.structured_edit_protocol import build_catalog
from scripts.structured_prompt_codec import encode


def plan():
    rows = []
    for case in range(4):
        examples = [{'x':[i/8, (i % 7)/4], 'y':(i/8)**2 + (case+1)*(i % 7)/4}
                    for i in range(32)]
        catalog = build_catalog([{'expression':'x0+x1'}], 2, f'fixture-{case}', 0)
        system, prompt = direct_request(catalog, {'training_examples':examples}, 0)
        wire, _ = encode(prompt)
        messages = [{'role':'system','content':system}, {'role':'user','content':json.dumps(wire,sort_keys=True)}]
        for effort in (('low','high') if case % 2 == 0 else ('high','low')):
            rows.append({'case':case,'body':{'model':'glm-5.3-flash','messages':messages,
                'temperature':0,'stream':False,'max_tokens':3072,'reasoning_effort':effort,
                'response_format':{'type':'json_object'}}})
    return rows


def score(body):
    choices = body.get('choices') or []
    choice = choices[0] if choices and isinstance(choices[0],dict) else {}
    message = choice.get('message') or {}
    content = message.get('content') or ''
    valid = False
    if isinstance(content,str) and content.strip():
        try:
            obj = strict_json_loads(content)
            if isinstance(obj,dict) and set(obj)=={'expression'} and isinstance(obj['expression'],str):
                compile_fixed_formula_support(obj['expression'],2)
                valid = True
        except (ValueError, SyntaxError, RuntimeError, RecursionError):
            pass
    usage = body.get('usage') or {}
    return {'valid_formula_json':valid,'finish_reason':choice.get('finish_reason'),
        'content_chars':len(content) if isinstance(content,str) else None,
        'reasoning_chars':len(message['reasoning_content']) if isinstance(message.get('reasoning_content'),str) else None,
        **{k:usage.get(k) for k in ('prompt_tokens','completion_tokens')}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','verify','execute'))
    p.add_argument('--freeze',type=Path,required=True)
    p.add_argument('--provider-env',type=Path)
    p.add_argument('--output-root',type=Path)
    a = p.parse_args()
    if a.action=='prepare':
        if not a.provider_env or a.output_root:
            p.error('prepare requires only a credential path and freeze destination')
        f={'schema':'s2-json-delivery-probe-v1','cases':plan(),'source_sha256':hash_file(__file__),
           'env_path':str(a.provider_env.resolve()),'env_sha256':hash_file(a.provider_env),
           'endpoint':'https://open.bigmodel.cn/api/paas/v4/chat/completions','retries':0}
        f['identity']=digest(f)
        write(a.freeze,f)
        return
    f=json.loads(a.freeze.read_bytes())
    if (f.pop('identity')!=digest(f) or f['cases']!=plan() or f['source_sha256']!=hash_file(__file__)
            or f['env_sha256']!=hash_file(f['env_path'])):
        raise ValueError('frozen probe identity mismatch')
    if a.action=='verify':
        assert score({'choices':[{'message':{'content':'{"expression":"x0**2+x1"}'}}]})['valid_formula_json']
        assert not score({'choices':[{'finish_reason':'length','message':{'content':''}}]})['valid_formula_json']
        assert not score({'choices':[{'message':{'content':'{"expression":'}}]})['valid_formula_json']
        print('8 requests verified; 3 offline response checks passed; no API calls')
        return
    if not a.output_root or a.provider_env:
        p.error('execute requires a new output root and uses the frozen credential path')
    a.output_root.mkdir(parents=True,exist_ok=False)
    headers={'Authorization':'Bearer '+_key(Path(f['env_path']))}
    rows=[]
    for index, case in enumerate(f['cases']):
        row={'case':case['case'],'effort':case['body']['reasoning_effort']}
        try:
            response=requests.post(f['endpoint'],json=case['body'],headers=headers,timeout=(10,120),allow_redirects=False)
            row['http_status']=response.status_code
            data=response.json()
            if isinstance(data,dict) and response.ok:
                row.update(score(data))
            elif isinstance(data,dict) and isinstance(data.get('error'),dict):
                row['error_code']=data['error'].get('code')
        except (requests.RequestException, ValueError) as error:
            row['error_type']=type(error).__name__
        rows.append(row)
        write(a.output_root/f'CALL_{index:02d}.json',row)
        if row.get('http_status')!=200:
            break
    summary={effort:dict(Counter('valid' if r.get('valid_formula_json') else 'invalid_or_failed'
        for r in rows if r['effort']==effort)) for effort in ('low','high')}
    result={'complete':len(rows)==len(f['cases']) and all(r.get('http_status')==200 for r in rows),
            'counts':summary,'rows':rows,'freeze_sha256':hash_file(a.freeze)}
    write(a.output_root/'RESULT.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
