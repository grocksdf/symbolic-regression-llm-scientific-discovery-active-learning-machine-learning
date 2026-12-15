"""Diagnostic replay of registered empty direct-formula responses at two caps."""
import argparse
import json
from pathlib import Path

import requests

from hypothesis_mvp.discovery.contracts import json_safe
from hypothesis_mvp.discovery.proposal_runtime import ProviderSettings, strict_json_loads
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.provider_transport_preflight import _key
from scripts.run_regional_structural_matrix import hash_file, write


def read(path):
    return json.loads(path.read_bytes())


def make_plan(root):
    source = read(root/'FREEZE.json')
    result = read(root/'RESULT.json')
    if not result['protocol_complete'] or source['schema']!='s2-fixed-parent-generation-interface-freeze-v1':
        raise ValueError('completed interface experiment required')
    provider = source['provider']
    cap = source['algorithm']['completion_per_call']['direct']
    entries = []
    for path in sorted(root.glob('block_*/direct/execute_*/RESPONSE.json')):
        response = read(path)
        outcomes = response['transport']['provider_outcomes']
        if not outcomes or response['raw'] is not None:
            continue
        last = outcomes[-1]
        if (last['provider_http_status'],last['provider_finish_reason'],last['provider_content_chars'],
                last['provider_completion_tokens']) != (200,'length',0,cap):
            continue
        req = path.with_name('PROVIDER_REQUEST.json')
        wire = read(req)
        rejection = read(path.with_name('EXECUTION_REJECTED.json'))
        if digest(wire)!=rejection['audit']['prompt_hash'] or wire['payload']['stage']!='direct_formula':
            raise ValueError('wire request provenance mismatch')
        messages = [{'role':'system','content':wire['system']},{'role':'user','content':json.dumps(
            json_safe(wire['payload']),ensure_ascii=False,sort_keys=True,separators=(',',':'))}]
        body = {'model':provider['provider_model'],'messages':messages,'temperature':ProviderSettings().temperature,
                'stream':False,'response_format':{'type':'json_object'},'reasoning_effort':provider['reasoning_effort']}
        if provider['thinking_type']:
            body['thinking']={'type':provider['thinking_type']}
        entries.append({'case':path.parent.relative_to(root).as_posix(),'wire_sha256':hash_file(req),
                        'original_response_sha256':hash_file(path),'width':wire['payload']['catalog']['n_features'],
                        'body':body})
    if len(entries)!=7 or result['provider_usage']['direct']['empty_length_terminations']!=7:
        raise ValueError('expected all seven recorded empty length terminations')
    env = Path(provider['provider_env'])
    if hash_file(env)!=provider['provider_env_sha256']:
        raise ValueError('credential identity changed')
    return {'source':str(root),'source_freeze_sha256':hash_file(root/'FREEZE.json'),
        'source_result_sha256':hash_file(root/'RESULT.json'),'script_sha256':hash_file(__file__),
        'entries':entries,'caps':[cap,2*cap],'credential_path':str(env),'credential_sha256':hash_file(env),
        'endpoint':provider['provider_url'].rstrip('/')+'/chat/completions','maximum_requests':14,
        'retries':0,'diagnostic_only':True}


def measure(data, width):
    choice = (data.get('choices') or [{}])[0]
    message = choice.get('message') or {}
    content = message.get('content') or ''
    valid = False
    try:
        row = strict_json_loads(content)
        if (isinstance(row,dict) and set(row)=={'expression'} and isinstance(row['expression'],str)
                and 0<len(row['expression'])<=4096):
            compile_fixed_formula_support(row['expression'],width)
            valid = True
    except (ValueError, TypeError, SyntaxError, RuntimeError, RecursionError):
        pass
    usage = data.get('usage') or {}
    reasoning = message.get('reasoning_content')
    return {'valid_formula_json':valid,'finish_reason':choice.get('finish_reason'),
        'content_chars':len(content) if isinstance(content,str) else None,
        'reasoning_chars':len(reasoning) if isinstance(reasoning,str) else None,
        **{key:usage.get(key) for key in ('prompt_tokens','completion_tokens')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','verify','execute'))
    parser.add_argument('--freeze',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--output-root',type=Path)
    a = parser.parse_args()
    if a.action=='prepare':
        if not a.source or a.output_root:
            parser.error('prepare requires source and freeze destination')
        write(a.freeze,make_plan(a.source.resolve()))
        return
    f = read(a.freeze)
    if f!=make_plan(Path(f['source'])):
        raise ValueError('saved replay or inputs have changed')
    if a.action=='verify':
        assert measure({'choices':[{'message':{'content':'{"expression":"x0"}'}}]},1)['valid_formula_json']
        assert not measure({'choices':[{'finish_reason':'length'}]},1)['valid_formula_json']
        print('7 archived prompts verified; 14 planned requests; no API calls')
        return
    if not a.output_root or a.source:
        parser.error('execute requires a new output root')
    a.output_root.mkdir(parents=True,exist_ok=False)
    headers = {'Authorization':'Bearer '+_key(Path(f['credential_path']))}
    rows = []
    for index, entry in enumerate(f['entries']):
        caps = f['caps'] if index%2==0 else f['caps'][::-1]
        for cap in caps:
            row = {'case':entry['case'],'max_tokens':cap}
            try:
                reply = requests.post(f['endpoint'],json={**entry['body'],'max_tokens':cap},headers=headers,
                                      timeout=(10,180),allow_redirects=False)
                row['http_status'] = reply.status_code
                if reply.status_code==200:
                    row.update(measure(reply.json(),entry['width']))
            except (requests.RequestException, ValueError, TypeError, AttributeError) as error:
                row['error_type'] = type(error).__name__
            rows.append(row)
            write(a.output_root/f'CALL_{len(rows):02d}.json',row)
            if row.get('http_status')!=200 or 'error_type' in row:
                break
        else:
            continue
        break
    counts = {}
    for cap in f['caps']:
        subset = [r for r in rows if r['max_tokens']==cap]
        counts[str(cap)] = {'attempted':len(subset),'valid':sum(r.get('valid_formula_json',False) for r in subset),
            'empty_length':sum(r.get('finish_reason')=='length' and r.get('content_chars')==0 for r in subset)}
    result = {'complete':len(rows)==f['maximum_requests'] and all('valid_formula_json' in r for r in rows),
              'counts':counts,'rows':rows,'freeze_sha256':hash_file(a.freeze)}
    write(a.output_root/'RESULT.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
