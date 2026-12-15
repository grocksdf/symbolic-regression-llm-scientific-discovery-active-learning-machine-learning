"""Add input SHA256 identities to an explicit development matrix specification.
Hashes bytes only; never interprets diagnosis targets. No automatic task selection.
"""
import argparse
import json
from pathlib import Path
from run_r2_structural_analysis import file_hash


def prepare(spec,output):
    spec=Path(spec).resolve();out=Path(output).resolve();obj=json.loads(spec.read_text(encoding='utf8'))
    if obj.get('data_provenance')!='frozen_development_only':raise ValueError('development provenance required')
    for c in obj['coordinates']:
        for role in ('fit','calibration','selection','diagnosis','r1_brief'):
            if role not in c:continue
            src=c[role];src={'path':src} if isinstance(src,str) else dict(src)
            path=(spec.parent/src['path']).resolve();h=file_hash(path)
            if src.get('sha256',h)!=h:raise ValueError(f'{role}: registered hash mismatch')
            src.update(path=str(path),sha256=h);c[role]=src
    with open(out,'x',encoding='utf8') as f:json.dump(obj,f,indent=2,ensure_ascii=False)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--output',required=True);a=p.parse_args();print(prepare(a.spec,a.output))
