"""Convert a frozen R2/BCSC *development NPZ manifest*, without opening any dataset.
No auto-registration or authorization. Output must be reviewed and frozen locally.
"""
import argparse,json,sys
from pathlib import Path
from run_r2_structural_analysis import write
from hypothesis_mvp.discovery import bcsc_solver_upgrade as core
from bcsc_external_solver_worker import source_sha,file_sha


def prepare(source,output,*,pysr_python,sr4mdl_python=None,sr4mdl_root=None,checkpoint=None,trust=False,device='cpu',r2_arm=None,timeout=600,include_grammar=False):
    source=Path(source).resolve();root=source.parent;old=json.loads(source.read_text(encoding='utf8'))
    if old.get('data_provenance')!='frozen_development_only' or not old.get('bank_prediction_provenance'):raise ValueError('explicit development manifest required')
    if not old.get('coordinates'):raise ValueError('coordinates missing')
    coords=[]
    allowed={'id','task','seed','bank_id','fit','calibration','selection','diagnosis','parent_expression','bank_expression','templates','templates_source_role','library_expressions','library_source_role'}
    for item in old['coordinates']:
        if set(item)-allowed:raise ValueError(f'unsupported coordinate fields: {set(item)-allowed}; adapt explicitly')
        c=dict(item)
        for role in ('fit','calibration','selection','diagnosis'):
            if role in c:
                v=c[role]
                if set(v)!={'path','sha256'}:raise ValueError('unexpected NPZ reference fields')
                c[role]={'path':str((root/v['path']).resolve()),'sha256':v['sha256']}
        coords.append(c)
    bc=old.get('bcsc_settings',old.get('grammar_settings',{}));base=r2_arm or bc.get('r2_arm')
    if not base:raise ValueError('specify actual frozen R2 baseline arm; do not guess')
    settings={'r2_arm':base}
    for k in ('max_templates','fragment_nodes','anchor_alpha','anchor_sigma_multiplier','min_abs_b_relative'):
        if k in bc:settings[k]=bc[k]
    core.Settings(**settings)
    backends={'pysr':{'python':str(Path(pysr_python).resolve()),'timeout_seconds':timeout}}
    arms=['r2','pysr_direct','pysr_ordinary','pysr_bank'];comparisons=[['pysr_ordinary','r2'],['pysr_ordinary','pysr_direct'],['pysr_bank','pysr_ordinary'],['pysr_bank','r2']]
    if include_grammar:
        if not bc or bc.get('backend')!='grammar' or bc.get('r2_arm')!=base:raise ValueError('explicit matching existing Grammar settings required')
        arms.insert(1,'bcsc_grammar');comparisons.append(['pysr_ordinary','bcsc_grammar'])
    if sr4mdl_python:
        if not sr4mdl_root or not checkpoint or not trust:raise ValueError('SR4MDL requires explicit trust')
        backends['sr4mdl']={'python':str(Path(sr4mdl_python).resolve()),'upstream_root':str(Path(sr4mdl_root).resolve()),'checkpoint':str(Path(checkpoint).resolve()),
            'source_sha256':source_sha(sr4mdl_root),'checkpoint_sha256':file_sha(checkpoint),'trusted_checkpoint':True,'device':device,'timeout_seconds':timeout}
        arms+=['sr4mdl_direct','sr4mdl_completion'];comparisons += [['sr4mdl_direct','pysr_direct'],['sr4mdl_completion','sr4mdl_direct']]
    spec={'description':'BCSC external solver development; review caps and actual R2 baseline before registration',
          'data_provenance':old['data_provenance'],'bank_prediction_provenance':old['bank_prediction_provenance'],
          'coordinates':coords,'config':old.get('config',{}),'solver_settings':settings,'backends':backends,'arms':arms,'comparisons':comparisons}
    if include_grammar:spec['grammar_settings']=bc
    if old.get('e2e'):
        e=dict(old['e2e'])
        for k in ('python','weights','upstream_root'):
            if k in e:e[k]=str((root/e[k]).resolve())
        spec['e2e']=e
    write(Path(output),spec);return spec


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--pysr-python',required=True)
    p.add_argument('--sr4mdl-python');p.add_argument('--sr4mdl-root');p.add_argument('--checkpoint');p.add_argument('--trusted-checkpoint',action='store_true');p.add_argument('--device',default='cpu')
    p.add_argument('--r2-arm');p.add_argument('--timeout-seconds',type=float,default=600);p.add_argument('--include-grammar',action='store_true');a=p.parse_args()
    spec=prepare(a.source,a.output,pysr_python=a.pysr_python,sr4mdl_python=a.sr4mdl_python,sr4mdl_root=a.sr4mdl_root,checkpoint=a.checkpoint,trust=a.trusted_checkpoint,device=a.device,r2_arm=a.r2_arm,timeout=a.timeout_seconds,include_grammar=a.include_grammar)
    print(json.dumps({'coordinates':len(spec['coordinates']),'arms':spec['arms'],'output':a.output,'status':'DRAFT_NOT_REGISTERED'},indent=2))
if __name__=='__main__':main()
