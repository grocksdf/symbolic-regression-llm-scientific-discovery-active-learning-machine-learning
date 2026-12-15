"""Truth-blind top-1 selection and post-commitment development evaluation.

Every fitted component uses the same selection responses. MSE ranks formulas;
exact MSE ties use exported AST complexity then stable candidate ID. No fits,
truth readers, source readers, or implicit best-of-reporting selection exist.
"""
import copy
import json
from dataclasses import fields
import numpy as np
from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.formula_discovery_evaluator import (
    EvaluationPolicy,assess_symbolic,predict_component,numeric_fidelity)
from scripts.fitted_formula_export import export_component
from scripts.reference_regression_predictive import ReferenceRegression
from scripts.predictive_scale_calibration import array_identity
from hypothesis_mvp.pcpi.reference.basis import design_matrix

CONTRACT='truth-blind-fitted-formula-top1-v1'

def _ids(values):
    ids=tuple(values)
    if not ids or len(set(ids))!=len(ids) or any(not isinstance(i,str) or not i for i in ids):
        raise ValueError('unique nonempty ordered row identities required')
    return ids

def select_top1(*,components,fit,fit_ids,generation_ids,selection,selection_ids,
                evaluation_ids,policy=EvaluationPolicy(),require_ood=False):
    """Freeze ONE expression before independent evaluation or truth access.

    generation_ids includes fit and every row used to adaptively generate the
    pool. evaluation_ids maps ID and optional OOD to reserved ordered identities.
    Missing/all-invalid pools yield an explicit failed selection, never refill.
    """
    fit_ids,used,select_ids=_ids(fit_ids),_ids(generation_ids),_ids(selection_ids)
    if (not isinstance(policy,EvaluationPolicy) or type(require_ood) is not bool
            or fit.role is not DataRole.DEVELOPMENT or selection.role is not DataRole.VALIDATION
            or len(fit_ids)!=len(fit.X) or len(select_ids)!=len(selection.X)
            or not set(fit_ids)<=set(used) or set(used)&set(select_ids)
            or fit.row_fingerprints&selection.row_fingerprints
            or not isinstance(evaluation_ids,dict) or 'ID' not in evaluation_ids
            or set(evaluation_ids)-{'ID','OOD'} or (require_ood and 'OOD' not in evaluation_ids)):
        raise ValueError('fitting/generation/selection/evaluation role scope mismatch')
    eval_ids={k:_ids(v) for k,v in evaluation_ids.items()}
    all_eval=sum(eval_ids.values(),())
    if len(set(all_eval))!=len(all_eval) or set(all_eval)&(set(used)|set(select_ids)):
        raise ValueError('evaluation/selection/generation overlap')
    if (not isinstance(components,dict) or any(not isinstance(k,str) or not k for k in components)
            or fit.X.shape[1]!=selection.X.shape[1]):raise ValueError('identified component pool required')
    scores=[];eligible=[]
    pool=copy.deepcopy(components)
    for name in sorted(pool):
        component=pool[name];exported=export_component(component,n_features=fit.X.shape[1])
        model=ReferenceRegression(**{f.name:component['predictor'][f.name] for f in fields(ReferenceRegression)})
        design=design_matrix(fit.X,component['support'])
        if model.fitting_identity!=digest({'design':array_identity(design),'targets':array_identity(fit.y)}):
            raise ValueError('component fitted on undeclared fitting rows')
        row={'candidate_id':name,'component_identity':digest(component),'complexity':exported['ast_nodes']}
        try:
            prediction=predict_component(component,selection.X,policy=policy)
            with np.errstate(over='raise',invalid='raise'):
                mse=float(np.mean((prediction-selection.y)**2))
            if not np.isfinite(mse):raise FloatingPointError('nonfinite selection error')
        except (ValueError,FloatingPointError) as error:
            row.update(status='prediction_failure',mse=None,error_type=type(error).__name__)
        else:
            row.update(status='scored',mse=mse)
            eligible.append((mse,row['complexity'],name))
        scores.append(row)
    selected=min(eligible)[2] if eligible else None
    record={'schema':CONTRACT,'pool_identities':{k:digest(v) for k,v in pool.items()},
        'selected_id':selected,'selected_component':pool[selected] if selected is not None else None,
        'status':'selected' if selected is not None else 'no_valid_formula',
        'ranking_rule':'MSE_then_exact_tie_AST_nodes_then_candidate_id',
        'selection_scores':scores,'selection_data_identity':selection.fingerprint,
        'generation_ids':used,'selection_ids':select_ids,'evaluation_ids':eval_ids,
        'fit_data_identity':fit.fingerprint,'policy':policy.__dict__,'require_ood':require_ood,
        'n_features':fit.X.shape[1],'truth_accessed':False,'evaluation_responses_accessed':False,
        'selection_row_fingerprints':sorted(selection.row_fingerprints),
        'fit_row_fingerprints':sorted(fit.row_fingerprints)}
    record['identity']=digest(record)
    return record

def evaluate_top1(record,*,frozen_selection_identity,truth,input_symbols,read_evaluation,
                  parameter_bindings=None):
    """Owner must commit selection across ALL arms before calling this.

    read_evaluation(split)->(ordered ids, validation RoleDataset). No selection
    or fitting occurs here. Retrospective development only; no heldout reader.
    """
    if (record.get('schema')!=CONTRACT or record.get('identity')!=frozen_selection_identity
            or digest({k:v for k,v in record.items() if k!='identity'})!=frozen_selection_identity):
        raise ValueError('frozen selection identity changed')
    policy=EvaluationPolicy(**record['policy']);selected=record['selected_component']
    if selected is None:
        return {'status':'no_valid_formula','selection_identity':frozen_selection_identity,
            'topology_and_ID_accuracy':False,'topology_and_ID_OOD_accuracy':False,
            'exact_formula_proven':False,'formula_recovery_claimed':False}
    if len(input_symbols)!=record['n_features']:raise ValueError('input metadata dimension mismatch')
    symbolic=assess_symbolic(selected,truth,input_symbols,parameter_bindings=parameter_bindings,policy=policy)
    opened=set(record['selection_row_fingerprints'])|set(record['fit_row_fingerprints']);numeric={}
    for split,expected in record['evaluation_ids'].items():
        ids,data=read_evaluation(split)
        if (tuple(ids)!=tuple(expected) or data.role is not DataRole.VALIDATION
                or len(ids)!=len(data.X) or data.X.shape[1]!=record['n_features']
                or opened&data.row_fingerprints):raise ValueError('independent development evaluation role mismatch')
        opened.update(data.row_fingerprints)
        try:prediction=predict_component(selected,data.X,policy=policy)
        except (ValueError,FloatingPointError):prediction=np.full(len(data.X),np.nan)
        numeric[split]=numeric_fidelity(prediction,data.y,policy=policy)
    topology=symbolic.get('topology_match')
    def joint(splits):
        if any(numeric[s]['all_point_accuracy']==0 for s in splits) or topology is False:return False
        if topology is None:return None
        return True
    id_result=joint(['ID'])
    both=joint(['ID','OOD']) if 'OOD' in numeric else None
    return {'schema':'selected-formula-development-evaluation-v1','status':'evaluated',
        'selection_identity':frozen_selection_identity,'symbolic':symbolic,'numeric':numeric,
        'topology_and_ID_accuracy':id_result,'topology_and_ID_OOD_accuracy':both,
        'exact_formula_proven':symbolic.get('canonical_exact') is True,
        'primary_endpoint':both if record['require_ood'] else id_result,
        'primary_definition':'topology_match_AND_allpoint_numeric_accuracy_not_exact_symbolic_recovery',
        'formula_recovery_claimed':False,'confirmation_accessed':False}

def summarize_endpoints(results):
    """Keep unresolved outcomes in the denominator and report identification bounds."""
    if not results:raise ValueError('all registered outcomes including failures required')
    values=[r.get('primary_endpoint',False if r.get('status')=='no_valid_formula' else None) for r in results]
    if any(v is not None and type(v) is not bool for v in values):raise ValueError('typed endpoint outcomes required')
    yes=sum(v is True for v in values);no=sum(v is False for v in values);unknown=sum(v is None for v in values)
    return {'registered_rows':len(values),'success':yes,'failure':no,'unresolved':unknown,
        'success_rate_lower_bound':yes/len(values),'success_rate_upper_bound':(yes+unknown)/len(values),
        'unresolved_rows_dropped':False,'exact_symbolic_recovery_claimed':False}
