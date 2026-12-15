"""Fixed-budget fresh complete proposals. Only registered fitting data is visible."""
from dataclasses import asdict
import json
from pathlib import Path

from hypothesis_mvp.data.roles import DataRole, RoleDataset
from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
from hypothesis_mvp.discovery.proposal_runtime import ProposalRuntime, ProviderSettings, ProviderRoute
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.discovery.structural_plan_pool import StructuralPlan
from hypothesis_mvp.discovery.bank_search_feedback import (
    BankSearchFeedback, validate_feedback_source, validate_bank_prompt_feedback,
)
from scripts.provider_transport_preflight import _key
from scripts.run_regional_structural_matrix import write


CONTEXT_CONTRACT = 'selector-bank-context-generation-v1'

SYSTEM = ('Return one JSON object with candidates: an array of exactly four objects '
          'with equation (complete RHS), parent_index (integer) and rationale (string). '
          'parent_index is ZERO-BASED: use only the explicitly listed allowed_parent_indices. '
          'Invent complementary symbolic predictions from the supplied training-only evidence. '
          'Use only x0,x1,..., finite numeric literals,+,-,*,/,constant powers,sin,cos,tanh,exp,log,sqrt,Abs. '
          'No target symbols, assignments, code, fitted scores or claimed admission. '
          'Different formulas should express different structural hypotheses.')


def generation_feedback_packet(freeze, fit, *, feedback=None,
                               expected_bank_identity=None, forbidden_row_ids=()):
    """Validate generation-side evidence before transport, with an explicit opt-in.

    The blind/local comparison shares the same inventory and grammar. Local is
    a fitting-side descriptive cue, not evidence for admission or AST utility.
    Legacy freezes remain byte-for-byte prompt compatible.
    """
    contract = freeze.get('proposal_context_contract', 'legacy')
    mode = freeze.get('proposal_context_mode', 'legacy')
    if contract == 'legacy':
        if mode != 'legacy' or feedback is not None:
            raise ValueError('legacy generation cannot acquire new feedback')
        return None
    if contract != CONTEXT_CONTRACT or mode not in {'blind', 'local'}:
        raise ValueError('unknown explicit generation context contract')
    if not isinstance(feedback, BankSearchFeedback):
        raise ValueError('generation needs frozen BankSearchFeedback')
    if not isinstance(fit, RoleDataset) or fit.role is not DataRole.DEVELOPMENT:
        raise ValueError('generation diagnostics require the typed development fitting role')
    if not expected_bank_identity or feedback.bank_identity != expected_bank_identity:
        raise ValueError('generation feedback Bank identity mismatch')
    if (not forbidden_row_ids or any(not isinstance(v,str) or not v for v in forbidden_row_ids)
            or set(feedback.search_row_ids).intersection(forbidden_row_ids)):
        raise ValueError('generation feedback overlaps independent roles')
    validate_feedback_source(feedback, fit.X, fit.y)
    packet = feedback.prompt_payload('blind' if mode == 'blind' else 'bank',
                                     diagnostic_scope='none' if mode == 'blind' else 'local')
    validate_bank_prompt_feedback(packet)
    return packet


def generate(freeze, shared, fit, regions, output, *, feedback=None,
             expected_bank_identity=None, forbidden_row_ids=()):
    packet = generation_feedback_packet(
        freeze, fit, feedback=feedback, expected_bank_identity=expected_bank_identity,
        forbidden_row_ids=forbidden_row_ids)
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    if packet is not None:
        write(output/'GENERATION_CONTEXT_FROZEN.json', {
            'contract': CONTEXT_CONTRACT, 'mode': freeze['proposal_context_mode'],
            'bank_identity': expected_bank_identity, 'feedback_identity': feedback.identity,
            'source_data_identity': feedback.search_data_identity,
            'search_row_ids': feedback.search_row_ids, 'packet': packet,
            'independent_responses_used': False,
            'claim_boundary': 'Fitting-side generation cue; no posterior authority or efficacy claim.'})
    settings=ProviderSettings(routes=(ProviderRoute(base_url=freeze['provider_url'],model=freeze['provider_model'],
        api_key=_key(Path(freeze['provider_env']))),),attempts=1,max_tokens=4096,
        thinking_type=freeze['thinking_type'],reasoning_effort=freeze['reasoning_effort'])
    runtime=ProposalRuntime(EquationRuntime(fit.X.shape[1],refit_policy='pcpi-expanded-fixed-inner-v1'),
                            fit.X.shape[1],settings,4)
    parents=[r['expression'] for r in shared['E0_rows']]
    # Fixed score-blind evenly spaced training examples, no audit/admission/reporting readers.
    import numpy as np
    indices=np.linspace(0,len(fit.X)-1,min(32,len(fit.X)),dtype=int)
    plans,audits,rejections=[],[],[]
    for call in range(8):
        payload={'contract':'selector-complete-training-only-v1','call_index':call,'parents':parents,
                 'n_features':fit.X.shape[1],'training_examples':[
                     {'x':fit.X[i].tolist(),'y':float(fit.y[i])} for i in indices],
                 'previous_equations':[p.expression for p in plans],
                 'allowed_parent_indices':list(range(len(parents)))}
        if packet is not None:
            payload['contract'] = CONTEXT_CONTRACT
            # JSON copy prevents a provider adapter from mutating later requests.
            payload['bank_predictive_search_feedback'] = json.loads(json.dumps(packet, allow_nan=False))
        write(output/f'REQUEST_{call:02d}.json',{'system':SYSTEM,'payload':payload})
        raw,telemetry=runtime.complete_json(system_message=SYSTEM,payload=payload)
        write(output/f'RESPONSE_{call:02d}.json',{'raw':raw,'telemetry':telemetry})
        requests=telemetry.get('provider_requests',[telemetry])
        attempts=[o for r in requests for o in r.get('provider_outcomes',[])]
        if not attempts or any(o.get('provider_http_status')!=200 for o in attempts):
            raise ValueError('provider failure cannot become abstention')
        rows=raw.get('candidates')
        if not isinstance(rows,list) or len(rows)!=4: raise ValueError('exactly four complete proposals required')
        ids=[]
        for index,row in enumerate(rows):
            if (not isinstance(row,dict) or type(row.get('parent_index')) is not int
                    or not 0<=row['parent_index']<len(parents) or not isinstance(row.get('equation'),str)
                    or not isinstance(row.get('rationale'),str) or not row['rationale'].strip()):
                rejections.append({'call':call,'index':index,'reason':'invalid complete-proposal contract','raw_candidate':row})
                continue
            p=StructuralPlan(row['equation'],parents[row['parent_index']],regions[0]['id'],'complete_llm_proposal',
                'llm',digest([call,index,raw]),prompt_hash=digest([SYSTEM,payload]),response_hash=digest(raw))
            plans.append(p);ids.append(p.identity)
        audits.append({'plan_ids':ids,'batch_prompt_hash':digest([SYSTEM,payload]),'batch_response_hash':digest(raw),
                       'logical_calls':len(requests),'provider_attempts':len(attempts),
                       'prompt_tokens':sum(o['provider_prompt_tokens'] for o in attempts) if all(o.get('provider_prompt_tokens') is not None for o in attempts) else None,
                       'completion_tokens':sum(o['provider_completion_tokens'] for o in attempts) if all(o.get('provider_completion_tokens') is not None for o in attempts) else None})
    write(output/'COLLECTION_FROZEN.json',{'plans':[asdict(p) for p in plans],'audits':audits,'rejections':rejections})
    return tuple(plans),audits
