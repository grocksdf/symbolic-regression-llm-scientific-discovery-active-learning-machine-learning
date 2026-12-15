"""Nontrivial structural materials and truth-blind fixed-capacity retention."""
import ast
import itertools
import math
from collections import Counter
import numpy as np
import sympy as sp

from hypothesis_mvp.discovery.formula_recovery import _parse,_topology
from hypothesis_mvp.discovery.structural_identifiability import (
    Candidate,H1Input,H1Policy,analyze,freeze_candidate_identity,
)
from hypothesis_mvp.discovery.bank_selection import (
    select_operational_capacity_bank,PORTFOLIO_CAPACITY_METHOD,DIVERSITY_CAPACITY_METHOD,
    _candidate_portfolios,_required_roles,
)
from hypothesis_mvp.discovery.source_stacking import DIVERSITY_METHOD
from hypothesis_mvp.discovery.pcpi_adapter import structural_terms
from hypothesis_mvp.pcpi.reference import NormalInverseGammaPrior
from scripts.structured_edit_protocol import _sites
from scripts.structured_prompt_codec import edit_addresses
from scripts.run_r2_structural_analysis import file_hash

CAPACITY=4


def material_inventory(expression,names,*,truth=False):
    sites=list(_sites(ast.parse(expression,mode='eval').body))
    root,params=_parse(expression,names,truth=truth,max_ast_nodes=512)
    inputs=frozenset(sp.Symbol(f'x{i}') for i in range(len(names)))
    records={}
    def relevant(n):
        return n.free_symbols & inputs
    def primary(n):
        variables=relevant(n)
        operations=sum(not x.is_Atom for x in sp.preorder_traversal(n))
        return bool(variables) and (operations>=2 or isinstance(n,(sp.Mul,sp.Pow)) and len(variables)>=2)
    proper=[n for n in sp.preorder_traversal(root) if n!=root and primary(n)]
    targets=proper if proper else ([root] if primary(root) else [])
    for node in sp.preorder_traversal(root):
        if not relevant(node) or node.is_Atom:continue
        kind=('variable_interaction' if isinstance(node,(sp.Mul,sp.Pow)) and len(relevant(node))>=2
              else 'composite_subtree' if primary(node) else 'primitive_operator_only')
        key=repr(_topology(node,inputs))
        records.setdefault(key,{'shape':key,'canonical':sp.srepr(node),'kind':kind,
                                'nontrivial':primary(node),'root':node==root,
                                'inputs':sorted(str(v) for v in relevant(node))})
    return {'materials':list(records.values()),'required_keys':sorted({repr(_topology(n,inputs)) for n in targets}),
            'full_topology':repr(_topology(root,inputs)),'reference_parameters':list(params),
            'original_ast_occurrences':len(sites),
            'comparison':'bounded canonical syntax and parameterized topology; unmatched equivalences unresolved'}


def choose_mse(rows,k):
    return [c['id'] for c in sorted(rows,key=lambda c:(c['selection_mse'],c['id']))[:k]]


def choose_random(rows,k,seed):
    ordered=sorted(rows,key=lambda c:c['id'])
    return [ordered[int(i)]['id'] for i in np.random.default_rng(seed).permutation(len(ordered))[:k]]


def choose_diverse(rows,k,pairs,field):
    if len(rows)<k:raise ValueError('Insufficient capacity')
    chosen=choose_mse(rows,1)
    distances={frozenset((p['left'],p['right'])):p['raw_check_mean_gap'][field]
               for p in pairs if 'raw_check_mean_gap' in p}
    while len(chosen)<k:
        available=[]
        for c in rows:
            if c['id'] in chosen:continue
            edges=[distances.get(frozenset((c['id'],j))) for j in chosen]
            if any(x is None for x in edges):continue
            available.append((min(edges),-c['selection_mse'],c['id']))
        if not available:raise ValueError('Competition evidence incomplete')
        best=sorted(available,key=lambda x:(-x[0],-x[1],x[2]))[0][2]
        chosen.append(best)
    return chosen


def native_portfolio(rows,fit,anchors,n_features,method,k):
    candidate_rows=[{'expression':r['expression'],'source':r['source'],
                     'origin':'llm' if r['source_group']=='LLM_primary' else 'deterministic',
                     'candidate_audit_id':r['id']} for r in rows]
    # Preserve the native closed-support policy and refuse incompatible pools.
    for c in candidate_rows:structural_terms(c['expression'],n_features)
    sizes=range(min(3,k),k+1) if method==PORTFOLIO_CAPACITY_METHOD else (k,)
    if sum(math.comb(len(candidate_rows),size) for size in sizes)>4096:
        raise ValueError('Native Portfolio enumeration upper bound exceeds frozen 4096-subset budget')
    roles=_required_roles(candidate_rows)
    portfolios,_=_candidate_portfolios(tuple(candidate_rows),k,k,method,roles,())
    if len(portfolios)>4096:raise ValueError('Native Portfolio exceeds frozen 4096-subset budget')
    chosen,audit=select_operational_capacity_bank(candidate_rows,fit,anchors,n_features=n_features,
       prior=NormalInverseGammaPrior(),exploration_identity='material-retention-audit-v1',
       coefficient_policy='discard-fitted-coefficients-refit-closed-basis',
       measurement_budget=k//2,maximum_candidates=k,source_stacking_method=DIVERSITY_METHOD,
       selection_method=method,source_safety_roles=())
    if len(chosen)!=k:raise ValueError('Native variable-cardinality result is not equal capacity')
    return [c['candidate_audit_id'] for c in chosen],audit


def coverage(reference,candidates,ids):
    by_id={c['id']:c for c in candidates}
    mats=[];unknown=0
    for i in ids:
        inventory=by_id[i].get('materials')
        if inventory is None:
            unknown+=1;continue
        mats.extend(inventory['materials'])
    have={m['shape'] for m in mats if m['nontrivial']}
    required=set(reference['required_keys'])
    found=len(required & have)
    fraction=found/len(required) if required else None
    return {'required_count':len(required),'covered_count':found,'material_fraction':fraction,
            'joint_key_materials':found==len(required) if required else None,
            'unknown_candidate_materials':unknown,
            'full_topology_hit':any(by_id[i].get('materials',{}).get('full_topology')==reference['full_topology']
                                    for i in ids),
            'point_or_operator_presence_is_not_coverage':True,
            'unmatched_reference_shapes':sorted(required-have),
            'coverage_semantics':'syntactic parameterized-subtree support, not proof of mathematical material absence',
            'unmatched_equivalent_rewrites':'unknown'}
