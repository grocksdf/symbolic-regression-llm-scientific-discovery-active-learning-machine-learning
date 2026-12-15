"""Conservative syntax-level target binding; no predictive/admission authority.

Bindings must be frozen before execution. An exact monomial witness is only a
syntactic trace: co-occurrence, rationale wording and correlation are not a
proof of target repair. Non-polynomial rewrites can remain unverifiable.
"""
import ast
import re
from dataclasses import asdict,dataclass
from hypothesis_mvp.discovery.region_site_attribution import digest

CONTRACT='diagnostic-edit-target-binding-v1'

@dataclass(frozen=True)
class TargetBinding:
    plan_id:str
    diagnostic_identity:str
    probe:str
    @property
    def identity(self):return digest(asdict(self))

def bind_target(plan,diagnostic,probe):
    if diagnostic.get('identity')!=digest({k:v for k,v in diagnostic.items() if k!='identity'}):
        raise ValueError('diagnostic identity mismatch')
    if plan.bank_identity!=diagnostic['bank_identity']:
        raise ValueError('crossed diagnostic Bank')
    eligible={p['probe'] for p in diagnostic['probe_evidence'] if p['advisory_location_signal']}
    if probe not in eligible:raise ValueError('target must be an existing advisory positive probe')
    if not re.fullmatch(r'x\d+(?:\^2|\*x\d+)?',probe):raise ValueError('unsupported probe language')
    return TargetBinding(plan.identity,diagnostic['identity'],probe)

def _monomial(node):
    if isinstance(node,ast.Name) and re.fullmatch(r'x\d+',node.id):return {node.id:1}
    if isinstance(node,ast.Constant) and type(node.value) in (int,float):
        return {} if node.value!=0 else None
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):return _monomial(node.operand)
    if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Mult):
        a,b=_monomial(node.left),_monomial(node.right)
        if a is None or b is None:return None
        return {k:a.get(k,0)+b.get(k,0) for k in a.keys()|b.keys()}
    if (isinstance(node,ast.BinOp) and isinstance(node.op,ast.Pow)
            and isinstance(node.right,ast.Constant) and type(node.right.value) is int
            and 1<=node.right.value<=4):
        a=_monomial(node.left)
        return None if a is None else {k:v*node.right.value for k,v in a.items()}
    return None

def _witness(expression,target):
    tree=ast.parse(expression,mode='eval')
    return any(_monomial(n)==target for n in ast.walk(tree))

def audit_alignment(binding,plan,diagnostic,candidate):
    if not isinstance(binding,TargetBinding) or binding!=bind_target(plan,diagnostic,binding.probe):
        raise ValueError('stale or crossed frozen target binding')
    target=_monomial(ast.parse(binding.probe.replace('^','**'),mode='eval').body)
    if candidate is None:
        status='no_materialized_candidate';before=after=False
    else:
        if candidate.get('plan_id')!=plan.identity:raise ValueError('candidate/plan identity mismatch')
        before=_witness(candidate['parent_expression'],target)
        after=_witness(candidate['expression'],target)
        status='introduced_exact_monomial_witness' if after and not before else (
            'witness_already_present' if after else 'no_exact_witness_unresolved')
    return {'schema':CONTRACT,'binding':asdict(binding),'binding_identity':binding.identity,
        'candidate_identity':digest(candidate) if candidate is not None else None,
        'status':status,'parent_witness':before,'candidate_witness':after,
        'predictive_repair_proven':False,'admission_authority':False,
        'limitations':'Syntactic witness only; cancellation and semantic equivalence are not proved. Missing witness is unresolved, not rejection.'}
