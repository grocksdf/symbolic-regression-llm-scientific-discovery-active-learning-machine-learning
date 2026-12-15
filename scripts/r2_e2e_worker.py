"""Local-only Meta E2E subprocess bridge. Load only trusted, hash-pinned weights.
Does not import or call any language-model API. Uses upstream ranked trees,
not regressor.predict() (known upstream keyword mismatch).
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import random
import re
import sys
from pathlib import Path
import numpy as np


def export_tree(tree, n_features, feature_map=None):
    # Meta NodeList wraps one scalar equation as .nodes.
    if hasattr(tree,'nodes'):
        if len(tree.nodes)!=1:raise ValueError('multi-output tree unsupported')
        tree=tree.nodes[0]
    count=0
    def go(node):
        nonlocal count
        count+=1
        if count>128:raise ValueError('tree export budget')
        v=str(node.value);children=list(node.children)
        if not children:
            if re.fullmatch(r'x_\d+',v):
                j=int(v[2:]);
                if feature_map is not None:
                    if j>=len(feature_map):raise ValueError('unmapped upstream feature')
                    j=int(feature_map[j])
                if not 0<=j<n_features:raise ValueError('unmapped upstream feature')
                return f'x{j}'
            constants={'pi':math.pi,'e':math.e,'euler_gamma':float(np.euler_gamma)}
            k=constants[v] if v in constants else float(v)
            if not math.isfinite(k):raise ValueError('nonfinite tree constant')
            return repr(k)
        c=[go(x) for x in children]
        if v in {'add','sub','mul','div','pow'} and len(c)==2:
            op={'add':'+','sub':'-','mul':'*','div':'/','pow':'**'}[v];return f'({c[0]}){op}({c[1]})'
        if len(c)!=1:raise ValueError(f'unsupported operator/arity {v}')
        if v in {'pow2','pow3'}:return f'({c[0]})**{v[-1]}'
        if v=='inv':return f'1/({c[0]})'
        if v=='neg':return f'-({c[0]})'
        if v=='tan':
            # Equivalent real expression on the same regular domain. The
            # existing compiler and prediction-consistency gate remain active.
            if 2*len(c[0])+11 > 4096:
                raise ValueError('lowered tree export text budget')
            return f'sin({c[0]})/cos({c[0]})'
        if v in {'sqrt','log'} and bool(getattr(node.params,'use_abs',False)):
            # Preserve actual upstream use_abs semantics, not an implicit domain repair.
            return f'{v}(abs({c[0]}))'
        if v in {'sin','cos','tanh','sqrt','log','exp','abs'}:return f'{v}({c[0]})'
        raise ValueError(f'unsupported upstream operator {v}')
    return go(tree)


def export_ranked(regressor,X,cap):
    from hypothesis_mvp.discovery.r2_structural_analysis import evaluate
    trees=regressor.retrieve_tree(all_trees=True,with_infos=True)
    if trees is None:return [],0
    if isinstance(trees,dict):trees=[] if trees.get('predicted_tree') is None else [trees]
    rows=[]
    for j,record in enumerate(trees[:cap]):
        row={'upstream_rank':j+1,'family':'e2e','refinement_type':record.get('refinement_type')}
        try:
            tree=record['predicted_tree']
            feature_map=list(map(int,regressor.top_k_features[0]))
            if len(set(feature_map))!=len(feature_map) or any(not 0<=j<X.shape[1] for j in feature_map):raise ValueError('invalid upstream feature map')
            row['raw_tree']=tree.infix();row['feature_map']=feature_map
            scalar = tree.nodes[0] if hasattr(tree,'nodes') and len(tree.nodes)==1 else tree
            params = getattr(scalar,'params',None)
            row['export_semantics'] = {
                'policy':'bounded-original-tree-tan-lowering-v2',
                'use_abs':bool(getattr(params,'use_abs',False)),
                'max_original_nodes':128,
            }
            if callable(getattr(scalar,'prefix',None)):
                row['raw_prefix'] = scalar.prefix()
            # Simultaneous feature mapping directly from original tree. Avoid
            # cascading sequential x_0 -> x_2 -> x_1 rename collisions.
            expr=export_tree(tree,X.shape[1],feature_map);p=evaluate(expr,X)
            ref=np.asarray(regressor.model.env.simplifier.tree_to_numexpr_fn(tree)(X[:,feature_map].copy()),float)
            if ref.shape==(len(X),1):ref=ref[:,0]
            if ref.shape!=(len(X),) or not np.isfinite(ref).all() or not np.allclose(ref,p,rtol=1e-7,atol=1e-9):
                raise ValueError('upstream/export prediction mismatch')
            row.update(expression=expr,max_abs_export_difference=float(np.max(np.abs(ref-p))))
        except Exception as exc:
            row.update(error=f'{type(exc).__name__}: {exc}')
        rows.append(row)
    return rows,len(trees)


def file_hash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--weights',required=True);p.add_argument('--sha256',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--seed',type=int,required=True);p.add_argument('--cap',type=int,required=True);p.add_argument('--refine',type=int,default=10);p.add_argument('--trusted-checkpoint',action='store_true');args=p.parse_args()
    if not args.trusted_checkpoint:raise ValueError('explicit trusted checkpoint confirmation required; torch pickle can execute code')
    if file_hash(args.weights)!=args.sha256:raise ValueError('weight SHA256 mismatch')
    import torch
    from symbolicregression.model import SymbolicTransformerRegressor
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if args.device=='cuda':torch.cuda.manual_seed_all(args.seed)
    # Compatibility for POSIX path objects stored in trusted Linux checkpoints.
    from types import SimpleNamespace
    from scripts.e2e_analysis_adapter import _CheckpointUnpickler
    torch.set_num_threads(1)
    checkpoint_pickle = SimpleNamespace(__name__=pickle.__name__, Unpickler=_CheckpointUnpickler)
    model=torch.load(args.weights,map_location=args.device,weights_only=False,pickle_module=checkpoint_pickle)
    model=model.to(args.device) if hasattr(model,'to') else (model.cpu() if args.device=='cpu' else model.cuda())
    if hasattr(model,'eval'):model.eval()
    reg=SymbolicTransformerRegressor(model=model,max_input_points=200,n_trees_to_refine=args.refine,rescale=True)
    with np.load(args.input,allow_pickle=False) as data:X=np.asarray(data['X'],float);y=np.asarray(data['y'],float)
    reg.fit(X.copy(),y.copy())
    rows,count=export_ranked(reg,X,args.cap)
    out={'proposals':rows,'trace':{'backend':'meta_e2e','checkpoint_sha256':args.sha256,'device':args.device,'seed':args.seed,'upstream_tree_count':count,'export_attempt_count':len(rows),'retained_features':np.asarray(reg.top_k_features[0]).tolist(),'torch_version':str(torch.__version__)}}
    with open(args.output,'x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,indent=2)

if __name__=='__main__':main()
