"""Representation-only check. This code is independent of the IsalSR implementation."""
import json
from pathlib import Path
import time

def ordered_dag_key(nodes,root):
    """Canonical labeling for a rooted, reachable DAG with ordered child edges."""
    numbering={}
    rows=[]
    active=set()
    def visit(node):
        if node in active:
            raise ValueError('cycle')
        if node not in numbering:
            label,children=nodes[node]
            active.add(node)
            args=tuple(visit(x) for x in children)
            active.remove(node)
            numbering[node]=len(rows)
            rows.append((label,args))
        return numbering[node]
    visit(root)
    if len(rows)!=len(nodes):
        raise ValueError('unreachable node')
    return tuple(rows)

def main():
    one={0:('x0',()),1:('sin',(0,)),2:('mul',(1,1))}
    two={7:('mul',(9,9)),9:('sin',(4,)),4:('x0',())}
    independent={0:('x0',()),1:('sin',(0,)),2:('sin',(0,)),3:('mul',(1,2))}
    assert ordered_dag_key(one,2)==ordered_dag_key(two,7)
    assert ordered_dag_key(one,2)!=ordered_dag_key(independent,3)
    assert ordered_dag_key({1:('x0',()),2:('x1',()),3:('div',(1,2))},3)!=ordered_dag_key(
        {1:('x0',()),2:('x1',()),3:('div',(2,1))},3)
    tic=time.perf_counter()
    for _ in range(1500):
        ordered_dag_key(one,2)
    output=dict(pass_checks=3,iterations=1500,seconds=time.perf_counter()-tic,
                workload='3-node rooted ordered DAG, Python fixture',official_isalsr='NOT_RUN')
    with Path(__file__).with_name('DAG_FIXTURE_RESULTS.json').open('x',encoding='utf-8') as f:
        json.dump(output,f,indent=2)
    print(output)
if __name__=='__main__':main()
