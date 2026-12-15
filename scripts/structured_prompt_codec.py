"""Lossless expression-DAG presentation; audit identities remain local."""
import ast
import copy
import json
from pathlib import Path
from hypothesis_mvp.discovery.region_site_attribution import digest

CODEC='shared-expression-dag-local-audit-v1'
INPUT_BYTE_LIMITS={'propose':49152,'execute':16384}
DEFAULT_RUN_INPUT_BYTES=64*1024*1024
FITTING_INTERFACE='fixed-inner-refitted-outer-edit-semantics-v1'
ROW_TABLE_INSTRUCTION = ('Objects with $columns and $rows encode a list of objects: pair each row value '
    'with its column name. Expand before interpreting. No values are omitted.')


def pack_row_tables(value):
    """Lossless repeated-key encoding, never rounding or selecting data rows."""
    if isinstance(value,dict):
        if '$columns' in value or '$rows' in value:
            raise ValueError('reserved row-table key collision')
        return {k:pack_row_tables(v) for k,v in value.items()}
    if isinstance(value,list):
        rows=[pack_row_tables(v) for v in value]
        if len(rows)>1 and all(isinstance(v,dict) and set(v)==set(rows[0]) for v in rows):
            columns=list(rows[0]);table={'$columns':columns,'$rows':[[v[k] for k in columns] for v in rows]}
            if len(json.dumps(table,separators=(',',':')))<len(json.dumps(rows,separators=(',',':'))):return table
        return rows
    return value


def unpack_row_tables(value):
    if isinstance(value,list):return [unpack_row_tables(v) for v in value]
    if isinstance(value,dict):
        if set(value)=={'$columns','$rows'}:
            keys=value['$columns']
            if len(set(keys))!=len(keys) or any(len(row)!=len(keys) for row in value['$rows']):
                raise ValueError('malformed row table')
            return [{k:unpack_row_tables(v) for k,v in zip(keys,row)} for row in value['$rows']]
        return {k:unpack_row_tables(v) for k,v in value.items()}
    return value


def fitting_contract():
    """Describe the existing inference contract; do not alter its semantics."""
    return {'schema':FITTING_INTERFACE,
        'outer_additive_amplitudes':'Top-level additive terms become basis columns. Outer numeric amplitudes and signs are refitted from training data; changing only these does not create a new support.',
        'inner_constants':'Constants inside nonlinear functions or composite terms remain fixed; no nonlinear parameter optimizer runs after execution.',
        'duplicates':'Repeated canonical additive basis terms, including potential cancellations, are rejected. Adding another copy is not a usable new basis column.',
        'edit_semantics':'For add/multiply output only the extra subtree. The program adds/multiplies it with the old site. Replace/new_skeleton outputs the replacement subtree.',
        'diagnostics':'Local scores describe prediction residual direction, not a proven utility or coefficient-gradient for any AST edit.',
        'authority':'Structural novelty alone gives no admission authority. Fitting, calibration, and independent admission remain mandatory.'}


class RunInputBudget:
    """Conservative input-byte reservation, including possible retry attempts."""
    def __init__(self,limit,output):
        if type(limit) is not int or limit<=0:raise ValueError('positive total input byte budget required')
        self.limit=limit;self.reserved=0;self.count=0;self.output=Path(output)
        self.output.mkdir(parents=True,exist_ok=False)

    def reserve(self,size,attempts,prompt_hash):
        amount=size*attempts
        allowed=self.reserved+amount<=self.limit
        self.count+=1
        if allowed:self.reserved+=amount
        with (self.output/f'{self.count:06d}.json').open('x',encoding='utf-8') as f:
            json.dump({'allowed':allowed,'message_bytes':size,'maximum_attempts':attempts,
                'reserved_total_bytes':self.reserved,'limit_bytes':self.limit,'prompt_hash':prompt_hash,
                'unused_retry_reservations_refunded':False},f)
        if not allowed:raise ValueError('registered total input byte budget exhausted before provider call')


def compact_context(context):
    value=copy.deepcopy(context)
    if 'fit_row_ids' in value:
        ids=value.pop('fit_row_ids')
        value['fit_rows_commitment']={'count':len(ids),'sha256':digest(ids)}
    return value


def compact_catalog(catalog):
    nodes={};seen={};aliases={}
    binary={ast.Add:'+',ast.Sub:'-',ast.Mult:'*',ast.Div:'/',ast.Pow:'**'}
    def visit(node):
        key=ast.dump(node,include_attributes=False)
        if key in seen:return seen[key]
        if isinstance(node,ast.Name):entry=['var',node.id]
        elif isinstance(node,ast.Constant):entry=['const',node.value]
        elif isinstance(node,ast.BinOp):entry=[binary[type(node.op)],visit(node.left),visit(node.right)]
        elif isinstance(node,ast.UnaryOp):entry=['neg' if isinstance(node.op,ast.USub) else 'pos',visit(node.operand)]
        elif isinstance(node,ast.Call):entry=['call',node.func.id,*[visit(a) for a in node.args]]
        else:raise ValueError('unsupported catalog AST')
        alias=f'n{len(nodes)}';nodes[alias]=entry;seen[key]=alias
        aliases[alias]=digest({'expression_ast':key})
        return alias
    parents=[{'parent_index':p['parent_index'],'root':visit(ast.parse(p['expression'],mode='eval').body)}
             for p in catalog['parents']]
    if set(aliases.values())!={m['material_id'] for m in catalog['materials']}:
        raise ValueError('compact catalog lost material support')
    value={'schema':CODEC,'identity':catalog['identity'],'n_features':catalog['n_features'],
        'cycle':catalog['cycle'],'parents':parents,'nodes':nodes,'operations':catalog['operations'],
        'encoding':'nodes define shared subtrees. var/const are leaves; unary neg/pos and call have one expression child; binary has left/right. Every node ID is a selectable material.',
        'path_rule':'site_path starts at the chosen parent root: binary left/right=0/1; unary or call argument=0. Expand references to locate every occurrence, including repeated ones.'}
    return value,aliases


def edit_addresses(catalog):
    """Assign occurrence IDs, including distinct IDs for repeated subtrees."""
    parents, lookup = [], {}
    for parent in catalog['parents']:
        index = parent['parent_index']
        identity = digest([catalog['identity'], index, parent['expression']])[:20]
        sites = []
        for site in parent['sites']:
            node_id = f's{len(lookup)}'
            lookup[node_id] = (identity, index, site['path'])
            sites.append([node_id, site['path']])
        parents.append({'parent_identity':identity,'sites':sites})
    if len({p['parent_identity'] for p in parents}) != len(parents):
        raise ValueError('Parent identity collision')
    return parents, lookup


def encode(payload):
    wire=copy.deepcopy(payload);aliases={}
    if wire.get('stage') in ('propose','execute'):wire['fitting_contract']=fitting_contract()
    if 'context' in wire:wire['context']=compact_context(wire['context'])
    if wire.get('stage')=='propose':
        catalog = wire['catalog']
        wire['catalog'],aliases=compact_catalog(catalog)
        if wire.get('use_node_identity'):
            addresses,_ = edit_addresses(catalog)
            for parent, address in zip(wire['catalog']['parents'],addresses,strict=True):
                parent.update(parent_identity=address['parent_identity'], sites=[
                    node_id + ':' + ''.join(map(str,path)) for node_id,path in address['sites']])
            wire['catalog']['site_encoding'] = 'node_id:path digits; an empty path is the root'
    elif wire.get('stage')=='execute':
        parent=wire['parent'];path=list(wire['plan']['site_path'])
        site=next(s for s in parent['sites'] if s['path']==path)
        wire['parent']={'parent_index':parent['parent_index'],'expression':parent['expression'],
                        'selected_site':copy.deepcopy(site)}
        # Pure size criterion leaves small historical prompts byte-identical.
        # Fixed headroom covers either arm's system text; no outcome/arm gate.
        measure={k:v for k,v in wire.items() if k!='execution_material_policy'}
        if message_bytes('',measure)>INPUT_BYTE_LIMITS['execute']-2048:
            packed=pack_row_tables(wire)
            packed['row_table_encoding']=ROW_TABLE_INSTRUCTION
            if message_bytes('',packed)<message_bytes('',wire):wire=packed
    return wire,aliases


def message_bytes(system,payload):
    return len(system.encode('utf-8'))+len(json.dumps(payload,ensure_ascii=False,sort_keys=True,
                                                      separators=(',',':'),allow_nan=False).encode('utf-8'))


def budget(system,payload):
    size=message_bytes(system,payload)
    stage=payload.get('stage')
    limit=INPUT_BYTE_LIMITS.get('execute' if stage=='direct_formula' else stage,49152)
    return {'codec':CODEC,'message_content_utf8_bytes':size,'maximum_message_content_utf8_bytes':limit,
            'within_limit':size<=limit,'estimated_input_tokens_at_3_bytes_per_token':(size+2)//3,
            'estimate_is_provider_token_count':False}


def decode_plan(row,aliases):
    value=copy.deepcopy(row)
    if isinstance(value,dict) and isinstance(value.get('materials'),list):
        value['materials']=[aliases.get(m,m) if isinstance(m,str) else m for m in value['materials']]
    return value
