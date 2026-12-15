"""Lossless, bounded reconstruction of archived upstream infix trees."""
import ast
import re
from types import SimpleNamespace
import numpy as np

MAX_ARCHIVE_CHARS=16384
BINARY={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'div',ast.Pow:'pow'}
TOKENS={'add':'+','sub':'-','mul':'*','div':'/','pow':'**'}
FUNCTIONS={'abs','sqrt','log','exp','sin','cos','tanh','tan','arcsin','arccos','arctan','inv','neg','pow2','pow3'}


def archived_tree(text, *, use_abs=None):
    if not isinstance(text,str) or not 0<len(text)<=MAX_ARCHIVE_CHARS:
        raise ValueError('Archive tree text exceeds budget or is missing')
    converted=re.sub(r'\b(add|sub|mul|div|pow)\b',lambda m:TOKENS[m[0]],text)
    root=ast.parse(converted,mode='eval').body
    if len(list(ast.walk(root)))>1024:
        raise ValueError('Archive parsing budget exceeded')
    def node(value,*children):
        return SimpleNamespace(value=value,children=list(children),params=SimpleNamespace(use_abs=bool(use_abs)))
    def parse(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float):
            return node(str(n.value))
        if isinstance(n,ast.Name) and (re.fullmatch(r'x_\d+',n.id) or n.id in {'pi','e','euler_gamma'}):
            return node(n.id)
        if isinstance(n,ast.UnaryOp) and type(n.op) in (ast.USub,ast.UAdd):
            if isinstance(n.operand,ast.Constant) and type(n.operand.value) in (int,float):
                return node(str(-n.operand.value if isinstance(n.op,ast.USub) else n.operand.value))
            return node('neg',parse(n.operand)) if isinstance(n.op,ast.USub) else parse(n.operand)
        if isinstance(n,ast.BinOp) and type(n.op) in BINARY:
            return node(BINARY[type(n.op)],parse(n.left),parse(n.right))
        if (isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in FUNCTIONS
                and len(n.args)==1 and not n.keywords):
            if n.func.id in {'sqrt','log'} and use_abs is None:
                raise ValueError('Archived log/sqrt use_abs semantics not bound')
            return node(n.func.id,parse(n.args[0]))
        raise ValueError('Unsupported or unsafe archived tree syntax')
    return parse(root)


def native_prediction(tree, inputs, feature_map):
    """Evaluate the parsed native operators directly, before tan lowering."""
    binary={'add':np.add,'sub':np.subtract,'mul':np.multiply,'div':np.divide,'pow':np.power}
    unary={'abs':np.abs,'sin':np.sin,'cos':np.cos,'tan':np.tan,'tanh':np.tanh,
           'exp':np.exp,'log':np.log,'sqrt':np.sqrt,'arcsin':np.arcsin,
           'arccos':np.arccos,'arctan':np.arctan,'neg':np.negative}
    count=0
    def visit(node):
        nonlocal count
        count+=1
        if count>128:
            raise ValueError('Native tree prediction budget')
        token=str(node.value)
        if not node.children:
            if re.fullmatch(r'x_\d+',token):
                return inputs[:,feature_map[int(token[2:])]]
            if token in {'pi','e','euler_gamma'}:
                return getattr(np,token)
            return float(token)
        values=[visit(child) for child in node.children]
        if token in binary and len(values)==2:
            return binary[token](*values)
        if token in {'pow2','pow3'} and len(values)==1:
            return values[0]**int(token[-1])
        if token=='inv' and len(values)==1:
            return 1./values[0]
        if token in unary and len(values)==1:
            if token in {'sqrt','log'} and node.params.use_abs:
                return unary[token](np.abs(values[0]))
            return unary[token](values[0])
        raise ValueError('Unknown native tree operation')
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        return np.broadcast_to(visit(tree),(len(inputs),))
