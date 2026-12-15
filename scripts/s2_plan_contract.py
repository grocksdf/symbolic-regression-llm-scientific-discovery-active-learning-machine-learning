"""Verify a proposer's expression echo against the frozen S2 material catalogue.

An echo commits to the syntax of a selected subtree. Rationale text is kept
in the original proposal. Neither text nor an echo is a formula-quality score.
"""
from __future__ import annotations

import ast
from copy import deepcopy

from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.hypotheses.expression_limits import AST_NODE_BUDGET
from scripts.structured_prompt_codec import compact_catalog

SCHEMA = 's2-plan-consistency-v1'
PROPOSAL_INSTRUCTION = (
    ' This version extends the exact plan schema with one required field, '
    'material_expressions (a JSON array of strings). For each selected '
    'n-ID in materials, in the same order, write the fully expanded catalog expression '
    'using x0,x1,... and Python operators (** for powers). Preserve its syntax, '
    'variable indices and constants. For no materials return []. These are existing '
    'subtrees only. Rationale is retained locally. Only verified selections are executed.'
)


def expression_identity(expression):
    """Hash a bounded, parsed expression without evaluating it."""
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 4096:
        raise ValueError('bounded nonempty material expression required')
    node = ast.parse(expression.strip(), mode='eval').body
    if sum(1 for _ in ast.walk(node)) > AST_NODE_BUDGET:
        raise ValueError('material expression exceeds AST budget')
    return digest({'expression_ast': ast.dump(node, include_attributes=False)})


def audit_material_claims(plan, catalog, raw_materials, material_expressions, aliases):
    """Check ordered wire aliases and proposer-supplied echoes, never infer an echo."""
    from scripts.structured_edit_protocol import validate_plan

    validate_plan(plan, catalog)
    if aliases != compact_catalog(catalog)[1]:
        raise ValueError('material alias map differs from frozen catalog')
    by_id = {row['material_id']: row['expression'] for row in catalog['materials']}
    facts = [by_id[mid] for mid in plan.materials]
    if any(expression_identity(value) != mid for value, mid in zip(facts, plan.materials)):
        raise ValueError('material expression differs from its catalog identity')
    if (not isinstance(raw_materials, list)
            or any(not isinstance(alias, str) or alias not in aliases for alias in raw_materials)
            or tuple(aliases[alias] for alias in raw_materials) != plan.materials):
        status, reason = 'invalid', 'alias_order_or_identity'
    elif material_expressions is None:
        status, reason = 'missing', 'no_proposer_expression_commitment'
    elif not isinstance(material_expressions, list) or len(material_expressions) != len(facts):
        status, reason = 'invalid', 'one_ordered_expression_per_material_required'
    else:
        try:
            committed_ids = tuple(expression_identity(expr) for expr in material_expressions)
        except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
            status, reason = 'invalid', 'unparseable_or_oversize_expression'
        else:
            status, reason = (('verified', 'identical_ordered_subtrees')
                              if committed_ids == plan.materials else ('mismatch', 'different_subtree'))
    record = {
        'schema': SCHEMA, 'plan_id': plan.identity, 'catalog_identity': catalog['identity'],
        'wire_materials': deepcopy(raw_materials), 'material_expressions': deepcopy(material_expressions),
        'resolved_expressions': facts, 'rationale_status': 'manual_review',
        'status': status, 'reason': reason,
    }
    return {**record, 'identity': digest(record)}


def verify_record(record, plan, catalog):
    """Recheck at the execution boundary, including rejection records."""
    if not isinstance(record, dict) or record.get('schema') != SCHEMA:
        raise ValueError('frozen material contract required')
    expected = audit_material_claims(plan, catalog, record.get('wire_materials'),
                                     record.get('material_expressions'), compact_catalog(catalog)[1])
    if expected != record:
        raise ValueError('frozen material contract differs from plan or catalog')
