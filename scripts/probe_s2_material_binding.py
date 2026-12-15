"""Proposal-only checks on synthetic catalogs. Run from the benchmark root."""
import argparse
from collections import Counter
from pathlib import Path

from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
from hypothesis_mvp.discovery.proposal_runtime import ProviderRoute, ProviderSettings
from scripts import s2_plan_contract, structured_edit_protocol as edits
from scripts.provider_transport_preflight import _key
from scripts.run_regional_structural_matrix import write
from scripts.run_s2_material_matrix import NoFormatRepairRuntime


def probe(root, runtime, *, site_probe=False, require_site_expression=False):
    if require_site_expression and not site_probe:
        raise ValueError('site expression check requires the crossed site probe')
    bindings = [(order, target) for order in (('x0', 'x1'), ('x1', 'x0'))
                for target in ('x0', 'x1')]
    cases = [(order, target, path) for order, target in bindings
             for path in ([], [1 - order.index(target)])] if site_probe else [
                 (order, target, []) for order, target in bindings]
    root.mkdir(parents=True, exist_ok=False)
    design = {'cases': cases if site_probe else bindings, 'plans_per_case': 1,
              'provider_attempts_per_case': 1, 'execution_calls': 0}
    if require_site_expression:
        design['require_site_expression'] = True
    write(root / 'DESIGN.json', design)
    results = []
    for index, (order, target, target_path) in enumerate(cases):
        expression = ' + '.join(f'{name}**2' for name in order)
        catalog = edits.build_catalog([{'expression': expression}], 2, f'fixture-{index}', 0)
        context = {'task': f'Choose exactly the existing subtree {target}**2 as the sole material. '
                           f'Use parent_index 0, {"root " if not target_path else ""}'
                           f'site_path {target_path}, and operation replace.'}
        folder = root / f'case_{index}'
        try:
            plans, audit = edits.propose(runtime, catalog, context, folder, count=1,
                                         plan_contract=s2_plan_contract.SCHEMA,
                                         require_site_expression=require_site_expression)
        except Exception as error:
            row = {'case': index, 'binding': 'request_error', 'error_type': type(error).__name__}
        else:
            row = {'case': index, 'binding': 'invalid_plan'}
            if require_site_expression and not plans:
                row['plan_rejections'] = audit['rejections']
            if plans:
                plan = plans[0]
                record = audit['material_contracts'][plan.identity]
                row.update(binding=record['status'], target_selected=record['resolved_expressions'] ==
                           [f'{target} ** 2'], edit_matches=plan.operation == 'replace' and
                           list(plan.site_path) == target_path)
                if site_probe:
                    material_path = [order.index(target)]
                    row.update(requested_site=target_path, selected_site=list(plan.site_path),
                               requested_material_site=material_path, operation=plan.operation,
                               selected_material_site_as_edit=row['binding'] == 'verified'
                               and row['target_selected'] and list(plan.site_path) == material_path)
        write(root / f'CASE_{index}.json', row)
        results.append(row)
    summary = {'binding_counts': dict(Counter(row['binding'] for row in results)),
               'correct_requested_bindings': sum(row['binding'] == 'verified' and row['target_selected']
                                                 and row['edit_matches'] for row in results),
               'total': len(cases), 'cases': results}
    if site_probe:
        summary['material_site_confusions'] = sum(row.get('selected_material_site_as_edit', False)
                                                  for row in results)
        summary['by_requested_site'] = {}
        for label, is_subtree in [('root', False), ('other_subtree', True)]:
            subset = [row for row, (_, _, path) in zip(results, cases) if bool(path) == is_subtree]
            summary['by_requested_site'][label] = {
                'total': len(subset),
                'full_matches': sum(row.get('binding') == 'verified' and row.get('target_selected', False)
                                    and row.get('edit_matches', False) for row in subset),
                'material_site_confusions': sum(row.get('selected_material_site_as_edit', False)
                                                for row in subset),
            }
    if require_site_expression:
        summary['site_expression_rejections'] = dict(Counter(
            rejection['reason'] for row in results for rejection in row.get('plan_rejections', [])
            if rejection['reason'] in ('missing required site_expression',
                                       'echoed site expression disagrees with frozen catalog')))
    write(root / 'SUMMARY.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider-env', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--site-probe', action='store_true', help='test root and other-subtree edit destinations')
    parser.add_argument('--require-site-expression', action='store_true',
                        help='require and check the original destination expression')
    args = parser.parse_args()
    if args.require_site_expression and not args.site_probe:
        parser.error('--require-site-expression requires --site-probe')
    route = ProviderRoute(base_url='https://open.bigmodel.cn/api/paas/v4',
                          model='glm-5.3-flash', api_key=_key(args.provider_env))
    runtime = NoFormatRepairRuntime(
        EquationRuntime(2, refit_policy='pcpi-expanded-fixed-inner-v1'),
        settings=ProviderSettings(routes=(route,), attempts=1, retry_empty_content=False,
                                  max_tokens=2048, reasoning_effort='low'),
        n_features=2, candidates_per_island=4)
    print(probe(args.output_root, runtime, site_probe=args.site_probe,
                require_site_expression=args.require_site_expression))


if __name__ == '__main__':
    main()
