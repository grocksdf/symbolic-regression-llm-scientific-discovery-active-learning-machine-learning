"""Describe archived cross-fitted probe evidence without asserting a mechanism."""


def summarize_probe_comparison(diagnostic):
    records = diagnostic['probe_evidence']
    universe = diagnostic.get('probe_language', {})
    eligible = [row for row in records if row['advisory_location_signal']]
    result = {
        'baseline':'existing_support_projection_without_added_probe',
        'absolute_adequacy':'unknown_without_independent_noise_scale',
        'reported_probe_count':len(records),
        'evaluated_probe_count':universe.get('evaluated_count'),
        'available_probe_count':universe.get('available_count'),
        'stable_gain_probes':[row['probe'] for row in eligible],
        'preferred_reported_probe':None,
        'unseparated_competitors':[],
    }
    if not eligible:
        result['status'] = 'no_reported_probe_with_stable_gain' if records else 'no_probe_evidence'
        return result
    lead = max(eligible,key=lambda row:row['out_of_fold_relative_gain'])
    # Fold gains for these probes share the same baseline within each fold.
    # Strict fold ordering is descriptive and does not certify separation.
    for other in records:
        if other['probe'] == lead['probe']:
            continue
        pair = zip(lead['fold_relative_gains'],other['fold_relative_gains'],strict=True)
        if not all(a is not None and b is not None and a>b for a,b in pair):
            result['unseparated_competitors'].append(other['probe'])
    if result['unseparated_competitors']:
        result['status'] = 'reported_competitors_not_separated_by_fold_order'
    else:
        result['status'] = 'descriptive_fold_lead_among_reported_probes'
        result['preferred_reported_probe'] = lead['probe']
    return result
