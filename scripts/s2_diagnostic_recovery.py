"""Carry forward an exact request prefix from a length-terminated matrix."""
from collections import deque
import hashlib
import json
from pathlib import Path

from hypothesis_mvp.discovery.proposal_runtime import ProviderInfrastructureError
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.run_regional_structural_matrix import hash_file
from scripts.run_s2_material_matrix import NoFormatRepairRuntime
from scripts.s2_diagnostic_matrix import ARMS, EXECUTION_SLOTS, FACTORIAL_ARMS
from scripts.structured_edit_protocol import empty_length_termination


POLICY = 'retain_empty_length_slot_at_original_cap_no_resampling_v1'


def read(path):
    return json.loads(path.read_bytes())


def _at_cap(outcomes, cap):
    return (bool(outcomes) and empty_length_termination(outcomes[-1])
            and outcomes[-1].get('provider_completion_tokens') == cap)


def make_replay(source, original):
    root = Path(source).resolve()
    original = Path(original).resolve()
    freeze = read(original)
    interrupted = freeze['schema'] == 's2-local-r1-r2-factorial-development-v1'
    failure = None if interrupted else read(root/'FAILURE.json')
    if (read(root/'FREEZE.json') != freeze or (not interrupted and (failure['phase'] != 'generation'
                or failure['error_type'] != 'ProviderInfrastructureError'
                or failure['protocol_complete'] is not False))
            or (interrupted and ((root/'FAILURE.json').exists()
                                or (root/'RESEARCH_SUPERVISOR_RECEIPT.json').exists()))
            or (root/'ALL_POOLS_FROZEN.json').exists() or (root/'RESULT.json').exists()):
        raise ValueError('requires the matching pre-reporting interrupted run')

    requests = []
    for index, block in enumerate(freeze['blocks']):
        base = FACTORIAL_ARMS if interrupted else ARMS
        arms = base if block['seed'] % 2 else base[::-1]
        if interrupted:
            shift = index//2 % len(arms)
            arms = arms[shift:] + arms[:shift]
        for arm in arms:
            for stage in ('propose', *(f'execute_{i}' for i in range(EXECUTION_SLOTS))):
                folder = root/f'block_{index:02d}'/arm/stage
                if (folder/'PROVIDER_REQUEST.json').exists():
                    requests.append(folder)
    ledger = sorted((root/'INPUT_BUDGET_LEDGER').glob('*.json'))
    if not requests or len(requests) != len(ledger):
        raise ValueError('request and input-ledger prefix differ')
    end_block = freeze['blocks'][int(requests[-1].relative_to(root).parts[0].split('_')[1])]
    if not interrupted and failure['coordinate'] != {k:end_block[k] for k in ('task','seed')}:
        raise ValueError('terminal request and matrix failure coordinate differ')

    entries, reserved, pending = [], 0, None
    provider = freeze['provider']
    for index, (folder, ledger_path) in enumerate(zip(requests, ledger)):
        request_path = folder/'PROVIDER_REQUEST.json'
        request = read(request_path)
        saved = read(ledger_path)
        content = json.dumps(request['payload'], ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
        size = len(content) + len(request['system'].encode())
        reserved += size * provider['attempts_per_request']
        if (saved['allowed'] is not True or saved['reserved_total_bytes'] != reserved
                or saved['maximum_attempts'] != provider['attempts_per_request']
                or saved['limit_bytes'] != provider['max_total_input_bytes']
                or saved['message_bytes'] != size or saved['prompt_hash'] != hashlib.sha256(content).hexdigest()):
            raise ValueError('saved wire request does not match its original input ledger')
        last = index == len(requests)-1
        if interrupted and last:
            if (folder/'RESPONSE.json').exists() or (folder/'FAILURE.json').exists():
                raise ValueError('Expected exactly one terminal request without a response')
            pending = {'path':str(request_path.relative_to(root)), 'sha256':hash_file(request_path)}
            continue
        terminal = folder/'FAILURE.json' if last else folder/'RESPONSE.json'
        record = read(terminal)
        if last and ((folder/'RESPONSE.json').exists() or record['stage'] != 'transport_or_provider'
                     or not _at_cap(record['transport']['provider_outcomes'], provider['max_tokens'])):
            raise ValueError('terminal request is not a recorded HTTP 200 empty length termination')
        entries.append({'request_identity':digest(request), 'prompt_hash':saved['prompt_hash'],
                        'evidence':str(terminal.relative_to(root)), 'evidence_sha256':hash_file(terminal),
                        'request_sha256':hash_file(request_path), 'ledger_sha256':hash_file(ledger_path),
                        'empty_length_termination':last})
    if reserved > provider['max_total_input_bytes'] or len(requests) > freeze['maximum_logical_calls']:
        raise ValueError('inherited prefix exceeds the registered budget')
    return {'policy':POLICY, 'source_root':str(root), 'original_freeze':str(original),
            'original_freeze_sha256':hash_file(original), 'failure_sha256':None if interrupted else hash_file(root/'FAILURE.json'),
            'inherited_input_reserved_bytes':reserved, 'requests':entries,
            'maximum_new_logical_calls':freeze['maximum_logical_calls']-len(entries),
            **({'pending_request':pending, 'additional_attempt_ceiling':provider['attempts_per_request']}
               if interrupted else {})}


def load_replay(record):
    root = Path(record['source_root'])
    if record != make_replay(root, record['original_freeze']):
        raise ValueError('frozen replay evidence changed')
    queue = deque((entry, read(root/entry['evidence'])) for entry in record['requests'])
    if record.get('pending_request'):
        queue.append(({'request_identity':digest(read(root/record['pending_request']['path']))}, None))
    return queue


class DiagnosticRuntime(NoFormatRepairRuntime):
    record_invalid_output = True
    replay = None

    def complete_json(self, *, system_message, payload):
        if self.replay:
            entry, record = self.replay[0]
            if entry['request_identity'] != digest({'system':system_message, 'payload':payload}):
                raise ValueError('actual request does not match the frozen replay prefix')
            self.replay.popleft()
            if record is None:
                return self.complete_json(system_message=system_message, payload=payload)
            self.call_count += 1
            saved = record['transport']
            audit = {'provider_outcomes':saved['provider_outcomes'], 'replayed_request':entry['evidence']}
            if 'invalid_output' in saved:
                audit['invalid_output'] = saved['invalid_output']
            if entry['empty_length_termination']:
                audit['invalid_output'] = {'reason':'empty_output_at_length_limit'}
                return None, audit
            return record['raw'], audit

        start = len(self.telemetry)
        try:
            return super().complete_json(system_message=system_message, payload=payload)
        except ProviderInfrastructureError:
            logs = self.telemetry
            if len(logs) == start or not _at_cap(logs[-1]['provider_outcomes'], self.settings.max_tokens):
                raise
            return None, {**logs[-1], 'invalid_output':{'reason':'empty_output_at_length_limit'}}
