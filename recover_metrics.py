#!/usr/bin/env python3
"""Recover analyze.py metrics from the supplied training stdout format.

Usage: python recover_metrics.py training.log -o recovered_metrics.pkl
Standard library only. Values retain printed precision, not original precision.
Unknown key=value fields are retained. No final result or missing update is invented.
Incomplete update rows unusable by analyze.py are retained in recovery.excluded_updates.
A pickle is still written if no plottable updates remain, with a clear warning.
"""
import argparse
import ast
import hashlib
import html
import math
import pickle
import re
import sys
from pathlib import Path

KEY = re.compile(r'\b([A-Za-z_]\w*)\s*=\s*')
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
ALIASES = {'forwards': 'forward_passes', 'forwards_total': 'forward_passes_total',
           'train_acc': 'train_accuracy', 'test_acc': 'test_accuracy',
           'train_pool_acc': 'train_pool_accuracy'}


def value(text):
    text = text.strip().rstrip(',')
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        try:
            return float(text)
        except ValueError:
            if text.startswith('[') and text.endswith(']'):
                return [value(x) for x in text[1:-1].split(',') if x.strip()]
            return text


def fields(line):
    matches = list(KEY.finditer(line))
    return {m[1]: value(line[m.end():matches[i+1].start() if i+1 < len(matches) else len(line)])
            for i, m in enumerate(matches)}


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def recover(text, source='<text>'):
    metrics = dict(updates=[], evals=[], train_pool_evals=[], final=None, config={})
    audit = dict(source=source, sha256=hashlib.sha256(text.encode()).hexdigest(),
                 notes=['Recovered values have only the precision printed in the log.'],
                 records=[], header_lines=[], flush_lines=[], unparsed_lines=[],
                 excluded_updates=[], filled_fields=[])
    metrics['recovery'] = audit
    config = metrics['config']
    current = None
    last_update = None
    updates = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = ANSI.sub('', html.unescape(raw)).strip()
        line = re.sub(r'\\([_*\[\]])', r'\1', line)
        if not line:
            continue
        kind = None
        if re.match(r'update\s*=', line): kind = 'updates'
        elif re.match(r'train[-_]pool\b', line, re.I): kind = 'train_pool_evals'
        elif re.match(r'eval\b', line, re.I): kind = 'evals'
        elif re.match(r'final\b', line, re.I): kind = 'final'
        if kind:
            row = fields(line)
            for old, new in ALIASES.items():
                if old in row: row.setdefault(new, row[old])
            if kind == 'train_pool_evals':
                for old, new in [('loss','train_pool_loss'), ('acc','train_pool_accuracy'),
                                 ('examples','train_pool_examples')]:
                    if old in row: row.setdefault(new, row[old])
            audit['records'].append(dict(line=number, kind=kind, text=raw))
            current = None
            if kind == 'updates':
                updates.append(row)
                current = row
                last_update = row.get('update')
            elif kind == 'final':
                if 'update' not in row and last_update is not None:
                    row['update'] = last_update
                    audit['notes'].append('Final update associated with preceding update record.')
                metrics['final'] = row
            else:
                metrics[kind].append(row)
            continue
        if current is not None and KEY.match(line):
            current.update(fields(line))
            audit['records'].append(dict(line=number, kind='update_detail', text=raw))
            continue
        current = None
        if line.startswith('flushed '):
            audit['flush_lines'].append(raw)
            match = re.match(r'flushed (\S+) and (\S+) to (.+)', line)
            if match:
                config.update(metrics_filename=match[1], checkpoint_filename=match[2], output_dir=match[3])
            continue
        if ':' in line and not updates and not re.match(r'config\b', line, re.I):
            audit['header_lines'].append(raw)
            label, rest = line.split(':', 1)
            key = re.sub(r'\W+', '_', label.lower()).strip('_')
            config[key] = value(rest)
            if label in ('model', 'dataset'):
                parts = rest.strip().split(' -> ', 1)
                config[label] = parts[0]
                if len(parts) == 2: config[label + '_resolved'] = parts[1]
            match = re.match(r'([0-9]+) examples', rest.strip())
            if match: config[key] = int(match[1])
            if label == 'forward budget':
                match = re.match(r'\s*(\d+)\s*\((\d+) updates\)', rest)
                if match: config.update(forward_budget=int(match[1]), planned_updates=int(match[2]))
            match = re.search(r'uniform random accuracy:\s*(\S+)\s+prevalence random accuracy:\s*(\S+)', line)
            if match:
                config.update(uniform_random_accuracy=float(match[1]), prevalence_random_accuracy=float(match[2]))
            continue
        if re.match(r'config\b', line, re.I):
            payload = line[len('config'):].lstrip(' :=')
            parsed = value(payload)
            config.update(parsed if isinstance(parsed, dict) else fields(payload))
            audit['header_lines'].append(raw)
            continue
        audit['unparsed_lines'].append(dict(line=number, text=raw))

    # Preserve original rows before adding the analysis compatibility defaults.
    audit['recovered_updates'] = [dict(row) for row in updates]
    for row in updates:
        missing = []
        if not finite(row.get('step_to_weight_l2')):
            if finite(row.get('step_l2')) and finite(row.get('weight_l2')) and row['weight_l2'] > 0:
                row['step_to_weight_l2'] = row['step_l2'] / row['weight_l2']
                audit['filled_fields'].append(dict(update=row.get('update'), field='step_to_weight_l2', method='step_l2 / weight_l2'))
            else: missing.append('step_to_weight_l2')
        if not isinstance(row.get('update'), int): missing.append('update')
        if not finite(row.get('forward_passes_total')): missing.append('forward_passes_total')
        if missing:
            audit['excluded_updates'].append(dict(record=row, missing=missing))
            continue
        for key in ('train_loss', 'train_accuracy'):
            if not finite(row.get(key)):
                row[key] = float('nan')
                audit['filled_fields'].append(dict(update=row['update'], field=key, method='NaN (unknown)'))
        for key in ('directional_derivatives', 'true_directional_derivatives'):
            if key == 'directional_derivatives' or key in row:
                vals = row.get(key, [])
                if not isinstance(vals, (list, tuple)):
                    audit['notes'].append(f"Update {row['update']}: malformed {key}; original kept in recovered_updates.")
                    vals = []
                row[key] = [x if finite(x) else float('nan') for x in vals]
        metrics['updates'].append(row)
    # Optional scalar columns must exist on every row once enabled.
    for key in ('weight_l2', 'step_l2', 'step_l2_before'):
        if any(key in r for r in metrics['updates']):
            for row in metrics['updates']:
                if not finite(row.get(key)): row[key] = float('nan')
    if any('true_directional_derivatives' in r for r in metrics['updates']):
        for row in metrics['updates']: row.setdefault('true_directional_derivatives', [])
    for row in metrics['evals']:
        row.setdefault('update', None)
        for key in ('test_loss', 'test_accuracy'): row.setdefault(key, float('nan'))
    for row in metrics['train_pool_evals']: row.setdefault('update', None)
    if metrics['final'] is not None:
        for key in ('train_accuracy', 'test_accuracy'): metrics['final'].setdefault(key, float('nan'))
    else:
        audit['notes'].append('No final record found; final is None. Last evaluation is not a final score.')
    problems = []
    if not metrics['updates']: problems.append('No updates with usable update, forward count and step ratio.')
    for key in ('directional_derivatives', 'true_directional_derivatives'):
        rows = metrics['updates']
        if key == 'directional_derivatives' or any(key in r for r in rows):
            width = max((len(r.get(key, [])) for r in rows), default=0)
            if not width or any(not any(len(r.get(key, [])) > i and finite(r[key][i]) for r in rows) for i in range(width)):
                problems.append(f'{key} lacks finite data for one or more histogram panels; analyze.py cannot plot these.')
    ids = [r.get('update') for r in updates]
    if len(set(ids)) != len(ids):
        problems.append('Repeated update IDs: records retained, but analyze.py forward lookup is ambiguous; split concatenated runs first.')
    audit['compatibility_issues'] = problems
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('log', type=Path)
    parser.add_argument('-o', '--output', type=Path)
    parser.add_argument('--force', action='store_true', help='Replace an existing output pickle.')
    args = parser.parse_args()
    output = args.output or args.log.with_name(args.log.stem + '_metrics.pkl')
    if output.resolve() == args.log.resolve(): parser.error('Output must differ from input.')
    try:
        metrics = recover(args.log.read_text(encoding='utf-8', errors='replace'), str(args.log))
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('wb' if args.force else 'xb') as handle:
            pickle.dump(metrics, handle, protocol=4)
    except (OSError, ValueError) as exc:
        parser.exit(2, f'error: {exc}\n')
    print(f"Wrote {output}: {len(metrics['updates'])} updates, {len(metrics['evals'])} evals, "
          f"{len(metrics['train_pool_evals'])} train-pool evals; final={'present' if metrics['final'] else 'absent'}.")
    audit = metrics['recovery']
    if audit['excluded_updates']:
        print(f"Warning: {len(audit['excluded_updates'])} incomplete updates retained in recovery.excluded_updates.", file=sys.stderr)
    for issue in audit['compatibility_issues']: print('Warning: ' + issue, file=sys.stderr)
    if audit['compatibility_issues']: return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
