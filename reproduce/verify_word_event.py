"""Audit archived Qwen outputs without loading model weights or modifying files."""
from pathlib import Path
from itertools import product
from statistics import mean
import hashlib
import json
import re
import subprocess
import sys
import tempfile

DATA = Path(__file__).resolve().parents[1] / 'logs' / '2026-12-24_word_event'


def read(name):
    return json.loads((DATA / (name + '.json')).read_text(encoding='utf-8'))


def verify_archive():
    for path in sorted(DATA.glob('*SHA256SUMS')):
        if path.name == 'MODEL_SHA256SUMS':
            continue  # External inputs only.
        for line in path.read_text().splitlines():
            digest, name = line.split('  ', 1)
            if path.name == 'PRERUN_SHA256SUMS' and name == 'decode_control.py':
                name = 'decode_control_uncached.py'
            assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for src in DATA.iterdir():
            if src.is_file() and src.suffix in {'.py', '.json'} and src.name not in {
                'summary.json', 'word_summary.json'
            }:
                (scratch / src.name).write_bytes(src.read_bytes())
        for script in ('test_word_bound', 'summarize', 'summarize_word'):
            subprocess.run([sys.executable, '-I', script + '.py'], cwd=scratch,
                           check=True, stdout=subprocess.PIPE)
        for name in ('summary.json', 'word_summary.json'):
            assert (scratch / name).read_bytes() == (DATA / name).read_bytes(), name


def classify(row):
    def found(key):
        return bool(re.search(r'\b' + re.escape(row[key]) + r'\b', row['decoded'], re.I))
    good, bad = found('correct'), found('wrong')
    label = ('both' if good else 'wrong-only') if bad else ('correct-only' if good else 'neither')
    assert label == row['label'], row
    return good and not bad


def key(row):
    return row['pair'], row['swap'], row['query']


def main():
    if not __debug__:
        raise RuntimeError('Assertions required: run without -O')
    verify_archive()
    panel = read('frozen')['panel']
    tasks = ('literal', 'conflict', 'implicit')
    cases = set(product(range(4), range(2), range(2)))
    expected = set(product(tasks, cases, range(2)))
    assert len(panel) == 96
    assert {(r['task'], key(r), r['order']) for r in panel} == expected
    forward = read('results')
    assert forward['complete'] and len(forward['results']) == 576
    assert {(r['task'], key(r), r['order'], r['gap'], r['block'])
            for r in forward['results']} == {(*k, g, b) for k in expected
                                             for g in (0, 32, 145) for b in (False, True)}
    assert all(v < (0.03 if k.endswith('logit') else 0.001)
               for k, v in forward['guard'].items())
    assert read('summary')['passed'] == [['literal', 0]]
    assert len(read('prior')) == 8
    events = read('word_event_results')
    assert len(events) == 40
    assert sum(r['task'] == 'prior' for r in events) == 8
    for e in events:
        for side in ('good', 'bad'):
            v = e[side]
            assert 0 <= v['lo'] <= v['hi'] <= 1
            assert abs(min(1, v['lo'] + v['remainder']) - v['hi']) < 1e-12
    conflict = {(key(r), r['gap']): r['good'] for r in events if r['task'] == 'conflict'}
    bounds = [(conflict[k, 145]['lo'] - conflict[k, 0]['hi'],
               conflict[k, 145]['hi'] - conflict[k, 0]['lo']) for k in cases]
    assert sum(a > 0 for a, b in bounds) == 15 and sum(b < 0 for a, b in bounds) == 1
    print('Paired probability shift:', mean(a for a, b in bounds), mean(b for a, b in bounds))

    decoded = read('decode_control')
    matched = read('matched_control_results')
    for report in (decoded, matched):
        assert report['guards'] and max(x['prob_max'] for x in report['guards']) < 0.001
    assert len(decoded['results']) == 144 and len(matched['results']) == 32
    reference = {}
    for gap, block in ((0, False), (145, False), (0, True)):
        counts = []
        for task in tasks:
            rows = [x for x in decoded['results'] if (x['gap'], x['block'], x['task']) ==
                    (gap, block, task)]
            assert len(rows) == 16 and {key(x) for x in rows} == cases
            assert all(x['order'] == 0 and len(x['ids']) <= 8 for x in rows)
            counts.append(sum(classify(x) for x in rows))
            if not block:
                assert all(x['ended'] for x in rows)
            if task == 'implicit' and not block and gap == 0:
                reference = {key(x): x for x in rows}
        print('Correct-only (literal, conflict, implicit):', gap, block, counts)
        assert counts == {(0, False): [15, 15, 3], (145, False): [16, 16, 5],
                          (0, True): [16, 6, 8]}[gap, block]
    # Post hoc diagnostic: distinguish the named person's country from the other one.
    country = {}
    for r in panel:
        if r['task'] == 'implicit' and r['order'] == 0:
            places = re.findall(r'capital city of ([A-Za-z]+)[.]', r['text'])
            assert len(places) == 2
            country[key(r)] = (places[r['query']], places[1-r['query']])
    wrong = {k: r['decoded'].strip() for k, r in reference.items() if not classify(r)}
    count = [sum(answer == country[k][j] for k, answer in wrong.items()) for j in (0, 1)]
    assert (len(wrong), count) == (13, [9, 3])
    print('Post hoc: failures, target country, other country:', len(wrong), *count)
    frozen = {(r['form'], key(r)): r for r in read('matched_frozen')}
    for form in ('direct', 'parenthetical'):
        control = [x for x in matched['results'] if x['form'] == form]
        assert len(control) == 16 and {key(x) for x in control} == cases
        for row in control:
            base = reference[key(row)]
            assert all(row[k] == base[k] for k in ('correct', 'wrong'))
            assert row['text'] == frozen[form, key(row)]['text']
            assert row['ended'] and classify(row)
        rescued = sum(not classify(reference[key(x)]) for x in control)
        first = sum(x['top1_correct'] for x in control)
        assert (rescued, first) == (13, 6)
        print(form, '16/16 correct-only, rescued', rescued, 'first-token top1', first)
    print('PASS archived scores, checksums and rational toy regression. No model inference.')


if __name__ == '__main__':
    main()
