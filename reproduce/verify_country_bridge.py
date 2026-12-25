"""Offline audit of the supplied-country experiment. No model or network needed."""
from pathlib import Path
from itertools import product
from collections import Counter
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile

D = Path(__file__).resolve().parents[1] / 'logs/2026-12-25_country_bridge_midpoint'


def read(name):
    return json.loads((D / (name + '.json')).read_text(encoding='utf-8'))


def key(r):
    return r['pair'], r['swap'], r['query']


def hit(r, name):
    return bool(re.search(r'\b' + re.escape(r[name]) + r'\b', r['decoded'], re.I))


def audit():
    if not __debug__:
        raise RuntimeError('Run without -O')
    for manifest in D.glob('*SHA256SUMS'):
        for line in manifest.read_text().splitlines():
            h, path = line.split('  ', 1)
            assert hashlib.sha256((D / path).read_bytes()).hexdigest() == h, path
    with tempfile.TemporaryDirectory() as tmp:
        for src in D.iterdir():
            if src.is_file() and src.suffix in {'.py', '.json'} and 'summary' not in src.name:
                shutil.copy(src, tmp)
        for script, result in [('bridge', 'summary'), ('order', 'order_summary'),
                               ('midpoint', 'midpoint_summary')]:
            subprocess.run([sys.executable, '-I', 'summarize_' + script + '.py'],
                           cwd=tmp, check=True, stdout=subprocess.PIPE)
            f = result + '.json'
            assert (Path(tmp) / f).read_bytes() == (D / f).read_bytes(), f

    cases = set(product(range(4), range(2), range(2)))
    frozen = {(x['condition'], key(x)): x for x in read('frozen_bridge') + read('order_frozen')}
    raw = read('bridge_results') + read('order_results')
    rows = {(x['condition'], key(x)): x for x in raw}
    assert len(rows) == len(raw) == 216 and rows.keys() == frozen.keys()
    counts = Counter()
    for (task, k), r in rows.items():
        f = frozen[task, k]
        assert r['ended'] and len(r['generated']) <= 8 and r['n_tokens'] == len(f['ids'])
        assert all(r.get(s, '') == f.get(s, '') for s in
                   ('correct', 'wrong', 'text', 'prefill', 'country_correct', 'country_alt',
                    'city_correct', 'city_alt'))
        for field in ('country_correct', 'country_alt', 'city_correct', 'city_alt',
                      'target_correct', 'target_alt'):
            source = {'target_correct': 'correct', 'target_alt': 'wrong'}.get(field, field)
            assert hit(r, source) == r['hits'][field]
        counts[task] += hit(r, 'correct') and not hit(r, 'wrong')
    assert [counts[x] for x in ('base','country','order1_base','order1_country',
            'user_correct','user_neutral','assistant_correct','assistant_neutral',
            'assistant_format','assistant_feng')] == [3,9,0,11,13,4,16,5,3,3]
    assert all(counts[t] == 8 for t in ('prior','prior_format','prior_assistant'))
    old = read('2026-12-24_word_event/decode_control')['results']
    baseline = {key(x): x['ids'] for x in old if x['task']=='implicit' and
                not x['order'] and not x['block'] and not x['gap']}
    first = 0
    for k in cases:
        assert rows['base', k]['generated'] == baseline[k]
        for order, prefix in enumerate(('', 'order1_')):
            r = rows[prefix+'country', k]
            first += hit(r, 'correct' if k[2] == order else 'wrong')
            if k[2] == order:
                city = rows[prefix+'base', k]
                assert hit(r, 'correct') and hit(city, 'country_correct') and not hit(city, 'correct')
        for carrier, n, pos in (('user_',54,40),('assistant_',56,52)):
            tokens = [frozen[carrier+x,k]['ids'] for x in ('correct','alt','neutral')]
            assert all(len(x) == n for x in tokens)
            assert [j for j,col in enumerate(zip(*tokens)) if len(set(col)) != 1] == [pos]
            assert len({x[pos] for x in tokens}) == 3
    assert first == 28
    assert max(x['prob_max'] for x in read('cache_guards') + read('order_guards')) < 1e-3
    words = read('word_results')
    assert len(words) == 64
    assert {(w['condition'],key(w)) for w in words} == set(product(
        ('base','user_correct','user_alt','user_neutral'), cases))
    for w in words:
        for f in ('good','bad'):
            x = w[f]
            assert 0 <= x['lo'] <= x['hi'] <= 1
            assert abs(x['hi'] - min(1,x['lo'] + x['remainder'])) < 1e-12
    print('PASS 216 answers, 28/32 first-record selections, 64 word-event pairs')

    mid = read('midpoint_results')
    assert (mid['layer'],mid['num_layers'],mid['site']) == (12,24,52)
    assert len(mid['guards']) == 8
    for g in mid['guards']:
        assert g['prefix_max'] < 2e-4
        for side in ('identity','full'):
            assert g[side]['logit'] < .03 and g[side]['prob'] < .001
    directions = set(product(cases, range(2)))
    assert len(mid['results']) == 32
    assert {(key(x),x['reverse']) for x in mid['results']} == directions
    expected = {'identity':'recipient', 'bridge':'donor', 'suffix':'recipient', 'full':'donor'}
    for x in mid['results']:
        for patch, label in expected.items():
            assert x[patch]['top_is_donor'] == (label == 'donor')
        assert x['bridge']['donor'] - x['native']['donor'] > .5
    decoded = read('midpoint_decode_results')
    assert len(decoded['guards']) == 128 and max(decoded['guards']) < .001
    assert len(decoded['results']) == 128
    assert {((key(r),r['reverse']),r['case']) for r in decoded['results']} == set(
        product(directions,expected))
    for r in decoded['results']:
        f = frozen['base',key(r)]
        pair = (f['correct'], f['wrong'])
        assert (r['recipient'],r['donor']) == (pair[::-1] if r['reverse'] else pair)
        assert r['ended'] and len(r['tokens']) <= 8
        assert r['label'] == expected[r['case']]
        assert [y for y in ('recipient','donor') if hit(r,y)] == [r['label']]
    print('PASS 32 directed swaps, 128 continuations and 3 summaries. No model inference.')


if __name__ == '__main__':
    audit()
