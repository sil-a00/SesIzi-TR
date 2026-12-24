"""SesIzi: reproducible FLEURS keyword-count benchmark (no manual timestamps).
Run from the project root: python -m tools.benchmark_fleurs --count 30
"""
import argparse
import csv
import hashlib
import io
import json
import random
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.keyword_search import normalize_word, search_keywords, search_fuzzy

SOURCE = Path('data/benchmark/fleurs/parquet-data/tr_tr/test-00000-of-00001.parquet')
NEGATIVES = ('telefon', 'bilgisayar', 'mikrofon', 'gezegen', 'kütüphane', 'buzdolabı', 'tren', 'hastane', 'kamera', 'çikolata')


def tokens(text):
    return normalize_word(text).split()


def occurrences(text, keyword):
    words, target = tokens(text), tokens(keyword)
    return sum(words[i:i+len(target)] == target for i in range(len(words)-len(target)+1)) if target else 0


def queries(text, rng):
    words = tokens(text)
    singles = sorted({w for w in words if len(w) >= 4 and w.isalpha()})
    pairs = sorted({' '.join((a, b)) for a, b in zip(words, words[1:]) if a.isalpha() and b.isalpha() and len(a) >= 3 and len(b) >= 3})
    if len(singles) < 2 or not pairs:
        return None
    absent = [w for w in NEGATIVES if occurrences(text, w) == 0]
    if len(absent) < 2:
        return None
    return rng.sample(singles, 2) + rng.sample(pairs, 1) + rng.sample(absent, 2)


def choose_rows(rows, count, seed):
    rng = random.Random(seed)
    unique = {}
    for i, row in enumerate(rows):
        text = row['transcription']
        if not 5 <= len(tokens(text)) <= 40 or row['id'] in unique:
            continue
        q = queries(text, random.Random(seed + i))
        if q:
            unique[row['id']] = (i, q)
    selected = rng.sample(list(unique.values()), count)
    return [{'file': f'fleurs_test_{n:02d}.wav', 'row_index': i, 'id': rows[i]['id'], 'source_path': rows[i]['path'], 'gender_label': rows[i]['gender'], 'reference': rows[i]['transcription'], 'queries': q, 'expected': {k: occurrences(rows[i]['transcription'], k) for k in q}} for n, (i, q) in enumerate(selected, 1)]


def single_search(analysis, query, keywords):
    return search_keywords(analysis['words'], query)['results'], [m for k in keywords for m in search_fuzzy(analysis['words'], k, 85)]


def score(expected, found):
    return min(expected, found), max(found-expected, 0), max(expected-found, 0)


def metrics(rows, prefix):
    tp, fp, fn = (sum(r[f'{prefix}_{key}'] for r in rows) for key in ('tp','fp','fn'))
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': tp/(tp+fp) if tp+fp else None, 'recall': tp/(tp+fn) if tp+fn else None, 'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def write_csv(path, rows):
    if rows:
        with path.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive')
    if not SOURCE.is_file():
        parser.error(f'Missing parquet: {SOURCE}')
    import pyarrow.parquet as pq
    import soundfile as sf
    from src.transcription import analyze_audio
    from src.comparison import select_analysis, merge_keyword_results

    p = pq.ParquetFile(SOURCE)
    rows = p.read(columns=['id', 'transcription', 'path', 'gender']).to_pylist()
    selected = choose_rows(rows, args.count, args.seed)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = Path('outputs/benchmark') / f'fleurs_{stamp}'
    audio_dir = out / 'recordings'
    audio_dir.mkdir(parents=True)
    # Freeze all targets and references before any inference.
    write_json(out / 'references.json', selected)
    try:
        commit = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    hashes = {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ('src/transcription.py','src/adaptive_processing.py','src/audio_processing.py','src/comparison.py','src/keyword_search.py','tools/benchmark_fleurs.py')}
    write_json(out / 'protocol.json', {'dataset':'google/fleurs', 'split':'tr_tr/test', 'available_rows':len(rows), 'unique_sentence_ids':len({r['id'] for r in rows}), 'seed':args.seed, 'requested':args.count, 'selection':'distinct sentence IDs, 5-40 normalized tokens; 2 single words, 1 adjacent pair, 2 absent words per recording; chosen before inference', 'model':'small CPU INT8', 'language':'tr', 'vad':True, 'normalize':False, 'noise_strength':0.75, 'fuzzy_threshold':85, 'commit':commit, 'sha256':hashes, 'limitation':'Count-only matching; no manually annotated time intervals. Exact and exact+fuzzy candidate counts reported separately. Not general model accuracy or independent speaker count.'})
    by_index = {m['row_index']:m for m in selected}
    offset = 0
    for batch in p.iter_batches(batch_size=8, columns=['audio']):
        for j, item in enumerate(batch.to_pylist()):
            m = by_index.get(offset+j)
            if m:
                audio, sr = sf.read(io.BytesIO(item['audio']['bytes']), dtype='float32')
                sf.write(audio_dir / m['file'], audio, sr, subtype='FLOAT')
        offset += batch.num_rows
        if offset > max(by_index):
            break
    details, clips, failures = [], [], []
    for n, m in enumerate(selected, 1):
        print(f'[{n}/{args.count}] {m["file"]}', flush=True)
        started = time.perf_counter()
        try:
            path = str(audio_dir / m['file'])
            kwargs = dict(model_size='small', language='tr', vad_filter=True, normalize=False, noise_strength=0.75)
            original = analyze_audio(path, noise_reduction=False, **kwargs)
            query = ', '.join(m['queries'])
            raw_exact, raw_fuzzy = single_search(original, query, m['queries'])
            primary, dual, second_error = 'original', False, None
            exact, fuzzy = raw_exact, raw_fuzzy
            if original['noise'].get('recommend_noise_reduction'):
                try:
                    processed = analyze_audio(path, noise_reduction=True, **kwargs)
                    decision = select_analysis(original, processed)
                    primary = decision['selected']
                    merged, fuzzy = merge_keyword_results(original, processed, query, 85, True, primary=primary)
                    exact, dual = merged['results'], True
                except Exception as e:
                    primary, exact, fuzzy, second_error = 'original', raw_exact, raw_fuzzy, str(e)
            elapsed = time.perf_counter()-started
            counters = [Counter(x['keyword'] for x in group) for group in (raw_exact, raw_fuzzy, exact, fuzzy)]
            local = []
            for k in m['queries']:
                exp = m['expected'][k]
                r, rf, a, af = (c[k] for c in counters)
                row = {'file':m['file'], 'id':m['id'], 'keyword':k, 'expected':exp, 'raw_exact':r, 'raw_fuzzy':rf, 'auto_exact':a, 'auto_fuzzy':af, 'exact_intervals_json':json.dumps([x for x in exact if x['keyword']==k], ensure_ascii=False), 'fuzzy_intervals_json':json.dumps([x for x in fuzzy if x['keyword']==k], ensure_ascii=False)}
                for label, found in [('raw',r), ('auto',a), ('auto_candidates',a+af)]:
                    row.update({f'{label}_{key}':val for key,val in zip(('tp','fp','fn'), score(exp,found))})
                local.append(row)
            clips.append({'file':m['file'], 'id':m['id'], 'seconds':original['metadata']['audio_duration'], 'elapsed_seconds':round(elapsed,3), 'estimated_snr_db':original['noise'].get('estimated_snr_db'), 'dual':dual, 'primary':primary, 'second_error':second_error, 'original_text':original['text'], 'reference':m['reference']})
            details.extend(local)
        except Exception as e:
            failures.append({'file':m['file'], 'error':str(e)})
            print(f'  ERROR: {e}', flush=True)
        write_csv(out / 'detailed_results.csv', details)
        write_csv(out / 'recording_results.csv', clips)
        write_json(out / 'summary.json', {'requested':args.count,'completed':len(clips),'failed':len(failures),'failures':failures,'query_count':len(details),'dual_count':sum(c['dual'] for c in clips),'second_analysis_failures':sum(c['second_error'] is not None for c in clips),'raw_exact_count_metrics':metrics(details,'raw'),'auto_exact_count_metrics':metrics(details,'auto'),'auto_exact_plus_fuzzy_candidate_count_metrics':metrics(details,'auto_candidates'),'mean_elapsed_seconds':sum(c['elapsed_seconds'] for c in clips)/len(clips) if clips else None,'timing_accuracy_measured':False})
    print((out/'summary.json').read_text(encoding='utf-8'), flush=True)
    print(f'Results: {out}', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
