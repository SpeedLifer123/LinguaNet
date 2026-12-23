"""Классификация с отказом для текстов вне словаря LinguaNet."""
import csv
import gzip
import hashlib
import re
import json
from collections import Counter, defaultdict
from math import log
from pathlib import Path
from random import Random
from zipfile import ZipFile

from audit import canonical
from compare import read
from main import SAMPLES, features

# Первые восемь языков используются для выбора порогов, но не как классы.
# Вторые восемь встречаются только при окончательной оценке.
DEV = ('ita', 'ukr', 'nld', 'ell', 'pol', 'tur', 'vie', 'fas')
NOVEL = ('cat', 'bel', 'swe', 'heb', 'ces', 'hun', 'ron', 'tha')
# Дополнительный контроль после анализа ошибок первой версии.
FRESH = ('mkd', 'fin', 'lit', 'tam', 'urd', 'mar', 'slk', 'hrv')
ROOT = Path('data/wili')
MODEL = Path('model6.json.gz')


def redact(text):
    # Контактные адреса не нужны для определения языка.
    return re.sub(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', '[…]', text)


def prepare(archive, *, target=ROOT, known=None):
    with archive.open('rb') as f:
        if hashlib.file_digest(f, 'md5').hexdigest() != '3dc5bd41587811ad6b0d04ae2f235f84':
            raise ValueError('Не совпадает контрольная сумма WiLI-2018')
    if known is None:
        known = (row for part in ('train', 'test') for row in read(part))
    seen = {canonical(text) for _, text in known}
    with ZipFile(archive) as z:
        for part, codes in [('train', DEV), ('test', DEV + NOVEL + FRESH)]:
            selected = []
            counts = Counter()
            with z.open(f'x_{part}.txt') as texts, z.open(f'y_{part}.txt') as labels:
                for raw, label in zip(texts, labels, strict=True):
                    code = label.decode().strip()
                    if code not in codes or counts[code] >= 100:
                        continue
                    text = redact(raw.decode().strip())
                    key = canonical(text)
                    if len(key) < 30 or key in seen:
                        continue
                    selected.append((code, text))
                    counts[code] += 1
                    seen.add(key)
            if any(counts[c] != 100 for c in codes):
                raise ValueError('Недостаточно контрольных текстов')
            with (target / f'outside_{part}.csv').open('w', encoding='utf8', newline='') as f:
                out = csv.writer(f)
                out.writerow(['language', 'text'])
                out.writerows(selected)


def split(rows):
    # Стратифицированная валидация фиксированного размера для каждого языка.
    rng = Random(42)
    groups = defaultdict(list)
    for name, text in rows:
        groups[name].append(text)
    fit_rows, validation = [], []
    for name in sorted(groups):
        texts = groups[name]
        if len(texts) <= 50:
            raise ValueError('Для каждого языка требуется больше 50 текстов')
        rng.shuffle(texts)
        validation.extend((name, text) for text in texts[:50])
        fit_rows.extend((name, text) for text in texts[50:])
    return fit_rows, validation


def fit(rows):
    # Частоты по документам, чтобы повтор одного слова не завышал вес.
    counts = defaultdict(Counter)
    for name, text in rows:
        counts[name].update(features(text).keys())
    postings = defaultdict(list)
    for name, table in counts.items():
        for key, n in table.items():
            if n >= 2:
                postings[key].append((name, round(log(1+n), 6)))
    return dict(algorithm='open', version=1, postings=dict(postings), thresholds={},
                classes=len(counts))


def evidence(text, model):
    # В знаменатель включены и незнакомые сочетания. Оценка не является
    # вероятностью. Она отражает покрытие текста характерными признаками.
    scores = Counter()
    total = 0
    letters = sum(c.isalpha() for c in text)
    if letters < 3:
        return None, 0., letters
    for key, n in features(text).items():
        factor = 1 + log(n)
        total += factor
        entries = model['postings'].get(key, ())
        if not entries:
            continue
        rarity = log(1 + model['classes'] / len(entries))
        for name, weight in entries:
            scores[name] += weight * factor * rarity
    if not scores:
        return None, 0., letters
    best, second = (scores.most_common(2) + [(None, 0.)])[:2]
    strength = (best[1] - .65 * second[1]) / total
    # Фоновые языки могут выиграть сравнение, но не становятся
    # дополнительными классами в пользовательском справочнике.
    if best[0] not in SAMPLES:
        return None, 0., letters
    return best[0], strength, letters


def bucket(letters):
    return 'short' if letters < 15 else 'medium' if letters < 50 else 'long'


def predict(text, model):
    name, strength, letters = evidence(text, model)
    if name is None or strength < model['thresholds'][bucket(letters)]:
        return None
    return name, SAMPLES[name][0]


def choose_threshold(samples, min_acceptance=.95):
    # Балансируем долю принятых поддерживаемых текстов и долю отказов
    # на внешних языках. Равные оценки изменяют решение одновременно.
    counts = defaultdict(Counter)
    for known, score in samples:
        counts[score][known] += 1
    yes = sum(c[True] for c in counts.values())
    no = len(samples) - yes
    if not yes or not no:
        raise ValueError('Для калибровки нужны оба типа примеров')
    accepted = yes
    rejected = 0
    best = -1
    threshold = 0.
    for value in sorted(counts):
        merit = accepted * no + rejected * yes
        if value > 0 and accepted >= min_acceptance * yes and merit > best:
            best, threshold = merit, value
        accepted -= counts[value][True]
        rejected += counts[value][False]
    return threshold


def calibrate(model, positive, negative):
    levels = defaultdict(list)
    for known, rows in [(True, positive), (False, negative)]:
        for _, text in rows:
            for size in (10, 30, None):
                name, score, letters = evidence(text[:size], model)
                if letters >= 3 and name is not None:
                    levels[bucket(letters)].append((known, score))
    model['thresholds'] = {key: choose_threshold(values, .95 if model['classes'] > 12 else 0) for key, values in levels.items()}


def evaluate_open(rows, model, size, known):
    total = len(rows)
    accepted = correct = 0
    by_language = defaultdict(Counter)
    for label, text in rows:
        result = predict(text[:size], model)
        by_language[label]['n'] += 1
        if result is None:
            by_language[label]['rejected'] += 1
        else:
            accepted += 1
            by_language[label]['accepted'] += 1
            if known and SAMPLES[label][0] == result[1]:
                correct += 1
    stats = dict(n=total, accepted=accepted, rejection=(total-accepted)/total,
                 by_language=by_language)
    if known:
        stats['accuracy_all'] = correct / total
        stats['accuracy_accepted'] = correct / accepted if accepted else None
    return stats


def run(background=True):
    fit_rows, validation = split(read('train'))
    negatives = read('outside_train')
    if set(c for c, _ in negatives) != set(DEV):
        raise ValueError('Неверные языки в калибровочной выборке')
    if background:
        # Из ста записей каждого фонового языка 70 строят профиль,
        # оставшиеся 30 используются только для калибровки.
        held = []
        counts = Counter()
        for code, text in negatives:
            counts[code] += 1
            if counts[code] <= 70:
                fit_rows.append((code, text))
            else:
                held.append((code, text))
        negatives = held
    model = fit(fit_rows)
    calibrate(model, validation, negatives)
    if not background:
        return model
    with gzip.open(MODEL, 'wt', encoding='utf8', compresslevel=3) as f:
        json.dump(model, f, ensure_ascii=False)
    with gzip.open(MODEL, 'rt', encoding='utf8') as f:
        model = json.load(f)
    print(model['thresholds'], flush=True)
    outside = read('outside_test')
    report = {}
    for key, rows in [('known', read('test')),
                      ('calibration_languages', [row for row in outside if row[0] in DEV]),
                      ('novel', [row for row in outside if row[0] in NOVEL]),
                      ('fresh', [row for row in outside if row[0] in FRESH])]:
        report[key] = {}
        for size in (10, 30, None):
            stats = evaluate_open(rows, model, size, key == 'known')
            report[key][str(size or 'full')] = stats
            print(key, size, stats['rejection'], stats.get('accuracy_all'), flush=True)
    Path('open_metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                         encoding='utf8')


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        prepare(Path(sys.argv[1]))
    run()
