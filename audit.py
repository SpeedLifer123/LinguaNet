"""Проверка разметки CSV и пересечений двух выборок без экспорта текстов."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import median
from unicodedata import category, normalize


ISSUES = {'columns': 'неверное число столбцов', 'language': 'неизвестная метка языка',
          'empty': 'пустой текст', 'short': 'меньше трёх букв',
          'duplicate': 'повтор', 'conflict': 'противоречивые метки'}


def canonical(text):
    """Как при подготовке WiLI, убираем цифры, разделители и пунктуацию."""
    return ''.join(c for c in normalize('NFC', text).casefold()
                   if c.isalpha() or category(c).startswith('M'))


@dataclass(frozen=True)
class Record:
    number: int
    name: str
    key: str
    text: str


def detect_header(line, labelled):
    # Разделитель определяется по именам полей, а не по знакам внутри текстов.
    required = {'language', 'text'} if labelled else {'text'}
    candidates = []
    for delimiter in (',', ';', '\t'):
        try:
            fields = next(csv.reader([line], delimiter=delimiter, strict=True))
        except csv.Error:
            continue
        fields = [name.strip().lower() for name in fields]
        if required.issubset(fields):
            candidates.append((delimiter, fields))
    if '\x00' in line:
        raise ValueError('Проверьте кодировку заголовка CSV. Нужен UTF-8.')
    if not candidates:
        names = 'language и text' if labelled else 'text'
        raise ValueError(f'Проверьте заголовок CSV. Обязательные поля — {names}')
    delimiter, fields = candidates[0]
    # Для единственного столбца text все три варианта дают один результат.
    if any(other != fields for _, other in candidates):
        raise ValueError('В заголовке CSV смешаны разделители')
    if len(set(fields)) != len(fields):
        raise ValueError('В заголовке повторяется название столбца')
    if not all(fields):
        raise ValueError('В заголовке есть столбец без названия')
    return delimiter, fields


def csv_rows(path, *, labelled=True):
    """Номер записи не зависит от переводов строки внутри поля в кавычках."""
    number = 0
    try:
        with open(path, 'rb') as binary:
            signature = binary.read(2)
        encoding = 'utf-16' if signature in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig'
        with open(path, encoding=encoding, newline='') as stream:
            header = stream.readline()
            directive = header.rstrip('\r\n').lower()
            declared = directive in ('sep=;', 'sep=,', 'sep=\t')
            if declared:
                header = stream.readline()
            delimiter, fields = detect_header(header, labelled)
            if declared:
                if len(fields) > 1 and delimiter != directive[-1]:
                    raise ValueError('Разделитель sep не совпадает с заголовком CSV')
                delimiter = directive[-1]
            reader = csv.DictReader(stream, fieldnames=fields, delimiter=delimiter, strict=True)
            for number, row in enumerate(reader, 1):
                if any('\x00' in value for value in row.values() if isinstance(value, str)):
                    raise ValueError(f'Запись {number} — нулевой символ. Проверьте кодировку UTF-8.')
                malformed = None in row or None in row.values()
                yield number, row, malformed
    except UnicodeDecodeError as error:
        raise ValueError('Сохраните CSV в кодировке UTF-8') from error
    except csv.Error as error:
        detail = 'слишком длинное поле' if 'field larger' in str(error) else 'проверьте кавычки'
        raise ValueError(f'Запись {number + 1} — {detail}') from error


def read_records(path):
    from main import SAMPLES, CODES
    for number, row, malformed in csv_rows(path):
        raw = (row['language'] or '').strip()
        name = CODES.get(raw.lower(), raw)
        text = (row['text'] or '').strip()
        reason = None
        if malformed:
            reason = 'columns'
        elif name not in SAMPLES:
            reason = 'language'
        elif not text:
            reason = 'empty'
        elif sum(c.isalpha() for c in text) < 3:
            reason = 'short'
        yield Record(number, name, canonical(text), text), reason


def inspect_csv(path):
    unique = {}
    counts = Counter()
    lengths = defaultdict(list)
    problems = []
    total = 0
    for row, reason in read_records(path):
        total += 1
        if reason:
            problems.append(dict(row=row.number, reason=reason))
            continue
        first = unique.get(row.key)
        if first:
            reason = 'duplicate' if first.name == row.name else 'conflict'
            problems.append(dict(row=row.number, reason=reason, first=first.number))
            continue
        unique[row.key] = row
        counts[row.name] += 1
        lengths[row.name].append(len(row.text))
    invalid = Counter(item['reason'] for item in problems)
    eligible = (len(counts) >= 2 and min(counts.values()) >= 2
                and all(k == 'duplicate' for k in invalid))
    return list(unique.values()), dict(
        total=total, unique=len(unique), languages=dict(counts),
        median_chars={k: median(v) for k, v in lengths.items()},
        issues=dict(invalid), records=problems, can_split=eligible,
        insufficient=sorted(name for name, count in counts.items() if count < 2))


def grams(key):
    return {key[i:i+5] for i in range(len(key)-4)}


def prefix(tokens):
    # Если сходство Жаккара ≥ 0,85, общих элементов как минимум
    # ceil(0,85 * |A|). Поэтому первые |A| - ceil(0,85 * |A|) + 1
    # элементов отсортированных множеств обязательно пересекаются.
    return sorted(tokens)[:len(tokens) - (85*len(tokens)+99)//100 + 1]


def near_pairs(train, test):
    index = defaultdict(list)
    sizes = {}
    # Храним только префиксы. Полные множества строятся для кандидатов.
    for i, record in enumerate(train):
        if len(record.key) < 30:
            continue
        tokens = grams(record.key)
        sizes[i] = len(tokens)
        for token in prefix(tokens):
            index[token].append(i)

    @lru_cache(maxsize=256)
    def cached(i):
        return grams(train[i].key)

    for row in test:
        if len(row.key) < 30:
            continue
        tokens = grams(row.key)
        candidates = {i for token in prefix(tokens) for i in index.get(token, ())}
        for i in sorted(candidates):
            small, large = sorted((sizes[i], len(tokens)))
            if 100*small < 85*large or train[i].key == row.key:
                continue
            overlap = len(tokens.intersection(cached(i)))
            union = small + large - overlap
            if 100*overlap >= 85*union:
                yield dict(train=train[i].number, test=row.number,
                           same_label=train[i].name == row.name,
                           similarity=round(overlap/union, 6))


def overlap(train, test):
    by_key = {r.key: r for r in train}
    exact = []
    for row in test:
        match = by_key.get(row.key)
        if match:
            exact.append(dict(train=match.number, test=row.number,
                              same_label=match.name == row.name))
    # Одинаковые начала абзацев не означают, что абзацы целиком совпадают.
    starts = {}
    for length in (10, 30):
        known = {canonical(r.text[:length]) for r in train}
        known.discard('')
        starts[str(length)] = sum(canonical(r.text[:length]) in known for r in test)
    similar = list(near_pairs(train, test))
    excluded = {item['test'] for item in exact + similar}
    conflicts = sorted({item['test'] for item in exact if not item['same_label']})
    return dict(exact=exact, near=similar, matching_starts=starts, conflicting_test_rows=conflicts,
                affected_test_rows=sorted(excluded))


def audit(training, testing=None):
    rows, info = inspect_csv(training)
    result = {'train': info}
    if testing is not None:
        control, test_info = inspect_csv(testing)
        result['test'] = test_info
        result['overlap'] = overlap(rows, control)
        result['untested_languages'] = sorted(set(info['languages']) - set(test_info['languages']))
        result['unseen_languages'] = sorted(set(test_info['languages']) - set(info['languages']))
    return result


def export(training, testing, target):
    if Path(target).exists():
        raise FileExistsError(target)
    result = audit(training, testing)
    with open(target, 'x', encoding='utf8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', type=Path)
    parser.add_argument('test', type=Path, nargs='?')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = export(args.train, args.test, args.out)
        for part in ('train', 'test'):
            if part in summary:
                print(part, summary[part]['unique'], summary[part]['issues'])
        if 'overlap' in summary:
            print('Пересечений по записям контроля', len(summary['overlap']['affected_test_rows']))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
