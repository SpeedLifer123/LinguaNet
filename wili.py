# Тема ВКР — Разработка интеллектуальной системы определения языковой группы текста
import csv
import gzip
import json
import hashlib
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from unicodedata import normalize, category
from main import CODES, train, evaluate

LABELS = dict(zip("eng deu spa fra por ind rus zho jpn kor hin ara".split(),
                  "en de es fr pt id ru zh ja ko hi ar".split(), strict=True))


def select(archive, split, seen):
    rows = []
    with archive.open(f'x_{split}.txt') as texts, archive.open(f'y_{split}.txt') as labels:
        for raw, label in zip(texts, labels, strict=True):
            code = LABELS.get(label.decode().strip())
            if not code:
                continue
            text = raw.decode().strip()
            key = ''.join(c for c in normalize('NFC', text).casefold()
                          if c.isalpha() or category(c).startswith('M'))
            if key in seen or sum(c.isalpha() for c in key) < 3:
                continue
            seen.add(key)
            rows.append((CODES[code], text))
    if set(name for name, _ in rows) != set(CODES.values()):
        raise ValueError('Не все языки представлены')
    return rows


def run(path):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'md5').hexdigest() != '3dc5bd41587811ad6b0d04ae2f235f84':
            raise ValueError('Проверьте архив WiLI-2018')
    data = Path('data/wili')
    data.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as archive:
        # Общая память для двух частей исключает утечку повторов в контроль.
        seen = set()
        training = select(archive, 'train', seen)
        testing = select(archive, 'test', seen)
    report = {'source': 'https://doi.org/10.5281/zenodo.841984'}
    for part, rows in [('train', training), ('test', testing)]:
        report[part] = Counter(name for name, _ in rows)
        with (data / f'{part}.csv').open('w', encoding='utf8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(('language', 'text'))
            writer.writerows(rows)
        print(part, len(rows), flush=True)
    fit_profiles(training, testing, report)


def fit_profiles(training, testing, report):
    # Один и тот же алгоритм используется и после загрузки ZIP, и при работе с CSV.
    model = train(training, min_count=3)
    with gzip.open(Path('model1.json.gz'), 'wt', encoding='utf8', compresslevel=3) as f:
        json.dump(model, f, ensure_ascii=False)
    for size in (None, 30, 10):
        report[str(size or 'full')] = evaluate(model, [(n, t[:size]) for n, t in testing])
        print(size, report[str(size or 'full')]['group_accuracy'], flush=True)
    Path('metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')


def download():
    # Новую копию делаем доступной только после сверки с суммой издателя.
    from urllib.request import urlopen
    from tempfile import TemporaryDirectory
    from shutil import copyfileobj
    dest = Path('data/wili-2018.zip')
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as tmp:
            archive = Path(tmp) / dest.name
            with urlopen('https://zenodo.org/records/841984/files/wili-2018.zip?download=1',
                         timeout=90) as response, archive.open('xb') as f:
                copyfileobj(response, f)
            with archive.open('rb') as f:
                if hashlib.file_digest(f, 'md5').hexdigest() != '3dc5bd41587811ad6b0d04ae2f235f84':
                    raise ValueError('Неполная загрузка WiLI-2018')
            archive.rename(dest)
    return dest


if __name__ == '__main__':
    import sys
    if '--download' in sys.argv:
        run(download())
    else:
        run(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / 'Downloads/wili-2018.zip')
