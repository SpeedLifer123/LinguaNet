"""Подготовка выборок и сравнительная оценка без изменения весов."""
import csv
from pathlib import Path
from main import CODES, SAMPLES, MODEL_PATH, split_data, load_model, evaluate

FILES = {'TF-IDF': 'model1.json.gz', 'Байес': 'model2.json.gz',
         'Char-CNN': 'model3.npz', 'Регрессия': 'model4.npz',
         'CNN • фразы': 'model5.npz', 'С отказом': 'model6.json.gz'}


def save_split(source, folder):
    # Сначала проверяем обе части. Нельзя частично перезаписать прежний эксперимент.
    train, test = split_data(source)
    if len(set(n for n, _ in train)) < 2:
        raise ValueError('Нужно не менее двух языков')
    target = Path(folder) / 'LinguaNet-split'
    target.mkdir()
    for name, rows in [('train', train), ('test', test)]:
        with (target / f'{name}.csv').open('x', encoding='utf-8-sig', newline='') as stream:
            out = csv.writer(stream)
            out.writerow(('language', 'text'))
            out.writerows(rows)
    return len(train), len(test)


def labelled(path):
    # Контрольный набор читается целиком. Повторно его не делим.
    rows = []
    with open(path, encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'language', 'text'} <= set(reader.fieldnames or []):
            raise ValueError('Нужны столбцы language и text')
        for row in reader:
            name = (row['language'] or '').strip()
            name = CODES.get(name.lower(), name)
            text = (row['text'] or '').strip()
            if name not in SAMPLES or not text:
                raise ValueError(f'Некорректная запись в строке {reader.line_num}')
            rows.append((name, text))
    if not rows:
        raise ValueError('Нет контрольных примеров')
    return rows


def compare_files(source, target, custom=None):
    rows = labelled(source)
    results = []
    # В памяти одновременно хранится только один дополнительный классификатор.
    for title, filename in FILES.items():
        path = MODEL_PATH.with_name(filename)
        if not path.exists():
            continue
        model = load_model(path)
        if model.get('algorithm') == 'linear':
            from linear import benchmark
            scores = benchmark(model, rows)
        else:
            scores = evaluate(model, rows)
        results.append((title, len(rows), scores['language_accuracy'],
                        scores['group_accuracy'], scores['unknown']))
        if 'direct_group_accuracy' in scores:
            results.append(('Прямая регрессия', len(rows), None,
                            scores['direct_group_accuracy'], scores['unknown']))
    if custom is not None:
        scores = evaluate(custom, rows)
        results.append(('Моя TF-IDF', len(rows), scores['language_accuracy'],
                        scores['group_accuracy'], scores['unknown']))
    if not results:
        raise ValueError('Нет доступных моделей')
    with open(target, 'x', encoding='utf-8-sig', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(('model', 'n', 'language_accuracy', 'group_accuracy', 'unknown'))
        out.writerows(results)
    return results
