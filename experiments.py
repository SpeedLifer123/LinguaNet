"""Подготовка выборок и сравнительная оценка без изменения весов."""
import csv
from pathlib import Path
from main import MODEL_PATH, split_data, load_model, evaluate

FILES = {'TF-IDF': 'model1.json.gz', 'Байес': 'model2.json.gz',
         'Char-CNN': 'model3.npz', 'Регрессия': 'model4.npz',
         'CNN • фразы': 'model5.npz', 'С отказом': 'model6.json.gz'}


ALGORITHMS = {
    'model1.json.gz': None, 'model2.json.gz': 'bayes', 'model3.npz': 'charcnn',
    'model4.npz': 'linear', 'model5.npz': 'charcnn', 'model6.json.gz': 'open',
}


def load_saved(path):
    """Проверяем назначение файла и пробный прогноз до выбора модели в окне."""
    from main import classify, SAMPLES
    from zipfile import BadZipFile
    from zlib import error as CompressionError
    try:
        model = load_model(path)
        if model.get('algorithm') != ALGORITHMS[path.name]:
            raise ValueError('Неверный тип модели')
        if model.get('algorithm') is None and set(model['profiles']) != set(SAMPLES):
            raise ValueError('Неполный набор профилей')
        if model.get('algorithm') == 'bayes' and (
                set(model['counts']) != set(SAMPLES) or set(model['totals']) != set(SAMPLES)):
            raise ValueError('Неполный набор языков')
        classify('Сегодня библиотека открыта до вечера.', model)
        return model
    except ImportError as error:
        raise ValueError(f'Для {path.name} установите зависимости из requirements.txt.') from error
    except (OSError, EOFError, BadZipFile, CompressionError, ValueError, LookupError,
            TypeError, AttributeError, ArithmeticError) as error:
        raise ValueError(f'Не удалось загрузить {path.name}. Проверьте файл модели.') from error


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
    from audit import read_records, ISSUES
    for row, issue in read_records(path):
        # Короткие запросы оставляем в контроле для оценки отказов.
        if issue and issue != 'short':
            raise ValueError(f'Запись {row.number} — {ISSUES[issue]}')
        rows.append((row.name, row.text))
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
        model = load_saved(path)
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
