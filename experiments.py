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


def export_predictions(source, target, model, *, with_counts=False):
    from main import classify
    from audit import csv_rows
    from tempfile import SpooledTemporaryFile
    from shutil import copyfileobj
    if Path(target).exists():
        raise FileExistsError(target)
    # Если последняя строка CSV повреждена, на диске не останется частичного результата.
    with SpooledTemporaryFile(max_size=1024 * 1024, mode='w+', encoding='utf8', newline='') as temp:
        writer = csv.writer(temp)
        writer.writerow(('row', 'language', 'group'))
        number = rejected = 0
        for number, row, malformed in csv_rows(source, labelled=False):
            if malformed:
                raise ValueError(f'Запись {number} — неверное число столбцов')
            result = classify(row['text'], model)
            rejected += result is None
            writer.writerow((number, *(result or ('Не определён', 'Не определена'))))
        if not number:
            raise ValueError('В файле нет текстов')
        temp.seek(0)
        with open(target, 'x', encoding='utf-8-sig', newline='') as stream:
            copyfileobj(temp, stream)
    return (number, rejected) if with_counts else number


def save_split(source, folder):
    train, test = split_data(source)
    if len(set(n for n, _ in train)) < 2:
        raise ValueError('Нужно не менее двух языков')
    target = Path(folder) / 'LinguaNet-split'
    from tempfile import TemporaryDirectory
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp) / target.name
        stage.mkdir()
        for name, rows in [('train', train), ('test', test)]:
            with (stage / f'{name}.csv').open('x', encoding='utf-8-sig', newline='') as stream:
                out = csv.writer(stream)
                out.writerow(('language', 'text'))
                out.writerows(rows)
        stage.rename(target)
    return len(train), len(test)


def labelled(path):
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


LENGTHS = {'10': 10, '30': 30, 'full': None}


def available_models(custom):
    for name, filename in FILES.items():
        path = MODEL_PATH.with_name(filename)
        if path.is_file():
            yield name, load_saved(path)
    if custom is not None:
        yield 'Моя TF-IDF', custom


def score_sample(name, model, sample, length):
    from report import grouped, summary

    if model.get('algorithm') == 'linear':
        from linear import benchmark
        scores = benchmark(model, sample)
    else:
        scores = evaluate(model, sample)

    matrices = [(name, scores['language_accuracy'], grouped(scores['confusion']))]
    if 'direct_confusion' in scores:
        # Прямая регрессия определяет только группу. Точность языка для неё неприменима.
        matrices.append(('Прямая регрессия', None, scores['direct_confusion']))

    for title, language_accuracy, matrix in matrices:
        metrics = summary(matrix)
        yield dict(model=title, length=length, n=metrics['n'],
                   language_accuracy=language_accuracy, group_accuracy=metrics['accuracy'],
                   unknown=scores['unknown'], correct=metrics['correct'],
                   macro_f1=metrics['macro_f1'])


def score_rows(rows, custom, lengths):
    for name, model in available_models(custom):
        for key in lengths:
            size = LENGTHS[key]
            sample = rows if size is None else [(label, text[:size]) for label, text in rows]
            yield from score_sample(name, model, sample, key)
        del model


def compare_files(source, target, custom=None, *, by_length=False):
    if Path(target).exists():
        raise FileExistsError(target)
    rows = labelled(source)
    lengths = LENGTHS if by_length else ('full',)
    results = list(score_rows(rows, custom, lengths))
    if not results:
        raise ValueError('Нет доступных моделей')
    # Сохраняем прежний формат выгрузки для сравнения полных текстов.
    basic = ('model', 'n', 'language_accuracy', 'group_accuracy', 'unknown')
    columns = tuple(results[0]) if by_length else basic
    records = [tuple(row[k] for k in columns) for row in results]
    with open(target, 'x', encoding='utf-8-sig', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(columns)
        out.writerows(records)
    return results if by_length else records
