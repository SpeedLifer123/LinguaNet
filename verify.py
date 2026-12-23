"""Повторная оценка сохранённых весов без обучения и изменения протоколов."""
import argparse
import json
from pathlib import Path

from compare import read
from experiments import FILES
from main import evaluate, load_model
from open_set import DEV, NOVEL, FRESH, evaluate_open

REPORTS = {
    'model1.json.gz': 'metrics.json',
    'model2.json.gz': 'bayes_metrics.json',
    'model3.npz': 'cnn_metrics.json',
    'model4.npz': 'linear_metrics.json',
    'model5.npz': 'mixed_metrics.json',
    'model6.json.gz': 'open_metrics.json',
}
SIZES = {'10': 10, '30': 30, 'full': None}


def differences(expected, actual, path):
    # Сравниваем и матрицы ошибок. Одинаковая точность может скрывать
    # изменение ответов для отдельных языков при замене весов.
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(expected.keys() | actual.keys()):
            field = f'{path}.{key}'
            if key not in actual:
                yield f'{field} отсутствует в расчёте'
            elif key not in expected:
                yield f'{field} отсутствует в протоколе'
            else:
                yield from differences(expected[key], actual[key], field)
    elif isinstance(expected, dict) or isinstance(actual, dict):
        yield f'{path} отсутствует или имеет неверную структуру'
    elif expected != actual:
        yield f'{path} ожидалось {expected!r}, получено {actual!r}'


def groups(rows, outside):
    yield 'known', rows
    for name, codes in [('calibration_languages', DEV), ('novel', NOVEL), ('fresh', FRESH)]:
        yield name, [row for row in outside if row[0] in codes]


def measure(filename, model, rows, size):
    if filename == 'model6.json.gz':
        for name, sample in groups(rows, read('outside_test')):
            yield name, evaluate_open(sample, model, size, name == 'known')
        return
    sample = [(language, text[:size]) for language, text in rows]
    if filename == 'model4.npz':
        from linear import benchmark
        yield 'known', benchmark(model, sample)
    else:
        yield 'known', evaluate(model, sample)


def verify(filenames, sizes):
    rows = read('test')
    failed = checked = 0
    for filename in filenames:
        report = json.loads(Path(REPORTS[filename]).read_text(encoding='utf8'))
        model = load_model(filename)
        for key in sizes:
            for name, actual in measure(filename, model, rows, SIZES[key]):
                label = f'{filename} / {key} / {name}'
                expected = report[name] if filename == 'model6.json.gz' else report
                errors = list(differences(expected.get(key), actual, label))
                checked += 1
                if errors:
                    failed += 1
                    print(*errors[:5], sep='\n', flush=True)
                else:
                    print(f'OK {label} (n={actual["n"]})', flush=True)
    print(f'Проверено наборов метрик {checked}, расхождений по наборам {failed}')
    return failed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=list(FILES.values()), nargs='+')
    parser.add_argument('--size', choices=list(SIZES), nargs='+')
    args = parser.parse_args()
    try:
        failures = verify(args.model or FILES.values(), args.size or SIZES)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f'Не удалось проверить результаты — {error}')
    raise SystemExit(int(bool(failures)))
