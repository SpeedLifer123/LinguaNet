"""Парный анализ ошибок на одних и тех же записях контрольной выборки."""
from collections import Counter
import csv
from dataclasses import dataclass
from math import comb
from pathlib import Path
from main import SAMPLES, classify, MODEL_PATH
from experiments import labelled, FILES, load_saved


@dataclass(frozen=True)
class Decision:
    row: int
    truth: str
    left: str | None
    right: str | None

    @property
    def outcome(self):
        if self.left == self.truth:
            return 'both' if self.right == self.truth else 'left'
        return 'right' if self.right == self.truth else 'neither'


def exact_test(a, b):
    # Двусторонний точный тест Мак-Немара. При равной вероятности победы
    # число побед первого метода среди несовпадений распределено как Bin(n, 1/2).
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    if k == n // 2:
        return 1.0
    term = comb(n, k)
    tail = term
    # Соседние члены вычисляем без повторного подсчёта факториалов.
    while k:
        term = term * k // (n - k + 1)
        tail += term
        k -= 1
    return min(1., (2 * tail) / (1 << n))


def summarize(decisions):
    frequencies = Counter()
    mistakes = Counter()
    groups = {}
    for d in decisions:
        frequencies[d.outcome] += 1
        groups.setdefault(d.truth, Counter())[d.outcome] += 1
        if d.right != d.truth:
            mistakes[d.truth, d.right or 'Отказ'] += 1
    n = frequencies.total()
    if not n:
        raise ValueError('Нет данных для сравнения')
    a, b = frequencies['left'], frequencies['right']
    both = frequencies['both']
    return dict(n=n, left_only=a, right_only=b, neither=frequencies['neither'],
                both=both, left_accuracy=(both+a)/n, right_accuracy=(both+b)/n,
                delta_pp=100*(b-a)/n, p=exact_test(a, b),
                mistakes=[[*pair, count] for pair, count in mistakes.most_common(10)],
                groups=groups)


def pair_models(kind):
    if kind == 'linear':
        from linear import predict_both
        model = load_saved(MODEL_PATH.with_name(FILES['Регрессия']))

        def compare(text):
            mapped, direct = predict_both(text, model)
            return mapped[1] if mapped else None, direct
        return compare
    if kind != 'cnn':
        raise ValueError('Неизвестная пара моделей')
    models = [load_saved(MODEL_PATH.with_name(FILES[k])) for k in ('Char-CNN', 'CNN • фразы')]

    def compare(text):
        predictions = [classify(text, model) for model in models]
        return tuple(v[1] if v else None for v in predictions)
    return compare


def decisions(rows, compare, limit=None):
    if limit is not None and limit < 1:
        raise ValueError('Длина должна быть положительной')
    for index, (language, text) in enumerate(rows, 1):
        left, right = compare(text[:limit])
        yield Decision(index, SAMPLES[language][0], left, right)


def inspect_file(source, target, kind, limit=None):
    # Не переносим исходные тексты в отчёт. Номер означает номер записи после заголовка.
    if Path(target).exists():
        raise FileExistsError(target)
    rows = labelled(source)
    details = list(decisions(rows, pair_models(kind), limit))
    result = summarize(details)
    with open(target, 'x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['row', 'expected_group', 'first_group', 'second_group', 'outcome'])
        for d in details:
            if d.outcome != 'both':
                writer.writerow([d.row, d.truth, d.left, d.right, d.outcome])
    return result


def reproduce():
    import json
    from compare import read
    rows = read('test')
    results = {}
    for kind in ('linear', 'cnn'):
        compare = pair_models(kind)
        results[kind] = {}
        for size in (10, 30, None):
            key = str(size or 'full')
            report = summarize(decisions(rows, compare, size))
            results[kind][key] = report
            print(kind, key, report['left_only'], report['right_only'], report['neither'],
                  report['p'], report['mistakes'][:2], flush=True)
    Path('paired_metrics.json').write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                          encoding='utf8')


if __name__ == '__main__':
    reproduce()
