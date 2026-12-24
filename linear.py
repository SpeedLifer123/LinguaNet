# Тема ВКР — Разработка интеллектуальной системы определения языковой группы текста
"""Два варианта регрессии — прогноз языка с переходом к группе и прямой прогноз группы."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import json
from collections import Counter
from pathlib import Path
from math import log
import numpy as np
from main import SAMPLES, features, vector, evaluate

ROOT = Path(__file__).resolve().parent
PATH = ROOT / 'model4.npz'


def vocabulary(rows, limit=16000):
    df = Counter()
    for _, text in rows:
        df.update(features(text).keys())
    return {key: 1 + log((1 + len(rows)) / (1 + n))
            for key, n in df.most_common(limit)}


def sparse(rows, weights):
    lookup = {k: i for i, k in enumerate(weights)}
    indices, values, offsets = [], [], []
    for _, text in rows:
        offsets.append(len(values))
        v = vector(features(text), weights)
        if not v:
            indices.append(0)
            values.append(0.)
        for k, value in v.items():
            indices.append(lookup[k])
            values.append(value)
    return np.array(indices, dtype='i'), np.array(values, dtype='f'), np.array(offsets)


def scores(matrix, coef):
    idx, values, offsets = matrix
    return np.column_stack([np.add.reduceat(values * col[idx], offsets) for col in coef.T])


def optimize(matrix, labels, width, epochs=24):
    """Full-batch multinomial logistic regression with L2 penalty."""
    names, y = np.unique(labels, return_inverse=True)
    coef = np.zeros((width, len(names)), dtype='f')
    idx, values, offsets = matrix
    # Номер документа для каждого ненулевого элемента разреженной матрицы.
    owner = np.repeat(np.arange(len(y)), np.diff(np.append(offsets, len(idx))))
    # На каждом шаге накапливаем градиент по всем обучающим текстам.
    momentum = np.zeros_like(coef)
    for step in range(epochs):
        logits = scores(matrix, coef)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        error = exp / exp.sum(axis=1, keepdims=True)
        error[np.arange(len(y)), y] -= 1
        for c in range(len(names)):
            gradient = np.bincount(idx, weights=values * error[owner, c], minlength=width)
            momentum[:, c] *= .8
            momentum[:, c] += gradient / len(y) + 0.0001 * coef[:, c]
        coef -= (60 / (1 + step / 10)) * momentum
    return names, coef


def fit(rows):
    weights = vocabulary(rows)
    matrix = sparse(rows, weights)
    labels = [n for n, _ in rows]
    names, language = optimize(matrix, labels, len(weights))
    groups, direct = optimize(matrix, [SAMPLES[n][0] for n in labels], len(weights))
    return dict(names=names, language=language, groups=groups, direct=direct, weights=weights)


def save(path, model):
    np.savez_compressed(path, **{k: v for k, v in model.items() if k != 'weights'},
                        weights=json.dumps(model['weights'], ensure_ascii=False))


def load(path=PATH):
    with np.load(path, allow_pickle=False) as data:
        model = {k: data[k] for k in ('names', 'groups', 'language', 'direct')}
        model['weights'] = json.loads(data['weights'].item())
    model['lookup'] = {k: i for i, k in enumerate(model['weights'])}
    model['algorithm'] = 'linear'
    return model


def predict_both(text, model):
    if sum(c.isalpha() for c in text) < 3:
        return None, None
    v = vector(features(text), model['weights'])
    if not v:
        return None, None
    idx = [model['lookup'][k] for k in v]
    values = np.array(list(v.values()), dtype='f')
    name = str(model['names'][np.argmax(values @ model['language'][idx])])
    group = str(model['groups'][np.argmax(values @ model['direct'][idx])])
    return (name, SAMPLES[name][0]), group


def benchmark(model, rows):
    direct = []
    confusion = {}

    def predict(text, model):
        mapped, group = predict_both(text, model)
        direct.append(group)
        return mapped

    report = evaluate(model, rows, predict)
    correct = 0
    for (name, _), prediction in zip(rows, direct, strict=True):
        actual = SAMPLES[name][0]
        correct += actual == prediction
        confusion.setdefault(actual, Counter())[prediction or 'Не определена'] += 1
    report['direct_group_accuracy'] = correct / len(rows)
    report['direct_confusion'] = confusion
    return report


if __name__ == '__main__':
    from compare import read
    save(PATH, fit(read('train')))
    model = load()
    rows = read('test')
    report = {}
    for size in (10, 30, None):
        result = benchmark(model, [(name, text[:size]) for name, text in rows])
        report[str(size or 'full')] = result
        print(size, result['group_accuracy'], result['direct_group_accuracy'], flush=True)
    (ROOT / 'linear_metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                              encoding='utf8')
