# Тема ВКР — Разработка интеллектуальной системы определения языковой группы текста
"""Символьная сеть со свёрткой по тройкам символов и усреднением по тексту."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import json
from pathlib import Path
from collections import Counter
from unicodedata import normalize, category
import numpy as np
from main import SAMPLES, evaluate

PATH = Path(__file__).resolve().parent / 'model3.npz'
NAMES = tuple(SAMPLES)


def clean(text):
    text = normalize('NFC', text.casefold())
    return ' '.join(''.join(c if c.isalpha() or category(c).startswith('M')
                            else ' ' for c in text).split())


def encode(text, vocab):
    return [vocab.get(c, 1) for c in clean(text)]


def batch(sequences):
    x = np.zeros((len(sequences), max(map(len, sequences)) + 2), dtype=np.int32)
    for i, seq in enumerate(sequences):
        x[i, 1:len(seq)+1] = seq
    return x


def forward(x, params):
    emb, kernel, bias, output, intercept = params
    mask = (x[:, 1:-1] != 0).astype('f')
    scale = mask / np.maximum(mask.sum(axis=1, keepdims=True), 1)
    ids = np.lib.stride_tricks.sliding_window_view(x, 3, axis=1)
    windows = emb[ids].reshape(-1, kernel.shape[0])
    hidden = np.maximum(windows @ kernel + bias, 0)
    pooled = np.einsum('bt,btf->bf', scale, hidden.reshape(*mask.shape, -1))
    return pooled @ output + intercept, (ids, windows, hidden, scale, pooled)


def gradients(x, labels, params):
    logits, (ids, windows, hidden, scale, pooled) = forward(x, params)
    # Сдвиг логитов предотвращает переполнение exp и не меняет softmax.
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    loss = -np.log(prob[np.arange(len(x)), labels]).mean()
    prob[np.arange(len(x)), labels] -= 1
    prob /= len(x)
    emb, kernel, _, output, _ = params
    delta = (scale[:, :, None] * (prob @ output.T)[:, None, :]).reshape(hidden.shape)
    delta *= hidden > 0
    embedding_grad = np.zeros_like(emb)
    # Один символ встречается во многих окнах. Складываем все его производные.
    np.add.at(embedding_grad, ids.ravel(), (delta @ kernel.T).reshape(-1, emb.shape[1]))
    embedding_grad[0] = 0  # Нулевой индекс зарезервирован для заполнения.
    return loss, [embedding_grad, windows.T @ delta, delta.sum(0), pooled.T @ prob, prob.sum(0)]


def save(path, vocab, params):
    np.savez_compressed(path, vocab=json.dumps(vocab), names=NAMES, **{
        f'p{i}': p for i, p in enumerate(params)})


def load(path=PATH):
    with np.load(path, allow_pickle=False) as data:
        if tuple(data['names']) != NAMES:
            raise ValueError('Несовместимый список языков')
        return dict(algorithm='charcnn', vocab=json.loads(data['vocab'].item()),
                    params=[data[f'p{i}'] for i in range(5)])


def predict(text, model):
    seq = encode(text, model['vocab'])
    if sum(c.isalpha() for c in text) < 3 or not any(i > 1 for i in seq):
        return None
    logits, _ = forward(batch([seq[:1024]]), model['params'])
    name = NAMES[int(logits.argmax())]
    return name, SAMPLES[name][0]


def fit(rows, epochs=16, mixed=False, path=PATH):
    rng = np.random.default_rng(42)
    order = rng.permutation(len(rows))
    cut = len(rows) // 10
    valid = [rows[i] for i in order[:cut]]
    training = [rows[i] for i in order[cut:]]
    counts = Counter(c for _, text in training for c in clean(text))
    vocab = {c: i for i, (c, _) in enumerate(counts.most_common(6000), 2)}
    seqs = [encode(t, vocab) for _, t in training]
    y = np.array([NAMES.index(n) for n, _ in training])
    params = [rng.normal(0, .22, (len(vocab)+2, 16)).astype('f'),
              rng.normal(0, .2, (48, 64)).astype('f'), np.zeros(64, 'f'),
              rng.normal(0, .15, (64, len(NAMES))).astype('f'), np.zeros(len(NAMES), 'f')]
    params[0][0] = 0
    m, v = ([np.zeros_like(p) for p in params] for _ in range(2))
    step, best, history = 0, -1, []
    for epoch in range(epochs):
        indices = rng.permutation(len(y))
        losses = []
        for start in range(0, len(y), 64):
            idx = indices[start:start+64]
            samples = []
            # Длина общая для пакета, чтобы не расходовать память на заполнители.
            length = (10, 30, 64, 128)[start // 64 % 4] if mixed else 128
            for i in idx:
                seq = seqs[i]
                pos = rng.integers(max(1, len(seq)-length+1))
                samples.append(seq[pos:pos+length])
            loss, grads = gradients(batch(samples), y[idx], params)
            losses.append(float(loss))
            step += 1
            lr = .008 * (1 - .75 * epoch / epochs)
            for p, g, a, b in zip(params, grads, m, v):
                a *= .9
                a += .1 * g
                b *= .999
                b += .001 * g**2
                p -= lr * (a / (1-.9**step)) / (np.sqrt(b / (1-.999**step)) + 1e-8)
        model = dict(vocab=vocab, params=params)
        score = evaluate(model, valid, predict)['language_accuracy']
        history.append(dict(epoch=epoch+1, loss=float(np.mean(losses)), validation=score))
        print(history[-1], flush=True)
        if score > best:
            best = score
            save(path, vocab, params)
    return history


if __name__ == '__main__':
    from compare import read
    import sys
    from time import perf_counter
    mixed = '--mixed' in sys.argv
    path = PATH.with_name('model5.npz') if mixed else PATH
    begin = perf_counter()
    history = fit(read('train'), mixed=mixed, path=path)
    print('Время обучения, с', round(perf_counter()-begin, 2))
    model = load(path)
    report = dict(history=history)
    rows = read('test')
    for size in (10, 30, None):
        result = evaluate(model, [(name, text[:size]) for name, text in rows], predict)
        report[str(size or 'full')] = result
        print(size, result['group_accuracy'], flush=True)
    Path('mixed_metrics.json' if mixed else 'cnn_metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
