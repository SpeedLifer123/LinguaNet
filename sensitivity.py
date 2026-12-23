"""Проверка устойчивости результатов при исключении похожих примеров."""
import json
from pathlib import Path
from audit import audit, canonical
from experiments import FILES, labelled
from main import load_model, evaluate
from linear import benchmark


def filtered(train, test, affected, length):
    known = set()
    if length is not None:
        known = {canonical(text[:length]) for _, text in train}
        known.discard('')
    for number, (name, text) in enumerate(test, 1):
        if number in affected:
            continue
        fragment = text[:length]
        if canonical(fragment) not in known:
            yield name, fragment


def run():
    source = Path('data/wili/train.csv')
    control = Path('data/wili/test.csv')
    checked = audit(source, control)
    for part in ('train', 'test'):
        if checked[part]['issues']:
            raise ValueError(f'Проверьте записи в {part}')
    train = labelled(source)
    test = labelled(control)
    affected = set(checked['overlap']['affected_test_rows'])
    results = {}
    for length in (10, 30, None):
        rows = list(filtered(train, test, affected, length))
        if not rows:
            raise ValueError('После фильтрации не осталось примеров')
        metrics = {}
        # Результаты исходного закрытого эксперимента фиксируем отдельно.
        for title, filename in FILES.items():
            if title == 'С отказом':
                continue
            model = load_model(filename)
            if model.get('algorithm') == 'linear':
                scores = benchmark(model, rows)
                metrics['Прямая регрессия'] = scores['direct_group_accuracy']
            else:
                scores = evaluate(model, rows)
            metrics[title] = scores['group_accuracy']
        results[str(length or 'full')] = dict(n=len(rows), excluded=len(test)-len(rows),
                                               group_accuracy=metrics)
        print(length, len(rows), metrics, flush=True)
    for file, data in [('data_audit', checked), ('filtered_metrics', results)]:
        Path(file + '.json').write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                        encoding='utf8')


if __name__ == '__main__':
    run()
