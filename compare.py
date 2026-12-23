# Тема ВКР — Разработка интеллектуальной системы определения языковой группы текста
from pathlib import Path
import csv
import json
import gzip
from main import fit_bayes, evaluate, load_model


def read(split):
    with open(f'data/wili/{split}.csv', encoding='utf8', newline='') as f:
        return [(r['language'], r['text']) for r in csv.DictReader(f)]


if __name__ == '__main__':
    model = fit_bayes(read('train'))
    path = Path('model2.json.gz')
    with gzip.open(path, 'wt', encoding='utf8', compresslevel=3) as f:
        json.dump(model, f, ensure_ascii=False)
    model = load_model(path)
    rows = read('test')
    report = {}
    for size in (10, 30, None):
        result = evaluate(model, [(name, text[:size]) for name, text in rows])
        report[str(size or 'full')] = result
        print(size, result['group_accuracy'], result['unknown'], flush=True)
    Path('bayes_metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')

