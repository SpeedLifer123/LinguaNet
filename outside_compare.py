"""Сравнение частоты ложного принятия текстов вне списка языков."""
from pathlib import Path
import json
from main import load_model, classify
from open_set import read, DEV, NOVEL, FRESH, run


def compare():
    rows = read('outside_test')
    models = {'initial': run(background=False), 'bayes': load_model('model2.json.gz'), 'open': load_model('model6.json.gz')}
    results = {}
    for trial, codes in [('calibration_languages', DEV), ('novel', NOVEL), ('fresh', FRESH)]:
        results[trial] = {}
        for length in (10, 30, None):
            values = {}
            for code in codes:
                texts = [text[:length] for name, text in rows if name == code]
                if not texts:
                    raise ValueError(f'Нет данных для {code}')
                values[code] = {'n': len(texts)}
                for name, model in models.items():
                    values[code][name] = sum(classify(text, model) is not None for text in texts)
            results[trial][str(length or 'full')] = values
            print(trial, length, {k:sum(v[k] for v in values.values()) for k in ('n','bayes','initial','open')},
                  flush=True)
    Path('outside_comparison.json').write_text(json.dumps(results, indent=2), encoding='utf8')


if __name__ == '__main__':
    compare()
