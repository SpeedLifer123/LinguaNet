"""Aggregate saved confusion matrices without refitting on the test set."""
from collections import Counter
import json
from pathlib import Path
from main import SAMPLES, CODES

LATIN = {CODES[k] for k in ('en', 'de', 'fr', 'es', 'pt', 'id')}
FILES = {'TF-IDF': 'metrics.json', 'Байес': 'bayes_metrics.json',
         'Char-CNN': 'cnn_metrics.json', 'Регрессия': 'linear_metrics.json', 'CNN • фразы': 'mixed_metrics.json'}


def grouped(confusion, subset=None):
    matrix = {}
    for language, predictions in confusion.items():
        if subset is not None and language not in subset:
            continue
        row = matrix.setdefault(SAMPLES[language][0], Counter())
        for predicted, count in predictions.items():
            label = SAMPLES[predicted][0] if predicted in SAMPLES else 'Не определена'
            row[label] += count
    return matrix


def summary(matrix):
    rows = {}
    for label, row in matrix.items():
        tp = row.get(label, 0)
        support = sum(row.values())
        predicted = sum(r.get(label, 0) for r in matrix.values())
        rows[label] = dict(n=support, correct=tp, precision=tp / predicted if predicted else 0,
                           recall=tp / support, f1=2 * tp / (support + predicted))
    total = sum(v['n'] for v in rows.values())
    correct = sum(v['correct'] for v in rows.values())
    return dict(n=total, correct=correct, accuracy=correct / total,
                macro_f1=sum(r['f1'] for r in rows.values()) / len(rows), groups=rows)


def results():
    for name, file in FILES.items():
        report = json.loads(Path(file).read_text(encoding='utf8'))
        for size in ('10', '30', 'full'):
            case = report[size]
            all_groups = summary(grouped(case['confusion']))
            if abs(all_groups['accuracy'] - case['group_accuracy']) > 1e-10:
                raise ValueError(f'Несогласованные метрики {file}')
            latin = summary(grouped(case['confusion'], LATIN))
            yield name, size, all_groups, latin
            if 'direct_confusion' in case:
                matrix = case['direct_confusion']
                selected = {SAMPLES[n][0] for n in LATIN}
                if {n for n in SAMPLES if SAMPLES[n][0] in selected} != LATIN:
                    raise ValueError('Группы пересекаются с другими письменностями')
                yield 'Прямая регрессия', size, summary(matrix), summary(
                    {k: v for k, v in matrix.items() if k in selected})


if __name__ == '__main__':
    lines = ['# LinguaNet · Оценка моделей', '',
             'Доля верных ответов и макро-F1 по языковым группам. Отказы засчитаны как ошибки.',
             'В последнем столбце учтены английский, немецкий, французский, испанский, португальский и индонезийский. Подвыборка определяется меткой языка, без фильтрации отдельных символов.',
             '', '| Метод | Символов | Верно | Accuracy | Макро-F1 | Accuracy на латинице |',
             '|---|---:|---:|---:|---:|---:|']
    details = []
    for name, size, all_groups, latin in results():
        length = 'Абзац' if size == 'full' else size
        lines.append(f"| {name} | {length} | {all_groups['correct']} / {all_groups['n']} | "
                     f"{all_groups['accuracy']:.2%} | {all_groups['macro_f1']:.4f} | "
                     f"{latin['accuracy']:.2%} |")
        if size == 'full':
            details.extend(['', f'## {name} · абзацы', '',
                            '| Группа | Текстов | Ошибок | Точность | Полнота | F1 |',
                            '|---|---:|---:|---:|---:|---:|'])
            for label, g in sorted(all_groups['groups'].items()):
                details.append(f"| {label} | {g['n']} | {g['n'] - g['correct']} | "
                               f"{g['precision']:.3f} | {g['recall']:.3f} | {g['f1']:.3f} |")
    Path('EVALUATION.md').write_text('\n'.join(lines + details) + '\n', encoding='utf8')
