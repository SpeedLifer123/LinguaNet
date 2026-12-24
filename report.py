"""Сводка метрик по сохранённым матрицам ошибок."""
import json
from pathlib import Path
from main import SAMPLES, CODES
from quality import by_group, summarize

LATIN = {CODES[k] for k in ('en', 'de', 'fr', 'es', 'pt', 'id')}
FILES = {'TF-IDF': 'metrics.json', 'Байес': 'bayes_metrics.json',
         'Char-CNN': 'cnn_metrics.json', 'Регрессия': 'linear_metrics.json', 'CNN • фразы': 'mixed_metrics.json'}


GROUP_REJECT = 'Не определена'


def grouped(confusion, subset=None):
    return by_group(confusion, subset, reject=GROUP_REJECT)


def summary(matrix):
    stats = summarize(matrix, reject=GROUP_REJECT)
    groups = {}
    for label in matrix:
        row = stats['classes'][label]
        # В Markdown для класса без прогнозов выводится 0, в JSON остаётся null.
        groups[label] = dict(n=row['support'], correct=row['correct'],
                             precision=row['precision'] or 0,
                             recall=row['recall'], f1=row['f1'])
    return dict(n=stats['n'], correct=sum(row['correct'] for row in groups.values()),
                accuracy=stats['accuracy'], macro_f1=stats['macro_f1'], groups=groups)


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
