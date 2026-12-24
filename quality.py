"""Оценка выбранной модели по языкам и группам без сохранения текстов."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from experiments import labelled
from main import SAMPLES, evaluate


REJECT = 'Не определён'


def by_group(confusion, subset=None, *, reject=REJECT):
    grouped = defaultdict(Counter)
    for language, counts in confusion.items():
        if subset is not None and language not in subset:
            continue
        truth = SAMPLES[language][0]
        for prediction, count in counts.items():
            group = SAMPLES[prediction][0] if prediction in SAMPLES else reject
            grouped[truth][group] += count
    return grouped


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(confusion, *, reject=REJECT):
    """Макросредние считаются по классам, представленным в разметке."""
    totals = Counter()
    errors = Counter()
    correct = 0
    for truth, counts in confusion.items():
        totals.update(counts)
        correct += counts.get(truth, 0)
        for prediction, count in counts.items():
            if prediction not in (truth, reject):
                errors[truth, prediction] += count
    n = totals.total()
    if not n:
        raise ValueError('Нет контрольных примеров')
    accepted = n - totals[reject]
    classes = {}
    labels = (set(totals) | set(confusion)) - {reject}
    for label in sorted(labels):
        row = confusion.get(label, Counter())
        support = sum(row.values())
        hits = row.get(label, 0)
        rejected = row.get(reject, 0)
        predicted = totals[label]
        classes[label] = dict(
            support=support, predicted=predicted, correct=hits,
            false_positive=predicted - hits, false_negative=support - hits,
            rejected=rejected, coverage=ratio(support - rejected, support),
            precision=ratio(hits, predicted), recall=ratio(hits, support),
            f1=ratio(2 * hits, support + predicted))

    present = [item for item in classes.values() if item['support']]
    macro_f1 = sum(item['f1'] for item in present) / len(present)
    weighted_f1 = sum(item['support'] * item['f1'] for item in present) / n
    balanced = sum(item['recall'] for item in present) / len(present)
    mistakes = []
    for (truth, prediction), count in sorted(errors.items(), key=lambda pair: (-pair[1], pair[0])):
        support = classes[truth]['support']
        mistakes.append(dict(expected=truth, predicted=prediction, count=count,
                             share_of_class=count / support))
    return dict(n=n, accuracy=correct / n, coverage=accepted / n,
                accepted_accuracy=ratio(correct, accepted), rejected=totals[reject],
                balanced_accuracy=balanced, macro_f1=macro_f1, weighted_f1=weighted_f1,
                classes=classes, errors=mistakes, confusion=confusion)


def assess(source, target, model, title):
    if Path(target).exists():
        raise FileExistsError(target)
    matrix = evaluate(model, labelled(source))['confusion']
    languages = summarize(matrix)
    groups = summarize(by_group(matrix))
    within_group = sum(item['count'] for item in languages['errors']
                       if SAMPLES[item['expected']][0] == SAMPLES[item['predicted']][0])
    result = dict(model=title, languages=languages, groups=groups,
                  within_group_errors=within_group)
    data = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    with open(target, 'x', encoding='utf-8') as stream:
        stream.write(data)
    return result
