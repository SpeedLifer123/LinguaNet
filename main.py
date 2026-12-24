# Тема ВКР — Разработка интеллектуальной системы определения языковой группы текста
"""Демонстрационный классификатор по символьным n-граммам."""
from collections import Counter
from math import isfinite, log, sqrt
from unicodedata import normalize
import argparse
import gzip
import csv
import json
from pathlib import Path
from random import Random
from unicodedata import category

# Для деморежима достаточно одного образца на язык. Обученные модели эти тексты не используют.
SAMPLES = {
    "Английский": ("Германские", "The weather is good today and we are going to the park. This is a new book about our world. I like reading with my friends. Hello how are you?"),
    "Немецкий": ("Германские", "Das Wetter ist heute schön und wir gehen in den Park. Das ist ein neues Buch über die Welt. Ich lese gern mit meinen Freunden. Guten Tag wie geht es dir?"),
    "Испанский": ("Романские", "Hoy hace buen tiempo y vamos al parque. Este es un libro nuevo sobre el mundo. Me gusta leer con mis amigos. Hola cómo estás buenos días gracias por la ayuda."),
    "Французский": ("Романские", "Il fait beau aujourd’hui et nous allons au parc. C’est un nouveau livre sur le monde. J’aime lire avec mes amis. Bonjour comment allez vous merci beaucoup pour votre aide."),
    "Португальский": ("Романские", "Hoje o tempo está bom e vamos ao parque. Este é um livro novo sobre o mundo. Eu gosto de ler com meus amigos. Olá como você está muito obrigado pela atenção."),
    "Индонезийский": ("Малайско-полинезийские", "Hari ini cuaca cerah dan kami pergi ke taman. Ini adalah buku baru tentang dunia. Saya suka membaca bersama teman saya. Selamat pagi apa kabar terima kasih banyak."),
    "Русский": ("Славянские", "Сегодня хорошая погода и мы идём в парк. Это новая книга о мире. Я люблю читать с друзьями. Привет как дела спасибо большое."),
    "Китайский": ("Синитские", "今天天气很好我们一起去公园。这是一本关于世界的新书。我喜欢和朋友一起读书。你好谢谢大家中文学习中国语言。"),
    "Японский": ("Японские", "今日は天気がいいので公園に行きます。これは世界についての新しい本です。私は友達と本を読むのが好きです。こんにちは日本語ありがとう。"),
    "Корейский": ("Корейские", "오늘은 날씨가 좋아서 공원에 갑니다. 이것은 세계에 관한 새 책입니다. 저는 친구들과 책을 읽는 것을 좋아합니다. 안녕하세요 감사합니다 한국어."),
    "Хинди": ("Индоарийские", "आज मौसम अच्छा है और हम पार्क जा रहे हैं। यह दुनिया के बारे में एक नई किताब है। मुझे दोस्तों के साथ पढ़ना पसंद है। नमस्ते आप कैसे हैं।"),
    "Арабский": ("Семитские", "الطقس جميل اليوم ونحن نذهب إلى الحديقة. هذا كتاب جديد عن العالم. أحب القراءة مع أصدقائي. مرحبا كيف حالك شكرا جزيلا اللغة العربية."),
}


def features(text):
    # Сохраняем диакритику, а разделители заменяем пробелами, чтобы
    # символьные n-граммы не пересекали границы слов.
    normalized = normalize('NFC', text).casefold()
    letters = ''.join(
        char if char.isalpha() or category(char).startswith('M') else ' '
        for char in normalized
    )
    counts = Counter()
    for word in letters.split():
        padded = ' ' + word + ' '
        for n in range(1, 5):
            counts.update(padded[i:i+n] for i in range(len(padded)-n+1)
                          if padded[i:i+n] != ' ')
    return counts


CODES = {
    'en': 'Английский', 'de': 'Немецкий', 'es': 'Испанский',
    'fr': 'Французский', 'pt': 'Португальский', 'id': 'Индонезийский',
    'ru': 'Русский', 'zh': 'Китайский', 'ja': 'Японский',
    'ko': 'Корейский', 'hi': 'Хинди', 'ar': 'Арабский',
}


def vector(counts, weights):
    weighted = {
        gram: (1 + log(count)) * weights[gram]
        for gram, count in counts.items() if gram in weights
    }
    norm = sqrt(sum(value * value for value in weighted.values()))
    if not norm:
        return {}
    return {gram: value / norm for gram, value in weighted.items()}


def count_by_language(rows):
    counts = {}
    for language, text in rows:
        counts.setdefault(language, Counter()).update(features(text))
    return counts


def train(rows, min_count=1):
    docs = count_by_language(rows)
    if len(docs) < 2:
        raise ValueError('Нужно минимум два языка')
    freq = Counter(key for doc in docs.values() for key, n in doc.items() if n >= min_count)
    weights = {k: 1 + log(len(docs) / n) for k, n in freq.items()}
    if any(weights.keys().isdisjoint(doc) for doc in docs.values()):
        raise ValueError('После фильтрации нет признаков для одного из языков. Уменьшите min_count.')
    return dict(version=1, weights=weights,
                profiles={name: vector(doc, weights) for name, doc in docs.items()})


DEMO = train((name, sample) for name, (_, sample) in SAMPLES.items())


def fit_bayes(rows):
    counts = count_by_language(rows)
    if len(counts) < 2 or not all(counts.values()):
        raise ValueError('Для Байеса нужны хотя бы два языка с непустыми признаками')
    vocabulary = set().union(*(c.keys() for c in counts.values()))
    totals = {name: log(sum(c.values()) + len(vocabulary)) for name, c in counts.items()}
    return dict(version=1, counts=counts, totals=totals, algorithm='bayes')


def predict_bayes(text, model):
    counts, totals = model['counts'], model['totals']
    if sum(c.isalpha() for c in text) < 3:
        return None
    query = {
        gram: count for gram, count in features(text).items()
        if any(gram in profile for profile in counts.values())
    }
    if not query:
        return None
    # При сглаживании Лапласа к частоте добавляется единица.
    # Логарифм знаменателя хранится в модели отдельно для каждого языка.
    scores = {}
    for language, profile in counts.items():
        scores[language] = sum(
            count * (log(1 + profile.get(gram, 0)) - totals[language])
            for gram, count in query.items()
        )
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    if scores[first] - scores[second] < 1:
        return None
    return first, SAMPLES[first][0]


def classify(text, model=DEMO):
    algorithm = model.get('algorithm')
    if algorithm == 'open':
        from open_set import predict
        return predict(text, model)
    if algorithm == 'linear':
        from linear import predict_both
        return predict_both(text, model)[0]
    if algorithm == 'charcnn':
        from charcnn import predict
        return predict(text, model)
    if algorithm == 'bayes':
        return predict_bayes(text, model)
    if sum(c.isalpha() for c in text) < 3:
        return None
    query = vector(features(text), model['weights'])
    scores = {name: sum(profile.get(k, 0) * x for k, x in query.items())
              for name, profile in model['profiles'].items()}
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    if scores[first] < 0.06 or scores[first] - scores[second] < 0.015:
        return None
    return first, SAMPLES[first][0]


def split_data(path, seed=42):
    from audit import read_records, ISSUES
    groups, seen = {}, {}
    for row, issue in read_records(path):
        if issue:
            raise ValueError(f'Запись {row.number} — {ISSUES[issue]}')
        if row.key in seen:
            if seen[row.key] != row.name:
                raise ValueError(f'Разные языки у одного текста в записи {row.number}')
            continue
        seen[row.key] = row.name
        groups.setdefault(row.name, []).append((row.name, row.text))
    if not groups:
        raise ValueError('В файле нет данных для обучения')
    rng = Random(seed)
    training, testing = [], []
    for name, rows in groups.items():
        if len(rows) < 2:
            raise ValueError(f'{name} — нужно минимум два разных текста')
        rng.shuffle(rows)
        cut = max(1, round(len(rows) * 0.2))
        testing.extend(rows[:cut])
        training.extend(rows[cut:])
    return training, testing


def evaluate(model, rows, predict=classify):
    languages = groups = unknown = 0
    confusion = {}
    n = 0
    for name, text in rows:
        n += 1
        prediction = predict(text, model)
        actual = prediction[0] if prediction else 'Не определён'
        confusion.setdefault(name, Counter())[actual] += 1
        if prediction is None:
            unknown += 1
        else:
            languages += actual == name
            groups += prediction[1] == SAMPLES[name][0]
    if not n:
        raise ValueError('Нет контрольных примеров')
    return dict(n=n, language_accuracy=languages / n,
                group_accuracy=groups / n, unknown=unknown, confusion=confusion)


MODEL_PATH = Path(__file__).resolve().parent / 'model1.json.gz'


def validate_profile(model):
    profiles = model.get('profiles')
    if not isinstance(profiles, dict) or len(profiles) < 2 or not set(profiles) <= SAMPLES.keys():
        raise ValueError('Нужна модель TF-IDF с поддерживаемыми языками')
    if model.get('algorithm') or not isinstance(model.get('weights'), dict):
        raise ValueError('Некорректный формат весов')
    # Веса IDF ограничены формулой 1 + ln(N / df), профили нормированы.
    for table in [model['weights'], *profiles.values()]:
        limit = 1 + log(len(profiles)) if table is model['weights'] else 1.0
        if not isinstance(table, dict) or not table or not all(
                type(v) in (float, int) and 0 <= v <= limit + 1e-12 and isfinite(v)
                for v in table.values()):
            raise ValueError('Некорректные веса модели')
    for profile in profiles.values():
        if not profile.keys() <= model['weights'].keys() or not any(profile.values()):
            raise ValueError('Профиль не соответствует словарю признаков')


def load_model(path=None):
    from zipfile import BadZipFile
    from zlib import error as CompressionError
    try:
        return _read_model(path)
    except (EOFError, BadZipFile, gzip.BadGzipFile, CompressionError) as error:
        raise ValueError('Файл модели повреждён или загружен не полностью') from error


def _read_model(path=None):
    if path is None:
        bayes = MODEL_PATH.with_name('model2.json.gz')
        if bayes.exists():
            return load_model(bayes)
        if not MODEL_PATH.exists():
            return DEMO
        path = MODEL_PATH
    path = Path(path)
    if path.suffix.lower() == '.npz':
        import numpy as np
        with np.load(path, allow_pickle=False) as archive:
            if 'direct' in archive:
                from linear import load
                return load(path)
        from charcnn import load
        return load(path)
    opener = gzip.open if path.suffix.lower() == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig') as stream:
        model = json.load(stream)
    if (not isinstance(model, dict) or type(model.get('version')) is not int
            or model['version'] != 1 or model.get('algorithm') not in (None, 'bayes', 'open')):
        raise ValueError('Неизвестный формат модели')
    if model.get('algorithm') is None:
        validate_profile(model)
    elif model['algorithm'] == 'bayes':
        validate_bayes(model)
    return model


def validate_bayes(model):
    counts = model.get('counts')
    totals = model.get('totals')
    if not isinstance(counts, dict) or not isinstance(totals, dict):
        raise ValueError('У модели Байеса нет таблиц частот или нормировки')
    if len(counts) < 2 or counts.keys() != totals.keys() or not counts.keys() <= SAMPLES.keys():
        raise ValueError('Несогласованные классы байесовской модели')
    for language, profile in counts.items():
        if not isinstance(profile, dict) or not profile:
            raise ValueError(f'Пустой профиль языка — {language}')
        if any(type(n) is not int or n <= 0 for n in profile.values()):
            raise ValueError(f'Некорректные частоты — {language}')
        total = totals[language]
        if type(total) not in (int, float) or not 0 < total < float('inf'):
            raise ValueError(f'Некорректная нормировка — {language}')


def main():
    import sys
    if len(sys.argv) == 1:
        from app import launch
        launch()
        return
    parser = argparse.ArgumentParser(
        description='LinguaNet — определение языка и языковой группы',
        epilog='Без аргументов открывается окно приложения.')
    parser.add_argument('text', nargs='*', help='текст для анализа')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--train', type=Path, metavar='CSV', help='обучить TF-IDF на полях language и text')
    parser.add_argument('--model', type=Path, help='файл модели или новый JSON при обучении')
    modes.add_argument('--file', type=Path, metavar='TXT', help='прочитать текст UTF-8 из файла')
    parser.add_argument('--json', action='store_true', help='вывести прогноз в формате JSON')
    modes.add_argument('--languages', action='store_true', help='показать коды языков и группы')
    modes.add_argument('--batch', nargs=2, type=Path, metavar=('INPUT', 'OUTPUT'), help='классифицировать CSV')
    modes.add_argument('--compare', nargs=2, type=Path, metavar=('INPUT', 'OUTPUT'), help='сравнить модели на трёх длинах')
    args = parser.parse_args()
    try:
        if args.languages:
            if args.text or args.model:
                parser.error('Для справочника модель и текст не нужны')
            entries = [dict(code=code, language=name, group=SAMPLES[name][0])
                       for code, name in CODES.items()]
            if args.json:
                print(json.dumps(entries, ensure_ascii=False))
            else:
                for entry in entries:
                    print(*entry.values(), sep='\t')
            return
        if args.train:
            if args.text:
                parser.error('При обучении передайте только CSV и путь для сохранения модели')
            path = args.model or Path('model.json')
            if path.resolve() == args.train.resolve() or path.suffix.lower() != '.json':
                parser.error('Для модели нужен отдельный файл JSON')
            if path.exists():
                parser.error('Файл модели уже существует. Выберите другое имя.')
            training, testing = split_data(args.train)
            model = train(training)
            report = evaluate(model, testing)
            with path.open('x', encoding='utf8') as stream:
                json.dump(model, stream, ensure_ascii=False)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return
        if args.compare:
            if args.model or args.text:
                parser.error('Сравнение использует все доступные модели и размеченный CSV')
            from experiments import compare_files
            rows = compare_files(*args.compare, by_length=True)
            print(json.dumps(rows, ensure_ascii=False) if args.json else f'Сохранено результатов — {len(rows)}')
            return
        model = load_model(args.model)
        if args.batch:
            if args.text:
                parser.error('Для пакетного режима укажите два пути CSV')
            from experiments import export_predictions
            count = export_predictions(*args.batch, model)
            print(json.dumps({'n': count}) if args.json else f'Обработано записей — {count}')
            return
        if args.file:
            if args.text:
                parser.error('Выберите текст или файл TXT')
            text = args.file.read_text(encoding='utf-8-sig')
        elif args.text:
            text = ' '.join(args.text)
        elif sys.stdin.isatty():
            try:
                text = input('Введите текст: ')
            except EOFError:
                parser.error('Нет текста для анализа')
        else:
            text = sys.stdin.read()
        result = classify(text, model)
        if args.json:
            name, group = result or (None, None)
            print(json.dumps(dict(language=name, group=group), ensure_ascii=False))
        else:
            print(' · '.join(result) if result else 'Недостаточно данных для определения языка')
    except (OSError, ValueError, csv.Error, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
