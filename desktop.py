"""Меню приложения, работа с файлами и запуск фоновых задач."""
import csv
import json
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from main import train, evaluate, split_data, load_model
from experiments import export_predictions


BG = '#101216'
PANEL = '#191d23'
FIELD = '#0c0f13'
LINE = '#343b45'
TEXT = '#e6ecf2'
MUTED = '#a0adbb'
ACCENT = '#51dfcc'
HOVER = '#26323a'
GLOW = '#173c3c'
WARN = '#f3bd72'


def dark_caption(window):
    """На старых версиях Windows остаётся стандартная рамка."""
    if window.tk.call('tk', 'windowingsystem') != 'win32':
        return
    import ctypes
    from ctypes import wintypes

    def apply():
        if not window.winfo_exists():
            return
        try:
            handle = wintypes.HWND(int(window.wm_frame(), 0))
            enabled = wintypes.BOOL(True)
            set_attribute = ctypes.windll.dwmapi.DwmSetWindowAttribute
            for attribute in (20, 19):
                if set_attribute(handle, attribute, ctypes.byref(enabled), ctypes.sizeof(enabled)) == 0:
                    break
        except (AttributeError, OSError, ValueError, tk.TclError):
            return

    window.after_idle(apply)


def apply_theme(root):
    dark_caption(root)
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('.', background=BG, foreground=TEXT, font=('Segoe UI', 10),
                    bordercolor=LINE, lightcolor=BG, darkcolor=BG, focuscolor=ACCENT)
    style.configure('TCombobox', padding=(9, 6), fieldbackground=PANEL,
                    background=PANEL, arrowcolor=ACCENT, arrowsize=14,
                    lightcolor=PANEL, darkcolor=PANEL, bordercolor=LINE)
    style.map('TCombobox', fieldbackground=[('readonly', PANEL)],
              foreground=[('readonly', TEXT)], selectbackground=[('readonly', PANEL)],
              selectforeground=[('readonly', TEXT)], background=[('active', HOVER)],
              bordercolor=[('focus', ACCENT), ('active', ACCENT)])
    for key, value in {'background': PANEL, 'foreground': TEXT, 'selectBackground': GLOW,
                       'selectForeground': ACCENT, 'font': '{Segoe UI} 11'}.items():
        root.option_add('*TCombobox*Listbox.' + key, value)
    style.configure('TButton', background=PANEL, padding=(14, 7), lightcolor=PANEL,
                    darkcolor=PANEL, bordercolor=LINE, font=('Segoe UI', 10, 'bold'))
    style.map('TButton', background=[('pressed', GLOW), ('active', HOVER)],
              bordercolor=[('focus', ACCENT), ('active', ACCENT)])
    style.configure('Primary.TButton', background=ACCENT, foreground=FIELD, bordercolor=ACCENT,
                    lightcolor=ACCENT, darkcolor=ACCENT, focuscolor=FIELD)
    style.map('Primary.TButton', background=[('pressed', '#39bbaa'), ('active', '#83f1df')])
    style.configure('Vertical.TScrollbar', troughcolor=FIELD, background=LINE,
                    bordercolor=FIELD, darkcolor=LINE, lightcolor=LINE, arrowsize=12,
                    arrowcolor=MUTED)
    style.map('Vertical.TScrollbar', background=[('active', MUTED)])


def train_file(path):
    training, testing = split_data(path)
    model = train(training)
    report = evaluate(model, testing)
    report['training_n'] = len(training)
    return model, report


def save_profile(path, model):
    if 'profiles' not in model:
        raise ValueError('Для экспорта выберите обученный профиль TF-IDF')
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(model, stream, ensure_ascii=False)


def import_profile(path):
    model = load_model(path)
    if model.get('algorithm') is not None:
        raise ValueError('Для импорта выберите профиль TF-IDF')
    return model


def error_message(error):
    if isinstance(error, FileExistsError):
        return 'Файл или папка уже существует. Выберите новое имя.'
    if isinstance(error, UnicodeDecodeError):
        return 'Не удалось прочитать файл. Сохраните его в кодировке UTF-8.'
    if isinstance(error, json.JSONDecodeError):
        return f'Некорректный JSON. Строка {error.lineno}, столбец {error.colno}.'
    if isinstance(error, PermissionError):
        return 'Нет доступа к файлу. Закройте его в других программах или выберите другую папку.'
    if isinstance(error, FileNotFoundError):
        return 'Файл или папка не найдены. Проверьте выбранный путь.'
    return str(error)


def length_table(records, metric):
    from experiments import LENGTHS
    table = {}
    for entry in records:
        table.setdefault(entry['model'], {})[entry['length']] = entry[metric]
    # Сравниваем исходные значения до округления для вывода в окне.
    best = min if metric == 'unknown' else max
    leaders = {key: best(row[key] for row in table.values()) for key in LENGTHS}
    return table, leaders


def show_lengths(root, records, target):
    window = tk.Toplevel(root)
    window.title('LinguaNet · Длина текста')
    dark_caption(window)
    window.configure(bg=BG)
    window.minsize(630, 540)
    window.transient(root)
    panel = ttk.Frame(window, padding=20)
    panel.pack(fill='both', expand=True)
    ttk.Label(panel, text='Сравнение моделей', font=('Segoe UI', 16, 'bold')).pack(anchor='w')
    ttk.Label(panel, text=f"Контрольных записей — {records[0]['n']}  ·  Выгрузка — {Path(target).name}",
              wraplength=560).pack(anchor='w', pady=(3, 14))
    metrics = {'Точность группы': 'group_accuracy', 'Macro-F1 по группам': 'macro_f1',
               'Число отказов': 'unknown'}
    selector = ttk.Combobox(panel, values=list(metrics), state='readonly', width=25)
    selector.current(0)
    selector.pack(anchor='w')
    grid = ttk.Frame(panel)
    grid.pack(fill='x', pady=12)
    note = ttk.Label(panel, wraplength=560)
    note.pack(anchor='w')
    ttk.Button(panel, text='Закрыть', command=window.destroy).pack(anchor='e', pady=(12, 0))

    def render(event=None):
        for widget in grid.winfo_children():
            widget.destroy()
        metric = metrics[selector.get()]
        table, leaders = length_table(records, metric)
        for col, title in enumerate(('Метод', '10 символов', '30 символов', 'Весь текст')):
            grid.columnconfigure(col, weight=1)
            tk.Label(grid, text=title, bg=LINE, fg=TEXT, anchor='w' if not col else 'e',
                     padx=12, pady=7, font=('Segoe UI', 10, 'bold')).grid(row=0, column=col, sticky='ew')
        for i, (name, row) in enumerate(table.items(), 1):
            bg = PANEL if i % 2 else FIELD
            tk.Label(grid, text=name, bg=bg, fg=TEXT, padx=12, pady=6,
                     anchor='w', font=('Segoe UI', 10)).grid(row=i, column=0, sticky='ew')
            for col, (key, top) in enumerate(leaders.items(), 1):
                value = row[key]
                text = str(value) if metric == 'unknown' else f'{value:.2%}'.replace('.', ',')
                tk.Label(grid, text=text, padx=12, pady=6, anchor='e',
                         bg=GLOW if value == top else bg, fg=ACCENT if value == top else TEXT,
                         font=('Segoe UI', 10, 'bold' if value == top else 'normal')).grid(
                             row=i, column=col, sticky='ew')
        note.config(text={
            'unknown': 'Выделено меньшее число отказов. Ошибочные ответы сюда не входят.',
            'group_accuracy': 'Выделена наибольшая доля верных ответов. Отказы считаются ошибками.',
            'macro_f1': 'Показано среднее F1 по группам контрольной выборки. Каждая группа имеет одинаковый вес.'
        }[metric])

    selector.bind('<<ComboboxSelected>>', render)
    render()


def install(root, selector, current, register, box, analyze, nav):
    buttons = []
    tasks = Queue()
    busy = False

    def close_window():
        if busy:
            messagebox.showinfo('LinguaNet', 'Дождитесь окончания обработки перед закрытием.', parent=root)
            return
        root.destroy()

    root.protocol('WM_DELETE_WINDOW', close_window)

    def set_busy(value):
        nonlocal busy
        busy = value
        for button in buttons:
            button.configure(state='disabled' if value else 'normal')
        root.title('LinguaNet  ·  Обработка…' if value else 'LinguaNet')

    def poll():
        try:
            done, result = tasks.get_nowait()
        except Empty:
            root.after(100, poll)
            return
        set_busy(False)
        if done is None:
            detail = error_message(result)
            messagebox.showerror('LinguaNet', detail, parent=root)
        else:
            done(result)

    def run(job, done):
        if busy:
            messagebox.showinfo('LinguaNet', 'Дождитесь завершения операции')
            return
        def worker():
            try:
                tasks.put((done, job()))
            except Exception as error:
                tasks.put((None, error))
        set_busy(True)
        Thread(target=worker, daemon=True).start()
        root.after(100, poll)

    tables = [('Таблицы CSV и TSV', '*.csv *.tsv'), ('Все файлы', '*.*')]

    def choose(ext, save=False, title=None):
        dialog = filedialog.asksaveasfilename if save else filedialog.askopenfilename
        return dialog(parent=root, title=title or ('Сохранить новый файл' if save else 'Открыть файл'),
                      defaultextension='.' + ext,
                      filetypes=tables if ext == 'csv' and not save else [(ext.upper(), '*.' + ext)])

    def open_text():
        path = choose('txt')
        if path:
            def display(text):
                box.delete('1.0', 'end')
                box.insert('1.0', text)
                box.edit_reset()
                box.mark_set('insert', '1.0')
                box.see('1.0')
                analyze()
            run(lambda: Path(path).read_text(encoding='utf-8-sig'), display)

    def save_text():
        text = box.get('1.0', 'end-1c')
        path = choose('txt', True)
        if path:
            def write():
                with open(path, 'x', encoding='utf8') as f:
                    f.write(text)
            run(write, lambda _: None)

    def training():
        path = choose('csv')
        if path:
            def ready(result):
                model, report = result
                register(model)
                messagebox.showinfo('Обучение TF-IDF',
                    f"Обучающих примеров — {report['training_n']}\n"
                    f"Отказов на контроле — {report['unknown']}\n"
                    f"Контрольных примеров — {report['n']}\n"
                    f"Точность языка — {report['language_accuracy']:.2%}\n"
                    f"Точность группы — {report['group_accuracy']:.2%}\n"
                    "Для сохранения выберите «Модель → Сохранить TF-IDF».")
            run(lambda: train_file(path), ready)

    def save():
        model = current()
        if 'profiles' not in model:
            messagebox.showinfo('LinguaNet', 'Сначала обучите или выберите TF-IDF')
            return
        path = choose('json', True)
        if path:
            run(lambda: save_profile(path, model), lambda _: messagebox.showinfo(
                'LinguaNet', 'Модель сохранена'))

    def load():
        path = choose('json')
        if path:
            run(lambda: import_profile(path), register)

    def batch():
        source = choose('csv', title='Тексты для анализа — CSV со столбцом text')
        if source:
            target = choose('csv', True, 'Сохранить прогнозы в новый CSV')
            if target:
                model = current()
                def ready(counts):
                    total, rejected = counts
                    messagebox.showinfo('Обработка CSV',
                                        f'Всего записей — {total}\nОпределено — {total - rejected}\n'
                                        f'Отказов — {rejected}', parent=root)
                run(lambda: export_predictions(source, target, model, with_counts=True), ready)

    def split():
        from experiments import save_split
        source = choose('csv')
        if source:
            folder = filedialog.askdirectory(parent=root, title='Папка для LinguaNet-split')
            if folder:
                run(lambda: save_split(source, folder),
                    lambda n: messagebox.showinfo('LinguaNet', f'Обучение — {n[0]} • Контроль — {n[1]}'))

    def compare(by_length=False):
        from experiments import compare_files
        source = choose('csv', title='Контрольная выборка — CSV с полями language и text')
        if not source:
            return
        target = choose('csv', True, 'Сохранить сравнение в новый CSV')
        if target:
            custom = current() if selector.get() == 'Моя TF-IDF' else None
            def ready(rows):
                if by_length:
                    show_lengths(root, rows, target)
                    return
                lines = [f'{title} — {score:.2%}' for title, _, _, score, _ in rows]
                messagebox.showinfo('Точность группы на выбранном CSV', '\n'.join(lines))
            run(lambda: compare_files(source, target, custom, by_length=by_length), ready)

    def quality_report():
        from quality import assess
        source = choose('csv', title='Контрольная выборка со столбцами language и text')
        if not source:
            return
        target = choose('json', True, 'Сохранить показатели по языкам и группам')
        if not target:
            return
        model = current()
        title = selector.get()

        def ready(report):
            groups = report['groups']
            lines = [f"Модель — {title}", f"Проверено текстов — {groups['n']}",
                     f"Отказов — {groups['rejected']}",
                     f"Ошибок языка внутри верной группы — {report['within_group_errors']}"]
            for key, name in [('languages', 'Языки'), ('groups', 'Группы')]:
                stats = report[key]
                lines.extend(['', name, f"Доля верных ответов — {stats['accuracy']:.2%}",
                              f"Макро-F1 — {stats['macro_f1']:.2%}"])
                if stats['accepted_accuracy'] is not None:
                    lines.append(f"Среди определённых верно — {stats['accepted_accuracy']:.2%}")
                if stats['errors']:
                    error = stats['errors'][0]
                    lines.append(f"Частая ошибка — {error['expected']} → "
                                 f"{error['predicted']} ({error['count']})")
            messagebox.showinfo('Качество выбранной модели', '\n'.join(lines), parent=root)

        run(lambda: assess(source, target, model, title), ready)

    def inspect_errors():
        from diagnostics import inspect_file
        popup = tk.Toplevel(root)
        dark_caption(popup)
        popup.configure(bg=BG)
        popup.title('Разбор ошибок')
        popup.transient(root)
        popup.resizable(False, False)
        panel = ttk.Frame(popup, padding=18)
        panel.pack(fill='both', expand=True)
        ttk.Label(panel, text='Первый и второй методы').pack(anchor='w')
        pairs = ttk.Combobox(panel, state='readonly', width=49, values=[
            'Исходная CNN и CNN с разными длинами',
            'Регрессия через язык и прямая регрессия'])
        pairs.current(0)
        pairs.pack(pady=(4, 12))
        ttk.Label(panel, text='Сколько символов учитывать').pack(anchor='w')
        length = ttk.Combobox(panel, state='readonly', width=49,
                              values=['Весь текст', 'Первые 10', 'Первые 30'])
        length.current(0)
        length.pack(pady=(4, 12))
        ttk.Label(panel, text='На входе нужен CSV со столбцами language и text.').pack(anchor='w')

        def start():
            kind = ('cnn', 'linear')[pairs.current()]
            size = (None, 10, 30)[length.current()]
            source = choose('csv')
            if not source:
                return
            target = choose('csv', True)
            if not target:
                return
            popup.destroy()

            def ready(stats):
                lines = [f"Проверено текстов — {stats['n']}",
                         f"Оба метода верны — {stats['both']}",
                         f"Верен только первый — {stats['left_only']}",
                         f"Верен только второй — {stats['right_only']}",
                         f"Ошиблись оба — {stats['neither']}",
                         f"Точность первого метода — {stats['left_accuracy']:.2%}",
                         f"Точность второго метода — {stats['right_accuracy']:.2%}",
                         f"Разница точности второго и первого — {stats['delta_pp']:+.2f} п. п.",
                         f"Точный тест Мак-Немара, p = {stats['p']:.4g}"]
                if stats['mistakes']:
                    lines.append('Частые ошибки второго метода')
                    for actual, predicted, count in stats['mistakes'][:3]:
                        lines.append(f'{actual} → {predicted}  ({count})')
                messagebox.showinfo('Результаты сравнения групп', '\n'.join(lines), parent=root)
            run(lambda: inspect_file(source, target, kind, size), ready)

        ttk.Button(panel, text='Выбрать данные и сохранить ошибки…',
                   command=start).pack(anchor='e', pady=(16, 0))

    def audit_files():
        from audit import export, ISSUES
        source = filedialog.askopenfilename(parent=root, title='Обучающие данные',
                                            filetypes=tables)
        if not source:
            return
        control = None
        if messagebox.askyesno('Проверка данных', 'Сравнить с отдельной контрольной выборкой?',
                               parent=root):
            control = filedialog.askopenfilename(parent=root, title='Контрольные данные',
                                                 filetypes=tables)
            if not control:
                return
        target = choose('json', True)
        if not target:
            return

        def ready(report):
            lines = []
            for part, title in [('train', 'Обучение'), ('test', 'Контроль')]:
                if part not in report:
                    continue
                section = report[part]
                lines.append(f"{title} — {section['unique']} уникальных из {section['total']}")
                for code, count in section['issues'].items():
                    lines.append(f'{ISSUES[code]} — {count}')
            if report['train']['insufficient']:
                lines.append('Только один уникальный текст — ' + ', '.join(report['train']['insufficient']))
            if not report['train']['can_split']:
                lines.append('Для обучения через меню нужны минимум два языка,')
                lines.append('по два разных текста на язык и корректная разметка.')
            if 'overlap' in report:
                cross = report['overlap']
                lines.append(f"Точные совпадения — {len(cross['exact'])}")
                for length, count in cross['matching_starts'].items():
                    lines.append(f'Совпадения первых {length} символов — {count}')
                if cross['conflicting_test_rows']:
                    lines.append(f"Разные метки у совпадающих текстов — {len(cross['conflicting_test_rows'])}")
                lines.append(f"Похожие пары — {len(cross['near'])}")
                lines.append(f"Затронуто контрольных записей — {len(cross['affected_test_rows'])}")
                if report['untested_languages']:
                    lines.append('Нет в контроле — ' + ', '.join(report['untested_languages']))
                if report['unseen_languages']:
                    lines.append('Нет в обучении — ' + ', '.join(report['unseen_languages']))
            lines.append('Номера записей сохранены в JSON.')
            messagebox.showinfo('Проверка данных', '\n'.join(lines), parent=root)
        run(lambda: export(source, control, target), ready)

    def shortcut(action):
        def handle(event):
            if not busy:
                action()
            return 'break'
        return handle

    root.bind('<Control-o>', shortcut(open_text))
    root.bind('<Control-s>', shortcut(save_text))

    for name, entries in [('Файл', [('Открыть текст…', open_text), ('Сохранить текст…', save_text),
                                     ('Обработать CSV…', batch)]),
                          ('Модель', [('Обучить TF-IDF на CSV…', training),
                                      ('Сохранить TF-IDF…', save), ('Загрузить TF-IDF…', load)]),
                          ('Эксперимент', [('Разделить и сохранить выборки…', split),
                                           ('Сравнить модели и сохранить CSV…', compare),
                                           ('Сравнить по длине текста…', lambda: compare(True)),
                                           ('Качество выбранной модели…', quality_report),
                                           ('Разбор ошибок…', inspect_errors),
                                           ('Проверить данные…', audit_files)])]:
        button = tk.Menubutton(nav, text=name, bg=PANEL, fg=TEXT, activebackground=HOVER,
                               activeforeground=ACCENT, font=('Segoe UI', 10), relief='flat',
                               borderwidth=0, padx=12, pady=7, cursor='hand2', takefocus=True,
                               highlightthickness=1, highlightbackground=PANEL, highlightcolor=ACCENT)
        button.pack(side='left')
        buttons.append(button)
        section = tk.Menu(button, tearoff=False, bg=PANEL, fg=TEXT, activebackground=GLOW,
                          activeforeground=ACCENT, font=('Segoe UI', 10))
        button.configure(menu=section)
        for title, fn in entries:
            keys = {open_text: 'Ctrl+O', save_text: 'Ctrl+S'}
            section.add_command(label=title, command=fn, accelerator=keys.get(fn, ''))
