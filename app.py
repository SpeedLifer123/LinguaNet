"""Локальное окно LinguaNet."""
import tkinter as tk
from tkinter import ttk, messagebox
from main import MODEL_PATH, DEMO, classify
from experiments import load_saved
import desktop
from desktop import BG, PANEL, FIELD, LINE, TEXT, MUTED, ACCENT, WARN


def startup_model(folder):
    # Резервный режим нужен только при запуске. Выбранную вручную модель
    # нельзя подменять другой без предупреждения.
    warnings = []
    for filename in ('model2.json.gz', 'model1.json.gz'):
        path = folder / filename
        if not path.exists():
            warnings.append(f'Нет файла {filename}.')
            continue
        try:
            return load_saved(path), warnings
        except ValueError as error:
            warnings.append(str(error))
    return DEMO, warnings


def build(root, model):
    root.title('LinguaNet')
    root.geometry('780x570')
    root.minsize(630, 490)
    desktop.apply_theme(root)

    def label(parent, text, size, color=TEXT, bold=False):
        return tk.Label(parent, text=text, fg=color, bg=parent['bg'], bd=0,
                        font=('Segoe UI', size, 'bold' if bold else 'normal'), anchor='w')

    top = tk.Frame(root, bg=PANEL, padx=20, pady=10)
    top.pack(fill='x')
    mark = tk.Canvas(top, width=30, height=28, bg=PANEL, highlightthickness=0)
    mark.pack(side='left', padx=(0, 10))
    for x, height in enumerate((8, 18, 26, 14, 20, 6)):
        mark.create_rectangle(1+x*5, 14-height//2, 4+x*5, 14+height//2,
                              fill=ACCENT, outline='')
    label(top, 'LINGUA', 13, TEXT, True).pack(side='left')
    label(top, 'NET', 13, ACCENT, True).pack(side='left')
    nav = tk.Frame(top, bg=PANEL)
    nav.pack(side='right')
    tk.Frame(root, height=1, bg=LINE).pack(fill='x')
    body = tk.Frame(root, bg=BG)
    body.pack(fill='both', expand=True, padx=22, pady=20)
    header = tk.Frame(body, bg=BG)
    header.pack(fill='x')
    label(header, 'МОДЕЛЬ', 9, MUTED, True).pack(side='left', padx=(0, 14))
    badge = label(header, '', 10, MUTED)
    badge.pack(side='right')
    paths = {'Наивный Байес': MODEL_PATH.with_name('model2.json.gz'),
             'Char-CNN': MODEL_PATH.with_name('model3.npz'),
             'CNN • фразы': MODEL_PATH.with_name('model5.npz'),
             'Регрессия': MODEL_PATH.with_name('model4.npz'),
             'TF-IDF': MODEL_PATH,
             'С отказом': MODEL_PATH.with_name('model6.json.gz')}
    initial = 'Демо' if model is DEMO else {
        'bayes': 'Наивный Байес', 'charcnn': 'Char-CNN', 'linear': 'Регрессия', 'open': 'С отказом'
    }.get(model.get('algorithm'), 'TF-IDF')
    models = {initial: model}
    options = [initial] + [n for n, p in paths.items() if p.exists() and n != initial]
    selector = ttk.Combobox(header, values=options, state='readonly', width=17,
                            font=('Segoe UI', 11))
    selector.current(0)
    selector.pack(side='left')
    prompt = tk.Frame(body, bg=BG)
    prompt.pack(fill='x', pady=(20, 8))
    label(prompt, 'ТЕКСТ ДЛЯ АНАЛИЗА', 9, MUTED, True).pack(side='left')
    length = label(prompt, 'Знаков — 0', 9, MUTED)
    length.pack(side='right')
    editor = tk.Frame(body, bg=FIELD, highlightthickness=1, highlightbackground=LINE)
    editor.pack(fill='both', expand=True)
    box = tk.Text(editor, height=4, wrap='word', font=('Segoe UI', 13), fg=TEXT,
                  bg=FIELD, insertbackground=ACCENT, selectbackground='#23534f',
                  selectforeground=TEXT, bd=0, padx=15, pady=12, spacing2=3,
                  relief='flat', undo=True, highlightthickness=0)
    scroll = ttk.Scrollbar(editor, command=box.yview)
    scroll.pack(side='right', fill='y')
    box.configure(yscrollcommand=scroll.set)
    box.pack(side='left', fill='both', expand=True)
    box.bind('<FocusIn>', lambda event: editor.config(highlightbackground=ACCENT))
    box.bind('<FocusOut>', lambda event: editor.config(highlightbackground=LINE))
    actions = tk.Frame(body, bg=BG)
    actions.pack(fill='x', pady=15)
    result_bar = tk.Frame(body, bg=PANEL, highlightbackground=LINE, highlightthickness=1)
    result_bar.pack(fill='x')
    stripe = tk.Frame(result_bar, bg=ACCENT, width=3)
    stripe.pack(side='left', fill='y')
    panel = tk.Frame(result_bar, bg=PANEL, padx=16, pady=12)
    panel.pack(fill='both', expand=True)
    label(panel, 'ЯЗЫКОВАЯ ГРУППА', 9, MUTED, True).pack(fill='x')
    group = label(panel, '—', 18, ACCENT, True)
    group.pack(fill='x')
    language = label(panel, 'Введите текст и нажмите «Определить»', 10, TEXT)
    language.pack(fill='x')

    active = initial

    def current():
        return models[active]

    def select_model(event=None):
        nonlocal active
        name = selector.get()
        if name not in models:
            try:
                models[name] = load_saved(paths[name])
            except ValueError as error:
                selector.set(active)
                messagebox.showerror('LinguaNet', f'{error}\nОстаётся модель «{active}».', parent=root)
                return
        active = name
        analyze()

    def register(custom):
        title = 'Моя TF-IDF'
        models[title] = custom
        if title not in options:
            options.append(title)
            selector.configure(values=options)
        selector.set(title)
        select_model()

    def update_badge():
        name = selector.get()
        badge.config(text='Демо' if name == 'Демо' else
                     'Моя выборка' if name == 'Моя TF-IDF' else 'WiLI-2018   /   12 языков')

    def reset_result(hint):
        stripe.config(bg=ACCENT)
        group.config(text='—', fg=ACCENT)
        language.config(text=hint)

    last_input = ''

    def on_edit(event):
        if not box.edit_modified():
            return
        box.edit_modified(False)
        content = box.get('1.0', 'end-1c').strip()
        length.config(text=f'Знаков — {len(content)}')
        if content != last_input:
            reset_result('Нажмите «Определить» для нового текста' if content else 'Введите текст')

    box.bind('<<Modified>>', on_edit)

    def analyze(event=None):
        nonlocal last_input
        update_badge()
        text = box.get('1.0', 'end-1c').strip()
        last_input = text
        if not text:
            reset_result('Введите текст и нажмите «Определить»')
            return 'break'
        selected = current()
        direct = None
        if selected.get('algorithm') == 'linear':
            from linear import predict_both
            result, direct = predict_both(text, selected)
        else:
            result = classify(text, selected)
        color = ACCENT if result else WARN
        stripe.config(bg=color)
        group.config(text=result[1] if result else 'Не определена', fg=color)
        language.config(text=('Язык — ' + result[0] +
                              ('   ·   Напрямую — ' + direct if direct else
                               '   ·   Короткий текст' if len(text) < 30 else ''))
                        if result else ('Недостаточно данных или язык вне списка'
                                        if selected.get('algorithm') == 'open'
                                        else 'Добавьте ещё несколько слов'))
        return 'break'

    def clear():
        nonlocal last_input
        last_input = ''
        box.delete('1.0', 'end')
        reset_result('Введите текст и нажмите «Определить»')
        box.focus_set()

    ttk.Button(actions, text='Определить', command=analyze, style='Primary.TButton',
               cursor='hand2').pack(side='left', padx=(0, 9))
    ttk.Button(actions, text='Очистить', command=clear, cursor='hand2').pack(side='left')
    label(actions, 'Ctrl + Enter', 10, MUTED).pack(side='right')
    selector.bind('<<ComboboxSelected>>', select_model)
    def select_all(event):
        box.tag_add('sel', '1.0', 'end-1c')
        box.mark_set('insert', 'end-1c')
        return 'break'

    box.bind('<Control-a>', select_all)
    box.bind('<Control-Return>', analyze)
    box.focus_set()
    desktop.install(root, selector, current, register, box, analyze, nav)
    update_badge()
    return box, analyze, clear, group, language


def launch():
    window = tk.Tk()
    model, warnings = startup_model(MODEL_PATH.parent)
    build(window, model)
    if warnings:
        choice = 'Демо' if model is DEMO else 'TF-IDF'
        warnings.append(f'Для работы выбрана модель «{choice}».')
        messagebox.showwarning('LinguaNet', '\n'.join(warnings), parent=window)
    window.mainloop()



if __name__ == '__main__':
    launch()
