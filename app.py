"""Локальное окно LinguaNet."""
import tkinter as tk
from tkinter import ttk, messagebox
from main import MODEL_PATH, DEMO, classify
from experiments import load_saved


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
    root.geometry('740x550')
    root.minsize(620, 510)
    bg, ink, accent = '#f2f5fb', '#142840', '#204cba'
    root.configure(bg=bg)
    body = tk.Frame(root, bg=bg)
    body.pack(fill='both', expand=True, padx=32, pady=24)

    def label(parent, text, size, color=ink, bold=False):
        return tk.Label(parent, text=text, fg=color, bg=parent['bg'],
                        font=('Segoe UI', size, 'bold' if bold else 'normal'), anchor='w')

    header = tk.Frame(body, bg=bg)
    header.pack(fill='x')
    label(header, 'LinguaNet', 23, accent, True).pack(side='left')
    badge = label(header, '', 10)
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
    selector.pack(side='right', padx=12)
    prompt = tk.Frame(body, bg=bg)
    prompt.pack(fill='x', pady=(22, 10))
    label(prompt, 'Введите текст для определения языковой группы', 13, bold=True).pack(side='left')
    length = label(prompt, 'Знаков — 0', 10)
    length.pack(side='right')
    editor = tk.Frame(body, bg=bg)
    editor.pack(fill='both', expand=True)
    box = tk.Text(editor, height=5, wrap='word', font=('Segoe UI', 13), fg=ink,
                  padx=14, pady=12, relief='flat', undo=True, highlightthickness=1,
                  highlightbackground='#ccd6e5', highlightcolor=accent)
    scroll = ttk.Scrollbar(editor, command=box.yview)
    scroll.pack(side='right', fill='y')
    box.configure(yscrollcommand=scroll.set)
    box.pack(side='left', fill='both', expand=True)
    actions = tk.Frame(body, bg=bg)
    actions.pack(fill='x', pady=16)
    panel = tk.Frame(body, bg='#e2eafa', padx=16, pady=12)
    panel.pack(fill='x')
    label(panel, 'ЯЗЫКОВАЯ ГРУППА', 9, accent, True).pack(fill='x')
    group = label(panel, '—', 19, bold=True)
    group.pack(fill='x')
    language = label(panel, 'Для коротких фраз результат менее надёжен', 11)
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

    last_input = ''

    def on_edit(event):
        if not box.edit_modified():
            return
        box.edit_modified(False)
        content = box.get('1.0', 'end-1c').strip()
        length.config(text=f'Знаков — {len(content)}')
        if content != last_input:
            group.config(text='—')
            language.config(text='Нажмите «Определить» для нового текста' if content else 'Введите текст')

    box.bind('<<Modified>>', on_edit)

    def analyze(event=None):
        nonlocal last_input
        update_badge()
        text = box.get('1.0', 'end-1c').strip()
        last_input = text
        selected = current()
        direct = None
        if selected.get('algorithm') == 'linear':
            from linear import predict_both
            result, direct = predict_both(text, selected)
        else:
            result = classify(text, selected)
        group.config(text=result[1] if result else 'Не определена')
        language.config(text=('Язык — ' + result[0] +
                              ('   ·   Напрямую — ' + direct if direct else
                               '   ·   Короткий текст' if len(text) < 30 else ''))
                        if result else ('Недостаточно данных или язык вне списка'
                                        if selected.get('algorithm') == 'open'
                                        else 'Добавьте ещё несколько слов'))
        return 'break'

    def clear():
        box.delete('1.0', 'end')
        group.config(text='—')
        language.config(text='Для коротких фраз результат менее надёжен')
        box.focus_set()

    for title, cmd, color, fg in [('Определить', analyze, accent, 'white'),
                                  ('Очистить', clear, bg, ink)]:
        tk.Button(actions, text=title, command=cmd, bg=color, fg=fg, relief='flat',
                  font=('Segoe UI', 11, 'bold'), padx=18, pady=7, cursor='hand2').pack(side='left')
    label(actions, 'Ctrl + Enter', 10).pack(side='right')
    selector.bind('<<ComboboxSelected>>', select_model)
    def select_all(event):
        box.tag_add('sel', '1.0', 'end-1c')
        box.mark_set('insert', 'end-1c')
        return 'break'

    box.bind('<Control-a>', select_all)
    box.bind('<Control-Return>', analyze)
    box.focus_set()
    import desktop
    desktop.install(root, selector, current, register, box, analyze)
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
