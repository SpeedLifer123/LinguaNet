"""Сборка и проверка автономного комплекта LinguaNet."""
import csv
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from experiments import FILES

ROOT = Path(__file__).resolve().parent
MODELS = list(FILES.values())
SOURCES = [
    'main.py', 'app.py', 'desktop.py', 'Start.cmd', 'requirements.txt',
    'charcnn.py', 'linear.py', 'open_set.py', 'compare.py', 'outside_compare.py',
    'experiments.py', 'quality.py', 'diagnostics.py', 'plots.py', 'report.py',
    'audit.py', 'sensitivity.py', 'verify.py', 'wili.py', 'package.py',
    'README.md', 'DATA.md', 'EVALUATION.md', 'LinguaNet.ipynb', 'example.csv',
    'data/wili/train.csv', 'data/wili/test.csv',
    'data/wili/outside_train.csv', 'data/wili/outside_test.csv',
    'metrics.json', 'bayes_metrics.json', 'cnn_metrics.json', 'linear_metrics.json',
    'mixed_metrics.json', 'open_metrics.json', 'filtered_metrics.json',
    'outside_comparison.json', 'data_audit.json', 'paired_metrics.json',
    'test_main.py', 'test_workflow.py', 'test_restore.py', 'test_csv_input.py',
    'test_cnn.py', 'test_audit.py', 'test_diagnostics.py', 'test_quality.py',
    'test_lengths.py', 'test_open_set.py', 'test_saved_models.py', 'test_verify.py',
]


def check_models(project):
    sample = 'Сегодня утром над рекой поднялся туман'
    for filename in MODELS:
        command = [sys.executable, 'main.py', '--model', filename, sample]
        output = subprocess.check_output(command, cwd=project, encoding='utf8',
                                         env={**os.environ, 'PYTHONUTF8': '1'})
        if 'Русский' not in output:
            raise ValueError(f'Модель {filename} не распознала контрольную фразу')


def check_batch(project, target):
    command = [sys.executable, 'main.py', '--batch', 'example.csv', str(target)]
    subprocess.run(command, cwd=project, check=True, stdout=subprocess.PIPE)
    with (project / 'example.csv').open(encoding='utf-8-sig', newline='') as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    with target.open(encoding='utf-8-sig', newline='') as stream:
        numbers = [row['row'] for row in csv.DictReader(stream)]
    if not numbers or numbers != [str(i) for i in range(1, count + 1)]:
        raise ValueError('Нарушена нумерация записей в пакетном режиме')


def build():
    dest = ROOT / 'dist'
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as folder:
        temp = Path(folder)
        archive = temp / 'LinguaNet.zip'
        with ZipFile(archive, 'x', compression=ZIP_DEFLATED) as bundle:
            for name in SOURCES + MODELS:
                bundle.write(ROOT / name, 'LinguaNet/' + name)
        with ZipFile(archive) as bundle:
            damaged = bundle.testzip()
            if damaged:
                raise ValueError(f'Повреждён файл в архиве — {damaged}')
            bundle.extractall(temp)

        # Запускаем распакованную копию, чтобы обнаружить пропущенные зависимости.
        project = temp / 'LinguaNet'
        subprocess.run([sys.executable, '-m', 'unittest'], cwd=project, check=True)
        check_models(project)
        check_batch(project, temp / 'predictions.csv')
        archive.replace(dest / archive.name)


if __name__ == '__main__':
    build()
