"""Build an offline model bundle with reproducible WiLI splits."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import TemporaryDirectory
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCES = """test_lengths.py test_saved_models.py test_csv_input.py test_restore.py verify.py test_verify.py open_set.py outside_compare.py open_metrics.json outside_comparison.json test_open_set.py
audit.py sensitivity.py test_audit.py data_audit.json filtered_metrics.json quality.py test_quality.py
diagnostics.py paired_metrics.json test_diagnostics.py plots.py experiments.py mixed_metrics.json app.py main.py desktop.py compare.py wili.py charcnn.py linear.py report.py
test_workflow.py test_main.py test_cnn.py package.py requirements.txt README.md
EVALUATION.md LinguaNet.ipynb example.csv Start.cmd metrics.json linear_metrics.json
cnn_metrics.json bayes_metrics.json""".split()
from experiments import FILES
MODELS = list(FILES.values())
SOURCES.extend(['data/wili/train.csv', 'data/wili/test.csv', 'DATA.md',
                'data/wili/outside_train.csv', 'data/wili/outside_test.csv'])
def build():
    dest = ROOT / 'dist'
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as folder:
        temp = Path(folder)
        archive = temp / 'LinguaNet.zip'
        with ZipFile(archive, 'x', compression=ZIP_DEFLATED) as z:
            for name in SOURCES + MODELS:
                z.write(ROOT / name, 'LinguaNet/' + name)
        with ZipFile(archive) as z:
            if z.testzip():
                raise ValueError('Повреждённый архив')
            z.extractall(temp)
        project = temp / 'LinguaNet'
        subprocess.run([sys.executable, '-m', 'unittest'], cwd=project, check=True)
        for path in MODELS:
            cmd = [sys.executable, 'main.py', '--model', path, 'Сегодня утром над рекой поднялся туман']
            output = subprocess.check_output(cmd, cwd=project, encoding='utf8',
                                             env={**__import__('os').environ, 'PYTHONUTF8': '1'})
            if 'Русский' not in output:
                raise ValueError(path)
        # Проверяем публичный интерфейс архива на примере из комплекта.
        # Каталог временный, поэтому результаты проверки не попадут внутрь ZIP.
        import csv
        target = temp / 'predictions.csv'
        subprocess.run([sys.executable, 'main.py', '--batch', 'example.csv', str(target)],
                       cwd=project, check=True, stdout=subprocess.PIPE)
        with target.open(encoding='utf-8-sig', newline='') as stream:
            predictions = list(csv.DictReader(stream))
        with (project / 'example.csv').open(encoding='utf-8-sig', newline='') as stream:
            expected = sum(1 for _ in csv.DictReader(stream))
        if not predictions or [row['row'] for row in predictions] != [str(i+1) for i in range(expected)]:
            raise ValueError('Нарушена нумерация записей в пакетном режиме')
        archive.replace(dest / archive.name)


if __name__ == '__main__':
    build()
