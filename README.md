# Лабораторная работа №7

Команды Git Bash из папки `lab7Oganov`

```bash
python -m pip install -r requirements.txt
export MSMPI_PROGRESS_SPIN_LIMIT=16
export PYTHONUTF8=1
python src/experiment.py 1000
mpiexec -n 4 python src/experiment.py 1000
python src/benchmark.py results/verified
python -m pytest -q tests
```

Тестовые данные генерируются автоматически. При запуске с несколькими процессами необходимо не менее двух уравнений на каждый ранг. Результаты экспериментов находятся в results/verified.


Таблицы, графики и пояснения приведены в [отчёте](report.md).
