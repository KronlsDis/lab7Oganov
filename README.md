# Лабораторная работа №7

Из корня проекта в Git Bash:

```bash
python -m pip install -r requirements.txt
export PYTHONUTF8=1
python src/experiment.py 1000
mpiexec -n 4 python src/experiment.py 1000
python src/benchmark.py results/local
```

Тестовые данные генерируются автоматически. При запуске с несколькими процессами необходимо не менее двух уравнений на каждый ранг. Результаты экспериментов находятся в results/local.
