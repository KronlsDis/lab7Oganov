import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
MPIEXEC = shutil.which("mpiexec") or shutil.which("mpirun")
sys.path.insert(0, str(SRC))
from parallel import auxiliary_arrays_determination
from sequential import tridiagonal_matrix_algorithm, optimized_tridiagonal_algorithm


def test_partition():
    counts, displs = auxiliary_arrays_determination(11, 4)
    np.testing.assert_array_equal(counts, [3, 3, 3, 2])
    np.testing.assert_array_equal(displs, [0, 3, 6, 9])


@pytest.mark.parametrize("solve", [tridiagonal_matrix_algorithm, optimized_tridiagonal_algorithm])
def test_known_solution(solve):
    a = np.array([0., -2., 1.])
    b = np.array([4., 5., 6.])
    c = np.array([1., -1., 0.])
    d = np.array([6., 5., 20.])
    np.testing.assert_allclose(solve(a, b, c, d), [1., 2., 3.], atol=1e-12)


def run_mpi(script, processes, *args):
    if MPIEXEC is None:
        pytest.skip("Не найден mpiexec или mpirun.")
    env = os.environ.copy()
    env.update(
        PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
        OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
        OMPI_MCA_rmaps_base_oversubscribe="1",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
    )
    return subprocess.run(
        [MPIEXEC, "-n", str(processes), sys.executable, "-B",
         str(SRC / script), *map(str, args)],
        env=env, capture_output=True, encoding="utf-8", timeout=90,
    )


@pytest.mark.parametrize("processes,N", [(1, 2), (2, 4), (3, 10), (4, 11), (8, 24)])
def test_parallel_solution(processes, N):
    # experiment.py строит d по известному x и сверяет решение с numpy.linalg.solve.
    result = run_mpi("experiment.py", processes, N, "--repeats", 1)
    assert result.returncode == 0, result.stdout + result.stderr
    rows = json.loads(result.stdout.splitlines()[-1])
    assert rows[-1]["method"] == "parallel"
    for row in rows:
        assert row["processes"] == processes and row["N"] == N
        assert 0 <= row["error"] < 1e-12


def test_too_few_rows():
    result = run_mpi("experiment.py", 4, 7)
    assert result.returncode != 0
    assert "хотя бы две строки" in result.stdout + result.stderr
