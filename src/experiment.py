import argparse
import json
from statistics import median
import numpy as np
from mpi4py import MPI
from generator import generate
from sequential import tridiagonal_matrix_algorithm, optimized_tridiagonal_algorithm
from parallel import auxiliary_arrays_determination, parallel_tridiagonal_matrix_algorithm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("N", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    N = args.N
    if N < 2*size:
        raise SystemExit("В каждом блоке должно быть хотя бы две строки")
    vectors = generate(N) if rank == 0 else [None]*5
    counts, displs = auxiliary_arrays_determination(N, size)
    if rank == 0:
        a,b,c,d,known = vectors
        expected = tridiagonal_matrix_algorithm(a,b,c,d)
        if N <= 1000:
            A = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
            np.testing.assert_allclose(expected, np.linalg.solve(A,d), atol=1e-10)
        np.testing.assert_allclose(expected, known, atol=1e-10)
    rows = []
    methods = ["sequential", "optimized", "parallel"] if size == 1 else ["parallel"]
    for method in methods:
        times, errors = [], []
        for _ in range(args.repeats):
            comm.Barrier()
            start = MPI.Wtime()
            if method == "sequential":
                x = tridiagonal_matrix_algorithm(*vectors[:4])
            elif method == "optimized":
                x = optimized_tridiagonal_algorithm(*vectors[:4])
            else:
                local = []
                for v in vectors[:4]:
                    part = np.empty(counts[rank])
                    comm.Scatterv([v, counts, displs, MPI.DOUBLE] if rank == 0 else None, part, root=0)
                    local.append(part)
                x_part = parallel_tridiagonal_matrix_algorithm(*local, comm)
                x = np.empty(N) if rank == 0 else None
                comm.Gatherv(x_part, [x, counts, displs, MPI.DOUBLE] if rank == 0 else None, root=0)
            elapsed = np.array([MPI.Wtime() - start])
            longest = np.empty(1)
            comm.Reduce(elapsed, longest, op=MPI.MAX, root=0)
            error = np.empty(1)
            if rank == 0:
                error[0] = np.linalg.norm(x-known) / np.linalg.norm(known)
                times.append(float(longest[0]))
                errors.append(float(error[0]))
            comm.Bcast(error, root=0)
            if not np.isfinite(error[0]) or error[0] > 1e-10:
                raise ValueError(f"Ошибка решения {error[0]}")
        if rank == 0:
            rows.append(dict(method=method,M=N,N=N,processes=size,seconds=median(times),error=max(errors),iterations=0))
    if rank == 0:
        print(json.dumps(rows))


if __name__ == "__main__":
    main()
