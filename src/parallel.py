import numpy as np
from mpi4py import MPI
from sequential import tridiagonal_matrix_algorithm


def auxiliary_arrays_determination(N, numprocs):
    ave, res = divmod(N, numprocs)
    rcounts = np.empty(numprocs, dtype=np.int32)
    displs = np.zeros(numprocs, dtype=np.int32)
    for k in range(numprocs):
        rcounts[k] = ave + (k < res)
        if k > 0:
            displs[k] = displs[k-1] + rcounts[k-1]
    return rcounts, displs


def parallel_tridiagonal_matrix_algorithm(a_part, b_part, c_part, d_part, comm):
    rank, numprocs = comm.Get_rank(), comm.Get_size()
    if numprocs == 1:
        return tridiagonal_matrix_algorithm(a_part, b_part, c_part, d_part)
    a_part, b_part, c_part, d_part = [v.copy() for v in (a_part, b_part, c_part, d_part)]
    N_part = len(d_part)

    # Прямой ход внутри блока.
    for n in range(1, N_part):
        coef = a_part[n]/b_part[n-1]
        a_part[n] = -coef*a_part[n-1]
        b_part[n] -= coef*c_part[n-1]
        d_part[n] -= coef*d_part[n-1]

    # Обратный ход до предпоследней строки блока.
    for n in range(N_part-3, -1, -1):
        coef = c_part[n]/b_part[n+1]
        c_part[n] = -coef*c_part[n+1]
        a_part[n] -= coef*a_part[n+1]
        d_part[n] -= coef*d_part[n+1]

    temp_send = np.array([a_part[0], b_part[0], c_part[0], d_part[0]])
    temp_recv = np.empty(4)
    prev_rank = rank-1 if rank > 0 else MPI.PROC_NULL
    next_rank = rank+1 if rank < numprocs-1 else MPI.PROC_NULL
    comm.Sendrecv(temp_send, dest=prev_rank, recvbuf=temp_recv, source=next_rank)
    if rank < numprocs-1:
        coef = c_part[-1]/temp_recv[1]
        b_part[-1] -= coef*temp_recv[0]
        c_part[-1] = -coef*temp_recv[2]
        d_part[-1] -= coef*temp_recv[3]

    # Малая система из последних строк блоков.
    temp_send = np.array([a_part[-1], b_part[-1], c_part[-1], d_part[-1]])
    reduced = np.empty((numprocs, 4)) if rank == 0 else None
    comm.Gather(temp_send, reduced, root=0)
    pairs = None
    if rank == 0:
        x_last = tridiagonal_matrix_algorithm(reduced[:,0], reduced[:,1], reduced[:,2], reduced[:,3])
        pairs = np.column_stack((np.r_[0., x_last[:-1]], x_last))
    bounds = np.empty(2)
    comm.Scatter(pairs, bounds, root=0)

    x_part = np.empty(N_part)
    for n in range(N_part-1):
        x_part[n] = (d_part[n]-a_part[n]*bounds[0]-c_part[n]*bounds[1])/b_part[n]
    x_part[-1] = bounds[1]
    return x_part
