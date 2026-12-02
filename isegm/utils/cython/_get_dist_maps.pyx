import numpy as np
cimport cython
cimport numpy as np
from libcpp.queue cimport queue

ctypedef struct qnode:
    int row
    int col
    int layer
    int orig_row
    int orig_col

@cython.infer_types(True)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
def get_dist_maps(np.ndarray[np.float32_t, ndim=2, mode="c"] points,
                  int height, int width, float norm_delimeter):
    cdef np.ndarray[np.float32_t, ndim=3, mode="c"] dist_maps = \
        np.full((2, height, width), 1e6, dtype=np.float32, order="C")

    cdef int dxy[8]
    dxy[:] = [-1, 0, 0, -1, 0, 1, 1, 0]
    cdef int i, j, x, y, dx, dy
    cdef qnode v
    cdef queue[qnode] q
    cdef qnode neighbor
    cdef float ndist

    for i in range(points.shape[0]):
        x, y = round(points[i, 0]), round(points[i, 1])
        if 0 <= x < height and 0 <= y < width:
            v.row = v.orig_row = x
            v.col = v.orig_col = y
            if i >= points.shape[0] / 2:
                v.layer = 1
            else:
                v.layer = 0
            q.push(v)
            dist_maps[v.layer, x, y] = 0

    while not q.empty():
        v = q.front()
        q.pop()

        for k in range(4):
            x = v.row + dxy[2 * k]
            y = v.col + dxy[2 * k + 1]

            ndist = ((x - v.orig_row)/norm_delimeter) ** 2 + ((y - v.orig_col)/norm_delimeter) ** 2
            if (x >= 0 and y >= 0 and x < height and y < width and
                dist_maps[v.layer, x, y] > ndist):
                neighbor = v
                neighbor.row = x
                neighbor.col = y
                q.push(neighbor)
                dist_maps[v.layer, x, y] = ndist

    return dist_maps
