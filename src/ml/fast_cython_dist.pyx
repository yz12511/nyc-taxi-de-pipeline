
import numpy as np
cimport numpy as np
from libc.math cimport cos, asin, sqrt, M_PI

def cython_distance(np.ndarray[np.float64_t, ndim=1] lat1,
                    np.ndarray[np.float64_t, ndim=1] lon1,
                    np.ndarray[np.float64_t, ndim=1] lat2,
                    np.ndarray[np.float64_t, ndim=1] lon2):
    cdef int n = lat1.shape[0]
    cdef int i
    cdef double p = M_PI / 180.0
    cdef double a
    cdef np.ndarray[np.float64_t, ndim=1] dist = np.empty(n, dtype=np.float64)

    for i in range(n):
        a = 0.5 - cos((lat2[i]-lat1[i])*p)/2.0 + cos(lat1[i]*p)*cos(lat2[i]*p)*(1.0-cos((lon2[i]-lon1[i])*p))/2.0
        dist[i] = 0.6213712 * 12742 * asin(sqrt(a))
    return dist
