#ifndef NUMPY_CORE_SRC_MULTIARRAY_VARIANCE_NEON_H_
#define NUMPY_CORE_SRC_MULTIARRAY_VARIANCE_NEON_H_

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__FAST_MATH__) && \
        (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#define NPY_HAVE_VARIANCE_NEON 1

/* Match the separate square and add rounding of the two ufuncs. */
#ifndef __clang__
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif

static inline float64x2_t
variance_squared(const double *a, float64x2_t mean)
{
    const float64x2_t d = vsubq_f64(vld1q_f64(a), mean);
    return vmulq_f64(d, d);
}

/* Keep in sync with DOUBLE_pairwise_sum in umath/loops_utils.h.src.
 * A contiguous unbuffered reduction sees the entire input in one loop. */
static double
variance_tree(const double *a, size_t n, double mean)
{
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    if (n > 128) {
        /* Match the reduction tree: bisect, aligning the left half to 8. */
        const size_t left = (n / 2) & ~(size_t)7;
        return variance_tree(a, left, mean) +
               variance_tree(a + left, n - left, mean);
    }
    size_t i = 0;
    double total = -0.0;
    if (n >= 8) {
        const float64x2_t mu = vdupq_n_f64(mean);
        float64x2_t s01 = variance_squared(a, mu);
        float64x2_t s23 = variance_squared(a + 2, mu);
        float64x2_t s45 = variance_squared(a + 4, mu);
        float64x2_t s67 = variance_squared(a + 6, mu);
        for (i = 8; i + 8 <= n; i += 8) {
            s01 = vaddq_f64(s01, variance_squared(a + i, mu));
            s23 = vaddq_f64(s23, variance_squared(a + i + 2, mu));
            s45 = vaddq_f64(s45, variance_squared(a + i + 4, mu));
            s67 = vaddq_f64(s67, variance_squared(a + i + 6, mu));
        }
        /* ((s0+s1)+(s2+s3)) + ((s4+s5)+(s6+s7)) */
        const float64x2_t p = vpaddq_f64(s01, s23);
        const float64x2_t q = vpaddq_f64(s45, s67);
        total = vaddvq_f64(vpaddq_f64(p, q));
    }
    for (; i < n; ++i) {
        const double d = a[i] - mean;
        total += d * d;
    }
    return total;
}

#ifndef __clang__
#pragma GCC pop_options
#endif

static PyObject *
array_variance_neon(PyObject *NPY_UNUSED(self), PyObject *args)
{
    PyObject *obj;
    double mean;
    if (!PyArg_ParseTuple(args, "Od:_variance_neon", &obj, &mean)) {
        return NULL;
    }
    if (!PyArray_CheckExact(obj) || !npy_isfinite(mean)) {
        Py_RETURN_NONE;
    }
    PyArrayObject *arr = (PyArrayObject *)obj;
    if (PyArray_TYPE(arr) != NPY_DOUBLE || PyArray_NDIM(arr) != 2 ||
            !PyArray_ISCARRAY_RO(arr) || PyArray_SIZE(arr) < 4096) {
        Py_RETURN_NONE;
    }
    const npy_intp n = PyArray_SIZE(arr);
    const double *data = (const double *)PyArray_DATA(arr);
    double total;
    int status;
    NPY_BEGIN_THREADS_DEF;
    NPY_BEGIN_THREADS_THRESHOLDED(n);
    npy_clear_floatstatus_barrier((char *)&mean);
    total = variance_tree(data, n, mean);
    status = npy_clear_floatstatus_barrier((char *)&total);
    NPY_END_THREADS;

    /* Let the original ufuncs report the precise exception and operation. */
    if (status || !npy_isfinite(total)) {
        Py_RETURN_NONE;
    }
    return PyFloat_FromDouble(total);
}
#endif
#endif
