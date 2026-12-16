#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <xnnpack.h>

static int g_threads = 1;

void xnn_shim_set_threads(int n) {
    g_threads = n;
    static int initialized = 0;
    if (!initialized) { xnn_initialize(NULL); initialized = 1; }
}

int xnn_shim_conv2d_f32(
    const float* x, const float* w, const float* bias, float* y,
    int N, int H, int W, int C,
    int K, int O,
    int tiles_hint, int mr_hint, int nr_hint)
{
    (void)tiles_hint; (void)mr_hint; (void)nr_hint;

    enum xnn_status st;
    pthreadpool_t pool = pthreadpool_create(g_threads);
    xnn_operator_t op = NULL;

    /* 22-arg create (padding, kernel, stride, dilation, groups,
     * channels, strides, kernel, bias, min, max, flags, cache, out) */
    st = xnn_create_convolution2d_nhwc_f32(
        0, 0, 0, 0,          /* padding top/right/bottom/left */
        K, K,                /* kernel_h, kernel_w */
        1, 1,                /* subsampling_h, w */
        1, 1,                /* dilation_h, w */
        1,                   /* groups */
        C, O,                /* group_input_channels, group_output_channels */
        C, O,                /* input_channel_stride, output_channel_stride */
        w, bias,
        -INFINITY, INFINITY, /* output_min, output_max */
        0,                   /* flags */
        NULL,                /* weights_cache */
        &op);
    if (st != xnn_status_success) {
        pthreadpool_destroy(pool);
        return -(int)st;
    }

    size_t workspace_size = 0;
    size_t oh = 0, ow = 0;
    st = xnn_reshape_convolution2d_nhwc_f32(
        op, (size_t)N, (size_t)H, (size_t)W,
        &workspace_size, &oh, &ow, pool);
    if (st != xnn_status_success) {
        xnn_delete_operator(op);
        pthreadpool_destroy(pool);
        return -(int)st;
    }

    void* workspace = workspace_size ? malloc(workspace_size) : NULL;

    /* 4-arg setup: op, workspace, input, output */
    st = xnn_setup_convolution2d_nhwc_f32(op, workspace, x, y);
    if (st != xnn_status_success) {
        free(workspace);
        xnn_delete_operator(op);
        pthreadpool_destroy(pool);
        return -(int)st;
    }

    st = xnn_run_operator(op, pool);

    free(workspace);
    xnn_delete_operator(op);
    pthreadpool_destroy(pool);
    return st == xnn_status_success ? 0 : -(int)st;
}
