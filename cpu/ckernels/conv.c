/* Direct convolution kernels. Weight layout:
 *   1D: w[kw, C, O]
 *   2D: w[kh, kw, C, O]
 *   3D: w[kd, kh, kw, C, O]
 * x:  (L, C) / (H, W, C) / (D, H, W, C)
 * y:  (ol, O) / (oh, ow, O) / (od, oh, ow, O)
 */
#include <stddef.h>

void conv1d_f32(const float* x, const float* w, float* y,
                int L, int C, int O,
                int kw, int sw, int pw, int dw) {
    int ol = (L + 2*pw - dw*(kw-1) - 1) / sw + 1;
    for (int o = 0; o < ol; o++) {
        for (int co = 0; co < O; co++) {
            float acc = 0.0f;
            for (int ki = 0; ki < kw; ki++) {
                int il = o * sw - pw + ki * dw;
                if (il < 0 || il >= L) continue;
                for (int ci = 0; ci < C; ci++) {
                    acc += x[il * C + ci] * w[(ki * C + ci) * O + co];
                }
            }
            y[o * O + co] = acc;
        }
    }
}

void conv2d_f32(const float* x, const float* w, float* y,
                int H, int W, int C, int O,
                int kh, int kw, int sh, int sw,
                int ph, int pw, int dh, int dw) {
    int oh = (H + 2*ph - dh*(kh-1) - 1) / sh + 1;
    int ow = (W + 2*pw - dw*(kw-1) - 1) / sw + 1;
    for (int yh = 0; yh < oh; yh++) {
        for (int yw = 0; yw < ow; yw++) {
            for (int co = 0; co < O; co++) {
                float acc = 0.0f;
                for (int khi = 0; khi < kh; khi++) {
                    int ih = yh * sh - ph + khi * dh;
                    if (ih < 0 || ih >= H) continue;
                    for (int kwi = 0; kwi < kw; kwi++) {
                        int iw = yw * sw - pw + kwi * dw;
                        if (iw < 0 || iw >= W) continue;
                        const float* xp = x + (ih * W + iw) * C;
                        const float* wp = w + ((khi * kw + kwi) * C) * O;
                        for (int ci = 0; ci < C; ci++) {
                            acc += xp[ci] * wp[ci * O + co];
                        }
                    }
                }
                y[(yh * ow + yw) * O + co] = acc;
            }
        }
    }
}

void conv3d_f32(const float* x, const float* w, float* y,
                int D, int H, int W, int C, int O,
                int kd, int kh, int kw,
                int sd, int sh, int sw,
                int pd, int ph, int pw,
                int dd, int dh, int dw) {
    int od = (D + 2*pd - dd*(kd-1) - 1) / sd + 1;
    int oh = (H + 2*ph - dh*(kh-1) - 1) / sh + 1;
    int ow = (W + 2*pw - dw*(kw-1) - 1) / sw + 1;
    for (int yd = 0; yd < od; yd++) {
        for (int yh = 0; yh < oh; yh++) {
            for (int yw = 0; yw < ow; yw++) {
                for (int co = 0; co < O; co++) {
                    float acc = 0.0f;
                    for (int kdi = 0; kdi < kd; kdi++) {
                        int id = yd * sd - pd + kdi * dd;
                        if (id < 0 || id >= D) continue;
                        for (int khi = 0; khi < kh; khi++) {
                            int ih = yh * sh - ph + khi * dh;
                            if (ih < 0 || ih >= H) continue;
                            for (int kwi = 0; kwi < kw; kwi++) {
                                int iw = yw * sw - pw + kwi * dw;
                                if (iw < 0 || iw >= W) continue;
                                const float* xp = x + (((id * H + ih) * W + iw) * C);
                                const float* wp = w + ((((kdi * kh + khi) * kw + kwi) * C) * O);
                                for (int ci = 0; ci < C; ci++) {
                                    acc += xp[ci] * wp[ci * O + co];
                                }
                            }
                        }
                    }
                    y[((yd * oh + yh) * ow + yw) * O + co] = acc;
                }
            }
        }
    }
}

/* Winograd F(2x2, 3x3), stride 1, no padding.
 * Input:  x[H][W][C]
 * Filter: w[3][3][C][O]
 * Output: y[oh][ow][O], oh = H-2, ow = W-2
 *
 * Reduces 3x3 conv from 36 multiplies/tile to 16, at the cost of
 * 2 small transforms. Slow for tiny tensors (transform overhead),
 * faster for medium ones. The surrogate should learn this from labels.
 */
#include <stdlib.h>

static void _wg_filter(const float* g, float* U) {
    static const float G[4][3] = {
        {1.0f,  0.0f,  0.0f},
        {0.5f,  0.5f,  0.5f},
        {0.5f, -0.5f,  0.5f},
        {0.0f,  0.0f,  1.0f}
    };
    float t[4][3];
    for (int i = 0; i < 4; i++)
        for (int q = 0; q < 3; q++) {
            float acc = 0.0f;
            for (int p = 0; p < 3; p++) acc += G[i][p] * g[p*3 + q];
            t[i][q] = acc;
        }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            float acc = 0.0f;
            for (int q = 0; q < 3; q++) acc += t[i][q] * G[j][q];
            U[i*4 + j] = acc;
        }
}

static void _wg_input(const float* d, float* V) {
    float t[4][4];
    for (int j = 0; j < 4; j++) {
        t[0][j] =  d[0*4+j] - d[2*4+j];
        t[1][j] =  d[1*4+j] + d[2*4+j];
        t[2][j] = -d[1*4+j] + d[2*4+j];
        t[3][j] =  d[1*4+j] - d[3*4+j];
    }
    for (int i = 0; i < 4; i++) {
        V[i*4+0] =  t[i][0] - t[i][2];
        V[i*4+1] =  t[i][1] + t[i][2];
        V[i*4+2] = -t[i][1] + t[i][2];
        V[i*4+3] =  t[i][1] - t[i][3];
    }
}

static void _wg_output(const float* M, float* Y) {
    float t[2][4];
    for (int j = 0; j < 4; j++) {
        t[0][j] = M[0*4+j] + M[1*4+j] + M[2*4+j];
        t[1][j] = M[1*4+j] - M[2*4+j] - M[3*4+j];
    }
    for (int i = 0; i < 2; i++) {
        Y[i*2+0] =  t[i][0] + t[i][1] + t[i][2];
        Y[i*2+1] =  t[i][1] - t[i][2] - t[i][3];
    }
}

void winograd_2d_f32(const float* x, const float* w, float* y,
                     int H, int W, int C, int O) {
    int oh = H - 2, ow = W - 2;
    float* U = (float*)malloc(16 * C * O * sizeof(float));
    for (int ci = 0; ci < C; ci++)
        for (int co = 0; co < O; co++) {
            float g[9], Ut[16];
            for (int p = 0; p < 3; p++)
                for (int q = 0; q < 3; q++)
                    g[p*3+q] = w[(p*3+q)*C*O + ci*O + co];
            _wg_filter(g, Ut);
            for (int i = 0; i < 16; i++)
                U[i*C*O + ci*O + co] = Ut[i];
        }

    for (int yh = 0; yh < oh; yh += 2) {
        for (int yw = 0; yw < ow; yw += 2) {
            for (int co = 0; co < O; co++) {
                float M[16] = {0};
                for (int ci = 0; ci < C; ci++) {
                    float d[16], V[16];
                    for (int p = 0; p < 4; p++)
                        for (int q = 0; q < 4; q++)
                            d[p*4+q] = x[((yh+p)*W + (yw+q))*C + ci];
                    _wg_input(d, V);
                    for (int i = 0; i < 16; i++)
                        M[i] += U[i*C*O + ci*O + co] * V[i];
                }
                float Y[4];
                _wg_output(M, Y);
                y[( yh    * ow + yw  )*O + co] = Y[0];
                if (yw+1 < ow) y[( yh    * ow + yw+1)*O + co] = Y[1];
                if (yh+1 < oh) {
                    y[((yh+1)* ow + yw  )*O + co] = Y[2];
                    if (yw+1 < ow) y[((yh+1)* ow + yw+1)*O + co] = Y[3];
                }
            }
        }
    }
    free(U);
}

/* Tiled + unrolled 2D conv. Real performance varies with tile_h/tile_w/unroll.
 * - tile=1 wastes huge loop overhead, tile=oh (full) is fastest
 * - unroll processes `unroll` output channels per inner loop (ILP)
 * x[H][W][C], w[kh][kw][C][O], y[oh][ow][O] with oh=H-kh+1, ow=W-kw+1
 */
void conv2d_tiled_f32(const float* x, const float* w, float* y,
                      int H, int W, int C, int O,
                      int kh, int kw,
                      int tile_h, int tile_w, int unroll) {
    int oh = H - kh + 1, ow = W - kw + 1;
    if (tile_h <= 0 || tile_h > oh) tile_h = oh;
    if (tile_w <= 0 || tile_w > ow) tile_w = ow;
    if (unroll <= 0) unroll = 1;
    if (unroll > 8) unroll = 8;

    // Buffer holds one input patch: (tile_h + kh - 1) x (tile_w + kw - 1) x C
    // Capped at 32 KB (matches typical L1). Tiles that exceed this budget
    // fall back to non-blocked compute -- which is slower, because the
    // kernel re-reads input from L2/L3 for each output pixel. That is the
    // source of the non-monotone tile speedup curve.
    #define MAX_BUF_FLOATS 8192
    static float buf[MAX_BUF_FLOATS];

    int patch_h = tile_h + kh - 1;
    int patch_w = tile_w + kw - 1;
    int buf_needed = patch_h * patch_w * C;
    int use_blocking = (buf_needed <= MAX_BUF_FLOATS);

    for (int th = 0; th < oh; th += tile_h) {
        int the = th + tile_h < oh ? th + tile_h : oh;
        int bh = the - th;
        for (int tw = 0; tw < ow; tw += tile_w) {
            int twe = tw + tile_w < ow ? tw + tile_w : ow;
            int bw = twe - tw;

            if (use_blocking) {
                // Stage 1: copy input patch to L1-resident buffer (once per tile)
                int p_w = bw + kw - 1;
                for (int pi = 0; pi < bh + kh - 1; pi++) {
                    const float* xrow = x + ((th + pi) * W + tw) * C;
                    float* brow = buf + pi * p_w * C;
                    for (int pj = 0; pj < p_w; pj++)
                        for (int ci = 0; ci < C; ci++)
                            brow[pj * C + ci] = xrow[pj * C + ci];
                }

                // Stage 2: compute from buf (all subsequent reads hit L1)
                for (int yh = th; yh < the; yh++) {
                    int lyh = yh - th;
                    for (int yw = tw; yw < twe; yw++) {
                        int lyw = yw - tw;
                        int co = 0;
                        for (; co + unroll <= O; co += unroll) {
                            float acc[8] = {0,0,0,0,0,0,0,0};
                            for (int khi = 0; khi < kh; khi++)
                                for (int kwi = 0; kwi < kw; kwi++) {
                                    const float* bp = buf + (((lyh+khi)*p_w + (lyw+kwi))*C);
                                    const float* wp = w + ((khi*kw+kwi)*C)*O + co;
                                    for (int ci = 0; ci < C; ci++) {
                                        float xv = bp[ci];
                                        for (int u = 0; u < unroll; u++)
                                            acc[u] += xv * wp[ci*O + u];
                                    }
                                }
                            for (int u = 0; u < unroll; u++)
                                y[(yh*ow + yw)*O + co + u] = acc[u];
                        }
                        for (; co < O; co++) {
                            float acc = 0.0f;
                            for (int khi = 0; khi < kh; khi++)
                                for (int kwi = 0; kwi < kw; kwi++) {
                                    const float* bp = buf + (((lyh+khi)*p_w + (lyw+kwi))*C);
                                    const float* wp = w + ((khi*kw+kwi)*C)*O + co;
                                    for (int ci = 0; ci < C; ci++)
                                        acc += bp[ci] * wp[ci*O];
                                }
                            y[(yh*ow + yw)*O + co] = acc;
                        }
                    }
                }
            } else {
                // Fallback: no blocking (reads x from L2/L3 each time)
                for (int yh = th; yh < the; yh++) {
                    for (int yw = tw; yw < twe; yw++) {
                        int co = 0;
                        for (; co + unroll <= O; co += unroll) {
                            float acc[8] = {0,0,0,0,0,0,0,0};
                            for (int khi = 0; khi < kh; khi++)
                                for (int kwi = 0; kwi < kw; kwi++) {
                                    const float* xp = x + ((yh+khi)*W + (yw+kwi))*C;
                                    const float* wp = w + ((khi*kw+kwi)*C)*O + co;
                                    for (int ci = 0; ci < C; ci++) {
                                        float xv = xp[ci];
                                        for (int u = 0; u < unroll; u++)
                                            acc[u] += xv * wp[ci*O + u];
                                    }
                                }
                            for (int u = 0; u < unroll; u++)
                                y[(yh*ow + yw)*O + co + u] = acc[u];
                        }
                        for (; co < O; co++) {
                            float acc = 0.0f;
                            for (int khi = 0; khi < kh; khi++)
                                for (int kwi = 0; kwi < kw; kwi++) {
                                    const float* xp = x + ((yh+khi)*W + (yw+kwi))*C;
                                    const float* wp = w + ((khi*kw+kwi)*C)*O + co;
                                    for (int ci = 0; ci < C; ci++)
                                        acc += xp[ci] * wp[ci*O];
                                }
                            y[(yh*ow + yw)*O + co] = acc;
                        }
                    }
                }
            }
        }
    }
}
