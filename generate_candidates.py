from schema import Candidate


def generate():
    cands = []

    # 1D conv
    for L in (32, 64, 128, 256):
        for cin in (1, 3, 8):
            for cout in (8, 16):
                for k in (3, 5, 7):
                    for v in ('direct', 'fft'):
                        cands.append(Candidate(
                            op='conv', dims=1, variant=v, in_shape=(L,),
                            channels_in=cin, channels_out=cout, kernel=k))

    # 2D conv
    for H in (16, 32, 48):
        for W in (16, 32, 48):
            for cin in (1, 3):
                for cout in (8, 16):
                    for k in (3, 5):
                        for v in ('direct', 'im2col', 'winograd', 'xnnpack'):
                            cands.append(Candidate(
                                op='conv', dims=2, variant=v, in_shape=(H, W),
                                channels_in=cin, channels_out=cout, kernel=k))

    # 3D conv
    for D in (8, 12):
        for H in (8, 12):
            for W in (8, 12):
                for cin in (1, 2):
                    for cout in (4, 8):
                        for k in (3,):
                            cands.append(Candidate(
                                op='conv', dims=3, variant='direct',
                                in_shape=(D, H, W), channels_in=cin, channels_out=cout, kernel=k))

    # pool
    for dims, shapes in ((1, [(64,), (128,)]), (2, [(32, 32), (64, 64)])):
        for shape in shapes:
            for k in (2, 3):
                for cin in (1, 8):
                    cands.append(Candidate(
                        op='pool', dims=dims, variant='basic',
                        in_shape=shape, channels_in=cin, kernel=k))

    # matmul
    for M in (32, 64, 128):
        for N in (32, 64, 128):
            for K in (32, 64, 128):
                cands.append(Candidate(
                    op='matmul', dims=2, variant='basic',
                    in_shape=(M, N), M=M, N=N, K=K))

    # reduce
    for shape in ((1024,), (4096,), (256, 256)):
        for cin in (1, 4):
            cands.append(Candidate(
                op='reduce', dims=len(shape), variant='basic',
                in_shape=shape, channels_in=cin))

    return cands


if __name__ == '__main__':
    cs = generate()
    print(f'{len(cs)} candidates')
    for c in cs[:3]:
        print(c)
