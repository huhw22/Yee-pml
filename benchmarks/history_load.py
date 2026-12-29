def region(shape, halo, layers):
    return (slice(None), *(slice(halo - layers, halo + n + layers) for n in shape))


def restore_physical(box, frame, halo):
    core = region(box.shape, halo, 0)
    box.E[:] = frame[:3][core]
    box.B[:] = frame[3:][core]
