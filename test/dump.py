"""Reader for the SILAM CB5 solver dump (chem_dep_cbm5_SOA cb5_dump_control)."""
import numpy as np

def read_dump(path):
    raw = open(path, 'rb').read()
    h = np.frombuffer(raw[:20], dtype=np.int32)
    assert h[0] == 0xCB5D, hex(h[0])
    nvar, nfix, nreact, nph = map(int, h[1:])
    off = 20
    hdr = np.frombuffer(raw[off:off + 4 * (2 * nvar + 5)], dtype=np.float32)
    off += 4 * (2 * nvar + 5)
    head = dict(atol=hdr[:nvar], rtol=hdr[nvar:2 * nvar], hmin=hdr[2 * nvar], asoa=hdr[2 * nvar + 1],
                bsoa=hdr[2 * nvar + 2], ivoc=hdr[2 * nvar + 3], ifmt=hdr[2 * nvar + 4],
                nvar=nvar, nfix=nfix, nreact=nreact, nphoto=nph)
    fields = [('temp', 1), ('press', 1), ('cair', 1), ('ch2o', 1), ('soa_b', 1), ('dt', 1), ('h_in', 1),
              ('zen', 1), ('lat', 1), ('photo', nph), ('fix', nfix), ('v_in', nvar), ('rconst', nreact),
              ('v_out', nvar), ('garbage', nvar), ('h_out', 1), ('ierr', 1), ('istatus', 8)]
    rec = sum(n for _, n in fields)
    a = np.frombuffer(raw[off:], dtype=np.float32)
    assert a.size % rec == 0, (a.size, rec)
    a = a.reshape(-1, rec)
    d, c = {}, 0
    for nm, n in fields:
        d[nm] = a[:, c] if n == 1 else a[:, c:c + n]
        c += n
    return head, d
