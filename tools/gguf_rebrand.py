#!/usr/bin/env python3
"""Rewrite GGUF metadata strings (rebrand) while copying tensor data verbatim."""
import struct, sys, shutil, os

TYPES = {0:'u8',1:'i8',2:'u16',3:'i16',4:'u32',5:'i32',6:'f32',7:'bool',8:'string',9:'array',10:'u64',11:'i64',12:'f64'}
FMT = {'u8':'<B','i8':'<b','u16':'<H','i16':'<h','u32':'<I','i32':'<i','f32':'<f','u64':'<Q','i64':'<q','f64':'<d','bool':'<?'}
TYPE_BY_NAME = {v:k for k,v in TYPES.items()}

def read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n)

def read_val(f, tname):
    if tname in FMT:
        return struct.unpack(FMT[tname], f.read(struct.calcsize(FMT[tname])))[0]
    if tname == 'string':
        return read_str(f)
    if tname == 'array':
        et = struct.unpack('<I', f.read(4))[0]
        etn = TYPES[et]
        n = struct.unpack('<Q', f.read(8))[0]
        return (etn, [read_val(f, etn) for _ in range(n)])
    raise ValueError(tname)

def write_str(buf, s):
    if isinstance(s, str): s = s.encode()
    buf += struct.pack('<Q', len(s)) + s
    return buf

def write_val(buf, tname, v):
    if tname in FMT:
        return buf + struct.pack(FMT[tname], v)
    if tname == 'string':
        return write_str(buf, v)
    if tname == 'array':
        etn, vals = v
        buf += struct.pack('<I', TYPE_BY_NAME[etn])
        buf += struct.pack('<Q', len(vals))
        for x in vals:
            buf = write_val(buf, etn, x)
        return buf
    raise ValueError(tname)

def parse(path):
    f = open(path, 'rb')
    magic = f.read(4)
    assert magic == b'GGUF'
    version, n_tensors, n_kv = struct.unpack('<IQQ', f.read(20))
    kvs = []
    for _ in range(n_kv):
        key = read_str(f).decode()
        t = struct.unpack('<I', f.read(4))[0]
        kvs.append((key, TYPES[t], read_val(f, TYPES[t])))
    tis = []
    for _ in range(n_tensors):
        name = read_str(f).decode()
        n_dims = struct.unpack('<I', f.read(4))[0]
        dims = struct.unpack('<' + 'Q'*n_dims, f.read(8*n_dims))
        ttype, off = struct.unpack('<IQ', f.read(12))
        tis.append((name, dims, ttype, off))
    pos = f.tell()
    # data starts at next multiple of alignment (default 32)
    align = 32
    for k, t, v in kvs:
        if k == 'general.alignment':
            align = v
    data_start = (pos + align - 1) // align * align
    return kvs, tis, data_start, version

def rewrite(src, dst, replacements):
    kvs, tis, data_start, version = parse(src)
    out = bytearray()
    out += b'GGUF'
    out += struct.pack('<IQQ', version, len(tis), len(kvs))
    for key, tname, v in kvs:
        if tname == 'string' and isinstance(v, bytes):
            sv = v.decode(errors='replace')
            if key in replacements:
                sv = replacements[key]
                v = sv.encode()
        out = write_str(out, key)
        out += struct.pack('<I', TYPE_BY_NAME[tname])
        out = write_val(out, tname, v)
    for name, dims, ttype, off in tis:
        out = write_str(out, name)
        out += struct.pack('<I', len(dims))
        out += struct.pack('<' + 'Q'*len(dims), *dims)
        out += struct.pack('<IQ', ttype, off)
    align = 32
    pad = (align - len(out) % align) % align
    out += b'\x00' * pad
    fin = open(src, 'rb')
    fin.seek(data_start)
    fout = open(dst, 'wb')
    fout.write(bytes(out))
    shutil.copyfileobj(fin, fout, 1024*1024*32)
    fout.close(); fin.close()
    print('written', dst, os.path.getsize(dst))

if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    rep = {}
    for pair in sys.argv[3:]:
        k, v = pair.split('=', 1)
        rep[k] = v
    rewrite(src, dst, rep)
