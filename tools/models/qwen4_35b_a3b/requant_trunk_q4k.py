#!/usr/bin/env python3
import argparse
import multiprocessing as mp
import os
import struct
import time

import gguf
import numpy as np

Q4_K_TYPE = 12
Q5_K_TYPE = 13
Q6_K_TYPE = 14
Q6_K_BLOCK_BYTES = 210
Q5_K_BLOCK_BYTES = 176
Q8_0_TYPE = 8
ALIGN = 32
TRUNK_NAMES = ("attn_qkv_gate", "ssm_out", "attn_q.", "attn_output", "attn_k.", "attn_v.")
EXP_NAMES = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
EXP_CHUNK_BLOCKS = 65536
COPY_CHUNK = 1 << 28
Q4_K_BLOCK_BYTES = 144
Q8_0_BLOCK_BYTES = 34
QK_K = 256
SUB_BLOCKS = 8
SUB_WIDTH = 32
SCALE_LEVELS = 63.0
CODE_LEVELS = 15
SEARCH_STEPS = 20
SEARCH_MIN = -1.0
SEARCH_DELTA = 0.1
ENCODE_ROWS = 1024
POOL_SIZE = 28


def search_sub_blocks(sb, w):
    mn = np.minimum(sb.min(-1), 0.0)
    mx = sb.max(-1)
    span = mx - mn
    flat = span <= 0
    span_safe = np.where(flat, 1.0, span)
    sum_w = w.sum(-1)
    sum_x = (w * sb).sum(-1)

    def evaluate(iscale):
        codes = np.clip(np.rint(iscale[:, None] * (sb - mn[:, None])), 0, CODE_LEVELS)
        sl = (w * codes).sum(-1)
        sl2 = (w * codes * codes).sum(-1)
        sxl = (w * codes * sb).sum(-1)
        det = sum_w * sl2 - sl * sl
        ok = det > 0
        det_safe = np.where(ok, det, 1.0)
        scale = np.where(ok, (sum_w * sxl - sum_x * sl) / det_safe, 0.0)
        offset = np.where(ok, (sl2 * sum_x - sl * sxl) / det_safe, 0.0)
        positive = offset > 0
        scale = np.where(positive, sxl / np.where(sl2 > 0, sl2, 1.0), scale)
        offset = np.where(positive, 0.0, offset)
        err = (w * (scale[:, None] * codes + offset[:, None] - sb) ** 2).sum(-1)
        return scale, offset, err, ok

    iscale0 = CODE_LEVELS / span_safe
    codes0 = np.clip(np.rint(iscale0[:, None] * (sb - mn[:, None])), 0, CODE_LEVELS)
    best_scale = 1.0 / iscale0
    best_offset = mn.copy()
    best_err = (w * (best_scale[:, None] * codes0 + mn[:, None] - sb) ** 2).sum(-1)
    for k in range(SEARCH_STEPS + 1):
        iscale = (SEARCH_MIN + SEARCH_DELTA * k + CODE_LEVELS) / span_safe
        scale, offset, err, ok = evaluate(iscale)
        better = ok & (err < best_err)
        best_err = np.where(better, err, best_err)
        best_scale = np.where(better, scale, best_scale)
        best_offset = np.where(better, offset, best_offset)
    best_scale = np.where(flat, 0.0, best_scale)
    best_offset = np.where(flat, mn, best_offset)
    return best_scale, -best_offset


def quantize_q4_k(x):
    nb = x.shape[0]
    sb = x.reshape(nb, SUB_BLOCKS, SUB_WIDTH)
    rms = np.sqrt((x * x).mean(-1))
    w = (rms[:, None, None] + np.abs(sb)).reshape(nb * SUB_BLOCKS, SUB_WIDTH).astype(np.float64)
    scale, minimum = search_sub_blocks(sb.reshape(nb * SUB_BLOCKS, SUB_WIDTH).astype(np.float64), w)
    scale = scale.reshape(nb, SUB_BLOCKS)
    minimum = minimum.reshape(nb, SUB_BLOCKS)
    d16 = (scale.max(-1) / SCALE_LEVELS).astype(np.float16)
    dmin16 = (minimum.max(-1) / SCALE_LEVELS).astype(np.float16)
    d = d16.astype(np.float32)
    dmin = dmin16.astype(np.float32)
    inv_d = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0)
    inv_dmin = np.where(dmin != 0, 1.0 / np.where(dmin == 0, 1, dmin), 0.0)
    sc = np.clip(np.rint(scale * inv_d[:, None]), 0, 63).astype(np.int32)
    mm = np.clip(np.rint(minimum * inv_dmin[:, None]), 0, 63).astype(np.int32)
    step = d[:, None] * sc
    shift = dmin[:, None] * mm
    inv_step = np.where(step != 0, 1.0 / np.where(step == 0, 1, step), 0.0)
    codes = np.clip(np.rint((sb + shift[..., None]) * inv_step[..., None]), 0, CODE_LEVELS).astype(np.uint8)
    scales = np.zeros((nb, 12), np.uint8)
    for j in range(SUB_BLOCKS):
        if j < 4:
            scales[:, j] = sc[:, j]
            scales[:, j + 4] = mm[:, j]
        else:
            scales[:, j + 4] = (sc[:, j] & 15) | ((mm[:, j] & 15) << 4)
            scales[:, j - 4] |= ((sc[:, j] >> 4) << 6).astype(np.uint8)
            scales[:, j] |= ((mm[:, j] >> 4) << 6).astype(np.uint8)
    qs = np.empty((nb, 4, SUB_WIDTH), np.uint8)
    for k in range(4):
        qs[:, k] = codes[:, 2 * k] | (codes[:, 2 * k + 1] << 4)
    out = np.empty((nb, Q4_K_BLOCK_BYTES), np.uint8)
    out[:, 0:2] = d16.reshape(nb, 1).view(np.uint8)
    out[:, 2:4] = dmin16.reshape(nb, 1).view(np.uint8)
    out[:, 4:16] = scales
    out[:, 16:] = qs.reshape(nb, 128)
    return out


def quantize_q6_k(x):
    nb=x.shape[0];sb=x.reshape(nb,16,16)
    amax_i=np.abs(sb).argmax(-1);mx=np.take_along_axis(sb,amax_i[...,None],-1)[...,0]
    best=None
    for k in np.linspace(-30.5,-33.5,13):
        iscale=np.where(mx!=0,k/np.where(mx==0,1,mx),0.0).astype(np.float32)
        q=np.clip(np.rint(sb*iscale[...,None]),-32,31)
        sc=np.where(iscale!=0,1.0/np.where(iscale==0,1,iscale),0.0)
        err=((sb-q*sc[...,None])**2).sum(-1)
        if best is None: best=[err,sc]
        else:
            m=err<best[0];best[0]=np.where(m,err,best[0]);best[1]=np.where(m,sc,best[1])
    sc=best[1]
    mxs=np.abs(sc).argmax(-1);smax=np.take_along_axis(sc,mxs[:,None],-1)[:,0]
    d=smax/127.0;d16=d.astype(np.float16);df=d16.astype(np.float32)
    isc=np.where(df!=0,1.0/np.where(df==0,1,df),0.0)
    sci=np.clip(np.rint(sc*isc[:,None]),-128,127).astype(np.int8)
    ds=df[:,None]*sci.astype(np.float32)
    inv=np.where(ds!=0,1.0/np.where(ds==0,1,ds),0.0)
    L=np.clip(np.rint(sb*inv[...,None]),-32,31).astype(np.int32)+32
    L=L.reshape(nb,2,4,32)  # half, quarter, l
    ql=np.empty((nb,2,64),np.uint8);qh=np.empty((nb,2,32),np.uint8)
    ql[:,:,:32]=(L[:,:,0]&15)|((L[:,:,2]&15)<<4);ql[:,:,32:]=(L[:,:,1]&15)|((L[:,:,3]&15)<<4)
    qh[:]=(L[:,:,0]>>4)|((L[:,:,1]>>4)<<2)|((L[:,:,2]>>4)<<4)|((L[:,:,3]>>4)<<6)
    out=np.empty((nb,210),np.uint8);out[:,:128]=ql.reshape(nb,128);out[:,128:192]=qh.reshape(nb,64)
    out[:,192:208]=sci.view(np.uint8);out[:,208:]=d16.reshape(nb,1).view(np.uint8)
    return out


def dequantize_q8_0(buf, rows, cols):
    blocks = buf.reshape(rows, cols // SUB_WIDTH, Q8_0_BLOCK_BYTES)
    d = blocks[..., :2].copy().view(np.float16).astype(np.float32)
    return (blocks[..., 2:].view(np.int8).astype(np.float32) * d).reshape(rows, cols)


def dequantize_q6_k(buf, rows, cols):
    nb = rows * (cols // QK_K)
    raw = buf.reshape(nb, Q6_K_BLOCK_BYTES)
    ql = raw[:, :128].reshape(nb, 2, 64)
    qh = raw[:, 128:192].reshape(nb, 2, 32)
    sc = raw[:, 192:208].copy().view(np.int8).astype(np.float32).reshape(nb, 2, 8)
    d = raw[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(nb, 1, 1)
    q1 = ((ql[:, :, :32] & 0x0F) | (((qh >> 0) & 3) << 4)).astype(np.int32) - 32
    q2 = ((ql[:, :, 32:] & 0x0F) | (((qh >> 2) & 3) << 4)).astype(np.int32) - 32
    q3 = ((ql[:, :, :32] >> 4) | (((qh >> 4) & 3) << 4)).astype(np.int32) - 32
    q4 = ((ql[:, :, 32:] >> 4) | (((qh >> 6) & 3) << 4)).astype(np.int32) - 32
    # Match ggml block_q6_K layout: two 128-element halves, each 4 quarters of 32
    is_ = np.arange(32) // 16
    out = np.empty((nb, 2, 4, 32), dtype=np.float32)
    out[:, :, 0, :] = d * sc[:, :, is_ + 0] * q1
    out[:, :, 1, :] = d * sc[:, :, is_ + 2] * q2
    out[:, :, 2, :] = d * sc[:, :, is_ + 4] * q3
    out[:, :, 3, :] = d * sc[:, :, is_ + 6] * q4
    return out.reshape(rows, cols)


def dequantize_q5_k(buf, rows, cols):
    # Mirrors Q5Value in src/runtime/quant/ggml_dequant.cpp (canonical layout):
    # block_q5_K = { u16 d; u16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] }.
    nb = rows * (cols // QK_K)
    raw = buf.reshape(nb, Q5_K_BLOCK_BYTES)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    dmin = raw[:, 2:4].copy().view(np.float16).astype(np.float32)
    scales = raw[:, 4:16]
    qh = raw[:, 16:48]
    qs = raw[:, 48:176]
    sc8 = np.empty((nb, 8), np.uint8)
    mn8 = np.empty((nb, 8), np.uint8)
    for j in range(4):
        sc8[:, j] = scales[:, j] & 0x3F
        mn8[:, j] = scales[:, j + 4] & 0x3F
    for j in range(4, 8):
        sc8[:, j] = (scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4)
        mn8[:, j] = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    idx = np.arange(QK_K)
    gg = idx // 64
    wv = idx % 64
    lane = wv % 32
    lohalf = wv < 32
    qb = qs[:, gg * 32 + lane]
    quant4 = np.where(lohalf, qb & 0x0F, qb >> 4)
    bit = (2 * gg + np.where(lohalf, 0, 1)).astype(np.uint8)
    quant = quant4 + (((qh[:, lane] >> bit) & 1) << 4)
    sis = 2 * gg + np.where(lohalf, 0, 1)
    val = d * sc8[:, sis] * quant.astype(np.float32) - dmin * mn8[:, sis]
    return val.reshape(rows, cols)


def write_at(path, offset, data):
    fd = os.open(path, os.O_WRONLY)
    os.pwrite(fd, data.tobytes(), offset)
    os.close(fd)


def run_task(task):
    kind, src, out, src_offset, size_or_rows, cols, dst, dst_type = task
    if kind == "requant":
        fd = os.open(src, os.O_RDONLY)
        raw = np.frombuffer(os.pread(fd, size_or_rows * cols // SUB_WIDTH * Q8_0_BLOCK_BYTES, src_offset), np.uint8)
        os.close(fd)
        x = dequantize_q8_0(raw, size_or_rows, cols).reshape(-1, QK_K)
        quantize = quantize_q6_k if dst_type == Q6_K_TYPE else quantize_q4_k
        packed = np.concatenate([quantize(x[i:i + ENCODE_ROWS]) for i in range(0, len(x), ENCODE_ROWS)])
        write_at(out, dst, packed)
        return 1
    if kind == "requant_q6k":
        fd = os.open(src, os.O_RDONLY)
        raw = np.frombuffer(os.pread(fd, size_or_rows * cols // QK_K * Q6_K_BLOCK_BYTES, src_offset), np.uint8)
        os.close(fd)
        x = dequantize_q6_k(raw, size_or_rows, cols).reshape(-1, QK_K)
        packed = np.concatenate([quantize_q4_k(x[i:i + ENCODE_ROWS]) for i in range(0, len(x), ENCODE_ROWS)])
        write_at(out, dst, packed)
        return 1
    if kind == "requant_q5k":
        fd = os.open(src, os.O_RDONLY)
        raw = np.frombuffer(os.pread(fd, size_or_rows * Q5_K_BLOCK_BYTES, src_offset), np.uint8)
        os.close(fd)
        x = dequantize_q5_k(raw, size_or_rows, QK_K).reshape(-1, QK_K)
        packed = np.concatenate([quantize_q4_k(x[i:i + ENCODE_ROWS]) for i in range(0, len(x), ENCODE_ROWS)])
        write_at(out, dst, packed)
        return 1
    fi = os.open(src, os.O_RDONLY)
    fo = os.open(out, os.O_WRONLY)
    pos = 0
    while pos < size_or_rows:
        n = min(COPY_CHUNK, size_or_rows - pos)
        os.pwrite(fo, os.pread(fi, n, src_offset + pos), dst + pos)
        pos += n
    os.close(fi)
    os.close(fo)
    return 1


def is_trunk(tensor, shape, names=TRUNK_NAMES, skip=()):
    return (
        not any(tensor.name.startswith(f"blk.{n}.") for n in skip)
        and int(tensor.tensor_type) == Q8_0_TYPE
        and len(shape) == 2
        and shape[0] % QK_K == 0
        and any(name in tensor.name for name in names)
    )


def main():
    parser = argparse.ArgumentParser(
        description="Re-encode the Q8_0 attention, GDN and output projections of a Qwen4-35B-A3B shard as Q4_K."
    )
    parser.add_argument("--shard1", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--type", choices=("q4k", "q6k"), default="q4k")
    parser.add_argument("--names", default=",".join(TRUNK_NAMES))
    parser.add_argument("--skip-layers", default="", help="Comma list of layer indices kept in their source type.")
    parser.add_argument("--head-q4k", action="store_true", help="Requantize Q6_K output.weight to Q4_K.")
    parser.add_argument("--exps", action="store_true", help="Requantize routed-expert Q5_K/Q6_K tensors (ffn_{gate,up,down}_exps) to Q4_K.")
    parser.add_argument("--jobs", type=int, default=POOL_SIZE)
    args = parser.parse_args()
    names = tuple(args.names.split(","))
    skip = tuple(x for x in args.skip_layers.split(",") if x)
    dst_type = Q6_K_TYPE if args.type == "q6k" else Q4_K_TYPE
    block_bytes = Q6_K_BLOCK_BYTES if args.type == "q6k" else Q4_K_BLOCK_BYTES
    src1 = args.shard1
    src2 = os.path.realpath(src1.replace("00001-of-00002", "00002-of-00002"))
    os.makedirs(args.out_dir, exist_ok=True)
    out1 = os.path.join(args.out_dir, os.path.basename(src1))
    out2 = os.path.join(args.out_dir, os.path.basename(src2) if os.path.islink(src2) else os.path.basename(src1).replace("00001-of-00002", "00002-of-00002"))
    reader = gguf.GGUFReader(src1)
    kv_end = reader.tensors[0].field.offset
    infos = []
    tasks = []
    offset = 0
    for t in reader.tensors:
        shape = [int(x) for x in t.shape]
        trunk = is_trunk(t, shape, names, skip)
        head4k = (
            args.head_q4k
            and t.name == "output.weight"
            and int(t.tensor_type) == Q6_K_TYPE
            and len(shape) == 2
            and shape[0] % QK_K == 0
        )
        if head4k:
            size = int(np.prod(shape)) // QK_K * Q4_K_BLOCK_BYTES
            offset = (offset + ALIGN - 1) // ALIGN * ALIGN
            infos.append((t.name, shape, Q4_K_TYPE, offset))
            rows, cols = shape[1], shape[0]
            in_row_bytes = cols // QK_K * Q6_K_BLOCK_BYTES
            out_row_bytes = cols // QK_K * Q4_K_BLOCK_BYTES
            chunk_rows = 8192
            for r0 in range(0, rows, chunk_rows):
                nr = min(chunk_rows, rows - r0)
                tasks.append(["requant_q6k", src1, out1, int(t.data_offset) + r0 * in_row_bytes, nr, cols, offset + r0 * out_row_bytes, Q4_K_TYPE])
            offset += size
            continue
        exp4k = (
            args.exps
            and len(shape) == 3
            and shape[-1] == QK_K
            and any(name in t.name for name in EXP_NAMES)
            and int(t.tensor_type) in (Q5_K_TYPE, Q6_K_TYPE)
        )
        if exp4k:
            blocks = int(np.prod(shape)) // QK_K
            size = blocks * Q4_K_BLOCK_BYTES
            offset = (offset + ALIGN - 1) // ALIGN * ALIGN
            infos.append((t.name, shape, Q4_K_TYPE, offset))
            is_q6 = int(t.tensor_type) == Q6_K_TYPE
            src_kind = "requant_q6k" if is_q6 else "requant_q5k"
            src_bb = Q6_K_BLOCK_BYTES if is_q6 else Q5_K_BLOCK_BYTES
            for b0 in range(0, blocks, EXP_CHUNK_BLOCKS):
                nb = min(EXP_CHUNK_BLOCKS, blocks - b0)
                tasks.append([src_kind, src1, out1, int(t.data_offset) + b0 * src_bb, nb, QK_K, offset + b0 * Q4_K_BLOCK_BYTES, Q4_K_TYPE])
            offset += size
            continue
        size = int(np.prod(shape)) // QK_K * block_bytes if trunk else int(t.n_bytes)
        offset = (offset + ALIGN - 1) // ALIGN * ALIGN
        infos.append((t.name, shape, dst_type if trunk else int(t.tensor_type), offset))
        if trunk:
            tasks.append(["requant", src1, out1, int(t.data_offset), shape[1], shape[0], offset, dst_type])
        else:
            tasks.append(["copy", src1, out1, int(t.data_offset), size, 0, offset, 0])
        offset += size
    total = (offset + ALIGN - 1) // ALIGN * ALIGN
    header = open(src1, "rb").read(kv_end)
    table = bytearray()
    for name, shape, typ, off in infos:
        nb = name.encode()
        table += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(shape))
        table += b"".join(struct.pack("<Q", s) for s in shape)
        table += struct.pack("<I", typ) + struct.pack("<Q", off)
    head = header + bytes(table)
    data_start = (len(head) + ALIGN - 1) // ALIGN * ALIGN
    for t in tasks:
        t[6] += data_start
    with open(out1, "wb") as f:
        f.write(head)
        f.truncate(data_start + total)
    if os.path.lexists(out2):
        os.remove(out2)
    os.symlink(src2, out2)
    start = time.time()
    with mp.Pool(args.jobs) as pool:
        done = 0
        for _ in pool.imap_unordered(run_task, [tuple(t) for t in tasks], chunksize=1):
            done += 1
            if done % 50 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} tasks {time.time() - start:.0f}s", flush=True)
    print(f"wrote {out1} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
