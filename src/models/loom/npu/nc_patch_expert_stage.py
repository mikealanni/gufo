import pathlib, sys

pkg = pathlib.Path(sys.argv[1])
kernels = pkg / 'program/kernel/nc_moe_mxfp4_pf.loom'
NAME = 'nc_moe_pf_up_tm128_t6'
text = kernels.read_text()
lines = text.split('\n')
start = next(i for i, l in enumerate(lines) if l.startswith(f'kernel.def export("{NAME}")'))
end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith(('kernel.def ', 'func.def ')))
body = lines[start:end]
phase = next(i for i, l in enumerate(body) if '// Phase 1: K = 64..127' in l)
leave = next(i for i in range(phase, len(body)) if body[i].lstrip().startswith('scf.yield %m0_0_b3_hi'))
barriers = [i for i, l in enumerate(body) if 'kernel.barrier<workgroup>' in l]
drop = {max(i for i in barriers if i < phase), max(i for i in barriers if i < leave)}
if len(drop) != 2:
    raise SystemExit(f'barriers {drop}')
new = []
for i, line in enumerate(body):
    if i in drop:
        continue
    if phase <= i < leave:
        line = line.replace('%x_stage_v[', '%x_stage_b_v[')
    new.append(line)
    if line.lstrip().startswith('%x_stage_v = buffer.view'):
        new.append('    %o_stage_b = index.constant 18432 : offset')
        new.append('    %x_stage_b_v = buffer.view %x_stage[%o_stage_b] : buffer -> view<128x72xf16>')
new = '\n'.join(new)
if new.count('%o_xlds = index.constant 18432 : offset') != 1:
    raise SystemExit('stage size')
new = new.replace('%o_xlds = index.constant 18432 : offset', '%o_xlds = index.constant 36864 : offset')
text = '\n'.join(lines[:start] + [new] + lines[end:])
kernels.write_text(text)
print('dropped barriers', len(drop))
