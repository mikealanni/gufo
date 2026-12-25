#!/usr/bin/env python3
"""Prefill NemoChonk chunks above 5632 rows as two interleaved 5632-row blocks, in a copy of its stock package.

    nc_patch_two_bank.py PACKAGE_COPY [--npu-min ROWS]

Each layer runs as A.pre, B.ffn (previous layer), A.mid, B.pre, A.ffn, B.mid. A program that offloads the GDN
projection through `nxg_wait` thereby waits after other work has run; without an offload only the order changes.
"""
import argparse
import pathlib
import re

BANK, RES_ROW = 5632, 36864
B_DOOR = 1024
B_SHIFT = {"door": B_DOOR, "a": 64 << 20, "c": 256 << 20}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('package', type=pathlib.Path)
ap.add_argument('--npu-min', type=int, help="smallest block the offload takes, in place of the package's")
args = ap.parse_args()
pkg = args.package
prog = pkg / 'program'


def own(rel: str) -> pathlib.Path:
    path = pkg / rel
    data = path.read_text()
    path.unlink()
    if not path.parent.resolve().is_relative_to(pkg.resolve()):
        raise SystemExit(f'{path} leaves the package copy')
    path.write_text(data)
    return path


def sub(text: str, old: str, new: str, count: int = 1) -> str:
    if text.count(old) != count:
        raise SystemExit(f'{old[:80]!r}: {text.count(old)} != {count}')
    return text.replace(old, new)


path = own('program/nc_verify.loom')
src = path.read_text()
start = src.index('command.def public @nc_verify() launch(')
end = src.index('\n  command.return', start)
head_end = src.index('{\n', start) + 2
header, body = src[start:head_end], src[head_end:end]
tail = src[end:src.index('\n}', end) + 2]
params = set(re.findall(r'(%\w+):', header))

parts = re.split(r'(?m)^(?=  // ---- )', body)
final_at = next(i for i, p in enumerate(parts) if p.startswith('  // ---- Final Readout'))
preamble, layers, final = parts[0], parts[1:final_at], ''.join(parts[final_at:])
if len(layers) != 40:
    raise SystemExit(f'expected 40 layers, found {len(layers)}')

maps = {
    'a': {'%orig_epoch': '%bk_ep_a', '%orig_input_tokens': '%bk_in_a'},
    'b': {'%orig_epoch': '%bk_ep_b', '%orig_input_tokens': '%bk_in_b', '%residual': '%bk_res_b'},
}


def depth0(lines: list) -> list:
    spans, depth, start = [], 0, 0
    for i, line in enumerate(lines):
        if depth == 0:
            start = i
        depth += line.count('{') - line.count('}')
        if depth == 0:
            spans.append((start, i + 1))
    return spans


def hoist(layer: str) -> tuple:
    lines = layer.split('\n')
    am = [i for i, row in enumerate(lines) if re.match(r'  %b\d+_am(?:__B)? = command\.parameter', row)]
    if len(am) != 1:
        raise SystemExit(f'ffn split point: {len(am)}')
    if '@nxg_wait[' not in layer:
        return '', '\n'.join(lines[:am[0]]) + '\n', '\n'.join(lines[am[0]:])
    first, last = next((a, b) for a, b in depth0(lines) if any('@nxg_wait[' in row for row in lines[a:b]))
    block, consts, tail, stack = [], [], [], []
    conds = None
    for line in lines[first:last]:
        t = line.strip()
        if re.match(r'%nxg\d+_\w+ = ', t):
            consts.append('  ' + t)
            continue
        if t.startswith('kernel.launch @nxg_wait[') or t.startswith('kernel.launch @nxg_unpack['):
            tail.append('  ' + t)
            if conds is None:
                conds = list(stack)
            continue
        m = re.match(r'scf\.if (%\w+) \{', t)
        if m:
            stack.append((m[1], True))
        elif t == '} else {':
            stack[-1] = (stack[-1][0], False)
        elif t == '}':
            stack.pop()
        block.append(line)
    name = re.search(r'@nxg_wait\[(%nxg\d+)_on(__B)?\]', tail[0])
    name, bank = name[1], name[2] or ''
    guard = []
    for suffix in ('on', 'take'):
        value = f'{name}_{suffix}{bank}'
        for i, (cond, truth) in enumerate(reversed(conds)):
            out = f'{name}_{suffix}g{i}{bank}'
            pick = f'{value}, {name}_zero{bank}' if truth else f'{name}_zero{bank}, {value}'
            guard.append(f'  {out} = scf.select {cond}, {pick} : index')
            value = out
        tail = [row.replace(f'[{name}_{suffix}{bank}]', f'[{value}]') for row in tail]
    zero = [row for row in consts if row.strip().startswith(f'{name}_zero{bank} ')]
    if len(zero) != 1 or len(tail) != 2:
        raise SystemExit('unexpected offload block')
    pre = lines[:first] + consts + block
    mid = guard + tail + lines[last:am[0]]
    return '\n'.join(pre) + '\n', '\n'.join(mid) + '\n', '\n'.join(lines[am[0]:])


def bank_text(text: str, which: str) -> str:
    def name(m: re.Match) -> str:
        n = m[0]
        if n in maps[which]:
            return maps[which][n]
        return n if which == 'a' or n in params else n + "__B"
    return re.sub(r'%[A-Za-z_]\w*', name, text)


prelude = f'''  %bk_cap = config.get @qwen38.packet_capacity : index
  %bk_o112 = index.constant 112 : offset
  %bk_o32 = index.constant 32 : offset
  %bk_body = index.scale %bk_cap, %bk_o112 : index, offset -> offset
  %bk_ep_sz = index.add %bk_o32, %bk_body : offset
  %bk_in_sz = index.scale %bk_cap, %bk_o32 : index, offset -> offset
  %bk_rows = index.constant {BANK} : index
  %bk_res_row = index.constant {RES_ROW} : offset
  %bk_res_sz = index.scale %bk_rows, %bk_res_row : index, offset -> offset
  %bk_ep_a = buffer.alloca<global> align(16) %bk_ep_sz : buffer
  %bk_ep_b = buffer.alloca<global> align(16) %bk_ep_sz : buffer
  %bk_in_a = buffer.alloca<global> align(16) %bk_in_sz : buffer
  %bk_in_b = buffer.alloca<global> align(16) %bk_in_sz : buffer
  %bk_res_b = buffer.alloca<global> align(256) %bk_res_sz : buffer
  kernel.launch @nc_bank_split(%orig_epoch, %orig_input_tokens, %bk_ep_a, %bk_in_a, %bk_ep_b, %bk_in_b) : (buffer, buffer, buffer, buffer, buffer, buffer)
'''

hc = re.search(r'(?m)^  kernel\.launch @nc_hc_read_norm\[%n_tok\]\(%residual, .*\n', final)
copy = re.search(r'(?m)^  scf\.if %do_copy_hf \{\n.*nc_copy_hfinal_to_residual.*\n  \}\n', final)
if not hc or not copy:
    raise SystemExit('final readout not found')
head_a = final[:hc.end()] + '  kernel.launch @nc_copy_hfinal_to_residual[%n_tok](%big_ws_a, %residual) : [index](buffer, buffer)\n'
tail_b = bank_text(final, 'b').replace('%bk_res_b', '%residual')
tail_b = sub(tail_b, '@nc_hc_read_norm[%n_tok__B](%residual,', '@nc_hc_read_norm[%n_tok__B](%bk_res_b,')
tail_b, n = re.subn(r'(?m)^  scf\.if %do_copy_hf__B \{\n.*nc_copy_hfinal_to_residual.*\n  \}\n',
                    '  kernel.launch @nc_bank_copy[%n_tok__B](%big_ws_a__B, %residual) : [index](buffer, buffer)\n', tail_b)
if n != 1:
    raise SystemExit('bank B copy not replaced')

publish = tail_b.index('  kernel.launch @qwen38_accept_spans(')
publish = tail_b.rindex('\n', 0, publish) + 1
tail_b = tail_b[:publish] + tail_b[publish:].replace('%bk_ep_b', '%orig_epoch').replace('%bk_in_b', '%orig_input_tokens')
tail_b = sub(tail_b, '@qwen38_accept_spans(%mixed_in__B, %verif_w__B, %max_tok__B,', '@qwen38_accept_spans(%mixed_in__B, %verif_w__B, %pkt_cap__B,')

def door_b(m: re.Match) -> str:
    return f'{m[1]}{int(m[3]) + B_SHIFT[m[2]]}{m[4]}'


layers_b = [re.sub(r'(%nxg\d+_(door|a|c)__B = index\.constant )(\d+)( : offset)', door_b, bank_text(layer, 'b')) for layer in layers]
out = [prelude, bank_text(preamble, 'a'), bank_text(preamble, 'b')]
held = ''
for layer, other in zip(layers, layers_b):
    pre, mid, ffn = hoist(bank_text(layer, 'a'))
    pre_b, mid_b, ffn_b = hoist(other)
    out += [pre, held, mid, pre_b, ffn, mid_b]
    held = ffn_b
out.append(held)
out += [bank_text(head_a, 'a'), tail_b]
command = header.replace('@nc_verify(', '@nc_vbank(') + ''.join(out) + tail

decls = ('kernel.decl @nc_bank_split() launch(%epoch: buffer, %in_tok: buffer, %ep_a: buffer, %in_a: buffer, %ep_b: buffer, %in_b: buffer)\n'
         'kernel.decl @nc_bank_copy(%n_tokens: index) launch(%src: buffer, %dst: buffer)\n')
if args.npu_min is not None:
    command = re.sub(r'(%nxg\d+_min(?:__B)? = index\.constant )\d+( : index)', lambda m: f'{m[1]}{args.npu_min}{m[2]}', command)
src = src[:start] + decls + src[start:].rstrip('\n') + '\n\n' + command + '\n'
path.write_text(src)

(prog / 'kernel' / 'nc_bank.loom').write_text(pathlib.Path(__file__).with_name('nc_bank.loom').read_text())

model = own('model.json')
model.write_text(sub(model.read_text(), '"program/kernel/nc_split_epoch.loom",', '"program/kernel/nc_split_epoch.loom",\n    "program/kernel/nc_bank.loom",') if '"program/kernel/nc_split_epoch.loom",' in model.read_text() else sub(model.read_text(), '"program/kernel/nc_split_epoch.loom"', '"program/kernel/nc_split_epoch.loom",\n    "program/kernel/nc_bank.loom"'))

prep = own('program/nc_prepare.loom')
text = prep.read_text()
text = sub(text, 'global.rodata.def @nc_verify_root = bytes("6e635f766572696679")',
           'global.rodata.def @nc_vbank_root = bytes("6e635f7662616e6b")\nglobal.rodata.def @nc_verify_root = bytes("6e635f766572696679")')
text = sub(text, '  func.call @config_i64(%stage, %max_tok_key, %max_tokens) : (i32, buffer, i64)\n',
           '  %bk_lim = scalar.constant 5632 : i64\n  %bk_clamped = scalar.minui %max_tokens, %bk_lim : i64\n  func.call @config_i64(%stage, %max_tok_key, %bk_clamped) : (i32, buffer, i64)\n')
text = sub(text, '  func.call @config_i64(%ws_pf, %max_tok_key, %packet_capacity) : (i32, buffer, i64)\n',
           '  %bk_lim_w = scalar.constant 5632 : i64\n  %bk_clamped_w = scalar.minui %packet_capacity, %bk_lim_w : i64\n  func.call @config_i64(%ws_pf, %max_tok_key, %bk_clamped_w) : (i32, buffer, i64)\n')
text = sub(text, '%limit = scalar.constant 5632 : i64', '%limit = scalar.constant 11264 : i64')
a0 = text.index('  %s_f2k = scf.if %need_tm128_hi -> (i32) {')
a1 = text.index('\n  }\n', a0) + 5
block = text[a0:a1]
bank_block = (block.replace('%s_f2k = ', '%s_bank = ').replace('%need_tm128_hi', '%need_bank').replace('%st', '%st_bk')
              .replace('@nc_declare_stage(%root,', '@nc_declare_stage(%bk_root,').replace('scf.yield %s_tm128 : i32', 'scf.yield %st_none : i32'))
head = ('  %bk_5632 = scalar.constant 5632 : i64\n  %need_bank = scalar.cmpi ugt, %packet_capacity, %bk_5632 : i64\n'
        '  %bk_root = global.load @nc_vbank_root : buffer\n  %st_none = scalar.constant 0 : i32\n')
text = text[:a1] + head + bank_block + text[a1:]
text = sub(text, 'view.store %c0_i32,      %prov[33] : i32, view<34xi32>', 'view.store %s_bank,      %prov[33] : i32, view<34xi32>')
text = sub(text, '  %s_dec16     = view.load %words[31] : view<34xi32> -> i32\n',
           '  %s_dec16     = view.load %words[31] : view<34xi32> -> i32\n  %s_bank      = view.load %words[33] : view<34xi32> -> i32\n')
text = sub(text, '  %text_base   = scf.select %gt4096, %s_f2k,   %t4 : i32\n',
           '  %bk_t5632    = scalar.constant 5632 : i32\n  %bk_gt       = scalar.cmpi sgt, %token_count, %bk_t5632 : i32\n'
           '  %bk_base     = scf.select %gt4096, %s_f2k,   %t4 : i32\n  %text_base   = scf.select %bk_gt, %s_bank, %bk_base : i32\n')
meta = model.read_text().replace('"prefill_capacity": 5632', '"prefill_capacity": 11264').replace('"maximum": 5632', '"maximum": 11264')
model.write_text(meta)
prep.write_text(text)
print('two-bank verify bytes', len(command))
