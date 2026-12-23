import pathlib, re, sys

pkg = pathlib.Path(sys.argv[1])
ONE = 'nc_hc_write_read_norm_f16_panel_k64_u16'
TWOS = ('nc_hc_write_read_norm_dual_f16_panel_k64_u16', ONE)
STATE = r'(%s\d_c0) = vector\.load %s_v\[%tok, (%c\d), %d0\]'
kernels = pkg / 'program/kernel/nc_hc_fused.loom'
text = kernels.read_text()
lines = text.split('\n')


def body_of(name: str) -> str:
    start = next(i for i, l in enumerate(lines) if l.startswith('kernel.def ') and f'@{name}(' in l)
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith(('kernel.def ', 'func.def '))), len(lines))
    return '\n'.join(lines[start:end])


def once(source: str, pattern: str, repl, count: int = 1) -> str:
    out, found = re.subn(pattern, repl, source)
    if found != count:
        raise SystemExit(f'{pattern}: {found} matches, expected {count}')
    return out


first = body_of(ONE)
first = once(first, r'\n[ \t]*vector\.store %ns[012]_c0, %s_v\[[^\n]*', '', 3)
added = [first.replace(f'@{ONE}(', f'@{ONE}_hold(')]


def applying(name: str) -> str:
    second = body_of(name)
    at = second.index('} launch(')
    close = second.index(') {', at)
    second = second[:close] + ', %pend_arg: buffer, %pmix_arg: buffer, %pww_arg: buffer' + second[close:]
    second = once(second, STATE, lambda m: f'{m[1].replace("%s", "%q")} = vector.load %s_v[%tok, {m[2]}, %d0]', 3)
    call = re.search(r'\n[ \t]*%ns0_c0, %ns1_c0, %ns2_c0 = func\.call @nc_hc_update3_v4\([^\n]*', second)[0]
    types = call[call.index(' : ('):]
    load = re.search(r'\n[ \t]*%u_h0 = vector\.load[^\n]*', second)[0]
    pend = ['%p_v = buffer.view %pend_arg[%o0] : buffer -> view<[%n_tokens]x3072xf16>',
            '%p_h = vector.load %p_v[%tok, %d0] : view<[%n_tokens]x3072xf16> -> vector<4xf16>',
            '%p_c = vector.extf %p_h : vector<4xf16> to vector<4xf32>',
            '%pm_v = buffer.view %pmix_arg[%o0] : buffer -> view<3x3xf32>',
            '%pw_v = buffer.view %pww_arg[%o0] : buffer -> view<3xf32>']
    for i in range(3):
        for j in range(3):
            pend += [f'%pm{i}{j}_s = view.load %pm_v[{i}, {j}] : view<3x3xf32> -> f32', f'%pm{i}{j} = vector.splat %pm{i}{j}_s : vector<4xf32>']
        pend += [f'%pw{i}_s = view.load %pw_v[{i}] : view<3xf32> -> f32', f'%pw{i} = vector.splat %pw{i}_s : vector<4xf32>']
    pend.append('%s0_c0, %s1_c0, %s2_c0 = func.call @nc_hc_update3_v4(' + ', '.join(f'%pm{i}0, %pm{i}1, %pm{i}2, %pw{i}' for i in range(3)) + ', %q0_c0, %q1_c0, %q2_c0, %p_c)' + types)
    second = second.replace(load, load + ''.join('\n  ' + l for l in pend))
    return second.replace(f'@{name}(', f'@{name}_apply(')


added += [applying(name) for name in TWOS]
kernels.write_text(text + '\n\n' + '\n\n'.join(added) + '\n')

verify = pkg / 'program/nc_verify.loom'
parts = re.split(r'(?m)^(?=[ \t]*// ---- blk\.)', verify.read_text())
pairs = {name: 0 for name in TWOS}
producers = 0
for k, part in enumerate(parts):
    a = re.search(rf'(?m)^([ \t]*)kernel\.launch @{ONE}\[%n_tok\]\((%epoch, %residual, (%b\d+_am), (%b\d+_aw), %u_out, [^)]*)\) : (\[index\])\((.*)\)$', part)
    ffn = re.search(r'@nc_moe_pf_lin2_block|relu2_p2p', part)
    block = ffn.start() if ffn else -1
    if not a or not a.start() < block:
        continue
    found = [(n, m) for n in TWOS for m in re.finditer(rf'(?m)^([ \t]*)kernel\.launch @{n}\[%n_tok\]\(([^)]*%u_out[^)]*)\) : (\[index\])\((.*)\)$', part)]
    found = [(n, m) for n, m in found if m.start() > block]
    if not found:
        continue
    for name, b in sorted(found, key=lambda f: -f[1].start()):
        apply = f'{b[1]}kernel.launch @{name}_apply[%n_tok]({b[2]}, %u_hold, {a[3]}, {a[4]}) : {b[3]}({b[4]}, buffer, view<36xi8>, view<12xi8>)'
        if name == ONE:
            apply = f'{b[1]}scf.if %is_gdp_pa {{\n{b[1]}  {apply.lstrip()}\n{b[1]}}} else {{\n{b[1]}  {b[0].lstrip()}\n{b[1]}}}'
        part = part[:b.start()] + apply + part[b.end():]
        pairs[name] += 1
    pad = a[1]
    args = a[2].replace('%u_out', '%u_hold')
    hold = (f'{pad}scf.if %is_gdp_pa {{\n'
            f'{pad}  kernel.launch @{ONE}_hold[%n_tok]({args}) : {a[5]}({a[6]})\n'
            f'{pad}}} else {{\n{pad}  {a[0].lstrip()}\n{pad}}}')
    before = part[:a.start()]
    writer = r'(?m)^([ \t]*)(command\.launch @nc_lin_mt_q8_0_(?:panelA_)?f16out\[[^\n]*%b\d+_wo, %u_out[^\n]*)$'
    before, count = re.subn(writer, lambda m: (f'{m[1]}scf.if %is_gdp_pa {{\n{m[1]}  {m[2].replace("%u_out", "%u_hold")}\n'
                                              f'{m[1]}}} else {{\n{m[1]}  {m[2]}\n{m[1]}}}'), before)
    if not count:
        raise SystemExit(f'segment {k}: no writer')
    producers += count
    parts[k] = before + hold + part[a.end():]
program = ''.join(parts)
program = once(program, r'(?m)^([ \t]*)%u_out = buffer\.alloca<global> align\(16\) %sz_u_out : buffer$', lambda m: f'{m[0]}\n{m[1]}%u_hold = buffer.alloca<global> align(16) %sz_u_out : buffer')
for name, tag, extra in [(ONE, 'hold', '')] + [(n, 'apply', ', %pend_arg: buffer, %pmix_arg: buffer, %pww_arg: buffer') for n in TWOS]:
    program = once(program, rf'(?m)^kernel\.decl @{name}\((.*)\)$', lambda m: f'{m[0]}\nkernel.decl @{name}_{tag}({m[1]}{extra})')
verify.write_text(program)
print('pairs', pairs, 'writers', producers)
