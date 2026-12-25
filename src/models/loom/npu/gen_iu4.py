#!/usr/bin/env python3
"""Generate Muse Glimmer's int4 down projection for K=19968 on uniform-block Q4_K weights.

nxl_q4x quantizes x once to signed int4 (one scale per row and 64 k values) in the Q4_K payload order (byte j holds
k j and j + 32). nxl_gemm_iu4 loads that and the stored weight bytes. Needs one scale and one minimum per 256 weights.

Lane layout of the 16x16x16 int4 matrix op (measured): lhs lane l holds row l % 16, rhs lane l holds column l % 16,
accumulator lane l holds column l % 16 and in slot s row 2 s + l / 16.
"""

TARGET = "amdgpu.target<gfx11-generic> @nxl_wave32 {subgroup_size = 32}\n"
ROWS = 2  # 16-row fragments per wave
COLS = 4  # 16-column fragments per wave
DOWN_K = 19968
STEPS = DOWN_K // 64
# A single-bank launch can use all 8192 rows. The two-bank path reuses
# this same scratch after each down projection has consumed its inputs.
SCALE_OFFSET = 8192 * STEPS * 32
SUM_OFFSET = SCALE_OFFSET + 8192 * STEPS * 4
PAGES = 4  # Q4_K stores four 64-value pages after the shared header.
STEP_CHUNKS = 4  # 16-value chunks per 64-value step


def producer(block_sums: bool = True) -> str:
    """For block sums, each group quantizes four 64-value pages for the same 64 rows.

    Keep the page scales separate. The weight minimum is common to the
    four pages, so sum their scaled code sums once here in the same FP32
    order as the projection. Only the first 64 threads write block sums.
    """
    out = ["""kernel.def target(@nxl_wave32) export("nxl_q4x") @nxl_q4x(%rows: index, %steps: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %tiles = index.div %rows, %c256 : index
  kernel.launch.config workgroups(%tiles, %steps, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %steps_arg: index, %x: buffer, %q_o: offset, %arena: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 256, 8192), multiple_of(%rows_arg, 256)] : index
""", f"  %steps = index.assume %steps_arg [range(%steps_arg, {STEPS}, {STEPS})] : index"]
    add = out.append
    for v in (0, 1, 2, 8, 16, 32, 64, 256, 16384):
        add(f"  %c{v} = index.constant {v} : index")
    add(f"  %s_gap = index.constant {SCALE_OFFSET} : offset")
    add(f"  %t_gap = index.constant {SUM_OFFSET} : offset")
    add("""  %o0 = index.constant 0 : offset
  %o2 = index.constant 2 : offset
  %o4 = index.constant 4 : offset
  %o32 = index.constant 32 : offset
  %zero_i = scalar.constant 0 : i32
  %tiny = scalar.constant 0.000000000000000000000000000001 : f32
  %seven = scalar.constant 7.0 : f32
  %low = vector.splati 15 : vector<32xi8>
  %four = vector.splati 4 : vector<8xi32>
  %tile = kernel.workgroup.id<x> : index""")
    if block_sums:
        add("""  %stripe = kernel.workgroup.id<y> : index
  %wi = kernel.workitem.id<x> : index
  %c4 = index.constant 4 : index
  %wi0 = index.assume %wi [range(%wi, 0, 255)] : index
  %batch = index.div %stripe, %c4 : index
  %slice = index.rem %stripe, %c4 : index
  %page = index.div %wi0, %c64 : index
  %within = index.rem %wi0, %c64 : index
  %lane = index.madd %slice, %c64, %within : index
  %step = index.madd %batch, %c4, %page : index""")
    else:
        add("""  %step = kernel.workgroup.id<y> : index
  %wi = kernel.workitem.id<x> : index
  %lane = index.assume %wi [range(%wi, 0, 255)] : index""")
    add("""  %r0 = index.mul %tile, %c256 : index
  %r1 = index.add %r0, %lane : index
  %row = index.assume %r1 [lt(%r1, %rows)] : index
  %tb = index.mul %tile, %steps : index
  %ts = index.add %tb, %step : index
  %tsm = index.mul %ts, %c16384 : index
  %in_row = index.madd %lane, %c64, %tsm : index
  %in_at = index.scale %in_row, %o2 : index, offset -> offset
  %xv = buffer.view %x[%in_at] : buffer -> view<64xf16>
  %h0 = vector.load %xv[%c0] : view<64xf16> -> vector<32xf16>
  %h1 = vector.load %xv[%c32] : view<64xf16> -> vector<32xf16>""")
    for i in (0, 1):
        add(f"  %f{i} = vector.extf %h{i} : vector<32xf16> to vector<32xf32>")
        add(f"  %a{i} = vector.absf %f{i} : vector<32xf32>")
    add("""  %m0 = vector.reduce<maxnumf> %a0, %tiny : vector<32xf32>, f32
  %m = vector.reduce<maxnumf> %a1, %m0 : vector<32xf32>, f32
  %scale = scalar.divf %m, %seven : f32
  %sv = vector.splat %scale : vector<32xf32>""")
    for i in (0, 1):
        add(f"  %d{i} = vector.divf %f{i}, %sv : vector<32xf32>")
        add(f"  %n{i} = vector.roundf %d{i} : vector<32xf32>")
        add(f"  %b{i} = vector.fptosi %n{i} : vector<32xf32> to vector<32xi8>")
        add(f"  %w{i} = vector.fptosi %n{i} : vector<32xf32> to vector<32xi32>")
        add(f"  %k{i} = vector.andi %b{i}, %low : vector<32xi8>")
        add(f"  %p{i} = vector.bitcast %k{i} : vector<32xi8> to vector<8xi32>")
    add("""  %up = vector.shli %p1, %four : vector<8xi32>
  %words = vector.ori %p0, %up : vector<8xi32>
  %sum0 = vector.reduce<addi> %w0, %zero_i : vector<32xi32>, i32
  %sum = vector.reduce<addi> %w1, %sum0 : vector<32xi32>, i32
  %sumf = scalar.sitofp %sum : i32 to f32
  %part = scalar.mulf %scale, %sumf : f32
  %sm = index.mul %step, %rows : index
  %at = index.add %sm, %row : index
  %qo = index.scale %at, %o32 : index, offset -> offset
  %qat = index.add %q_o, %qo : offset
  %qv = buffer.view %arena[%qat] : buffer -> view<8xi32>
  vector.store %words, %qv[%c0] : vector<8xi32>, view<8xi32>
  %g = index.div %row, %c16 : index
  %in16 = index.rem %row, %c16 : index
  %odd = index.rem %in16, %c2 : index
  %slot = index.div %in16, %c2 : index
  %g16 = index.mul %g, %c16 : index
  %o8 = index.mul %odd, %c8 : index
  %ga = index.add %g16, %o8 : index
  %pos = index.add %ga, %slot : index
  %pa = index.add %sm, %pos : index
  %so = index.scale %pa, %o4 : index, offset -> offset
  %s_at = index.add %q_o, %s_gap : offset
  %t_at = index.add %q_o, %t_gap : offset
  %sat = index.add %s_at, %so : offset
  %sb = buffer.view %arena[%sat] : buffer -> view<1xf32>
  view.store %scale, %sb[%c0] : f32, view<1xf32>""")
    if block_sums:
        add("""  %shared = index.constant 1024 : offset
  %scratch = buffer.alloca<workgroup> align(16) %shared : buffer
  %parts = buffer.view %scratch[%o0] : buffer -> view<4x64xf32>
  view.store %part, %parts[%page, %within] : f32, view<4x64xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %first = index.cmp ult, %wi0, %c64 : index
  scf.if %first {
    %c3 = index.constant 3 : index
    %a0s = view.load %parts[%c0, %within] : view<4x64xf32> -> f32
    %a1s = view.load %parts[%c1, %within] : view<4x64xf32> -> f32
    %a2s = view.load %parts[%c2, %within] : view<4x64xf32> -> f32
    %a3s = view.load %parts[%c3, %within] : view<4x64xf32> -> f32
    %a01 = scalar.addf %a0s, %a1s : f32
    %a012 = scalar.addf %a01, %a2s : f32
    %total = scalar.addf %a012, %a3s : f32
    %si = index.madd %batch, %rows, %pos : index
    %so2 = index.scale %si, %o4 : index, offset -> offset
    %tat = index.add %t_at, %so2 : offset
    %tbv = buffer.view %arena[%tat] : buffer -> view<1xf32>
    view.store %total, %tbv[%c0] : f32, view<1xf32>
  }""")
    else:
        add("""  %tat = index.add %t_at, %so : offset
  %tbv = buffer.view %arena[%tat] : buffer -> view<1xf32>
  view.store %part, %tbv[%c0] : f32, view<1xf32>""")
    add("  kernel.return\n}\n")
    return "\n".join(out)


def gemm(block_sums: bool = True) -> str:
    """Glimmer down projection. A 256 x 128 tile has eight row and two column waves."""
    frags = [(r, c) for r in range(ROWS) for c in range(COLS)]
    names = [f"%out{r}{c}" for r, c in frags]
    types = ["vector<8xf32>"] * len(names)
    out = ["""kernel.def target(@nxl_wave32) export("nxl_gemm_iu4") @nxl_gemm_iu4(%rows: index, %n: index) {
  %c1 = index.constant 1 : index
  %c128 = index.constant 128 : index
  %c256 = index.constant 256 : index
  %c512 = index.constant 512 : index
  %row_tiles = index.div %rows, %c256 : index
  %out_tiles = index.div %n, %c128 : index
  kernel.launch.config workgroups(%row_tiles, %out_tiles, %c1) workgroup_size(%c512, %c1, %c1) : index
} launch(%rows_arg: index, %k_arg: index, %n_arg: index, %q_o: offset, %scales: buffer, %w: buffer, %y: buffer, %arena: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 256, 8192), multiple_of(%rows_arg, 256)] : index
  %n = index.assume %n_arg [range(%n_arg, 128, 262144), multiple_of(%n_arg, 128)] : index"""]
    add = out.append
    for v in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256):
        add(f"  %c{v} = index.constant {v} : index")
    for v in (0, 2, 4, 16, 32, 144):
        add(f"  %o{v} = index.constant {v} : offset")
    add(f"  %k = index.assume %k_arg [range(%k_arg, {DOWN_K}, {DOWN_K})] : index")
    add("  %blocks = index.div %k, %c256 : index")
    add(f"  %k_steps = index.constant {STEPS} : index")
    add("""  %wg_x = kernel.workgroup.id<x> : index
  %wg_y = kernel.workgroup.id<y> : index
  %wave = kernel.subgroup.id : index
  %lane = kernel.subgroup.lane.id : index
  %six_bits = scalar.constant 63 : i32
  %sixteen_i = scalar.constant 16 : i32
  %row_origin = index.mul %wg_x, %c256 : index
  %out_origin = index.mul %wg_y, %c128 : index
  %row_bytes = index.scale %blocks, %o144 : index, offset -> offset
  %wave_rg = index.div %wave, %c2 : index
  %wave_cg = index.rem %wave, %c2 : index
  %wr32 = index.mul %wave_rg, %c32 : index
  %wave_row = index.add %row_origin, %wr32 : index
  %wc64 = index.mul %wave_cg, %c64 : index
  %wave_col = index.add %out_origin, %wc64 : index
  %lr = index.rem %lane, %c16 : index
  %lh = index.div %lane, %c16 : index
  %rows8 = index.div %rows, %c8 : index
  %schema_x = encoding.define #encoding.operand<element_format=i4, payload_elements=16, payload_registers=2> : encoding<schema>
  %schema_w = encoding.define #encoding.operand<element_format=u4, payload_elements=16, payload_registers=2> : encoding<schema>
  %zi = vector.splati 0 : vector<8xi32>
  %zf = vector.splatf 0.0 : vector<8xf32>""")
    for r in range(ROWS):
        add(f"  %ro{r} = index.constant {16 * r} : index")
        add(f"  %rb{r} = index.add %wave_row, %ro{r} : index")
        add(f"  %ra{r}v = index.add %rb{r}, %lr : index")
        add(f"  %ra{r} = index.assume %ra{r}v [lt(%ra{r}v, %rows)] : index")
        add(f"  %rg{r} = index.div %rb{r}, %c8 : index")
        add(f"  %rq{r}v = index.add %rg{r}, %lh : index")
        add(f"  %rq{r} = index.assume %rq{r}v [lt(%rq{r}v, %rows8)] : index")
    for c in range(COLS):
        add(f"  %co{c} = index.constant {16 * c} : index")
        add(f"  %cb{c} = index.add %wave_col, %co{c} : index")
        add(f"  %cl{c}v = index.add %cb{c}, %lr : index")
        add(f"  %cl{c} = index.assume %cl{c}v [lt(%cl{c}v, %n)] : index")
        add(f"  %wat{c} = index.scale %cl{c}, %row_bytes : index, offset -> offset")
    add(f"  %s_gap = index.constant {SCALE_OFFSET} : offset")
    add(f"  %t_gap = index.constant {SUM_OFFSET} : offset")
    add("  %s_at = index.add %q_o, %s_gap : offset")
    add("  %t_at = index.add %q_o, %t_gap : offset")
    add("  %q_view = buffer.view %arena[%q_o] : buffer -> view<[%k_steps]x[%rows]x8xi32>")
    add("  %s_view = buffer.view %arena[%s_at] : buffer -> view<[%k_steps]x[%rows8]x8xf32>")
    count = "%blocks" if block_sums else "%k_steps"
    add(f"  %t_view = buffer.view %arena[%t_at] : buffer -> view<[{count}]x[%rows8]x8xf32>")
    inits = ["%zf"] * len(names)
    args = ", ".join(f"{a} = {b} : {t}" for a, b, t in zip(names, inits, types))
    results = [f"%f{a[1:]}" for a in names]
    add(f"  {', '.join(results)} = scf.for %step = [%c0 to %k_steps step %c4]({args}) -> ({', '.join(types)}) {{")
    add("    %block = index.div %step, %c4 : index")
    add("    %block_off = index.scale %block, %o144 : index, offset -> offset")
    # Apply the four page products in order, then subtract the shared
    # minimum times the block sum in both variants.
    for c in range(COLS):
        add(f"    %hb{c} = index.add %wat{c}, %block_off : offset")
        add(f"    %pb{c} = index.add %hb{c}, %o16 : offset")
        add(f"    %hv{c} = buffer.view %w[%hb{c}] : buffer -> view<4xi32>")
        add(f"    %head{c} = vector.load %hv{c}[%c0] : view<4xi32> -> vector<4xi32>")
        add(f"    %h0_{c} = vector.extract %head{c}[0] : vector<4xi32> -> i32")
        add(f"    %h1_{c} = vector.extract %head{c}[1] : vector<4xi32> -> i32")
        add(f"    %h2_{c} = vector.extract %head{c}[2] : vector<4xi32> -> i32")
        add(f"    %d16_{c} = scalar.trunci %h0_{c} : i32 to i16")
        add(f"    %top_{c} = scalar.shrui %h0_{c}, %sixteen_i : i32")
        add(f"    %n16_{c} = scalar.trunci %top_{c} : i32 to i16")
        add(f"    %dh_{c} = scalar.bitcast %d16_{c} : i16 to f16")
        add(f"    %nh_{c} = scalar.bitcast %n16_{c} : i16 to f16")
        add(f"    %d_{c} = scalar.extf %dh_{c} : f16 to f32")
        add(f"    %dm_{c} = scalar.extf %nh_{c} : f16 to f32")
        add(f"    %s0_{c} = scalar.andi %h1_{c}, %six_bits : i32")
        add(f"    %l0_{c} = scalar.andi %h2_{c}, %six_bits : i32")
        add(f"    %s0f_{c} = scalar.sitofp %s0_{c} : i32 to f32")
        add(f"    %l0f_{c} = scalar.sitofp %l0_{c} : i32 to f32")
        add(f"    %sws{c} = scalar.mulf %d_{c}, %s0f_{c} : f32")
        add(f"    %mwm{c} = scalar.mulf %dm_{c}, %l0f_{c} : f32")
        add(f"    %mws{c} = scalar.negf %mwm{c} : f32")
        add(f"    %swf{c} = vector.splat %sws{c} : vector<8xf32>")
        add(f"    %mwf{c} = vector.splat %mws{c} : vector<8xf32>")
    sums = dict(zip(frags, names))
    totals: dict[int, str] = {}
    step = "%step"
    for page in range(PAGES):
        if page:
            add(f"    %step{page} = index.add {step}, %c1 : index")
            step = f"%step{page}"
        add(f"    %page_off{page} = index.constant {page * 32} : offset")
        for r in range(ROWS):
            add(f"    %qa{page}_{r} = vector.load %q_view[{step}, %ra{r}, %c0] : view<[%k_steps]x[%rows]x8xi32> -> vector<8xi32>")
        for c in range(COLS):
            add(f"    %pc{page}_{c} = index.add %pb{c}, %page_off{page} : offset")
            add(f"    %pv{page}_{c} = buffer.view %w[%pc{page}_{c}] : buffer -> view<8xi32>")
            add(f"    %wb{page}_{c} = vector.load %pv{page}_{c}[%c0] : view<8xi32> -> vector<8xi32>")
        for t in range(STEP_CHUNKS):
            a = 2 * t
            for r in range(ROWS):
                add(f"    %av{page}_{r}_{t} = vector.slice %qa{page}_{r}[{a}] : vector<8xi32> -> vector<2xi32>")
                add(f"    %a{page}_{r}_{t} = vector.fragment<lhs> %av{page}_{r}_{t} shape [%c16, %c16] using {{schema = %schema_x : encoding<schema>}} : vector<2xi32>")
            for c in range(COLS):
                add(f"    %bv{page}_{c}_{t} = vector.slice %wb{page}_{c}[{a}] : vector<8xi32> -> vector<2xi32>")
                add(f"    %bf{page}_{c}_{t} = vector.fragment<rhs> %bv{page}_{c}_{t} shape [%c16, %c16] using {{schema = %schema_w : encoding<schema>}} : vector<2xi32>")
        for r, c in frags:
            prev = f"%acc{page}_{r}{c}_i"
            add(f"    {prev} = vector.fragment<init> %zi shape [%c16, %c16] : vector<8xi32>")
            for t in range(STEP_CHUNKS):
                add(f"    %acc{page}_{r}{c}_{t} = vector.mma %a{page}_{r}_{t}, %bf{page}_{c}_{t}, {prev} : vector<2xi32>, vector<2xi32>, vector<8xi32>")
                prev = f"%acc{page}_{r}{c}_{t}"
        for r in range(ROWS):
            add(f"    %sxv{page}_{r} = vector.load %s_view[{step}, %rq{r}, %c0] : view<[%k_steps]x[%rows8]x8xf32> -> vector<8xf32>")
            if block_sums and page:
                continue
            at = "%block" if block_sums else step
            add(f"    %sqv{page}_{r} = vector.load %t_view[{at}, %rq{r}, %c0] : view<[{count}]x[%rows8]x8xf32> -> vector<8xf32>")
            if page:
                add(f"    %sq{page}_{r} = vector.addf {totals[r]}, %sqv{page}_{r} : vector<8xf32>")
                totals[r] = f"%sq{page}_{r}"
            else:
                totals[r] = f"%sqv{page}_{r}"
        for r, c in frags:
            add(f"    %cv{page}_{r}{c} = vector.sitofp %acc{page}_{r}{c}_{STEP_CHUNKS - 1} : vector<8xi32> to vector<8xf32>")
            add(f"    %cs{page}_{r}{c} = vector.mulf %cv{page}_{r}{c}, %sxv{page}_{r} : vector<8xf32>")
            add(f"    %o{page}_{r}{c}n = vector.fmaf %cs{page}_{r}{c}, %swf{c}, {sums[r, c]} : vector<8xf32>")
            sums[r, c] = f"%o{page}_{r}{c}n"
    for r, c in frags:
        add(f"    %u_{r}{c} = vector.fmaf {totals[r]}, %mwf{c}, {sums[r, c]} : vector<8xf32>")
        sums[r, c] = f"%u_{r}{c}"
    yields = [sums[pair] for pair in frags]
    add(f"    scf.yield {', '.join(yields)} : {', '.join(types)}")
    add("  }")
    add("""  %y_layout = encoding.layout.strided [%n, %c1] : encoding<layout>
  %tile_first = index.madd %row_origin, %n, %out_origin : index
  %tile_offset = index.scale %tile_first, %o4 : index, offset -> offset
  %y_view = buffer.view %y[%tile_offset] : buffer -> view<256x128xf32, %y_layout>
  %s2 = buffer.view %scales[%o0] : buffer -> view<[%rows]x2xf32>""")
    for r in range(ROWS):
        add(f"  %er{r} = index.add %wr32, %ro{r} : index")
        parts = []
        for slot in range(8):
            add(f"  %es{r}_{slot} = index.constant {2 * slot} : index")
            add(f"  %eh{r}_{slot} = index.add %rb{r}, %lh : index")
            add(f"  %ei{r}_{slot} = index.add %eh{r}_{slot}, %es{r}_{slot} : index")
            add(f"  %ej{r}_{slot} = index.assume %ei{r}_{slot} [lt(%ei{r}_{slot}, %rows)] : index")
            add(f"  %iv{r}_{slot} = view.load %s2[%ej{r}_{slot}, %c1] : view<[%rows]x2xf32> -> f32")
            parts.append(f"%iv{r}_{slot}")
        add(f"  %ivv{r} = vector.from_elements {', '.join(parts)} : vector<8xf32>")
    for c in range(COLS):
        add(f"  %ocol{c} = index.add %wc64, %co{c} : index")
    for r, c in frags:
        add(f"  %v{r}{c} = vector.mulf %fout{r}{c}, %ivv{r} : vector<8xf32>")
        add(f"  %res{r}{c} = vector.fragment<result> %v{r}{c} shape [%c16, %c16] : vector<8xf32>")
        add(f"  vector.fragment.store<result> %res{r}{c}, %y_view[%er{r}, %ocol{c}] shape [%c16, %c16] : vector<8xf32>, view<256x128xf32, %y_layout>")
    add("""  kernel.return
}
""")
    return "\n".join(out)


DECL = ("kernel.decl @nxl_q4x(%rows: index, %steps: index) launch(%rows_arg: index, %steps_arg: index, %x: buffer, "
        "%q_o: offset, %arena: buffer)\n"
        "kernel.decl @nxl_gemm_iu4(%rows: index, %n: index) launch(%rows_arg: index, %k_arg: index, %n_arg: index, "
        "%q_o: offset, %scales: buffer, %w: buffer, %y: buffer, %arena: buffer)\n")


def short_names(text: str) -> str:
    return text.replace("nxl_q4x", "nxl_q4x_256").replace("nxl_gemm_iu4", "nxl_gemm_iu4_256")


# At 256 rows the page-sum kernel is faster. Keep the producer and consumer
# paired because the scratch layout for the sums differs between kernels.
DECL += short_names(DECL)


def generate() -> str:
    short = short_names(producer(False) + "\n" + gemm(False))
    return producer() + "\n" + gemm() + "\n" + short


if __name__ == "__main__":
    print(TARGET + generate())
