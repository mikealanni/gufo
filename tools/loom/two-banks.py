#!/usr/bin/env python3
"""Add a two-bank prefill program to a widened Loom package (usage: two-banks.py <package dir> <npu.manifest> [min tokens]).

Steps above the minimum run as two halves, layer by layer. While the GPU works on
one half, the NPU projects q, k, v and z of the other half's next layer.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1]) / "program"
MANIFEST = pathlib.Path(sys.argv[2])
MIN_TOKENS = int(sys.argv[3]) if len(sys.argv) > 3 else 12288
GPU_ONLY = "gpu" in sys.argv[4:]
FULL = "full" in sys.argv[4:]
INPUT = (1560281088, 1581514752)
Z_OUT = (1610612736, 1653080064)
QKV_OUT = (1695547392, 1780482048)
QKV_WEIGHTS = 805306368
HANDLE = 512


def sub(text, old, new, count=1):
    if text.count(old) != count:
        raise SystemExit(f"{old[:90]!r}: found {text.count(old)} times, expected {count}")
    return text.replace(old, new)


def block(text, name, kind="kernel.def"):
    at = text.index(f"@{name}(")
    while not text[text.rfind("\n", 0, at) + 1:at].startswith(kind):
        at = text.index(f"@{name}(", at + 1)
    return text[text.rfind("\n", 0, at) + 1:text.index("\n}\n", at) + 3]


def edit(name):
    path = ROOT / name
    return path, path.read_text()


DECL = "config.decl @flash_next.npu_banks : %value: index where [range(%value, 0, 1)]\n"
TOKENS = "config.decl @flash_next.token_count :"

path, t = edit("config.loom")
line = next(x for x in t.split("\n") if x.startswith("config.def @flash_next.wide_stage"))
path.write_text(sub(t, line, line + "\nconfig.def @flash_next.npu_banks = 0 : %value: index where [range(%value, 0, 1)]"))

for name in ("kernel/gdn_window.loom", "kernel/gdn.loom"):
    path, t = edit(name)
    sites = t.count("%npu_live = index.cmp ugt, %end, %npu_min : index")
    t = re.sub(r"^( *)%npu_live = index\.cmp ugt, %end, %npu_min : index$",
               r"\1%npu_long = index.cmp ugt, %end, %npu_min : index\n"
               r"\1%npu_banks = config.get @flash_next.npu_banks : index\n"
               r"\1%npu_one = index.cmp ult, %npu_banks, %npu_banks_1 : index\n"
               r"\1%npu_live = scalar.andi %npu_long, %npu_one : i1", t, flags=re.M)
    t = re.sub(r"^( *)(%npu_banks = .*)$", r"\1\2\n\1%npu_banks_1 = index.constant 1 : index", t, flags=re.M)
    if not sites:
        raise SystemExit(f"{name}: no offload sites")
    path.write_text(sub(t, TOKENS, DECL + TOKENS))

path, t = edit("qsa_attention.loom")
t = sub(t, "  %is_npu = scalar.andi %is_wide_a, %npu_step : i1\n",
        "  %npu_banks = config.get @flash_next.npu_banks : index\n"
        "  %npu_one = index.cmp eq, %npu_banks, %query_zero : index\n"
        "  %npu_wide = scalar.andi %is_wide_a, %npu_step : i1\n"
        "  %is_npu = scalar.andi %npu_wide, %npu_one : i1\n")
path.write_text(sub(t, TOKENS, DECL + TOKENS))

# Encoder, doorbell, wait and z decoder for a bank: the exchange area is an argument, and every step uses the NPU.
path, t = edit("kernel/gdn_beta_alpha_q8.loom")
new = []
for name, offset in (("npu_enc_zw", "%zoff = index.constant 1560281088 : index"),
                     ("npu_dec_zw", "%zc = index.constant 1610612736 : index")):
    b = sub(block(t, name), f"@{name}(", f"@{name.replace('_zw', '_bank')}(")
    b = sub(b, "%base_o: offset,", "%base_o: offset, %area_o: offset,")
    b = sub(b, offset, offset.split(" = ")[0] + " = index.cast %area_o : offset to index")
    b = sub(b, "%npu_min = index.constant 4096 : index", "%npu_min = index.constant 0 : index")
    b = sub(b, "%limit = index.constant 128 ", "%limit = index.constant 64 ")
    b = sub(b, "%last_tile = index.constant 127 ", "%last_tile = index.constant 63 ")
    b = b.replace("%abytes = index.constant 37748736", "%abytes = index.constant 18874368")
    b = b.replace("%c_total = index.constant 84934656", "%c_total = index.constant 42467328")
    new.append(b)
b = sub(block(t, "npu_ring"), "@npu_ring(", "@npu_ring_bank(")
b = sub(b, "%npu_min = index.constant 4096 : index", "%npu_min = index.constant 0 : index")
b = sub(b, "    buffer.fence scope(system) ordering(release)\n",
        "    %rows_i = index.cast %n_live : index to i32\n"
        "    view.atomic.store %rows_i, %word[20] {ordering = relaxed, scope = system} : i32, view<32xi32>\n"
        "    buffer.fence scope(system) ordering(release)\n")
new.append(b)
for word in (16, 18):
    b = sub(block(t, "npu_wait"), "@npu_wait(", f"@npu_wait_bank{word}(")
    b = sub(b, "%npu_min = index.constant 4096 : index", "%npu_min = index.constant 0 : index")
    new.append(sub(b, "%word[16]", f"%word[{word}]"))
banks = (pathlib.Path(__file__).parent / "two-banks-kernels.loom.in").read_text()
split, conv = banks.split("// ---- convolution\n")
path.write_text(t.rstrip("\n") + "\n\n" + "\n".join(new) + "\n" + split)

path, t = edit("kernel/gdn_fusion.loom")
path.write_text(t.rstrip("\n") + "\n\n" + conv)

# The GDN half of a layer for one bank.
path, t = edit("dispatch/projection.loom")
b = block(t, "flash_next_gdn_attention", "command.def")
b = sub(b, "@flash_next_gdn_attention(%workload_count: index, %span_count: index, %layer: index, %state_origin: offset)",
        "@flash_next_gdn_attention_bank(%workload_count: index, %span_count: index, %layer: index, %state_origin: offset, "
        "%bank_kind: index, %z_area: offset, %q_area: offset)")
b = sub(b, "  %is_npu = scalar.andi %is_ws_pr, %npu_step : i1\n", "  %is_npu = scalar.constant false : i1\n")
b = sub(b, "%zn_lv = index.add %zn_l8b, %zn_one : index", "%zn_lv = index.add %zn_l8b, %bank_kind : index")
fused = next(x for x in b.split("\n") if x.strip().startswith("command.launch @flash_next_gdn_fused_convolve["))
b = sub(b, fused + "\n", "")
# The loader shares weights between programs only when both use them in the same order.
both = "    command.concurrent {\n      kernel.launch @gdn_beta_alpha_q8["
b = sub(b, both,
        "    kernel.launch @flash_next_prefetch[%zn_one](%first_chunk, %qkv_weight, %sink) : [index](index, view<8192x64x34xi8>, buffer)\n"
        "    kernel.launch @npu_wait_bank18[%zn_one](%span, %zn_lvo, %zn_base, %arena) : [index](buffer, offset, offset, buffer)\n"
        "    kernel.launch @npu_conv_bank[%workload_count](%span, %rows, %history_origin, %zn_base, %q_area, %conv_weight, %arena, %convolved, %inverse_norm)"
        " : [index](buffer, buffer, offset, offset, offset, view<8192x4xf32>, buffer, buffer, buffer)\n"
        "    kernel.launch @npu_conv_history[%zn_one](%span, %rows, %history_origin, %zn_base, %q_area, %arena)"
        " : [index](buffer, buffer, offset, offset, offset, buffer)\n" + both)
start = b.index("    scf.if %is_npu {\n      kernel.launch @npu_wait[")
end = b.index("    kernel.launch @gdn_split_card[", start)
b = (b[:start] +
     "    kernel.launch @npu_wait_bank16[%zn_one](%span, %zn_lvo2, %zn_base, %arena) : [index](buffer, offset, offset, buffer)\n"
     "    kernel.launch @npu_dec_bank[%workload_count](%span, %zn_base, %z_area, %arena, %z) : [index](buffer, offset, offset, buffer, buffer)\n" + b[end:])
decls = """kernel.decl @npu_wait_bank16(%rows: index) launch(%span_arg: buffer, %value: offset, %base: offset, %arena_arg: buffer)
kernel.decl @npu_wait_bank18(%rows: index) launch(%span_arg: buffer, %value: offset, %base: offset, %arena_arg: buffer)
kernel.decl @npu_dec_bank(%rows: index) launch(%span_arg: buffer, %base: offset, %area: offset, %arena_arg: buffer, %output_arg: buffer)
kernel.decl @npu_conv_bank(%rows: index) launch(%epoch_arg: buffer, %rows_arg: buffer, %history_origin: offset, %base_o: offset, %area_o: offset, %weight_arg: buffer, %arena_arg: buffer, %output_arg: buffer, %norm_arg: buffer)
kernel.decl @npu_conv_history(%rows: index) launch(%epoch_arg: buffer, %rows_arg: buffer, %history_origin: offset, %base_o: offset, %area_o: offset, %arena_arg: buffer)
"""
t = sub(t, "kernel.decl @npu_pick(", decls + "kernel.decl @npu_pick(")
if GPU_ONLY:
    t = sub(t, "  %is_npu = scalar.andi %is_ws_pr, %npu_step : i1\n", "  %npu_banks = config.get @flash_next.npu_banks : index\n  %npu_one = index.cmp eq, %npu_banks, %c0_pr : index\n  %npu_wide = scalar.andi %is_ws_pr, %npu_step : i1\n  %is_npu = scalar.andi %npu_wide, %npu_one : i1\n")
    t = sub(t, TOKENS, DECL + TOKENS)
path.write_text(t.rstrip("\n") + "\n\n" + b)

# Both banks' layer loops, merged into one.
path, t = edit("epoch.loom")
body = block(t, "flash_next_body_range", "command.def")
lines = body.split("\n")[1:]
lines = lines[:max(i for i, x in enumerate(lines) if x == "  command.return")]
loop = next(i for i, x in enumerate(lines) if "= scf.for %layer = [%begin_layer" in x)
close = max(i for i, x in enumerate(lines) if x == "  }")
setup, inner = "\n".join(lines[:loop]), lines[loop + 1:close]
if not inner[-1].strip().startswith("scf.yield"):
    raise SystemExit("layer loop does not end in a yield")
ends, inner = inner[-1], "\n".join(inner[:-1])
if lines[close + 1:]:
    raise SystemExit(f"unexpected lines after the layer loop: {lines[close + 1:]}")
call = re.search(r"command\.launch @flash_next_gdn_attention\[%workload_count, %span_count, %layer, %state_origin\]\([^)]*\) : \[index, index, index, offset\]", inner)
banked = (call[0].replace("@flash_next_gdn_attention[", "@flash_next_gdn_attention_bank[")
          .replace("%state_origin]", "%state_origin, %bank_kind, %z_area, %q_area]")
          .replace("[index, index, index, offset]", "[index, index, index, offset, index, offset, offset]"))
inner = sub(inner, call[0], call[0] if GPU_ONLY else banked)
SHARED = {"parameters", "rows", "state", "layer", "begin_layer", "end_layer", "outputs_only", "stream"}


def suffix(text, bank):
    if bank == "all":
        return re.sub(r"%([A-Za-z_]\w*)", lambda m: "%" + (m[1] if m[1] in SHARED | {"epoch", "residual", "input_tokens"} else "residual" if m[1] == "capture" else m[1] + "_all"), text)
    renames = {"START": f"initial_residual_{'all' if bank == 'a' else 'b'}", "epoch": f"header_{bank}", "residual": "residual" if bank == "a" else "residual_b",
               "capture": "residual" if bank == "a" else "residual_b",
               "input_tokens": "input_tokens" if bank == "a" else "tokens_in_b"}

    def name(m):
        n = m[1]
        return "%" + (n if n in SHARED else renames.get(n, f"{n}_{bank}"))
    return re.sub(r"%([A-Za-z_]\w*)", name, text)


def half(text, bank):
    line = f"  %tokens_{bank} = config.get @flash_next.token_count : index\n"
    return sub(text, line, f"  %tokens_all_{bank} = config.get @flash_next.token_count : index\n"
               f"  %tokens_two_{bank} = index.constant 2 : index\n"
               f"  %tokens_{bank} = index.div %tokens_all_{bank}, %tokens_two_{bank} : index\n")


def issue(bank, layer, mixed, pad):
    if GPU_ONLY:
        return ""
    return (f"{pad}kernel.launch @npu_enc_bank[%workload_count_{bank}](%header_{bank}, %bk_base, %in_area_{bank}, {mixed}, %state) : [index](buffer, offset, offset, buffer, buffer)\n"
            f"{pad}%door_{bank}{layer[1:]}_e = index.mul {layer}, %bk_eight : index\n"
            f"{pad}%door_{bank}{layer[1:]}_i = index.add %door_{bank}{layer[1:]}_e, %bank_kind_{bank} : index\n"
            f"{pad}%door_{bank}{layer[1:]} = index.cast %door_{bank}{layer[1:]}_i : index to offset\n"
            f"{pad}kernel.launch @npu_ring_bank[%bk_one](%header_{bank}, %door_{bank}{layer[1:]}, %bk_base, %state) : [index](buffer, offset, offset, buffer)\n")


base = re.search(r"%zn_base = index\.constant (\d+) : offset", (ROOT / "dispatch/projection.loom").read_text())[1]
out = ["""kernel.decl @bank_split(%rows: index) launch(%epoch_arg: buffer, %ha_arg: buffer, %hb_arg: buffer, %tin_arg: buffer, %tb_arg: buffer)
kernel.decl @bank_take(%rows: index) launch(%ha_arg: buffer, %hb_arg: buffer, %res_arg: buffer, %rb_arg: buffer)
kernel.decl @bank_merge(%rows: index) launch(%ha_arg: buffer, %hb_arg: buffer, %rb_arg: buffer, %res_arg: buffer)
kernel.decl @npu_enc_bank(%rows: index) launch(%span_arg: buffer, %base: offset, %area: offset, %gated_arg: buffer, %arena_arg: buffer)
kernel.decl @npu_ring_bank(%rows: index) launch(%span_arg: buffer, %value: offset, %base: offset, %arena_arg: buffer)
command.decl @flash_next_gdn_attention_bank(%workload_count: index, %span_count: index, %layer: index, %state_origin: offset, %bank_kind: index, %z_area: offset, %q_area: offset) launch(%parameters: buffer, %span: buffer, %input: buffer, %rows: buffer, %arena: buffer, %output: buffer, %capture: buffer)

// Two halves of one step, layer by layer. The recurrence of the second half reads what the first half wrote.
command.def public @flash_next_body_banked() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %rows: buffer, %state: buffer, %input_tokens: buffer) {
  %outputs_only = scalar.constant false : i1
  %stream = scalar.constant true : i1
  %begin_layer = index.constant 1 : index
  %end_layer = index.constant 40 : index
  %bk_one = index.constant 1 : index
  %bk_two = index.constant 2 : index
  %bk_three = index.constant 3 : index
  %bk_four = index.constant 4 : index
  %bk_eight = index.constant 8 : index""",
       f"  %bk_base = index.constant {base} : offset"]
for i, bank in enumerate("ab"):
    out.append(f"  %bank_kind_{bank} = index.constant {4 + i} : index\n"
               f"  %in_area_{bank} = index.constant {INPUT[i]} : offset\n"
               f"  %z_area_{bank} = index.constant {Z_OUT[i]} : offset\n"
               f"  %q_area_{bank} = index.constant {QKV_OUT[i]} : offset")
out.append("""  %bk_tokens = config.get @flash_next.token_count : index
  %bk_header_bytes = index.constant 2097152 : offset
  %bk_token_row = index.constant 4 : offset
  %bk_token_bytes = index.scale %bk_tokens, %bk_token_row : index, offset -> offset
  %bk_half = index.div %bk_tokens, %bk_two : index
  %bk_row = index.constant 16384 : offset
  %bk_rows_bytes = index.scale %bk_half, %bk_row : index, offset -> offset
  %header_a = buffer.alloca<global> align(256) %bk_header_bytes : buffer
  %header_b = buffer.alloca<global> align(256) %bk_header_bytes : buffer
  %residual_b = buffer.alloca<global> align(256) %bk_rows_bytes : buffer
  %tokens_in_b = buffer.alloca<global> align(256) %bk_token_bytes : buffer
  kernel.launch @bank_split[%bk_one](%epoch, %header_a, %header_b, %input_tokens, %tokens_in_b) : [index](buffer, buffer, buffer, buffer, buffer)""")
at = setup.index("  %starts_with_ple = ")
end = setup.index("\n  }\n", setup.index("%initial_residual = scf.if %starts_with_ple", at)) + 5
# The n-gram stage runs once for the whole step: its cache rows are addressed across both banks.
whole = setup[:end]
out.append(suffix(whole, "all").rstrip("\n"))
setup = setup[:at] + setup[end:]
out.append("  %initial_residual_b = buffer.alloca<global> align(256) %bk_rows_bytes : buffer\n"
           "  kernel.launch @bank_take[%bk_one](%header_a, %header_b, %initial_residual_all, %initial_residual_b) : [index](buffer, buffer, buffer, buffer)")
setup = setup.replace("%initial_residual,", "%START,")
for bank in "ab":
    out.append(suffix(setup, bank) if FULL else half(suffix(setup, bank) + "\n", bank).rstrip("\n"))
    out.append(issue(bank, "%begin_layer", f"%initial_mixed_{bank}", "  ").rstrip("\n"))
head = [f"%{n}_{b}" for b in "ab" for n in ("final", "final_mixed", "final_injection")]
args = [f"%current{s}_{b} = %initial_{i}_{'all' if (b, i) == ('a', 'residual') else b} : buffer" for b in "ab" for s, i in (("", "residual"), ("_mixed", "mixed"), ("_injection", "injection"))]
kinds = ", ".join(["buffer"] * 6)
out.append(f"  {', '.join(head)} = scf.for %layer = [%begin_layer to %end_layer step %bk_one]({', '.join(args)}) -> ({kinds}) unroll {{")
results = [x.strip() for x in ends.strip()[len("scf.yield"):].split(" : ")[0].split(",")]
out.append("    %next_gdn = index.add %layer, %bk_one : index\n"
           "    %next_kind = index.rem %next_gdn, %bk_four : index\n"
           "    %next_is_gdn = index.cmp ne, %next_kind, %bk_three : index\n"
           "    %next_exists = index.cmp ult, %next_gdn, %end_layer : index\n"
           "    %next_issue = scalar.andi %next_is_gdn, %next_exists : i1")
for bank in "ab":
    out.append(suffix(inner, bank))
    out.append("    scf.if %next_issue {\n" + issue(bank, "%next_gdn", suffix(results[1], bank), "      ") + "    }")
out.append(f"    scf.yield {', '.join(suffix(r, b) for b in 'ab' for r in results)} : {kinds}\n  }}")
out.append("  kernel.launch @bank_merge[%bk_one](%header_a, %header_b, %residual_b, %residual) : [index](buffer, buffer, buffer, buffer)\n"
           "  command.return\n}\n")
program = "\n".join(out)
path.write_text(t.rstrip("\n") + "\n\n" + program)

path, t = edit("verify.loom")
b = sub(block(t, "flash_next_verify_known_suffix", "command.def"), "@flash_next_verify_known_suffix(", "@flash_next_verify_known_banked(")
run = next(x for x in b.split("\n") if "command.launch @flash_next_body_range[" in x)
b = sub(b, run, "  command.launch @flash_next_body_banked(%parameters, %residual, %epoch, %rows, %state, %input_tokens) : (buffer, buffer, buffer, buffer, buffer, buffer)")
t = sub(t, "command.decl @flash_next_output_head(", "command.decl @flash_next_body_banked() launch(%parameters: buffer, %residual: buffer, %epoch: buffer, %rows: buffer, %state: buffer, %input_tokens: buffer)\n\ncommand.decl @flash_next_output_head(")
path.write_text(t.rstrip("\n") + "\n\n" + b)

path, t = edit("prepare.loom")
old = "      view.store %wks, %wide_words[0] : i32, view<2xi32>\n"
t = sub(t, old, old + f"""      %c12k_tokens = scalar.constant {MIN_TOKENS} : i64
      %two_banks = scalar.cmpi ugt, %tokens, %c12k_tokens : i64
      scf.if %two_banks {{
        %banked_root = buffer.constant utf8("flash_next_verify_known_banked") : buffer
        %bks = func.call @declare_stage(%banked_root, %tokens, %c1_spans, %context, %pool, %model_source, %draft_source, %c0_i32, %one_root, %c0_i64, %packet_capacity, %mixed) : (buffer, i64, i64, i64, i64, i32, i32, i32, i32, i64, i64, i64) -> (i32)
        func.call @config_i64(%bks, %ws_key, %c1_spans) : (i32, buffer, i64)
        %banks_key = buffer.constant utf8("flash_next.npu_banks") : buffer
        func.call @config_i64(%bks, %banks_key, %c1_spans) : (i32, buffer, i64)
        %bk_offset = index.constant {HANDLE - 88} : offset
        %bk_origin = index.add %wide_origin, %bk_offset : offset
        %bk_words = buffer.view %state[%bk_origin] : buffer -> view<1xi32>
        view.store %bks, %bk_words[0] : i32, view<1xi32>
      }}
""")
old = "  %target = scf.select %use_wide, %wide_target, %base_target : i32\n"
t = sub(t, old, f"""  %bk_offset = index.constant {HANDLE - 88} : offset
  %bk_origin = index.add %wide_origin, %bk_offset : offset
  %bk_words = buffer.view %state[%bk_origin] : buffer -> view<1xi32>
  %bk_target = view.load %bk_words[0] : view<1xi32> -> i32
  %bk_recorded = scalar.cmpi ne, %bk_target, %c0_i32 : i32
  %bk_min = scalar.constant {MIN_TOKENS} : i32
  %bk_long = scalar.cmpi ugt, %token_count, %bk_min : i32
  %bk_use = scalar.andi %bk_recorded, %bk_long : i1
  %wide_or_banked = scf.select %bk_use, %bk_target, %wide_target : i32
  %target = scf.select %use_wide, %wide_or_banked, %base_target : i32
""")
path.write_text(t)

path, t = edit("ple_control.loom")
old = "  %wide_selected = scalar.cmpi eq, %target_stage, %wide_target : i32\n"
t = sub(t, old, f"""  %wide_plain = scalar.cmpi eq, %target_stage, %wide_target : i32
  %bk_offset = index.constant {HANDLE} : offset
  %bk_origin = index.add %provider_origin, %bk_offset : offset
  %bk_words = buffer.view %control_state[%bk_origin] : buffer -> view<1xi32>
  %bk_target = view.load %bk_words[0] : view<1xi32> -> i32
  %bk_selected = scalar.cmpi eq, %target_stage, %bk_target : i32
  %wide_selected = scalar.ori %wide_plain, %bk_selected : i1
""")
path.write_text(t)

manifest = MANIFEST.read_text()
manifest = re.sub(r"^group [45] .*\n(?:bind .*\n){3}", "", manifest, flags=re.M)
z_weights = re.search(r"^group 1 .*\nbind .*\n(bind .*)\n", manifest, re.M)[1]
z_slots = re.search(r"^group 1 (\S+ \S+ \S+ \S+) ", manifest, re.M)[1]
manifest = sub(manifest, "tail 1879048192 9441280\n", f"tail 1879048192 9441280\nweights {QKV_WEIGHTS} 566231040 qkv_bfp.bin\n")
groups = ""
for i in range(2):
    groups += (f"group {4 + i} 0 1 -1 4 8 3072 18\nbind {INPUT[i]} 0 8 7077888 1 0 7077888\n"
               f"bind {QKV_WEIGHTS} 18874368 1 0 8 2359296 2359296\nbind {QKV_OUT[i]} 0 1 3538944 1 0 3538944\n"
               f"group {4 + i} {z_slots} 4 3072 0\nbind {INPUT[i]} 0 4 7077888 1 0 7077888\n{z_weights}\nbind {Z_OUT[i]} 0 1 3538944 1 0 3538944\n")
at = manifest.index("group 6 ")
MANIFEST.write_text(manifest[:at] + groups + manifest[at:])
