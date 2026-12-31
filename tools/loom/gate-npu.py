#!/usr/bin/env python3
"""Run prefill steps of at most N tokens without the NPU (usage: gate-npu.py <package dir> <N>)."""
import re,sys
P=sys.argv[1]+'/program/'; T=sys.argv[2]
def sub(t,a,b,n=1):
    assert t.count(a)==n,(a,t.count(a)); return t.replace(a,b)
f=P+'kernel/gdn_beta_alpha_q8.loom'; t=open(f).read()
end='  %end_r = func.call @flash_next_token_count(%span, %cap_r) : (buffer, index) -> (index)\n'
assert t.count(end)==4
heads=[m.start() for m in re.finditer(r'^kernel\.def target\(@flash_next_gdn_ba_wave32\) @npu_(enc_s|dec_s|enc_zw|dec_zw)\(',t,re.M)]
for h in reversed(heads):
    e=t.index('\n}\n',t.index('kernel.return',h)); b=t[h:e]
    b=b.replace(end,end+f'  %npu_min = index.constant {T} : index\n  %npu_live = index.cmp ugt, %end_r, %npu_min : index\n')
    loops=re.findall(r'= \[%tid to (%\w+) step %c256\]',b); assert len(loops)==1,loops
    s=b.rindex('\n',0,b.index(f'[%tid to {loops[0]} step'))+1; q=b.index('\n  }\n',s)+5
    assert b[s:].startswith('  scf.for')
    b=b[:s]+'  scf.if %npu_live {\n'+b[s:q]+'  }\n'+b[q:]
    t=t[:h]+b+t[e:]
gate=f'''  %span = buffer.assume.noalias %span_arg : buffer
  %cap_r = config.get @flash_next.token_count : index
  %n_live = func.call @flash_next_token_count(%span, %cap_r) : (buffer, index) -> (index)
  %npu_min = index.constant {T} : index
  %npu_live = index.cmp ugt, %n_live, %npu_min : index
'''
for k in ('ring','wait'):
    h=t.index(f'@npu_{k}(%active_rows'); e=t.index('\n}\n',t.index('kernel.return',h)); b=t[h:e]
    b=sub(b,'launch(%value_o: offset','launch(%span_arg: buffer, %value_o: offset')
    b=sub(b,'  %arena = buffer.assume.noalias %arena_arg : buffer\n','  %arena = buffer.assume.noalias %arena_arg : buffer\n'+gate)
    if k=='ring':
        s=b.index('  buffer.fence scope(system)'); r=b.index('  kernel.return'); b=b[:s]+'  scf.if %npu_live {\n'+re.sub(r'^',r'  ',b[s:r].rstrip('\n'),flags=re.M)+'\n  }\n'+b[r:]
    else:
        b=sub(b,'  %want = index.cast %value : index to i32\n','  %want_n = index.cast %value : index to i32\n  %want_0 = scalar.constant 0 : i32\n  %want = scf.select %npu_live, %want_n, %want_0 : i32\n')
    t=t[:h]+b+t[e:]
h=t.index('@npu_trim('); e=t.index('\n}\n',t.index('kernel.return',h)); b=t[h:e]
b=sub(b,'    %mz = index.max %m, %c0 : index\n',f'    %mz0 = index.max %m, %c0 : index\n    %npu_min = index.constant {T} : index\n    %npu_live = index.cmp ugt, %n, %npu_min : index\n    %mz = scf.select %npu_live, %mz0, %n : index\n')
s=t.rindex('kernel.def',0,h); pick=('kernel.def target(@flash_next_gdn_ba_wave32) '+b).replace('@npu_trim(','@npu_pick(')
pick=sub(pick,'scf.select %npu_live, %mz0, %n','scf.select %npu_live, %c0, %n')
t=t[:h]+b+'\n}\n\n'+pick+t[e:]
open(f,'w').write(t)
for f in ('dispatch/projection.loom','qsa_attention.loom'):
    t=open(P+f).read()
    t=re.sub(r'(kernel\.decl @npu_(?:ring|wait)\(%rows: index\) launch\()',r'\1%span_arg: buffer, ',t)
    t=re.sub(r'(kernel\.launch @npu_(?:ring|wait)\[%\w+\]\()([^)]*\) : \[index\]\()',r'\1%span, \2buffer, ',t)
    t,k=re.subn(r'scf\.select %(np|qn)_use, %\1_gpu0, %workload_count',r'scf.select %\1_use, %workload_count, %workload_count',t); assert k==1
    if 'projection' in f:
        t=sub(t,'kernel.decl @npu_trim(','kernel.decl @npu_pick(%rows: index) launch(%span_arg: buffer, %out_arg: buffer)\nkernel.decl @npu_trim(')
        a='      kernel.launch @npu_dec_zw[%workload_count](%span, %zn_base, %arena, %z) : [index](buffer, offset, buffer, buffer)\n'
        t=sub(t,a,a+'''      %zn_hb = index.constant 4096 : offset
      %zn_hdr = buffer.alloca<global> align(256) %zn_hb : buffer
      kernel.launch @npu_pick[%zn_one](%span, %zn_hdr) : [index](buffer, buffer)
      %c64_xpg = index.constant 64 : index
      template.apply<@flash_next.project_dense_q8_xpad>(%dense_weight_layout0, %workload_count, %hidden, %value_width, %z_weight_blocks, %c0, %c64_xpg, %zn_hdr, %input, %z_weight_shaped, %z) : (i1, index, index, index, index, index, index, buffer, buffer, view<[%value_width]x[%z_weight_blocks]x34xi8>, buffer)
''')
    open(P+f,'w').write(t)
for f in ('kernel/gdn_window.loom','kernel/gdn.loom'):
    t=open(P+f).read(); n=t.count('%offload = scalar.andi %is_ws')
    t=re.sub(r'^( *)%offload = scalar\.andi (%is_ws\w*), %tail : i1$',rf'\1%npu_min = index.constant {T} : index\n\1%npu_live = index.cmp ugt, %end, %npu_min : index\n\1%offload0 = scalar.andi \2, %tail : i1\n\1%offload = scalar.andi %offload0, %npu_live : i1',t,flags=re.M)
    print(f,'offload sites',n,t.count('%offload0 ='))
    open(P+f,'w').write(t)
