// 64-row kernel of bfpgemm_rows_6656x32768, scheduled by hand. The order of
// loads and MACs is the schedule: check any edit on the device.
#include <aie_api/aie.hpp>
asm(R"AIE(
.text
.globl matmul_vectorized_different_datatypes
.p2align 4
.type matmul_vectorized_different_datatypes,@function
matmul_vectorized_different_datatypes:
movxm m2, #-9216
movxm m0, #-1152
movxm m1, #2048
mov p3, p2
mov p4, p2
padda [p3], m1
mov p5, p3
mova r1, #780
mova r24, #0
mova r25, #0
mov crrnd, #12
vlda.conv.fp32.bf16 cml0, [p2], #64
vlda.conv.fp32.bf16 cmh0, [p2], #64
vlda.conv.fp32.bf16 cml1, [p2], #64
vlda.conv.fp32.bf16 cmh1, [p2], #64
vlda.conv.fp32.bf16 cml2, [p3], #64
vlda.conv.fp32.bf16 cmh2, [p3], #64
vlda.conv.fp32.bf16 cml3, [p3], #64
vlda.conv.fp32.bf16 cmh3, [p3], #64
nop
vldb.fill.512 [p1, lf1, r25]
vldb.pop.576 ex0, [p1, lf1, r25]
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]
vlda.pop.576 ex8, [p0, lf0, r24]
vlda.pop.576 ex10, [p0, lf0, r24]
nop
nop
nop
nop
nop
nop
vldb.pop.576 ex9, [p1, lf1, r25]
vldb.pop.576 ex11, [p1, lf1, r25]
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm1, dm1, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm1, dm1, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p3], #64; vmac.f dm3, dm3, ex10, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64
vlda.conv.fp32.bf16 cmh2, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p4], #64; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh1, [p4], #64; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm0, dm0, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex3, r1
vlda.conv.fp32.bf16 cml3, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm0, dm0, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vmac.f dm0, dm0, ex8, ex3, r1
vlda.conv.fp32.bf16 cml0, [p3], #64; vmac.f dm1, dm1, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p3], #64; vmac.f dm2, dm2, ex10, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64
vlda.conv.fp32.bf16 cmh1, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml4, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml0, [p4], #64; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh0, [p4], #64; vmac.f dm4, dm4, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml1, [p5], #64; vmac.f dm0, dm0, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p5], #64; vmac.f dm1, dm1, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm3, dm3, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm4, dm4, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm0, dm0, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm3, dm3, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex3, r1
vlda.conv.fp32.bf16 cml2, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm4, dm4, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex6, ex2, r1
vlda.conv.fp32.bf16 cml3, [p2], #64; vmac.f dm3, dm3, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p2], #64; vmac.f dm4, dm4, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p3], #64; vmac.f dm0, dm0, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p3], #64; vmac.f dm1, dm1, ex10, ex3, r1
vlda.conv.fp32.bf16 cml0, [p3], #64
vlda.conv.fp32.bf16 cmh0, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml3, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml4, [p4], #64; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh4, [p4], #64; vmac.f dm3, dm3, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p5], #64; vmac.f dm4, dm4, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p5], #64; vmac.f dm0, dm0, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p5], #64; vmac.f dm2, dm2, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p5], #64; vmac.f dm3, dm3, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm3, dm3, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm4, dm4, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm0, dm0, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm2, dm2, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm3, dm3, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm3, dm3, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex6, ex2, r1
vlda.conv.fp32.bf16 cml2, [p2], #64; vmac.f dm2, dm2, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p2], #64; vmac.f dm3, dm3, ex8, ex3, r1
vlda.conv.fp32.bf16 cml3, [p3], #64; vmac.f dm4, dm4, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p3], #64; vmac.f dm0, dm0, ex10, ex3, r1
vlda.conv.fp32.bf16 cml4, [p3], #64
vlda.conv.fp32.bf16 cmh4, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p4], #64; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh3, [p4], #64; vmac.f dm2, dm2, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml4, [p5], #64; vmac.f dm3, dm3, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p5], #64; vmac.f dm4, dm4, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml0, [p5], #64; vmac.f dm1, dm1, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p5], #64; vmac.f dm2, dm2, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm2, dm2, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm4, dm4, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm2, dm2, ex8, ex3, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm2, dm2, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm4, dm4, ex6, ex2, r1
vlda.conv.fp32.bf16 cml1, [p2], #64; vmac.f dm1, dm1, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p2], #64; vmac.f dm2, dm2, ex8, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64; vmac.f dm3, dm3, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p3], #64; vmac.f dm4, dm4, ex10, ex3, r1
vlda.conv.fp32.bf16 cml3, [p3], #64
vlda.conv.fp32.bf16 cmh3, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml1, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml2, [p4], #64; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh2, [p4], #64; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml4, [p5], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p5], #64; vmac.f dm1, dm1, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm1, dm1, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p3], #64; vmac.f dm3, dm3, ex10, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64
vlda.conv.fp32.bf16 cmh2, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p4], #64; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh1, [p4], #64; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm0, dm0, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex3, r1
vlda.conv.fp32.bf16 cml3, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm0, dm0, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vmac.f dm0, dm0, ex8, ex3, r1
vlda.conv.fp32.bf16 cml0, [p3], #64; vmac.f dm1, dm1, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p3], #64; vmac.f dm2, dm2, ex10, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64
vlda.conv.fp32.bf16 cmh1, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml4, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml0, [p4], #64; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh0, [p4], #64; vmac.f dm4, dm4, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml1, [p5], #64; vmac.f dm0, dm0, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p5], #64; vmac.f dm1, dm1, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm3, dm3, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm4, dm4, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex11, r1
padda [p2], m1; vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex9, r1
padda [p3], m1; vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm0, dm0, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm3, dm3, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex3, r1
vlda.conv.fp32.bf16 cml2, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; paddb [p1], m2; vmac.f dm3, dm3, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm4, dm4, ex5, ex11, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex6, ex2, r1
vlda.conv.fp32.bf16 cml3, [p2], #64; vmac.f dm3, dm3, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p2], #64; vmac.f dm4, dm4, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p3], #64; vmac.f dm0, dm0, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p3], #64; vmac.f dm1, dm1, ex10, ex3, r1
vlda.conv.fp32.bf16 cml0, [p3], #64
vlda.conv.fp32.bf16 cmh0, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml3, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml4, [p4], #64; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh4, [p4], #64; vmac.f dm3, dm3, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p5], #64; vmac.f dm4, dm4, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p5], #64; vmac.f dm0, dm0, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p5], #64; vmac.f dm2, dm2, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p5], #64; vmac.f dm3, dm3, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; padds [p4], m1; vmac.f dm4, dm4, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; padds [p5], m1; vmac.f dm0, dm0, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm3, dm3, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm4, dm4, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm0, dm0, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm2, dm2, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm3, dm3, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm3, dm3, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex6, ex2, r1
vlda.conv.fp32.bf16 cml2, [p2], #64; vmac.f dm2, dm2, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p2], #64; vmac.f dm3, dm3, ex8, ex3, r1
vlda.conv.fp32.bf16 cml3, [p3], #64; vmac.f dm4, dm4, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p3], #64; vmac.f dm0, dm0, ex10, ex3, r1
vlda.conv.fp32.bf16 cml4, [p3], #64
vlda.conv.fp32.bf16 cmh4, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p4], #64; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh3, [p4], #64; vmac.f dm2, dm2, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml4, [p5], #64; vmac.f dm3, dm3, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p5], #64; vmac.f dm4, dm4, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml0, [p5], #64; vmac.f dm1, dm1, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p5], #64; vmac.f dm2, dm2, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm2, dm2, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm4, dm4, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm2, dm2, ex8, ex3, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm2, dm2, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm4, dm4, ex6, ex2, r1
vlda.conv.fp32.bf16 cml1, [p2], #64; vmac.f dm1, dm1, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p2], #64; vmac.f dm2, dm2, ex8, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64; vmac.f dm3, dm3, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p3], #64; vmac.f dm4, dm4, ex10, ex3, r1
vlda.conv.fp32.bf16 cml3, [p3], #64
vlda.conv.fp32.bf16 cmh3, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml1, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml2, [p4], #64; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh2, [p4], #64; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml4, [p5], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p5], #64; vmac.f dm1, dm1, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm1, dm1, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p3], #64; vmac.f dm3, dm3, ex10, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64
vlda.conv.fp32.bf16 cmh2, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p4], #64; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh1, [p4], #64; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm0, dm0, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex3, r1
vlda.conv.fp32.bf16 cml3, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm0, dm0, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vmac.f dm0, dm0, ex8, ex3, r1
vlda.conv.fp32.bf16 cml0, [p3], #64; vmac.f dm1, dm1, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p3], #64; vmac.f dm2, dm2, ex10, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64
vlda.conv.fp32.bf16 cmh1, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml4, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml0, [p4], #64; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh0, [p4], #64; vmac.f dm4, dm4, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml1, [p5], #64; vmac.f dm0, dm0, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p5], #64; vmac.f dm1, dm1, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm3, dm3, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm4, dm4, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm0, dm0, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm3, dm3, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex3, r1
vlda.conv.fp32.bf16 cml2, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm4, dm4, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex6, ex2, r1
vlda.conv.fp32.bf16 cml3, [p2], #64; vmac.f dm3, dm3, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p2], #64; vmac.f dm4, dm4, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p3], #64; vmac.f dm0, dm0, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p3], #64; vmac.f dm1, dm1, ex10, ex3, r1
vlda.conv.fp32.bf16 cml0, [p3], #64
vlda.conv.fp32.bf16 cmh0, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml3, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml4, [p4], #64; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh4, [p4], #64; vmac.f dm3, dm3, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p5], #64; vmac.f dm4, dm4, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p5], #64; vmac.f dm0, dm0, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p5], #64; vmac.f dm2, dm2, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p5], #64; vmac.f dm3, dm3, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm3, dm3, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm4, dm4, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm0, dm0, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm2, dm2, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm3, dm3, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm3, dm3, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex6, ex2, r1
vlda.conv.fp32.bf16 cml2, [p2], #64; vmac.f dm2, dm2, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p2], #64; vmac.f dm3, dm3, ex8, ex3, r1
vlda.conv.fp32.bf16 cml3, [p3], #64; vmac.f dm4, dm4, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p3], #64; vmac.f dm0, dm0, ex10, ex3, r1
vlda.conv.fp32.bf16 cml4, [p3], #64
vlda.conv.fp32.bf16 cmh4, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p4], #64; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh3, [p4], #64; vmac.f dm2, dm2, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml4, [p5], #64; vmac.f dm3, dm3, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p5], #64; vmac.f dm4, dm4, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml0, [p5], #64; vmac.f dm1, dm1, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p5], #64; vmac.f dm2, dm2, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm2, dm2, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm4, dm4, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm2, dm2, ex8, ex3, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm2, dm2, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm4, dm4, ex6, ex2, r1
vlda.conv.fp32.bf16 cml1, [p2], #64; vmac.f dm1, dm1, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p2], #64; vmac.f dm2, dm2, ex8, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64; vmac.f dm3, dm3, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p3], #64; vmac.f dm4, dm4, ex10, ex3, r1
vlda.conv.fp32.bf16 cml3, [p3], #64
vlda.conv.fp32.bf16 cmh3, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml1, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml2, [p4], #64; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh2, [p4], #64; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml4, [p5], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p5], #64; vmac.f dm1, dm1, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex11, r1
padda [p2], m1; vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
padda [p3], m1; vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; paddb [p1], m2; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm1, dm1, ex5, ex11, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p3], #64; vmac.f dm3, dm3, ex10, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64
vlda.conv.fp32.bf16 cmh2, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p4], #64; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh1, [p4], #64; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm0, dm0, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; padds [p4], m1; vmac.f dm1, dm1, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; padds [p5], m1; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex3, r1
vlda.conv.fp32.bf16 cml3, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm0, dm0, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vmac.f dm0, dm0, ex8, ex3, r1
vlda.conv.fp32.bf16 cml0, [p3], #64; vmac.f dm1, dm1, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p3], #64; vmac.f dm2, dm2, ex10, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64
vlda.conv.fp32.bf16 cmh1, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml4, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml0, [p4], #64; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh0, [p4], #64; vmac.f dm4, dm4, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml1, [p5], #64; vmac.f dm0, dm0, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p5], #64; vmac.f dm1, dm1, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm3, dm3, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm4, dm4, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm0, dm0, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm3, dm3, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex3, r1
vlda.conv.fp32.bf16 cml2, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm4, dm4, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex6, ex2, r1
vlda.conv.fp32.bf16 cml3, [p2], #64; vmac.f dm3, dm3, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p2], #64; vmac.f dm4, dm4, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p3], #64; vmac.f dm0, dm0, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p3], #64; vmac.f dm1, dm1, ex10, ex3, r1
vlda.conv.fp32.bf16 cml0, [p3], #64
vlda.conv.fp32.bf16 cmh0, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml3, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml4, [p4], #64; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh4, [p4], #64; vmac.f dm3, dm3, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p5], #64; vmac.f dm4, dm4, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p5], #64; vmac.f dm0, dm0, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p5], #64; vmac.f dm2, dm2, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p5], #64; vmac.f dm3, dm3, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm3, dm3, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm4, dm4, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm0, dm0, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm2, dm2, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm3, dm3, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm3, dm3, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex6, ex2, r1
vlda.conv.fp32.bf16 cml2, [p2], #64; vmac.f dm2, dm2, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p2], #64; vmac.f dm3, dm3, ex8, ex3, r1
vlda.conv.fp32.bf16 cml3, [p3], #64; vmac.f dm4, dm4, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p3], #64; vmac.f dm0, dm0, ex10, ex3, r1
vlda.conv.fp32.bf16 cml4, [p3], #64
vlda.conv.fp32.bf16 cmh4, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p4], #64; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh3, [p4], #64; vmac.f dm2, dm2, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml4, [p5], #64; vmac.f dm3, dm3, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p5], #64; vmac.f dm4, dm4, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml0, [p5], #64; vmac.f dm1, dm1, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p5], #64; vmac.f dm2, dm2, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm2, dm2, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm4, dm4, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm2, dm2, ex8, ex3, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm2, dm2, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm4, dm4, ex6, ex2, r1
vlda.conv.fp32.bf16 cml1, [p2], #64; vmac.f dm1, dm1, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p2], #64; vmac.f dm2, dm2, ex8, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64; vmac.f dm3, dm3, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p3], #64; vmac.f dm4, dm4, ex10, ex3, r1
vlda.conv.fp32.bf16 cml3, [p3], #64
vlda.conv.fp32.bf16 cmh3, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml1, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml2, [p4], #64; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh2, [p4], #64; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml4, [p5], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p5], #64; vmac.f dm1, dm1, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm1, dm1, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p3], #64; vmac.f dm3, dm3, ex10, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64
vlda.conv.fp32.bf16 cmh2, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p4], #64; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh1, [p4], #64; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm0, dm0, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex3, r1
vlda.conv.fp32.bf16 cml3, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm0, dm0, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vmac.f dm0, dm0, ex8, ex3, r1
vlda.conv.fp32.bf16 cml0, [p3], #64; vmac.f dm1, dm1, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p3], #64; vmac.f dm2, dm2, ex10, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64
vlda.conv.fp32.bf16 cmh1, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml4, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml0, [p4], #64; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh0, [p4], #64; vmac.f dm4, dm4, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml1, [p5], #64; vmac.f dm0, dm0, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p5], #64; vmac.f dm1, dm1, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm3, dm3, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm4, dm4, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm0, dm0, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm3, dm3, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex3, r1
vlda.conv.fp32.bf16 cml2, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm4, dm4, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex6, ex2, r1
vlda.conv.fp32.bf16 cml3, [p2], #64; vmac.f dm3, dm3, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p2], #64; vmac.f dm4, dm4, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p3], #64; vmac.f dm0, dm0, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p3], #64; vmac.f dm1, dm1, ex10, ex3, r1
vlda.conv.fp32.bf16 cml0, [p3], #64
vlda.conv.fp32.bf16 cmh0, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml3, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml4, [p4], #64; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh4, [p4], #64; vmac.f dm3, dm3, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p5], #64; vmac.f dm4, dm4, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p5], #64; vmac.f dm0, dm0, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p5], #64; vmac.f dm2, dm2, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p5], #64; vmac.f dm3, dm3, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex11, r1
padda [p2], m1; vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex9, r1
padda [p3], m1; vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm3, dm3, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm4, dm4, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm0, dm0, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm2, dm2, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm3, dm3, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; paddb [p1], m2; vmac.f dm2, dm2, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm3, dm3, ex5, ex11, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex6, ex2, r1
vlda.conv.fp32.bf16 cml2, [p2], #64; vmac.f dm2, dm2, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p2], #64; vmac.f dm3, dm3, ex8, ex3, r1
vlda.conv.fp32.bf16 cml3, [p3], #64; vmac.f dm4, dm4, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p3], #64; vmac.f dm0, dm0, ex10, ex3, r1
vlda.conv.fp32.bf16 cml4, [p3], #64
vlda.conv.fp32.bf16 cmh4, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p4], #64; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh3, [p4], #64; vmac.f dm2, dm2, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml4, [p5], #64; vmac.f dm3, dm3, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p5], #64; vmac.f dm4, dm4, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml0, [p5], #64; vmac.f dm1, dm1, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p5], #64; vmac.f dm2, dm2, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; padds [p4], m1; vmac.f dm3, dm3, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; padds [p5], m1; vmac.f dm4, dm4, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm2, dm2, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm4, dm4, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm2, dm2, ex8, ex3, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm2, dm2, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm4, dm4, ex6, ex2, r1
vlda.conv.fp32.bf16 cml1, [p2], #64; vmac.f dm1, dm1, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p2], #64; vmac.f dm2, dm2, ex8, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64; vmac.f dm3, dm3, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p3], #64; vmac.f dm4, dm4, ex10, ex3, r1
vlda.conv.fp32.bf16 cml3, [p3], #64
vlda.conv.fp32.bf16 cmh3, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml1, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml2, [p4], #64; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh2, [p4], #64; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml4, [p5], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p5], #64; vmac.f dm1, dm1, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm1, dm1, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p3], #64; vmac.f dm3, dm3, ex10, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64
vlda.conv.fp32.bf16 cmh2, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p4], #64; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh1, [p4], #64; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm0, dm0, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex3, r1
vlda.conv.fp32.bf16 cml3, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm0, dm0, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vmac.f dm0, dm0, ex8, ex3, r1
vlda.conv.fp32.bf16 cml0, [p3], #64; vmac.f dm1, dm1, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p3], #64; vmac.f dm2, dm2, ex10, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64
vlda.conv.fp32.bf16 cmh1, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml4, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml0, [p4], #64; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh0, [p4], #64; vmac.f dm4, dm4, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml1, [p5], #64; vmac.f dm0, dm0, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p5], #64; vmac.f dm1, dm1, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm3, dm3, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm4, dm4, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm0, dm0, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm3, dm3, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex3, r1
vlda.conv.fp32.bf16 cml2, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm4, dm4, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex6, ex2, r1
vlda.conv.fp32.bf16 cml3, [p2], #64; vmac.f dm3, dm3, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p2], #64; vmac.f dm4, dm4, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p3], #64; vmac.f dm0, dm0, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p3], #64; vmac.f dm1, dm1, ex10, ex3, r1
vlda.conv.fp32.bf16 cml0, [p3], #64
vlda.conv.fp32.bf16 cmh0, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml3, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml4, [p4], #64; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh4, [p4], #64; vmac.f dm3, dm3, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p5], #64; vmac.f dm4, dm4, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p5], #64; vmac.f dm0, dm0, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p5], #64; vmac.f dm2, dm2, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p5], #64; vmac.f dm3, dm3, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm3, dm3, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm4, dm4, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm0, dm0, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm2, dm2, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm3, dm3, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm0, dm0, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm3, dm3, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm0, dm0, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex6, ex2, r1
vlda.conv.fp32.bf16 cml2, [p2], #64; vmac.f dm2, dm2, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p2], #64; vmac.f dm3, dm3, ex8, ex3, r1
vlda.conv.fp32.bf16 cml3, [p3], #64; vmac.f dm4, dm4, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh3, [p3], #64; vmac.f dm0, dm0, ex10, ex3, r1
vlda.conv.fp32.bf16 cml4, [p3], #64
vlda.conv.fp32.bf16 cmh4, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p4], #64; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh3, [p4], #64; vmac.f dm2, dm2, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml4, [p5], #64; vmac.f dm3, dm3, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p5], #64; vmac.f dm4, dm4, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml0, [p5], #64; vmac.f dm1, dm1, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p5], #64; vmac.f dm2, dm2, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm2, dm2, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm2, dm2, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm4, dm4, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm2, dm2, ex8, ex3, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm4, dm4, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm2, dm2, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm4, dm4, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm4, dm4, ex6, ex2, r1
vlda.conv.fp32.bf16 cml1, [p2], #64; vmac.f dm1, dm1, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p2], #64; vmac.f dm2, dm2, ex8, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64; vmac.f dm3, dm3, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh2, [p3], #64; vmac.f dm4, dm4, ex10, ex3, r1
vlda.conv.fp32.bf16 cml3, [p3], #64
vlda.conv.fp32.bf16 cmh3, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml1, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh1, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml2, [p4], #64; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh2, [p4], #64; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml4, [p5], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh4, [p5], #64; vmac.f dm1, dm1, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm1, dm1, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm1, dm1, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml4, [p2], #64; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh4, [p2], #64; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm3, dm3, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vmac.f dm1, dm1, ex5, ex11, r1
padda [p0], m0; vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex9, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm3, dm3, ex7, ex11, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm0, dm0, ex4, ex0, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm1, dm1, ex4, ex2, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm2, dm2, ex6, ex0, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm3, dm3, ex6, ex2, r1
vlda.conv.fp32.bf16 cml0, [p2], #64; vmac.f dm0, dm0, ex8, ex1, r1
vlda.conv.fp32.bf16 cmh0, [p2], #64; vmac.f dm1, dm1, ex8, ex3, r1
vlda.conv.fp32.bf16 cml1, [p3], #64; vmac.f dm2, dm2, ex10, ex1, r1
vlda.conv.fp32.bf16 cmh1, [p3], #64; vmac.f dm3, dm3, ex10, ex3, r1
vlda.conv.fp32.bf16 cml2, [p3], #64
vlda.conv.fp32.bf16 cmh2, [p3], #64
vldb.pop.576 ex9, [p1, lf1, r25]; vst.conv.bf16.fp32 cml0, [p4], #64
vldb.pop.576 ex11, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh0, [p4], #64
vlda.pop.576 ex5, [p0, lf0, r24]; vst.conv.bf16.fp32 cml1, [p4], #64; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vst.conv.bf16.fp32 cmh1, [p4], #64; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vst.conv.bf16.fp32 cml2, [p5], #64; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vst.conv.bf16.fp32 cmh2, [p5], #64; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vst.conv.bf16.fp32 cml3, [p5], #64; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vldb.fill.512 [p1, lf1, r25]; vst.conv.bf16.fp32 cmh3, [p5], #64; vmac.f dm0, dm0, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vlda.fill.512 [p0, lf0, r24]; vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex11, r1
vldb.pop.576 ex9, [p1, lf1, r25]; vmac.f dm1, dm1, ex7, ex9, r1
vldb.pop.576 ex11, [p1, lf1, r25]; vmac.f dm2, dm2, ex7, ex11, r1
vlda.pop.576 ex5, [p0, lf0, r24]; vmac.f dm4, dm4, ex4, ex0, r1
vlda.pop.576 ex7, [p0, lf0, r24]; vmac.f dm0, dm0, ex4, ex2, r1
vldb.pop.576 ex0, [p1, lf1, r25]; vmac.f dm1, dm1, ex6, ex0, r1
vldb.pop.576 ex2, [p1, lf1, r25]; vmac.f dm2, dm2, ex6, ex2, r1
vlda.pop.576 ex4, [p0, lf0, r24]; vmac.f dm4, dm4, ex8, ex1, r1
vlda.pop.576 ex6, [p0, lf0, r24]; vmac.f dm0, dm0, ex8, ex3, r1
vldb.pop.576 ex1, [p1, lf1, r25]; vmac.f dm1, dm1, ex10, ex1, r1
vldb.pop.576 ex3, [p1, lf1, r25]; vmac.f dm2, dm2, ex10, ex3, r1
vlda.pop.576 ex8, [p0, lf0, r24]; vmac.f dm4, dm4, ex5, ex9, r1
vlda.pop.576 ex10, [p0, lf0, r24]; vmac.f dm0, dm0, ex5, ex11, r1
vmac.f dm1, dm1, ex7, ex9, r1
vmac.f dm2, dm2, ex7, ex11, r1
vmac.f dm4, dm4, ex4, ex0, r1
vmac.f dm0, dm0, ex4, ex2, r1
vmac.f dm1, dm1, ex6, ex0, r1
vmac.f dm2, dm2, ex6, ex2, r1
vmac.f dm4, dm4, ex8, ex1, r1
vmac.f dm0, dm0, ex8, ex3, r1
vmac.f dm1, dm1, ex10, ex1, r1
vmac.f dm2, dm2, ex10, ex3, r1
nop
nop
vst.conv.bf16.fp32 cml4, [p4], #64
vst.conv.bf16.fp32 cmh4, [p4], #64
vst.conv.bf16.fp32 cml0, [p4], #64
vst.conv.bf16.fp32 cmh0, [p4], #64
vst.conv.bf16.fp32 cml1, [p5], #64
vst.conv.bf16.fp32 cmh1, [p5], #64
vst.conv.bf16.fp32 cml2, [p5], #64
vst.conv.bf16.fp32 cmh2, [p5], #64
ret lr
nop
nop
nop
nop
nop
.size matmul_vectorized_different_datatypes, .-matmul_vectorized_different_datatypes
)AIE");
