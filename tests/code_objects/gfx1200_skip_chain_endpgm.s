; Same 34 s_delay_alu (SKIP) + export (DONT_KNOW) chain as gfx1200_skip_chain.s
; followed by a valid s_endpgm at 0x94. Exercises explicit-PC start at 0x0,
; 0x4 (s_delay_alu), and 0x8c (export) attributing the final IMMED to 0x94.
.text
s_nop 0
.rept 34
s_delay_alu instid0(VALU_DEP_1)
.endr
export mrt0 v0, v0, v0, v0
s_endpgm
