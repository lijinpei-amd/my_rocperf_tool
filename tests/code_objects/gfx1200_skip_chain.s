; Straight-line gfx1200 kernel with 34 s_delay_alu (SKIP) instructions followed
; by an export (DONT_KNOW) instruction right before the end of .text (0x94).
; Exercises unbounded skip-chain walking across both SKIP and DONT_KNOW
; instructions when a trailing s_endpgm is missing at 0x94.
.text
s_nop 0
.rept 34
s_delay_alu instid0(VALU_DEP_1)
.endr
export mrt0 v0, v0, v0, v0
