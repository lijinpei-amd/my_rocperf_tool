.text
s_barrier
s_waitcnt vmcnt(0)
.rept 24
s_nop 0
.endr
s_mov_b32 s0, 1
s_endpgm
