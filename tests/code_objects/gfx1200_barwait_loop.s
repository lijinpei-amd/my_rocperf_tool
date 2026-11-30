.text
s_nop 0
.Lhdr:
s_barrier_wait -1
s_nop 0
s_cbranch_scc0 .Lhdr
s_endpgm
