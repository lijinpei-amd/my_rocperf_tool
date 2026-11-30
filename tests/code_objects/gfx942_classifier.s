; Minimal instructions exercising decoder classifier initialization gating:
; vector-only (v_*), branch (*branch*), and trie-initializing (s_endpgm).
v_nop                                                     ; 0x00
s_branch 0                                                ; 0x04
s_cbranch_scc0 0                                          ; 0x08
s_endpgm                                                  ; 0x0c
