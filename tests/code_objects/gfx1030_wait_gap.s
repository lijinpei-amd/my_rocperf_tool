.text
s_mov_b32 s0, 0
v_nop
s_branch Lwait
s_mov_b32 s1, 1
s_waitcnt vmcnt(0)
v_nop
s_endpgm
Lwait:
s_waitcnt lgkmcnt(0)
s_setpc_b64 s[2:3]
