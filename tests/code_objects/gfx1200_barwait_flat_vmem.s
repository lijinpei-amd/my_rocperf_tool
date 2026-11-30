.text
s_nop 0
s_barrier_wait 0
flat_load_b32 v0, v[2:3]
flat_load_b32 v1, v[2:3]
buffer_load_b32 v2, off, s[0:3], null
s_endpgm
