; Native Stitcher fixture for explicit PC failure even when all wave records
; recover at wrong PCs: 0x10 is `s_cbranch_join s0` (unparseable register
; operand in PCTranslator::getjump_loc), 0x18 is OOB, and 0x08/0x0c match
; NEXT/IMMED if Stitcher falls back after a failed explicit pc_info.
.text
s_nop 0
s_setpc_b64 s[2:3]
s_cbranch_scc0 0
s_endpgm
s_cbranch_join s0
s_endpgm
