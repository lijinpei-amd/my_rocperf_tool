; Two adjacent dword-aligned .text sections: .text[0] at 0x1000 has a 4-byte
; s_endpgm, and broken .text[1] starts immediately at 0x1004 (s_endpgm + 4)
; with s_nop 0 followed by a truncated 8-byte MFMA (0xD3CC8000).
; Speculative stitcher lookahead from 0x1000 to 0x1004 hits .text[1]'s lazy
; decode error, while --decode_all_insts and executed 0x1004 records must fail.
.text
s_endpgm
.section .text.trunc,"ax",@progbits
s_nop 0
.long 0xD3CC8000
