; Two dword-aligned .text sections: .text[0] at 0x1000 is valid (s_endpgm),
; and .text[1] at 0x2000 has s_nop 0 at offset 0x0 followed by only the first
; 4 bytes of 8-byte `v_mfma_f32_32x32x8_f16` (0xD3CC8000) at offset 0x4.
; Load succeeds lazily; querying 0x1000 succeeds; querying 0x2000 or calling
; decode_all() fails repeatably with a checked error naming offset 0x4.
.text
s_endpgm
.section .text.trunc,"ax",@progbits
s_nop 0
.long 0xD3CC8000
