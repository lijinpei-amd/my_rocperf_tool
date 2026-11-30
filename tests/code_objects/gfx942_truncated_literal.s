; Two dword-aligned .text sections exercising short-tail literal handling:
; .text[0] at 0x1000 ends with a complete 8-byte literal instruction
; (s_mov_b32 s0, 0x12345678, positive control);
; .text[1] at 0x2000 has s_nop 0 followed by only the first 4 bytes of
; `s_mov_b32 s0, <imm32>` (0xBE8000FF), which crashes unpadded LLVM 22.1.8
; AMDGPUDisassembler::errOperand() and must instead fail cleanly at offset 0x4.
.text
s_mov_b32 s0, 0x12345678
.section .text.trunc_lit,"ax",@progbits
s_nop 0
.long 0xBE8000FF
