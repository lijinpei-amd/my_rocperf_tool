; Genuine 0-byte .text sections sharing vaddr 0x1000 with a valid non-empty
; .text section. Keeping empty sections out of address lookup prevents them
; from shadowing 0x1000 regardless of section order.
.section .text.empty_before,"ax",@progbits
.text
s_endpgm
.section .text.empty_after,"ax",@progbits
