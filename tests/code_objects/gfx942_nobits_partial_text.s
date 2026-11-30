; First .text is valid (4-byte PROGBITS at 0x1000); second .text is a 5-byte
; executable SHT_NOBITS section at 0x2000 (empty file contents). Load must
; validate SectionRef::getSize() before skipping empty contents and reject it.
.text
s_endpgm
.section .text.nobits,"ax",@nobits
.space 5
