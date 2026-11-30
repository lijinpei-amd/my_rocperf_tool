; First .text is valid, second .text has a partial final dword (5 bytes).
; ObjectFileInfo::load must validate every .text section and reject the object.
.text
s_endpgm
.section .text.bad,"ax",@progbits
s_endpgm
.byte 0
