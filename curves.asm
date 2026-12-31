%ifidn __OUTPUT_FORMAT__, macho64
    %define symbol(x) _ %+ x
%else
    %define symbol(x) x
%endif
%if __BITS__ = 64
    default rel
%endif

; cdecl passes x on the stack and returns a double in ST0.
; System V AMD64 uses XMM0 for both.
%macro curve 1
    global symbol(%1)
symbol(%1):
%if __BITS__ = 32
    movsd xmm0, [esp+4]
%endif
%endmacro

%macro finish 0
%if __BITS__ = 32
    sub esp, 8
    movsd [esp], xmm0
    fld qword [esp]
    add esp, 8
%endif
    ret
%endmacro

section .text
align 8
one: dq 1.0
scale: dq 1.5
offset: dq 3.0
slope: dq 2.5
intercept: dq 9.5
five: dq 5.0
neg_scale: dq -1.5
neg_five: dq -5.0

curve f1
    addsd xmm0, [one]
    movsd xmm1, [scale]
    divsd xmm1, xmm0
    movsd xmm0, xmm1
    addsd xmm0, [offset]
    finish

curve f2
    mulsd xmm0, [slope]
    subsd xmm0, [intercept]
    finish

curve f3
    movsd xmm1, [five]
    divsd xmm1, xmm0
    movsd xmm0, xmm1
    finish

curve df1
    addsd xmm0, [one]
    mulsd xmm0, xmm0
    movsd xmm1, [neg_scale]
    divsd xmm1, xmm0
    movsd xmm0, xmm1
    finish

curve df2
    movsd xmm0, [slope]
    finish

curve df3
    mulsd xmm0, xmm0
    movsd xmm1, [neg_five]
    divsd xmm1, xmm0
    movsd xmm0, xmm1
    finish

%ifidn __OUTPUT_FORMAT__, elf32
section .note.GNU-stack noalloc noexec nowrite progbits
%elifidn __OUTPUT_FORMAT__, elf64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
