0000000000000000 <dex_add_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0xc6 <dex_add_vec2d2_independent+0xc6>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_add_vec2d2_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x8f <dex_add_vec2d2_independent+0x8f>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x30
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	movapd	xmm0, xmmword ptr [rcx + 2*r10 - 0x60]
      37:      	addpd	xmm0, xmmword ptr [rcx + 2*r10 - 0x40]
      3e:      	movapd	xmm1, xmmword ptr [rcx + 2*r10 - 0x50]
      45:      	addpd	xmm1, xmmword ptr [rcx + 2*r10 - 0x30]
      4c:      	movapd	xmmword ptr [rdx + r10 - 0x30], xmm0
      53:      	movapd	xmmword ptr [rdx + r10 - 0x20], xmm1
      5a:      	movapd	xmm0, xmmword ptr [rcx + 2*r10 - 0x20]
      61:      	addpd	xmm0, xmmword ptr [rcx + 2*r10]
      67:      	movapd	xmm1, xmmword ptr [rcx + 2*r10 - 0x10]
      6e:      	addpd	xmm1, xmmword ptr [rcx + 2*r10 + 0x10]
      75:      	movapd	xmmword ptr [rdx + r10 - 0x10], xmm0
      7c:      	movapd	xmmword ptr [rdx + r10], xmm1
      82:      	add	rax, 0x2
      86:      	add	r10, 0x40
      8a:      	cmp	r9, rax
      8d:      	jne	0x30 <dex_add_vec2d2_independent+0x30>
      8f:      	test	r8b, 0x1
      93:      	je	0xc6 <dex_add_vec2d2_independent+0xc6>
      95:      	mov	r8, rax
      98:      	shl	r8, 0x6
      9c:      	movapd	xmm0, xmmword ptr [rcx + r8]
      a2:      	movapd	xmm1, xmmword ptr [rcx + r8 + 0x10]
      a9:      	addpd	xmm0, xmmword ptr [rcx + r8 + 0x20]
      b0:      	addpd	xmm1, xmmword ptr [rcx + r8 + 0x30]
      b7:      	shl	rax, 0x5
      bb:      	movapd	xmmword ptr [rdx + rax], xmm0
      c0:      	movapd	xmmword ptr [rdx + rax + 0x10], xmm1
      c6:      	ret
0000000000000000 <dex_add_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x5f <dex_add_vec2d4_independent+0x5f>
       5:      	mov	eax, 0x30
       a:      	nop	word ptr [rax + rax]
      10:      	movapd	xmm0, xmmword ptr [rcx + 2*rax - 0x60]
      16:      	movapd	xmm1, xmmword ptr [rcx + 2*rax - 0x50]
      1c:      	movapd	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
      22:      	movapd	xmm3, xmmword ptr [rcx + 2*rax - 0x30]
      28:      	addpd	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      2e:      	addpd	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      34:      	addpd	xmm3, xmmword ptr [rcx + 2*rax + 0x10]
      3a:      	addpd	xmm2, xmmword ptr [rcx + 2*rax]
      3f:      	movapd	xmmword ptr [rdx + rax - 0x30], xmm0
      45:      	movapd	xmmword ptr [rdx + rax - 0x20], xmm1
      4b:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm2
      51:      	movapd	xmmword ptr [rdx + rax], xmm3
      56:      	add	rax, 0x40
      5a:      	dec	r8
      5d:      	jne	0x10 <dex_add_vec2d4_independent+0x10>
      5f:      	ret
0000000000000000 <dex_add_vec2d8_independent>:
       0:      	sub	rsp, 0x28
       4:      	movapd	xmmword ptr [rsp + 0x10], xmm7
       a:      	movapd	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0xcd <dex_add_vec2d8_independent+0xcd>
      18:      	mov	eax, 0x70
      1d:      	nop	dword ptr [rax]
      20:      	movapd	xmm0, xmmword ptr [rcx + 2*rax - 0xe0]
      29:      	movapd	xmm1, xmmword ptr [rcx + 2*rax - 0xd0]
      32:      	movapd	xmm2, xmmword ptr [rcx + 2*rax - 0xc0]
      3b:      	movapd	xmm3, xmmword ptr [rcx + 2*rax - 0xb0]
      44:      	movapd	xmm4, xmmword ptr [rcx + 2*rax - 0xa0]
      4d:      	movapd	xmm5, xmmword ptr [rcx + 2*rax - 0x90]
      56:      	movapd	xmm6, xmmword ptr [rcx + 2*rax - 0x80]
      5c:      	movapd	xmm7, xmmword ptr [rcx + 2*rax - 0x70]
      62:      	addpd	xmm3, xmmword ptr [rcx + 2*rax - 0x30]
      68:      	addpd	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
      6e:      	addpd	xmm1, xmmword ptr [rcx + 2*rax - 0x50]
      74:      	addpd	xmm0, xmmword ptr [rcx + 2*rax - 0x60]
      7a:      	addpd	xmm7, xmmword ptr [rcx + 2*rax + 0x10]
      80:      	addpd	xmm6, xmmword ptr [rcx + 2*rax]
      85:      	addpd	xmm5, xmmword ptr [rcx + 2*rax - 0x10]
      8b:      	addpd	xmm4, xmmword ptr [rcx + 2*rax - 0x20]
      91:      	movapd	xmmword ptr [rdx + rax - 0x70], xmm0
      97:      	movapd	xmmword ptr [rdx + rax - 0x60], xmm1
      9d:      	movapd	xmmword ptr [rdx + rax - 0x50], xmm2
      a3:      	movapd	xmmword ptr [rdx + rax - 0x40], xmm3
      a9:      	movapd	xmmword ptr [rdx + rax - 0x30], xmm4
      af:      	movapd	xmmword ptr [rdx + rax - 0x20], xmm5
      b5:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm6
      bb:      	movapd	xmmword ptr [rdx + rax], xmm7
      c0:      	sub	rax, -0x80
      c4:      	dec	r8
      c7:      	jne	0x20 <dex_add_vec2d8_independent+0x20>
      cd:      	movaps	xmm6, xmmword ptr [rsp]
      d1:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      d6:      	add	rsp, 0x28
      da:      	ret
0000000000000000 <dex_add_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x2b <dex_add_vec2d_dependent+0x2b>
       5:      	cmp	r8, 0x1
       9:      	jne	0x3b <dex_add_vec2d_dependent+0x3b>
       b:      	movsd	xmm1, qword ptr [rip]   # 0x13 <dex_add_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x5
      1c:      	test	r8b, 0x1
      20:      	jne	0xa5 <dex_add_vec2d_dependent+0xa5>
      26:      	jmp	0xb8 <dex_add_vec2d_dependent+0xb8>
      2b:      	xorps	xmm1, xmm1
      2e:      	xorps	xmm0, xmm0
      31:      	movsd	qword ptr [rdx], xmm0
      35:      	movsd	qword ptr [rdx + 0x8], xmm1
      3a:      	ret
      3b:      	mov	r9, r8
      3e:      	and	r9, -0x2
      42:      	lea	r10, [rcx + 0x30]
      46:      	movsd	xmm0, qword ptr [rip]   # 0x4e <dex_add_vec2d_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      4e:      	xor	eax, eax
      50:      	movsd	xmm1, qword ptr [rip]   # 0x58 <dex_add_vec2d_dependent+0x58>
		0000000000000054:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      58:      	nop	dword ptr [rax + rax]
      60:      	mulsd	xmm0, xmm1
      64:      	addsd	xmm0, qword ptr [r10 - 0x20]
      6a:      	addsd	xmm0, qword ptr [r10 - 0x30]
      70:      	mulsd	xmm0, xmm1
      74:      	addsd	xmm0, qword ptr [r10]
      79:      	addsd	xmm0, qword ptr [r10 - 0x10]
      7f:      	add	rax, 0x2
      83:      	add	r10, 0x40
      87:      	cmp	r9, rax
      8a:      	jne	0x60 <dex_add_vec2d_dependent+0x60>
      8c:      	movsd	xmm1, qword ptr [rip]   # 0x94 <dex_add_vec2d_dependent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      94:      	mulsd	xmm1, xmm0
      98:      	mov	r9, r8
      9b:      	shl	r9, 0x5
      9f:      	test	r8b, 0x1
      a3:      	je	0xb8 <dex_add_vec2d_dependent+0xb8>
      a5:      	shl	rax, 0x5
      a9:      	addsd	xmm1, qword ptr [rcx + rax + 0x10]
      af:      	addsd	xmm1, qword ptr [rcx + rax]
      b4:      	movapd	xmm0, xmm1
      b8:      	movsd	xmm1, qword ptr [rcx + r9 - 0x18]
      bf:      	addsd	xmm1, qword ptr [rcx + r9 - 0x8]
      c6:      	movsd	qword ptr [rdx], xmm0
      ca:      	movsd	qword ptr [rdx + 0x8], xmm1
      cf:      	ret
0000000000000000 <dex_add_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x84 <dex_add_vec2d_independent+0x84>
       5:      	cmp	r8, 0x1
       9:      	jne	0xf <dex_add_vec2d_independent+0xf>
       b:      	xor	eax, eax
       d:      	jmp	0x5d <dex_add_vec2d_independent+0x5d>
       f:      	mov	r9, r8
      12:      	and	r9, -0x2
      16:      	mov	r10d, 0x10
      1c:      	xor	eax, eax
      1e:      	nop
      20:      	movupd	xmm0, xmmword ptr [rcx + 2*r10 - 0x20]
      27:      	movupd	xmm1, xmmword ptr [rcx + 2*r10 - 0x10]
      2e:      	addpd	xmm1, xmm0
      32:      	movupd	xmmword ptr [rdx + r10 - 0x10], xmm1
      39:      	movupd	xmm0, xmmword ptr [rcx + 2*r10]
      3f:      	movupd	xmm1, xmmword ptr [rcx + 2*r10 + 0x10]
      46:      	addpd	xmm1, xmm0
      4a:      	movupd	xmmword ptr [rdx + r10], xmm1
      50:      	add	rax, 0x2
      54:      	add	r10, 0x20
      58:      	cmp	r9, rax
      5b:      	jne	0x20 <dex_add_vec2d_independent+0x20>
      5d:      	test	r8b, 0x1
      61:      	je	0x84 <dex_add_vec2d_independent+0x84>
      63:      	mov	r8, rax
      66:      	shl	r8, 0x5
      6a:      	shl	rax, 0x4
      6e:      	movupd	xmm0, xmmword ptr [rcx + r8]
      74:      	movupd	xmm1, xmmword ptr [rcx + r8 + 0x10]
      7b:      	addpd	xmm1, xmm0
      7f:      	movupd	xmmword ptr [rdx + rax], xmm1
      84:      	ret
0000000000000000 <dex_add_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0xb4 <dex_add_vec2f4_independent+0xb4>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_add_vec2f4_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x83 <dex_add_vec2f4_independent+0x83>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x30
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	movaps	xmm0, xmmword ptr [rcx + 2*r10 - 0x60]
      36:      	addps	xmm0, xmmword ptr [rcx + 2*r10 - 0x40]
      3c:      	movaps	xmm1, xmmword ptr [rcx + 2*r10 - 0x50]
      42:      	addps	xmm1, xmmword ptr [rcx + 2*r10 - 0x30]
      48:      	movaps	xmmword ptr [rdx + r10 - 0x30], xmm0
      4e:      	movaps	xmmword ptr [rdx + r10 - 0x20], xmm1
      54:      	movaps	xmm0, xmmword ptr [rcx + 2*r10 - 0x20]
      5a:      	addps	xmm0, xmmword ptr [rcx + 2*r10]
      5f:      	movaps	xmm1, xmmword ptr [rcx + 2*r10 - 0x10]
      65:      	addps	xmm1, xmmword ptr [rcx + 2*r10 + 0x10]
      6b:      	movaps	xmmword ptr [rdx + r10 - 0x10], xmm0
      71:      	movaps	xmmword ptr [rdx + r10], xmm1
      76:      	add	rax, 0x2
      7a:      	add	r10, 0x40
      7e:      	cmp	r9, rax
      81:      	jne	0x30 <dex_add_vec2f4_independent+0x30>
      83:      	test	r8b, 0x1
      87:      	je	0xb4 <dex_add_vec2f4_independent+0xb4>
      89:      	mov	r8, rax
      8c:      	shl	r8, 0x6
      90:      	movaps	xmm0, xmmword ptr [rcx + r8]
      95:      	movaps	xmm1, xmmword ptr [rcx + r8 + 0x10]
      9b:      	addps	xmm0, xmmword ptr [rcx + r8 + 0x20]
      a1:      	addps	xmm1, xmmword ptr [rcx + r8 + 0x30]
      a7:      	shl	rax, 0x5
      ab:      	movaps	xmmword ptr [rdx + rax], xmm0
      af:      	movaps	xmmword ptr [rdx + rax + 0x10], xmm1
      b4:      	ret
0000000000000000 <dex_add_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x53 <dex_add_vec2f8_independent+0x53>
       5:      	mov	eax, 0x30
       a:      	nop	word ptr [rax + rax]
      10:      	movaps	xmm0, xmmword ptr [rcx + 2*rax - 0x60]
      15:      	movaps	xmm1, xmmword ptr [rcx + 2*rax - 0x50]
      1a:      	movaps	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
      1f:      	movaps	xmm3, xmmword ptr [rcx + 2*rax - 0x30]
      24:      	addps	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      29:      	addps	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      2e:      	addps	xmm3, xmmword ptr [rcx + 2*rax + 0x10]
      33:      	addps	xmm2, xmmword ptr [rcx + 2*rax]
      37:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm0
      3c:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm1
      41:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm2
      46:      	movaps	xmmword ptr [rdx + rax], xmm3
      4a:      	add	rax, 0x40
      4e:      	dec	r8
      51:      	jne	0x10 <dex_add_vec2f8_independent+0x10>
      53:      	ret
0000000000000000 <dex_add_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x2b <dex_add_vec2f_dependent+0x2b>
       5:      	cmp	r8, 0x1
       9:      	jne	0x3b <dex_add_vec2f_dependent+0x3b>
       b:      	movss	xmm1, dword ptr [rip]   # 0x13 <dex_add_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3b800000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x4
      1c:      	test	r8b, 0x1
      20:      	jne	0xa5 <dex_add_vec2f_dependent+0xa5>
      26:      	jmp	0xb7 <dex_add_vec2f_dependent+0xb7>
      2b:      	xorps	xmm0, xmm0
      2e:      	xorps	xmm1, xmm1
      31:      	movss	dword ptr [rdx], xmm0
      35:      	movss	dword ptr [rdx + 0x4], xmm1
      3a:      	ret
      3b:      	mov	r9, r8
      3e:      	and	r9, -0x2
      42:      	lea	r10, [rcx + 0x18]
      46:      	movss	xmm0, dword ptr [rip]   # 0x4e <dex_add_vec2f_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3e800000
      4e:      	xor	eax, eax
      50:      	movss	xmm1, dword ptr [rip]   # 0x58 <dex_add_vec2f_dependent+0x58>
		0000000000000054:  IMAGE_REL_AMD64_REL32	__real@3c800000
      58:      	nop	dword ptr [rax + rax]
      60:      	mulss	xmm0, xmm1
      64:      	addss	xmm0, dword ptr [r10 - 0x10]
      6a:      	addss	xmm0, dword ptr [r10 - 0x18]
      70:      	mulss	xmm0, xmm1
      74:      	addss	xmm0, dword ptr [r10]
      79:      	addss	xmm0, dword ptr [r10 - 0x8]
      7f:      	add	rax, 0x2
      83:      	add	r10, 0x20
      87:      	cmp	r9, rax
      8a:      	jne	0x60 <dex_add_vec2f_dependent+0x60>
      8c:      	movss	xmm1, dword ptr [rip]   # 0x94 <dex_add_vec2f_dependent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3c800000
      94:      	mulss	xmm1, xmm0
      98:      	mov	r9, r8
      9b:      	shl	r9, 0x4
      9f:      	test	r8b, 0x1
      a3:      	je	0xb7 <dex_add_vec2f_dependent+0xb7>
      a5:      	shl	rax, 0x4
      a9:      	addss	xmm1, dword ptr [rcx + rax + 0x8]
      af:      	addss	xmm1, dword ptr [rcx + rax]
      b4:      	movaps	xmm0, xmm1
      b7:      	movss	xmm1, dword ptr [rcx + r9 - 0xc]
      be:      	addss	xmm1, dword ptr [rcx + r9 - 0x4]
      c5:      	movss	dword ptr [rdx], xmm0
      c9:      	movss	dword ptr [rdx + 0x4], xmm1
      ce:      	ret
0000000000000000 <dex_add_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0xf4 <dex_add_vec2f_independent+0xf4>
       9:      	cmp	r8, 0x6
       d:      	jb	0x33 <dex_add_vec2f_independent+0x33>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	mov	r9, r8
      16:      	shl	r9, 0x4
      1a:      	add	r9, rcx
      1d:      	cmp	rdx, r9
      20:      	setb	r9b
      24:      	cmp	rcx, rax
      27:      	setb	al
      2a:      	test	r9b, al
      2d:      	je	0xb1 <dex_add_vec2f_independent+0xb1>
      33:      	xor	eax, eax
      35:      	mov	r9, rax
      38:      	or	r9, 0x1
      3c:      	test	r8b, 0x1
      40:      	je	0x60 <dex_add_vec2f_independent+0x60>
      42:      	mov	r10, rax
      45:      	shl	r10, 0x4
      49:      	movsd	xmm0, qword ptr [rcx + r10]
      4f:      	movsd	xmm1, qword ptr [rcx + r10 + 0x8]
      56:      	addps	xmm1, xmm0
      59:      	movlps	qword ptr [rdx + 8*rax], xmm1
      5d:      	mov	rax, r9
      60:      	cmp	r8, r9
      63:      	je	0xf4 <dex_add_vec2f_independent+0xf4>
      69:      	mov	r9, rax
      6c:      	shl	r9, 0x4
      70:      	add	rcx, r9
      73:      	add	rcx, 0x18
      77:      	nop	word ptr [rax + rax]
      80:      	movsd	xmm0, qword ptr [rcx - 0x18]
      85:      	movsd	xmm1, qword ptr [rcx - 0x10]
      8a:      	addps	xmm1, xmm0
      8d:      	movlps	qword ptr [rdx + 8*rax], xmm1
      91:      	movsd	xmm0, qword ptr [rcx - 0x8]
      96:      	movsd	xmm1, qword ptr [rcx]
      9a:      	addps	xmm1, xmm0
      9d:      	movlps	qword ptr [rdx + 8*rax + 0x8], xmm1
      a2:      	add	rax, 0x2
      a6:      	add	rcx, 0x20
      aa:      	cmp	r8, rax
      ad:      	jne	0x80 <dex_add_vec2f_independent+0x80>
      af:      	jmp	0xf4 <dex_add_vec2f_independent+0xf4>
      b1:      	mov	rax, r8
      b4:      	and	rax, -0x2
      b8:      	lea	r9, [rcx + 0x1c]
      bc:      	xor	r10d, r10d
      bf:      	nop
      c0:      	movsd	xmm0, qword ptr [r9 - 0x1c]
      c6:      	movhps	xmm0, qword ptr [r9 - 0xc] # xmm0 = xmm0[0,1],mem[0,1]
      cb:      	movsd	xmm1, qword ptr [r9 - 0x14]
      d1:      	movhps	xmm1, qword ptr [r9 - 0x4] # xmm1 = xmm1[0,1],mem[0,1]
      d6:      	addps	xmm1, xmm0
      d9:      	movups	xmmword ptr [rdx + 8*r10], xmm1
      de:      	add	r10, 0x2
      e2:      	add	r9, 0x20
      e6:      	cmp	rax, r10
      e9:      	jne	0xc0 <dex_add_vec2f_independent+0xc0>
      eb:      	cmp	r8, rax
      ee:      	jne	0x35 <dex_add_vec2f_independent+0x35>
      f4:      	ret
0000000000000000 <dex_div_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0xc6 <dex_div_vec2d2_independent+0xc6>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_div_vec2d2_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x8f <dex_div_vec2d2_independent+0x8f>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x30
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	movapd	xmm0, xmmword ptr [rcx + 2*r10 - 0x40]
      37:      	divpd	xmm0, xmmword ptr [rcx + 2*r10 - 0x60]
      3e:      	movapd	xmm1, xmmword ptr [rcx + 2*r10 - 0x30]
      45:      	divpd	xmm1, xmmword ptr [rcx + 2*r10 - 0x50]
      4c:      	movapd	xmmword ptr [rdx + r10 - 0x30], xmm0
      53:      	movapd	xmmword ptr [rdx + r10 - 0x20], xmm1
      5a:      	movapd	xmm0, xmmword ptr [rcx + 2*r10]
      60:      	divpd	xmm0, xmmword ptr [rcx + 2*r10 - 0x20]
      67:      	movapd	xmm1, xmmword ptr [rcx + 2*r10 + 0x10]
      6e:      	divpd	xmm1, xmmword ptr [rcx + 2*r10 - 0x10]
      75:      	movapd	xmmword ptr [rdx + r10 - 0x10], xmm0
      7c:      	movapd	xmmword ptr [rdx + r10], xmm1
      82:      	add	rax, 0x2
      86:      	add	r10, 0x40
      8a:      	cmp	r9, rax
      8d:      	jne	0x30 <dex_div_vec2d2_independent+0x30>
      8f:      	test	r8b, 0x1
      93:      	je	0xc6 <dex_div_vec2d2_independent+0xc6>
      95:      	mov	r8, rax
      98:      	shl	r8, 0x6
      9c:      	movapd	xmm0, xmmword ptr [rcx + r8 + 0x20]
      a3:      	movapd	xmm1, xmmword ptr [rcx + r8 + 0x30]
      aa:      	divpd	xmm0, xmmword ptr [rcx + r8]
      b0:      	divpd	xmm1, xmmword ptr [rcx + r8 + 0x10]
      b7:      	shl	rax, 0x5
      bb:      	movapd	xmmword ptr [rdx + rax], xmm0
      c0:      	movapd	xmmword ptr [rdx + rax + 0x10], xmm1
      c6:      	ret
0000000000000000 <dex_div_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x5f <dex_div_vec2d4_independent+0x5f>
       5:      	mov	eax, 0x30
       a:      	nop	word ptr [rax + rax]
      10:      	movapd	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      16:      	movapd	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      1c:      	movapd	xmm2, xmmword ptr [rcx + 2*rax]
      21:      	movapd	xmm3, xmmword ptr [rcx + 2*rax + 0x10]
      27:      	divpd	xmm1, xmmword ptr [rcx + 2*rax - 0x50]
      2d:      	divpd	xmm0, xmmword ptr [rcx + 2*rax - 0x60]
      33:      	divpd	xmm3, xmmword ptr [rcx + 2*rax - 0x30]
      39:      	divpd	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
      3f:      	movapd	xmmword ptr [rdx + rax - 0x30], xmm0
      45:      	movapd	xmmword ptr [rdx + rax - 0x20], xmm1
      4b:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm2
      51:      	movapd	xmmword ptr [rdx + rax], xmm3
      56:      	add	rax, 0x40
      5a:      	dec	r8
      5d:      	jne	0x10 <dex_div_vec2d4_independent+0x10>
      5f:      	ret
0000000000000000 <dex_div_vec2d8_independent>:
       0:      	sub	rsp, 0x28
       4:      	movapd	xmmword ptr [rsp + 0x10], xmm7
       a:      	movapd	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0xcd <dex_div_vec2d8_independent+0xcd>
      18:      	mov	eax, 0x70
      1d:      	nop	dword ptr [rax]
      20:      	movapd	xmm0, xmmword ptr [rcx + 2*rax - 0x60]
      26:      	movapd	xmm1, xmmword ptr [rcx + 2*rax - 0x50]
      2c:      	movapd	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
      32:      	movapd	xmm3, xmmword ptr [rcx + 2*rax - 0x30]
      38:      	movapd	xmm4, xmmword ptr [rcx + 2*rax - 0x20]
      3e:      	movapd	xmm5, xmmword ptr [rcx + 2*rax - 0x10]
      44:      	movapd	xmm6, xmmword ptr [rcx + 2*rax]
      49:      	movapd	xmm7, xmmword ptr [rcx + 2*rax + 0x10]
      4f:      	divpd	xmm3, xmmword ptr [rcx + 2*rax - 0xb0]
      58:      	divpd	xmm2, xmmword ptr [rcx + 2*rax - 0xc0]
      61:      	divpd	xmm1, xmmword ptr [rcx + 2*rax - 0xd0]
      6a:      	divpd	xmm0, xmmword ptr [rcx + 2*rax - 0xe0]
      73:      	divpd	xmm7, xmmword ptr [rcx + 2*rax - 0x70]
      79:      	divpd	xmm6, xmmword ptr [rcx + 2*rax - 0x80]
      7f:      	divpd	xmm5, xmmword ptr [rcx + 2*rax - 0x90]
      88:      	divpd	xmm4, xmmword ptr [rcx + 2*rax - 0xa0]
      91:      	movapd	xmmword ptr [rdx + rax - 0x70], xmm0
      97:      	movapd	xmmword ptr [rdx + rax - 0x60], xmm1
      9d:      	movapd	xmmword ptr [rdx + rax - 0x50], xmm2
      a3:      	movapd	xmmword ptr [rdx + rax - 0x40], xmm3
      a9:      	movapd	xmmword ptr [rdx + rax - 0x30], xmm4
      af:      	movapd	xmmword ptr [rdx + rax - 0x20], xmm5
      b5:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm6
      bb:      	movapd	xmmword ptr [rdx + rax], xmm7
      c0:      	sub	rax, -0x80
      c4:      	dec	r8
      c7:      	jne	0x20 <dex_div_vec2d8_independent+0x20>
      cd:      	movaps	xmm6, xmmword ptr [rsp]
      d1:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      d6:      	add	rsp, 0x28
      da:      	ret
0000000000000000 <dex_div_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x2b <dex_div_vec2d_dependent+0x2b>
       5:      	cmp	r8, 0x1
       9:      	jne	0x3b <dex_div_vec2d_dependent+0x3b>
       b:      	movsd	xmm1, qword ptr [rip]   # 0x13 <dex_div_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x5
      1c:      	test	r8b, 0x1
      20:      	jne	0xa5 <dex_div_vec2d_dependent+0xa5>
      26:      	jmp	0xb8 <dex_div_vec2d_dependent+0xb8>
      2b:      	xorps	xmm1, xmm1
      2e:      	xorps	xmm0, xmm0
      31:      	movsd	qword ptr [rdx], xmm0
      35:      	movsd	qword ptr [rdx + 0x8], xmm1
      3a:      	ret
      3b:      	mov	r9, r8
      3e:      	and	r9, -0x2
      42:      	lea	r10, [rcx + 0x30]
      46:      	movsd	xmm0, qword ptr [rip]   # 0x4e <dex_div_vec2d_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      4e:      	xor	eax, eax
      50:      	movsd	xmm1, qword ptr [rip]   # 0x58 <dex_div_vec2d_dependent+0x58>
		0000000000000054:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      58:      	nop	dword ptr [rax + rax]
      60:      	mulsd	xmm0, xmm1
      64:      	addsd	xmm0, qword ptr [r10 - 0x20]
      6a:      	divsd	xmm0, qword ptr [r10 - 0x30]
      70:      	mulsd	xmm0, xmm1
      74:      	addsd	xmm0, qword ptr [r10]
      79:      	divsd	xmm0, qword ptr [r10 - 0x10]
      7f:      	add	rax, 0x2
      83:      	add	r10, 0x40
      87:      	cmp	r9, rax
      8a:      	jne	0x60 <dex_div_vec2d_dependent+0x60>
      8c:      	movsd	xmm1, qword ptr [rip]   # 0x94 <dex_div_vec2d_dependent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      94:      	mulsd	xmm1, xmm0
      98:      	mov	r9, r8
      9b:      	shl	r9, 0x5
      9f:      	test	r8b, 0x1
      a3:      	je	0xb8 <dex_div_vec2d_dependent+0xb8>
      a5:      	shl	rax, 0x5
      a9:      	addsd	xmm1, qword ptr [rcx + rax + 0x10]
      af:      	divsd	xmm1, qword ptr [rcx + rax]
      b4:      	movapd	xmm0, xmm1
      b8:      	movsd	xmm1, qword ptr [rcx + r9 - 0x8]
      bf:      	divsd	xmm1, qword ptr [rcx + r9 - 0x18]
      c6:      	movsd	qword ptr [rdx], xmm0
      ca:      	movsd	qword ptr [rdx + 0x8], xmm1
      cf:      	ret
0000000000000000 <dex_div_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x149 <dex_div_vec2d_independent+0x149>
       9:      	cmp	r8, 0x1
       d:      	je	0x39 <dex_div_vec2d_independent+0x39>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x4
      16:      	add	rax, rdx
      19:      	mov	r9, r8
      1c:      	shl	r9, 0x5
      20:      	add	r9, rcx
      23:      	cmp	rdx, r9
      26:      	setb	r9b
      2a:      	cmp	rcx, rax
      2d:      	setb	al
      30:      	test	r9b, al
      33:      	je	0xc9 <dex_div_vec2d_independent+0xc9>
      39:      	xor	eax, eax
      3b:      	mov	r9, rax
      3e:      	or	r9, 0x1
      42:      	test	r8b, 0x1
      46:      	je	0x6c <dex_div_vec2d_independent+0x6c>
      48:      	mov	r10, rax
      4b:      	shl	r10, 0x5
      4f:      	shl	rax, 0x4
      53:      	movupd	xmm0, xmmword ptr [rcx + r10]
      59:      	movupd	xmm1, xmmword ptr [rcx + r10 + 0x10]
      60:      	divpd	xmm1, xmm0
      64:      	movupd	xmmword ptr [rdx + rax], xmm1
      69:      	mov	rax, r9
      6c:      	cmp	r8, r9
      6f:      	je	0x149 <dex_div_vec2d_independent+0x149>
      75:      	sub	r8, rax
      78:      	mov	r9, rax
      7b:      	shl	r9, 0x5
      7f:      	add	rcx, r9
      82:      	shl	rax, 0x4
      86:      	add	rdx, rax
      89:      	mov	eax, 0x10
      8e:      	nop
      90:      	movupd	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      96:      	movupd	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      9c:      	divpd	xmm1, xmm0
      a0:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm1
      a6:      	movupd	xmm0, xmmword ptr [rcx + 2*rax]
      ab:      	movupd	xmm1, xmmword ptr [rcx + 2*rax + 0x10]
      b1:      	divpd	xmm1, xmm0
      b5:      	movupd	xmmword ptr [rdx + rax], xmm1
      ba:      	add	rax, 0x20
      be:      	add	r8, -0x2
      c2:      	jne	0x90 <dex_div_vec2d_independent+0x90>
      c4:      	jmp	0x149 <dex_div_vec2d_independent+0x149>
      c9:      	mov	rax, r8
      cc:      	and	rax, -0x2
      d0:      	xor	r9d, r9d
      d3:      	mov	r10, rax
      d6:      	nop	word ptr cs:[rax + rax]
      e0:      	movsd	xmm0, qword ptr [rcx + 2*r9]
      e6:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x8]
      ed:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x10]
      f4:      	movhpd	xmm0, qword ptr [rcx + 2*r9 + 0x20] # xmm0 = xmm0[0],mem[0]
      fb:      	movhpd	xmm1, qword ptr [rcx + 2*r9 + 0x28] # xmm1 = xmm1[0],mem[0]
     102:      	movhpd	xmm2, qword ptr [rcx + 2*r9 + 0x30] # xmm2 = xmm2[0],mem[0]
     109:      	movsd	xmm3, qword ptr [rcx + 2*r9 + 0x18]
     110:      	divpd	xmm2, xmm0
     114:      	movhpd	xmm3, qword ptr [rcx + 2*r9 + 0x38] # xmm3 = xmm3[0],mem[0]
     11b:      	divpd	xmm3, xmm1
     11f:      	movapd	xmm0, xmm2
     123:      	unpcklpd	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0]
     127:      	movhlps	xmm3, xmm2              # xmm3 = xmm2[1],xmm3[1]
     12a:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm3
     130:      	movupd	xmmword ptr [rdx + r9], xmm0
     136:      	add	r9, 0x20
     13a:      	add	r10, -0x2
     13e:      	jne	0xe0 <dex_div_vec2d_independent+0xe0>
     140:      	cmp	r8, rax
     143:      	jne	0x3b <dex_div_vec2d_independent+0x3b>
     149:      	ret
0000000000000000 <dex_div_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0xb4 <dex_div_vec2f4_independent+0xb4>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_div_vec2f4_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x83 <dex_div_vec2f4_independent+0x83>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x30
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	movaps	xmm0, xmmword ptr [rcx + 2*r10 - 0x40]
      36:      	divps	xmm0, xmmword ptr [rcx + 2*r10 - 0x60]
      3c:      	movaps	xmm1, xmmword ptr [rcx + 2*r10 - 0x30]
      42:      	divps	xmm1, xmmword ptr [rcx + 2*r10 - 0x50]
      48:      	movaps	xmmword ptr [rdx + r10 - 0x30], xmm0
      4e:      	movaps	xmmword ptr [rdx + r10 - 0x20], xmm1
      54:      	movaps	xmm0, xmmword ptr [rcx + 2*r10]
      59:      	divps	xmm0, xmmword ptr [rcx + 2*r10 - 0x20]
      5f:      	movaps	xmm1, xmmword ptr [rcx + 2*r10 + 0x10]
      65:      	divps	xmm1, xmmword ptr [rcx + 2*r10 - 0x10]
      6b:      	movaps	xmmword ptr [rdx + r10 - 0x10], xmm0
      71:      	movaps	xmmword ptr [rdx + r10], xmm1
      76:      	add	rax, 0x2
      7a:      	add	r10, 0x40
      7e:      	cmp	r9, rax
      81:      	jne	0x30 <dex_div_vec2f4_independent+0x30>
      83:      	test	r8b, 0x1
      87:      	je	0xb4 <dex_div_vec2f4_independent+0xb4>
      89:      	mov	r8, rax
      8c:      	shl	r8, 0x6
      90:      	movaps	xmm0, xmmword ptr [rcx + r8 + 0x20]
      96:      	movaps	xmm1, xmmword ptr [rcx + r8 + 0x30]
      9c:      	divps	xmm0, xmmword ptr [rcx + r8]
      a1:      	divps	xmm1, xmmword ptr [rcx + r8 + 0x10]
      a7:      	shl	rax, 0x5
      ab:      	movaps	xmmword ptr [rdx + rax], xmm0
      af:      	movaps	xmmword ptr [rdx + rax + 0x10], xmm1
      b4:      	ret
0000000000000000 <dex_div_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x53 <dex_div_vec2f8_independent+0x53>
       5:      	mov	eax, 0x30
       a:      	nop	word ptr [rax + rax]
      10:      	movaps	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      15:      	movaps	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      1a:      	movaps	xmm2, xmmword ptr [rcx + 2*rax]
      1e:      	movaps	xmm3, xmmword ptr [rcx + 2*rax + 0x10]
      23:      	divps	xmm1, xmmword ptr [rcx + 2*rax - 0x50]
      28:      	divps	xmm0, xmmword ptr [rcx + 2*rax - 0x60]
      2d:      	divps	xmm3, xmmword ptr [rcx + 2*rax - 0x30]
      32:      	divps	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
      37:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm0
      3c:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm1
      41:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm2
      46:      	movaps	xmmword ptr [rdx + rax], xmm3
      4a:      	add	rax, 0x40
      4e:      	dec	r8
      51:      	jne	0x10 <dex_div_vec2f8_independent+0x10>
      53:      	ret
0000000000000000 <dex_div_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x2b <dex_div_vec2f_dependent+0x2b>
       5:      	cmp	r8, 0x1
       9:      	jne	0x3b <dex_div_vec2f_dependent+0x3b>
       b:      	movss	xmm1, dword ptr [rip]   # 0x13 <dex_div_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3b800000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x4
      1c:      	test	r8b, 0x1
      20:      	jne	0xa5 <dex_div_vec2f_dependent+0xa5>
      26:      	jmp	0xb7 <dex_div_vec2f_dependent+0xb7>
      2b:      	xorps	xmm0, xmm0
      2e:      	xorps	xmm1, xmm1
      31:      	movss	dword ptr [rdx], xmm0
      35:      	movss	dword ptr [rdx + 0x4], xmm1
      3a:      	ret
      3b:      	mov	r9, r8
      3e:      	and	r9, -0x2
      42:      	lea	r10, [rcx + 0x18]
      46:      	movss	xmm0, dword ptr [rip]   # 0x4e <dex_div_vec2f_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3e800000
      4e:      	xor	eax, eax
      50:      	movss	xmm1, dword ptr [rip]   # 0x58 <dex_div_vec2f_dependent+0x58>
		0000000000000054:  IMAGE_REL_AMD64_REL32	__real@3c800000
      58:      	nop	dword ptr [rax + rax]
      60:      	mulss	xmm0, xmm1
      64:      	addss	xmm0, dword ptr [r10 - 0x10]
      6a:      	divss	xmm0, dword ptr [r10 - 0x18]
      70:      	mulss	xmm0, xmm1
      74:      	addss	xmm0, dword ptr [r10]
      79:      	divss	xmm0, dword ptr [r10 - 0x8]
      7f:      	add	rax, 0x2
      83:      	add	r10, 0x20
      87:      	cmp	r9, rax
      8a:      	jne	0x60 <dex_div_vec2f_dependent+0x60>
      8c:      	movss	xmm1, dword ptr [rip]   # 0x94 <dex_div_vec2f_dependent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3c800000
      94:      	mulss	xmm1, xmm0
      98:      	mov	r9, r8
      9b:      	shl	r9, 0x4
      9f:      	test	r8b, 0x1
      a3:      	je	0xb7 <dex_div_vec2f_dependent+0xb7>
      a5:      	shl	rax, 0x4
      a9:      	addss	xmm1, dword ptr [rcx + rax + 0x8]
      af:      	divss	xmm1, dword ptr [rcx + rax]
      b4:      	movaps	xmm0, xmm1
      b7:      	movss	xmm1, dword ptr [rcx + r9 - 0x4]
      be:      	divss	xmm1, dword ptr [rcx + r9 - 0xc]
      c5:      	movss	dword ptr [rdx], xmm0
      c9:      	movss	dword ptr [rdx + 0x4], xmm1
      ce:      	ret
0000000000000000 <dex_div_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x187 <dex_div_vec2f_independent+0x187>
       9:      	cmp	r8, 0x4
       d:      	jb	0x33 <dex_div_vec2f_independent+0x33>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	mov	r9, r8
      16:      	shl	r9, 0x4
      1a:      	add	r9, rcx
      1d:      	cmp	rdx, r9
      20:      	setb	r9b
      24:      	cmp	rcx, rax
      27:      	setb	al
      2a:      	test	r9b, al
      2d:      	je	0xb4 <dex_div_vec2f_independent+0xb4>
      33:      	xor	eax, eax
      35:      	mov	r9, rax
      38:      	or	r9, 0x1
      3c:      	test	r8b, 0x1
      40:      	je	0x60 <dex_div_vec2f_independent+0x60>
      42:      	mov	r10, rax
      45:      	shl	r10, 0x4
      49:      	movsd	xmm0, qword ptr [rcx + r10]
      4f:      	movsd	xmm1, qword ptr [rcx + r10 + 0x8]
      56:      	divps	xmm1, xmm0
      59:      	movlps	qword ptr [rdx + 8*rax], xmm1
      5d:      	mov	rax, r9
      60:      	cmp	r8, r9
      63:      	je	0x187 <dex_div_vec2f_independent+0x187>
      69:      	mov	r9, rax
      6c:      	shl	r9, 0x4
      70:      	add	rcx, r9
      73:      	add	rcx, 0x18
      77:      	nop	word ptr [rax + rax]
      80:      	movsd	xmm0, qword ptr [rcx - 0x18]
      85:      	movsd	xmm1, qword ptr [rcx - 0x10]
      8a:      	divps	xmm1, xmm0
      8d:      	movlps	qword ptr [rdx + 8*rax], xmm1
      91:      	movsd	xmm0, qword ptr [rcx - 0x8]
      96:      	movsd	xmm1, qword ptr [rcx]
      9a:      	divps	xmm1, xmm0
      9d:      	movlps	qword ptr [rdx + 8*rax + 0x8], xmm1
      a2:      	add	rax, 0x2
      a6:      	add	rcx, 0x20
      aa:      	cmp	r8, rax
      ad:      	jne	0x80 <dex_div_vec2f_independent+0x80>
      af:      	jmp	0x187 <dex_div_vec2f_independent+0x187>
      b4:      	mov	rax, r8
      b7:      	and	rax, -0x4
      bb:      	lea	r9, [rcx + 0x3c]
      bf:      	xor	r10d, r10d
      c2:      	nop	word ptr cs:[rax + rax]
      d0:      	movss	xmm0, dword ptr [r9 - 0xc]
      d6:      	movss	xmm1, dword ptr [r9 - 0x1c]
      dc:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
      df:      	movss	xmm0, dword ptr [r9 - 0x2c]
      e5:      	movss	xmm3, dword ptr [r9 - 0x3c]
      eb:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
      ee:      	movlhps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0]
      f1:      	movss	xmm2, dword ptr [r9 - 0x38]
      f7:      	movss	xmm0, dword ptr [r9 - 0x34]
      fd:      	movss	xmm1, dword ptr [r9 - 0x30]
     103:      	movss	xmm4, dword ptr [r9 - 0x8]
     109:      	movss	xmm5, dword ptr [r9 - 0x18]
     10f:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     112:      	movss	xmm4, dword ptr [r9 - 0x28]
     118:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     11b:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     11e:      	movss	xmm4, dword ptr [r9 - 0x4]
     124:      	movss	xmm5, dword ptr [r9 - 0x14]
     12a:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     12d:      	movss	xmm4, dword ptr [r9 - 0x24]
     133:      	unpcklps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0],xmm0[1],xmm4[1]
     136:      	movlhps	xmm0, xmm5              # xmm0 = xmm0[0],xmm5[0]
     139:      	divps	xmm0, xmm3
     13c:      	movss	xmm3, dword ptr [r9]
     141:      	movss	xmm4, dword ptr [r9 - 0x10]
     147:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     14a:      	movss	xmm3, dword ptr [r9 - 0x20]
     150:      	unpcklps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0],xmm1[1],xmm3[1]
     153:      	movlhps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0]
     156:      	divps	xmm1, xmm2
     159:      	movaps	xmm2, xmm0
     15c:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     15f:      	unpckhps	xmm0, xmm1              # xmm0 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     162:      	movups	xmmword ptr [rdx + 8*r10 + 0x10], xmm0
     168:      	movups	xmmword ptr [rdx + 8*r10], xmm2
     16d:      	add	r10, 0x4
     171:      	add	r9, 0x40
     175:      	cmp	rax, r10
     178:      	jne	0xd0 <dex_div_vec2f_independent+0xd0>
     17e:      	cmp	r8, rax
     181:      	jne	0x35 <dex_div_vec2f_independent+0x35>
     187:      	ret
0000000000000000 <dex_dot_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0xbe <dex_dot_vec2d2_independent+0xbe>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_dot_vec2d2_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x89 <dex_dot_vec2d2_independent+0x89>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x10
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	movapd	xmm0, xmmword ptr [rcx + 4*r10 - 0x30]
      37:      	mulpd	xmm0, xmmword ptr [rcx + 4*r10 - 0x10]
      3e:      	movapd	xmm1, xmmword ptr [rcx + 4*r10 - 0x40]
      45:      	mulpd	xmm1, xmmword ptr [rcx + 4*r10 - 0x20]
      4c:      	addpd	xmm1, xmm0
      50:      	movapd	xmmword ptr [rdx + r10 - 0x10], xmm1
      57:      	movapd	xmm0, xmmword ptr [rcx + 4*r10 + 0x10]
      5e:      	mulpd	xmm0, xmmword ptr [rcx + 4*r10 + 0x30]
      65:      	movapd	xmm1, xmmword ptr [rcx + 4*r10]
      6b:      	mulpd	xmm1, xmmword ptr [rcx + 4*r10 + 0x20]
      72:      	addpd	xmm1, xmm0
      76:      	movapd	xmmword ptr [rdx + r10], xmm1
      7c:      	add	rax, 0x2
      80:      	add	r10, 0x20
      84:      	cmp	r9, rax
      87:      	jne	0x30 <dex_dot_vec2d2_independent+0x30>
      89:      	test	r8b, 0x1
      8d:      	je	0xbe <dex_dot_vec2d2_independent+0xbe>
      8f:      	mov	r8, rax
      92:      	shl	r8, 0x6
      96:      	movapd	xmm0, xmmword ptr [rcx + r8]
      9c:      	movapd	xmm1, xmmword ptr [rcx + r8 + 0x10]
      a3:      	mulpd	xmm1, xmmword ptr [rcx + r8 + 0x30]
      aa:      	mulpd	xmm0, xmmword ptr [rcx + r8 + 0x20]
      b1:      	addpd	xmm0, xmm1
      b5:      	shl	rax, 0x4
      b9:      	movapd	xmmword ptr [rdx + rax], xmm0
      be:      	ret
0000000000000000 <dex_dot_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x5b <dex_dot_vec2d4_independent+0x5b>
       5:      	mov	eax, 0x10
       a:      	nop	word ptr [rax + rax]
      10:      	movapd	xmm0, xmmword ptr [rcx + 4*rax - 0x40]
      16:      	movapd	xmm1, xmmword ptr [rcx + 4*rax - 0x30]
      1c:      	movapd	xmm2, xmmword ptr [rcx + 4*rax - 0x20]
      22:      	movapd	xmm3, xmmword ptr [rcx + 4*rax - 0x10]
      28:      	mulpd	xmm3, xmmword ptr [rcx + 4*rax + 0x30]
      2e:      	mulpd	xmm2, xmmword ptr [rcx + 4*rax + 0x20]
      34:      	mulpd	xmm1, xmmword ptr [rcx + 4*rax + 0x10]
      3a:      	addpd	xmm1, xmm3
      3e:      	mulpd	xmm0, xmmword ptr [rcx + 4*rax]
      43:      	addpd	xmm0, xmm2
      47:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm0
      4d:      	movapd	xmmword ptr [rdx + rax], xmm1
      52:      	add	rax, 0x20
      56:      	dec	r8
      59:      	jne	0x10 <dex_dot_vec2d4_independent+0x10>
      5b:      	ret
0000000000000000 <dex_dot_vec2d8_independent>:
       0:      	sub	rsp, 0x28
       4:      	movapd	xmmword ptr [rsp + 0x10], xmm7
       a:      	movapd	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0xbf <dex_dot_vec2d8_independent+0xbf>
      18:      	mov	eax, 0x30
      1d:      	nop	dword ptr [rax]
      20:      	movapd	xmm3, xmmword ptr [rcx + 4*rax - 0xc0]
      29:      	movapd	xmm2, xmmword ptr [rcx + 4*rax - 0xb0]
      32:      	movapd	xmm1, xmmword ptr [rcx + 4*rax - 0xa0]
      3b:      	movapd	xmm0, xmmword ptr [rcx + 4*rax - 0x90]
      44:      	movapd	xmm4, xmmword ptr [rcx + 4*rax - 0x80]
      4a:      	movapd	xmm5, xmmword ptr [rcx + 4*rax - 0x70]
      50:      	movapd	xmm6, xmmword ptr [rcx + 4*rax - 0x60]
      56:      	movapd	xmm7, xmmword ptr [rcx + 4*rax - 0x50]
      5c:      	mulpd	xmm7, xmmword ptr [rcx + 4*rax + 0x30]
      62:      	mulpd	xmm6, xmmword ptr [rcx + 4*rax + 0x20]
      68:      	mulpd	xmm5, xmmword ptr [rcx + 4*rax + 0x10]
      6e:      	mulpd	xmm4, xmmword ptr [rcx + 4*rax]
      73:      	mulpd	xmm0, xmmword ptr [rcx + 4*rax - 0x10]
      79:      	addpd	xmm0, xmm7
      7d:      	mulpd	xmm1, xmmword ptr [rcx + 4*rax - 0x20]
      83:      	addpd	xmm1, xmm6
      87:      	mulpd	xmm2, xmmword ptr [rcx + 4*rax - 0x30]
      8d:      	mulpd	xmm3, xmmword ptr [rcx + 4*rax - 0x40]
      93:      	addpd	xmm2, xmm5
      97:      	addpd	xmm3, xmm4
      9b:      	movapd	xmmword ptr [rdx + rax - 0x30], xmm3
      a1:      	movapd	xmmword ptr [rdx + rax - 0x20], xmm2
      a7:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm1
      ad:      	movapd	xmmword ptr [rdx + rax], xmm0
      b2:      	add	rax, 0x40
      b6:      	dec	r8
      b9:      	jne	0x20 <dex_dot_vec2d8_independent+0x20>
      bf:      	movaps	xmm6, xmmword ptr [rsp]
      c3:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      c8:      	add	rsp, 0x28
      cc:      	ret
0000000000000000 <dex_dot_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec2d_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x2c <dex_dot_vec2d_dependent+0x2c>
       b:      	movsd	xmm1, qword ptr [rip]   # 0x13 <dex_dot_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xba <dex_dot_vec2d_dependent+0xba>
      1f:      	jmp	0xdf <dex_dot_vec2d_dependent+0xdf>
      24:      	xorps	xmm0, xmm0
      27:      	movsd	qword ptr [rdx], xmm0
      2b:      	ret
      2c:      	mov	r9, r8
      2f:      	and	r9, -0x2
      33:      	lea	r10, [rcx + 0x38]
      37:      	movsd	xmm0, qword ptr [rip]   # 0x3f <dex_dot_vec2d_dependent+0x3f>
		000000000000003b:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      3f:      	xor	eax, eax
      41:      	movsd	xmm1, qword ptr [rip]   # 0x49 <dex_dot_vec2d_dependent+0x49>
		0000000000000045:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      49:      	nop	dword ptr [rax]
      50:      	mulsd	xmm0, xmm1
      54:      	addsd	xmm0, qword ptr [r10 - 0x28]
      5a:      	movhpd	xmm0, qword ptr [r10 - 0x20] # xmm0 = xmm0[0],mem[0]
      60:      	movupd	xmm2, xmmword ptr [r10 - 0x38]
      66:      	mulpd	xmm2, xmm0
      6a:      	movapd	xmm3, xmm2
      6e:      	unpckhpd	xmm3, xmm2              # xmm3 = xmm3[1],xmm2[1]
      72:      	addsd	xmm3, xmm2
      76:      	mulsd	xmm3, xmm1
      7a:      	addsd	xmm3, qword ptr [r10 - 0x8]
      80:      	movhpd	xmm3, qword ptr [r10]   # xmm3 = xmm3[0],mem[0]
      85:      	movupd	xmm0, xmmword ptr [r10 - 0x18]
      8b:      	mulpd	xmm3, xmm0
      8f:      	movapd	xmm0, xmm3
      93:      	unpckhpd	xmm0, xmm3              # xmm0 = xmm0[1],xmm3[1]
      97:      	addsd	xmm0, xmm3
      9b:      	add	rax, 0x2
      9f:      	add	r10, 0x40
      a3:      	cmp	r9, rax
      a6:      	jne	0x50 <dex_dot_vec2d_dependent+0x50>
      a8:      	movsd	xmm1, qword ptr [rip]   # 0xb0 <dex_dot_vec2d_dependent+0xb0>
		00000000000000ac:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      b0:      	mulsd	xmm1, xmm0
      b4:      	test	r8b, 0x1
      b8:      	je	0xdf <dex_dot_vec2d_dependent+0xdf>
      ba:      	shl	rax, 0x5
      be:      	addsd	xmm1, qword ptr [rcx + rax + 0x10]
      c4:      	movupd	xmm0, xmmword ptr [rcx + rax]
      c9:      	movhpd	xmm1, qword ptr [rcx + rax + 0x18] # xmm1 = xmm1[0],mem[0]
      cf:      	mulpd	xmm1, xmm0
      d3:      	movapd	xmm0, xmm1
      d7:      	unpckhpd	xmm0, xmm1              # xmm0 = xmm0[1],xmm1[1]
      db:      	addsd	xmm0, xmm1
      df:      	movsd	qword ptr [rdx], xmm0
      e3:      	ret
0000000000000000 <dex_dot_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x147 <dex_dot_vec2d_independent+0x147>
       9:      	cmp	r8, 0x4
       d:      	jb	0x33 <dex_dot_vec2d_independent+0x33>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	mov	r9, r8
      16:      	shl	r9, 0x5
      1a:      	add	r9, rcx
      1d:      	cmp	rdx, r9
      20:      	setb	r9b
      24:      	cmp	rcx, rax
      27:      	setb	al
      2a:      	test	r9b, al
      2d:      	je	0xdd <dex_dot_vec2d_independent+0xdd>
      33:      	xor	eax, eax
      35:      	mov	r9, rax
      38:      	or	r9, 0x1
      3c:      	test	r8b, 0x1
      40:      	je	0x6e <dex_dot_vec2d_independent+0x6e>
      42:      	mov	r10, rax
      45:      	shl	r10, 0x5
      49:      	movupd	xmm0, xmmword ptr [rcx + r10]
      4f:      	movupd	xmm1, xmmword ptr [rcx + r10 + 0x10]
      56:      	mulpd	xmm1, xmm0
      5a:      	movapd	xmm0, xmm1
      5e:      	unpckhpd	xmm0, xmm1              # xmm0 = xmm0[1],xmm1[1]
      62:      	addsd	xmm0, xmm1
      66:      	movsd	qword ptr [rdx + 8*rax], xmm0
      6b:      	mov	rax, r9
      6e:      	cmp	r8, r9
      71:      	je	0x147 <dex_dot_vec2d_independent+0x147>
      77:      	mov	r9, rax
      7a:      	shl	r9, 0x5
      7e:      	add	rcx, r9
      81:      	add	rcx, 0x30
      85:      	nop	word ptr cs:[rax + rax]
      90:      	movupd	xmm0, xmmword ptr [rcx - 0x30]
      95:      	movupd	xmm1, xmmword ptr [rcx - 0x20]
      9a:      	mulpd	xmm1, xmm0
      9e:      	movapd	xmm0, xmm1
      a2:      	unpckhpd	xmm0, xmm1              # xmm0 = xmm0[1],xmm1[1]
      a6:      	addsd	xmm0, xmm1
      aa:      	movsd	qword ptr [rdx + 8*rax], xmm0
      af:      	movupd	xmm0, xmmword ptr [rcx - 0x10]
      b4:      	movupd	xmm1, xmmword ptr [rcx]
      b8:      	mulpd	xmm1, xmm0
      bc:      	movapd	xmm0, xmm1
      c0:      	unpckhpd	xmm0, xmm1              # xmm0 = xmm0[1],xmm1[1]
      c4:      	addsd	xmm0, xmm1
      c8:      	movsd	qword ptr [rdx + 8*rax + 0x8], xmm0
      ce:      	add	rax, 0x2
      d2:      	add	rcx, 0x40
      d6:      	cmp	r8, rax
      d9:      	jne	0x90 <dex_dot_vec2d_independent+0x90>
      db:      	jmp	0x147 <dex_dot_vec2d_independent+0x147>
      dd:      	mov	rax, r8
      e0:      	and	rax, -0x2
      e4:      	lea	r9, [rcx + 0x38]
      e8:      	xor	r10d, r10d
      eb:      	nop	dword ptr [rax + rax]
      f0:      	movsd	xmm0, qword ptr [r9 - 0x38]
      f6:      	movsd	xmm1, qword ptr [r9 - 0x30]
      fc:      	movsd	xmm2, qword ptr [r9 - 0x28]
     102:      	movhpd	xmm0, qword ptr [r9 - 0x18] # xmm0 = xmm0[0],mem[0]
     108:      	movhpd	xmm1, qword ptr [r9 - 0x10] # xmm1 = xmm1[0],mem[0]
     10e:      	movsd	xmm3, qword ptr [r9 - 0x20]
     114:      	movhpd	xmm2, qword ptr [r9 - 0x8] # xmm2 = xmm2[0],mem[0]
     11a:      	mulpd	xmm2, xmm0
     11e:      	movhpd	xmm3, qword ptr [r9]    # xmm3 = xmm3[0],mem[0]
     123:      	mulpd	xmm3, xmm1
     127:      	addpd	xmm3, xmm2
     12b:      	movupd	xmmword ptr [rdx + 8*r10], xmm3
     131:      	add	r10, 0x2
     135:      	add	r9, 0x40
     139:      	cmp	rax, r10
     13c:      	jne	0xf0 <dex_dot_vec2d_independent+0xf0>
     13e:      	cmp	r8, rax
     141:      	jne	0x35 <dex_dot_vec2d_independent+0x35>
     147:      	ret
0000000000000000 <dex_dot_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0xac <dex_dot_vec2f4_independent+0xac>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_dot_vec2f4_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x7d <dex_dot_vec2f4_independent+0x7d>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x10
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	movaps	xmm0, xmmword ptr [rcx + 4*r10 - 0x30]
      36:      	mulps	xmm0, xmmword ptr [rcx + 4*r10 - 0x10]
      3c:      	movaps	xmm1, xmmword ptr [rcx + 4*r10 - 0x40]
      42:      	mulps	xmm1, xmmword ptr [rcx + 4*r10 - 0x20]
      48:      	addps	xmm1, xmm0
      4b:      	movaps	xmmword ptr [rdx + r10 - 0x10], xmm1
      51:      	movaps	xmm0, xmmword ptr [rcx + 4*r10 + 0x10]
      57:      	mulps	xmm0, xmmword ptr [rcx + 4*r10 + 0x30]
      5d:      	movaps	xmm1, xmmword ptr [rcx + 4*r10]
      62:      	mulps	xmm1, xmmword ptr [rcx + 4*r10 + 0x20]
      68:      	addps	xmm1, xmm0
      6b:      	movaps	xmmword ptr [rdx + r10], xmm1
      70:      	add	rax, 0x2
      74:      	add	r10, 0x20
      78:      	cmp	r9, rax
      7b:      	jne	0x30 <dex_dot_vec2f4_independent+0x30>
      7d:      	test	r8b, 0x1
      81:      	je	0xac <dex_dot_vec2f4_independent+0xac>
      83:      	mov	r8, rax
      86:      	shl	r8, 0x6
      8a:      	movaps	xmm0, xmmword ptr [rcx + r8]
      8f:      	movaps	xmm1, xmmword ptr [rcx + r8 + 0x10]
      95:      	mulps	xmm1, xmmword ptr [rcx + r8 + 0x30]
      9b:      	mulps	xmm0, xmmword ptr [rcx + r8 + 0x20]
      a1:      	addps	xmm0, xmm1
      a4:      	shl	rax, 0x4
      a8:      	movaps	xmmword ptr [rdx + rax], xmm0
      ac:      	ret
0000000000000000 <dex_dot_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x4f <dex_dot_vec2f8_independent+0x4f>
       5:      	mov	eax, 0x10
       a:      	nop	word ptr [rax + rax]
      10:      	movaps	xmm0, xmmword ptr [rcx + 4*rax - 0x40]
      15:      	movaps	xmm1, xmmword ptr [rcx + 4*rax - 0x30]
      1a:      	movaps	xmm2, xmmword ptr [rcx + 4*rax - 0x20]
      1f:      	movaps	xmm3, xmmword ptr [rcx + 4*rax - 0x10]
      24:      	mulps	xmm3, xmmword ptr [rcx + 4*rax + 0x30]
      29:      	mulps	xmm2, xmmword ptr [rcx + 4*rax + 0x20]
      2e:      	mulps	xmm1, xmmword ptr [rcx + 4*rax + 0x10]
      33:      	addps	xmm1, xmm3
      36:      	mulps	xmm0, xmmword ptr [rcx + 4*rax]
      3a:      	addps	xmm0, xmm2
      3d:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm0
      42:      	movaps	xmmword ptr [rdx + rax], xmm1
      46:      	add	rax, 0x20
      4a:      	dec	r8
      4d:      	jne	0x10 <dex_dot_vec2f8_independent+0x10>
      4f:      	ret
0000000000000000 <dex_dot_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec2f_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x2c <dex_dot_vec2f_dependent+0x2c>
       b:      	movss	xmm1, dword ptr [rip]   # 0x13 <dex_dot_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3d000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xbc <dex_dot_vec2f_dependent+0xbc>
      1f:      	jmp	0xe2 <dex_dot_vec2f_dependent+0xe2>
      24:      	xorps	xmm0, xmm0
      27:      	movss	dword ptr [rdx], xmm0
      2b:      	ret
      2c:      	mov	r9, r8
      2f:      	and	r9, -0x2
      33:      	lea	r10, [rcx + 0x1c]
      37:      	movss	xmm0, dword ptr [rip]   # 0x3f <dex_dot_vec2f_dependent+0x3f>
		000000000000003b:  IMAGE_REL_AMD64_REL32	__real@3e800000
      3f:      	xor	eax, eax
      41:      	movss	xmm1, dword ptr [rip]   # 0x49 <dex_dot_vec2f_dependent+0x49>
		0000000000000045:  IMAGE_REL_AMD64_REL32	__real@3e000000
      49:      	nop	dword ptr [rax]
      50:      	mulss	xmm0, xmm1
      54:      	addss	xmm0, dword ptr [r10 - 0x14]
      5a:      	movsd	xmm2, qword ptr [r10 - 0x1c]
      60:      	movss	xmm3, dword ptr [r10 - 0x10]
      66:      	unpcklps	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0],xmm0[1],xmm3[1]
      69:      	mulps	xmm0, xmm2
      6c:      	movaps	xmm2, xmm0
      6f:      	shufps	xmm2, xmm0, 0x55        # xmm2 = xmm2[1,1],xmm0[1,1]
      73:      	addss	xmm2, xmm0
      77:      	mulss	xmm2, xmm1
      7b:      	addss	xmm2, dword ptr [r10 - 0x4]
      81:      	movsd	xmm0, qword ptr [r10 - 0xc]
      87:      	movss	xmm3, dword ptr [r10]
      8c:      	unpcklps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0],xmm2[1],xmm3[1]
      8f:      	mulps	xmm2, xmm0
      92:      	movaps	xmm0, xmm2
      95:      	shufps	xmm0, xmm2, 0x55        # xmm0 = xmm0[1,1],xmm2[1,1]
      99:      	addss	xmm0, xmm2
      9d:      	add	rax, 0x2
      a1:      	add	r10, 0x20
      a5:      	cmp	r9, rax
      a8:      	jne	0x50 <dex_dot_vec2f_dependent+0x50>
      aa:      	movss	xmm1, dword ptr [rip]   # 0xb2 <dex_dot_vec2f_dependent+0xb2>
		00000000000000ae:  IMAGE_REL_AMD64_REL32	__real@3e000000
      b2:      	mulss	xmm1, xmm0
      b6:      	test	r8b, 0x1
      ba:      	je	0xe2 <dex_dot_vec2f_dependent+0xe2>
      bc:      	shl	rax, 0x4
      c0:      	addss	xmm1, dword ptr [rcx + rax + 0x8]
      c6:      	movsd	xmm0, qword ptr [rcx + rax]
      cb:      	movss	xmm2, dword ptr [rcx + rax + 0xc]
      d1:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
      d4:      	mulps	xmm1, xmm0
      d7:      	movaps	xmm0, xmm1
      da:      	shufps	xmm0, xmm1, 0x55        # xmm0 = xmm0[1,1],xmm1[1,1]
      de:      	addss	xmm0, xmm1
      e2:      	movss	dword ptr [rdx], xmm0
      e6:      	ret
0000000000000000 <dex_dot_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x19b <dex_dot_vec2f_independent+0x19b>
       9:      	cmp	r8, 0x4
       d:      	jb	0x33 <dex_dot_vec2f_independent+0x33>
       f:      	lea	rax, [rdx + 4*r8]
      13:      	mov	r9, r8
      16:      	shl	r9, 0x4
      1a:      	add	r9, rcx
      1d:      	cmp	rdx, r9
      20:      	setb	r9b
      24:      	cmp	rcx, rax
      27:      	setb	al
      2a:      	test	r9b, al
      2d:      	je	0xdc <dex_dot_vec2f_independent+0xdc>
      33:      	xor	eax, eax
      35:      	mov	r9, rax
      38:      	or	r9, 0x1
      3c:      	test	r8b, 0x1
      40:      	je	0x6c <dex_dot_vec2f_independent+0x6c>
      42:      	mov	r10, rax
      45:      	shl	r10, 0x4
      49:      	movsd	xmm0, qword ptr [rcx + r10]
      4f:      	movsd	xmm1, qword ptr [rcx + r10 + 0x8]
      56:      	mulps	xmm1, xmm0
      59:      	movaps	xmm0, xmm1
      5c:      	shufps	xmm0, xmm1, 0x55        # xmm0 = xmm0[1,1],xmm1[1,1]
      60:      	addss	xmm0, xmm1
      64:      	movss	dword ptr [rdx + 4*rax], xmm0
      69:      	mov	rax, r9
      6c:      	cmp	r8, r9
      6f:      	je	0x19b <dex_dot_vec2f_independent+0x19b>
      75:      	mov	r9, rax
      78:      	shl	r9, 0x4
      7c:      	add	rcx, r9
      7f:      	add	rcx, 0x18
      83:      	nop	word ptr cs:[rax + rax]
      90:      	movsd	xmm0, qword ptr [rcx - 0x18]
      95:      	movsd	xmm1, qword ptr [rcx - 0x10]
      9a:      	mulps	xmm1, xmm0
      9d:      	movaps	xmm0, xmm1
      a0:      	shufps	xmm0, xmm1, 0x55        # xmm0 = xmm0[1,1],xmm1[1,1]
      a4:      	addss	xmm0, xmm1
      a8:      	movss	dword ptr [rdx + 4*rax], xmm0
      ad:      	movsd	xmm0, qword ptr [rcx - 0x8]
      b2:      	movsd	xmm1, qword ptr [rcx]
      b6:      	mulps	xmm1, xmm0
      b9:      	movaps	xmm0, xmm1
      bc:      	shufps	xmm0, xmm1, 0x55        # xmm0 = xmm0[1,1],xmm1[1,1]
      c0:      	addss	xmm0, xmm1
      c4:      	movss	dword ptr [rdx + 4*rax + 0x4], xmm0
      ca:      	add	rax, 0x2
      ce:      	add	rcx, 0x20
      d2:      	cmp	r8, rax
      d5:      	jne	0x90 <dex_dot_vec2f_independent+0x90>
      d7:      	jmp	0x19b <dex_dot_vec2f_independent+0x19b>
      dc:      	mov	rax, r8
      df:      	and	rax, -0x4
      e3:      	lea	r9, [rcx + 0x3c]
      e7:      	xor	r10d, r10d
      ea:      	nop	word ptr [rax + rax]
      f0:      	movss	xmm0, dword ptr [r9 - 0xc]
      f6:      	movss	xmm1, dword ptr [r9 - 0x1c]
      fc:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
      ff:      	movss	xmm0, dword ptr [r9 - 0x2c]
     105:      	movss	xmm3, dword ptr [r9 - 0x3c]
     10b:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
     10e:      	movlhps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0]
     111:      	movss	xmm2, dword ptr [r9 - 0x38]
     117:      	movss	xmm0, dword ptr [r9 - 0x34]
     11d:      	movss	xmm1, dword ptr [r9 - 0x30]
     123:      	movss	xmm4, dword ptr [r9 - 0x8]
     129:      	movss	xmm5, dword ptr [r9 - 0x18]
     12f:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     132:      	movss	xmm4, dword ptr [r9 - 0x28]
     138:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     13b:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     13e:      	movss	xmm4, dword ptr [r9 - 0x4]
     144:      	movss	xmm5, dword ptr [r9 - 0x14]
     14a:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     14d:      	movss	xmm4, dword ptr [r9 - 0x24]
     153:      	unpcklps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0],xmm0[1],xmm4[1]
     156:      	movlhps	xmm0, xmm5              # xmm0 = xmm0[0],xmm5[0]
     159:      	mulps	xmm0, xmm3
     15c:      	movss	xmm3, dword ptr [r9]
     161:      	movss	xmm4, dword ptr [r9 - 0x10]
     167:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     16a:      	movss	xmm3, dword ptr [r9 - 0x20]
     170:      	unpcklps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0],xmm1[1],xmm3[1]
     173:      	movlhps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0]
     176:      	mulps	xmm1, xmm2
     179:      	addps	xmm1, xmm0
     17c:      	movups	xmmword ptr [rdx + 4*r10], xmm1
     181:      	add	r10, 0x4
     185:      	add	r9, 0x40
     189:      	cmp	rax, r10
     18c:      	jne	0xf0 <dex_dot_vec2f_independent+0xf0>
     192:      	cmp	r8, rax
     195:      	jne	0x35 <dex_dot_vec2f_independent+0x35>
     19b:      	ret
0000000000000000 <dex_exp_vec2d2_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x50
       b:      	mov	rax, qword ptr [rip]    # 0x12 <dex_exp_vec2d2_independent+0x12>
		000000000000000e:  IMAGE_REL_AMD64_REL32	__security_cookie
      12:      	xor	rax, rsp
      15:      	mov	qword ptr [rsp + 0x48], rax
      1a:      	test	r8, r8
      1d:      	je	0x6c <dex_exp_vec2d2_independent+0x6c>
      1f:      	mov	rsi, r8
      22:      	mov	rdi, rdx
      25:      	mov	rbx, rcx
      28:      	lea	r14, [rsp + 0x20]
      2d:      	lea	r15, [rsp + 0x47]
      32:      	nop	word ptr cs:[rax + rax]
      40:      	mov	rcx, r14
      43:      	mov	rdx, r15
      46:      	mov	r8, rbx
      49:      	call	0x4e <dex_exp_vec2d2_independent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	??$invoke@V<lambda_1>@?0??gfx@?$Fixture@Uexp_spec@vecbench@@N$01@vecbench@@SA@AEBV?$tuple@V?$vec2@VVec2d@@@dex@@@std@@@Z@AEBV?$vec2@VVec2d@@@dex@@$$V@std@@YA?AV?$vec2@VVec2d@@@dex@@$$QEAV<lambda_1>@?0??gfx@?$Fixture@Uexp_spec@vecbench@@N$01@vecbench@@SA@AEBV?$tuple@V?$vec2@VVec2d@@@dex@@@0@@Z@AEBV12@@Z
      4e:      	movaps	xmm0, xmmword ptr [rsp + 0x20]
      53:      	movaps	xmm1, xmmword ptr [rsp + 0x30]
      58:      	movaps	xmmword ptr [rdi + 0x10], xmm1
      5c:      	movaps	xmmword ptr [rdi], xmm0
      5f:      	add	rbx, 0x20
      63:      	add	rdi, 0x20
      67:      	dec	rsi
      6a:      	jne	0x40 <dex_exp_vec2d2_independent+0x40>
      6c:      	mov	rcx, qword ptr [rsp + 0x48]
      71:      	xor	rcx, rsp
      74:      	cmp	rcx, qword ptr [rip]    # 0x7b <dex_exp_vec2d2_independent+0x7b>
		0000000000000077:  IMAGE_REL_AMD64_REL32	__security_cookie
      7b:      	jne	0x89 <dex_exp_vec2d2_independent+0x89>
      7d:      	add	rsp, 0x50
      81:      	pop	rbx
      82:      	pop	rdi
      83:      	pop	rsi
      84:      	pop	r14
      86:      	pop	r15
      88:      	ret
      89:      	call	0x8e <dex_exp_vec2d2_independent+0x8e>
		000000000000008a:  IMAGE_REL_AMD64_REL32	__security_check_cookie
      8e:      	int3
0000000000000000 <dex_exp_vec2d4_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x70
       b:      	mov	rax, qword ptr [rip]    # 0x12 <dex_exp_vec2d4_independent+0x12>
		000000000000000e:  IMAGE_REL_AMD64_REL32	__security_cookie
      12:      	xor	rax, rsp
      15:      	mov	qword ptr [rsp + 0x68], rax
      1a:      	test	r8, r8
      1d:      	je	0x7e <dex_exp_vec2d4_independent+0x7e>
      1f:      	mov	rsi, r8
      22:      	mov	rdi, rdx
      25:      	mov	rbx, rcx
      28:      	lea	r14, [rsp + 0x67]
      2d:      	lea	r15, [rsp + 0x20]
      32:      	nop	word ptr cs:[rax + rax]
      40:      	mov	rcx, r14
      43:      	mov	rdx, r15
      46:      	mov	r8, rbx
      49:      	call	0x4e <dex_exp_vec2d4_independent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	??$?RV?$vec2@VVec4d@@@dex@@@<lambda_1>@?0??gfx@?$Fixture@Uexp_spec@vecbench@@N$03@vecbench@@SA@AEBV?$tuple@V?$vec2@VVec4d@@@dex@@@std@@@Z@QEBA?A?<auto>@@AEBV?$vec2@VVec4d@@@dex@@@Z
      4e:      	movaps	xmm0, xmmword ptr [rsp + 0x20]
      53:      	movaps	xmm1, xmmword ptr [rsp + 0x30]
      58:      	movaps	xmm2, xmmword ptr [rsp + 0x40]
      5d:      	movaps	xmm3, xmmword ptr [rsp + 0x50]
      62:      	movaps	xmmword ptr [rdi + 0x30], xmm3
      66:      	movaps	xmmword ptr [rdi + 0x20], xmm2
      6a:      	movaps	xmmword ptr [rdi + 0x10], xmm1
      6e:      	movaps	xmmword ptr [rdi], xmm0
      71:      	add	rbx, 0x40
      75:      	add	rdi, 0x40
      79:      	dec	rsi
      7c:      	jne	0x40 <dex_exp_vec2d4_independent+0x40>
      7e:      	mov	rcx, qword ptr [rsp + 0x68]
      83:      	xor	rcx, rsp
      86:      	cmp	rcx, qword ptr [rip]    # 0x8d <dex_exp_vec2d4_independent+0x8d>
		0000000000000089:  IMAGE_REL_AMD64_REL32	__security_cookie
      8d:      	jne	0x9b <dex_exp_vec2d4_independent+0x9b>
      8f:      	add	rsp, 0x70
      93:      	pop	rbx
      94:      	pop	rdi
      95:      	pop	rsi
      96:      	pop	r14
      98:      	pop	r15
      9a:      	ret
      9b:      	call	0xa0 <dex_exp_vec2d4_independent+0xa0>
		000000000000009c:  IMAGE_REL_AMD64_REL32	__security_check_cookie
      a0:      	int3
0000000000000000 <dex_exp_vec2d8_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	r13
       7:      	push	r12
       9:      	push	rsi
       a:      	push	rdi
       b:      	push	rbx
       c:      	sub	rsp, 0x1e8
      13:      	lea	rbp, [rsp + 0x80]
      1b:      	mov	qword ptr [rbp + 0x160], -0x2
      26:      	test	r8, r8
      29:      	je	0x220 <dex_exp_vec2d8_independent+0x220>
      2f:      	mov	rsi, r8
      32:      	mov	rdi, rdx
      35:      	mov	rbx, rcx
      38:      	lea	r14, [rbp + 0xa0]
      3f:      	xor	r15d, r15d
      42:      	lea	r12, [rbp - 0x20]
      46:      	lea	r13, [rbp + 0x20]
      4a:      	nop	word ptr [rax + rax]
      50:      	movaps	xmm0, xmmword ptr [rbx + r15 + 0x70]
      56:      	movaps	xmmword ptr [rbp + 0x150], xmm0
      5d:      	movaps	xmm0, xmmword ptr [rbx + r15 + 0x60]
      63:      	movaps	xmmword ptr [rbp + 0x140], xmm0
      6a:      	movaps	xmm0, xmmword ptr [rbx + r15 + 0x50]
      70:      	movaps	xmmword ptr [rbp + 0x130], xmm0
      77:      	movaps	xmm0, xmmword ptr [rbx + r15 + 0x40]
      7d:      	movaps	xmmword ptr [rbp + 0x120], xmm0
      84:      	movaps	xmm0, xmmword ptr [rbx + r15]
      89:      	movaps	xmm1, xmmword ptr [rbx + r15 + 0x10]
      8f:      	movaps	xmm2, xmmword ptr [rbx + r15 + 0x20]
      95:      	movaps	xmm3, xmmword ptr [rbx + r15 + 0x30]
      9b:      	movaps	xmmword ptr [rbp + 0x110], xmm3
      a2:      	movaps	xmmword ptr [rbp + 0x100], xmm2
      a9:      	movaps	xmmword ptr [rbp + 0xf0], xmm1
      b0:      	movaps	xmmword ptr [rbp + 0xe0], xmm0
      b7:      	movaps	xmm0, xmmword ptr [rbx + r15]
      bc:      	movaps	xmm1, xmmword ptr [rbx + r15 + 0x10]
      c2:      	movaps	xmm2, xmmword ptr [rbx + r15 + 0x20]
      c8:      	movaps	xmm3, xmmword ptr [rbx + r15 + 0x30]
      ce:      	movaps	xmmword ptr [rbp - 0x20], xmm0
      d2:      	movaps	xmmword ptr [rbp - 0x10], xmm1
      d6:      	movaps	xmmword ptr [rbp], xmm2
      da:      	movaps	xmmword ptr [rbp + 0x10], xmm3
      de:      	lea	rcx, [rbp - 0x60]
      e2:      	mov	rdx, r12
      e5:      	call	0xea <dex_exp_vec2d8_independent+0xea>
		00000000000000e6:  IMAGE_REL_AMD64_REL32	?exp@@YA?AVVec8d@@V1@@Z
      ea:      	mov	rcx, r13
      ed:      	lea	rdx, [rbp + 0x120]
      f4:      	call	0xf9 <dex_exp_vec2d8_independent+0xf9>
		00000000000000f5:  IMAGE_REL_AMD64_REL32	?exp@@YA?AVVec8d@@V1@@Z
      f9:      	movaps	xmm0, xmmword ptr [rbp - 0x60]
      fd:      	movaps	xmm1, xmmword ptr [rbp - 0x50]
     101:      	movaps	xmm2, xmmword ptr [rbp - 0x40]
     105:      	movaps	xmm3, xmmword ptr [rbp - 0x30]
     109:      	movaps	xmmword ptr [rbp + 0x90], xmm3
     110:      	movaps	xmmword ptr [rbp + 0x80], xmm2
     117:      	movaps	xmmword ptr [rbp + 0x70], xmm1
     11b:      	movaps	xmmword ptr [rbp + 0x60], xmm0
     11f:      	movaps	xmm0, xmmword ptr [rbp + 0x20]
     123:      	movaps	xmm1, xmmword ptr [rbp + 0x30]
     127:      	movaps	xmm2, xmmword ptr [rbp + 0x40]
     12b:      	movaps	xmm3, xmmword ptr [rbp + 0x50]
     12f:      	movaps	xmmword ptr [r14 + 0x30], xmm3
     134:      	movaps	xmmword ptr [r14 + 0x20], xmm2
     139:      	movaps	xmmword ptr [r14 + 0x10], xmm1
     13e:      	movaps	xmmword ptr [r14], xmm0
     142:      	movaps	xmm0, xmmword ptr [rbp + 0x60]
     146:      	movaps	xmm1, xmmword ptr [rbp + 0x70]
     14a:      	movaps	xmm2, xmmword ptr [rbp + 0x80]
     151:      	movaps	xmm3, xmmword ptr [rbp + 0x90]
     158:      	movaps	xmmword ptr [rbp + 0xe0], xmm0
     15f:      	movaps	xmmword ptr [rbp + 0xf0], xmm1
     166:      	movaps	xmmword ptr [rbp + 0x100], xmm2
     16d:      	movaps	xmmword ptr [rbp + 0x110], xmm3
     174:      	movaps	xmm0, xmmword ptr [rbp + 0xa0]
     17b:      	movaps	xmmword ptr [rbp + 0x120], xmm0
     182:      	movaps	xmm0, xmmword ptr [rbp + 0xb0]
     189:      	movaps	xmmword ptr [rbp + 0x130], xmm0
     190:      	movaps	xmm0, xmmword ptr [rbp + 0xc0]
     197:      	movaps	xmmword ptr [rbp + 0x140], xmm0
     19e:      	movaps	xmm0, xmmword ptr [rbp + 0xd0]
     1a5:      	movaps	xmmword ptr [rbp + 0x150], xmm0
     1ac:      	movaps	xmm0, xmmword ptr [rbp + 0x150]
     1b3:      	movaps	xmmword ptr [rdi + r15 + 0x70], xmm0
     1b9:      	movaps	xmm0, xmmword ptr [rbp + 0x140]
     1c0:      	movaps	xmmword ptr [rdi + r15 + 0x60], xmm0
     1c6:      	movaps	xmm0, xmmword ptr [rbp + 0x130]
     1cd:      	movaps	xmmword ptr [rdi + r15 + 0x50], xmm0
     1d3:      	movaps	xmm0, xmmword ptr [rbp + 0x120]
     1da:      	movaps	xmmword ptr [rdi + r15 + 0x40], xmm0
     1e0:      	movaps	xmm0, xmmword ptr [rbp + 0xe0]
     1e7:      	movaps	xmm1, xmmword ptr [rbp + 0xf0]
     1ee:      	movaps	xmm2, xmmword ptr [rbp + 0x100]
     1f5:      	movaps	xmm3, xmmword ptr [rbp + 0x110]
     1fc:      	movaps	xmmword ptr [rdi + r15 + 0x30], xmm3
     202:      	movaps	xmmword ptr [rdi + r15 + 0x20], xmm2
     208:      	movaps	xmmword ptr [rdi + r15 + 0x10], xmm1
     20e:      	movaps	xmmword ptr [rdi + r15], xmm0
     213:      	sub	r15, -0x80
     217:      	dec	rsi
     21a:      	jne	0x50 <dex_exp_vec2d8_independent+0x50>
     220:      	add	rsp, 0x1e8
     227:      	pop	rbx
     228:      	pop	rdi
     229:      	pop	rsi
     22a:      	pop	r12
     22c:      	pop	r13
     22e:      	pop	r14
     230:      	pop	r15
     232:      	pop	rbp
     233:      	ret
     234:      	nop	word ptr cs:[rax + rax]
0000000000000000 <dex_exp_vec2d_dependent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0x50
       7:      	movapd	xmmword ptr [rsp + 0x40], xmm8
       e:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      13:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      19:      	mov	rsi, rdx
      1c:      	test	r8, r8
      1f:      	je	0x6e <dex_exp_vec2d_dependent+0x6e>
      21:      	mov	rdi, r8
      24:      	mov	rbx, rcx
      27:      	add	rbx, 0x8
      2b:      	movsd	xmm6, qword ptr [rip]   # 0x33 <dex_exp_vec2d_dependent+0x33>
		000000000000002f:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      33:      	movsd	xmm8, qword ptr [rip]   # 0x3c <dex_exp_vec2d_dependent+0x3c>
		0000000000000038:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      3c:      	nop	dword ptr [rax]
      40:      	movsd	xmm7, qword ptr [rbx]
      44:      	mulsd	xmm6, xmm8
      49:      	addsd	xmm6, qword ptr [rbx - 0x8]
      4e:      	movapd	xmm0, xmm6
      52:      	call	0x57 <dex_exp_vec2d_dependent+0x57>
		0000000000000053:  IMAGE_REL_AMD64_REL32	exp
      57:      	movapd	xmm6, xmm0
      5b:      	movaps	xmm0, xmm7
      5e:      	call	0x63 <dex_exp_vec2d_dependent+0x63>
		000000000000005f:  IMAGE_REL_AMD64_REL32	exp
      63:      	add	rbx, 0x10
      67:      	dec	rdi
      6a:      	jne	0x40 <dex_exp_vec2d_dependent+0x40>
      6c:      	jmp	0x75 <dex_exp_vec2d_dependent+0x75>
      6e:      	xorps	xmm0, xmm0
      71:      	xorpd	xmm6, xmm6
      75:      	movsd	qword ptr [rsi], xmm6
      79:      	movsd	qword ptr [rsi + 0x8], xmm0
      7e:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      83:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      88:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      8e:      	add	rsp, 0x50
      92:      	pop	rbx
      93:      	pop	rdi
      94:      	pop	rsi
      95:      	ret
0000000000000000 <dex_exp_vec2d_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x48
       9:      	movaps	xmmword ptr [rsp + 0x30], xmm7
       e:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      13:      	test	r8, r8
      16:      	je	0x63 <dex_exp_vec2d_independent+0x63>
      18:      	mov	rsi, r8
      1b:      	mov	rdi, rdx
      1e:      	mov	rbx, rcx
      21:      	mov	r14d, 0x8
      27:      	nop	word ptr [rax + rax]
      30:      	movsd	xmm0, qword ptr [rbx + r14 - 0x8]
      37:      	movsd	xmm6, qword ptr [rbx + r14]
      3d:      	call	0x42 <dex_exp_vec2d_independent+0x42>
		000000000000003e:  IMAGE_REL_AMD64_REL32	exp
      42:      	movaps	xmm7, xmm0
      45:      	movaps	xmm0, xmm6
      48:      	call	0x4d <dex_exp_vec2d_independent+0x4d>
		0000000000000049:  IMAGE_REL_AMD64_REL32	exp
      4d:      	movsd	qword ptr [rdi + r14 - 0x8], xmm7
      54:      	movsd	qword ptr [rdi + r14], xmm0
      5a:      	add	r14, 0x10
      5e:      	dec	rsi
      61:      	jne	0x30 <dex_exp_vec2d_independent+0x30>
      63:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      68:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      6d:      	add	rsp, 0x48
      71:      	pop	rbx
      72:      	pop	rdi
      73:      	pop	rsi
      74:      	pop	r14
      76:      	ret
0000000000000000 <dex_exp_vec2f4_independent>:
       0:      	sub	rsp, 0xa8
       7:      	movaps	xmmword ptr [rsp + 0x90], xmm15
      10:      	movaps	xmmword ptr [rsp + 0x80], xmm14
      19:      	movaps	xmmword ptr [rsp + 0x70], xmm13
      1f:      	movaps	xmmword ptr [rsp + 0x60], xmm12
      25:      	movaps	xmmword ptr [rsp + 0x50], xmm11
      2b:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      31:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      37:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      3d:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      42:      	movaps	xmmword ptr [rsp], xmm6
      46:      	test	r8, r8
      49:      	je	0x2b8 <dex_exp_vec2f4_independent+0x2b8>
      4f:      	mov	eax, 0x10
      54:      	movaps	xmm5, xmmword ptr [rip] # 0x5b <dex_exp_vec2f4_independent+0x5b>
		0000000000000057:  IMAGE_REL_AMD64_REL32	__xmm@3fb8aa3b3fb8aa3b3fb8aa3b3fb8aa3b
      5b:      	movaps	xmm7, xmmword ptr [rip] # 0x62 <dex_exp_vec2f4_independent+0x62>
		000000000000005e:  IMAGE_REL_AMD64_REL32	__xmm@3ab60b613ab60b613ab60b613ab60b61
      62:      	movaps	xmm8, xmmword ptr [rip] # 0x6a <dex_exp_vec2f4_independent+0x6a>
		0000000000000066:  IMAGE_REL_AMD64_REL32	__xmm@3c0888893c0888893c0888893c088889
      6a:      	movaps	xmm9, xmmword ptr [rip] # 0x72 <dex_exp_vec2f4_independent+0x72>
		000000000000006e:  IMAGE_REL_AMD64_REL32	__xmm@3d2aaaab3d2aaaab3d2aaaab3d2aaaab
      72:      	movaps	xmm10, xmmword ptr [rip] # 0x7a <dex_exp_vec2f4_independent+0x7a>
		0000000000000076:  IMAGE_REL_AMD64_REL32	__xmm@4b00007f4b00007f4b00007f4b00007f
      7a:      	movaps	xmm11, xmmword ptr [rip] # 0x82 <dex_exp_vec2f4_independent+0x82>
		000000000000007e:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
      82:      	movaps	xmm12, xmmword ptr [rip] # 0x8a <dex_exp_vec2f4_independent+0x8a>
		0000000000000086:  IMAGE_REL_AMD64_REL32	__xmm@7fffffff7fffffff7fffffff7fffffff
      8a:      	movaps	xmm13, xmmword ptr [rip] # 0x92 <dex_exp_vec2f4_independent+0x92>
		000000000000008e:  IMAGE_REL_AMD64_REL32	__xmm@42ae999a42ae999a42ae999a42ae999a
      92:      	movaps	xmm14, xmmword ptr [rip] # 0x9a <dex_exp_vec2f4_independent+0x9a>
		0000000000000096:  IMAGE_REL_AMD64_REL32	__xmm@7f8000007f8000007f8000007f800000
      9a:      	jmp	0xb9 <dex_exp_vec2f4_independent+0xb9>
      9c:      	nop	dword ptr [rax]
      a0:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm4
      a5:      	movaps	xmmword ptr [rdx + rax], xmm1
      a9:      	add	rax, 0x20
      ad:      	dec	r8
      b0:      	movaps	xmm5, xmm6
      b3:      	je	0x2b8 <dex_exp_vec2f4_independent+0x2b8>
      b9:      	movaps	xmm0, xmmword ptr [rcx + rax - 0x10]
      be:      	movaps	xmm2, xmm0
      c1:      	mulps	xmm2, xmm5
      c4:      	cvtps2dq	xmm1, xmm2
      c8:      	cvtdq2ps	xmm3, xmm1
      cb:      	pcmpeqd	xmm1, xmmword ptr [rip] # 0xd3 <dex_exp_vec2f4_independent+0xd3>
		00000000000000cf:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      d3:      	andps	xmm2, xmm1
      d6:      	pandn	xmm1, xmm3
      da:      	por	xmm1, xmm2
      de:      	movdqa	xmm3, xmm1
      e2:      	mulps	xmm3, xmmword ptr [rip] # 0xe9 <dex_exp_vec2f4_independent+0xe9>
		00000000000000e5:  IMAGE_REL_AMD64_REL32	__xmm@bf318000bf318000bf318000bf318000
      e9:      	addps	xmm3, xmm0
      ec:      	movdqa	xmm15, xmm1
      f1:      	mulps	xmm15, xmmword ptr [rip] # 0xf9 <dex_exp_vec2f4_independent+0xf9>
		00000000000000f5:  IMAGE_REL_AMD64_REL32	__xmm@395e8083395e8083395e8083395e8083
      f9:      	addps	xmm15, xmm3
      fd:      	movaps	xmm3, xmm15
     101:      	mulps	xmm3, xmm15
     105:      	movaps	xmm4, xmm3
     108:      	mulps	xmm4, xmm3
     10b:      	movaps	xmm2, xmm15
     10f:      	mulps	xmm2, xmmword ptr [rip] # 0x116 <dex_exp_vec2f4_independent+0x116>
		0000000000000112:  IMAGE_REL_AMD64_REL32	__xmm@39500d0139500d0139500d0139500d01
     116:      	addps	xmm2, xmm7
     119:      	mulps	xmm2, xmm4
     11c:      	movaps	xmm4, xmm15
     120:      	mulps	xmm4, xmmword ptr [rip] # 0x127 <dex_exp_vec2f4_independent+0x127>
		0000000000000123:  IMAGE_REL_AMD64_REL32	__xmm@3e2aaaab3e2aaaab3e2aaaab3e2aaaab
     127:      	addps	xmm4, xmmword ptr [rip] # 0x12e <dex_exp_vec2f4_independent+0x12e>
		000000000000012a:  IMAGE_REL_AMD64_REL32	__xmm@3f0000003f0000003f0000003f000000
     12e:      	addps	xmm2, xmm4
     131:      	movaps	xmm4, xmm15
     135:      	mulps	xmm4, xmm8
     139:      	addps	xmm4, xmm9
     13d:      	mulps	xmm4, xmm3
     140:      	addps	xmm4, xmm2
     143:      	mulps	xmm4, xmm3
     146:      	addps	xmm4, xmm15
     14a:      	addps	xmm1, xmm10
     14e:      	pslld	xmm1, 0x17
     153:      	addps	xmm4, xmm11
     157:      	mulps	xmm4, xmm1
     15a:      	movaps	xmm1, xmm0
     15d:      	andps	xmm1, xmm12
     161:      	movaps	xmm2, xmm1
     164:      	movaps	xmm3, xmm1
     167:      	cmpneqps	xmm3, xmm14
     16c:      	cmpordps	xmm1, xmm14
     171:      	andps	xmm1, xmm3
     174:      	cmpltps	xmm2, xmm13
     179:      	andps	xmm1, xmm2
     17c:      	movmskps	r9d, xmm1
     180:      	cmp	r9d, 0xf
     184:      	je	0x1b3 <dex_exp_vec2f4_independent+0x1b3>
     186:      	xorps	xmm2, xmm2
     189:      	pcmpgtd	xmm2, xmm0
     18d:      	por	xmm2, xmm1
     191:      	pandn	xmm2, xmm14
     196:      	andps	xmm4, xmm1
     199:      	orps	xmm4, xmm2
     19c:      	movaps	xmm1, xmm0
     19f:      	cmpunordps	xmm1, xmmword ptr [rip - 0x1] # 0x1a6 <dex_exp_vec2f4_independent+0x1a6>
		00000000000001a2:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000000000000000000
     1a7:      	andps	xmm0, xmm1
     1aa:      	andnps	xmm1, xmm4
     1ad:      	orps	xmm1, xmm0
     1b0:      	movaps	xmm4, xmm1
     1b3:      	movaps	xmm0, xmmword ptr [rcx + rax]
     1b7:      	movaps	xmm1, xmm0
     1ba:      	movaps	xmm6, xmm5
     1bd:      	mulps	xmm1, xmm5
     1c0:      	cvtps2dq	xmm2, xmm1
     1c4:      	cvtdq2ps	xmm3, xmm2
     1c7:      	pcmpeqd	xmm2, xmmword ptr [rip] # 0x1cf <dex_exp_vec2f4_independent+0x1cf>
		00000000000001cb:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
     1cf:      	andps	xmm1, xmm2
     1d2:      	pandn	xmm2, xmm3
     1d6:      	por	xmm2, xmm1
     1da:      	movdqa	xmm1, xmm2
     1de:      	mulps	xmm1, xmmword ptr [rip] # 0x1e5 <dex_exp_vec2f4_independent+0x1e5>
		00000000000001e1:  IMAGE_REL_AMD64_REL32	__xmm@bf318000bf318000bf318000bf318000
     1e5:      	addps	xmm1, xmm0
     1e8:      	movdqa	xmm15, xmm2
     1ed:      	mulps	xmm15, xmmword ptr [rip] # 0x1f5 <dex_exp_vec2f4_independent+0x1f5>
		00000000000001f1:  IMAGE_REL_AMD64_REL32	__xmm@395e8083395e8083395e8083395e8083
     1f5:      	addps	xmm15, xmm1
     1f9:      	movaps	xmm5, xmm15
     1fd:      	mulps	xmm5, xmm15
     201:      	movaps	xmm1, xmm5
     204:      	mulps	xmm1, xmm5
     207:      	movaps	xmm3, xmm15
     20b:      	mulps	xmm3, xmmword ptr [rip] # 0x212 <dex_exp_vec2f4_independent+0x212>
		000000000000020e:  IMAGE_REL_AMD64_REL32	__xmm@39500d0139500d0139500d0139500d01
     212:      	addps	xmm3, xmm7
     215:      	mulps	xmm3, xmm1
     218:      	movaps	xmm1, xmm15
     21c:      	mulps	xmm1, xmmword ptr [rip] # 0x223 <dex_exp_vec2f4_independent+0x223>
		000000000000021f:  IMAGE_REL_AMD64_REL32	__xmm@3e2aaaab3e2aaaab3e2aaaab3e2aaaab
     223:      	addps	xmm1, xmmword ptr [rip] # 0x22a <dex_exp_vec2f4_independent+0x22a>
		0000000000000226:  IMAGE_REL_AMD64_REL32	__xmm@3f0000003f0000003f0000003f000000
     22a:      	addps	xmm3, xmm1
     22d:      	movaps	xmm1, xmm15
     231:      	mulps	xmm1, xmm8
     235:      	addps	xmm1, xmm9
     239:      	mulps	xmm1, xmm5
     23c:      	addps	xmm1, xmm3
     23f:      	mulps	xmm1, xmm5
     242:      	addps	xmm1, xmm15
     246:      	addps	xmm2, xmm10
     24a:      	pslld	xmm2, 0x17
     24f:      	addps	xmm1, xmm11
     253:      	mulps	xmm1, xmm2
     256:      	movaps	xmm2, xmm0
     259:      	andps	xmm2, xmm12
     25d:      	movaps	xmm3, xmm2
     260:      	movaps	xmm5, xmm2
     263:      	cmpneqps	xmm5, xmm14
     268:      	cmpordps	xmm2, xmm14
     26d:      	andps	xmm2, xmm5
     270:      	cmpltps	xmm3, xmm13
     275:      	andps	xmm2, xmm3
     278:      	movmskps	r9d, xmm2
     27c:      	cmp	r9d, 0xf
     280:      	je	0xa0 <dex_exp_vec2f4_independent+0xa0>
     286:      	xorps	xmm3, xmm3
     289:      	pcmpgtd	xmm3, xmm0
     28d:      	por	xmm3, xmm2
     291:      	pandn	xmm3, xmm14
     296:      	andps	xmm1, xmm2
     299:      	orps	xmm1, xmm3
     29c:      	movaps	xmm2, xmm0
     29f:      	cmpunordps	xmm2, xmmword ptr [rip - 0x1] # 0x2a6 <dex_exp_vec2f4_independent+0x2a6>
		00000000000002a2:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000000000000000000
     2a7:      	andps	xmm0, xmm2
     2aa:      	andnps	xmm2, xmm1
     2ad:      	orps	xmm2, xmm0
     2b0:      	movaps	xmm1, xmm2
     2b3:      	jmp	0xa0 <dex_exp_vec2f4_independent+0xa0>
     2b8:      	movaps	xmm6, xmmword ptr [rsp]
     2bc:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     2c1:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     2c7:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     2cd:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     2d3:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     2d9:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     2df:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     2e5:      	movaps	xmm14, xmmword ptr [rsp + 0x80]
     2ee:      	movaps	xmm15, xmmword ptr [rsp + 0x90]
     2f7:      	add	rsp, 0xa8
     2fe:      	ret
0000000000000000 <dex_exp_vec2f8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x70
       b:      	mov	rax, qword ptr [rip]    # 0x12 <dex_exp_vec2f8_independent+0x12>
		000000000000000e:  IMAGE_REL_AMD64_REL32	__security_cookie
      12:      	xor	rax, rsp
      15:      	mov	qword ptr [rsp + 0x68], rax
      1a:      	test	r8, r8
      1d:      	je	0x7e <dex_exp_vec2f8_independent+0x7e>
      1f:      	mov	rsi, r8
      22:      	mov	rdi, rdx
      25:      	mov	rbx, rcx
      28:      	lea	r14, [rsp + 0x20]
      2d:      	lea	r15, [rsp + 0x67]
      32:      	nop	word ptr cs:[rax + rax]
      40:      	mov	rcx, r14
      43:      	mov	rdx, r15
      46:      	mov	r8, rbx
      49:      	call	0x4e <dex_exp_vec2f8_independent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	??$invoke@V<lambda_1>@?0??gfx@?$Fixture@Uexp_spec@vecbench@@M$07@vecbench@@SA@AEBV?$tuple@V?$vec2@VVec8f@@@dex@@@std@@@Z@AEBV?$vec2@VVec8f@@@dex@@$$V@std@@YA?AV?$vec2@VVec8f@@@dex@@$$QEAV<lambda_1>@?0??gfx@?$Fixture@Uexp_spec@vecbench@@M$07@vecbench@@SA@AEBV?$tuple@V?$vec2@VVec8f@@@dex@@@0@@Z@AEBV12@@Z
      4e:      	movaps	xmm0, xmmword ptr [rsp + 0x20]
      53:      	movaps	xmm1, xmmword ptr [rsp + 0x30]
      58:      	movaps	xmm2, xmmword ptr [rsp + 0x40]
      5d:      	movaps	xmm3, xmmword ptr [rsp + 0x50]
      62:      	movaps	xmmword ptr [rdi + 0x30], xmm3
      66:      	movaps	xmmword ptr [rdi + 0x20], xmm2
      6a:      	movaps	xmmword ptr [rdi + 0x10], xmm1
      6e:      	movaps	xmmword ptr [rdi], xmm0
      71:      	add	rbx, 0x40
      75:      	add	rdi, 0x40
      79:      	dec	rsi
      7c:      	jne	0x40 <dex_exp_vec2f8_independent+0x40>
      7e:      	mov	rcx, qword ptr [rsp + 0x68]
      83:      	xor	rcx, rsp
      86:      	cmp	rcx, qword ptr [rip]    # 0x8d <dex_exp_vec2f8_independent+0x8d>
		0000000000000089:  IMAGE_REL_AMD64_REL32	__security_cookie
      8d:      	jne	0x9b <dex_exp_vec2f8_independent+0x9b>
      8f:      	add	rsp, 0x70
      93:      	pop	rbx
      94:      	pop	rdi
      95:      	pop	rsi
      96:      	pop	r14
      98:      	pop	r15
      9a:      	ret
      9b:      	call	0xa0 <dex_exp_vec2f8_independent+0xa0>
		000000000000009c:  IMAGE_REL_AMD64_REL32	__security_check_cookie
      a0:      	int3
0000000000000000 <dex_exp_vec2f_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x50
       b:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      11:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      16:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      1b:      	mov	rsi, rdx
      1e:      	test	r8, r8
      21:      	je	0x7b <dex_exp_vec2f_dependent+0x7b>
      23:      	mov	rdi, r8
      26:      	mov	rbx, rcx
      29:      	movss	xmm6, dword ptr [rip]   # 0x31 <dex_exp_vec2f_dependent+0x31>
		000000000000002d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      31:      	xor	r14d, r14d
      34:      	movss	xmm8, dword ptr [rip]   # 0x3d <dex_exp_vec2f_dependent+0x3d>
		0000000000000039:  IMAGE_REL_AMD64_REL32	__real@3c800000
      3d:      	mov	r15, qword ptr [rip]    # 0x44 <dex_exp_vec2f_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__imp_expf
      44:      	nop	word ptr cs:[rax + rax]
      50:      	movss	xmm7, dword ptr [rbx + 8*r14 + 0x4]
      57:      	mulss	xmm6, xmm8
      5c:      	addss	xmm6, dword ptr [rbx + 8*r14]
      62:      	movaps	xmm0, xmm6
      65:      	call	r15
      68:      	movaps	xmm6, xmm0
      6b:      	movaps	xmm0, xmm7
      6e:      	call	r15
      71:      	inc	r14
      74:      	cmp	rdi, r14
      77:      	jne	0x50 <dex_exp_vec2f_dependent+0x50>
      79:      	jmp	0x81 <dex_exp_vec2f_dependent+0x81>
      7b:      	xorps	xmm6, xmm6
      7e:      	xorps	xmm0, xmm0
      81:      	movss	dword ptr [rsi], xmm6
      85:      	movss	dword ptr [rsi + 0x4], xmm0
      8a:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      8f:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      94:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      9a:      	add	rsp, 0x50
      9e:      	pop	rbx
      9f:      	pop	rdi
      a0:      	pop	rsi
      a1:      	pop	r14
      a3:      	pop	r15
      a5:      	ret
0000000000000000 <dex_exp_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x40
       b:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      10:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      15:      	test	r8, r8
      18:      	je	0x5e <dex_exp_vec2f_independent+0x5e>
      1a:      	mov	rsi, r8
      1d:      	mov	rdi, rdx
      20:      	mov	rbx, rcx
      23:      	xor	r14d, r14d
      26:      	mov	r15, qword ptr [rip]    # 0x2d <dex_exp_vec2f_independent+0x2d>
		0000000000000029:  IMAGE_REL_AMD64_REL32	__imp_expf
      2d:      	nop	dword ptr [rax]
      30:      	movss	xmm0, dword ptr [rbx + 8*r14]
      36:      	movss	xmm6, dword ptr [rbx + 8*r14 + 0x4]
      3d:      	call	r15
      40:      	movaps	xmm7, xmm0
      43:      	movaps	xmm0, xmm6
      46:      	call	r15
      49:      	movss	dword ptr [rdi + 8*r14], xmm7
      4f:      	movss	dword ptr [rdi + 8*r14 + 0x4], xmm0
      56:      	inc	r14
      59:      	cmp	rsi, r14
      5c:      	jne	0x30 <dex_exp_vec2f_independent+0x30>
      5e:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      63:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      68:      	add	rsp, 0x40
      6c:      	pop	rbx
      6d:      	pop	rdi
      6e:      	pop	rsi
      6f:      	pop	r14
      71:      	pop	r15
      73:      	ret
0000000000000000 <dex_floor_vec2d2_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	r13
       7:      	push	r12
       9:      	push	rsi
       a:      	push	rdi
       b:      	push	rbx
       c:      	sub	rsp, 0xc8
      13:      	lea	rbp, [rsp + 0x80]
      1b:      	movapd	xmmword ptr [rbp + 0x30], xmm8
      21:      	movapd	xmmword ptr [rbp + 0x20], xmm7
      26:      	movapd	xmmword ptr [rbp + 0x10], xmm6
      2b:      	mov	qword ptr [rbp + 0x8], -0x2
      33:      	test	r8, r8
      36:      	je	0xfa <dex_floor_vec2d2_independent+0xfa>
      3c:      	mov	rsi, r8
      3f:      	mov	rdi, rdx
      42:      	mov	rbx, rcx
      45:      	xor	r13d, r13d
      48:      	lea	r14, [rbp - 0x20]
      4c:      	lea	r15, [rbp - 0x40]
      50:      	movapd	xmm6, xmmword ptr [rip] # 0x58 <dex_floor_vec2d2_independent+0x58>
		0000000000000054:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      58:      	lea	r12, [rbp - 0x10]
      5c:      	nop	dword ptr [rax]
      60:      	movapd	xmm8, xmmword ptr [rbx + r13]
      66:      	movapd	xmm7, xmmword ptr [rbx + r13 + 0x10]
      6d:      	movapd	xmmword ptr [rbp - 0x40], xmm8
      73:      	mov	rcx, r14
      76:      	mov	rdx, r15
      79:      	call	0x7e <dex_floor_vec2d2_independent+0x7e>
		000000000000007a:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
      7e:      	movapd	xmm0, xmmword ptr [rbp - 0x20]
      83:      	cmpltpd	xmm8, xmm0
      89:      	andpd	xmm8, xmm6
      8e:      	subpd	xmm0, xmm8
      93:      	movapd	xmmword ptr [rbp - 0x20], xmm0
      98:      	movapd	xmmword ptr [rbp - 0x40], xmm7
      9d:      	mov	rcx, r12
      a0:      	mov	rdx, r15
      a3:      	call	0xa8 <dex_floor_vec2d2_independent+0xa8>
		00000000000000a4:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
      a8:      	movapd	xmm0, xmmword ptr [rbp - 0x10]
      ad:      	cmpltpd	xmm7, xmm0
      b2:      	andpd	xmm7, xmm6
      b6:      	subpd	xmm0, xmm7
      ba:      	movapd	xmmword ptr [rbp - 0x10], xmm0
      bf:      	movaps	xmm0, xmmword ptr [rbp - 0x20]
      c3:      	movaps	xmmword ptr [rbp - 0x60], xmm0
      c7:      	movaps	xmm0, xmmword ptr [rbp - 0x10]
      cb:      	lea	rax, [rbp - 0x50]
      cf:      	movaps	xmmword ptr [rax], xmm0
      d2:      	movaps	xmm0, xmmword ptr [rbp - 0x60]
      d6:      	movaps	xmm1, xmmword ptr [rbp - 0x50]
      da:      	movaps	xmmword ptr [rbp - 0x40], xmm0
      de:      	movaps	xmmword ptr [rbp - 0x30], xmm1
      e2:      	movaps	xmmword ptr [rdi + r13 + 0x10], xmm1
      e8:      	movaps	xmmword ptr [rdi + r13], xmm0
      ed:      	add	r13, 0x20
      f1:      	dec	rsi
      f4:      	jne	0x60 <dex_floor_vec2d2_independent+0x60>
      fa:      	movaps	xmm6, xmmword ptr [rbp + 0x10]
      fe:      	movaps	xmm7, xmmword ptr [rbp + 0x20]
     102:      	movaps	xmm8, xmmword ptr [rbp + 0x30]
     107:      	add	rsp, 0xc8
     10e:      	pop	rbx
     10f:      	pop	rdi
     110:      	pop	rsi
     111:      	pop	r12
     113:      	pop	r13
     115:      	pop	r14
     117:      	pop	r15
     119:      	pop	rbp
     11a:      	ret
     11b:      	nop	dword ptr [rax + rax]
0000000000000000 <dex_floor_vec2d4_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	r13
       7:      	push	r12
       9:      	push	rsi
       a:      	push	rdi
       b:      	push	rbx
       c:      	sub	rsp, 0xc8
      13:      	lea	rbp, [rsp + 0x80]
      1b:      	movapd	xmmword ptr [rbp + 0x30], xmm11
      21:      	movapd	xmmword ptr [rbp + 0x20], xmm10
      27:      	movapd	xmmword ptr [rbp + 0x10], xmm9
      2d:      	movapd	xmmword ptr [rbp], xmm8
      33:      	movapd	xmmword ptr [rbp - 0x10], xmm7
      38:      	movapd	xmmword ptr [rbp - 0x20], xmm6
      3d:      	mov	qword ptr [rbp - 0x28], -0x2
      45:      	test	r8, r8
      48:      	je	0x16b <dex_floor_vec2d4_independent+0x16b>
      4e:      	mov	rsi, r8
      51:      	mov	rdi, rdx
      54:      	mov	rbx, rcx
      57:      	mov	r13d, 0x30
      5d:      	lea	r14, [rbp - 0x40]
      61:      	lea	r15, [rbp - 0x50]
      65:      	movapd	xmm6, xmmword ptr [rip] # 0x6d <dex_floor_vec2d4_independent+0x6d>
		0000000000000069:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      6d:      	lea	r12, [rbp - 0x60]
      71:      	nop	word ptr cs:[rax + rax]
      80:      	movapd	xmm8, xmmword ptr [rbx + r13 - 0x30]
      87:      	movapd	xmm10, xmmword ptr [rbx + r13 - 0x20]
      8e:      	movapd	xmm7, xmmword ptr [rbx + r13 - 0x10]
      95:      	movapd	xmm9, xmmword ptr [rbx + r13]
      9b:      	movapd	xmmword ptr [rbp - 0x50], xmm10
      a1:      	mov	rcx, r14
      a4:      	mov	rdx, r15
      a7:      	call	0xac <dex_floor_vec2d4_independent+0xac>
		00000000000000a8:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
      ac:      	movapd	xmm0, xmmword ptr [rbp - 0x40]
      b1:      	cmpltpd	xmm10, xmm0
      b7:      	andpd	xmm10, xmm6
      bc:      	subpd	xmm0, xmm10
      c1:      	movapd	xmmword ptr [rbp - 0x40], xmm0
      c6:      	movapd	xmmword ptr [rbp - 0x50], xmm8
      cc:      	mov	rcx, r12
      cf:      	mov	rdx, r15
      d2:      	call	0xd7 <dex_floor_vec2d4_independent+0xd7>
		00000000000000d3:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
      d7:      	movapd	xmm11, xmmword ptr [rbp - 0x60]
      dd:      	movapd	xmm10, xmmword ptr [rbp - 0x40]
      e3:      	movapd	xmmword ptr [rbp - 0x50], xmm9
      e9:      	mov	rcx, r14
      ec:      	mov	rdx, r15
      ef:      	call	0xf4 <dex_floor_vec2d4_independent+0xf4>
		00000000000000f0:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
      f4:      	movapd	xmm0, xmmword ptr [rbp - 0x40]
      f9:      	cmpltpd	xmm9, xmm0
      ff:      	andpd	xmm9, xmm6
     104:      	subpd	xmm0, xmm9
     109:      	movapd	xmmword ptr [rbp - 0x40], xmm0
     10e:      	movapd	xmmword ptr [rbp - 0x50], xmm7
     113:      	mov	rcx, r12
     116:      	mov	rdx, r15
     119:      	call	0x11e <dex_floor_vec2d4_independent+0x11e>
		000000000000011a:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
     11e:      	cmpltpd	xmm8, xmm11
     124:      	andpd	xmm8, xmm6
     129:      	subpd	xmm11, xmm8
     12e:      	movapd	xmm0, xmmword ptr [rbp - 0x60]
     133:      	cmpltpd	xmm7, xmm0
     138:      	andpd	xmm7, xmm6
     13c:      	subpd	xmm0, xmm7
     140:      	movaps	xmm1, xmmword ptr [rbp - 0x40]
     144:      	movapd	xmmword ptr [rdi + r13 - 0x30], xmm11
     14b:      	movapd	xmmword ptr [rdi + r13 - 0x20], xmm10
     152:      	movapd	xmmword ptr [rdi + r13 - 0x10], xmm0
     159:      	movaps	xmmword ptr [rdi + r13], xmm1
     15e:      	add	r13, 0x40
     162:      	dec	rsi
     165:      	jne	0x80 <dex_floor_vec2d4_independent+0x80>
     16b:      	movaps	xmm6, xmmword ptr [rbp - 0x20]
     16f:      	movaps	xmm7, xmmword ptr [rbp - 0x10]
     173:      	movaps	xmm8, xmmword ptr [rbp]
     178:      	movaps	xmm9, xmmword ptr [rbp + 0x10]
     17d:      	movaps	xmm10, xmmword ptr [rbp + 0x20]
     182:      	movaps	xmm11, xmmword ptr [rbp + 0x30]
     187:      	add	rsp, 0xc8
     18e:      	pop	rbx
     18f:      	pop	rdi
     190:      	pop	rsi
     191:      	pop	r12
     193:      	pop	r13
     195:      	pop	r14
     197:      	pop	r15
     199:      	pop	rbp
     19a:      	ret
     19b:      	nop	dword ptr [rax + rax]
0000000000000000 <dex_floor_vec2d8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xb0
       e:      	mov	rax, qword ptr [rip]    # 0x15 <dex_floor_vec2d8_independent+0x15>
		0000000000000011:  IMAGE_REL_AMD64_REL32	__security_cookie
      15:      	xor	rax, rsp
      18:      	mov	qword ptr [rsp + 0xa8], rax
      20:      	test	r8, r8
      23:      	je	0xa8 <dex_floor_vec2d8_independent+0xa8>
      29:      	mov	rsi, r8
      2c:      	mov	rdi, rdx
      2f:      	mov	rbx, rcx
      32:      	lea	r14, [rsp + 0xa7]
      3a:      	lea	r15, [rsp + 0x20]
      3f:      	nop
      40:      	mov	rcx, r14
      43:      	mov	rdx, r15
      46:      	mov	r8, rbx
      49:      	call	0x4e <dex_floor_vec2d8_independent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	??$?RV?$vec2@VVec8d@@@dex@@@<lambda_1>@?0??gfx@?$Fixture@Ufloor_spec@vecbench@@N$07@vecbench@@SA@AEBV?$tuple@V?$vec2@VVec8d@@@dex@@@std@@@Z@QEBA?A?<auto>@@AEBV?$vec2@VVec8d@@@dex@@@Z
      4e:      	movaps	xmm0, xmmword ptr [rsp + 0x90]
      56:      	movaps	xmmword ptr [rdi + 0x70], xmm0
      5a:      	movaps	xmm0, xmmword ptr [rsp + 0x80]
      62:      	movaps	xmmword ptr [rdi + 0x60], xmm0
      66:      	movaps	xmm0, xmmword ptr [rsp + 0x70]
      6b:      	movaps	xmmword ptr [rdi + 0x50], xmm0
      6f:      	movaps	xmm0, xmmword ptr [rsp + 0x60]
      74:      	movaps	xmmword ptr [rdi + 0x40], xmm0
      78:      	movaps	xmm0, xmmword ptr [rsp + 0x20]
      7d:      	movaps	xmm1, xmmword ptr [rsp + 0x30]
      82:      	movaps	xmm2, xmmword ptr [rsp + 0x40]
      87:      	movaps	xmm3, xmmword ptr [rsp + 0x50]
      8c:      	movaps	xmmword ptr [rdi + 0x30], xmm3
      90:      	movaps	xmmword ptr [rdi + 0x20], xmm2
      94:      	movaps	xmmword ptr [rdi + 0x10], xmm1
      98:      	movaps	xmmword ptr [rdi], xmm0
      9b:      	sub	rbx, -0x80
      9f:      	sub	rdi, -0x80
      a3:      	dec	rsi
      a6:      	jne	0x40 <dex_floor_vec2d8_independent+0x40>
      a8:      	mov	rcx, qword ptr [rsp + 0xa8]
      b0:      	xor	rcx, rsp
      b3:      	cmp	rcx, qword ptr [rip]    # 0xba <dex_floor_vec2d8_independent+0xba>
		00000000000000b6:  IMAGE_REL_AMD64_REL32	__security_cookie
      ba:      	jne	0xcb <dex_floor_vec2d8_independent+0xcb>
      bc:      	add	rsp, 0xb0
      c3:      	pop	rbx
      c4:      	pop	rdi
      c5:      	pop	rsi
      c6:      	pop	r14
      c8:      	pop	r15
      ca:      	ret
      cb:      	call	0xd0 <dex_floor_vec2d8_independent+0xd0>
		00000000000000cc:  IMAGE_REL_AMD64_REL32	__security_check_cookie
      d0:      	int3
0000000000000000 <dex_floor_vec2d_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbx
       b:      	sub	rsp, 0x30
       f:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      15:      	mov	rsi, rdx
      18:      	test	r8, r8
      1b:      	je	0x3d <dex_floor_vec2d_dependent+0x3d>
      1d:      	mov	rdi, r8
      20:      	mov	rbx, rcx
      23:      	mov	r14d, edi
      26:      	and	r14d, 0x3
      2a:      	cmp	r8, 0x4
      2e:      	jae	0x49 <dex_floor_vec2d_dependent+0x49>
      30:      	movsd	xmm0, qword ptr [rip]   # 0x38 <dex_floor_vec2d_dependent+0x38>
		0000000000000034:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      38:      	xor	r15d, r15d
      3b:      	jmp	0xb9 <dex_floor_vec2d_dependent+0xb9>
      3d:      	xorps	xmm0, xmm0
      40:      	xorpd	xmm6, xmm6
      44:      	jmp	0x10a <dex_floor_vec2d_dependent+0x10a>
      49:      	mov	r12, rdi
      4c:      	and	r12, -0x4
      50:      	lea	r13, [rbx + 0x30]
      54:      	movsd	xmm0, qword ptr [rip]   # 0x5c <dex_floor_vec2d_dependent+0x5c>
		0000000000000058:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      5c:      	xor	r15d, r15d
      5f:      	movsd	xmm6, qword ptr [rip]   # 0x67 <dex_floor_vec2d_dependent+0x67>
		0000000000000063:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      67:      	nop	word ptr [rax + rax]
      70:      	mulsd	xmm0, xmm6
      74:      	addsd	xmm0, qword ptr [r13 - 0x30]
      7a:      	call	0x7f <dex_floor_vec2d_dependent+0x7f>
		000000000000007b:  IMAGE_REL_AMD64_REL32	floor
      7f:      	mulsd	xmm0, xmm6
      83:      	addsd	xmm0, qword ptr [r13 - 0x20]
      89:      	call	0x8e <dex_floor_vec2d_dependent+0x8e>
		000000000000008a:  IMAGE_REL_AMD64_REL32	floor
      8e:      	mulsd	xmm0, xmm6
      92:      	addsd	xmm0, qword ptr [r13 - 0x10]
      98:      	call	0x9d <dex_floor_vec2d_dependent+0x9d>
		0000000000000099:  IMAGE_REL_AMD64_REL32	floor
      9d:      	mulsd	xmm0, xmm6
      a1:      	addsd	xmm0, qword ptr [r13]
      a7:      	call	0xac <dex_floor_vec2d_dependent+0xac>
		00000000000000a8:  IMAGE_REL_AMD64_REL32	floor
      ac:      	add	r15, 0x4
      b0:      	add	r13, 0x40
      b4:      	cmp	r12, r15
      b7:      	jne	0x70 <dex_floor_vec2d_dependent+0x70>
      b9:      	shl	rdi, 0x4
      bd:      	test	r14, r14
      c0:      	je	0xf8 <dex_floor_vec2d_dependent+0xf8>
      c2:      	shl	r15, 0x4
      c6:      	add	r15, rbx
      c9:      	shl	r14d, 0x4
      cd:      	xor	r12d, r12d
      d0:      	movsd	xmm6, qword ptr [rip]   # 0xd8 <dex_floor_vec2d_dependent+0xd8>
		00000000000000d4:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      d8:      	nop	dword ptr [rax + rax]
      e0:      	mulsd	xmm0, xmm6
      e4:      	addsd	xmm0, qword ptr [r15 + r12]
      ea:      	call	0xef <dex_floor_vec2d_dependent+0xef>
		00000000000000eb:  IMAGE_REL_AMD64_REL32	floor
      ef:      	add	r12, 0x10
      f3:      	cmp	r14, r12
      f6:      	jne	0xe0 <dex_floor_vec2d_dependent+0xe0>
      f8:      	movsd	xmm1, qword ptr [rbx + rdi - 0x8]
      fe:      	movapd	xmm6, xmm0
     102:      	movaps	xmm0, xmm1
     105:      	call	0x10a <dex_floor_vec2d_dependent+0x10a>
		0000000000000106:  IMAGE_REL_AMD64_REL32	floor
     10a:      	movsd	qword ptr [rsi], xmm6
     10e:      	movsd	qword ptr [rsi + 0x8], xmm0
     113:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     118:      	add	rsp, 0x30
     11c:      	pop	rbx
     11d:      	pop	rdi
     11e:      	pop	rsi
     11f:      	pop	r12
     121:      	pop	r13
     123:      	pop	r14
     125:      	pop	r15
     127:      	ret
0000000000000000 <dex_floor_vec2d_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x48
       d:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      12:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      17:      	test	r8, r8
      1a:      	je	0xe6 <dex_floor_vec2d_independent+0xe6>
      20:      	mov	rbx, r8
      23:      	mov	rsi, rdx
      26:      	mov	rdi, rcx
      29:      	cmp	r8, 0x1
      2d:      	jne	0x34 <dex_floor_vec2d_independent+0x34>
      2f:      	xor	r14d, r14d
      32:      	jmp	0xb3 <dex_floor_vec2d_independent+0xb3>
      34:      	mov	r15, rbx
      37:      	and	r15, -0x2
      3b:      	mov	r12d, 0x18
      41:      	xor	r14d, r14d
      44:      	nop	word ptr cs:[rax + rax]
      50:      	movsd	xmm0, qword ptr [rdi + r12 - 0x18]
      57:      	movsd	xmm6, qword ptr [rdi + r12 - 0x10]
      5e:      	call	0x63 <dex_floor_vec2d_independent+0x63>
		000000000000005f:  IMAGE_REL_AMD64_REL32	floor
      63:      	movaps	xmm7, xmm0
      66:      	movaps	xmm0, xmm6
      69:      	call	0x6e <dex_floor_vec2d_independent+0x6e>
		000000000000006a:  IMAGE_REL_AMD64_REL32	floor
      6e:      	movsd	qword ptr [rsi + r12 - 0x18], xmm7
      75:      	movsd	qword ptr [rsi + r12 - 0x10], xmm0
      7c:      	movsd	xmm0, qword ptr [rdi + r12 - 0x8]
      83:      	movsd	xmm6, qword ptr [rdi + r12]
      89:      	call	0x8e <dex_floor_vec2d_independent+0x8e>
		000000000000008a:  IMAGE_REL_AMD64_REL32	floor
      8e:      	movaps	xmm7, xmm0
      91:      	movaps	xmm0, xmm6
      94:      	call	0x99 <dex_floor_vec2d_independent+0x99>
		0000000000000095:  IMAGE_REL_AMD64_REL32	floor
      99:      	movsd	qword ptr [rsi + r12 - 0x8], xmm7
      a0:      	movsd	qword ptr [rsi + r12], xmm0
      a6:      	add	r14, 0x2
      aa:      	add	r12, 0x20
      ae:      	cmp	r15, r14
      b1:      	jne	0x50 <dex_floor_vec2d_independent+0x50>
      b3:      	test	bl, 0x1
      b6:      	je	0xe6 <dex_floor_vec2d_independent+0xe6>
      b8:      	shl	r14, 0x4
      bc:      	movsd	xmm0, qword ptr [rdi + r14]
      c2:      	movsd	xmm6, qword ptr [rdi + r14 + 0x8]
      c9:      	call	0xce <dex_floor_vec2d_independent+0xce>
		00000000000000ca:  IMAGE_REL_AMD64_REL32	floor
      ce:      	movaps	xmm7, xmm0
      d1:      	movaps	xmm0, xmm6
      d4:      	call	0xd9 <dex_floor_vec2d_independent+0xd9>
		00000000000000d5:  IMAGE_REL_AMD64_REL32	floor
      d9:      	movsd	qword ptr [rsi + r14], xmm7
      df:      	movsd	qword ptr [rsi + r14 + 0x8], xmm0
      e6:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      eb:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      f0:      	add	rsp, 0x48
      f4:      	pop	rbx
      f5:      	pop	rdi
      f6:      	pop	rsi
      f7:      	pop	r12
      f9:      	pop	r14
      fb:      	pop	r15
      fd:      	ret
0000000000000000 <dex_floor_vec2f4_independent>:
       0:      	sub	rsp, 0x18
       4:      	movapd	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0x97 <dex_floor_vec2f4_independent+0x97>
      12:      	mov	eax, 0x10
      17:      	movdqa	xmm0, xmmword ptr [rip] # 0x1f <dex_floor_vec2f4_independent+0x1f>
		000000000000001b:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      1f:      	movaps	xmm1, xmmword ptr [rip] # 0x26 <dex_floor_vec2f4_independent+0x26>
		0000000000000022:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
      26:      	nop	word ptr cs:[rax + rax]
      30:      	movapd	xmm2, xmmword ptr [rcx + rax - 0x10]
      36:      	movapd	xmm3, xmmword ptr [rcx + rax]
      3b:      	cvtps2dq	xmm4, xmm2
      3f:      	cvtdq2ps	xmm5, xmm4
      42:      	pcmpeqd	xmm4, xmm0
      46:      	movapd	xmm6, xmm2
      4a:      	andpd	xmm6, xmm4
      4e:      	andnpd	xmm4, xmm5
      52:      	orpd	xmm4, xmm6
      56:      	cmpltps	xmm2, xmm4
      5a:      	andps	xmm2, xmm1
      5d:      	subps	xmm4, xmm2
      60:      	cvtps2dq	xmm2, xmm3
      64:      	cvtdq2ps	xmm5, xmm2
      67:      	pcmpeqd	xmm2, xmm0
      6b:      	movapd	xmm6, xmm3
      6f:      	andpd	xmm6, xmm2
      73:      	andnpd	xmm2, xmm5
      77:      	orpd	xmm2, xmm6
      7b:      	cmpltps	xmm3, xmm2
      7f:      	andps	xmm3, xmm1
      82:      	subps	xmm2, xmm3
      85:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm4
      8a:      	movaps	xmmword ptr [rdx + rax], xmm2
      8e:      	add	rax, 0x20
      92:      	dec	r8
      95:      	jne	0x30 <dex_floor_vec2f4_independent+0x30>
      97:      	movaps	xmm6, xmmword ptr [rsp]
      9b:      	add	rsp, 0x18
      9f:      	ret
0000000000000000 <dex_floor_vec2f8_independent>:
       0:      	sub	rsp, 0x38
       4:      	movapd	xmmword ptr [rsp + 0x20], xmm8
       b:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      10:      	movaps	xmmword ptr [rsp], xmm6
      14:      	test	r8, r8
      17:      	je	0x117 <dex_floor_vec2f8_independent+0x117>
      1d:      	mov	eax, 0x30
      22:      	movdqa	xmm0, xmmword ptr [rip] # 0x2a <dex_floor_vec2f8_independent+0x2a>
		0000000000000026:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      2a:      	movaps	xmm1, xmmword ptr [rip] # 0x31 <dex_floor_vec2f8_independent+0x31>
		000000000000002d:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
      31:      	nop	word ptr cs:[rax + rax]
      40:      	movapd	xmm6, xmmword ptr [rcx + rax - 0x30]
      46:      	movapd	xmm4, xmmword ptr [rcx + rax - 0x20]
      4c:      	movapd	xmm3, xmmword ptr [rcx + rax - 0x10]
      52:      	movapd	xmm5, xmmword ptr [rcx + rax]
      57:      	cvtps2dq	xmm2, xmm4
      5b:      	cvtdq2ps	xmm7, xmm2
      5e:      	pcmpeqd	xmm2, xmm0
      62:      	movapd	xmm8, xmm4
      67:      	andpd	xmm8, xmm2
      6c:      	andnpd	xmm2, xmm7
      70:      	orpd	xmm2, xmm8
      75:      	cmpltps	xmm4, xmm2
      79:      	andps	xmm4, xmm1
      7c:      	subps	xmm2, xmm4
      7f:      	cvtps2dq	xmm4, xmm6
      83:      	cvtdq2ps	xmm7, xmm4
      86:      	pcmpeqd	xmm4, xmm0
      8a:      	movapd	xmm8, xmm6
      8f:      	andpd	xmm8, xmm4
      94:      	andnpd	xmm4, xmm7
      98:      	orpd	xmm4, xmm8
      9d:      	cmpltps	xmm6, xmm4
      a1:      	andps	xmm6, xmm1
      a4:      	subps	xmm4, xmm6
      a7:      	cvtps2dq	xmm6, xmm5
      ab:      	cvtdq2ps	xmm7, xmm6
      ae:      	pcmpeqd	xmm6, xmm0
      b2:      	movapd	xmm8, xmm5
      b7:      	andpd	xmm8, xmm6
      bc:      	andnpd	xmm6, xmm7
      c0:      	orpd	xmm6, xmm8
      c5:      	cmpltps	xmm5, xmm6
      c9:      	andps	xmm5, xmm1
      cc:      	subps	xmm6, xmm5
      cf:      	cvtps2dq	xmm5, xmm3
      d3:      	cvtdq2ps	xmm7, xmm5
      d6:      	pcmpeqd	xmm5, xmm0
      da:      	movapd	xmm8, xmm3
      df:      	andpd	xmm8, xmm5
      e4:      	andnpd	xmm5, xmm7
      e8:      	orpd	xmm5, xmm8
      ed:      	cmpltps	xmm3, xmm5
      f1:      	andps	xmm3, xmm1
      f4:      	subps	xmm5, xmm3
      f7:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm4
      fc:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm2
     101:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm5
     106:      	movaps	xmmword ptr [rdx + rax], xmm6
     10a:      	add	rax, 0x40
     10e:      	dec	r8
     111:      	jne	0x40 <dex_floor_vec2f8_independent+0x40>
     117:      	movaps	xmm6, xmmword ptr [rsp]
     11b:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     120:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     126:      	add	rsp, 0x38
     12a:      	ret
0000000000000000 <dex_floor_vec2f_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x38
       d:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      12:      	mov	rsi, rdx
      15:      	test	r8, r8
      18:      	je	0x3a <dex_floor_vec2f_dependent+0x3a>
      1a:      	mov	rdi, r8
      1d:      	mov	rbx, rcx
      20:      	mov	r14d, edi
      23:      	and	r14d, 0x3
      27:      	cmp	r8, 0x4
      2b:      	jae	0x45 <dex_floor_vec2f_dependent+0x45>
      2d:      	movss	xmm0, dword ptr [rip]   # 0x35 <dex_floor_vec2f_dependent+0x35>
		0000000000000031:  IMAGE_REL_AMD64_REL32	__real@3e800000
      35:      	xor	r15d, r15d
      38:      	jmp	0xa8 <dex_floor_vec2f_dependent+0xa8>
      3a:      	xorps	xmm1, xmm1
      3d:      	xorps	xmm0, xmm0
      40:      	jmp	0xeb <dex_floor_vec2f_dependent+0xeb>
      45:      	mov	r12, rdi
      48:      	and	r12, -0x4
      4c:      	movss	xmm0, dword ptr [rip]   # 0x54 <dex_floor_vec2f_dependent+0x54>
		0000000000000050:  IMAGE_REL_AMD64_REL32	__real@3e800000
      54:      	xor	r15d, r15d
      57:      	movss	xmm6, dword ptr [rip]   # 0x5f <dex_floor_vec2f_dependent+0x5f>
		000000000000005b:  IMAGE_REL_AMD64_REL32	__real@3c800000
      5f:      	nop
      60:      	mulss	xmm0, xmm6
      64:      	addss	xmm0, dword ptr [rbx + 8*r15]
      6a:      	call	0x6f <dex_floor_vec2f_dependent+0x6f>
		000000000000006b:  IMAGE_REL_AMD64_REL32	floorf
      6f:      	mulss	xmm0, xmm6
      73:      	addss	xmm0, dword ptr [rbx + 8*r15 + 0x8]
      7a:      	call	0x7f <dex_floor_vec2f_dependent+0x7f>
		000000000000007b:  IMAGE_REL_AMD64_REL32	floorf
      7f:      	mulss	xmm0, xmm6
      83:      	addss	xmm0, dword ptr [rbx + 8*r15 + 0x10]
      8a:      	call	0x8f <dex_floor_vec2f_dependent+0x8f>
		000000000000008b:  IMAGE_REL_AMD64_REL32	floorf
      8f:      	mulss	xmm0, xmm6
      93:      	addss	xmm0, dword ptr [rbx + 8*r15 + 0x18]
      9a:      	call	0x9f <dex_floor_vec2f_dependent+0x9f>
		000000000000009b:  IMAGE_REL_AMD64_REL32	floorf
      9f:      	add	r15, 0x4
      a3:      	cmp	r12, r15
      a6:      	jne	0x60 <dex_floor_vec2f_dependent+0x60>
      a8:      	test	r14, r14
      ab:      	je	0xd7 <dex_floor_vec2f_dependent+0xd7>
      ad:      	lea	r15, [rbx + 8*r15]
      b1:      	xor	r12d, r12d
      b4:      	movss	xmm6, dword ptr [rip]   # 0xbc <dex_floor_vec2f_dependent+0xbc>
		00000000000000b8:  IMAGE_REL_AMD64_REL32	__real@3c800000
      bc:      	nop	dword ptr [rax]
      c0:      	mulss	xmm0, xmm6
      c4:      	addss	xmm0, dword ptr [r15 + 8*r12]
      ca:      	call	0xcf <dex_floor_vec2f_dependent+0xcf>
		00000000000000cb:  IMAGE_REL_AMD64_REL32	floorf
      cf:      	inc	r12
      d2:      	cmp	r14, r12
      d5:      	jne	0xc0 <dex_floor_vec2f_dependent+0xc0>
      d7:      	movss	xmm1, dword ptr [rbx + 8*rdi - 0x4]
      dd:      	movaps	xmm6, xmm0
      e0:      	movaps	xmm0, xmm1
      e3:      	call	0xe8 <dex_floor_vec2f_dependent+0xe8>
		00000000000000e4:  IMAGE_REL_AMD64_REL32	floorf
      e8:      	movaps	xmm1, xmm6
      eb:      	movss	dword ptr [rsi], xmm1
      ef:      	movss	dword ptr [rsi + 0x4], xmm0
      f4:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      f9:      	add	rsp, 0x38
      fd:      	pop	rbx
      fe:      	pop	rdi
      ff:      	pop	rsi
     100:      	pop	r12
     102:      	pop	r14
     104:      	pop	r15
     106:      	ret
0000000000000000 <dex_floor_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x50
       b:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      11:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      16:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      1b:      	test	r8, r8
      1e:      	je	0x16d <dex_floor_vec2f_independent+0x16d>
      24:      	mov	rsi, r8
      27:      	mov	rdi, rdx
      2a:      	mov	rbx, rcx
      2d:      	cmp	r8, 0x8
      31:      	jb	0x4f <dex_floor_vec2f_independent+0x4f>
      33:      	lea	rax, [rdi + 8*rsi]
      37:      	lea	rcx, [rbx + 8*rsi]
      3b:      	cmp	rdi, rcx
      3e:      	setb	cl
      41:      	cmp	rbx, rax
      44:      	setb	al
      47:      	test	cl, al
      49:      	je	0x101 <dex_floor_vec2f_independent+0x101>
      4f:      	xor	r14d, r14d
      52:      	mov	r15, r14
      55:      	or	r15, 0x1
      59:      	test	sil, 0x1
      5d:      	je	0x8c <dex_floor_vec2f_independent+0x8c>
      5f:      	movss	xmm0, dword ptr [rbx + 8*r14]
      65:      	movss	xmm6, dword ptr [rbx + 8*r14 + 0x4]
      6c:      	call	0x71 <dex_floor_vec2f_independent+0x71>
		000000000000006d:  IMAGE_REL_AMD64_REL32	floorf
      71:      	movaps	xmm7, xmm0
      74:      	movaps	xmm0, xmm6
      77:      	call	0x7c <dex_floor_vec2f_independent+0x7c>
		0000000000000078:  IMAGE_REL_AMD64_REL32	floorf
      7c:      	movss	dword ptr [rdi + 8*r14], xmm7
      82:      	movss	dword ptr [rdi + 8*r14 + 0x4], xmm0
      89:      	mov	r14, r15
      8c:      	cmp	rsi, r15
      8f:      	je	0x16d <dex_floor_vec2f_independent+0x16d>
      95:      	nop	word ptr cs:[rax + rax]
      a0:      	movss	xmm0, dword ptr [rbx + 8*r14]
      a6:      	movss	xmm6, dword ptr [rbx + 8*r14 + 0x4]
      ad:      	call	0xb2 <dex_floor_vec2f_independent+0xb2>
		00000000000000ae:  IMAGE_REL_AMD64_REL32	floorf
      b2:      	movaps	xmm7, xmm0
      b5:      	movaps	xmm0, xmm6
      b8:      	call	0xbd <dex_floor_vec2f_independent+0xbd>
		00000000000000b9:  IMAGE_REL_AMD64_REL32	floorf
      bd:      	movss	dword ptr [rdi + 8*r14], xmm7
      c3:      	movss	dword ptr [rdi + 8*r14 + 0x4], xmm0
      ca:      	movss	xmm0, dword ptr [rbx + 8*r14 + 0x8]
      d1:      	movss	xmm6, dword ptr [rbx + 8*r14 + 0xc]
      d8:      	call	0xdd <dex_floor_vec2f_independent+0xdd>
		00000000000000d9:  IMAGE_REL_AMD64_REL32	floorf
      dd:      	movaps	xmm7, xmm0
      e0:      	movaps	xmm0, xmm6
      e3:      	call	0xe8 <dex_floor_vec2f_independent+0xe8>
		00000000000000e4:  IMAGE_REL_AMD64_REL32	floorf
      e8:      	movss	dword ptr [rdi + 8*r14 + 0x8], xmm7
      ef:      	movss	dword ptr [rdi + 8*r14 + 0xc], xmm0
      f6:      	add	r14, 0x2
      fa:      	cmp	rsi, r14
      fd:      	jne	0xa0 <dex_floor_vec2f_independent+0xa0>
      ff:      	jmp	0x16d <dex_floor_vec2f_independent+0x16d>
     101:      	mov	r14, rsi
     104:      	and	r14, -0x2
     108:      	xor	r15d, r15d
     10b:      	nop	dword ptr [rax + rax]
     110:      	movups	xmm6, xmmword ptr [rbx + 8*r15]
     115:      	movaps	xmm0, xmm6
     118:      	shufps	xmm0, xmm6, 0xff        # xmm0 = xmm0[3,3],xmm6[3,3]
     11c:      	call	0x121 <dex_floor_vec2f_independent+0x121>
		000000000000011d:  IMAGE_REL_AMD64_REL32	floorf
     121:      	movaps	xmm7, xmm0
     124:      	movaps	xmm0, xmm6
     127:      	unpckhpd	xmm0, xmm6              # xmm0 = xmm0[1],xmm6[1]
     12b:      	call	0x130 <dex_floor_vec2f_independent+0x130>
		000000000000012c:  IMAGE_REL_AMD64_REL32	floorf
     130:      	movaps	xmm8, xmm0
     134:      	unpcklps	xmm8, xmm7              # xmm8 = xmm8[0],xmm7[0],xmm8[1],xmm7[1]
     138:      	movaps	xmm0, xmm6
     13b:      	call	0x140 <dex_floor_vec2f_independent+0x140>
		000000000000013c:  IMAGE_REL_AMD64_REL32	floorf
     140:      	movaps	xmm7, xmm0
     143:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     147:      	movaps	xmm0, xmm6
     14a:      	call	0x14f <dex_floor_vec2f_independent+0x14f>
		000000000000014b:  IMAGE_REL_AMD64_REL32	floorf
     14f:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     152:      	movlhps	xmm7, xmm8              # xmm7 = xmm7[0],xmm8[0]
     156:      	movups	xmmword ptr [rdi + 8*r15], xmm7
     15b:      	add	r15, 0x2
     15f:      	cmp	r14, r15
     162:      	jne	0x110 <dex_floor_vec2f_independent+0x110>
     164:      	cmp	rsi, r14
     167:      	jne	0x52 <dex_floor_vec2f_independent+0x52>
     16d:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     172:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     177:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     17d:      	add	rsp, 0x50
     181:      	pop	rbx
     182:      	pop	rdi
     183:      	pop	rsi
     184:      	pop	r14
     186:      	pop	r15
     188:      	ret
0000000000000000 <dex_mod_vec2d2_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	r12
       7:      	push	rsi
       8:      	push	rdi
       9:      	push	rbx
       a:      	sub	rsp, 0xf0
      11:      	lea	rbp, [rsp + 0x80]
      19:      	movapd	xmmword ptr [rbp + 0x60], xmm15
      1f:      	movapd	xmmword ptr [rbp + 0x50], xmm14
      25:      	movapd	xmmword ptr [rbp + 0x40], xmm13
      2b:      	movapd	xmmword ptr [rbp + 0x30], xmm12
      31:      	movapd	xmmword ptr [rbp + 0x20], xmm11
      37:      	movapd	xmmword ptr [rbp + 0x10], xmm10
      3d:      	movapd	xmmword ptr [rbp], xmm9
      43:      	movapd	xmmword ptr [rbp - 0x10], xmm8
      49:      	movapd	xmmword ptr [rbp - 0x20], xmm7
      4e:      	movapd	xmmword ptr [rbp - 0x30], xmm6
      53:      	mov	qword ptr [rbp - 0x38], -0x2
      5b:      	test	r8, r8
      5e:      	je	0x172 <dex_mod_vec2d2_independent+0x172>
      64:      	mov	rsi, r8
      67:      	mov	rdi, rdx
      6a:      	mov	rbx, rcx
      6d:      	mov	r12d, 0x10
      73:      	movapd	xmm8, xmmword ptr [rip] # 0x7c <dex_mod_vec2d2_independent+0x7c>
		0000000000000078:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
      7c:      	lea	r14, [rbp - 0x60]
      80:      	lea	r15, [rbp - 0x50]
      84:      	nop	word ptr cs:[rax + rax]
      90:      	movapd	xmm12, xmmword ptr [rbx + 2*r12 - 0x20]
      97:      	movapd	xmm9, xmmword ptr [rbx + 2*r12 - 0x10]
      9e:      	movapd	xmm6, xmmword ptr [rbx + 2*r12]
      a4:      	movapd	xmm7, xmmword ptr [rbx + 2*r12 + 0x10]
      ab:      	movapd	xmm10, xmm6
      b0:      	divpd	xmm10, xmm12
      b5:      	movapd	xmm14, xmm10
      ba:      	andpd	xmm14, xmm8
      bf:      	movapd	xmmword ptr [rbp - 0x50], xmm14
      c5:      	mov	rcx, r14
      c8:      	mov	rdx, r15
      cb:      	call	0xd0 <dex_mod_vec2d2_independent+0xd0>
		00000000000000cc:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
      d0:      	movapd	xmm11, xmm7
      d5:      	divpd	xmm11, xmm9
      da:      	movapd	xmm15, xmmword ptr [rbp - 0x60]
      e0:      	movapd	xmm13, xmm11
      e5:      	andpd	xmm13, xmm8
      ea:      	movapd	xmmword ptr [rbp - 0x50], xmm13
      f0:      	mov	rcx, r14
      f3:      	mov	rdx, r15
      f6:      	call	0xfb <dex_mod_vec2d2_independent+0xfb>
		00000000000000f7:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
      fb:      	movapd	xmm1, xmmword ptr [rip] # 0x103 <dex_mod_vec2d2_independent+0x103>
		00000000000000ff:  IMAGE_REL_AMD64_REL32	__xmm@80000000000000008000000000000000
     103:      	andpd	xmm10, xmm1
     108:      	cmpltpd	xmm14, xmm15
     10e:      	movapd	xmm2, xmmword ptr [rip] # 0x116 <dex_mod_vec2d2_independent+0x116>
		0000000000000112:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
     116:      	andpd	xmm14, xmm2
     11b:      	subpd	xmm15, xmm14
     120:      	orpd	xmm15, xmm10
     125:      	movapd	xmm0, xmmword ptr [rbp - 0x60]
     12a:      	cmpltpd	xmm13, xmm0
     130:      	andpd	xmm13, xmm2
     135:      	subpd	xmm0, xmm13
     13a:      	andpd	xmm11, xmm1
     13f:      	orpd	xmm11, xmm0
     144:      	mulpd	xmm12, xmm15
     149:      	mulpd	xmm9, xmm11
     14e:      	subpd	xmm6, xmm12
     153:      	subpd	xmm7, xmm9
     158:      	movapd	xmmword ptr [rdi + r12 - 0x10], xmm6
     15f:      	movapd	xmmword ptr [rdi + r12], xmm7
     165:      	add	r12, 0x20
     169:      	dec	rsi
     16c:      	jne	0x90 <dex_mod_vec2d2_independent+0x90>
     172:      	movaps	xmm6, xmmword ptr [rbp - 0x30]
     176:      	movaps	xmm7, xmmword ptr [rbp - 0x20]
     17a:      	movaps	xmm8, xmmword ptr [rbp - 0x10]
     17f:      	movaps	xmm9, xmmword ptr [rbp]
     184:      	movaps	xmm10, xmmword ptr [rbp + 0x10]
     189:      	movaps	xmm11, xmmword ptr [rbp + 0x20]
     18e:      	movaps	xmm12, xmmword ptr [rbp + 0x30]
     193:      	movaps	xmm13, xmmword ptr [rbp + 0x40]
     198:      	movaps	xmm14, xmmword ptr [rbp + 0x50]
     19d:      	movaps	xmm15, xmmword ptr [rbp + 0x60]
     1a2:      	add	rsp, 0xf0
     1a9:      	pop	rbx
     1aa:      	pop	rdi
     1ab:      	pop	rsi
     1ac:      	pop	r12
     1ae:      	pop	r14
     1b0:      	pop	r15
     1b2:      	pop	rbp
     1b3:      	ret
     1b4:      	nop	word ptr cs:[rax + rax]
0000000000000000 <dex_mod_vec2d4_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	r12
       7:      	push	rsi
       8:      	push	rdi
       9:      	push	rbx
       a:      	sub	rsp, 0x180
      11:      	lea	rbp, [rsp + 0x80]
      19:      	movapd	xmmword ptr [rbp + 0xf0], xmm15
      22:      	movapd	xmmword ptr [rbp + 0xe0], xmm14
      2b:      	movapd	xmmword ptr [rbp + 0xd0], xmm13
      34:      	movapd	xmmword ptr [rbp + 0xc0], xmm12
      3d:      	movapd	xmmword ptr [rbp + 0xb0], xmm11
      46:      	movapd	xmmword ptr [rbp + 0xa0], xmm10
      4f:      	movapd	xmmword ptr [rbp + 0x90], xmm9
      58:      	movapd	xmmword ptr [rbp + 0x80], xmm8
      61:      	movapd	xmmword ptr [rbp + 0x70], xmm7
      66:      	movapd	xmmword ptr [rbp + 0x60], xmm6
      6b:      	mov	qword ptr [rbp + 0x58], -0x2
      73:      	test	r8, r8
      76:      	je	0x2a1 <dex_mod_vec2d4_independent+0x2a1>
      7c:      	mov	rsi, r8
      7f:      	mov	rdi, rdx
      82:      	mov	rbx, rcx
      85:      	mov	r12d, 0x30
      8b:      	movapd	xmm0, xmmword ptr [rip] # 0x93 <dex_mod_vec2d4_independent+0x93>
		000000000000008f:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
      93:      	lea	r14, [rbp + 0x30]
      97:      	lea	r15, [rbp + 0x40]
      9b:      	nop	dword ptr [rax + rax]
      a0:      	movaps	xmm1, xmmword ptr [rbx + 2*r12 - 0x60]
      a6:      	movaps	xmmword ptr [rbp - 0x20], xmm1
      aa:      	movapd	xmm2, xmmword ptr [rbx + 2*r12 - 0x50]
      b1:      	movaps	xmm1, xmmword ptr [rbx + 2*r12 - 0x40]
      b7:      	movaps	xmmword ptr [rbp + 0x10], xmm1
      bb:      	movaps	xmm1, xmmword ptr [rbx + 2*r12 - 0x30]
      c1:      	movaps	xmmword ptr [rbp], xmm1
      c5:      	movaps	xmm1, xmmword ptr [rbx + 2*r12 - 0x20]
      cb:      	movaps	xmmword ptr [rbp - 0x30], xmm1
      cf:      	movapd	xmm7, xmmword ptr [rbx + 2*r12 - 0x10]
      d6:      	movaps	xmm1, xmmword ptr [rbx + 2*r12]
      db:      	movaps	xmmword ptr [rbp + 0x20], xmm1
      df:      	movaps	xmm1, xmmword ptr [rbx + 2*r12 + 0x10]
      e5:      	movaps	xmmword ptr [rbp - 0x10], xmm1
      e9:      	movapd	xmmword ptr [rbp - 0x60], xmm7
      ee:      	movapd	xmmword ptr [rbp - 0x50], xmm2
      f3:      	divpd	xmm7, xmm2
      f7:      	movapd	xmm10, xmm7
      fc:      	andpd	xmm10, xmm0
     101:      	movapd	xmmword ptr [rbp + 0x40], xmm10
     107:      	mov	rcx, r14
     10a:      	mov	rdx, r15
     10d:      	call	0x112 <dex_mod_vec2d4_independent+0x112>
		000000000000010e:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
     112:      	movapd	xmm9, xmmword ptr [rbp - 0x30]
     118:      	divpd	xmm9, xmmword ptr [rbp - 0x20]
     11e:      	movapd	xmm0, xmmword ptr [rbp + 0x30]
     123:      	movapd	xmmword ptr [rbp - 0x40], xmm0
     128:      	movapd	xmm11, xmm9
     12d:      	andpd	xmm11, xmmword ptr [rip] # 0x136 <dex_mod_vec2d4_independent+0x136>
		0000000000000132:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
     136:      	movapd	xmmword ptr [rbp + 0x40], xmm11
     13c:      	mov	rcx, r14
     13f:      	mov	rdx, r15
     142:      	call	0x147 <dex_mod_vec2d4_independent+0x147>
		0000000000000143:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
     147:      	movapd	xmm8, xmmword ptr [rbp - 0x10]
     14d:      	divpd	xmm8, xmmword ptr [rbp]
     153:      	movapd	xmm14, xmmword ptr [rbp + 0x30]
     159:      	movapd	xmm6, xmm8
     15e:      	andpd	xmm6, xmmword ptr [rip] # 0x166 <dex_mod_vec2d4_independent+0x166>
		0000000000000162:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
     166:      	movapd	xmmword ptr [rbp + 0x40], xmm6
     16b:      	mov	rcx, r14
     16e:      	mov	rdx, r15
     171:      	call	0x176 <dex_mod_vec2d4_independent+0x176>
		0000000000000172:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
     176:      	movapd	xmm15, xmmword ptr [rbp + 0x20]
     17c:      	divpd	xmm15, xmmword ptr [rbp + 0x10]
     182:      	movapd	xmm12, xmmword ptr [rbp + 0x30]
     188:      	movapd	xmm13, xmm15
     18d:      	andpd	xmm13, xmmword ptr [rip] # 0x196 <dex_mod_vec2d4_independent+0x196>
		0000000000000192:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
     196:      	movapd	xmmword ptr [rbp + 0x40], xmm13
     19c:      	mov	rcx, r14
     19f:      	mov	rdx, r15
     1a2:      	call	0x1a7 <dex_mod_vec2d4_independent+0x1a7>
		00000000000001a3:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
     1a7:      	cmpltpd	xmm6, xmm12
     1ad:      	movapd	xmm2, xmmword ptr [rip] # 0x1b5 <dex_mod_vec2d4_independent+0x1b5>
		00000000000001b1:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
     1b5:      	andpd	xmm6, xmm2
     1b9:      	subpd	xmm12, xmm6
     1be:      	movapd	xmm1, xmmword ptr [rip] # 0x1c6 <dex_mod_vec2d4_independent+0x1c6>
		00000000000001c2:  IMAGE_REL_AMD64_REL32	__xmm@80000000000000008000000000000000
     1c6:      	andpd	xmm8, xmm1
     1cb:      	orpd	xmm12, xmm8
     1d0:      	cmpltpd	xmm11, xmm14
     1d6:      	andpd	xmm11, xmm2
     1db:      	subpd	xmm14, xmm11
     1e0:      	andpd	xmm9, xmm1
     1e5:      	orpd	xmm14, xmm9
     1ea:      	movapd	xmm3, xmmword ptr [rbp - 0x40]
     1ef:      	cmpltpd	xmm10, xmm3
     1f5:      	andpd	xmm10, xmm2
     1fa:      	subpd	xmm3, xmm10
     1ff:      	andpd	xmm7, xmm1
     203:      	orpd	xmm3, xmm7
     207:      	movapd	xmm0, xmmword ptr [rbp + 0x30]
     20c:      	cmpltpd	xmm13, xmm0
     212:      	andpd	xmm13, xmm2
     217:      	subpd	xmm0, xmm13
     21c:      	andpd	xmm15, xmm1
     221:      	orpd	xmm15, xmm0
     226:      	movapd	xmm2, xmmword ptr [rbp - 0x50]
     22b:      	mulpd	xmm2, xmm3
     22f:      	movapd	xmm3, xmmword ptr [rbp - 0x20]
     234:      	mulpd	xmm3, xmm14
     239:      	movapd	xmm4, xmmword ptr [rbp]
     23e:      	mulpd	xmm4, xmm12
     243:      	movapd	xmm0, xmmword ptr [rbp + 0x10]
     248:      	mulpd	xmm0, xmm15
     24d:      	movapd	xmm1, xmmword ptr [rbp - 0x60]
     252:      	subpd	xmm1, xmm2
     256:      	movapd	xmm2, xmmword ptr [rbp - 0x30]
     25b:      	subpd	xmm2, xmm3
     25f:      	movapd	xmm3, xmmword ptr [rbp - 0x10]
     264:      	subpd	xmm3, xmm4
     268:      	movapd	xmm4, xmmword ptr [rbp + 0x20]
     26d:      	subpd	xmm4, xmm0
     271:      	movapd	xmmword ptr [rdi + r12 - 0x30], xmm2
     278:      	movapd	xmmword ptr [rdi + r12 - 0x20], xmm1
     27f:      	movapd	xmmword ptr [rdi + r12 - 0x10], xmm4
     286:      	movapd	xmmword ptr [rdi + r12], xmm3
     28c:      	add	r12, 0x40
     290:      	dec	rsi
     293:      	movapd	xmm0, xmmword ptr [rip] # 0x29b <dex_mod_vec2d4_independent+0x29b>
		0000000000000297:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
     29b:      	jne	0xa0 <dex_mod_vec2d4_independent+0xa0>
     2a1:      	movaps	xmm6, xmmword ptr [rbp + 0x60]
     2a5:      	movaps	xmm7, xmmword ptr [rbp + 0x70]
     2a9:      	movaps	xmm8, xmmword ptr [rbp + 0x80]
     2b1:      	movaps	xmm9, xmmword ptr [rbp + 0x90]
     2b9:      	movaps	xmm10, xmmword ptr [rbp + 0xa0]
     2c1:      	movaps	xmm11, xmmword ptr [rbp + 0xb0]
     2c9:      	movaps	xmm12, xmmword ptr [rbp + 0xc0]
     2d1:      	movaps	xmm13, xmmword ptr [rbp + 0xd0]
     2d9:      	movaps	xmm14, xmmword ptr [rbp + 0xe0]
     2e1:      	movaps	xmm15, xmmword ptr [rbp + 0xf0]
     2e9:      	add	rsp, 0x180
     2f0:      	pop	rbx
     2f1:      	pop	rdi
     2f2:      	pop	rsi
     2f3:      	pop	r12
     2f5:      	pop	r14
     2f7:      	pop	r15
     2f9:      	pop	rbp
     2fa:      	ret
     2fb:      	nop	dword ptr [rax + rax]
0000000000000000 <dex_mod_vec2d8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xb0
       e:      	mov	rax, qword ptr [rip]    # 0x15 <dex_mod_vec2d8_independent+0x15>
		0000000000000011:  IMAGE_REL_AMD64_REL32	__security_cookie
      15:      	xor	rax, rsp
      18:      	mov	qword ptr [rsp + 0xa8], rax
      20:      	test	r8, r8
      23:      	je	0xb2 <dex_mod_vec2d8_independent+0xb2>
      29:      	mov	rsi, r8
      2c:      	mov	rdi, rdx
      2f:      	mov	rbx, rcx
      32:      	lea	r14, [rsp + 0xa7]
      3a:      	lea	r15, [rsp + 0x20]
      3f:      	nop
      40:      	lea	r8, [rbx + 0x80]
      47:      	mov	rcx, r14
      4a:      	mov	rdx, r15
      4d:      	mov	r9, rbx
      50:      	call	0x55 <dex_mod_vec2d8_independent+0x55>
		0000000000000051:  IMAGE_REL_AMD64_REL32	??$?RV?$vec2@VVec8d@@@dex@@V01@@<lambda_1>@?0??gfx@?$Fixture@Umod_spec@vecbench@@N$07@vecbench@@SA@AEBV?$tuple@V?$vec2@VVec8d@@@dex@@V12@@std@@@Z@QEBA?A?<auto>@@AEBV?$vec2@VVec8d@@@dex@@1@Z
      55:      	movaps	xmm0, xmmword ptr [rsp + 0x90]
      5d:      	movaps	xmmword ptr [rdi + 0x70], xmm0
      61:      	movaps	xmm0, xmmword ptr [rsp + 0x80]
      69:      	movaps	xmmword ptr [rdi + 0x60], xmm0
      6d:      	movaps	xmm0, xmmword ptr [rsp + 0x70]
      72:      	movaps	xmmword ptr [rdi + 0x50], xmm0
      76:      	movaps	xmm0, xmmword ptr [rsp + 0x60]
      7b:      	movaps	xmmword ptr [rdi + 0x40], xmm0
      7f:      	movaps	xmm0, xmmword ptr [rsp + 0x20]
      84:      	movaps	xmm1, xmmword ptr [rsp + 0x30]
      89:      	movaps	xmm2, xmmword ptr [rsp + 0x40]
      8e:      	movaps	xmm3, xmmword ptr [rsp + 0x50]
      93:      	movaps	xmmword ptr [rdi + 0x30], xmm3
      97:      	movaps	xmmword ptr [rdi + 0x20], xmm2
      9b:      	movaps	xmmword ptr [rdi + 0x10], xmm1
      9f:      	movaps	xmmword ptr [rdi], xmm0
      a2:      	add	rbx, 0x100
      a9:      	sub	rdi, -0x80
      ad:      	dec	rsi
      b0:      	jne	0x40 <dex_mod_vec2d8_independent+0x40>
      b2:      	mov	rcx, qword ptr [rsp + 0xa8]
      ba:      	xor	rcx, rsp
      bd:      	cmp	rcx, qword ptr [rip]    # 0xc4 <dex_mod_vec2d8_independent+0xc4>
		00000000000000c0:  IMAGE_REL_AMD64_REL32	__security_cookie
      c4:      	jne	0xd5 <dex_mod_vec2d8_independent+0xd5>
      c6:      	add	rsp, 0xb0
      cd:      	pop	rbx
      ce:      	pop	rdi
      cf:      	pop	rsi
      d0:      	pop	r14
      d2:      	pop	r15
      d4:      	ret
      d5:      	call	0xda <dex_mod_vec2d8_independent+0xda>
		00000000000000d6:  IMAGE_REL_AMD64_REL32	__security_check_cookie
      da:      	int3
0000000000000000 <dex_mod_vec2d_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x68
       d:      	movapd	xmmword ptr [rsp + 0x50], xmm9
      14:      	movapd	xmmword ptr [rsp + 0x40], xmm8
      1b:      	movapd	xmmword ptr [rsp + 0x30], xmm7
      21:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      27:      	mov	rsi, rdx
      2a:      	test	r8, r8
      2d:      	je	0x58 <dex_mod_vec2d_dependent+0x58>
      2f:      	mov	rdi, rcx
      32:      	cmp	r8, 0x1
      36:      	jne	0x65 <dex_mod_vec2d_dependent+0x65>
      38:      	movsd	xmm7, qword ptr [rip]   # 0x40 <dex_mod_vec2d_dependent+0x40>
		000000000000003c:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      40:      	xor	ebx, ebx
      42:      	mov	r14, r8
      45:      	shl	r14, 0x5
      49:      	test	r8b, 0x1
      4d:      	jne	0x10a <dex_mod_vec2d_dependent+0x10a>
      53:      	jmp	0x132 <dex_mod_vec2d_dependent+0x132>
      58:      	xorpd	xmm7, xmm7
      5c:      	xorpd	xmm6, xmm6
      60:      	jmp	0x157 <dex_mod_vec2d_dependent+0x157>
      65:      	mov	r14, r8
      68:      	mov	r15, r8
      6b:      	and	r15, -0x2
      6f:      	lea	r12, [rdi + 0x30]
      73:      	movsd	xmm6, qword ptr [rip]   # 0x7b <dex_mod_vec2d_dependent+0x7b>
		0000000000000077:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      7b:      	xor	ebx, ebx
      7d:      	movsd	xmm7, qword ptr [rip]   # 0x85 <dex_mod_vec2d_dependent+0x85>
		0000000000000081:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      85:      	nop	word ptr cs:[rax + rax]
      90:      	mulsd	xmm6, xmm7
      94:      	addsd	xmm6, qword ptr [r12 - 0x20]
      9b:      	movsd	xmm8, qword ptr [r12 - 0x30]
      a2:      	movsd	xmm9, qword ptr [r12 - 0x10]
      a9:      	movapd	xmm0, xmm6
      ad:      	divsd	xmm0, xmm8
      b2:      	call	0xb7 <dex_mod_vec2d_dependent+0xb7>
		00000000000000b3:  IMAGE_REL_AMD64_REL32	trunc
      b7:      	mulsd	xmm0, xmm8
      bc:      	subsd	xmm6, xmm0
      c0:      	mulsd	xmm6, xmm7
      c4:      	addsd	xmm6, qword ptr [r12]
      ca:      	movapd	xmm0, xmm6
      ce:      	divsd	xmm0, xmm9
      d3:      	call	0xd8 <dex_mod_vec2d_dependent+0xd8>
		00000000000000d4:  IMAGE_REL_AMD64_REL32	trunc
      d8:      	mulsd	xmm0, xmm9
      dd:      	subsd	xmm6, xmm0
      e1:      	add	rbx, 0x2
      e5:      	add	r12, 0x40
      e9:      	cmp	r15, rbx
      ec:      	jne	0x90 <dex_mod_vec2d_dependent+0x90>
      ee:      	movsd	xmm7, qword ptr [rip]   # 0xf6 <dex_mod_vec2d_dependent+0xf6>
		00000000000000f2:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      f6:      	mulsd	xmm7, xmm6
      fa:      	mov	r8, r14
      fd:      	mov	r14, r8
     100:      	shl	r14, 0x5
     104:      	test	r8b, 0x1
     108:      	je	0x132 <dex_mod_vec2d_dependent+0x132>
     10a:      	shl	rbx, 0x5
     10e:      	movsd	xmm6, qword ptr [rdi + rbx]
     113:      	addsd	xmm7, qword ptr [rdi + rbx + 0x10]
     119:      	movapd	xmm0, xmm7
     11d:      	divsd	xmm0, xmm6
     121:      	call	0x126 <dex_mod_vec2d_dependent+0x126>
		0000000000000122:  IMAGE_REL_AMD64_REL32	trunc
     126:      	mulsd	xmm0, xmm6
     12a:      	subsd	xmm7, xmm0
     12e:      	movapd	xmm6, xmm7
     132:      	movsd	xmm8, qword ptr [rdi + r14 - 0x18]
     139:      	movsd	xmm7, qword ptr [rdi + r14 - 0x8]
     140:      	movapd	xmm0, xmm7
     144:      	divsd	xmm0, xmm8
     149:      	call	0x14e <dex_mod_vec2d_dependent+0x14e>
		000000000000014a:  IMAGE_REL_AMD64_REL32	trunc
     14e:      	mulsd	xmm0, xmm8
     153:      	subsd	xmm7, xmm0
     157:      	movsd	qword ptr [rsi], xmm6
     15b:      	movsd	qword ptr [rsi + 0x8], xmm7
     160:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     165:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     16a:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     170:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     176:      	add	rsp, 0x68
     17a:      	pop	rbx
     17b:      	pop	rdi
     17c:      	pop	rsi
     17d:      	pop	r12
     17f:      	pop	r14
     181:      	pop	r15
     183:      	ret
0000000000000000 <dex_mod_vec2d_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x98
      10:      	movapd	xmmword ptr [rsp + 0x80], xmm12
      1a:      	movapd	xmmword ptr [rsp + 0x70], xmm11
      21:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      27:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      2d:      	movapd	xmmword ptr [rsp + 0x40], xmm8
      34:      	movapd	xmmword ptr [rsp + 0x30], xmm7
      3a:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      40:      	test	r8, r8
      43:      	je	0xde <dex_mod_vec2d_independent+0xde>
      49:      	mov	rsi, r8
      4c:      	mov	rdi, rdx
      4f:      	mov	rbx, rcx
      52:      	cmp	r8, 0x1
      56:      	je	0x80 <dex_mod_vec2d_independent+0x80>
      58:      	mov	rax, rsi
      5b:      	shl	rax, 0x4
      5f:      	add	rax, rdi
      62:      	mov	rcx, rsi
      65:      	shl	rcx, 0x5
      69:      	add	rcx, rbx
      6c:      	cmp	rdi, rcx
      6f:      	setb	cl
      72:      	cmp	rbx, rax
      75:      	setb	al
      78:      	test	cl, al
      7a:      	je	0x11a <dex_mod_vec2d_independent+0x11a>
      80:      	xor	r14d, r14d
      83:      	sub	rsi, r14
      86:      	shl	r14, 0x4
      8a:      	nop	word ptr [rax + rax]
      90:      	movupd	xmm8, xmmword ptr [rbx + 2*r14]
      96:      	movupd	xmm9, xmmword ptr [rbx + 2*r14 + 0x10]
      9d:      	movapd	xmm6, xmm9
      a2:      	divpd	xmm6, xmm8
      a7:      	movapd	xmm0, xmm6
      ab:      	call	0xb0 <dex_mod_vec2d_independent+0xb0>
		00000000000000ac:  IMAGE_REL_AMD64_REL32	trunc
      b0:      	movapd	xmm7, xmm0
      b4:      	unpckhpd	xmm6, xmm6              # xmm6 = xmm6[1,1]
      b8:      	movapd	xmm0, xmm6
      bc:      	call	0xc1 <dex_mod_vec2d_independent+0xc1>
		00000000000000bd:  IMAGE_REL_AMD64_REL32	trunc
      c1:      	unpcklpd	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0]
      c5:      	mulpd	xmm7, xmm8
      ca:      	subpd	xmm9, xmm7
      cf:      	movupd	xmmword ptr [rdi + r14], xmm9
      d5:      	add	r14, 0x10
      d9:      	dec	rsi
      dc:      	jne	0x90 <dex_mod_vec2d_independent+0x90>
      de:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      e3:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      e8:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      ee:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
      f4:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
      fa:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     100:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     109:      	add	rsp, 0x98
     110:      	pop	rbx
     111:      	pop	rdi
     112:      	pop	rsi
     113:      	pop	r12
     115:      	pop	r14
     117:      	pop	r15
     119:      	ret
     11a:      	mov	r14, rsi
     11d:      	and	r14, -0x2
     121:      	xor	r15d, r15d
     124:      	mov	r12, r14
     127:      	nop	word ptr [rax + rax]
     130:      	movsd	xmm12, qword ptr [rbx + 2*r15]
     136:      	movsd	xmm11, qword ptr [rbx + 2*r15 + 0x8]
     13d:      	movsd	xmm9, qword ptr [rbx + 2*r15 + 0x10]
     144:      	movsd	xmm10, qword ptr [rbx + 2*r15 + 0x18]
     14b:      	movhpd	xmm12, qword ptr [rbx + 2*r15 + 0x20] # xmm12 = xmm12[0],mem[0]
     152:      	movhpd	xmm11, qword ptr [rbx + 2*r15 + 0x28] # xmm11 = xmm11[0],mem[0]
     159:      	movhpd	xmm9, qword ptr [rbx + 2*r15 + 0x30] # xmm9 = xmm9[0],mem[0]
     160:      	movhpd	xmm10, qword ptr [rbx + 2*r15 + 0x38] # xmm10 = xmm10[0],mem[0]
     167:      	movapd	xmm6, xmm9
     16c:      	divpd	xmm6, xmm12
     171:      	movapd	xmm7, xmm10
     176:      	divpd	xmm7, xmm11
     17b:      	movapd	xmm0, xmm6
     17f:      	call	0x184 <dex_mod_vec2d_independent+0x184>
		0000000000000180:  IMAGE_REL_AMD64_REL32	trunc
     184:      	movapd	xmm8, xmm0
     189:      	unpckhpd	xmm6, xmm6              # xmm6 = xmm6[1,1]
     18d:      	movapd	xmm0, xmm6
     191:      	call	0x196 <dex_mod_vec2d_independent+0x196>
		0000000000000192:  IMAGE_REL_AMD64_REL32	trunc
     196:      	unpcklpd	xmm8, xmm0              # xmm8 = xmm8[0],xmm0[0]
     19b:      	movapd	xmm0, xmm7
     19f:      	call	0x1a4 <dex_mod_vec2d_independent+0x1a4>
		00000000000001a0:  IMAGE_REL_AMD64_REL32	trunc
     1a4:      	movapd	xmm6, xmm0
     1a8:      	unpckhpd	xmm7, xmm7              # xmm7 = xmm7[1,1]
     1ac:      	movapd	xmm0, xmm7
     1b0:      	call	0x1b5 <dex_mod_vec2d_independent+0x1b5>
		00000000000001b1:  IMAGE_REL_AMD64_REL32	trunc
     1b5:      	unpcklpd	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0]
     1b9:      	mulpd	xmm8, xmm12
     1be:      	mulpd	xmm6, xmm11
     1c3:      	subpd	xmm9, xmm8
     1c8:      	subpd	xmm10, xmm6
     1cd:      	movapd	xmm0, xmm9
     1d2:      	unpcklpd	xmm0, xmm10             # xmm0 = xmm0[0],xmm10[0]
     1d7:      	movhlps	xmm10, xmm9             # xmm10 = xmm9[1],xmm10[1]
     1db:      	movups	xmmword ptr [rdi + r15 + 0x10], xmm10
     1e1:      	movupd	xmmword ptr [rdi + r15], xmm0
     1e7:      	add	r15, 0x20
     1eb:      	add	r12, -0x2
     1ef:      	jne	0x130 <dex_mod_vec2d_independent+0x130>
     1f5:      	cmp	rsi, r14
     1f8:      	je	0xde <dex_mod_vec2d_independent+0xde>
     1fe:      	jmp	0x83 <dex_mod_vec2d_independent+0x83>
0000000000000000 <dex_mod_vec2f4_independent>:
       0:      	sub	rsp, 0x38
       4:      	movaps	xmmword ptr [rsp + 0x20], xmm8
       a:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       f:      	movaps	xmmword ptr [rsp], xmm6
      13:      	test	r8, r8
      16:      	je	0x99 <dex_mod_vec2f4_independent+0x99>
      1c:      	mov	eax, 0x10
      21:      	movdqa	xmm0, xmmword ptr [rip] # 0x29 <dex_mod_vec2f4_independent+0x29>
		0000000000000025:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      29:      	nop	dword ptr [rax]
      30:      	movaps	xmm3, xmmword ptr [rcx + 2*rax - 0x20]
      35:      	movaps	xmm4, xmmword ptr [rcx + 2*rax - 0x10]
      3a:      	movaps	xmm1, xmmword ptr [rcx + 2*rax]
      3e:      	movaps	xmm2, xmmword ptr [rcx + 2*rax + 0x10]
      43:      	movaps	xmm5, xmm1
      46:      	divps	xmm5, xmm3
      49:      	movaps	xmm6, xmm2
      4c:      	divps	xmm6, xmm4
      4f:      	cvttps2dq	xmm7, xmm5
      53:      	cvtdq2ps	xmm8, xmm7
      57:      	pcmpeqd	xmm7, xmm0
      5b:      	andps	xmm5, xmm7
      5e:      	andnps	xmm7, xmm8
      62:      	orps	xmm7, xmm5
      65:      	cvttps2dq	xmm5, xmm6
      69:      	cvtdq2ps	xmm8, xmm5
      6d:      	pcmpeqd	xmm5, xmm0
      71:      	andps	xmm6, xmm5
      74:      	andnps	xmm5, xmm8
      78:      	orps	xmm5, xmm6
      7b:      	mulps	xmm7, xmm3
      7e:      	mulps	xmm5, xmm4
      81:      	subps	xmm1, xmm7
      84:      	subps	xmm2, xmm5
      87:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm1
      8c:      	movaps	xmmword ptr [rdx + rax], xmm2
      90:      	add	rax, 0x20
      94:      	dec	r8
      97:      	jne	0x30 <dex_mod_vec2f4_independent+0x30>
      99:      	movaps	xmm6, xmmword ptr [rsp]
      9d:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      a2:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
      a8:      	add	rsp, 0x38
      ac:      	ret
0000000000000000 <dex_mod_vec2f8_independent>:
       0:      	sub	rsp, 0x98
       7:      	movaps	xmmword ptr [rsp + 0x80], xmm14
      10:      	movaps	xmmword ptr [rsp + 0x70], xmm13
      16:      	movaps	xmmword ptr [rsp + 0x60], xmm12
      1c:      	movaps	xmmword ptr [rsp + 0x50], xmm11
      22:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      28:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      2e:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      34:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      39:      	movaps	xmmword ptr [rsp], xmm6
      3d:      	test	r8, r8
      40:      	je	0x150 <dex_mod_vec2f8_independent+0x150>
      46:      	mov	eax, 0x30
      4b:      	movdqa	xmm0, xmmword ptr [rip] # 0x53 <dex_mod_vec2f8_independent+0x53>
		000000000000004f:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      53:      	nop	word ptr cs:[rax + rax]
      60:      	movaps	xmm6, xmmword ptr [rcx + 2*rax - 0x60]
      65:      	movaps	xmm8, xmmword ptr [rcx + 2*rax - 0x50]
      6b:      	movaps	xmm5, xmmword ptr [rcx + 2*rax - 0x40]
      70:      	movaps	xmm7, xmmword ptr [rcx + 2*rax - 0x30]
      75:      	movaps	xmm2, xmmword ptr [rcx + 2*rax - 0x20]
      7a:      	movaps	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      7f:      	movaps	xmm4, xmmword ptr [rcx + 2*rax]
      83:      	movaps	xmm3, xmmword ptr [rcx + 2*rax + 0x10]
      88:      	movaps	xmm10, xmm1
      8c:      	divps	xmm10, xmm8
      90:      	movaps	xmm12, xmm2
      94:      	divps	xmm12, xmm6
      98:      	movaps	xmm13, xmm3
      9c:      	divps	xmm13, xmm7
      a0:      	movaps	xmm11, xmm4
      a4:      	divps	xmm11, xmm5
      a8:      	cvttps2dq	xmm9, xmm10
      ad:      	cvtdq2ps	xmm14, xmm9
      b1:      	pcmpeqd	xmm9, xmm0
      b6:      	andps	xmm10, xmm9
      ba:      	andnps	xmm9, xmm14
      be:      	orps	xmm9, xmm10
      c2:      	cvttps2dq	xmm10, xmm12
      c7:      	cvtdq2ps	xmm14, xmm10
      cb:      	pcmpeqd	xmm10, xmm0
      d0:      	andps	xmm12, xmm10
      d4:      	andnps	xmm10, xmm14
      d8:      	orps	xmm10, xmm12
      dc:      	cvttps2dq	xmm12, xmm13
      e1:      	cvtdq2ps	xmm14, xmm12
      e5:      	pcmpeqd	xmm12, xmm0
      ea:      	andps	xmm13, xmm12
      ee:      	andnps	xmm12, xmm14
      f2:      	orps	xmm12, xmm13
      f6:      	cvttps2dq	xmm13, xmm11
      fb:      	cvtdq2ps	xmm14, xmm13
      ff:      	pcmpeqd	xmm13, xmm0
     104:      	andps	xmm11, xmm13
     108:      	andnps	xmm13, xmm14
     10c:      	orps	xmm13, xmm11
     110:      	mulps	xmm9, xmm8
     114:      	mulps	xmm10, xmm6
     118:      	mulps	xmm12, xmm7
     11c:      	mulps	xmm13, xmm5
     120:      	subps	xmm1, xmm9
     124:      	subps	xmm2, xmm10
     128:      	subps	xmm3, xmm12
     12c:      	subps	xmm4, xmm13
     130:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm2
     135:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm1
     13a:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm4
     13f:      	movaps	xmmword ptr [rdx + rax], xmm3
     143:      	add	rax, 0x40
     147:      	dec	r8
     14a:      	jne	0x60 <dex_mod_vec2f8_independent+0x60>
     150:      	movaps	xmm6, xmmword ptr [rsp]
     154:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     159:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     15f:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     165:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     16b:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     171:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     177:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     17d:      	movaps	xmm14, xmmword ptr [rsp + 0x80]
     186:      	add	rsp, 0x98
     18d:      	ret
0000000000000000 <dex_mod_vec2f_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x68
       d:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      13:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      19:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      1e:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      23:      	mov	rsi, rdx
      26:      	test	r8, r8
      29:      	je	0x54 <dex_mod_vec2f_dependent+0x54>
      2b:      	mov	rdi, rcx
      2e:      	cmp	r8, 0x1
      32:      	jne	0x5f <dex_mod_vec2f_dependent+0x5f>
      34:      	movss	xmm7, dword ptr [rip]   # 0x3c <dex_mod_vec2f_dependent+0x3c>
		0000000000000038:  IMAGE_REL_AMD64_REL32	__real@3b800000
      3c:      	xor	ebx, ebx
      3e:      	mov	r14, r8
      41:      	shl	r14, 0x4
      45:      	test	r8b, 0x1
      49:      	jne	0xf8 <dex_mod_vec2f_dependent+0xf8>
      4f:      	jmp	0x11e <dex_mod_vec2f_dependent+0x11e>
      54:      	xorps	xmm6, xmm6
      57:      	xorps	xmm7, xmm7
      5a:      	jmp	0x142 <dex_mod_vec2f_dependent+0x142>
      5f:      	mov	r14, r8
      62:      	mov	r15, r8
      65:      	and	r15, -0x2
      69:      	lea	r12, [rdi + 0x18]
      6d:      	movss	xmm6, dword ptr [rip]   # 0x75 <dex_mod_vec2f_dependent+0x75>
		0000000000000071:  IMAGE_REL_AMD64_REL32	__real@3e800000
      75:      	xor	ebx, ebx
      77:      	movss	xmm7, dword ptr [rip]   # 0x7f <dex_mod_vec2f_dependent+0x7f>
		000000000000007b:  IMAGE_REL_AMD64_REL32	__real@3c800000
      7f:      	nop
      80:      	mulss	xmm6, xmm7
      84:      	addss	xmm6, dword ptr [r12 - 0x10]
      8b:      	movss	xmm8, dword ptr [r12 - 0x18]
      92:      	movss	xmm9, dword ptr [r12 - 0x8]
      99:      	movaps	xmm0, xmm6
      9c:      	divss	xmm0, xmm8
      a1:      	call	0xa6 <dex_mod_vec2f_dependent+0xa6>
		00000000000000a2:  IMAGE_REL_AMD64_REL32	truncf
      a6:      	mulss	xmm0, xmm8
      ab:      	subss	xmm6, xmm0
      af:      	mulss	xmm6, xmm7
      b3:      	addss	xmm6, dword ptr [r12]
      b9:      	movaps	xmm0, xmm6
      bc:      	divss	xmm0, xmm9
      c1:      	call	0xc6 <dex_mod_vec2f_dependent+0xc6>
		00000000000000c2:  IMAGE_REL_AMD64_REL32	truncf
      c6:      	mulss	xmm0, xmm9
      cb:      	subss	xmm6, xmm0
      cf:      	add	rbx, 0x2
      d3:      	add	r12, 0x20
      d7:      	cmp	r15, rbx
      da:      	jne	0x80 <dex_mod_vec2f_dependent+0x80>
      dc:      	movss	xmm7, dword ptr [rip]   # 0xe4 <dex_mod_vec2f_dependent+0xe4>
		00000000000000e0:  IMAGE_REL_AMD64_REL32	__real@3c800000
      e4:      	mulss	xmm7, xmm6
      e8:      	mov	r8, r14
      eb:      	mov	r14, r8
      ee:      	shl	r14, 0x4
      f2:      	test	r8b, 0x1
      f6:      	je	0x11e <dex_mod_vec2f_dependent+0x11e>
      f8:      	shl	rbx, 0x4
      fc:      	movss	xmm6, dword ptr [rdi + rbx]
     101:      	addss	xmm7, dword ptr [rdi + rbx + 0x8]
     107:      	movaps	xmm0, xmm7
     10a:      	divss	xmm0, xmm6
     10e:      	call	0x113 <dex_mod_vec2f_dependent+0x113>
		000000000000010f:  IMAGE_REL_AMD64_REL32	truncf
     113:      	mulss	xmm0, xmm6
     117:      	subss	xmm7, xmm0
     11b:      	movaps	xmm6, xmm7
     11e:      	movss	xmm8, dword ptr [rdi + r14 - 0xc]
     125:      	movss	xmm7, dword ptr [rdi + r14 - 0x4]
     12c:      	movaps	xmm0, xmm7
     12f:      	divss	xmm0, xmm8
     134:      	call	0x139 <dex_mod_vec2f_dependent+0x139>
		0000000000000135:  IMAGE_REL_AMD64_REL32	truncf
     139:      	mulss	xmm0, xmm8
     13e:      	subss	xmm7, xmm0
     142:      	movss	dword ptr [rsi], xmm6
     146:      	movss	dword ptr [rsi + 0x4], xmm7
     14b:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     150:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     155:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     15b:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     161:      	add	rsp, 0x68
     165:      	pop	rbx
     166:      	pop	rdi
     167:      	pop	rsi
     168:      	pop	r12
     16a:      	pop	r14
     16c:      	pop	r15
     16e:      	ret
0000000000000000 <dex_mod_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0xa8
      10:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      19:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      22:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      28:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      2e:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      34:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      3a:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      3f:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      44:      	test	r8, r8
      47:      	je	0x2f8 <dex_mod_vec2f_independent+0x2f8>
      4d:      	mov	rsi, r8
      50:      	mov	rdi, rdx
      53:      	mov	rbx, rcx
      56:      	cmp	r8, 0x4
      5a:      	jb	0x7e <dex_mod_vec2f_independent+0x7e>
      5c:      	lea	rax, [rdi + 8*rsi]
      60:      	mov	rcx, rsi
      63:      	shl	rcx, 0x4
      67:      	add	rcx, rbx
      6a:      	cmp	rdi, rcx
      6d:      	setb	cl
      70:      	cmp	rbx, rax
      73:      	setb	al
      76:      	test	cl, al
      78:      	je	0x17c <dex_mod_vec2f_independent+0x17c>
      7e:      	xor	r14d, r14d
      81:      	mov	r15, r14
      84:      	or	r15, 0x1
      88:      	test	sil, 0x1
      8c:      	je	0xd4 <dex_mod_vec2f_independent+0xd4>
      8e:      	mov	rax, r14
      91:      	shl	rax, 0x4
      95:      	movsd	xmm8, qword ptr [rbx + rax]
      9b:      	movsd	xmm9, qword ptr [rbx + rax + 0x8]
      a2:      	movaps	xmm6, xmm9
      a6:      	divps	xmm6, xmm8
      aa:      	movaps	xmm0, xmm6
      ad:      	call	0xb2 <dex_mod_vec2f_independent+0xb2>
		00000000000000ae:  IMAGE_REL_AMD64_REL32	truncf
      b2:      	movaps	xmm7, xmm0
      b5:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
      b9:      	movaps	xmm0, xmm6
      bc:      	call	0xc1 <dex_mod_vec2f_independent+0xc1>
		00000000000000bd:  IMAGE_REL_AMD64_REL32	truncf
      c1:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
      c4:      	mulps	xmm7, xmm8
      c8:      	subps	xmm9, xmm7
      cc:      	movlps	qword ptr [rdi + 8*r14], xmm9
      d1:      	mov	r14, r15
      d4:      	cmp	rsi, r15
      d7:      	je	0x2f8 <dex_mod_vec2f_independent+0x2f8>
      dd:      	mov	rax, r14
      e0:      	shl	rax, 0x4
      e4:      	add	rbx, rax
      e7:      	add	rbx, 0x18
      eb:      	nop	dword ptr [rax + rax]
      f0:      	movsd	xmm8, qword ptr [rbx - 0x18]
      f6:      	movsd	xmm9, qword ptr [rbx - 0x10]
      fc:      	movaps	xmm6, xmm9
     100:      	divps	xmm6, xmm8
     104:      	movaps	xmm0, xmm6
     107:      	call	0x10c <dex_mod_vec2f_independent+0x10c>
		0000000000000108:  IMAGE_REL_AMD64_REL32	truncf
     10c:      	movaps	xmm7, xmm0
     10f:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     113:      	movaps	xmm0, xmm6
     116:      	call	0x11b <dex_mod_vec2f_independent+0x11b>
		0000000000000117:  IMAGE_REL_AMD64_REL32	truncf
     11b:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     11e:      	mulps	xmm7, xmm8
     122:      	subps	xmm9, xmm7
     126:      	movlps	qword ptr [rdi + 8*r14], xmm9
     12b:      	movsd	xmm8, qword ptr [rbx - 0x8]
     131:      	movsd	xmm9, qword ptr [rbx]
     136:      	movaps	xmm6, xmm9
     13a:      	divps	xmm6, xmm8
     13e:      	movaps	xmm0, xmm6
     141:      	call	0x146 <dex_mod_vec2f_independent+0x146>
		0000000000000142:  IMAGE_REL_AMD64_REL32	truncf
     146:      	movaps	xmm7, xmm0
     149:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     14d:      	movaps	xmm0, xmm6
     150:      	call	0x155 <dex_mod_vec2f_independent+0x155>
		0000000000000151:  IMAGE_REL_AMD64_REL32	truncf
     155:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     158:      	mulps	xmm7, xmm8
     15c:      	subps	xmm9, xmm7
     160:      	movlps	qword ptr [rdi + 8*r14 + 0x8], xmm9
     166:      	add	r14, 0x2
     16a:      	add	rbx, 0x20
     16e:      	cmp	rsi, r14
     171:      	jne	0xf0 <dex_mod_vec2f_independent+0xf0>
     177:      	jmp	0x2f8 <dex_mod_vec2f_independent+0x2f8>
     17c:      	mov	r14, rsi
     17f:      	and	r14, -0x4
     183:      	lea	r15, [rbx + 0x3c]
     187:      	xor	r12d, r12d
     18a:      	nop	word ptr [rax + rax]
     190:      	movss	xmm0, dword ptr [r15 - 0xc]
     196:      	movss	xmm1, dword ptr [r15 - 0x1c]
     19c:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     19f:      	movss	xmm0, dword ptr [r15 - 0x2c]
     1a5:      	movss	xmm12, dword ptr [r15 - 0x3c]
     1ab:      	unpcklps	xmm12, xmm0             # xmm12 = xmm12[0],xmm0[0],xmm12[1],xmm0[1]
     1af:      	movlhps	xmm12, xmm1             # xmm12 = xmm12[0],xmm1[0]
     1b3:      	movss	xmm13, dword ptr [r15 - 0x38]
     1b9:      	movss	xmm10, dword ptr [r15 - 0x34]
     1bf:      	movss	xmm11, dword ptr [r15 - 0x30]
     1c5:      	movss	xmm0, dword ptr [r15 - 0x8]
     1cb:      	movss	xmm1, dword ptr [r15 - 0x18]
     1d1:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     1d4:      	movss	xmm0, dword ptr [r15 - 0x28]
     1da:      	unpcklps	xmm13, xmm0             # xmm13 = xmm13[0],xmm0[0],xmm13[1],xmm0[1]
     1de:      	movlhps	xmm13, xmm1             # xmm13 = xmm13[0],xmm1[0]
     1e2:      	movss	xmm0, dword ptr [r15 - 0x4]
     1e8:      	movss	xmm1, dword ptr [r15 - 0x14]
     1ee:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     1f1:      	movss	xmm0, dword ptr [r15 - 0x24]
     1f7:      	unpcklps	xmm10, xmm0             # xmm10 = xmm10[0],xmm0[0],xmm10[1],xmm0[1]
     1fb:      	movlhps	xmm10, xmm1             # xmm10 = xmm10[0],xmm1[0]
     1ff:      	movss	xmm0, dword ptr [r15]
     204:      	movss	xmm1, dword ptr [r15 - 0x10]
     20a:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     20d:      	movss	xmm0, dword ptr [r15 - 0x20]
     213:      	unpcklps	xmm11, xmm0             # xmm11 = xmm11[0],xmm0[0],xmm11[1],xmm0[1]
     217:      	movlhps	xmm11, xmm1             # xmm11 = xmm11[0],xmm1[0]
     21b:      	movaps	xmm8, xmm10
     21f:      	divps	xmm8, xmm12
     223:      	movaps	xmm6, xmm11
     227:      	divps	xmm6, xmm13
     22b:      	movaps	xmm0, xmm8
     22f:      	shufps	xmm0, xmm8, 0xff        # xmm0 = xmm0[3,3],xmm8[3,3]
     234:      	call	0x239 <dex_mod_vec2f_independent+0x239>
		0000000000000235:  IMAGE_REL_AMD64_REL32	truncf
     239:      	movaps	xmm7, xmm0
     23c:      	movaps	xmm0, xmm8
     240:      	unpckhpd	xmm0, xmm8              # xmm0 = xmm0[1],xmm8[1]
     245:      	call	0x24a <dex_mod_vec2f_independent+0x24a>
		0000000000000246:  IMAGE_REL_AMD64_REL32	truncf
     24a:      	movaps	xmm9, xmm0
     24e:      	unpcklps	xmm9, xmm7              # xmm9 = xmm9[0],xmm7[0],xmm9[1],xmm7[1]
     252:      	movaps	xmm0, xmm8
     256:      	call	0x25b <dex_mod_vec2f_independent+0x25b>
		0000000000000257:  IMAGE_REL_AMD64_REL32	truncf
     25b:      	movaps	xmm7, xmm0
     25e:      	shufps	xmm8, xmm8, 0x55        # xmm8 = xmm8[1,1,1,1]
     263:      	movaps	xmm0, xmm8
     267:      	call	0x26c <dex_mod_vec2f_independent+0x26c>
		0000000000000268:  IMAGE_REL_AMD64_REL32	truncf
     26c:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     26f:      	movlhps	xmm7, xmm9              # xmm7 = xmm7[0],xmm9[0]
     273:      	movaps	xmm0, xmm6
     276:      	shufps	xmm0, xmm6, 0xff        # xmm0 = xmm0[3,3],xmm6[3,3]
     27a:      	call	0x27f <dex_mod_vec2f_independent+0x27f>
		000000000000027b:  IMAGE_REL_AMD64_REL32	truncf
     27f:      	movaps	xmm8, xmm0
     283:      	movaps	xmm0, xmm6
     286:      	unpckhpd	xmm0, xmm6              # xmm0 = xmm0[1],xmm6[1]
     28a:      	call	0x28f <dex_mod_vec2f_independent+0x28f>
		000000000000028b:  IMAGE_REL_AMD64_REL32	truncf
     28f:      	movaps	xmm9, xmm0
     293:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     297:      	movaps	xmm0, xmm6
     29a:      	call	0x29f <dex_mod_vec2f_independent+0x29f>
		000000000000029b:  IMAGE_REL_AMD64_REL32	truncf
     29f:      	movaps	xmm8, xmm0
     2a3:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     2a7:      	movaps	xmm0, xmm6
     2aa:      	call	0x2af <dex_mod_vec2f_independent+0x2af>
		00000000000002ab:  IMAGE_REL_AMD64_REL32	truncf
     2af:      	unpcklps	xmm8, xmm0              # xmm8 = xmm8[0],xmm0[0],xmm8[1],xmm0[1]
     2b3:      	movlhps	xmm8, xmm9              # xmm8 = xmm8[0],xmm9[0]
     2b7:      	mulps	xmm7, xmm12
     2bb:      	mulps	xmm8, xmm13
     2bf:      	subps	xmm10, xmm7
     2c3:      	subps	xmm11, xmm8
     2c7:      	movaps	xmm0, xmm10
     2cb:      	unpcklps	xmm0, xmm11             # xmm0 = xmm0[0],xmm11[0],xmm0[1],xmm11[1]
     2cf:      	unpckhps	xmm10, xmm11            # xmm10 = xmm10[2],xmm11[2],xmm10[3],xmm11[3]
     2d3:      	movups	xmmword ptr [rdi + 8*r12 + 0x10], xmm10
     2d9:      	movups	xmmword ptr [rdi + 8*r12], xmm0
     2de:      	add	r12, 0x4
     2e2:      	add	r15, 0x40
     2e6:      	cmp	r14, r12
     2e9:      	jne	0x190 <dex_mod_vec2f_independent+0x190>
     2ef:      	cmp	rsi, r14
     2f2:      	jne	0x81 <dex_mod_vec2f_independent+0x81>
     2f8:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     2fd:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     302:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     308:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     30e:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     314:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     31a:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     323:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     32c:      	add	rsp, 0xa8
     333:      	pop	rbx
     334:      	pop	rdi
     335:      	pop	rsi
     336:      	pop	r12
     338:      	pop	r14
     33a:      	pop	r15
     33c:      	ret
0000000000000000 <dex_normalized_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x6b <dex_normalized_vec2d2_independent+0x6b>
       5:      	mov	eax, 0x10
       a:      	movapd	xmm0, xmmword ptr [rip] # 0x12 <dex_normalized_vec2d2_independent+0x12>
		000000000000000e:  IMAGE_REL_AMD64_REL32	__xmm@3cb00000000000003cb0000000000000
      12:      	movapd	xmm1, xmmword ptr [rip] # 0x1a <dex_normalized_vec2d2_independent+0x1a>
		0000000000000016:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      1a:      	nop	word ptr [rax + rax]
      20:      	movapd	xmm2, xmmword ptr [rcx + rax - 0x10]
      26:      	movapd	xmm3, xmmword ptr [rcx + rax]
      2b:      	movapd	xmm4, xmm3
      2f:      	mulpd	xmm4, xmm3
      33:      	movapd	xmm5, xmm2
      37:      	mulpd	xmm5, xmm2
      3b:      	addpd	xmm5, xmm4
      3f:      	sqrtpd	xmm4, xmm5
      43:      	addpd	xmm4, xmm0
      47:      	movapd	xmm5, xmm1
      4b:      	divpd	xmm5, xmm4
      4f:      	mulpd	xmm2, xmm5
      53:      	mulpd	xmm5, xmm3
      57:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm2
      5d:      	movapd	xmmword ptr [rdx + rax], xmm5
      62:      	add	rax, 0x20
      66:      	dec	r8
      69:      	jne	0x20 <dex_normalized_vec2d2_independent+0x20>
      6b:      	ret
0000000000000000 <dex_normalized_vec2d4_independent>:
       0:      	sub	rsp, 0x38
       4:      	movapd	xmmword ptr [rsp + 0x20], xmm8
       b:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      11:      	movapd	xmmword ptr [rsp], xmm6
      16:      	test	r8, r8
      19:      	je	0xdc <dex_normalized_vec2d4_independent+0xdc>
      1f:      	mov	eax, 0x30
      24:      	movapd	xmm0, xmmword ptr [rip] # 0x2c <dex_normalized_vec2d4_independent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__xmm@3cb00000000000003cb0000000000000
      2c:      	movapd	xmm1, xmmword ptr [rip] # 0x34 <dex_normalized_vec2d4_independent+0x34>
		0000000000000030:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      34:      	nop	word ptr cs:[rax + rax]
      40:      	movapd	xmm3, xmmword ptr [rcx + rax - 0x30]
      46:      	movapd	xmm2, xmmword ptr [rcx + rax - 0x20]
      4c:      	movapd	xmm4, xmmword ptr [rcx + rax - 0x10]
      52:      	movapd	xmm5, xmmword ptr [rcx + rax]
      57:      	movapd	xmm6, xmm5
      5b:      	mulpd	xmm6, xmm5
      5f:      	movapd	xmm7, xmm4
      63:      	mulpd	xmm7, xmm4
      67:      	movapd	xmm8, xmm2
      6c:      	mulpd	xmm8, xmm2
      71:      	addpd	xmm8, xmm6
      76:      	movapd	xmm6, xmm3
      7a:      	mulpd	xmm6, xmm3
      7e:      	addpd	xmm6, xmm7
      82:      	sqrtpd	xmm7, xmm8
      87:      	sqrtpd	xmm6, xmm6
      8b:      	addpd	xmm7, xmm0
      8f:      	addpd	xmm6, xmm0
      93:      	movapd	xmm8, xmm1
      98:      	divpd	xmm8, xmm7
      9d:      	movapd	xmm7, xmm1
      a1:      	divpd	xmm7, xmm6
      a5:      	mulpd	xmm2, xmm8
      aa:      	mulpd	xmm3, xmm7
      ae:      	mulpd	xmm8, xmm5
      b3:      	mulpd	xmm7, xmm4
      b7:      	movapd	xmmword ptr [rdx + rax - 0x30], xmm3
      bd:      	movapd	xmmword ptr [rdx + rax - 0x20], xmm2
      c3:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm7
      c9:      	movapd	xmmword ptr [rdx + rax], xmm8
      cf:      	add	rax, 0x40
      d3:      	dec	r8
      d6:      	jne	0x40 <dex_normalized_vec2d4_independent+0x40>
      dc:      	movaps	xmm6, xmmword ptr [rsp]
      e0:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      e5:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
      eb:      	add	rsp, 0x38
      ef:      	ret
0000000000000000 <dex_normalized_vec2d8_independent>:
       0:      	sub	rsp, 0x98
       7:      	movapd	xmmword ptr [rsp + 0x80], xmm14
      11:      	movapd	xmmword ptr [rsp + 0x70], xmm13
      18:      	movapd	xmmword ptr [rsp + 0x60], xmm12
      1f:      	movapd	xmmword ptr [rsp + 0x50], xmm11
      26:      	movapd	xmmword ptr [rsp + 0x40], xmm10
      2d:      	movapd	xmmword ptr [rsp + 0x30], xmm9
      34:      	movapd	xmmword ptr [rsp + 0x20], xmm8
      3b:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      41:      	movapd	xmmword ptr [rsp], xmm6
      46:      	test	r8, r8
      49:      	je	0x1bd <dex_normalized_vec2d8_independent+0x1bd>
      4f:      	mov	eax, 0x70
      54:      	movapd	xmm0, xmmword ptr [rip] # 0x5c <dex_normalized_vec2d8_independent+0x5c>
		0000000000000058:  IMAGE_REL_AMD64_REL32	__xmm@3cb00000000000003cb0000000000000
      5c:      	movapd	xmm1, xmmword ptr [rip] # 0x64 <dex_normalized_vec2d8_independent+0x64>
		0000000000000060:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      64:      	nop	word ptr cs:[rax + rax]
      70:      	movapd	xmm5, xmmword ptr [rcx + rax - 0x70]
      76:      	movapd	xmm4, xmmword ptr [rcx + rax - 0x60]
      7c:      	movapd	xmm3, xmmword ptr [rcx + rax - 0x50]
      82:      	movapd	xmm2, xmmword ptr [rcx + rax - 0x40]
      88:      	movapd	xmm6, xmmword ptr [rcx + rax - 0x30]
      8e:      	movapd	xmm7, xmmword ptr [rcx + rax - 0x20]
      94:      	movapd	xmm8, xmmword ptr [rcx + rax - 0x10]
      9b:      	movapd	xmm9, xmmword ptr [rcx + rax]
      a1:      	movapd	xmm10, xmm9
      a6:      	mulpd	xmm10, xmm9
      ab:      	movapd	xmm11, xmm8
      b0:      	mulpd	xmm11, xmm8
      b5:      	movapd	xmm12, xmm7
      ba:      	mulpd	xmm12, xmm7
      bf:      	movapd	xmm13, xmm6
      c4:      	mulpd	xmm13, xmm6
      c9:      	movapd	xmm14, xmm2
      ce:      	mulpd	xmm14, xmm2
      d3:      	addpd	xmm14, xmm10
      d8:      	movapd	xmm10, xmm3
      dd:      	mulpd	xmm10, xmm3
      e2:      	addpd	xmm10, xmm11
      e7:      	movapd	xmm11, xmm4
      ec:      	mulpd	xmm11, xmm4
      f1:      	addpd	xmm11, xmm12
      f6:      	movapd	xmm12, xmm5
      fb:      	mulpd	xmm12, xmm5
     100:      	addpd	xmm12, xmm13
     105:      	sqrtpd	xmm13, xmm14
     10a:      	sqrtpd	xmm10, xmm10
     10f:      	sqrtpd	xmm11, xmm11
     114:      	sqrtpd	xmm12, xmm12
     119:      	addpd	xmm13, xmm0
     11e:      	addpd	xmm10, xmm0
     123:      	addpd	xmm11, xmm0
     128:      	addpd	xmm12, xmm0
     12d:      	movapd	xmm14, xmm1
     132:      	divpd	xmm14, xmm13
     137:      	movapd	xmm13, xmm1
     13c:      	divpd	xmm13, xmm10
     141:      	movapd	xmm10, xmm1
     146:      	divpd	xmm10, xmm11
     14b:      	movapd	xmm11, xmm1
     150:      	divpd	xmm11, xmm12
     155:      	mulpd	xmm2, xmm14
     15a:      	mulpd	xmm3, xmm13
     15f:      	mulpd	xmm4, xmm10
     164:      	mulpd	xmm5, xmm11
     169:      	mulpd	xmm14, xmm9
     16e:      	mulpd	xmm13, xmm8
     173:      	mulpd	xmm10, xmm7
     178:      	mulpd	xmm11, xmm6
     17d:      	movapd	xmmword ptr [rdx + rax - 0x70], xmm5
     183:      	movapd	xmmword ptr [rdx + rax - 0x60], xmm4
     189:      	movapd	xmmword ptr [rdx + rax - 0x50], xmm3
     18f:      	movapd	xmmword ptr [rdx + rax - 0x40], xmm2
     195:      	movapd	xmmword ptr [rdx + rax - 0x30], xmm11
     19c:      	movapd	xmmword ptr [rdx + rax - 0x20], xmm10
     1a3:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm13
     1aa:      	movapd	xmmword ptr [rdx + rax], xmm14
     1b0:      	sub	rax, -0x80
     1b4:      	dec	r8
     1b7:      	jne	0x70 <dex_normalized_vec2d8_independent+0x70>
     1bd:      	movaps	xmm6, xmmword ptr [rsp]
     1c1:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     1c6:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     1cc:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     1d2:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     1d8:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     1de:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     1e4:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     1ea:      	movaps	xmm14, xmmword ptr [rsp + 0x80]
     1f3:      	add	rsp, 0x98
     1fa:      	ret
0000000000000000 <dex_normalized_vec2d_dependent>:
       0:      	sub	rsp, 0x18
       4:      	movapd	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0x2d <dex_normalized_vec2d_dependent+0x2d>
       e:      	cmp	r8, 0x1
      12:      	jne	0x3a <dex_normalized_vec2d_dependent+0x3a>
      14:      	movsd	xmm2, qword ptr [rip]   # 0x1c <dex_normalized_vec2d_dependent+0x1c>
		0000000000000018:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      1c:      	xor	eax, eax
      1e:      	test	r8b, 0x1
      22:      	jne	0x100 <dex_normalized_vec2d_dependent+0x100>
      28:      	jmp	0x146 <dex_normalized_vec2d_dependent+0x146>
      2d:      	xorpd	xmm0, xmm0
      31:      	xorpd	xmm1, xmm1
      35:      	jmp	0x14a <dex_normalized_vec2d_dependent+0x14a>
      3a:      	mov	r9, r8
      3d:      	and	r9, -0x2
      41:      	lea	r10, [rcx + 0x18]
      45:      	movsd	xmm1, qword ptr [rip]   # 0x4d <dex_normalized_vec2d_dependent+0x4d>
		0000000000000049:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      4d:      	xor	eax, eax
      4f:      	movsd	xmm2, qword ptr [rip]   # 0x57 <dex_normalized_vec2d_dependent+0x57>
		0000000000000053:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      57:      	movsd	xmm3, qword ptr [rip]   # 0x5f <dex_normalized_vec2d_dependent+0x5f>
		000000000000005b:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      5f:      	movsd	xmm4, qword ptr [rip]   # 0x67 <dex_normalized_vec2d_dependent+0x67>
		0000000000000063:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      67:      	nop	word ptr [rax + rax]
      70:      	mulsd	xmm1, xmm2
      74:      	addsd	xmm1, qword ptr [r10 - 0x18]
      7a:      	movapd	xmm5, xmm1
      7e:      	mulsd	xmm5, xmm1
      82:      	movsd	xmm6, qword ptr [r10 - 0x10]
      88:      	movsd	xmm0, qword ptr [r10]
      8d:      	mulsd	xmm6, xmm6
      91:      	addsd	xmm6, xmm5
      95:      	xorps	xmm5, xmm5
      98:      	sqrtsd	xmm5, xmm6
      9c:      	addsd	xmm5, xmm3
      a0:      	movapd	xmm6, xmm4
      a4:      	divsd	xmm6, xmm5
      a8:      	mulsd	xmm6, xmm1
      ac:      	mulsd	xmm6, xmm2
      b0:      	addsd	xmm6, qword ptr [r10 - 0x8]
      b6:      	movapd	xmm1, xmm6
      ba:      	mulsd	xmm6, xmm6
      be:      	movapd	xmm5, xmm0
      c2:      	mulsd	xmm5, xmm0
      c6:      	addsd	xmm5, xmm6
      ca:      	xorps	xmm6, xmm6
      cd:      	sqrtsd	xmm6, xmm5
      d1:      	addsd	xmm6, xmm3
      d5:      	movapd	xmm5, xmm4
      d9:      	divsd	xmm5, xmm6
      dd:      	mulsd	xmm1, xmm5
      e1:      	add	rax, 0x2
      e5:      	add	r10, 0x20
      e9:      	cmp	r9, rax
      ec:      	jne	0x70 <dex_normalized_vec2d_dependent+0x70>
      ee:      	movsd	xmm2, qword ptr [rip]   # 0xf6 <dex_normalized_vec2d_dependent+0xf6>
		00000000000000f2:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      f6:      	mulsd	xmm2, xmm1
      fa:      	test	r8b, 0x1
      fe:      	je	0x146 <dex_normalized_vec2d_dependent+0x146>
     100:      	shl	rax, 0x4
     104:      	movsd	xmm0, qword ptr [rcx + rax + 0x8]
     10a:      	addsd	xmm2, qword ptr [rcx + rax]
     10f:      	movapd	xmm1, xmm2
     113:      	mulsd	xmm1, xmm2
     117:      	movapd	xmm3, xmm0
     11b:      	mulsd	xmm3, xmm0
     11f:      	addsd	xmm3, xmm1
     123:      	xorps	xmm1, xmm1
     126:      	sqrtsd	xmm1, xmm3
     12a:      	addsd	xmm1, qword ptr [rip]   # 0x132 <dex_normalized_vec2d_dependent+0x132>
		000000000000012e:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
     132:      	movsd	xmm5, qword ptr [rip]   # 0x13a <dex_normalized_vec2d_dependent+0x13a>
		0000000000000136:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     13a:      	divsd	xmm5, xmm1
     13e:      	mulsd	xmm2, xmm5
     142:      	movapd	xmm1, xmm2
     146:      	mulsd	xmm0, xmm5
     14a:      	movsd	qword ptr [rdx], xmm1
     14e:      	movsd	qword ptr [rdx + 0x8], xmm0
     153:      	movaps	xmm6, xmmword ptr [rsp]
     157:      	add	rsp, 0x18
     15b:      	ret
0000000000000000 <dex_normalized_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x92 <dex_normalized_vec2d_independent+0x92>
       9:      	cmp	r8, 0x1
       d:      	je	0x2f <dex_normalized_vec2d_independent+0x2f>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x4
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0x93 <dex_normalized_vec2d_independent+0x93>
      2f:      	xor	eax, eax
      31:      	sub	r8, rax
      34:      	shl	rax, 0x4
      38:      	movsd	xmm0, qword ptr [rip]   # 0x40 <dex_normalized_vec2d_independent+0x40>
		000000000000003c:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      40:      	movsd	xmm1, qword ptr [rip]   # 0x48 <dex_normalized_vec2d_independent+0x48>
		0000000000000044:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      48:      	nop	dword ptr [rax + rax]
      50:      	movupd	xmm2, xmmword ptr [rcx + rax]
      55:      	movapd	xmm3, xmm2
      59:      	mulpd	xmm3, xmm2
      5d:      	movapd	xmm4, xmm3
      61:      	unpckhpd	xmm4, xmm3              # xmm4 = xmm4[1],xmm3[1]
      65:      	addsd	xmm4, xmm3
      69:      	xorps	xmm3, xmm3
      6c:      	sqrtsd	xmm3, xmm4
      70:      	addsd	xmm3, xmm0
      74:      	movapd	xmm4, xmm1
      78:      	divsd	xmm4, xmm3
      7c:      	unpcklpd	xmm4, xmm4              # xmm4 = xmm4[0,0]
      80:      	mulpd	xmm4, xmm2
      84:      	movupd	xmmword ptr [rdx + rax], xmm4
      89:      	add	rax, 0x10
      8d:      	dec	r8
      90:      	jne	0x50 <dex_normalized_vec2d_independent+0x50>
      92:      	ret
      93:      	mov	rax, r8
      96:      	and	rax, -0x2
      9a:      	xor	r9d, r9d
      9d:      	movapd	xmm0, xmmword ptr [rip] # 0xa5 <dex_normalized_vec2d_independent+0xa5>
		00000000000000a1:  IMAGE_REL_AMD64_REL32	__xmm@3cb00000000000003cb0000000000000
      a5:      	movapd	xmm1, xmmword ptr [rip] # 0xad <dex_normalized_vec2d_independent+0xad>
		00000000000000a9:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      ad:      	mov	r10, rax
      b0:      	movupd	xmm2, xmmword ptr [rcx + r9]
      b6:      	movupd	xmm3, xmmword ptr [rcx + r9 + 0x10]
      bd:      	movapd	xmm4, xmm2
      c1:      	unpcklpd	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0]
      c5:      	unpckhpd	xmm2, xmm3              # xmm2 = xmm2[1],xmm3[1]
      c9:      	movapd	xmm3, xmm4
      cd:      	mulpd	xmm3, xmm4
      d1:      	movapd	xmm5, xmm2
      d5:      	mulpd	xmm5, xmm2
      d9:      	addpd	xmm5, xmm3
      dd:      	sqrtpd	xmm3, xmm5
      e1:      	addpd	xmm3, xmm0
      e5:      	movapd	xmm5, xmm1
      e9:      	divpd	xmm5, xmm3
      ed:      	mulpd	xmm4, xmm5
      f1:      	mulpd	xmm5, xmm2
      f5:      	movapd	xmm2, xmm4
      f9:      	unpcklpd	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
      fd:      	movhlps	xmm5, xmm4              # xmm5 = xmm4[1],xmm5[1]
     100:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm5
     106:      	movupd	xmmword ptr [rdx + r9], xmm2
     10c:      	add	r9, 0x20
     110:      	add	r10, -0x2
     114:      	jne	0xb0 <dex_normalized_vec2d_independent+0xb0>
     116:      	cmp	r8, rax
     119:      	je	0x92 <dex_normalized_vec2d_independent+0x92>
     11f:      	jmp	0x31 <dex_normalized_vec2d_independent+0x31>
0000000000000000 <dex_normalized_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x5c <dex_normalized_vec2f4_independent+0x5c>
       5:      	mov	eax, 0x10
       a:      	movaps	xmm0, xmmword ptr [rip] # 0x11 <dex_normalized_vec2f4_independent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__xmm@34000000340000003400000034000000
      11:      	movaps	xmm1, xmmword ptr [rip] # 0x18 <dex_normalized_vec2f4_independent+0x18>
		0000000000000014:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
      18:      	nop	dword ptr [rax + rax]
      20:      	movaps	xmm2, xmmword ptr [rcx + rax - 0x10]
      25:      	movaps	xmm3, xmmword ptr [rcx + rax]
      29:      	movaps	xmm4, xmm3
      2c:      	mulps	xmm4, xmm3
      2f:      	movaps	xmm5, xmm2
      32:      	mulps	xmm5, xmm2
      35:      	addps	xmm5, xmm4
      38:      	sqrtps	xmm4, xmm5
      3b:      	addps	xmm4, xmm0
      3e:      	movaps	xmm5, xmm1
      41:      	divps	xmm5, xmm4
      44:      	mulps	xmm2, xmm5
      47:      	mulps	xmm5, xmm3
      4a:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm2
      4f:      	movaps	xmmword ptr [rdx + rax], xmm5
      53:      	add	rax, 0x20
      57:      	dec	r8
      5a:      	jne	0x20 <dex_normalized_vec2f4_independent+0x20>
      5c:      	ret
0000000000000000 <dex_normalized_vec2f8_independent>:
       0:      	sub	rsp, 0x38
       4:      	movaps	xmmword ptr [rsp + 0x20], xmm8
       a:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       f:      	movaps	xmmword ptr [rsp], xmm6
      13:      	test	r8, r8
      16:      	je	0xaa <dex_normalized_vec2f8_independent+0xaa>
      1c:      	mov	eax, 0x30
      21:      	movaps	xmm0, xmmword ptr [rip] # 0x28 <dex_normalized_vec2f8_independent+0x28>
		0000000000000024:  IMAGE_REL_AMD64_REL32	__xmm@34000000340000003400000034000000
      28:      	movaps	xmm1, xmmword ptr [rip] # 0x2f <dex_normalized_vec2f8_independent+0x2f>
		000000000000002b:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
      2f:      	nop
      30:      	movaps	xmm3, xmmword ptr [rcx + rax - 0x30]
      35:      	movaps	xmm2, xmmword ptr [rcx + rax - 0x20]
      3a:      	movaps	xmm4, xmmword ptr [rcx + rax - 0x10]
      3f:      	movaps	xmm5, xmmword ptr [rcx + rax]
      43:      	movaps	xmm6, xmm5
      46:      	mulps	xmm6, xmm5
      49:      	movaps	xmm7, xmm4
      4c:      	mulps	xmm7, xmm4
      4f:      	movaps	xmm8, xmm2
      53:      	mulps	xmm8, xmm2
      57:      	addps	xmm8, xmm6
      5b:      	movaps	xmm6, xmm3
      5e:      	mulps	xmm6, xmm3
      61:      	addps	xmm6, xmm7
      64:      	sqrtps	xmm7, xmm8
      68:      	sqrtps	xmm6, xmm6
      6b:      	addps	xmm7, xmm0
      6e:      	addps	xmm6, xmm0
      71:      	movaps	xmm8, xmm1
      75:      	divps	xmm8, xmm7
      79:      	movaps	xmm7, xmm1
      7c:      	divps	xmm7, xmm6
      7f:      	mulps	xmm2, xmm8
      83:      	mulps	xmm3, xmm7
      86:      	mulps	xmm8, xmm5
      8a:      	mulps	xmm7, xmm4
      8d:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm3
      92:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm2
      97:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm7
      9c:      	movaps	xmmword ptr [rdx + rax], xmm8
      a1:      	add	rax, 0x40
      a5:      	dec	r8
      a8:      	jne	0x30 <dex_normalized_vec2f8_independent+0x30>
      aa:      	movaps	xmm6, xmmword ptr [rsp]
      ae:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      b3:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
      b9:      	add	rsp, 0x38
      bd:      	ret
0000000000000000 <dex_normalized_vec2f_dependent>:
       0:      	sub	rsp, 0x18
       4:      	movaps	xmmword ptr [rsp], xmm6
       8:      	test	r8, r8
       b:      	je	0x2c <dex_normalized_vec2f_dependent+0x2c>
       d:      	cmp	r8, 0x1
      11:      	jne	0x37 <dex_normalized_vec2f_dependent+0x37>
      13:      	movss	xmm2, dword ptr [rip]   # 0x1b <dex_normalized_vec2f_dependent+0x1b>
		0000000000000017:  IMAGE_REL_AMD64_REL32	__real@3b800000
      1b:      	xor	eax, eax
      1d:      	test	r8b, 0x1
      21:      	jne	0xe7 <dex_normalized_vec2f_dependent+0xe7>
      27:      	jmp	0x126 <dex_normalized_vec2f_dependent+0x126>
      2c:      	xorps	xmm1, xmm1
      2f:      	xorps	xmm0, xmm0
      32:      	jmp	0x12a <dex_normalized_vec2f_dependent+0x12a>
      37:      	mov	r9, r8
      3a:      	and	r9, -0x2
      3e:      	movss	xmm1, dword ptr [rip]   # 0x46 <dex_normalized_vec2f_dependent+0x46>
		0000000000000042:  IMAGE_REL_AMD64_REL32	__real@3e800000
      46:      	xor	eax, eax
      48:      	movss	xmm2, dword ptr [rip]   # 0x50 <dex_normalized_vec2f_dependent+0x50>
		000000000000004c:  IMAGE_REL_AMD64_REL32	__real@3c800000
      50:      	movss	xmm3, dword ptr [rip]   # 0x58 <dex_normalized_vec2f_dependent+0x58>
		0000000000000054:  IMAGE_REL_AMD64_REL32	__real@34000000
      58:      	movss	xmm4, dword ptr [rip]   # 0x60 <dex_normalized_vec2f_dependent+0x60>
		000000000000005c:  IMAGE_REL_AMD64_REL32	__real@3f800000
      60:      	mulss	xmm1, xmm2
      64:      	addss	xmm1, dword ptr [rcx + 8*rax]
      69:      	movaps	xmm5, xmm1
      6c:      	mulss	xmm5, xmm1
      70:      	movss	xmm6, dword ptr [rcx + 8*rax + 0x4]
      76:      	movss	xmm0, dword ptr [rcx + 8*rax + 0xc]
      7c:      	mulss	xmm6, xmm6
      80:      	addss	xmm6, xmm5
      84:      	xorps	xmm5, xmm5
      87:      	sqrtss	xmm5, xmm6
      8b:      	addss	xmm5, xmm3
      8f:      	movaps	xmm6, xmm4
      92:      	divss	xmm6, xmm5
      96:      	mulss	xmm6, xmm1
      9a:      	mulss	xmm6, xmm2
      9e:      	addss	xmm6, dword ptr [rcx + 8*rax + 0x8]
      a4:      	movaps	xmm1, xmm6
      a7:      	mulss	xmm6, xmm6
      ab:      	movaps	xmm5, xmm0
      ae:      	mulss	xmm5, xmm0
      b2:      	addss	xmm5, xmm6
      b6:      	xorps	xmm6, xmm6
      b9:      	sqrtss	xmm6, xmm5
      bd:      	addss	xmm6, xmm3
      c1:      	movaps	xmm5, xmm4
      c4:      	divss	xmm5, xmm6
      c8:      	mulss	xmm1, xmm5
      cc:      	add	rax, 0x2
      d0:      	cmp	r9, rax
      d3:      	jne	0x60 <dex_normalized_vec2f_dependent+0x60>
      d5:      	movss	xmm2, dword ptr [rip]   # 0xdd <dex_normalized_vec2f_dependent+0xdd>
		00000000000000d9:  IMAGE_REL_AMD64_REL32	__real@3c800000
      dd:      	mulss	xmm2, xmm1
      e1:      	test	r8b, 0x1
      e5:      	je	0x126 <dex_normalized_vec2f_dependent+0x126>
      e7:      	movss	xmm0, dword ptr [rcx + 8*rax + 0x4]
      ed:      	addss	xmm2, dword ptr [rcx + 8*rax]
      f2:      	movaps	xmm1, xmm2
      f5:      	mulss	xmm1, xmm2
      f9:      	movaps	xmm3, xmm0
      fc:      	mulss	xmm3, xmm0
     100:      	addss	xmm3, xmm1
     104:      	xorps	xmm1, xmm1
     107:      	sqrtss	xmm1, xmm3
     10b:      	addss	xmm1, dword ptr [rip]   # 0x113 <dex_normalized_vec2f_dependent+0x113>
		000000000000010f:  IMAGE_REL_AMD64_REL32	__real@34000000
     113:      	movss	xmm5, dword ptr [rip]   # 0x11b <dex_normalized_vec2f_dependent+0x11b>
		0000000000000117:  IMAGE_REL_AMD64_REL32	__real@3f800000
     11b:      	divss	xmm5, xmm1
     11f:      	mulss	xmm2, xmm5
     123:      	movaps	xmm1, xmm2
     126:      	mulss	xmm0, xmm5
     12a:      	movss	dword ptr [rdx], xmm1
     12e:      	movss	dword ptr [rdx + 0x4], xmm0
     133:      	movaps	xmm6, xmmword ptr [rsp]
     137:      	add	rsp, 0x18
     13b:      	ret
0000000000000000 <dex_normalized_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x18d <dex_normalized_vec2f_independent+0x18d>
       9:      	cmp	r8, 0x4
       d:      	jb	0x2d <dex_normalized_vec2f_independent+0x2d>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	lea	r9, [rcx + 8*r8]
      17:      	cmp	rdx, r9
      1a:      	setb	r9b
      1e:      	cmp	rcx, rax
      21:      	setb	al
      24:      	test	r9b, al
      27:      	je	0x111 <dex_normalized_vec2f_independent+0x111>
      2d:      	xor	eax, eax
      2f:      	mov	r9, rax
      32:      	or	r9, 0x1
      36:      	test	r8b, 0x1
      3a:      	je	0x7a <dex_normalized_vec2f_independent+0x7a>
      3c:      	movsd	xmm0, qword ptr [rcx + 8*rax]
      41:      	movaps	xmm1, xmm0
      44:      	mulps	xmm1, xmm0
      47:      	movaps	xmm2, xmm1
      4a:      	shufps	xmm2, xmm1, 0x55        # xmm2 = xmm2[1,1],xmm1[1,1]
      4e:      	addss	xmm2, xmm1
      52:      	xorps	xmm1, xmm1
      55:      	sqrtss	xmm1, xmm2
      59:      	addss	xmm1, dword ptr [rip]   # 0x61 <dex_normalized_vec2f_independent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	__real@34000000
      61:      	movss	xmm2, dword ptr [rip]   # 0x69 <dex_normalized_vec2f_independent+0x69>
		0000000000000065:  IMAGE_REL_AMD64_REL32	__real@3f800000
      69:      	divss	xmm2, xmm1
      6d:      	unpcklps	xmm2, xmm2              # xmm2 = xmm2[0,0,1,1]
      70:      	mulps	xmm2, xmm0
      73:      	movlps	qword ptr [rdx + 8*rax], xmm2
      77:      	mov	rax, r9
      7a:      	cmp	r8, r9
      7d:      	je	0x18d <dex_normalized_vec2f_independent+0x18d>
      83:      	movss	xmm0, dword ptr [rip]   # 0x8b <dex_normalized_vec2f_independent+0x8b>
		0000000000000087:  IMAGE_REL_AMD64_REL32	__real@34000000
      8b:      	movss	xmm1, dword ptr [rip]   # 0x93 <dex_normalized_vec2f_independent+0x93>
		000000000000008f:  IMAGE_REL_AMD64_REL32	__real@3f800000
      93:      	nop	word ptr cs:[rax + rax]
      a0:      	movsd	xmm2, qword ptr [rcx + 8*rax]
      a5:      	movaps	xmm3, xmm2
      a8:      	mulps	xmm3, xmm2
      ab:      	movaps	xmm4, xmm3
      ae:      	shufps	xmm4, xmm3, 0x55        # xmm4 = xmm4[1,1],xmm3[1,1]
      b2:      	addss	xmm4, xmm3
      b6:      	xorps	xmm3, xmm3
      b9:      	sqrtss	xmm3, xmm4
      bd:      	addss	xmm3, xmm0
      c1:      	movaps	xmm4, xmm1
      c4:      	divss	xmm4, xmm3
      c8:      	unpcklps	xmm4, xmm4              # xmm4 = xmm4[0,0,1,1]
      cb:      	mulps	xmm4, xmm2
      ce:      	movlps	qword ptr [rdx + 8*rax], xmm4
      d2:      	movsd	xmm2, qword ptr [rcx + 8*rax + 0x8]
      d8:      	movaps	xmm3, xmm2
      db:      	mulps	xmm3, xmm2
      de:      	movaps	xmm4, xmm3
      e1:      	shufps	xmm4, xmm3, 0x55        # xmm4 = xmm4[1,1],xmm3[1,1]
      e5:      	addss	xmm4, xmm3
      e9:      	xorps	xmm3, xmm3
      ec:      	sqrtss	xmm3, xmm4
      f0:      	addss	xmm3, xmm0
      f4:      	movaps	xmm4, xmm1
      f7:      	divss	xmm4, xmm3
      fb:      	unpcklps	xmm4, xmm4              # xmm4 = xmm4[0,0,1,1]
      fe:      	mulps	xmm4, xmm2
     101:      	movlps	qword ptr [rdx + 8*rax + 0x8], xmm4
     106:      	add	rax, 0x2
     10a:      	cmp	r8, rax
     10d:      	jne	0xa0 <dex_normalized_vec2f_independent+0xa0>
     10f:      	jmp	0x18d <dex_normalized_vec2f_independent+0x18d>
     111:      	mov	rax, r8
     114:      	and	rax, -0x4
     118:      	xor	r9d, r9d
     11b:      	movaps	xmm0, xmmword ptr [rip] # 0x122 <dex_normalized_vec2f_independent+0x122>
		000000000000011e:  IMAGE_REL_AMD64_REL32	__xmm@34000000340000003400000034000000
     122:      	movaps	xmm1, xmmword ptr [rip] # 0x129 <dex_normalized_vec2f_independent+0x129>
		0000000000000125:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
     129:      	nop	dword ptr [rax]
     130:      	movups	xmm2, xmmword ptr [rcx + 8*r9]
     135:      	movups	xmm3, xmmword ptr [rcx + 8*r9 + 0x10]
     13b:      	movaps	xmm4, xmm2
     13e:      	shufps	xmm4, xmm3, 0x88        # xmm4 = xmm4[0,2],xmm3[0,2]
     142:      	shufps	xmm2, xmm3, 0xdd        # xmm2 = xmm2[1,3],xmm3[1,3]
     146:      	movaps	xmm3, xmm4
     149:      	mulps	xmm3, xmm4
     14c:      	movaps	xmm5, xmm2
     14f:      	mulps	xmm5, xmm2
     152:      	addps	xmm5, xmm3
     155:      	sqrtps	xmm3, xmm5
     158:      	addps	xmm3, xmm0
     15b:      	movaps	xmm5, xmm1
     15e:      	divps	xmm5, xmm3
     161:      	mulps	xmm4, xmm5
     164:      	mulps	xmm5, xmm2
     167:      	movaps	xmm2, xmm4
     16a:      	unpcklps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0],xmm2[1],xmm5[1]
     16d:      	unpckhps	xmm4, xmm5              # xmm4 = xmm4[2],xmm5[2],xmm4[3],xmm5[3]
     170:      	movups	xmmword ptr [rdx + 8*r9 + 0x10], xmm4
     176:      	movups	xmmword ptr [rdx + 8*r9], xmm2
     17b:      	add	r9, 0x4
     17f:      	cmp	rax, r9
     182:      	jne	0x130 <dex_normalized_vec2f_independent+0x130>
     184:      	cmp	r8, rax
     187:      	jne	0x2f <dex_normalized_vec2f_independent+0x2f>
     18d:      	ret
0000000000000000 <dex_pow_vector_vec2d2_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	r13
       7:      	push	r12
       9:      	push	rsi
       a:      	push	rdi
       b:      	push	rbx
       c:      	sub	rsp, 0xc8
      13:      	lea	rbp, [rsp + 0x80]
      1b:      	mov	qword ptr [rbp + 0x40], -0x2
      23:      	test	r8, r8
      26:      	je	0xe7 <dex_pow_vector_vec2d2_independent+0xe7>
      2c:      	mov	rsi, r8
      2f:      	mov	rdi, rdx
      32:      	mov	rbx, rcx
      35:      	lea	r12, [rbp - 0x40]
      39:      	add	rbx, 0x20
      3d:      	xor	r13d, r13d
      40:      	lea	r14, [rbp - 0x10]
      44:      	lea	r15, [rbp + 0x10]
      48:      	nop	dword ptr [rax + rax]
      50:      	movaps	xmm0, xmmword ptr [rbx + 2*r13 - 0x20]
      56:      	movaps	xmm1, xmmword ptr [rbx + 2*r13 - 0x10]
      5c:      	movaps	xmmword ptr [rbp - 0x50], xmm1
      60:      	movaps	xmmword ptr [rbp - 0x60], xmm0
      64:      	movaps	xmm0, xmmword ptr [rbx + 2*r13]
      69:      	movaps	xmm1, xmmword ptr [rbx + 2*r13 + 0x10]
      6f:      	movaps	xmmword ptr [r12 + 0x10], xmm1
      75:      	movaps	xmmword ptr [r12], xmm0
      7a:      	movaps	xmm0, xmmword ptr [rbx + 2*r13 - 0x20]
      80:      	movaps	xmmword ptr [rbp - 0x10], xmm0
      84:      	movaps	xmm0, xmmword ptr [rbx + 2*r13]
      89:      	movaps	xmmword ptr [rbp], xmm0
      8d:      	lea	rcx, [rbp - 0x20]
      91:      	mov	rdx, rbp
      94:      	mov	r8, r14
      97:      	call	0x9c <dex_pow_vector_vec2d2_independent+0x9c>
		0000000000000098:  IMAGE_REL_AMD64_REL32	??$pow@VVec2d@@@@YA?AVVec2d@@V0@0@Z
      9c:      	mov	rcx, r15
      9f:      	lea	rdx, [rbp - 0x30]
      a3:      	lea	r8, [rbp - 0x50]
      a7:      	call	0xac <dex_pow_vector_vec2d2_independent+0xac>
		00000000000000a8:  IMAGE_REL_AMD64_REL32	??$pow@VVec2d@@@@YA?AVVec2d@@V0@0@Z
      ac:      	movaps	xmm0, xmmword ptr [rbp - 0x20]
      b0:      	movaps	xmmword ptr [rbp + 0x20], xmm0
      b4:      	movaps	xmm0, xmmword ptr [rbp + 0x10]
      b8:      	lea	rax, [rbp + 0x30]
      bc:      	movaps	xmmword ptr [rax], xmm0
      bf:      	movaps	xmm0, xmmword ptr [rbp + 0x20]
      c3:      	movaps	xmm1, xmmword ptr [rbp + 0x30]
      c7:      	movaps	xmmword ptr [rbp - 0x60], xmm0
      cb:      	movaps	xmmword ptr [rbp - 0x50], xmm1
      cf:      	movaps	xmmword ptr [rdi + r13 + 0x10], xmm1
      d5:      	movaps	xmmword ptr [rdi + r13], xmm0
      da:      	add	r13, 0x20
      de:      	dec	rsi
      e1:      	jne	0x50 <dex_pow_vector_vec2d2_independent+0x50>
      e7:      	add	rsp, 0xc8
      ee:      	pop	rbx
      ef:      	pop	rdi
      f0:      	pop	rsi
      f1:      	pop	r12
      f3:      	pop	r13
      f5:      	pop	r14
      f7:      	pop	r15
      f9:      	pop	rbp
      fa:      	ret
      fb:      	nop	dword ptr [rax + rax]
0000000000000000 <dex_pow_vector_vec2d4_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	r13
       7:      	push	r12
       9:      	push	rsi
       a:      	push	rdi
       b:      	push	rbx
       c:      	sub	rsp, 0x168
      13:      	lea	rbp, [rsp + 0x80]
      1b:      	mov	qword ptr [rbp + 0xe0], -0x2
      26:      	test	r8, r8
      29:      	je	0x17c <dex_pow_vector_vec2d4_independent+0x17c>
      2f:      	mov	rsi, r8
      32:      	mov	rdi, rdx
      35:      	mov	rbx, rcx
      38:      	lea	r12, [rbp - 0x20]
      3c:      	lea	r13, [rbp + 0xc0]
      43:      	add	rbx, 0x40
      47:      	xor	r14d, r14d
      4a:      	lea	r15, [rbp + 0x80]
      51:      	nop	word ptr cs:[rax + rax]
      60:      	movaps	xmm0, xmmword ptr [rbx + 2*r14 - 0x40]
      66:      	movaps	xmm1, xmmword ptr [rbx + 2*r14 - 0x30]
      6c:      	movaps	xmm2, xmmword ptr [rbx + 2*r14 - 0x20]
      72:      	movaps	xmm3, xmmword ptr [rbx + 2*r14 - 0x10]
      78:      	movaps	xmmword ptr [rbp - 0x30], xmm3
      7c:      	movaps	xmmword ptr [rbp - 0x40], xmm2
      80:      	movaps	xmmword ptr [rbp - 0x50], xmm1
      84:      	movaps	xmmword ptr [rbp - 0x60], xmm0
      88:      	movaps	xmm0, xmmword ptr [rbx + 2*r14]
      8d:      	movaps	xmm1, xmmword ptr [rbx + 2*r14 + 0x10]
      93:      	movaps	xmm2, xmmword ptr [rbx + 2*r14 + 0x20]
      99:      	movaps	xmm3, xmmword ptr [rbx + 2*r14 + 0x30]
      9f:      	movaps	xmmword ptr [r12 + 0x30], xmm3
      a5:      	movaps	xmmword ptr [r12 + 0x20], xmm2
      ab:      	movaps	xmmword ptr [r12 + 0x10], xmm1
      b1:      	movaps	xmmword ptr [r12], xmm0
      b6:      	movaps	xmm0, xmmword ptr [rbx + 2*r14 - 0x40]
      bc:      	movaps	xmm1, xmmword ptr [rbx + 2*r14 - 0x30]
      c2:      	movaps	xmmword ptr [rbp + 0x40], xmm0
      c6:      	movaps	xmmword ptr [rbp + 0x50], xmm1
      ca:      	movaps	xmm0, xmmword ptr [rbx + 2*r14]
      cf:      	movaps	xmm1, xmmword ptr [rbx + 2*r14 + 0x10]
      d5:      	movaps	xmmword ptr [rbp + 0x60], xmm0
      d9:      	movaps	xmmword ptr [rbp + 0x70], xmm1
      dd:      	lea	rcx, [rbp + 0x20]
      e1:      	lea	rdx, [rbp + 0x60]
      e5:      	lea	r8, [rbp + 0x40]
      e9:      	call	0xee <dex_pow_vector_vec2d4_independent+0xee>
		00000000000000ea:  IMAGE_REL_AMD64_REL32	??$pow@VVec4d@@@@YA?AVVec4d@@V0@0@Z
      ee:      	mov	rcx, r15
      f1:      	lea	rdx, [rbp]
      f5:      	lea	r8, [rbp - 0x40]
      f9:      	call	0xfe <dex_pow_vector_vec2d4_independent+0xfe>
		00000000000000fa:  IMAGE_REL_AMD64_REL32	??$pow@VVec4d@@@@YA?AVVec4d@@V0@0@Z
      fe:      	movaps	xmm0, xmmword ptr [rbp + 0x20]
     102:      	movaps	xmm1, xmmword ptr [rbp + 0x30]
     106:      	movaps	xmmword ptr [rbp + 0xb0], xmm1
     10d:      	movaps	xmmword ptr [rbp + 0xa0], xmm0
     114:      	movaps	xmm0, xmmword ptr [rbp + 0x80]
     11b:      	movaps	xmm1, xmmword ptr [rbp + 0x90]
     122:      	movaps	xmmword ptr [r13 + 0x10], xmm1
     127:      	movaps	xmmword ptr [r13], xmm0
     12c:      	movaps	xmm0, xmmword ptr [rbp + 0xa0]
     133:      	movaps	xmm1, xmmword ptr [rbp + 0xb0]
     13a:      	movaps	xmm2, xmmword ptr [rbp + 0xc0]
     141:      	movaps	xmm3, xmmword ptr [rbp + 0xd0]
     148:      	movaps	xmmword ptr [rbp - 0x60], xmm0
     14c:      	movaps	xmmword ptr [rbp - 0x50], xmm1
     150:      	movaps	xmmword ptr [rbp - 0x40], xmm2
     154:      	movaps	xmmword ptr [rbp - 0x30], xmm3
     158:      	movaps	xmmword ptr [rdi + r14 + 0x30], xmm3
     15e:      	movaps	xmmword ptr [rdi + r14 + 0x20], xmm2
     164:      	movaps	xmmword ptr [rdi + r14 + 0x10], xmm1
     16a:      	movaps	xmmword ptr [rdi + r14], xmm0
     16f:      	add	r14, 0x40
     173:      	dec	rsi
     176:      	jne	0x60 <dex_pow_vector_vec2d4_independent+0x60>
     17c:      	add	rsp, 0x168
     183:      	pop	rbx
     184:      	pop	rdi
     185:      	pop	rsi
     186:      	pop	r12
     188:      	pop	r13
     18a:      	pop	r14
     18c:      	pop	r15
     18e:      	pop	rbp
     18f:      	ret
0000000000000000 <dex_pow_vector_vec2d8_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	r13
       7:      	push	r12
       9:      	push	rsi
       a:      	push	rdi
       b:      	push	rbx
       c:      	sub	rsp, 0x2a8
      13:      	lea	rbp, [rsp + 0x80]
      1b:      	mov	qword ptr [rbp + 0x220], -0x2
      26:      	test	r8, r8
      29:      	je	0x2d6 <dex_pow_vector_vec2d8_independent+0x2d6>
      2f:      	mov	rsi, r8
      32:      	mov	rdi, rdx
      35:      	mov	rbx, rcx
      38:      	lea	r12, [rbp + 0x1a0]
      3f:      	lea	r13, [rbp + 0xe0]
      46:      	sub	rbx, -0x80
      4a:      	xor	r14d, r14d
      4d:      	lea	r15, [rbp + 0x60]
      51:      	nop	word ptr cs:[rax + rax]
      60:      	movaps	xmm0, xmmword ptr [rbx + 2*r14 - 0x10]
      66:      	movaps	xmmword ptr [rbp + 0x190], xmm0
      6d:      	movaps	xmm0, xmmword ptr [rbx + 2*r14 - 0x20]
      73:      	movaps	xmmword ptr [rbp + 0x180], xmm0
      7a:      	movaps	xmm0, xmmword ptr [rbx + 2*r14 - 0x30]
      80:      	movaps	xmmword ptr [rbp + 0x170], xmm0
      87:      	movaps	xmm0, xmmword ptr [rbx + 2*r14 - 0x40]
      8d:      	movaps	xmmword ptr [rbp + 0x160], xmm0
      94:      	movaps	xmm0, xmmword ptr [rbx + 2*r14 - 0x80]
      9a:      	movaps	xmm1, xmmword ptr [rbx + 2*r14 - 0x70]
      a0:      	movaps	xmm2, xmmword ptr [rbx + 2*r14 - 0x60]
      a6:      	movaps	xmm3, xmmword ptr [rbx + 2*r14 - 0x50]
      ac:      	movaps	xmmword ptr [rbp + 0x150], xmm3
      b3:      	movaps	xmmword ptr [rbp + 0x140], xmm2
      ba:      	movaps	xmmword ptr [rbp + 0x130], xmm1
      c1:      	movaps	xmmword ptr [rbp + 0x120], xmm0
      c8:      	movaps	xmm0, xmmword ptr [rbx + 2*r14 + 0x70]
      ce:      	movaps	xmmword ptr [r12 + 0x70], xmm0
      d4:      	movaps	xmm0, xmmword ptr [rbx + 2*r14 + 0x60]
      da:      	movaps	xmmword ptr [r12 + 0x60], xmm0
      e0:      	movaps	xmm0, xmmword ptr [rbx + 2*r14 + 0x50]
      e6:      	movaps	xmmword ptr [r12 + 0x50], xmm0
      ec:      	movaps	xmm0, xmmword ptr [rbx + 2*r14 + 0x40]
      f2:      	movaps	xmmword ptr [r12 + 0x40], xmm0
      f8:      	movaps	xmm0, xmmword ptr [rbx + 2*r14]
      fd:      	movaps	xmm1, xmmword ptr [rbx + 2*r14 + 0x10]
     103:      	movaps	xmm2, xmmword ptr [rbx + 2*r14 + 0x20]
     109:      	movaps	xmm3, xmmword ptr [rbx + 2*r14 + 0x30]
     10f:      	movaps	xmmword ptr [r12 + 0x30], xmm3
     115:      	movaps	xmmword ptr [r12 + 0x20], xmm2
     11b:      	movaps	xmmword ptr [r12 + 0x10], xmm1
     121:      	movaps	xmmword ptr [r12], xmm0
     126:      	movaps	xmm0, xmmword ptr [rbx + 2*r14 - 0x80]
     12c:      	movaps	xmm1, xmmword ptr [rbx + 2*r14 - 0x70]
     132:      	movaps	xmm2, xmmword ptr [rbx + 2*r14 - 0x60]
     138:      	movaps	xmm3, xmmword ptr [rbx + 2*r14 - 0x50]
     13e:      	movaps	xmmword ptr [rbp - 0x20], xmm0
     142:      	movaps	xmmword ptr [rbp - 0x10], xmm1
     146:      	movaps	xmmword ptr [rbp], xmm2
     14a:      	movaps	xmmword ptr [rbp + 0x10], xmm3
     14e:      	movaps	xmm0, xmmword ptr [rbx + 2*r14]
     153:      	movaps	xmm1, xmmword ptr [rbx + 2*r14 + 0x10]
     159:      	movaps	xmm2, xmmword ptr [rbx + 2*r14 + 0x20]
     15f:      	movaps	xmm3, xmmword ptr [rbx + 2*r14 + 0x30]
     165:      	movaps	xmmword ptr [rbp + 0x20], xmm0
     169:      	movaps	xmmword ptr [rbp + 0x30], xmm1
     16d:      	movaps	xmmword ptr [rbp + 0x40], xmm2
     171:      	movaps	xmmword ptr [rbp + 0x50], xmm3
     175:      	lea	rcx, [rbp - 0x60]
     179:      	lea	rdx, [rbp + 0x20]
     17d:      	lea	r8, [rbp - 0x20]
     181:      	call	0x186 <dex_pow_vector_vec2d8_independent+0x186>
		0000000000000182:  IMAGE_REL_AMD64_REL32	??$pow@VVec8d@@@@YA?AVVec8d@@V0@0@Z
     186:      	mov	rcx, r15
     189:      	lea	rdx, [rbp + 0x1e0]
     190:      	lea	r8, [rbp + 0x160]
     197:      	call	0x19c <dex_pow_vector_vec2d8_independent+0x19c>
		0000000000000198:  IMAGE_REL_AMD64_REL32	??$pow@VVec8d@@@@YA?AVVec8d@@V0@0@Z
     19c:      	movaps	xmm0, xmmword ptr [rbp - 0x60]
     1a0:      	movaps	xmm1, xmmword ptr [rbp - 0x50]
     1a4:      	movaps	xmm2, xmmword ptr [rbp - 0x40]
     1a8:      	movaps	xmm3, xmmword ptr [rbp - 0x30]
     1ac:      	movaps	xmmword ptr [rbp + 0xd0], xmm3
     1b3:      	movaps	xmmword ptr [rbp + 0xc0], xmm2
     1ba:      	movaps	xmmword ptr [rbp + 0xb0], xmm1
     1c1:      	movaps	xmmword ptr [rbp + 0xa0], xmm0
     1c8:      	movaps	xmm0, xmmword ptr [rbp + 0x60]
     1cc:      	movaps	xmm1, xmmword ptr [rbp + 0x70]
     1d0:      	movaps	xmm2, xmmword ptr [rbp + 0x80]
     1d7:      	movaps	xmm3, xmmword ptr [rbp + 0x90]
     1de:      	movaps	xmmword ptr [r13 + 0x30], xmm3
     1e3:      	movaps	xmmword ptr [r13 + 0x20], xmm2
     1e8:      	movaps	xmmword ptr [r13 + 0x10], xmm1
     1ed:      	movaps	xmmword ptr [r13], xmm0
     1f2:      	movaps	xmm0, xmmword ptr [rbp + 0xa0]
     1f9:      	movaps	xmm1, xmmword ptr [rbp + 0xb0]
     200:      	movaps	xmm2, xmmword ptr [rbp + 0xc0]
     207:      	movaps	xmm3, xmmword ptr [rbp + 0xd0]
     20e:      	movaps	xmmword ptr [rbp + 0x120], xmm0
     215:      	movaps	xmmword ptr [rbp + 0x130], xmm1
     21c:      	movaps	xmmword ptr [rbp + 0x140], xmm2
     223:      	movaps	xmmword ptr [rbp + 0x150], xmm3
     22a:      	movaps	xmm0, xmmword ptr [rbp + 0xe0]
     231:      	movaps	xmmword ptr [rbp + 0x160], xmm0
     238:      	movaps	xmm0, xmmword ptr [rbp + 0xf0]
     23f:      	movaps	xmmword ptr [rbp + 0x170], xmm0
     246:      	movaps	xmm0, xmmword ptr [rbp + 0x100]
     24d:      	movaps	xmmword ptr [rbp + 0x180], xmm0
     254:      	movaps	xmm0, xmmword ptr [rbp + 0x110]
     25b:      	movaps	xmmword ptr [rbp + 0x190], xmm0
     262:      	movaps	xmm0, xmmword ptr [rbp + 0x190]
     269:      	movaps	xmmword ptr [rdi + r14 + 0x70], xmm0
     26f:      	movaps	xmm0, xmmword ptr [rbp + 0x180]
     276:      	movaps	xmmword ptr [rdi + r14 + 0x60], xmm0
     27c:      	movaps	xmm0, xmmword ptr [rbp + 0x170]
     283:      	movaps	xmmword ptr [rdi + r14 + 0x50], xmm0
     289:      	movaps	xmm0, xmmword ptr [rbp + 0x160]
     290:      	movaps	xmmword ptr [rdi + r14 + 0x40], xmm0
     296:      	movaps	xmm0, xmmword ptr [rbp + 0x120]
     29d:      	movaps	xmm1, xmmword ptr [rbp + 0x130]
     2a4:      	movaps	xmm2, xmmword ptr [rbp + 0x140]
     2ab:      	movaps	xmm3, xmmword ptr [rbp + 0x150]
     2b2:      	movaps	xmmword ptr [rdi + r14 + 0x30], xmm3
     2b8:      	movaps	xmmword ptr [rdi + r14 + 0x20], xmm2
     2be:      	movaps	xmmword ptr [rdi + r14 + 0x10], xmm1
     2c4:      	movaps	xmmword ptr [rdi + r14], xmm0
     2c9:      	sub	r14, -0x80
     2cd:      	dec	rsi
     2d0:      	jne	0x60 <dex_pow_vector_vec2d8_independent+0x60>
     2d6:      	add	rsp, 0x2a8
     2dd:      	pop	rbx
     2de:      	pop	rdi
     2df:      	pop	rsi
     2e0:      	pop	r12
     2e2:      	pop	r13
     2e4:      	pop	r14
     2e6:      	pop	r15
     2e8:      	pop	rbp
     2e9:      	ret
     2ea:      	nop	word ptr [rax + rax]
0000000000000000 <dex_pow_vector_vec2d_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x68
       d:      	movapd	xmmword ptr [rsp + 0x50], xmm9
      14:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      1a:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      1f:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      25:      	mov	rsi, rdx
      28:      	test	r8, r8
      2b:      	je	0x4c <dex_pow_vector_vec2d_dependent+0x4c>
      2d:      	cmp	r8, 0x1
      31:      	jne	0x58 <dex_pow_vector_vec2d_dependent+0x58>
      33:      	movsd	xmm2, qword ptr [rip]   # 0x3b <dex_pow_vector_vec2d_dependent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      3b:      	xor	edi, edi
      3d:      	test	r8b, 0x1
      41:      	jne	0x118 <dex_pow_vector_vec2d_dependent+0x118>
      47:      	jmp	0x14d <dex_pow_vector_vec2d_dependent+0x14d>
      4c:      	xorps	xmm0, xmm0
      4f:      	xorpd	xmm6, xmm6
      53:      	jmp	0x14d <dex_pow_vector_vec2d_dependent+0x14d>
      58:      	mov	rbx, r8
      5b:      	mov	r15, r8
      5e:      	and	r15, -0x2
      62:      	mov	r14, rcx
      65:      	lea	r12, [rcx + 0x38]
      69:      	movsd	xmm6, qword ptr [rip]   # 0x71 <dex_pow_vector_vec2d_dependent+0x71>
		000000000000006d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      71:      	xor	edi, edi
      73:      	movsd	xmm9, qword ptr [rip]   # 0x7c <dex_pow_vector_vec2d_dependent+0x7c>
		0000000000000078:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      7c:      	nop	dword ptr [rax]
      80:      	movsd	xmm1, qword ptr [r12 - 0x38]
      87:      	movsd	xmm7, qword ptr [r12 - 0x30]
      8e:      	movsd	xmm8, qword ptr [r12 - 0x20]
      95:      	mulsd	xmm6, xmm9
      9a:      	addsd	xmm6, qword ptr [r12 - 0x28]
      a1:      	movapd	xmm0, xmm6
      a5:      	call	0xaa <dex_pow_vector_vec2d_dependent+0xaa>
		00000000000000a6:  IMAGE_REL_AMD64_REL32	pow
      aa:      	movapd	xmm6, xmm0
      ae:      	movaps	xmm0, xmm8
      b2:      	movaps	xmm1, xmm7
      b5:      	call	0xba <dex_pow_vector_vec2d_dependent+0xba>
		00000000000000b6:  IMAGE_REL_AMD64_REL32	pow
      ba:      	movsd	xmm1, qword ptr [r12 - 0x18]
      c1:      	movsd	xmm7, qword ptr [r12 - 0x10]
      c8:      	movsd	xmm8, qword ptr [r12]
      ce:      	mulsd	xmm6, xmm9
      d3:      	addsd	xmm6, qword ptr [r12 - 0x8]
      da:      	movapd	xmm0, xmm6
      de:      	call	0xe3 <dex_pow_vector_vec2d_dependent+0xe3>
		00000000000000df:  IMAGE_REL_AMD64_REL32	pow
      e3:      	movapd	xmm6, xmm0
      e7:      	movaps	xmm0, xmm8
      eb:      	movaps	xmm1, xmm7
      ee:      	call	0xf3 <dex_pow_vector_vec2d_dependent+0xf3>
		00000000000000ef:  IMAGE_REL_AMD64_REL32	pow
      f3:      	add	rdi, 0x2
      f7:      	add	r12, 0x40
      fb:      	cmp	r15, rdi
      fe:      	jne	0x80 <dex_pow_vector_vec2d_dependent+0x80>
     100:      	movapd	xmm2, xmm6
     104:      	mulsd	xmm2, qword ptr [rip]   # 0x10c <dex_pow_vector_vec2d_dependent+0x10c>
		0000000000000108:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
     10c:      	mov	rcx, r14
     10f:      	mov	r8, rbx
     112:      	test	r8b, 0x1
     116:      	je	0x14d <dex_pow_vector_vec2d_dependent+0x14d>
     118:      	shl	rdi, 0x5
     11c:      	movsd	xmm1, qword ptr [rcx + rdi]
     121:      	movsd	xmm7, qword ptr [rcx + rdi + 0x8]
     127:      	movsd	xmm8, qword ptr [rcx + rdi + 0x18]
     12e:      	addsd	xmm2, qword ptr [rcx + rdi + 0x10]
     134:      	movapd	xmm0, xmm2
     138:      	call	0x13d <dex_pow_vector_vec2d_dependent+0x13d>
		0000000000000139:  IMAGE_REL_AMD64_REL32	pow
     13d:      	movapd	xmm6, xmm0
     141:      	movaps	xmm0, xmm8
     145:      	movaps	xmm1, xmm7
     148:      	call	0x14d <dex_pow_vector_vec2d_dependent+0x14d>
		0000000000000149:  IMAGE_REL_AMD64_REL32	pow
     14d:      	movsd	qword ptr [rsi], xmm6
     151:      	movsd	qword ptr [rsi + 0x8], xmm0
     156:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     15b:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     160:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     166:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     16c:      	add	rsp, 0x68
     170:      	pop	rbx
     171:      	pop	rdi
     172:      	pop	rsi
     173:      	pop	r12
     175:      	pop	r14
     177:      	pop	r15
     179:      	ret
0000000000000000 <dex_pow_vector_vec2d_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x58
       d:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      13:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      18:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      1d:      	test	r8, r8
      20:      	je	0x123 <dex_pow_vector_vec2d_independent+0x123>
      26:      	mov	rbx, r8
      29:      	mov	rsi, rdx
      2c:      	mov	rdi, rcx
      2f:      	cmp	r8, 0x1
      33:      	jne	0x3d <dex_pow_vector_vec2d_independent+0x3d>
      35:      	xor	r14d, r14d
      38:      	jmp	0xdb <dex_pow_vector_vec2d_independent+0xdb>
      3d:      	mov	r15, rbx
      40:      	and	r15, -0x2
      44:      	mov	r12d, 0x18
      4a:      	xor	r14d, r14d
      4d:      	nop	dword ptr [rax]
      50:      	movsd	xmm1, qword ptr [rdi + 2*r12 - 0x30]
      57:      	movsd	xmm6, qword ptr [rdi + 2*r12 - 0x28]
      5e:      	movsd	xmm0, qword ptr [rdi + 2*r12 - 0x20]
      65:      	movsd	xmm7, qword ptr [rdi + 2*r12 - 0x18]
      6c:      	call	0x71 <dex_pow_vector_vec2d_independent+0x71>
		000000000000006d:  IMAGE_REL_AMD64_REL32	pow
      71:      	movaps	xmm8, xmm0
      75:      	movaps	xmm0, xmm7
      78:      	movaps	xmm1, xmm6
      7b:      	call	0x80 <dex_pow_vector_vec2d_independent+0x80>
		000000000000007c:  IMAGE_REL_AMD64_REL32	pow
      80:      	movsd	qword ptr [rsi + r12 - 0x18], xmm8
      87:      	movsd	qword ptr [rsi + r12 - 0x10], xmm0
      8e:      	movsd	xmm1, qword ptr [rdi + 2*r12 - 0x10]
      95:      	movsd	xmm6, qword ptr [rdi + 2*r12 - 0x8]
      9c:      	movsd	xmm0, qword ptr [rdi + 2*r12]
      a2:      	movsd	xmm7, qword ptr [rdi + 2*r12 + 0x8]
      a9:      	call	0xae <dex_pow_vector_vec2d_independent+0xae>
		00000000000000aa:  IMAGE_REL_AMD64_REL32	pow
      ae:      	movaps	xmm8, xmm0
      b2:      	movaps	xmm0, xmm7
      b5:      	movaps	xmm1, xmm6
      b8:      	call	0xbd <dex_pow_vector_vec2d_independent+0xbd>
		00000000000000b9:  IMAGE_REL_AMD64_REL32	pow
      bd:      	movsd	qword ptr [rsi + r12 - 0x8], xmm8
      c4:      	movsd	qword ptr [rsi + r12], xmm0
      ca:      	add	r14, 0x2
      ce:      	add	r12, 0x20
      d2:      	cmp	r15, r14
      d5:      	jne	0x50 <dex_pow_vector_vec2d_independent+0x50>
      db:      	test	bl, 0x1
      de:      	je	0x123 <dex_pow_vector_vec2d_independent+0x123>
      e0:      	mov	rax, r14
      e3:      	shl	rax, 0x5
      e7:      	movsd	xmm1, qword ptr [rdi + rax]
      ec:      	movsd	xmm6, qword ptr [rdi + rax + 0x8]
      f2:      	movsd	xmm0, qword ptr [rdi + rax + 0x10]
      f8:      	movsd	xmm7, qword ptr [rdi + rax + 0x18]
      fe:      	call	0x103 <dex_pow_vector_vec2d_independent+0x103>
		00000000000000ff:  IMAGE_REL_AMD64_REL32	pow
     103:      	movaps	xmm8, xmm0
     107:      	movaps	xmm0, xmm7
     10a:      	movaps	xmm1, xmm6
     10d:      	call	0x112 <dex_pow_vector_vec2d_independent+0x112>
		000000000000010e:  IMAGE_REL_AMD64_REL32	pow
     112:      	shl	r14, 0x4
     116:      	movsd	qword ptr [rsi + r14], xmm8
     11c:      	movsd	qword ptr [rsi + r14 + 0x8], xmm0
     123:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     128:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     12d:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     133:      	add	rsp, 0x58
     137:      	pop	rbx
     138:      	pop	rdi
     139:      	pop	rsi
     13a:      	pop	r12
     13c:      	pop	r14
     13e:      	pop	r15
     140:      	ret
0000000000000000 <dex_pow_vector_vec2f4_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x60
       b:      	test	r8, r8
       e:      	je	0x77 <dex_pow_vector_vec2f4_independent+0x77>
      10:      	mov	rsi, r8
      13:      	mov	rdi, rdx
      16:      	mov	rbx, rcx
      19:      	lea	r14, [rsp + 0x30]
      1e:      	lea	r15, [rsp + 0x20]
      23:      	nop	word ptr cs:[rax + rax]
      30:      	lea	rdx, [rbx + 0x20]
      34:      	mov	rcx, r15
      37:      	mov	r8, rbx
      3a:      	call	0x3f <dex_pow_vector_vec2f4_independent+0x3f>
		000000000000003b:  IMAGE_REL_AMD64_REL32	??$pow@VVec4f@@@@YA?AVVec4f@@V0@0@Z
      3f:      	lea	r8, [rbx + 0x10]
      43:      	lea	rdx, [rbx + 0x30]
      47:      	mov	rcx, r14
      4a:      	call	0x4f <dex_pow_vector_vec2f4_independent+0x4f>
		000000000000004b:  IMAGE_REL_AMD64_REL32	??$pow@VVec4f@@@@YA?AVVec4f@@V0@0@Z
      4f:      	movaps	xmm0, xmmword ptr [rsp + 0x20]
      54:      	movaps	xmm1, xmmword ptr [rsp + 0x30]
      59:      	movaps	xmmword ptr [rsp + 0x50], xmm1
      5e:      	movaps	xmmword ptr [rsp + 0x40], xmm0
      63:      	movaps	xmmword ptr [rdi + 0x10], xmm1
      67:      	movaps	xmmword ptr [rdi], xmm0
      6a:      	add	rbx, 0x40
      6e:      	add	rdi, 0x20
      72:      	dec	rsi
      75:      	jne	0x30 <dex_pow_vector_vec2f4_independent+0x30>
      77:      	add	rsp, 0x60
      7b:      	pop	rbx
      7c:      	pop	rdi
      7d:      	pop	rsi
      7e:      	pop	r14
      80:      	pop	r15
      82:      	ret
0000000000000000 <dex_pow_vector_vec2f8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xa0
       e:      	test	r8, r8
      11:      	je	0x99 <dex_pow_vector_vec2f8_independent+0x99>
      17:      	mov	rsi, r8
      1a:      	mov	rdi, rdx
      1d:      	mov	rbx, rcx
      20:      	lea	r14, [rsp + 0x40]
      25:      	lea	r15, [rsp + 0x20]
      2a:      	nop	word ptr [rax + rax]
      30:      	lea	rdx, [rbx + 0x40]
      34:      	mov	rcx, r15
      37:      	mov	r8, rbx
      3a:      	call	0x3f <dex_pow_vector_vec2f8_independent+0x3f>
		000000000000003b:  IMAGE_REL_AMD64_REL32	??$pow@VVec8f@@@@YA?AVVec8f@@V0@0@Z
      3f:      	lea	r8, [rbx + 0x20]
      43:      	lea	rdx, [rbx + 0x60]
      47:      	mov	rcx, r14
      4a:      	call	0x4f <dex_pow_vector_vec2f8_independent+0x4f>
		000000000000004b:  IMAGE_REL_AMD64_REL32	??$pow@VVec8f@@@@YA?AVVec8f@@V0@0@Z
      4f:      	movaps	xmm0, xmmword ptr [rsp + 0x20]
      54:      	movaps	xmm1, xmmword ptr [rsp + 0x30]
      59:      	movaps	xmm2, xmmword ptr [rsp + 0x40]
      5e:      	movaps	xmm3, xmmword ptr [rsp + 0x50]
      63:      	movaps	xmmword ptr [rsp + 0x90], xmm3
      6b:      	movaps	xmmword ptr [rsp + 0x80], xmm2
      73:      	movaps	xmmword ptr [rsp + 0x70], xmm1
      78:      	movaps	xmmword ptr [rsp + 0x60], xmm0
      7d:      	movaps	xmmword ptr [rdi + 0x30], xmm3
      81:      	movaps	xmmword ptr [rdi + 0x20], xmm2
      85:      	movaps	xmmword ptr [rdi + 0x10], xmm1
      89:      	movaps	xmmword ptr [rdi], xmm0
      8c:      	sub	rbx, -0x80
      90:      	add	rdi, 0x40
      94:      	dec	rsi
      97:      	jne	0x30 <dex_pow_vector_vec2f8_independent+0x30>
      99:      	add	rsp, 0xa0
      a0:      	pop	rbx
      a1:      	pop	rdi
      a2:      	pop	rsi
      a3:      	pop	r14
      a5:      	pop	r15
      a7:      	ret
0000000000000000 <dex_pow_vector_vec2f_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbx
       b:      	sub	rsp, 0x60
       f:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      15:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      1b:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      20:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      25:      	mov	rsi, rdx
      28:      	test	r8, r8
      2b:      	je	0x4c <dex_pow_vector_vec2f_dependent+0x4c>
      2d:      	cmp	r8, 0x1
      31:      	jne	0x57 <dex_pow_vector_vec2f_dependent+0x57>
      33:      	movss	xmm2, dword ptr [rip]   # 0x3b <dex_pow_vector_vec2f_dependent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3b800000
      3b:      	xor	edi, edi
      3d:      	test	r8b, 0x1
      41:      	jne	0x11b <dex_pow_vector_vec2f_dependent+0x11b>
      47:      	jmp	0x14f <dex_pow_vector_vec2f_dependent+0x14f>
      4c:      	xorps	xmm6, xmm6
      4f:      	xorps	xmm0, xmm0
      52:      	jmp	0x14f <dex_pow_vector_vec2f_dependent+0x14f>
      57:      	mov	rbx, r8
      5a:      	mov	r15, r8
      5d:      	and	r15, -0x2
      61:      	mov	r14, rcx
      64:      	lea	r12, [rcx + 0x1c]
      68:      	movss	xmm6, dword ptr [rip]   # 0x70 <dex_pow_vector_vec2f_dependent+0x70>
		000000000000006c:  IMAGE_REL_AMD64_REL32	__real@3e800000
      70:      	xor	edi, edi
      72:      	movss	xmm9, dword ptr [rip]   # 0x7b <dex_pow_vector_vec2f_dependent+0x7b>
		0000000000000077:  IMAGE_REL_AMD64_REL32	__real@3c800000
      7b:      	mov	r13, qword ptr [rip]    # 0x82 <dex_pow_vector_vec2f_dependent+0x82>
		000000000000007e:  IMAGE_REL_AMD64_REL32	__imp_powf
      82:      	nop	word ptr cs:[rax + rax]
      90:      	movss	xmm1, dword ptr [r12 - 0x1c]
      97:      	movss	xmm7, dword ptr [r12 - 0x18]
      9e:      	movss	xmm8, dword ptr [r12 - 0x10]
      a5:      	mulss	xmm6, xmm9
      aa:      	addss	xmm6, dword ptr [r12 - 0x14]
      b1:      	movaps	xmm0, xmm6
      b4:      	call	r13
      b7:      	movaps	xmm6, xmm0
      ba:      	movaps	xmm0, xmm8
      be:      	movaps	xmm1, xmm7
      c1:      	call	r13
      c4:      	movss	xmm1, dword ptr [r12 - 0xc]
      cb:      	movss	xmm7, dword ptr [r12 - 0x8]
      d2:      	movss	xmm8, dword ptr [r12]
      d8:      	mulss	xmm6, xmm9
      dd:      	addss	xmm6, dword ptr [r12 - 0x4]
      e4:      	movaps	xmm0, xmm6
      e7:      	call	r13
      ea:      	movaps	xmm6, xmm0
      ed:      	movaps	xmm0, xmm8
      f1:      	movaps	xmm1, xmm7
      f4:      	call	r13
      f7:      	add	rdi, 0x2
      fb:      	add	r12, 0x20
      ff:      	cmp	r15, rdi
     102:      	jne	0x90 <dex_pow_vector_vec2f_dependent+0x90>
     104:      	movaps	xmm2, xmm6
     107:      	mulss	xmm2, dword ptr [rip]   # 0x10f <dex_pow_vector_vec2f_dependent+0x10f>
		000000000000010b:  IMAGE_REL_AMD64_REL32	__real@3c800000
     10f:      	mov	rcx, r14
     112:      	mov	r8, rbx
     115:      	test	r8b, 0x1
     119:      	je	0x14f <dex_pow_vector_vec2f_dependent+0x14f>
     11b:      	shl	rdi, 0x4
     11f:      	movss	xmm1, dword ptr [rcx + rdi]
     124:      	movss	xmm7, dword ptr [rcx + rdi + 0x4]
     12a:      	movss	xmm8, dword ptr [rcx + rdi + 0xc]
     131:      	addss	xmm2, dword ptr [rcx + rdi + 0x8]
     137:      	mov	rdi, qword ptr [rip]    # 0x13e <dex_pow_vector_vec2f_dependent+0x13e>
		000000000000013a:  IMAGE_REL_AMD64_REL32	__imp_powf
     13e:      	movaps	xmm0, xmm2
     141:      	call	rdi
     143:      	movaps	xmm6, xmm0
     146:      	movaps	xmm0, xmm8
     14a:      	movaps	xmm1, xmm7
     14d:      	call	rdi
     14f:      	movss	dword ptr [rsi], xmm6
     153:      	movss	dword ptr [rsi + 0x4], xmm0
     158:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     15d:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     162:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     168:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     16e:      	add	rsp, 0x60
     172:      	pop	rbx
     173:      	pop	rdi
     174:      	pop	rsi
     175:      	pop	r12
     177:      	pop	r13
     179:      	pop	r14
     17b:      	pop	r15
     17d:      	ret
0000000000000000 <dex_pow_vector_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbx
       b:      	sub	rsp, 0x50
       f:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      15:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      1a:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      1f:      	test	r8, r8
      22:      	je	0x124 <dex_pow_vector_vec2f_independent+0x124>
      28:      	mov	rbx, r8
      2b:      	mov	rsi, rdx
      2e:      	mov	rdi, rcx
      31:      	cmp	r8, 0x1
      35:      	jne	0x3f <dex_pow_vector_vec2f_independent+0x3f>
      37:      	xor	r14d, r14d
      3a:      	jmp	0xdf <dex_pow_vector_vec2f_independent+0xdf>
      3f:      	mov	r15, rbx
      42:      	and	r15, -0x2
      46:      	lea	r12, [rdi + 0x1c]
      4a:      	xor	r14d, r14d
      4d:      	mov	r13, qword ptr [rip]    # 0x54 <dex_pow_vector_vec2f_independent+0x54>
		0000000000000050:  IMAGE_REL_AMD64_REL32	__imp_powf
      54:      	nop	word ptr cs:[rax + rax]
      60:      	movss	xmm1, dword ptr [r12 - 0x1c]
      67:      	movss	xmm6, dword ptr [r12 - 0x18]
      6e:      	movss	xmm0, dword ptr [r12 - 0x14]
      75:      	movss	xmm7, dword ptr [r12 - 0x10]
      7c:      	call	r13
      7f:      	movaps	xmm8, xmm0
      83:      	movaps	xmm0, xmm7
      86:      	movaps	xmm1, xmm6
      89:      	call	r13
      8c:      	movss	dword ptr [rsi + 8*r14], xmm8
      92:      	movss	dword ptr [rsi + 8*r14 + 0x4], xmm0
      99:      	movss	xmm1, dword ptr [r12 - 0xc]
      a0:      	movss	xmm6, dword ptr [r12 - 0x8]
      a7:      	movss	xmm0, dword ptr [r12 - 0x4]
      ae:      	movss	xmm7, dword ptr [r12]
      b4:      	call	r13
      b7:      	movaps	xmm8, xmm0
      bb:      	movaps	xmm0, xmm7
      be:      	movaps	xmm1, xmm6
      c1:      	call	r13
      c4:      	movss	dword ptr [rsi + 8*r14 + 0x8], xmm8
      cb:      	movss	dword ptr [rsi + 8*r14 + 0xc], xmm0
      d2:      	add	r14, 0x2
      d6:      	add	r12, 0x20
      da:      	cmp	r15, r14
      dd:      	jne	0x60 <dex_pow_vector_vec2f_independent+0x60>
      df:      	test	bl, 0x1
      e2:      	je	0x124 <dex_pow_vector_vec2f_independent+0x124>
      e4:      	mov	rax, r14
      e7:      	shl	rax, 0x4
      eb:      	movss	xmm1, dword ptr [rdi + rax]
      f0:      	movss	xmm6, dword ptr [rdi + rax + 0x4]
      f6:      	movss	xmm0, dword ptr [rdi + rax + 0x8]
      fc:      	movss	xmm7, dword ptr [rdi + rax + 0xc]
     102:      	mov	rdi, qword ptr [rip]    # 0x109 <dex_pow_vector_vec2f_independent+0x109>
		0000000000000105:  IMAGE_REL_AMD64_REL32	__imp_powf
     109:      	call	rdi
     10b:      	movaps	xmm8, xmm0
     10f:      	movaps	xmm0, xmm7
     112:      	movaps	xmm1, xmm6
     115:      	call	rdi
     117:      	movss	dword ptr [rsi + 8*r14], xmm8
     11d:      	movss	dword ptr [rsi + 8*r14 + 0x4], xmm0
     124:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     129:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     12e:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     134:      	add	rsp, 0x50
     138:      	pop	rbx
     139:      	pop	rdi
     13a:      	pop	rsi
     13b:      	pop	r12
     13d:      	pop	r13
     13f:      	pop	r14
     141:      	pop	r15
     143:      	ret
0000000000000000 <dex_select_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x46 <dex_select_vec2d2_independent+0x46>
       5:      	add	rcx, 0x40
       9:      	add	rdx, 0x10
       d:      	nop	dword ptr [rax]
      10:      	movaps	xmm0, xmmword ptr [rcx - 0x40]
      14:      	movaps	xmm1, xmm0
      17:      	andnps	xmm1, xmmword ptr [rcx - 0x30]
      1b:      	movaps	xmm2, xmmword ptr [rcx - 0x10]
      1f:      	andps	xmm2, xmm0
      22:      	orps	xmm2, xmm1
      25:      	movaps	xmm1, xmm0
      28:      	andnps	xmm1, xmmword ptr [rcx - 0x20]
      2c:      	andps	xmm0, xmmword ptr [rcx]
      2f:      	orps	xmm0, xmm1
      32:      	movaps	xmmword ptr [rdx - 0x10], xmm2
      36:      	movaps	xmmword ptr [rdx], xmm0
      39:      	add	rcx, 0x50
      3d:      	add	rdx, 0x20
      41:      	dec	r8
      44:      	jne	0x10 <dex_select_vec2d2_independent+0x10>
      46:      	ret
0000000000000000 <dex_select_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x77 <dex_select_vec2d4_independent+0x77>
       5:      	add	rcx, 0x90
       c:      	add	rdx, 0x30
      10:      	movaps	xmm0, xmmword ptr [rcx - 0x90]
      17:      	movaps	xmm1, xmmword ptr [rcx - 0x80]
      1b:      	movaps	xmm2, xmm1
      1e:      	andnps	xmm2, xmmword ptr [rcx - 0x60]
      22:      	movaps	xmm3, xmmword ptr [rcx - 0x20]
      26:      	andps	xmm3, xmm1
      29:      	orps	xmm3, xmm2
      2c:      	movaps	xmm2, xmm0
      2f:      	andnps	xmm2, xmmword ptr [rcx - 0x70]
      33:      	movaps	xmm4, xmmword ptr [rcx - 0x30]
      37:      	andps	xmm4, xmm0
      3a:      	orps	xmm4, xmm2
      3d:      	movaps	xmm2, xmm1
      40:      	andnps	xmm2, xmmword ptr [rcx - 0x40]
      44:      	andps	xmm1, xmmword ptr [rcx]
      47:      	orps	xmm1, xmm2
      4a:      	movaps	xmm2, xmm0
      4d:      	andnps	xmm2, xmmword ptr [rcx - 0x50]
      51:      	andps	xmm0, xmmword ptr [rcx - 0x10]
      55:      	orps	xmm0, xmm2
      58:      	movaps	xmmword ptr [rdx - 0x30], xmm4
      5c:      	movaps	xmmword ptr [rdx - 0x20], xmm3
      60:      	movaps	xmmword ptr [rdx - 0x10], xmm0
      64:      	movaps	xmmword ptr [rdx], xmm1
      67:      	add	rcx, 0xa0
      6e:      	add	rdx, 0x40
      72:      	dec	r8
      75:      	jne	0x10 <dex_select_vec2d4_independent+0x10>
      77:      	ret
0000000000000000 <dex_select_vec2d8_independent>:
       0:      	sub	rsp, 0x38
       4:      	movaps	xmmword ptr [rsp + 0x20], xmm8
       a:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       f:      	movaps	xmmword ptr [rsp], xmm6
      13:      	test	r8, r8
      16:      	je	0x113 <dex_select_vec2d8_independent+0x113>
      1c:      	add	rcx, 0x130
      23:      	add	rdx, 0x70
      27:      	nop	word ptr [rax + rax]
      30:      	movaps	xmm3, xmmword ptr [rcx - 0x130]
      37:      	movaps	xmm2, xmmword ptr [rcx - 0x120]
      3e:      	movaps	xmm1, xmmword ptr [rcx - 0x110]
      45:      	movaps	xmm0, xmmword ptr [rcx - 0x100]
      4c:      	movaps	xmm5, xmm0
      4f:      	andnps	xmm5, xmmword ptr [rcx - 0xc0]
      56:      	movaps	xmm4, xmmword ptr [rcx - 0x40]
      5a:      	andps	xmm4, xmm0
      5d:      	orps	xmm4, xmm5
      60:      	movaps	xmm6, xmm1
      63:      	andnps	xmm6, xmmword ptr [rcx - 0xd0]
      6a:      	movaps	xmm5, xmmword ptr [rcx - 0x50]
      6e:      	andps	xmm5, xmm1
      71:      	orps	xmm5, xmm6
      74:      	movaps	xmm7, xmm2
      77:      	andnps	xmm7, xmmword ptr [rcx - 0xe0]
      7e:      	movaps	xmm6, xmmword ptr [rcx - 0x60]
      82:      	andps	xmm6, xmm2
      85:      	orps	xmm6, xmm7
      88:      	movaps	xmm7, xmm3
      8b:      	andnps	xmm7, xmmword ptr [rcx - 0xf0]
      92:      	movaps	xmm8, xmmword ptr [rcx - 0x70]
      97:      	andps	xmm8, xmm3
      9b:      	orps	xmm8, xmm7
      9f:      	movaps	xmm7, xmm0
      a2:      	andnps	xmm7, xmmword ptr [rcx - 0x80]
      a6:      	andps	xmm0, xmmword ptr [rcx]
      a9:      	orps	xmm0, xmm7
      ac:      	movaps	xmm7, xmm1
      af:      	andnps	xmm7, xmmword ptr [rcx - 0x90]
      b6:      	andps	xmm1, xmmword ptr [rcx - 0x10]
      ba:      	orps	xmm1, xmm7
      bd:      	movaps	xmm7, xmm2
      c0:      	andnps	xmm7, xmmword ptr [rcx - 0xa0]
      c7:      	andps	xmm2, xmmword ptr [rcx - 0x20]
      cb:      	orps	xmm2, xmm7
      ce:      	movaps	xmm7, xmm3
      d1:      	andnps	xmm7, xmmword ptr [rcx - 0xb0]
      d8:      	andps	xmm3, xmmword ptr [rcx - 0x30]
      dc:      	orps	xmm3, xmm7
      df:      	movaps	xmmword ptr [rdx - 0x70], xmm8
      e4:      	movaps	xmmword ptr [rdx - 0x60], xmm6
      e8:      	movaps	xmmword ptr [rdx - 0x50], xmm5
      ec:      	movaps	xmmword ptr [rdx - 0x40], xmm4
      f0:      	movaps	xmmword ptr [rdx - 0x30], xmm3
      f4:      	movaps	xmmword ptr [rdx - 0x20], xmm2
      f8:      	movaps	xmmword ptr [rdx - 0x10], xmm1
      fc:      	movaps	xmmword ptr [rdx], xmm0
      ff:      	add	rcx, 0x140
     106:      	sub	rdx, -0x80
     10a:      	dec	r8
     10d:      	jne	0x30 <dex_select_vec2d8_independent+0x30>
     113:      	movaps	xmm6, xmmword ptr [rsp]
     117:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     11c:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     122:      	add	rsp, 0x38
     126:      	ret
0000000000000000 <dex_select_vec2d_independent>:
       0:      	push	rsi
       1:      	test	r8, r8
       4:      	je	0xf1 <dex_select_vec2d_independent+0xf1>
       a:      	cmp	r8, 0x1
       e:      	jne	0x17 <dex_select_vec2d_independent+0x17>
      10:      	xor	eax, eax
      12:      	jmp	0xab <dex_select_vec2d_independent+0xab>
      17:      	mov	r9, r8
      1a:      	and	r9, -0x2
      1e:      	lea	r10, [rcx + 0x40]
      22:      	lea	r11, [rdx + 0x10]
      26:      	xor	eax, eax
      28:      	nop	dword ptr [rax + rax]
      30:      	movzx	esi, byte ptr [r10 - 0x40]
      35:      	movd	xmm0, esi
      39:      	pshufd	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
      3e:      	pslld	xmm0, 0x1f
      43:      	psrad	xmm0, 0x1f
      48:      	movdqu	xmm1, xmmword ptr [r10 - 0x38]
      4e:      	movdqu	xmm2, xmmword ptr [r10 - 0x28]
      54:      	pand	xmm2, xmm0
      58:      	pandn	xmm0, xmm1
      5c:      	por	xmm0, xmm2
      60:      	movdqu	xmmword ptr [r11 - 0x10], xmm0
      66:      	movzx	esi, byte ptr [r10 - 0x18]
      6b:      	movd	xmm0, esi
      6f:      	pshufd	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
      74:      	pslld	xmm0, 0x1f
      79:      	psrad	xmm0, 0x1f
      7e:      	movdqu	xmm1, xmmword ptr [r10 - 0x10]
      84:      	movdqu	xmm2, xmmword ptr [r10]
      89:      	pand	xmm2, xmm0
      8d:      	pandn	xmm0, xmm1
      91:      	por	xmm0, xmm2
      95:      	movdqu	xmmword ptr [r11], xmm0
      9a:      	add	rax, 0x2
      9e:      	add	r10, 0x50
      a2:      	add	r11, 0x20
      a6:      	cmp	r9, rax
      a9:      	jne	0x30 <dex_select_vec2d_independent+0x30>
      ab:      	test	r8b, 0x1
      af:      	je	0xf1 <dex_select_vec2d_independent+0xf1>
      b1:      	lea	r8, [rax + 4*rax]
      b5:      	shl	rax, 0x4
      b9:      	movzx	r9d, byte ptr [rcx + 8*r8]
      be:      	movd	xmm0, r9d
      c3:      	pshufd	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
      c8:      	pslld	xmm0, 0x1f
      cd:      	psrad	xmm0, 0x1f
      d2:      	movdqu	xmm1, xmmword ptr [rcx + 8*r8 + 0x8]
      d9:      	movdqu	xmm2, xmmword ptr [rcx + 8*r8 + 0x18]
      e0:      	pand	xmm2, xmm0
      e4:      	pandn	xmm0, xmm1
      e8:      	por	xmm0, xmm2
      ec:      	movdqu	xmmword ptr [rdx + rax], xmm0
      f1:      	pop	rsi
      f2:      	ret
0000000000000000 <dex_select_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x46 <dex_select_vec2f4_independent+0x46>
       5:      	add	rcx, 0x40
       9:      	add	rdx, 0x10
       d:      	nop	dword ptr [rax]
      10:      	movaps	xmm0, xmmword ptr [rcx - 0x40]
      14:      	movaps	xmm1, xmm0
      17:      	andnps	xmm1, xmmword ptr [rcx - 0x30]
      1b:      	movaps	xmm2, xmmword ptr [rcx - 0x10]
      1f:      	andps	xmm2, xmm0
      22:      	orps	xmm2, xmm1
      25:      	movaps	xmm1, xmm0
      28:      	andnps	xmm1, xmmword ptr [rcx - 0x20]
      2c:      	andps	xmm0, xmmword ptr [rcx]
      2f:      	orps	xmm0, xmm1
      32:      	movaps	xmmword ptr [rdx - 0x10], xmm2
      36:      	movaps	xmmword ptr [rdx], xmm0
      39:      	add	rcx, 0x50
      3d:      	add	rdx, 0x20
      41:      	dec	r8
      44:      	jne	0x10 <dex_select_vec2f4_independent+0x10>
      46:      	ret
0000000000000000 <dex_select_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x77 <dex_select_vec2f8_independent+0x77>
       5:      	add	rcx, 0x90
       c:      	add	rdx, 0x30
      10:      	movaps	xmm0, xmmword ptr [rcx - 0x90]
      17:      	movaps	xmm1, xmmword ptr [rcx - 0x80]
      1b:      	movaps	xmm2, xmm1
      1e:      	andnps	xmm2, xmmword ptr [rcx - 0x60]
      22:      	movaps	xmm3, xmmword ptr [rcx - 0x20]
      26:      	andps	xmm3, xmm1
      29:      	orps	xmm3, xmm2
      2c:      	movaps	xmm2, xmm0
      2f:      	andnps	xmm2, xmmword ptr [rcx - 0x70]
      33:      	movaps	xmm4, xmmword ptr [rcx - 0x30]
      37:      	andps	xmm4, xmm0
      3a:      	orps	xmm4, xmm2
      3d:      	movaps	xmm2, xmm1
      40:      	andnps	xmm2, xmmword ptr [rcx - 0x40]
      44:      	andps	xmm1, xmmword ptr [rcx]
      47:      	orps	xmm1, xmm2
      4a:      	movaps	xmm2, xmm0
      4d:      	andnps	xmm2, xmmword ptr [rcx - 0x50]
      51:      	andps	xmm0, xmmword ptr [rcx - 0x10]
      55:      	orps	xmm0, xmm2
      58:      	movaps	xmmword ptr [rdx - 0x30], xmm4
      5c:      	movaps	xmmword ptr [rdx - 0x20], xmm3
      60:      	movaps	xmmword ptr [rdx - 0x10], xmm0
      64:      	movaps	xmmword ptr [rdx], xmm1
      67:      	add	rcx, 0xa0
      6e:      	add	rdx, 0x40
      72:      	dec	r8
      75:      	jne	0x10 <dex_select_vec2f8_independent+0x10>
      77:      	ret
0000000000000000 <dex_select_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0xea <dex_select_vec2f_independent+0xea>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_select_vec2f_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0xa9 <dex_select_vec2f_independent+0xa9>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	lea	r10, [rcx + 0x20]
      21:      	xor	eax, eax
      23:      	nop	word ptr cs:[rax + rax]
      30:      	movq	xmm0, qword ptr [r10 - 0x1c]
      36:      	movq	xmm1, qword ptr [r10 - 0x14]
      3c:      	movzx	r11d, byte ptr [r10 - 0x20]
      41:      	movd	xmm2, r11d
      46:      	pshufd	xmm2, xmm2, 0x50        # xmm2 = xmm2[0,0,1,1]
      4b:      	pslld	xmm2, 0x1f
      50:      	psrad	xmm2, 0x1f
      55:      	pand	xmm1, xmm2
      59:      	pandn	xmm2, xmm0
      5d:      	por	xmm2, xmm1
      61:      	movq	qword ptr [rdx + 8*rax], xmm2
      66:      	movq	xmm0, qword ptr [r10 - 0x8]
      6c:      	movq	xmm1, qword ptr [r10]
      71:      	movzx	r11d, byte ptr [r10 - 0xc]
      76:      	movd	xmm2, r11d
      7b:      	pshufd	xmm2, xmm2, 0x50        # xmm2 = xmm2[0,0,1,1]
      80:      	pslld	xmm2, 0x1f
      85:      	psrad	xmm2, 0x1f
      8a:      	pand	xmm1, xmm2
      8e:      	pandn	xmm2, xmm0
      92:      	por	xmm2, xmm1
      96:      	movq	qword ptr [rdx + 8*rax + 0x8], xmm2
      9c:      	add	rax, 0x2
      a0:      	add	r10, 0x28
      a4:      	cmp	r9, rax
      a7:      	jne	0x30 <dex_select_vec2f_independent+0x30>
      a9:      	test	r8b, 0x1
      ad:      	je	0xea <dex_select_vec2f_independent+0xea>
      af:      	lea	r8, [rax + 4*rax]
      b3:      	movq	xmm0, qword ptr [rcx + 4*r8 + 0x4]
      ba:      	movq	xmm1, qword ptr [rcx + 4*r8 + 0xc]
      c1:      	movzx	ecx, byte ptr [rcx + 4*r8]
      c6:      	movd	xmm2, ecx
      ca:      	pshufd	xmm2, xmm2, 0x50        # xmm2 = xmm2[0,0,1,1]
      cf:      	pslld	xmm2, 0x1f
      d4:      	psrad	xmm2, 0x1f
      d9:      	pand	xmm1, xmm2
      dd:      	pandn	xmm2, xmm0
      e1:      	por	xmm2, xmm1
      e5:      	movq	qword ptr [rdx + 8*rax], xmm2
      ea:      	ret
0000000000000000 <dex_step_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x55 <dex_step_vec2d2_independent+0x55>
       5:      	mov	eax, 0x10
       a:      	movapd	xmm0, xmmword ptr [rip] # 0x12 <dex_step_vec2d2_independent+0x12>
		000000000000000e:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      12:      	nop	word ptr cs:[rax + rax]
      20:      	movapd	xmm1, xmmword ptr [rcx + 2*rax - 0x20]
      26:      	movapd	xmm2, xmmword ptr [rcx + 2*rax - 0x10]
      2c:      	cmpnltpd	xmm1, xmmword ptr [rcx + 2*rax]
      32:      	andpd	xmm1, xmm0
      36:      	cmpnltpd	xmm2, xmmword ptr [rcx + 2*rax + 0x10]
      3d:      	andpd	xmm2, xmm0
      41:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm1
      47:      	movapd	xmmword ptr [rdx + rax], xmm2
      4c:      	add	rax, 0x20
      50:      	dec	r8
      53:      	jne	0x20 <dex_step_vec2d2_independent+0x20>
      55:      	ret
0000000000000000 <dex_step_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x83 <dex_step_vec2d4_independent+0x83>
       5:      	mov	eax, 0x30
       a:      	movapd	xmm0, xmmword ptr [rip] # 0x12 <dex_step_vec2d4_independent+0x12>
		000000000000000e:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      12:      	nop	word ptr cs:[rax + rax]
      20:      	movapd	xmm1, xmmword ptr [rcx + 2*rax - 0x60]
      26:      	movapd	xmm2, xmmword ptr [rcx + 2*rax - 0x50]
      2c:      	movapd	xmm3, xmmword ptr [rcx + 2*rax - 0x40]
      32:      	movapd	xmm4, xmmword ptr [rcx + 2*rax - 0x30]
      38:      	cmpnltpd	xmm2, xmmword ptr [rcx + 2*rax - 0x10]
      3f:      	andpd	xmm2, xmm0
      43:      	cmpnltpd	xmm1, xmmword ptr [rcx + 2*rax - 0x20]
      4a:      	andpd	xmm1, xmm0
      4e:      	cmpnltpd	xmm4, xmmword ptr [rcx + 2*rax + 0x10]
      55:      	cmpnltpd	xmm3, xmmword ptr [rcx + 2*rax]
      5b:      	andpd	xmm4, xmm0
      5f:      	andpd	xmm3, xmm0
      63:      	movapd	xmmword ptr [rdx + rax - 0x30], xmm1
      69:      	movapd	xmmword ptr [rdx + rax - 0x20], xmm2
      6f:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm3
      75:      	movapd	xmmword ptr [rdx + rax], xmm4
      7a:      	add	rax, 0x40
      7e:      	dec	r8
      81:      	jne	0x20 <dex_step_vec2d4_independent+0x20>
      83:      	ret
0000000000000000 <dex_step_vec2d8_independent>:
       0:      	sub	rsp, 0x38
       4:      	movapd	xmmword ptr [rsp + 0x20], xmm8
       b:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      11:      	movapd	xmmword ptr [rsp], xmm6
      16:      	test	r8, r8
      19:      	je	0x109 <dex_step_vec2d8_independent+0x109>
      1f:      	mov	eax, 0x70
      24:      	movapd	xmm0, xmmword ptr [rip] # 0x2c <dex_step_vec2d8_independent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      2c:      	nop	dword ptr [rax]
      30:      	movapd	xmm4, xmmword ptr [rcx + 2*rax - 0xe0]
      39:      	movapd	xmm3, xmmword ptr [rcx + 2*rax - 0xd0]
      42:      	movapd	xmm2, xmmword ptr [rcx + 2*rax - 0xc0]
      4b:      	movapd	xmm1, xmmword ptr [rcx + 2*rax - 0xb0]
      54:      	movapd	xmm8, xmmword ptr [rcx + 2*rax - 0xa0]
      5e:      	movapd	xmm7, xmmword ptr [rcx + 2*rax - 0x90]
      67:      	movapd	xmm6, xmmword ptr [rcx + 2*rax - 0x80]
      6d:      	movapd	xmm5, xmmword ptr [rcx + 2*rax - 0x70]
      73:      	cmpnltpd	xmm1, xmmword ptr [rcx + 2*rax - 0x30]
      7a:      	andpd	xmm1, xmm0
      7e:      	cmpnltpd	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
      85:      	andpd	xmm2, xmm0
      89:      	cmpnltpd	xmm3, xmmword ptr [rcx + 2*rax - 0x50]
      90:      	cmpnltpd	xmm4, xmmword ptr [rcx + 2*rax - 0x60]
      97:      	andpd	xmm3, xmm0
      9b:      	andpd	xmm4, xmm0
      9f:      	cmpnltpd	xmm5, xmmword ptr [rcx + 2*rax + 0x10]
      a6:      	andpd	xmm5, xmm0
      aa:      	cmpnltpd	xmm6, xmmword ptr [rcx + 2*rax]
      b0:      	andpd	xmm6, xmm0
      b4:      	cmpnltpd	xmm7, xmmword ptr [rcx + 2*rax - 0x10]
      bb:      	cmpnltpd	xmm8, xmmword ptr [rcx + 2*rax - 0x20]
      c3:      	andpd	xmm7, xmm0
      c7:      	andpd	xmm8, xmm0
      cc:      	movapd	xmmword ptr [rdx + rax - 0x70], xmm4
      d2:      	movapd	xmmword ptr [rdx + rax - 0x60], xmm3
      d8:      	movapd	xmmword ptr [rdx + rax - 0x50], xmm2
      de:      	movapd	xmmword ptr [rdx + rax - 0x40], xmm1
      e4:      	movapd	xmmword ptr [rdx + rax - 0x30], xmm8
      eb:      	movapd	xmmword ptr [rdx + rax - 0x20], xmm7
      f1:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm6
      f7:      	movapd	xmmword ptr [rdx + rax], xmm5
      fc:      	sub	rax, -0x80
     100:      	dec	r8
     103:      	jne	0x30 <dex_step_vec2d8_independent+0x30>
     109:      	movaps	xmm6, xmmword ptr [rsp]
     10d:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     112:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     118:      	add	rsp, 0x38
     11c:      	ret
0000000000000000 <dex_step_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x55 <dex_step_vec2d_independent+0x55>
       5:      	mov	eax, 0x8
       a:      	movsd	xmm0, qword ptr [rip]   # 0x12 <dex_step_vec2d_independent+0x12>
		000000000000000e:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      12:      	nop	word ptr cs:[rax + rax]
      20:      	movsd	xmm1, qword ptr [rcx + 2*rax]
      25:      	movsd	xmm2, qword ptr [rcx + 2*rax + 0x8]
      2b:      	cmplesd	xmm1, qword ptr [rcx + 2*rax - 0x10]
      32:      	andpd	xmm1, xmm0
      36:      	cmplesd	xmm2, qword ptr [rcx + 2*rax - 0x8]
      3d:      	andpd	xmm2, xmm0
      41:      	movlpd	qword ptr [rdx + rax - 0x8], xmm1
      47:      	movlpd	qword ptr [rdx + rax], xmm2
      4c:      	add	rax, 0x10
      50:      	dec	r8
      53:      	jne	0x20 <dex_step_vec2d_independent+0x20>
      55:      	ret
0000000000000000 <dex_step_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x4d <dex_step_vec2f4_independent+0x4d>
       5:      	mov	eax, 0x10
       a:      	movaps	xmm0, xmmword ptr [rip] # 0x11 <dex_step_vec2f4_independent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
      11:      	nop	word ptr cs:[rax + rax]
      20:      	movaps	xmm1, xmmword ptr [rcx + 2*rax - 0x20]
      25:      	movaps	xmm2, xmmword ptr [rcx + 2*rax - 0x10]
      2a:      	cmpnltps	xmm1, xmmword ptr [rcx + 2*rax]
      2f:      	andps	xmm1, xmm0
      32:      	cmpnltps	xmm2, xmmword ptr [rcx + 2*rax + 0x10]
      38:      	andps	xmm2, xmm0
      3b:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm1
      40:      	movaps	xmmword ptr [rdx + rax], xmm2
      44:      	add	rax, 0x20
      48:      	dec	r8
      4b:      	jne	0x20 <dex_step_vec2f4_independent+0x20>
      4d:      	ret
0000000000000000 <dex_step_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x73 <dex_step_vec2f8_independent+0x73>
       5:      	mov	eax, 0x30
       a:      	movaps	xmm0, xmmword ptr [rip] # 0x11 <dex_step_vec2f8_independent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
      11:      	nop	word ptr cs:[rax + rax]
      20:      	movaps	xmm1, xmmword ptr [rcx + 2*rax - 0x60]
      25:      	movaps	xmm2, xmmword ptr [rcx + 2*rax - 0x50]
      2a:      	movaps	xmm3, xmmword ptr [rcx + 2*rax - 0x40]
      2f:      	movaps	xmm4, xmmword ptr [rcx + 2*rax - 0x30]
      34:      	cmpnltps	xmm2, xmmword ptr [rcx + 2*rax - 0x10]
      3a:      	andps	xmm2, xmm0
      3d:      	cmpnltps	xmm1, xmmword ptr [rcx + 2*rax - 0x20]
      43:      	andps	xmm1, xmm0
      46:      	cmpnltps	xmm4, xmmword ptr [rcx + 2*rax + 0x10]
      4c:      	cmpnltps	xmm3, xmmword ptr [rcx + 2*rax]
      51:      	andps	xmm4, xmm0
      54:      	andps	xmm3, xmm0
      57:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm1
      5c:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm2
      61:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm3
      66:      	movaps	xmmword ptr [rdx + rax], xmm4
      6a:      	add	rax, 0x40
      6e:      	dec	r8
      71:      	jne	0x20 <dex_step_vec2f8_independent+0x20>
      73:      	ret
0000000000000000 <dex_step_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0xd6 <dex_step_vec2f_independent+0xd6>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_step_vec2f_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x93 <dex_step_vec2f_independent+0x93>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	lea	r10, [rcx + 0x1c]
      21:      	xor	eax, eax
      23:      	movss	xmm0, dword ptr [rip]   # 0x2b <dex_step_vec2f_independent+0x2b>
		0000000000000027:  IMAGE_REL_AMD64_REL32	__real@3f800000
      2b:      	nop	dword ptr [rax + rax]
      30:      	movss	xmm1, dword ptr [r10 - 0x14]
      36:      	cmpless	xmm1, dword ptr [r10 - 0x1c]
      3d:      	movss	xmm2, dword ptr [r10 - 0x10]
      43:      	andps	xmm1, xmm0
      46:      	cmpless	xmm2, dword ptr [r10 - 0x18]
      4d:      	andps	xmm2, xmm0
      50:      	movss	dword ptr [rdx + 8*rax], xmm1
      55:      	movss	dword ptr [rdx + 8*rax + 0x4], xmm2
      5b:      	movss	xmm1, dword ptr [r10 - 0x4]
      61:      	movss	xmm2, dword ptr [r10]
      66:      	cmpless	xmm1, dword ptr [r10 - 0xc]
      6d:      	andps	xmm1, xmm0
      70:      	cmpless	xmm2, dword ptr [r10 - 0x8]
      77:      	andps	xmm2, xmm0
      7a:      	movss	dword ptr [rdx + 8*rax + 0x8], xmm1
      80:      	movss	dword ptr [rdx + 8*rax + 0xc], xmm2
      86:      	add	rax, 0x2
      8a:      	add	r10, 0x20
      8e:      	cmp	r9, rax
      91:      	jne	0x30 <dex_step_vec2f_independent+0x30>
      93:      	test	r8b, 0x1
      97:      	je	0xd6 <dex_step_vec2f_independent+0xd6>
      99:      	mov	r8, rax
      9c:      	shl	r8, 0x4
      a0:      	movss	xmm0, dword ptr [rcx + r8 + 0x8]
      a7:      	cmpless	xmm0, dword ptr [rcx + r8]
      ae:      	movss	xmm1, dword ptr [rcx + r8 + 0xc]
      b5:      	movss	xmm2, dword ptr [rip]   # 0xbd <dex_step_vec2f_independent+0xbd>
		00000000000000b9:  IMAGE_REL_AMD64_REL32	__real@3f800000
      bd:      	cmpless	xmm1, dword ptr [rcx + r8 + 0x4]
      c5:      	andps	xmm0, xmm2
      c8:      	andps	xmm1, xmm2
      cb:      	movss	dword ptr [rdx + 8*rax], xmm0
      d0:      	movss	dword ptr [rdx + 8*rax + 0x4], xmm1
      d6:      	ret
0000000000000000 <dex_swizzle_yx_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x77 <dex_swizzle_yx_vec2d2_independent+0x77>
       5:      	cmp	r8, 0x1
       9:      	jne	0xf <dex_swizzle_yx_vec2d2_independent+0xf>
       b:      	xor	eax, eax
       d:      	jmp	0x5b <dex_swizzle_yx_vec2d2_independent+0x5b>
       f:      	mov	r9, r8
      12:      	and	r9, -0x2
      16:      	mov	r10d, 0x30
      1c:      	xor	eax, eax
      1e:      	nop
      20:      	movaps	xmm0, xmmword ptr [rcx + r10 - 0x30]
      26:      	movaps	xmm1, xmmword ptr [rcx + r10 - 0x20]
      2c:      	movaps	xmmword ptr [rdx + r10 - 0x30], xmm1
      32:      	movaps	xmmword ptr [rdx + r10 - 0x20], xmm0
      38:      	movaps	xmm0, xmmword ptr [rcx + r10 - 0x10]
      3e:      	movaps	xmm1, xmmword ptr [rcx + r10]
      43:      	movaps	xmmword ptr [rdx + r10 - 0x10], xmm1
      49:      	movaps	xmmword ptr [rdx + r10], xmm0
      4e:      	add	rax, 0x2
      52:      	add	r10, 0x40
      56:      	cmp	r9, rax
      59:      	jne	0x20 <dex_swizzle_yx_vec2d2_independent+0x20>
      5b:      	test	r8b, 0x1
      5f:      	je	0x77 <dex_swizzle_yx_vec2d2_independent+0x77>
      61:      	shl	rax, 0x5
      65:      	movaps	xmm0, xmmword ptr [rcx + rax]
      69:      	movaps	xmm1, xmmword ptr [rcx + rax + 0x10]
      6e:      	movaps	xmmword ptr [rdx + rax], xmm1
      72:      	movaps	xmmword ptr [rdx + rax + 0x10], xmm0
      77:      	ret
0000000000000000 <dex_swizzle_yx_vec2d4_independent>:
       0:      	sub	rsp, 0x88
       7:      	test	r8, r8
       a:      	je	0x8e <dex_swizzle_yx_vec2d4_independent+0x8e>
      10:      	lea	rax, [rsp + 0x20]
      15:      	add	rcx, 0x20
      19:      	xor	r9d, r9d
      1c:      	nop	dword ptr [rax]
      20:      	movaps	xmm0, xmmword ptr [rcx + r9]
      25:      	movaps	xmm1, xmmword ptr [rcx + r9 + 0x10]
      2b:      	movaps	xmmword ptr [rsp + 0x10], xmm1
      30:      	movaps	xmmword ptr [rsp], xmm0
      34:      	movaps	xmm0, xmmword ptr [rcx + r9 - 0x20]
      3a:      	movaps	xmm1, xmmword ptr [rcx + r9 - 0x10]
      40:      	movaps	xmmword ptr [rax + 0x10], xmm1
      44:      	movaps	xmmword ptr [rax], xmm0
      47:      	movaps	xmm0, xmmword ptr [rsp]
      4b:      	movaps	xmm1, xmmword ptr [rsp + 0x10]
      50:      	movaps	xmm2, xmmword ptr [rsp + 0x20]
      55:      	movaps	xmm3, xmmword ptr [rsp + 0x30]
      5a:      	movaps	xmmword ptr [rsp + 0x70], xmm3
      5f:      	movaps	xmmword ptr [rsp + 0x60], xmm2
      64:      	movaps	xmmword ptr [rsp + 0x50], xmm1
      69:      	movaps	xmmword ptr [rsp + 0x40], xmm0
      6e:      	movaps	xmmword ptr [rdx + r9 + 0x30], xmm3
      74:      	movaps	xmmword ptr [rdx + r9 + 0x20], xmm2
      7a:      	movaps	xmmword ptr [rdx + r9 + 0x10], xmm1
      80:      	movaps	xmmword ptr [rdx + r9], xmm0
      85:      	add	r9, 0x40
      89:      	dec	r8
      8c:      	jne	0x20 <dex_swizzle_yx_vec2d4_independent+0x20>
      8e:      	add	rsp, 0x88
      95:      	ret
0000000000000000 <dex_swizzle_yx_vec2d8_independent>:
       0:      	sub	rsp, 0x108
       7:      	test	r8, r8
       a:      	je	0x148 <dex_swizzle_yx_vec2d8_independent+0x148>
      10:      	lea	rax, [rsp + 0xc0]
      18:      	add	rcx, 0x40
      1c:      	xor	r9d, r9d
      1f:      	nop
      20:      	movaps	xmm0, xmmword ptr [rcx + r9]
      25:      	movaps	xmm1, xmmword ptr [rcx + r9 + 0x10]
      2b:      	movaps	xmm2, xmmword ptr [rcx + r9 + 0x20]
      31:      	movaps	xmm3, xmmword ptr [rcx + r9 + 0x30]
      37:      	movaps	xmmword ptr [rsp + 0xb0], xmm3
      3f:      	movaps	xmmword ptr [rsp + 0xa0], xmm2
      47:      	movaps	xmmword ptr [rsp + 0x90], xmm1
      4f:      	movaps	xmmword ptr [rsp + 0x80], xmm0
      57:      	movaps	xmm0, xmmword ptr [rcx + r9 - 0x40]
      5d:      	movaps	xmm1, xmmword ptr [rcx + r9 - 0x30]
      63:      	movaps	xmm2, xmmword ptr [rcx + r9 - 0x20]
      69:      	movaps	xmm3, xmmword ptr [rcx + r9 - 0x10]
      6f:      	movaps	xmmword ptr [rax + 0x30], xmm3
      73:      	movaps	xmmword ptr [rax + 0x20], xmm2
      77:      	movaps	xmmword ptr [rax + 0x10], xmm1
      7b:      	movaps	xmmword ptr [rax], xmm0
      7e:      	movaps	xmm0, xmmword ptr [rsp + 0xf0]
      86:      	movaps	xmmword ptr [rsp + 0x70], xmm0
      8b:      	movaps	xmm0, xmmword ptr [rsp + 0xe0]
      93:      	movaps	xmmword ptr [rsp + 0x60], xmm0
      98:      	movaps	xmm0, xmmword ptr [rsp + 0xd0]
      a0:      	movaps	xmmword ptr [rsp + 0x50], xmm0
      a5:      	movaps	xmm0, xmmword ptr [rsp + 0xc0]
      ad:      	movaps	xmmword ptr [rsp + 0x40], xmm0
      b2:      	movaps	xmm0, xmmword ptr [rsp + 0x80]
      ba:      	movaps	xmm1, xmmword ptr [rsp + 0x90]
      c2:      	movaps	xmm2, xmmword ptr [rsp + 0xa0]
      ca:      	movaps	xmm3, xmmword ptr [rsp + 0xb0]
      d2:      	movaps	xmmword ptr [rsp + 0x30], xmm3
      d7:      	movaps	xmmword ptr [rsp + 0x20], xmm2
      dc:      	movaps	xmmword ptr [rsp + 0x10], xmm1
      e1:      	movaps	xmmword ptr [rsp], xmm0
      e5:      	movaps	xmm0, xmmword ptr [rsp + 0x70]
      ea:      	movaps	xmmword ptr [rdx + r9 + 0x70], xmm0
      f0:      	movaps	xmm0, xmmword ptr [rsp + 0x60]
      f5:      	movaps	xmmword ptr [rdx + r9 + 0x60], xmm0
      fb:      	movaps	xmm0, xmmword ptr [rsp + 0x50]
     100:      	movaps	xmmword ptr [rdx + r9 + 0x50], xmm0
     106:      	movaps	xmm0, xmmword ptr [rsp + 0x40]
     10b:      	movaps	xmmword ptr [rdx + r9 + 0x40], xmm0
     111:      	movaps	xmm0, xmmword ptr [rsp]
     115:      	movaps	xmm1, xmmword ptr [rsp + 0x10]
     11a:      	movaps	xmm2, xmmword ptr [rsp + 0x20]
     11f:      	movaps	xmm3, xmmword ptr [rsp + 0x30]
     124:      	movaps	xmmword ptr [rdx + r9 + 0x30], xmm3
     12a:      	movaps	xmmword ptr [rdx + r9 + 0x20], xmm2
     130:      	movaps	xmmword ptr [rdx + r9 + 0x10], xmm1
     136:      	movaps	xmmword ptr [rdx + r9], xmm0
     13b:      	sub	r9, -0x80
     13f:      	dec	r8
     142:      	jne	0x20 <dex_swizzle_yx_vec2d8_independent+0x20>
     148:      	add	rsp, 0x108
     14f:      	ret
0000000000000000 <dex_swizzle_yx_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x61 <dex_swizzle_yx_vec2d_independent+0x61>
       5:      	cmp	r8, 0x1
       9:      	jne	0xf <dex_swizzle_yx_vec2d_independent+0xf>
       b:      	xor	eax, eax
       d:      	jmp	0x4b <dex_swizzle_yx_vec2d_independent+0x4b>
       f:      	mov	r9, r8
      12:      	and	r9, -0x2
      16:      	mov	r10d, 0x10
      1c:      	xor	eax, eax
      1e:      	nop
      20:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x10]
      26:      	shufps	xmm0, xmm0, 0x4e        # xmm0 = xmm0[2,3,0,1]
      2a:      	movups	xmmword ptr [rdx + r10 - 0x10], xmm0
      30:      	movups	xmm0, xmmword ptr [rcx + r10]
      35:      	shufps	xmm0, xmm0, 0x4e        # xmm0 = xmm0[2,3,0,1]
      39:      	movups	xmmword ptr [rdx + r10], xmm0
      3e:      	add	rax, 0x2
      42:      	add	r10, 0x20
      46:      	cmp	r9, rax
      49:      	jne	0x20 <dex_swizzle_yx_vec2d_independent+0x20>
      4b:      	test	r8b, 0x1
      4f:      	je	0x61 <dex_swizzle_yx_vec2d_independent+0x61>
      51:      	shl	rax, 0x4
      55:      	movups	xmm0, xmmword ptr [rcx + rax]
      59:      	shufps	xmm0, xmm0, 0x4e        # xmm0 = xmm0[2,3,0,1]
      5d:      	movups	xmmword ptr [rdx + rax], xmm0
      61:      	ret
0000000000000000 <dex_swizzle_yx_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x77 <dex_swizzle_yx_vec2f4_independent+0x77>
       5:      	cmp	r8, 0x1
       9:      	jne	0xf <dex_swizzle_yx_vec2f4_independent+0xf>
       b:      	xor	eax, eax
       d:      	jmp	0x5b <dex_swizzle_yx_vec2f4_independent+0x5b>
       f:      	mov	r9, r8
      12:      	and	r9, -0x2
      16:      	mov	r10d, 0x30
      1c:      	xor	eax, eax
      1e:      	nop
      20:      	movaps	xmm0, xmmword ptr [rcx + r10 - 0x30]
      26:      	movaps	xmm1, xmmword ptr [rcx + r10 - 0x20]
      2c:      	movaps	xmmword ptr [rdx + r10 - 0x30], xmm1
      32:      	movaps	xmmword ptr [rdx + r10 - 0x20], xmm0
      38:      	movaps	xmm0, xmmword ptr [rcx + r10 - 0x10]
      3e:      	movaps	xmm1, xmmword ptr [rcx + r10]
      43:      	movaps	xmmword ptr [rdx + r10 - 0x10], xmm1
      49:      	movaps	xmmword ptr [rdx + r10], xmm0
      4e:      	add	rax, 0x2
      52:      	add	r10, 0x40
      56:      	cmp	r9, rax
      59:      	jne	0x20 <dex_swizzle_yx_vec2f4_independent+0x20>
      5b:      	test	r8b, 0x1
      5f:      	je	0x77 <dex_swizzle_yx_vec2f4_independent+0x77>
      61:      	shl	rax, 0x5
      65:      	movaps	xmm0, xmmword ptr [rcx + rax]
      69:      	movaps	xmm1, xmmword ptr [rcx + rax + 0x10]
      6e:      	movaps	xmmword ptr [rdx + rax], xmm1
      72:      	movaps	xmmword ptr [rdx + rax + 0x10], xmm0
      77:      	ret
0000000000000000 <dex_swizzle_yx_vec2f8_independent>:
       0:      	sub	rsp, 0x88
       7:      	test	r8, r8
       a:      	je	0x8e <dex_swizzle_yx_vec2f8_independent+0x8e>
      10:      	lea	rax, [rsp + 0x20]
      15:      	add	rcx, 0x20
      19:      	xor	r9d, r9d
      1c:      	nop	dword ptr [rax]
      20:      	movaps	xmm0, xmmword ptr [rcx + r9]
      25:      	movaps	xmm1, xmmword ptr [rcx + r9 + 0x10]
      2b:      	movaps	xmmword ptr [rsp + 0x10], xmm1
      30:      	movaps	xmmword ptr [rsp], xmm0
      34:      	movaps	xmm0, xmmword ptr [rcx + r9 - 0x20]
      3a:      	movaps	xmm1, xmmword ptr [rcx + r9 - 0x10]
      40:      	movaps	xmmword ptr [rax + 0x10], xmm1
      44:      	movaps	xmmword ptr [rax], xmm0
      47:      	movaps	xmm0, xmmword ptr [rsp]
      4b:      	movaps	xmm1, xmmword ptr [rsp + 0x10]
      50:      	movaps	xmm2, xmmword ptr [rsp + 0x20]
      55:      	movaps	xmm3, xmmword ptr [rsp + 0x30]
      5a:      	movaps	xmmword ptr [rsp + 0x70], xmm3
      5f:      	movaps	xmmword ptr [rsp + 0x60], xmm2
      64:      	movaps	xmmword ptr [rsp + 0x50], xmm1
      69:      	movaps	xmmword ptr [rsp + 0x40], xmm0
      6e:      	movaps	xmmword ptr [rdx + r9 + 0x30], xmm3
      74:      	movaps	xmmword ptr [rdx + r9 + 0x20], xmm2
      7a:      	movaps	xmmword ptr [rdx + r9 + 0x10], xmm1
      80:      	movaps	xmmword ptr [rdx + r9], xmm0
      85:      	add	r9, 0x40
      89:      	dec	r8
      8c:      	jne	0x20 <dex_swizzle_yx_vec2f8_independent+0x20>
      8e:      	add	rsp, 0x88
      95:      	ret
0000000000000000 <dex_swizzle_yx_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x106 <dex_swizzle_yx_vec2f_independent+0x106>
       9:      	cmp	r8, 0x8
       d:      	jb	0x2d <dex_swizzle_yx_vec2f_independent+0x2d>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	lea	r9, [rcx + 8*r8]
      17:      	cmp	rdx, r9
      1a:      	setb	r9b
      1e:      	cmp	rcx, rax
      21:      	setb	al
      24:      	test	r9b, al
      27:      	je	0xc5 <dex_swizzle_yx_vec2f_independent+0xc5>
      2d:      	xor	eax, eax
      2f:      	mov	r10, r8
      32:      	mov	r9, rax
      35:      	and	r10, 0x3
      39:      	je	0x59 <dex_swizzle_yx_vec2f_independent+0x59>
      3b:      	mov	r9, rax
      3e:      	nop
      40:      	movq	xmm0, qword ptr [rcx + 8*r9]
      46:      	pshufd	xmm0, xmm0, 0xe1        # xmm0 = xmm0[1,0,2,3]
      4b:      	movq	qword ptr [rdx + 8*r9], xmm0
      51:      	inc	r9
      54:      	dec	r10
      57:      	jne	0x40 <dex_swizzle_yx_vec2f_independent+0x40>
      59:      	sub	rax, r8
      5c:      	cmp	rax, -0x4
      60:      	ja	0x106 <dex_swizzle_yx_vec2f_independent+0x106>
      66:      	nop	word ptr cs:[rax + rax]
      70:      	movq	xmm0, qword ptr [rcx + 8*r9]
      76:      	pshufd	xmm0, xmm0, 0xe1        # xmm0 = xmm0[1,0,2,3]
      7b:      	movq	qword ptr [rdx + 8*r9], xmm0
      81:      	movq	xmm0, qword ptr [rcx + 8*r9 + 0x8]
      88:      	pshufd	xmm0, xmm0, 0xe1        # xmm0 = xmm0[1,0,2,3]
      8d:      	movq	qword ptr [rdx + 8*r9 + 0x8], xmm0
      94:      	movq	xmm0, qword ptr [rcx + 8*r9 + 0x10]
      9b:      	pshufd	xmm0, xmm0, 0xe1        # xmm0 = xmm0[1,0,2,3]
      a0:      	movq	qword ptr [rdx + 8*r9 + 0x10], xmm0
      a7:      	movq	xmm0, qword ptr [rcx + 8*r9 + 0x18]
      ae:      	pshufd	xmm0, xmm0, 0xe1        # xmm0 = xmm0[1,0,2,3]
      b3:      	movq	qword ptr [rdx + 8*r9 + 0x18], xmm0
      ba:      	add	r9, 0x4
      be:      	cmp	r8, r9
      c1:      	jne	0x70 <dex_swizzle_yx_vec2f_independent+0x70>
      c3:      	jmp	0x106 <dex_swizzle_yx_vec2f_independent+0x106>
      c5:      	mov	rax, r8
      c8:      	and	rax, -0x4
      cc:      	xor	r9d, r9d
      cf:      	nop
      d0:      	movdqu	xmm0, xmmword ptr [rcx + 8*r9]
      d6:      	movdqu	xmm1, xmmword ptr [rcx + 8*r9 + 0x10]
      dd:      	pshufd	xmm0, xmm0, 0xb1        # xmm0 = xmm0[1,0,3,2]
      e2:      	movdqu	xmmword ptr [rdx + 8*r9], xmm0
      e8:      	pshufd	xmm0, xmm1, 0xb1        # xmm0 = xmm1[1,0,3,2]
      ed:      	movdqu	xmmword ptr [rdx + 8*r9 + 0x10], xmm0
      f4:      	add	r9, 0x4
      f8:      	cmp	rax, r9
      fb:      	jne	0xd0 <dex_swizzle_yx_vec2f_independent+0xd0>
      fd:      	cmp	r8, rax
     100:      	jne	0x2f <dex_swizzle_yx_vec2f_independent+0x2f>
     106:      	ret
0000000000000000 <mag_add_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0xde <mag_add_vec2d2_independent+0xde>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <mag_add_vec2d2_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x9f <mag_add_vec2d2_independent+0x9f>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0x30
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	movupd	xmm0, xmmword ptr [rcx + 2*r10 - 0x60]
      37:      	movupd	xmm1, xmmword ptr [rcx + 2*r10 - 0x50]
      3e:      	movupd	xmm2, xmmword ptr [rcx + 2*r10 - 0x40]
      45:      	addpd	xmm2, xmm0
      49:      	movupd	xmm0, xmmword ptr [rcx + 2*r10 - 0x30]
      50:      	addpd	xmm0, xmm1
      54:      	movupd	xmmword ptr [rdx + r10 - 0x30], xmm2
      5b:      	movupd	xmmword ptr [rdx + r10 - 0x20], xmm0
      62:      	movupd	xmm0, xmmword ptr [rcx + 2*r10 - 0x20]
      69:      	movupd	xmm1, xmmword ptr [rcx + 2*r10 - 0x10]
      70:      	movupd	xmm2, xmmword ptr [rcx + 2*r10]
      76:      	addpd	xmm2, xmm0
      7a:      	movupd	xmm0, xmmword ptr [rcx + 2*r10 + 0x10]
      81:      	addpd	xmm0, xmm1
      85:      	movupd	xmmword ptr [rdx + r10 - 0x10], xmm2
      8c:      	movupd	xmmword ptr [rdx + r10], xmm0
      92:      	add	rax, 0x2
      96:      	add	r10, 0x40
      9a:      	cmp	r9, rax
      9d:      	jne	0x30 <mag_add_vec2d2_independent+0x30>
      9f:      	test	r8b, 0x1
      a3:      	je	0xde <mag_add_vec2d2_independent+0xde>
      a5:      	mov	r8, rax
      a8:      	shl	r8, 0x6
      ac:      	shl	rax, 0x5
      b0:      	movupd	xmm0, xmmword ptr [rcx + r8]
      b6:      	movupd	xmm1, xmmword ptr [rcx + r8 + 0x10]
      bd:      	movupd	xmm2, xmmword ptr [rcx + r8 + 0x20]
      c4:      	addpd	xmm2, xmm0
      c8:      	movupd	xmm0, xmmword ptr [rcx + r8 + 0x30]
      cf:      	addpd	xmm0, xmm1
      d3:      	movupd	xmmword ptr [rdx + rax], xmm2
      d8:      	movupd	xmmword ptr [rdx + rax + 0x10], xmm0
      de:      	ret
0000000000000000 <mag_add_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x6f <mag_add_vec2d4_independent+0x6f>
       5:      	mov	eax, 0x30
       a:      	nop	word ptr [rax + rax]
      10:      	movupd	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      16:      	movupd	xmm1, xmmword ptr [rcx + 2*rax - 0x60]
      1c:      	addpd	xmm1, xmm0
      20:      	movupd	xmm0, xmmword ptr [rcx + 2*rax - 0x50]
      26:      	movupd	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
      2c:      	movupd	xmm3, xmmword ptr [rcx + 2*rax - 0x30]
      32:      	movupd	xmm4, xmmword ptr [rcx + 2*rax - 0x10]
      38:      	addpd	xmm4, xmm0
      3c:      	movupd	xmm0, xmmword ptr [rcx + 2*rax]
      41:      	addpd	xmm0, xmm2
      45:      	movupd	xmm2, xmmword ptr [rcx + 2*rax + 0x10]
      4b:      	addpd	xmm2, xmm3
      4f:      	movupd	xmmword ptr [rdx + rax - 0x30], xmm1
      55:      	movupd	xmmword ptr [rdx + rax - 0x20], xmm4
      5b:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm0
      61:      	movupd	xmmword ptr [rdx + rax], xmm2
      66:      	add	rax, 0x40
      6a:      	dec	r8
      6d:      	jne	0x10 <mag_add_vec2d4_independent+0x10>
      6f:      	ret
0000000000000000 <mag_add_vec2d8_independent>:
       0:      	sub	rsp, 0x38
       4:      	movapd	xmmword ptr [rsp + 0x20], xmm8
       b:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      11:      	movapd	xmmword ptr [rsp], xmm6
      16:      	test	r8, r8
      19:      	je	0x100 <mag_add_vec2d8_independent+0x100>
      1f:      	mov	eax, 0x70
      24:      	nop	word ptr cs:[rax + rax]
      30:      	movupd	xmm0, xmmword ptr [rcx + 2*rax - 0x60]
      36:      	movupd	xmm1, xmmword ptr [rcx + 2*rax - 0xe0]
      3f:      	addpd	xmm1, xmm0
      43:      	movupd	xmm0, xmmword ptr [rcx + 2*rax - 0xd0]
      4c:      	movupd	xmm2, xmmword ptr [rcx + 2*rax - 0xc0]
      55:      	movupd	xmm3, xmmword ptr [rcx + 2*rax - 0xb0]
      5e:      	movupd	xmm4, xmmword ptr [rcx + 2*rax - 0x50]
      64:      	addpd	xmm4, xmm0
      68:      	movupd	xmm0, xmmword ptr [rcx + 2*rax - 0x40]
      6e:      	addpd	xmm0, xmm2
      72:      	movupd	xmm2, xmmword ptr [rcx + 2*rax - 0x30]
      78:      	addpd	xmm2, xmm3
      7c:      	movupd	xmm3, xmmword ptr [rcx + 2*rax - 0xa0]
      85:      	movupd	xmm5, xmmword ptr [rcx + 2*rax - 0x20]
      8b:      	addpd	xmm5, xmm3
      8f:      	movupd	xmm3, xmmword ptr [rcx + 2*rax - 0x90]
      98:      	movupd	xmm6, xmmword ptr [rcx + 2*rax - 0x10]
      9e:      	addpd	xmm6, xmm3
      a2:      	movupd	xmm3, xmmword ptr [rcx + 2*rax - 0x80]
      a8:      	movupd	xmm7, xmmword ptr [rcx + 2*rax]
      ad:      	addpd	xmm7, xmm3
      b1:      	movupd	xmm3, xmmword ptr [rcx + 2*rax - 0x70]
      b7:      	movupd	xmm8, xmmword ptr [rcx + 2*rax + 0x10]
      be:      	addpd	xmm8, xmm3
      c3:      	movupd	xmmword ptr [rdx + rax - 0x70], xmm1
      c9:      	movupd	xmmword ptr [rdx + rax - 0x60], xmm4
      cf:      	movupd	xmmword ptr [rdx + rax - 0x50], xmm0
      d5:      	movupd	xmmword ptr [rdx + rax - 0x40], xmm2
      db:      	movupd	xmmword ptr [rdx + rax - 0x30], xmm5
      e1:      	movupd	xmmword ptr [rdx + rax - 0x20], xmm6
      e7:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm7
      ed:      	movupd	xmmword ptr [rdx + rax], xmm8
      f3:      	sub	rax, -0x80
      f7:      	dec	r8
      fa:      	jne	0x30 <mag_add_vec2d8_independent+0x30>
     100:      	movaps	xmm6, xmmword ptr [rsp]
     104:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     109:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     10f:      	add	rsp, 0x38
     113:      	ret
0000000000000000 <mag_add_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x2b <mag_add_vec2d_dependent+0x2b>
       5:      	cmp	r8, 0x1
       9:      	jne	0x3b <mag_add_vec2d_dependent+0x3b>
       b:      	movsd	xmm1, qword ptr [rip]   # 0x13 <mag_add_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x5
      1c:      	test	r8b, 0x1
      20:      	jne	0xa5 <mag_add_vec2d_dependent+0xa5>
      26:      	jmp	0xb8 <mag_add_vec2d_dependent+0xb8>
      2b:      	xorps	xmm0, xmm0
      2e:      	xorps	xmm1, xmm1
      31:      	movsd	qword ptr [rdx], xmm0
      35:      	movsd	qword ptr [rdx + 0x8], xmm1
      3a:      	ret
      3b:      	mov	r9, r8
      3e:      	and	r9, -0x2
      42:      	lea	r10, [rcx + 0x30]
      46:      	movsd	xmm0, qword ptr [rip]   # 0x4e <mag_add_vec2d_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      4e:      	xor	eax, eax
      50:      	movsd	xmm1, qword ptr [rip]   # 0x58 <mag_add_vec2d_dependent+0x58>
		0000000000000054:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      58:      	nop	dword ptr [rax + rax]
      60:      	mulsd	xmm0, xmm1
      64:      	addsd	xmm0, qword ptr [r10 - 0x20]
      6a:      	addsd	xmm0, qword ptr [r10 - 0x30]
      70:      	mulsd	xmm0, xmm1
      74:      	addsd	xmm0, qword ptr [r10]
      79:      	addsd	xmm0, qword ptr [r10 - 0x10]
      7f:      	add	rax, 0x2
      83:      	add	r10, 0x40
      87:      	cmp	r9, rax
      8a:      	jne	0x60 <mag_add_vec2d_dependent+0x60>
      8c:      	movsd	xmm1, qword ptr [rip]   # 0x94 <mag_add_vec2d_dependent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      94:      	mulsd	xmm1, xmm0
      98:      	mov	r9, r8
      9b:      	shl	r9, 0x5
      9f:      	test	r8b, 0x1
      a3:      	je	0xb8 <mag_add_vec2d_dependent+0xb8>
      a5:      	shl	rax, 0x5
      a9:      	addsd	xmm1, qword ptr [rcx + rax + 0x10]
      af:      	addsd	xmm1, qword ptr [rcx + rax]
      b4:      	movapd	xmm0, xmm1
      b8:      	movsd	xmm1, qword ptr [rcx + r9 - 0x18]
      bf:      	addsd	xmm1, qword ptr [rcx + r9 - 0x8]
      c6:      	movsd	qword ptr [rdx], xmm0
      ca:      	movsd	qword ptr [rdx + 0x8], xmm1
      cf:      	ret
0000000000000000 <mag_add_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x84 <mag_add_vec2d_independent+0x84>
       5:      	cmp	r8, 0x1
       9:      	jne	0xf <mag_add_vec2d_independent+0xf>
       b:      	xor	eax, eax
       d:      	jmp	0x5d <mag_add_vec2d_independent+0x5d>
       f:      	mov	r9, r8
      12:      	and	r9, -0x2
      16:      	mov	r10d, 0x10
      1c:      	xor	eax, eax
      1e:      	nop
      20:      	movupd	xmm0, xmmword ptr [rcx + 2*r10 - 0x20]
      27:      	movupd	xmm1, xmmword ptr [rcx + 2*r10 - 0x10]
      2e:      	addpd	xmm1, xmm0
      32:      	movupd	xmmword ptr [rdx + r10 - 0x10], xmm1
      39:      	movupd	xmm0, xmmword ptr [rcx + 2*r10]
      3f:      	movupd	xmm1, xmmword ptr [rcx + 2*r10 + 0x10]
      46:      	addpd	xmm1, xmm0
      4a:      	movupd	xmmword ptr [rdx + r10], xmm1
      50:      	add	rax, 0x2
      54:      	add	r10, 0x20
      58:      	cmp	r9, rax
      5b:      	jne	0x20 <mag_add_vec2d_independent+0x20>
      5d:      	test	r8b, 0x1
      61:      	je	0x84 <mag_add_vec2d_independent+0x84>
      63:      	mov	r8, rax
      66:      	shl	r8, 0x5
      6a:      	shl	rax, 0x4
      6e:      	movupd	xmm0, xmmword ptr [rcx + r8]
      74:      	movupd	xmm1, xmmword ptr [rcx + r8 + 0x10]
      7b:      	addpd	xmm1, xmm0
      7f:      	movupd	xmmword ptr [rdx + rax], xmm1
      84:      	ret
0000000000000000 <mag_add_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x7b <mag_add_vec2f4_independent+0x7b>
       5:      	cmp	r8, 0x1
       9:      	je	0x31 <mag_add_vec2f4_independent+0x31>
       b:      	mov	rax, r8
       e:      	shl	rax, 0x5
      12:      	add	rax, rdx
      15:      	mov	r9, r8
      18:      	shl	r9, 0x6
      1c:      	add	r9, rcx
      1f:      	cmp	rdx, r9
      22:      	setb	r9b
      26:      	cmp	rcx, rax
      29:      	setb	al
      2c:      	test	r9b, al
      2f:      	je	0x7c <mag_add_vec2f4_independent+0x7c>
      31:      	xor	eax, eax
      33:      	mov	r9, rax
      36:      	shl	r9, 0x6
      3a:      	add	rcx, r9
      3d:      	sub	r8, rax
      40:      	shl	rax, 0x5
      44:      	add	rdx, rax
      47:      	mov	eax, 0x10
      4c:      	nop	dword ptr [rax]
      50:      	movups	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      55:      	movups	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      5a:      	movups	xmm2, xmmword ptr [rcx + 2*rax]
      5e:      	addps	xmm2, xmm0
      61:      	movups	xmm0, xmmword ptr [rcx + 2*rax + 0x10]
      66:      	addps	xmm0, xmm1
      69:      	movups	xmmword ptr [rdx + rax - 0x10], xmm2
      6e:      	movups	xmmword ptr [rdx + rax], xmm0
      72:      	add	rax, 0x20
      76:      	dec	r8
      79:      	jne	0x50 <mag_add_vec2f4_independent+0x50>
      7b:      	ret
      7c:      	mov	rax, r8
      7f:      	and	rax, -0x2
      83:      	xor	r9d, r9d
      86:      	mov	r10, rax
      89:      	nop	dword ptr [rax]
      90:      	movsd	xmm0, qword ptr [rcx + 2*r9 + 0x40]
      97:      	movsd	xmm1, qword ptr [rcx + 2*r9]
      9d:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
      a0:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x60]
      a7:      	movsd	xmm0, qword ptr [rcx + 2*r9 + 0x20]
      ae:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
      b1:      	addps	xmm0, xmm1
      b4:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x48]
      bb:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x8]
      c2:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
      c5:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x68]
      cc:      	movsd	xmm3, qword ptr [rcx + 2*r9 + 0x28]
      d3:      	unpcklps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0],xmm3[1],xmm1[1]
      d6:      	addps	xmm3, xmm2
      d9:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x50]
      e0:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x10]
      e7:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
      ea:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x70]
      f1:      	movsd	xmm4, qword ptr [rcx + 2*r9 + 0x30]
      f8:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
      fb:      	addps	xmm4, xmm2
      fe:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x58]
     105:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x18]
     10c:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     10f:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x78]
     116:      	movsd	xmm5, qword ptr [rcx + 2*r9 + 0x38]
     11d:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     120:      	addps	xmm5, xmm2
     123:      	movaps	xmm1, xmm0
     126:      	shufps	xmm1, xmm3, 0x88        # xmm1 = xmm1[0,2],xmm3[0,2]
     12a:      	movaps	xmm2, xmm4
     12d:      	shufps	xmm2, xmm5, 0x88        # xmm2 = xmm2[0,2],xmm5[0,2]
     131:      	shufps	xmm0, xmm3, 0xdd        # xmm0 = xmm0[1,3],xmm3[1,3]
     135:      	shufps	xmm4, xmm5, 0xdd        # xmm4 = xmm4[1,3],xmm5[1,3]
     139:      	movups	xmmword ptr [rdx + r9 + 0x30], xmm4
     13f:      	movups	xmmword ptr [rdx + r9 + 0x20], xmm0
     145:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm2
     14b:      	movups	xmmword ptr [rdx + r9], xmm1
     150:      	add	r9, 0x40
     154:      	add	r10, -0x2
     158:      	jne	0x90 <mag_add_vec2f4_independent+0x90>
     15e:      	cmp	r8, rax
     161:      	je	0x7b <mag_add_vec2f4_independent+0x7b>
     167:      	jmp	0x33 <mag_add_vec2f4_independent+0x33>
0000000000000000 <mag_add_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x5f <mag_add_vec2f8_independent+0x5f>
       5:      	mov	eax, 0x30
       a:      	nop	word ptr [rax + rax]
      10:      	movups	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      15:      	movups	xmm1, xmmword ptr [rcx + 2*rax - 0x60]
      1a:      	addps	xmm1, xmm0
      1d:      	movups	xmm0, xmmword ptr [rcx + 2*rax - 0x50]
      22:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
      27:      	movups	xmm3, xmmword ptr [rcx + 2*rax - 0x30]
      2c:      	movups	xmm4, xmmword ptr [rcx + 2*rax - 0x10]
      31:      	addps	xmm4, xmm0
      34:      	movups	xmm0, xmmword ptr [rcx + 2*rax]
      38:      	addps	xmm0, xmm2
      3b:      	movups	xmm2, xmmword ptr [rcx + 2*rax + 0x10]
      40:      	addps	xmm2, xmm3
      43:      	movups	xmmword ptr [rdx + rax - 0x30], xmm1
      48:      	movups	xmmword ptr [rdx + rax - 0x20], xmm4
      4d:      	movups	xmmword ptr [rdx + rax - 0x10], xmm0
      52:      	movups	xmmword ptr [rdx + rax], xmm2
      56:      	add	rax, 0x40
      5a:      	dec	r8
      5d:      	jne	0x10 <mag_add_vec2f8_independent+0x10>
      5f:      	ret
0000000000000000 <mag_add_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x21 <mag_add_vec2f_dependent+0x21>
       5:      	cmp	r8, 0x1
       9:      	jne	0x28 <mag_add_vec2f_dependent+0x28>
       b:      	movss	xmm1, dword ptr [rip]   # 0x13 <mag_add_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3b800000
      13:      	xor	r9d, r9d
      16:      	test	r8b, 0x1
      1a:      	jne	0x96 <mag_add_vec2f_dependent+0x96>
      1c:      	jmp	0xb2 <mag_add_vec2f_dependent+0xb2>
      21:      	xorps	xmm0, xmm0
      24:      	movlps	qword ptr [rdx], xmm0
      27:      	ret
      28:      	mov	r11, r8
      2b:      	and	r11, -0x2
      2f:      	lea	rax, [rcx - 0x10]
      33:      	movss	xmm0, dword ptr [rip]   # 0x3b <mag_add_vec2f_dependent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3e800000
      3b:      	xor	r9d, r9d
      3e:      	movss	xmm1, dword ptr [rip]   # 0x46 <mag_add_vec2f_dependent+0x46>
		0000000000000042:  IMAGE_REL_AMD64_REL32	__real@3c800000
      46:      	nop	word ptr cs:[rax + rax]
      50:      	mulss	xmm0, xmm1
      54:      	addss	xmm0, dword ptr [rax + 0x18]
      59:      	addss	xmm0, dword ptr [rax + 0x10]
      5e:      	mov	r10, qword ptr [rax + 0x20]
      62:      	mulss	xmm0, xmm1
      66:      	movaps	xmm2, xmm0
      69:      	addss	xmm2, dword ptr [rax + 0x28]
      6e:      	add	rax, 0x20
      72:      	movd	xmm0, r10d
      77:      	addss	xmm0, xmm2
      7b:      	add	r9, 0x2
      7f:      	cmp	r11, r9
      82:      	jne	0x50 <mag_add_vec2f_dependent+0x50>
      84:      	movss	xmm1, dword ptr [rip]   # 0x8c <mag_add_vec2f_dependent+0x8c>
		0000000000000088:  IMAGE_REL_AMD64_REL32	__real@3c800000
      8c:      	mulss	xmm1, xmm0
      90:      	test	r8b, 0x1
      94:      	je	0xb2 <mag_add_vec2f_dependent+0xb2>
      96:      	shl	r9, 0x4
      9a:      	lea	rax, [rcx + r9]
      9e:      	mov	r10, qword ptr [rcx + r9]
      a2:      	addss	xmm1, dword ptr [rcx + r9 + 0x8]
      a9:      	movd	xmm0, r10d
      ae:      	addss	xmm0, xmm1
      b2:      	shr	r10, 0x20
      b6:      	movd	xmm1, r10d
      bb:      	addss	xmm1, dword ptr [rax + 0xc]
      c0:      	unpcklps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
      c3:      	movlps	qword ptr [rdx], xmm0
      c6:      	ret
0000000000000000 <mag_add_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x74 <mag_add_vec2f_independent+0x74>
       5:      	cmp	r8, 0x4
       9:      	jb	0x2b <mag_add_vec2f_independent+0x2b>
       b:      	lea	rax, [rdx + 8*r8]
       f:      	mov	r9, r8
      12:      	shl	r9, 0x4
      16:      	add	r9, rcx
      19:      	cmp	rdx, r9
      1c:      	setb	r9b
      20:      	cmp	rcx, rax
      23:      	setb	al
      26:      	test	r9b, al
      29:      	je	0x75 <mag_add_vec2f_independent+0x75>
      2b:      	xor	eax, eax
      2d:      	mov	r9, rax
      30:      	shl	r9, 0x4
      34:      	add	rcx, r9
      37:      	add	rcx, 0x8
      3b:      	nop	dword ptr [rax + rax]
      40:      	movss	xmm0, dword ptr [rcx - 0x8]
      45:      	movss	xmm1, dword ptr [rcx - 0x4]
      4a:      	addss	xmm0, dword ptr [rcx]
      4e:      	addss	xmm1, dword ptr [rcx + 0x4]
      53:      	movd	r9d, xmm0
      58:      	movd	r10d, xmm1
      5d:      	shl	r10, 0x20
      61:      	or	r9, r10
      64:      	mov	qword ptr [rdx + 8*rax], r9
      68:      	inc	rax
      6b:      	add	rcx, 0x10
      6f:      	cmp	r8, rax
      72:      	jne	0x40 <mag_add_vec2f_independent+0x40>
      74:      	ret
      75:      	mov	rax, r8
      78:      	and	rax, -0x2
      7c:      	xor	r9d, r9d
      7f:      	mov	r10, rcx
      82:      	nop	word ptr cs:[rax + rax]
      90:      	movups	xmm0, xmmword ptr [r10]
      94:      	movups	xmm1, xmmword ptr [r10 + 0x10]
      99:      	movaps	xmm2, xmm0
      9c:      	unpckhpd	xmm2, xmm1              # xmm2 = xmm2[1],xmm1[1]
      a0:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
      a3:      	addps	xmm0, xmm2
      a6:      	movups	xmmword ptr [rdx + 8*r9], xmm0
      ab:      	add	r9, 0x2
      af:      	add	r10, 0x20
      b3:      	cmp	rax, r9
      b6:      	jne	0x90 <mag_add_vec2f_independent+0x90>
      b8:      	cmp	r8, rax
      bb:      	je	0x74 <mag_add_vec2f_independent+0x74>
      bd:      	jmp	0x2d <mag_add_vec2f_independent+0x2d>
0000000000000000 <mag_div_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x1f5 <mag_div_vec2d2_independent+0x1f5>
       9:      	cmp	r8, 0x1
       d:      	je	0x39 <mag_div_vec2d2_independent+0x39>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x5
      16:      	add	rax, rdx
      19:      	mov	r9, r8
      1c:      	shl	r9, 0x6
      20:      	add	r9, rcx
      23:      	cmp	rdx, r9
      26:      	setb	r9b
      2a:      	cmp	rcx, rax
      2d:      	setb	al
      30:      	test	r9b, al
      33:      	je	0x115 <mag_div_vec2d2_independent+0x115>
      39:      	xor	eax, eax
      3b:      	mov	r9, rax
      3e:      	or	r9, 0x1
      42:      	test	r8b, 0x1
      46:      	je	0x84 <mag_div_vec2d2_independent+0x84>
      48:      	mov	r10, rax
      4b:      	shl	r10, 0x6
      4f:      	shl	rax, 0x5
      53:      	movupd	xmm0, xmmword ptr [rcx + r10]
      59:      	movupd	xmm1, xmmword ptr [rcx + r10 + 0x10]
      60:      	movupd	xmm2, xmmword ptr [rcx + r10 + 0x20]
      67:      	divpd	xmm2, xmm0
      6b:      	movupd	xmm0, xmmword ptr [rcx + r10 + 0x30]
      72:      	divpd	xmm0, xmm1
      76:      	movupd	xmmword ptr [rdx + rax], xmm2
      7b:      	movupd	xmmword ptr [rdx + rax + 0x10], xmm0
      81:      	mov	rax, r9
      84:      	cmp	r8, r9
      87:      	je	0x1f5 <mag_div_vec2d2_independent+0x1f5>
      8d:      	sub	r8, rax
      90:      	mov	r9, rax
      93:      	shl	r9, 0x6
      97:      	add	rcx, r9
      9a:      	shl	rax, 0x5
      9e:      	add	rdx, rax
      a1:      	mov	eax, 0x30
      a6:      	nop	word ptr cs:[rax + rax]
      b0:      	movupd	xmm0, xmmword ptr [rcx + 2*rax - 0x60]
      b6:      	movupd	xmm1, xmmword ptr [rcx + 2*rax - 0x50]
      bc:      	movupd	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
      c2:      	divpd	xmm2, xmm0
      c6:      	movupd	xmm0, xmmword ptr [rcx + 2*rax - 0x30]
      cc:      	divpd	xmm0, xmm1
      d0:      	movupd	xmmword ptr [rdx + rax - 0x30], xmm2
      d6:      	movupd	xmmword ptr [rdx + rax - 0x20], xmm0
      dc:      	movupd	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      e2:      	movupd	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      e8:      	movupd	xmm2, xmmword ptr [rcx + 2*rax]
      ed:      	divpd	xmm2, xmm0
      f1:      	movupd	xmm0, xmmword ptr [rcx + 2*rax + 0x10]
      f7:      	divpd	xmm0, xmm1
      fb:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm2
     101:      	movupd	xmmword ptr [rdx + rax], xmm0
     106:      	add	rax, 0x40
     10a:      	add	r8, -0x2
     10e:      	jne	0xb0 <mag_div_vec2d2_independent+0xb0>
     110:      	jmp	0x1f5 <mag_div_vec2d2_independent+0x1f5>
     115:      	mov	rax, r8
     118:      	and	rax, -0x2
     11c:      	xor	r9d, r9d
     11f:      	mov	r10, rax
     122:      	nop	word ptr cs:[rax + rax]
     130:      	movsd	xmm0, qword ptr [rcx + 2*r9]
     136:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x8]
     13d:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x10]
     144:      	movsd	xmm3, qword ptr [rcx + 2*r9 + 0x18]
     14b:      	movhpd	xmm0, qword ptr [rcx + 2*r9 + 0x40] # xmm0 = xmm0[0],mem[0]
     152:      	movhpd	xmm1, qword ptr [rcx + 2*r9 + 0x48] # xmm1 = xmm1[0],mem[0]
     159:      	movsd	xmm4, qword ptr [rcx + 2*r9 + 0x20]
     160:      	movhpd	xmm4, qword ptr [rcx + 2*r9 + 0x60] # xmm4 = xmm4[0],mem[0]
     167:      	divpd	xmm4, xmm0
     16b:      	movsd	xmm0, qword ptr [rcx + 2*r9 + 0x28]
     172:      	movhpd	xmm0, qword ptr [rcx + 2*r9 + 0x68] # xmm0 = xmm0[0],mem[0]
     179:      	divpd	xmm0, xmm1
     17d:      	movhpd	xmm2, qword ptr [rcx + 2*r9 + 0x50] # xmm2 = xmm2[0],mem[0]
     184:      	movhpd	xmm3, qword ptr [rcx + 2*r9 + 0x58] # xmm3 = xmm3[0],mem[0]
     18b:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x30]
     192:      	movhpd	xmm1, qword ptr [rcx + 2*r9 + 0x70] # xmm1 = xmm1[0],mem[0]
     199:      	divpd	xmm1, xmm2
     19d:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x38]
     1a4:      	movhpd	xmm2, qword ptr [rcx + 2*r9 + 0x78] # xmm2 = xmm2[0],mem[0]
     1ab:      	divpd	xmm2, xmm3
     1af:      	movapd	xmm3, xmm4
     1b3:      	unpcklpd	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0]
     1b7:      	movapd	xmm5, xmm1
     1bb:      	unpcklpd	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0]
     1bf:      	movhlps	xmm0, xmm4              # xmm0 = xmm4[1],xmm0[1]
     1c2:      	movhlps	xmm2, xmm1              # xmm2 = xmm1[1],xmm2[1]
     1c5:      	movups	xmmword ptr [rdx + r9 + 0x30], xmm2
     1cb:      	movups	xmmword ptr [rdx + r9 + 0x20], xmm0
     1d1:      	movupd	xmmword ptr [rdx + r9 + 0x10], xmm5
     1d8:      	movupd	xmmword ptr [rdx + r9], xmm3
     1de:      	add	r9, 0x40
     1e2:      	add	r10, -0x2
     1e6:      	jne	0x130 <mag_div_vec2d2_independent+0x130>
     1ec:      	cmp	r8, rax
     1ef:      	jne	0x3b <mag_div_vec2d2_independent+0x3b>
     1f5:      	ret
0000000000000000 <mag_div_vec2d4_independent>:
       0:      	sub	rsp, 0x68
       4:      	movapd	xmmword ptr [rsp + 0x50], xmm11
       b:      	movapd	xmmword ptr [rsp + 0x40], xmm10
      12:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      18:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      1e:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      24:      	movaps	xmmword ptr [rsp], xmm6
      28:      	test	r8, r8
      2b:      	je	0xdf <mag_div_vec2d4_independent+0xdf>
      31:      	cmp	r8, 0x1
      35:      	je	0x61 <mag_div_vec2d4_independent+0x61>
      37:      	mov	rax, r8
      3a:      	shl	rax, 0x6
      3e:      	add	rax, rdx
      41:      	mov	r9, r8
      44:      	shl	r9, 0x7
      48:      	add	r9, rcx
      4b:      	cmp	rdx, r9
      4e:      	setb	r9b
      52:      	cmp	rcx, rax
      55:      	setb	al
      58:      	test	r9b, al
      5b:      	je	0x105 <mag_div_vec2d4_independent+0x105>
      61:      	xor	eax, eax
      63:      	mov	r9, rax
      66:      	shl	r9, 0x7
      6a:      	add	rcx, r9
      6d:      	sub	r8, rax
      70:      	shl	rax, 0x6
      74:      	add	rdx, rax
      77:      	mov	eax, 0x30
      7c:      	nop	dword ptr [rax]
      80:      	movupd	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      86:      	movupd	xmm1, xmmword ptr [rcx + 2*rax - 0x60]
      8c:      	divpd	xmm0, xmm1
      90:      	movupd	xmm1, xmmword ptr [rcx + 2*rax - 0x50]
      96:      	movupd	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
      9c:      	movupd	xmm3, xmmword ptr [rcx + 2*rax - 0x30]
      a2:      	movupd	xmm4, xmmword ptr [rcx + 2*rax - 0x10]
      a8:      	divpd	xmm4, xmm1
      ac:      	movupd	xmm1, xmmword ptr [rcx + 2*rax]
      b1:      	divpd	xmm1, xmm2
      b5:      	movupd	xmm2, xmmword ptr [rcx + 2*rax + 0x10]
      bb:      	divpd	xmm2, xmm3
      bf:      	movupd	xmmword ptr [rdx + rax - 0x30], xmm0
      c5:      	movupd	xmmword ptr [rdx + rax - 0x20], xmm4
      cb:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm1
      d1:      	movupd	xmmword ptr [rdx + rax], xmm2
      d6:      	add	rax, 0x40
      da:      	dec	r8
      dd:      	jne	0x80 <mag_div_vec2d4_independent+0x80>
      df:      	movaps	xmm6, xmmword ptr [rsp]
      e3:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      e8:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
      ee:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
      f4:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
      fa:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     100:      	add	rsp, 0x68
     104:      	ret
     105:      	mov	rax, r8
     108:      	and	rax, -0x2
     10c:      	xor	r9d, r9d
     10f:      	mov	r10, rax
     112:      	nop	word ptr cs:[rax + rax]
     120:      	movsd	xmm4, qword ptr [rcx + 2*r9]
     126:      	movsd	xmm6, qword ptr [rcx + 2*r9 + 0x8]
     12d:      	movhpd	xmm4, qword ptr [rcx + 2*r9 + 0x80] # xmm4 = xmm4[0],mem[0]
     137:      	movhpd	xmm6, qword ptr [rcx + 2*r9 + 0x88] # xmm6 = xmm6[0],mem[0]
     141:      	movsd	xmm7, qword ptr [rcx + 2*r9 + 0x10]
     148:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x40]
     14f:      	movhpd	xmm1, qword ptr [rcx + 2*r9 + 0xc0] # xmm1 = xmm1[0],mem[0]
     159:      	movsd	xmm5, qword ptr [rcx + 2*r9 + 0x18]
     160:      	movsd	xmm0, qword ptr [rcx + 2*r9 + 0x48]
     167:      	movhpd	xmm0, qword ptr [rcx + 2*r9 + 0xc8] # xmm0 = xmm0[0],mem[0]
     171:      	movhpd	xmm7, qword ptr [rcx + 2*r9 + 0x90] # xmm7 = xmm7[0],mem[0]
     17b:      	movhpd	xmm5, qword ptr [rcx + 2*r9 + 0x98] # xmm5 = xmm5[0],mem[0]
     185:      	movsd	xmm3, qword ptr [rcx + 2*r9 + 0x50]
     18c:      	movhpd	xmm3, qword ptr [rcx + 2*r9 + 0xd0] # xmm3 = xmm3[0],mem[0]
     196:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x58]
     19d:      	movhpd	xmm2, qword ptr [rcx + 2*r9 + 0xd8] # xmm2 = xmm2[0],mem[0]
     1a7:      	movsd	xmm8, qword ptr [rcx + 2*r9 + 0x20]
     1ae:      	movhpd	xmm8, qword ptr [rcx + 2*r9 + 0xa0] # xmm8 = xmm8[0],mem[0]
     1b8:      	movsd	xmm9, qword ptr [rcx + 2*r9 + 0x28]
     1bf:      	movhpd	xmm9, qword ptr [rcx + 2*r9 + 0xa8] # xmm9 = xmm9[0],mem[0]
     1c9:      	divpd	xmm1, xmm4
     1cd:      	movsd	xmm4, qword ptr [rcx + 2*r9 + 0x60]
     1d4:      	movhpd	xmm4, qword ptr [rcx + 2*r9 + 0xe0] # xmm4 = xmm4[0],mem[0]
     1de:      	divpd	xmm0, xmm6
     1e2:      	movsd	xmm6, qword ptr [rcx + 2*r9 + 0x68]
     1e9:      	movhpd	xmm6, qword ptr [rcx + 2*r9 + 0xe8] # xmm6 = xmm6[0],mem[0]
     1f3:      	divpd	xmm3, xmm7
     1f7:      	movsd	xmm7, qword ptr [rcx + 2*r9 + 0x30]
     1fe:      	movhpd	xmm7, qword ptr [rcx + 2*r9 + 0xb0] # xmm7 = xmm7[0],mem[0]
     208:      	divpd	xmm2, xmm5
     20c:      	movsd	xmm5, qword ptr [rcx + 2*r9 + 0x38]
     213:      	movhpd	xmm5, qword ptr [rcx + 2*r9 + 0xb8] # xmm5 = xmm5[0],mem[0]
     21d:      	divpd	xmm4, xmm8
     222:      	movsd	xmm8, qword ptr [rcx + 2*r9 + 0x70]
     229:      	movhpd	xmm8, qword ptr [rcx + 2*r9 + 0xf0] # xmm8 = xmm8[0],mem[0]
     233:      	divpd	xmm6, xmm9
     238:      	movsd	xmm9, qword ptr [rcx + 2*r9 + 0x78]
     23f:      	movhpd	xmm9, qword ptr [rcx + 2*r9 + 0xf8] # xmm9 = xmm9[0],mem[0]
     249:      	divpd	xmm8, xmm7
     24e:      	divpd	xmm9, xmm5
     253:      	movapd	xmm5, xmm1
     257:      	unpcklpd	xmm5, xmm0              # xmm5 = xmm5[0],xmm0[0]
     25b:      	movapd	xmm7, xmm3
     25f:      	unpcklpd	xmm7, xmm2              # xmm7 = xmm7[0],xmm2[0]
     263:      	movapd	xmm10, xmm4
     268:      	unpcklpd	xmm10, xmm6             # xmm10 = xmm10[0],xmm6[0]
     26d:      	movapd	xmm11, xmm8
     272:      	unpcklpd	xmm11, xmm9             # xmm11 = xmm11[0],xmm9[0]
     277:      	movhlps	xmm0, xmm1              # xmm0 = xmm1[1],xmm0[1]
     27a:      	movhlps	xmm2, xmm3              # xmm2 = xmm3[1],xmm2[1]
     27d:      	movhlps	xmm6, xmm4              # xmm6 = xmm4[1],xmm6[1]
     280:      	movhlps	xmm9, xmm8              # xmm9 = xmm8[1],xmm9[1]
     284:      	movups	xmmword ptr [rdx + r9 + 0x70], xmm9
     28a:      	movups	xmmword ptr [rdx + r9 + 0x60], xmm6
     290:      	movups	xmmword ptr [rdx + r9 + 0x50], xmm2
     296:      	movups	xmmword ptr [rdx + r9 + 0x40], xmm0
     29c:      	movupd	xmmword ptr [rdx + r9 + 0x30], xmm11
     2a3:      	movupd	xmmword ptr [rdx + r9 + 0x20], xmm10
     2aa:      	movupd	xmmword ptr [rdx + r9 + 0x10], xmm7
     2b1:      	movupd	xmmword ptr [rdx + r9], xmm5
     2b7:      	sub	r9, -0x80
     2bb:      	add	r10, -0x2
     2bf:      	jne	0x120 <mag_div_vec2d4_independent+0x120>
     2c5:      	cmp	r8, rax
     2c8:      	je	0xdf <mag_div_vec2d4_independent+0xdf>
     2ce:      	jmp	0x63 <mag_div_vec2d4_independent+0x63>
0000000000000000 <mag_div_vec2d8_independent>:
       0:      	sub	rsp, 0xc8
       7:      	movapd	xmmword ptr [rsp + 0xb0], xmm15
      11:      	movaps	xmmword ptr [rsp + 0xa0], xmm14
      1a:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      23:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      2c:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      32:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      38:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      3e:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      44:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      49:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      4e:      	test	r8, r8
      51:      	je	0x180 <mag_div_vec2d8_independent+0x180>
      57:      	cmp	r8, 0x6
      5b:      	jb	0x87 <mag_div_vec2d8_independent+0x87>
      5d:      	mov	rax, r8
      60:      	shl	rax, 0x7
      64:      	add	rax, rdx
      67:      	mov	r9, r8
      6a:      	shl	r9, 0x8
      6e:      	add	r9, rcx
      71:      	cmp	rdx, r9
      74:      	setb	r9b
      78:      	cmp	rcx, rax
      7b:      	setb	al
      7e:      	test	r9b, al
      81:      	je	0x1ce <mag_div_vec2d8_independent+0x1ce>
      87:      	xor	eax, eax
      89:      	mov	r9, rax
      8c:      	shl	r9, 0x8
      90:      	add	rcx, r9
      93:      	sub	r8, rax
      96:      	shl	rax, 0x7
      9a:      	add	rdx, rax
      9d:      	mov	eax, 0x70
      a2:      	nop	word ptr cs:[rax + rax]
      b0:      	movupd	xmm0, xmmword ptr [rcx + 2*rax - 0x60]
      b6:      	movupd	xmm1, xmmword ptr [rcx + 2*rax - 0xe0]
      bf:      	divpd	xmm0, xmm1
      c3:      	movupd	xmm1, xmmword ptr [rcx + 2*rax - 0xd0]
      cc:      	movupd	xmm2, xmmword ptr [rcx + 2*rax - 0xc0]
      d5:      	movupd	xmm3, xmmword ptr [rcx + 2*rax - 0xb0]
      de:      	movupd	xmm4, xmmword ptr [rcx + 2*rax - 0x50]
      e4:      	divpd	xmm4, xmm1
      e8:      	movupd	xmm1, xmmword ptr [rcx + 2*rax - 0x40]
      ee:      	divpd	xmm1, xmm2
      f2:      	movupd	xmm2, xmmword ptr [rcx + 2*rax - 0x30]
      f8:      	divpd	xmm2, xmm3
      fc:      	movupd	xmm3, xmmword ptr [rcx + 2*rax - 0xa0]
     105:      	movupd	xmm5, xmmword ptr [rcx + 2*rax - 0x20]
     10b:      	divpd	xmm5, xmm3
     10f:      	movupd	xmm3, xmmword ptr [rcx + 2*rax - 0x90]
     118:      	movupd	xmm6, xmmword ptr [rcx + 2*rax - 0x10]
     11e:      	divpd	xmm6, xmm3
     122:      	movupd	xmm3, xmmword ptr [rcx + 2*rax - 0x80]
     128:      	movupd	xmm7, xmmword ptr [rcx + 2*rax]
     12d:      	divpd	xmm7, xmm3
     131:      	movupd	xmm3, xmmword ptr [rcx + 2*rax - 0x70]
     137:      	movupd	xmm8, xmmword ptr [rcx + 2*rax + 0x10]
     13e:      	divpd	xmm8, xmm3
     143:      	movupd	xmmword ptr [rdx + rax - 0x70], xmm0
     149:      	movupd	xmmword ptr [rdx + rax - 0x60], xmm4
     14f:      	movupd	xmmword ptr [rdx + rax - 0x50], xmm1
     155:      	movupd	xmmword ptr [rdx + rax - 0x40], xmm2
     15b:      	movupd	xmmword ptr [rdx + rax - 0x30], xmm5
     161:      	movupd	xmmword ptr [rdx + rax - 0x20], xmm6
     167:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm7
     16d:      	movupd	xmmword ptr [rdx + rax], xmm8
     173:      	sub	rax, -0x80
     177:      	dec	r8
     17a:      	jne	0xb0 <mag_div_vec2d8_independent+0xb0>
     180:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     185:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     18a:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     190:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     196:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     19c:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     1a2:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     1ab:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     1b4:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     1bd:      	movaps	xmm15, xmmword ptr [rsp + 0xb0]
     1c6:      	add	rsp, 0xc8
     1cd:      	ret
     1ce:      	mov	rax, r8
     1d1:      	and	rax, -0x2
     1d5:      	lea	r9, [rcx + 0x1f8]
     1dc:      	xor	r10d, r10d
     1df:      	mov	r11, rax
     1e2:      	nop	word ptr cs:[rax + rax]
     1f0:      	movsd	xmm7, qword ptr [r9 + 2*r10 - 0x1f8]
     1fa:      	movsd	xmm8, qword ptr [r9 + 2*r10 - 0x1f0]
     204:      	movhpd	xmm7, qword ptr [r9 + 2*r10 - 0xf8] # xmm7 = xmm7[0],mem[0]
     20e:      	movhpd	xmm8, qword ptr [r9 + 2*r10 - 0xf0] # xmm8 = xmm8[0],mem[0]
     218:      	movsd	xmm9, qword ptr [r9 + 2*r10 - 0x1e8]
     222:      	movsd	xmm0, qword ptr [r9 + 2*r10 - 0x178]
     22c:      	movhpd	xmm0, qword ptr [r9 + 2*r10 - 0x78] # xmm0 = xmm0[0],mem[0]
     233:      	movapd	xmm1, xmm0
     237:      	movsd	xmm10, qword ptr [r9 + 2*r10 - 0x1e0]
     241:      	movsd	xmm0, qword ptr [r9 + 2*r10 - 0x170]
     24b:      	movhpd	xmm0, qword ptr [r9 + 2*r10 - 0x70] # xmm0 = xmm0[0],mem[0]
     252:      	movhpd	xmm9, qword ptr [r9 + 2*r10 - 0xe8] # xmm9 = xmm9[0],mem[0]
     25c:      	movhpd	xmm10, qword ptr [r9 + 2*r10 - 0xe0] # xmm10 = xmm10[0],mem[0]
     266:      	movsd	xmm2, qword ptr [r9 + 2*r10 - 0x168]
     270:      	movhpd	xmm2, qword ptr [r9 + 2*r10 - 0x68] # xmm2 = xmm2[0],mem[0]
     277:      	movsd	xmm3, qword ptr [r9 + 2*r10 - 0x160]
     281:      	movhpd	xmm3, qword ptr [r9 + 2*r10 - 0x60] # xmm3 = xmm3[0],mem[0]
     288:      	movsd	xmm12, qword ptr [r9 + 2*r10 - 0x1d8]
     292:      	movhpd	xmm12, qword ptr [r9 + 2*r10 - 0xd8] # xmm12 = xmm12[0],mem[0]
     29c:      	movsd	xmm11, qword ptr [r9 + 2*r10 - 0x1d0]
     2a6:      	movhpd	xmm11, qword ptr [r9 + 2*r10 - 0xd0] # xmm11 = xmm11[0],mem[0]
     2b0:      	movsd	xmm4, qword ptr [r9 + 2*r10 - 0x158]
     2ba:      	movhpd	xmm4, qword ptr [r9 + 2*r10 - 0x58] # xmm4 = xmm4[0],mem[0]
     2c1:      	movsd	xmm5, qword ptr [r9 + 2*r10 - 0x150]
     2cb:      	movhpd	xmm5, qword ptr [r9 + 2*r10 - 0x50] # xmm5 = xmm5[0],mem[0]
     2d2:      	movsd	xmm14, qword ptr [r9 + 2*r10 - 0x1c8]
     2dc:      	movhpd	xmm14, qword ptr [r9 + 2*r10 - 0xc8] # xmm14 = xmm14[0],mem[0]
     2e6:      	movsd	xmm13, qword ptr [r9 + 2*r10 - 0x1c0]
     2f0:      	movhpd	xmm13, qword ptr [r9 + 2*r10 - 0xc0] # xmm13 = xmm13[0],mem[0]
     2fa:      	movsd	xmm6, qword ptr [r9 + 2*r10 - 0x148]
     304:      	movhpd	xmm6, qword ptr [r9 + 2*r10 - 0x48] # xmm6 = xmm6[0],mem[0]
     30b:      	divpd	xmm1, xmm7
     30f:      	movapd	xmmword ptr [rsp], xmm1
     314:      	movsd	xmm7, qword ptr [r9 + 2*r10 - 0x140]
     31e:      	movhpd	xmm7, qword ptr [r9 + 2*r10 - 0x40] # xmm7 = xmm7[0],mem[0]
     325:      	divpd	xmm0, xmm8
     32a:      	movapd	xmmword ptr [rsp + 0x10], xmm0
     330:      	movsd	xmm0, qword ptr [r9 + 2*r10 - 0x1b8]
     33a:      	movhpd	xmm0, qword ptr [r9 + 2*r10 - 0xb8] # xmm0 = xmm0[0],mem[0]
     344:      	divpd	xmm2, xmm9
     349:      	movsd	xmm15, qword ptr [r9 + 2*r10 - 0x1b0]
     353:      	movhpd	xmm15, qword ptr [r9 + 2*r10 - 0xb0] # xmm15 = xmm15[0],mem[0]
     35d:      	divpd	xmm3, xmm10
     362:      	movsd	xmm8, qword ptr [r9 + 2*r10 - 0x138]
     36c:      	movhpd	xmm8, qword ptr [r9 + 2*r10 - 0x38] # xmm8 = xmm8[0],mem[0]
     373:      	divpd	xmm4, xmm12
     378:      	movsd	xmm9, qword ptr [r9 + 2*r10 - 0x130]
     382:      	movhpd	xmm9, qword ptr [r9 + 2*r10 - 0x30] # xmm9 = xmm9[0],mem[0]
     389:      	divpd	xmm5, xmm11
     38e:      	movsd	xmm12, qword ptr [r9 + 2*r10 - 0x1a8]
     398:      	movhpd	xmm12, qword ptr [r9 + 2*r10 - 0xa8] # xmm12 = xmm12[0],mem[0]
     3a2:      	divpd	xmm6, xmm14
     3a7:      	movsd	xmm14, qword ptr [r9 + 2*r10 - 0x1a0]
     3b1:      	movhpd	xmm14, qword ptr [r9 + 2*r10 - 0xa0] # xmm14 = xmm14[0],mem[0]
     3bb:      	divpd	xmm7, xmm13
     3c0:      	movsd	xmm10, qword ptr [r9 + 2*r10 - 0x128]
     3ca:      	movhpd	xmm10, qword ptr [r9 + 2*r10 - 0x28] # xmm10 = xmm10[0],mem[0]
     3d1:      	divpd	xmm8, xmm0
     3d6:      	movsd	xmm11, qword ptr [r9 + 2*r10 - 0x120]
     3e0:      	movhpd	xmm11, qword ptr [r9 + 2*r10 - 0x20] # xmm11 = xmm11[0],mem[0]
     3e7:      	divpd	xmm9, xmm15
     3ec:      	movsd	xmm0, qword ptr [r9 + 2*r10 - 0x198]
     3f6:      	movhpd	xmm0, qword ptr [r9 + 2*r10 - 0x98] # xmm0 = xmm0[0],mem[0]
     400:      	divpd	xmm10, xmm12
     405:      	movsd	xmm15, qword ptr [r9 + 2*r10 - 0x190]
     40f:      	movhpd	xmm15, qword ptr [r9 + 2*r10 - 0x90] # xmm15 = xmm15[0],mem[0]
     419:      	divpd	xmm11, xmm14
     41e:      	movsd	xmm12, qword ptr [r9 + 2*r10 - 0x118]
     428:      	movhpd	xmm12, qword ptr [r9 + 2*r10 - 0x18] # xmm12 = xmm12[0],mem[0]
     42f:      	divpd	xmm12, xmm0
     434:      	movsd	xmm13, qword ptr [r9 + 2*r10 - 0x110]
     43e:      	movhpd	xmm13, qword ptr [r9 + 2*r10 - 0x10] # xmm13 = xmm13[0],mem[0]
     445:      	divpd	xmm13, xmm15
     44a:      	movsd	xmm0, qword ptr [r9 + 2*r10 - 0x188]
     454:      	movhpd	xmm0, qword ptr [r9 + 2*r10 - 0x88] # xmm0 = xmm0[0],mem[0]
     45e:      	movsd	xmm14, qword ptr [r9 + 2*r10 - 0x108]
     468:      	movhpd	xmm14, qword ptr [r9 + 2*r10 - 0x8] # xmm14 = xmm14[0],mem[0]
     46f:      	divpd	xmm14, xmm0
     474:      	movsd	xmm0, qword ptr [r9 + 2*r10 - 0x180]
     47e:      	movhpd	xmm0, qword ptr [r9 + 2*r10 - 0x80] # xmm0 = xmm0[0],mem[0]
     485:      	movsd	xmm15, qword ptr [r9 + 2*r10 - 0x100]
     48f:      	movhpd	xmm15, qword ptr [r9 + 2*r10] # xmm15 = xmm15[0],mem[0]
     495:      	divpd	xmm15, xmm0
     49a:      	movapd	xmm0, xmm1
     49e:      	movapd	xmm1, xmmword ptr [rsp + 0x10]
     4a4:      	unpcklpd	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     4a8:      	movupd	xmmword ptr [rdx + r10], xmm0
     4ae:      	movlpd	qword ptr [rdx + r10 + 0x10], xmm2
     4b5:      	movhlps	xmm2, xmm1              # xmm2 = xmm1[1],xmm2[1]
     4b8:      	movups	xmmword ptr [rdx + r10 + 0x88], xmm2
     4c1:      	movapd	xmm0, xmm3
     4c5:      	unpcklpd	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0]
     4c9:      	movupd	xmmword ptr [rdx + r10 + 0x18], xmm0
     4d0:      	movhlps	xmm4, xmm3              # xmm4 = xmm3[1],xmm4[1]
     4d3:      	movups	xmmword ptr [rdx + r10 + 0x98], xmm4
     4dc:      	movapd	xmm0, xmm5
     4e0:      	unpcklpd	xmm0, xmm6              # xmm0 = xmm0[0],xmm6[0]
     4e4:      	movupd	xmmword ptr [rdx + r10 + 0x28], xmm0
     4eb:      	movhlps	xmm6, xmm5              # xmm6 = xmm5[1],xmm6[1]
     4ee:      	movups	xmmword ptr [rdx + r10 + 0xa8], xmm6
     4f7:      	movapd	xmm0, xmm7
     4fb:      	unpcklpd	xmm0, xmm8              # xmm0 = xmm0[0],xmm8[0]
     500:      	movupd	xmmword ptr [rdx + r10 + 0x38], xmm0
     507:      	movhlps	xmm8, xmm7              # xmm8 = xmm7[1],xmm8[1]
     50b:      	movups	xmmword ptr [rdx + r10 + 0xb8], xmm8
     514:      	movapd	xmm0, xmm9
     519:      	unpcklpd	xmm0, xmm10             # xmm0 = xmm0[0],xmm10[0]
     51e:      	movupd	xmmword ptr [rdx + r10 + 0x48], xmm0
     525:      	movhlps	xmm10, xmm9             # xmm10 = xmm9[1],xmm10[1]
     529:      	movups	xmmword ptr [rdx + r10 + 0xc8], xmm10
     532:      	movapd	xmm0, xmm11
     537:      	unpcklpd	xmm0, xmm12             # xmm0 = xmm0[0],xmm12[0]
     53c:      	movupd	xmmword ptr [rdx + r10 + 0x58], xmm0
     543:      	movhlps	xmm12, xmm11            # xmm12 = xmm11[1],xmm12[1]
     547:      	movups	xmmword ptr [rdx + r10 + 0xd8], xmm12
     550:      	movapd	xmm0, xmm13
     555:      	unpcklpd	xmm0, xmm14             # xmm0 = xmm0[0],xmm14[0]
     55a:      	movupd	xmmword ptr [rdx + r10 + 0x68], xmm0
     561:      	movhlps	xmm14, xmm13            # xmm14 = xmm13[1],xmm14[1]
     565:      	movups	xmmword ptr [rdx + r10 + 0xe8], xmm14
     56e:      	movapd	xmm0, xmmword ptr [rsp]
     573:      	movsd	xmm0, xmm15             # xmm0 = xmm15[0],xmm0[1]
     578:      	movupd	xmmword ptr [rdx + r10 + 0x78], xmm0
     57f:      	movhpd	qword ptr [rdx + r10 + 0xf8], xmm15
     589:      	add	r10, 0x100
     590:      	add	r11, -0x2
     594:      	jne	0x1f0 <mag_div_vec2d8_independent+0x1f0>
     59a:      	cmp	r8, rax
     59d:      	je	0x180 <mag_div_vec2d8_independent+0x180>
     5a3:      	jmp	0x89 <mag_div_vec2d8_independent+0x89>
0000000000000000 <mag_div_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x2b <mag_div_vec2d_dependent+0x2b>
       5:      	cmp	r8, 0x1
       9:      	jne	0x3b <mag_div_vec2d_dependent+0x3b>
       b:      	movsd	xmm1, qword ptr [rip]   # 0x13 <mag_div_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x5
      1c:      	test	r8b, 0x1
      20:      	jne	0xa5 <mag_div_vec2d_dependent+0xa5>
      26:      	jmp	0xb8 <mag_div_vec2d_dependent+0xb8>
      2b:      	xorps	xmm0, xmm0
      2e:      	xorps	xmm1, xmm1
      31:      	movsd	qword ptr [rdx], xmm0
      35:      	movsd	qword ptr [rdx + 0x8], xmm1
      3a:      	ret
      3b:      	mov	r9, r8
      3e:      	and	r9, -0x2
      42:      	lea	r10, [rcx + 0x30]
      46:      	movsd	xmm0, qword ptr [rip]   # 0x4e <mag_div_vec2d_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      4e:      	xor	eax, eax
      50:      	movsd	xmm1, qword ptr [rip]   # 0x58 <mag_div_vec2d_dependent+0x58>
		0000000000000054:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      58:      	nop	dword ptr [rax + rax]
      60:      	mulsd	xmm0, xmm1
      64:      	addsd	xmm0, qword ptr [r10 - 0x20]
      6a:      	divsd	xmm0, qword ptr [r10 - 0x30]
      70:      	mulsd	xmm0, xmm1
      74:      	addsd	xmm0, qword ptr [r10]
      79:      	divsd	xmm0, qword ptr [r10 - 0x10]
      7f:      	add	rax, 0x2
      83:      	add	r10, 0x40
      87:      	cmp	r9, rax
      8a:      	jne	0x60 <mag_div_vec2d_dependent+0x60>
      8c:      	movsd	xmm1, qword ptr [rip]   # 0x94 <mag_div_vec2d_dependent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      94:      	mulsd	xmm1, xmm0
      98:      	mov	r9, r8
      9b:      	shl	r9, 0x5
      9f:      	test	r8b, 0x1
      a3:      	je	0xb8 <mag_div_vec2d_dependent+0xb8>
      a5:      	shl	rax, 0x5
      a9:      	addsd	xmm1, qword ptr [rcx + rax + 0x10]
      af:      	divsd	xmm1, qword ptr [rcx + rax]
      b4:      	movapd	xmm0, xmm1
      b8:      	movsd	xmm1, qword ptr [rcx + r9 - 0x8]
      bf:      	divsd	xmm1, qword ptr [rcx + r9 - 0x18]
      c6:      	movsd	qword ptr [rdx], xmm0
      ca:      	movsd	qword ptr [rdx + 0x8], xmm1
      cf:      	ret
0000000000000000 <mag_div_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x149 <mag_div_vec2d_independent+0x149>
       9:      	cmp	r8, 0x1
       d:      	je	0x39 <mag_div_vec2d_independent+0x39>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x4
      16:      	add	rax, rdx
      19:      	mov	r9, r8
      1c:      	shl	r9, 0x5
      20:      	add	r9, rcx
      23:      	cmp	rdx, r9
      26:      	setb	r9b
      2a:      	cmp	rcx, rax
      2d:      	setb	al
      30:      	test	r9b, al
      33:      	je	0xc9 <mag_div_vec2d_independent+0xc9>
      39:      	xor	eax, eax
      3b:      	mov	r9, rax
      3e:      	or	r9, 0x1
      42:      	test	r8b, 0x1
      46:      	je	0x6c <mag_div_vec2d_independent+0x6c>
      48:      	mov	r10, rax
      4b:      	shl	r10, 0x5
      4f:      	shl	rax, 0x4
      53:      	movupd	xmm0, xmmword ptr [rcx + r10]
      59:      	movupd	xmm1, xmmword ptr [rcx + r10 + 0x10]
      60:      	divpd	xmm1, xmm0
      64:      	movupd	xmmword ptr [rdx + rax], xmm1
      69:      	mov	rax, r9
      6c:      	cmp	r8, r9
      6f:      	je	0x149 <mag_div_vec2d_independent+0x149>
      75:      	sub	r8, rax
      78:      	mov	r9, rax
      7b:      	shl	r9, 0x5
      7f:      	add	rcx, r9
      82:      	shl	rax, 0x4
      86:      	add	rdx, rax
      89:      	mov	eax, 0x10
      8e:      	nop
      90:      	movupd	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      96:      	movupd	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      9c:      	divpd	xmm1, xmm0
      a0:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm1
      a6:      	movupd	xmm0, xmmword ptr [rcx + 2*rax]
      ab:      	movupd	xmm1, xmmword ptr [rcx + 2*rax + 0x10]
      b1:      	divpd	xmm1, xmm0
      b5:      	movupd	xmmword ptr [rdx + rax], xmm1
      ba:      	add	rax, 0x20
      be:      	add	r8, -0x2
      c2:      	jne	0x90 <mag_div_vec2d_independent+0x90>
      c4:      	jmp	0x149 <mag_div_vec2d_independent+0x149>
      c9:      	mov	rax, r8
      cc:      	and	rax, -0x2
      d0:      	xor	r9d, r9d
      d3:      	mov	r10, rax
      d6:      	nop	word ptr cs:[rax + rax]
      e0:      	movsd	xmm0, qword ptr [rcx + 2*r9]
      e6:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x8]
      ed:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x10]
      f4:      	movhpd	xmm0, qword ptr [rcx + 2*r9 + 0x20] # xmm0 = xmm0[0],mem[0]
      fb:      	movhpd	xmm1, qword ptr [rcx + 2*r9 + 0x28] # xmm1 = xmm1[0],mem[0]
     102:      	movhpd	xmm2, qword ptr [rcx + 2*r9 + 0x30] # xmm2 = xmm2[0],mem[0]
     109:      	movsd	xmm3, qword ptr [rcx + 2*r9 + 0x18]
     110:      	divpd	xmm2, xmm0
     114:      	movhpd	xmm3, qword ptr [rcx + 2*r9 + 0x38] # xmm3 = xmm3[0],mem[0]
     11b:      	divpd	xmm3, xmm1
     11f:      	movapd	xmm0, xmm2
     123:      	unpcklpd	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0]
     127:      	movhlps	xmm3, xmm2              # xmm3 = xmm2[1],xmm3[1]
     12a:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm3
     130:      	movupd	xmmword ptr [rdx + r9], xmm0
     136:      	add	r9, 0x20
     13a:      	add	r10, -0x2
     13e:      	jne	0xe0 <mag_div_vec2d_independent+0xe0>
     140:      	cmp	r8, rax
     143:      	jne	0x3b <mag_div_vec2d_independent+0x3b>
     149:      	ret
0000000000000000 <mag_div_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x7b <mag_div_vec2f4_independent+0x7b>
       5:      	cmp	r8, 0x1
       9:      	je	0x31 <mag_div_vec2f4_independent+0x31>
       b:      	mov	rax, r8
       e:      	shl	rax, 0x5
      12:      	add	rax, rdx
      15:      	mov	r9, r8
      18:      	shl	r9, 0x6
      1c:      	add	r9, rcx
      1f:      	cmp	rdx, r9
      22:      	setb	r9b
      26:      	cmp	rcx, rax
      29:      	setb	al
      2c:      	test	r9b, al
      2f:      	je	0x7c <mag_div_vec2f4_independent+0x7c>
      31:      	xor	eax, eax
      33:      	mov	r9, rax
      36:      	shl	r9, 0x6
      3a:      	add	rcx, r9
      3d:      	sub	r8, rax
      40:      	shl	rax, 0x5
      44:      	add	rdx, rax
      47:      	mov	eax, 0x10
      4c:      	nop	dword ptr [rax]
      50:      	movups	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      55:      	movups	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      5a:      	movups	xmm2, xmmword ptr [rcx + 2*rax]
      5e:      	divps	xmm2, xmm0
      61:      	movups	xmm0, xmmword ptr [rcx + 2*rax + 0x10]
      66:      	divps	xmm0, xmm1
      69:      	movups	xmmword ptr [rdx + rax - 0x10], xmm2
      6e:      	movups	xmmword ptr [rdx + rax], xmm0
      72:      	add	rax, 0x20
      76:      	dec	r8
      79:      	jne	0x50 <mag_div_vec2f4_independent+0x50>
      7b:      	ret
      7c:      	mov	rax, r8
      7f:      	and	rax, -0x2
      83:      	xor	r9d, r9d
      86:      	mov	r10, rax
      89:      	nop	dword ptr [rax]
      90:      	movsd	xmm0, qword ptr [rcx + 2*r9 + 0x40]
      97:      	movsd	xmm1, qword ptr [rcx + 2*r9]
      9d:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
      a0:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x60]
      a7:      	movsd	xmm0, qword ptr [rcx + 2*r9 + 0x20]
      ae:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
      b1:      	divps	xmm0, xmm1
      b4:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x48]
      bb:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x8]
      c2:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
      c5:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x68]
      cc:      	movsd	xmm3, qword ptr [rcx + 2*r9 + 0x28]
      d3:      	unpcklps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0],xmm3[1],xmm1[1]
      d6:      	divps	xmm3, xmm2
      d9:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x50]
      e0:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x10]
      e7:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
      ea:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x70]
      f1:      	movsd	xmm4, qword ptr [rcx + 2*r9 + 0x30]
      f8:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
      fb:      	divps	xmm4, xmm2
      fe:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x58]
     105:      	movsd	xmm2, qword ptr [rcx + 2*r9 + 0x18]
     10c:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     10f:      	movsd	xmm1, qword ptr [rcx + 2*r9 + 0x78]
     116:      	movsd	xmm5, qword ptr [rcx + 2*r9 + 0x38]
     11d:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     120:      	divps	xmm5, xmm2
     123:      	movaps	xmm1, xmm0
     126:      	shufps	xmm1, xmm3, 0x88        # xmm1 = xmm1[0,2],xmm3[0,2]
     12a:      	movaps	xmm2, xmm4
     12d:      	shufps	xmm2, xmm5, 0x88        # xmm2 = xmm2[0,2],xmm5[0,2]
     131:      	shufps	xmm0, xmm3, 0xdd        # xmm0 = xmm0[1,3],xmm3[1,3]
     135:      	shufps	xmm4, xmm5, 0xdd        # xmm4 = xmm4[1,3],xmm5[1,3]
     139:      	movups	xmmword ptr [rdx + r9 + 0x30], xmm4
     13f:      	movups	xmmword ptr [rdx + r9 + 0x20], xmm0
     145:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm2
     14b:      	movups	xmmword ptr [rdx + r9], xmm1
     150:      	add	r9, 0x40
     154:      	add	r10, -0x2
     158:      	jne	0x90 <mag_div_vec2f4_independent+0x90>
     15e:      	cmp	r8, rax
     161:      	je	0x7b <mag_div_vec2f4_independent+0x7b>
     167:      	jmp	0x33 <mag_div_vec2f4_independent+0x33>
0000000000000000 <mag_div_vec2f8_independent>:
       0:      	sub	rsp, 0xc8
       7:      	movaps	xmmword ptr [rsp + 0xb0], xmm15
      10:      	movaps	xmmword ptr [rsp + 0xa0], xmm14
      19:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      22:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      2b:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      31:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      37:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      3d:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      43:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      48:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      4d:      	test	r8, r8
      50:      	je	0xff <mag_div_vec2f8_independent+0xff>
      56:      	cmp	r8, 0x1
      5a:      	je	0x86 <mag_div_vec2f8_independent+0x86>
      5c:      	mov	rax, r8
      5f:      	shl	rax, 0x6
      63:      	add	rax, rdx
      66:      	mov	r9, r8
      69:      	shl	r9, 0x7
      6d:      	add	r9, rcx
      70:      	cmp	rdx, r9
      73:      	setb	r9b
      77:      	cmp	rcx, rax
      7a:      	setb	al
      7d:      	test	r9b, al
      80:      	je	0x14d <mag_div_vec2f8_independent+0x14d>
      86:      	xor	eax, eax
      88:      	mov	r9, rax
      8b:      	shl	r9, 0x7
      8f:      	add	rcx, r9
      92:      	sub	r8, rax
      95:      	shl	rax, 0x6
      99:      	add	rdx, rax
      9c:      	mov	eax, 0x30
      a1:      	nop	word ptr cs:[rax + rax]
      b0:      	movups	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      b5:      	movups	xmm1, xmmword ptr [rcx + 2*rax - 0x60]
      ba:      	divps	xmm0, xmm1
      bd:      	movups	xmm1, xmmword ptr [rcx + 2*rax - 0x50]
      c2:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
      c7:      	movups	xmm3, xmmword ptr [rcx + 2*rax - 0x30]
      cc:      	movups	xmm4, xmmword ptr [rcx + 2*rax - 0x10]
      d1:      	divps	xmm4, xmm1
      d4:      	movups	xmm1, xmmword ptr [rcx + 2*rax]
      d8:      	divps	xmm1, xmm2
      db:      	movups	xmm2, xmmword ptr [rcx + 2*rax + 0x10]
      e0:      	divps	xmm2, xmm3
      e3:      	movups	xmmword ptr [rdx + rax - 0x30], xmm0
      e8:      	movups	xmmword ptr [rdx + rax - 0x20], xmm4
      ed:      	movups	xmmword ptr [rdx + rax - 0x10], xmm1
      f2:      	movups	xmmword ptr [rdx + rax], xmm2
      f6:      	add	rax, 0x40
      fa:      	dec	r8
      fd:      	jne	0xb0 <mag_div_vec2f8_independent+0xb0>
      ff:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     104:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     109:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     10f:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     115:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     11b:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     121:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     12a:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     133:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     13c:      	movaps	xmm15, xmmword ptr [rsp + 0xb0]
     145:      	add	rsp, 0xc8
     14c:      	ret
     14d:      	mov	rax, r8
     150:      	and	rax, -0x2
     154:      	xor	r9d, r9d
     157:      	mov	r10, rax
     15a:      	nop	word ptr [rax + rax]
     160:      	movq	xmm0, qword ptr [rcx + 2*r9 + 0x80]
     16a:      	movq	xmm2, qword ptr [rcx + 2*r9]
     170:      	punpcklqdq	xmm2, xmm0      # xmm2 = xmm2[0],xmm0[0]
     174:      	movq	xmm0, qword ptr [rcx + 2*r9 + 0xc0]
     17e:      	movq	xmm3, qword ptr [rcx + 2*r9 + 0x40]
     185:      	punpcklqdq	xmm3, xmm0      # xmm3 = xmm3[0],xmm0[0]
     189:      	pshufd	xmm0, xmm3, 0xe8        # xmm0 = xmm3[0,2,2,3]
     18e:      	psrlq	xmm3, 0x20
     193:      	pshufd	xmm1, xmm3, 0xe8        # xmm1 = xmm3[0,2,2,3]
     198:      	pshufd	xmm3, xmm2, 0xe8        # xmm3 = xmm2[0,2,2,3]
     19d:      	divps	xmm0, xmm3
     1a0:      	movaps	xmmword ptr [rsp + 0x10], xmm0
     1a5:      	psrlq	xmm2, 0x20
     1aa:      	pshufd	xmm2, xmm2, 0xe8        # xmm2 = xmm2[0,2,2,3]
     1af:      	divps	xmm1, xmm2
     1b2:      	movq	xmm2, qword ptr [rcx + 2*r9 + 0x88]
     1bc:      	movq	xmm4, qword ptr [rcx + 2*r9 + 0x8]
     1c3:      	punpcklqdq	xmm4, xmm2      # xmm4 = xmm4[0],xmm2[0]
     1c7:      	movq	xmm2, qword ptr [rcx + 2*r9 + 0xc8]
     1d1:      	movq	xmm3, qword ptr [rcx + 2*r9 + 0x48]
     1d8:      	punpcklqdq	xmm3, xmm2      # xmm3 = xmm3[0],xmm2[0]
     1dc:      	pshufd	xmm2, xmm3, 0xe8        # xmm2 = xmm3[0,2,2,3]
     1e1:      	psrlq	xmm3, 0x20
     1e6:      	pshufd	xmm0, xmm3, 0xe8        # xmm0 = xmm3[0,2,2,3]
     1eb:      	pshufd	xmm5, xmm4, 0xe8        # xmm5 = xmm4[0,2,2,3]
     1f0:      	divps	xmm2, xmm5
     1f3:      	psrlq	xmm4, 0x20
     1f8:      	pshufd	xmm4, xmm4, 0xe8        # xmm4 = xmm4[0,2,2,3]
     1fd:      	divps	xmm0, xmm4
     200:      	movaps	xmmword ptr [rsp], xmm0
     204:      	movq	xmm4, qword ptr [rcx + 2*r9 + 0x90]
     20e:      	movq	xmm6, qword ptr [rcx + 2*r9 + 0x10]
     215:      	punpcklqdq	xmm6, xmm4      # xmm6 = xmm6[0],xmm4[0]
     219:      	movq	xmm4, qword ptr [rcx + 2*r9 + 0xd0]
     223:      	movq	xmm7, qword ptr [rcx + 2*r9 + 0x50]
     22a:      	punpcklqdq	xmm7, xmm4      # xmm7 = xmm7[0],xmm4[0]
     22e:      	pshufd	xmm5, xmm7, 0xe8        # xmm5 = xmm7[0,2,2,3]
     233:      	psrlq	xmm7, 0x20
     238:      	pshufd	xmm4, xmm7, 0xe8        # xmm4 = xmm7[0,2,2,3]
     23d:      	pshufd	xmm7, xmm6, 0xe8        # xmm7 = xmm6[0,2,2,3]
     242:      	divps	xmm5, xmm7
     245:      	psrlq	xmm6, 0x20
     24a:      	pshufd	xmm6, xmm6, 0xe8        # xmm6 = xmm6[0,2,2,3]
     24f:      	divps	xmm4, xmm6
     252:      	movq	xmm6, qword ptr [rcx + 2*r9 + 0x98]
     25c:      	movq	xmm8, qword ptr [rcx + 2*r9 + 0x18]
     263:      	punpcklqdq	xmm8, xmm6      # xmm8 = xmm8[0],xmm6[0]
     268:      	movq	xmm6, qword ptr [rcx + 2*r9 + 0xd8]
     272:      	movq	xmm7, qword ptr [rcx + 2*r9 + 0x58]
     279:      	punpcklqdq	xmm7, xmm6      # xmm7 = xmm7[0],xmm6[0]
     27d:      	pshufd	xmm6, xmm7, 0xe8        # xmm6 = xmm7[0,2,2,3]
     282:      	psrlq	xmm7, 0x20
     287:      	pshufd	xmm7, xmm7, 0xe8        # xmm7 = xmm7[0,2,2,3]
     28c:      	pshufd	xmm9, xmm8, 0xe8        # xmm9 = xmm8[0,2,2,3]
     292:      	divps	xmm6, xmm9
     296:      	psrlq	xmm8, 0x20
     29c:      	pshufd	xmm8, xmm8, 0xe8        # xmm8 = xmm8[0,2,2,3]
     2a2:      	divps	xmm7, xmm8
     2a6:      	movq	xmm8, qword ptr [rcx + 2*r9 + 0xa0]
     2b0:      	movq	xmm10, qword ptr [rcx + 2*r9 + 0x20]
     2b7:      	punpcklqdq	xmm10, xmm8     # xmm10 = xmm10[0],xmm8[0]
     2bc:      	movq	xmm8, qword ptr [rcx + 2*r9 + 0xe0]
     2c6:      	movq	xmm11, qword ptr [rcx + 2*r9 + 0x60]
     2cd:      	punpcklqdq	xmm11, xmm8     # xmm11 = xmm11[0],xmm8[0]
     2d2:      	pshufd	xmm9, xmm11, 0xe8       # xmm9 = xmm11[0,2,2,3]
     2d8:      	psrlq	xmm11, 0x20
     2de:      	pshufd	xmm8, xmm11, 0xe8       # xmm8 = xmm11[0,2,2,3]
     2e4:      	pshufd	xmm11, xmm10, 0xe8      # xmm11 = xmm10[0,2,2,3]
     2ea:      	divps	xmm9, xmm11
     2ee:      	psrlq	xmm10, 0x20
     2f4:      	pshufd	xmm10, xmm10, 0xe8      # xmm10 = xmm10[0,2,2,3]
     2fa:      	divps	xmm8, xmm10
     2fe:      	movq	xmm10, qword ptr [rcx + 2*r9 + 0xa8]
     308:      	movq	xmm12, qword ptr [rcx + 2*r9 + 0x28]
     30f:      	punpcklqdq	xmm12, xmm10    # xmm12 = xmm12[0],xmm10[0]
     314:      	movq	xmm10, qword ptr [rcx + 2*r9 + 0xe8]
     31e:      	movq	xmm11, qword ptr [rcx + 2*r9 + 0x68]
     325:      	punpcklqdq	xmm11, xmm10    # xmm11 = xmm11[0],xmm10[0]
     32a:      	pshufd	xmm10, xmm11, 0xe8      # xmm10 = xmm11[0,2,2,3]
     330:      	psrlq	xmm11, 0x20
     336:      	pshufd	xmm11, xmm11, 0xe8      # xmm11 = xmm11[0,2,2,3]
     33c:      	pshufd	xmm13, xmm12, 0xe8      # xmm13 = xmm12[0,2,2,3]
     342:      	divps	xmm10, xmm13
     346:      	psrlq	xmm12, 0x20
     34c:      	pshufd	xmm12, xmm12, 0xe8      # xmm12 = xmm12[0,2,2,3]
     352:      	divps	xmm11, xmm12
     356:      	movq	xmm12, qword ptr [rcx + 2*r9 + 0xb0]
     360:      	movq	xmm14, qword ptr [rcx + 2*r9 + 0x30]
     367:      	punpcklqdq	xmm14, xmm12    # xmm14 = xmm14[0],xmm12[0]
     36c:      	movq	xmm12, qword ptr [rcx + 2*r9 + 0xf0]
     376:      	movq	xmm15, qword ptr [rcx + 2*r9 + 0x70]
     37d:      	punpcklqdq	xmm15, xmm12    # xmm15 = xmm15[0],xmm12[0]
     382:      	pshufd	xmm13, xmm15, 0xe8      # xmm13 = xmm15[0,2,2,3]
     388:      	psrlq	xmm15, 0x20
     38e:      	pshufd	xmm12, xmm15, 0xe8      # xmm12 = xmm15[0,2,2,3]
     394:      	pshufd	xmm15, xmm14, 0xe8      # xmm15 = xmm14[0,2,2,3]
     39a:      	divps	xmm13, xmm15
     39e:      	psrlq	xmm14, 0x20
     3a4:      	pshufd	xmm14, xmm14, 0xe8      # xmm14 = xmm14[0,2,2,3]
     3aa:      	divps	xmm12, xmm14
     3ae:      	movq	xmm14, qword ptr [rcx + 2*r9 + 0xb8]
     3b8:      	movq	xmm0, qword ptr [rcx + 2*r9 + 0x38]
     3bf:      	punpcklqdq	xmm0, xmm14     # xmm0 = xmm0[0],xmm14[0]
     3c4:      	movq	xmm14, qword ptr [rcx + 2*r9 + 0xf8]
     3ce:      	movq	xmm15, qword ptr [rcx + 2*r9 + 0x78]
     3d5:      	punpcklqdq	xmm15, xmm14    # xmm15 = xmm15[0],xmm14[0]
     3da:      	pshufd	xmm14, xmm15, 0xe8      # xmm14 = xmm15[0,2,2,3]
     3e0:      	pshufd	xmm3, xmm0, 0xe8        # xmm3 = xmm0[0,2,2,3]
     3e5:      	divps	xmm14, xmm3
     3e9:      	psrlq	xmm15, 0x20
     3ef:      	pshufd	xmm15, xmm15, 0xe8      # xmm15 = xmm15[0,2,2,3]
     3f5:      	psrlq	xmm0, 0x20
     3fa:      	pshufd	xmm0, xmm0, 0xe8        # xmm0 = xmm0[0,2,2,3]
     3ff:      	divps	xmm15, xmm0
     403:      	movaps	xmm0, xmmword ptr [rsp + 0x10]
     408:      	movss	dword ptr [rdx + r9], xmm0
     40e:      	movss	dword ptr [rdx + r9 + 0x4], xmm1
     415:      	shufps	xmm1, xmm0, 0x11        # xmm1 = xmm1[1,0],xmm0[1,0]
     419:      	movaps	xmm3, xmmword ptr [rsp]
     41d:      	movaps	xmm0, xmm3
     420:      	shufps	xmm0, xmm2, 0x11        # xmm0 = xmm0[1,0],xmm2[1,0]
     424:      	shufps	xmm1, xmm0, 0x22        # xmm1 = xmm1[2,0],xmm0[2,0]
     428:      	movups	xmmword ptr [rdx + r9 + 0x40], xmm1
     42e:      	movlhps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0]
     431:      	movaps	xmm0, xmm5
     434:      	movlhps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0]
     437:      	shufps	xmm2, xmm0, 0x88        # xmm2 = xmm2[0,2],xmm0[0,2]
     43b:      	movups	xmmword ptr [rdx + r9 + 0x8], xmm2
     441:      	shufps	xmm4, xmm5, 0x11        # xmm4 = xmm4[1,0],xmm5[1,0]
     445:      	movaps	xmm0, xmm7
     448:      	shufps	xmm0, xmm6, 0x11        # xmm0 = xmm0[1,0],xmm6[1,0]
     44c:      	shufps	xmm4, xmm0, 0x22        # xmm4 = xmm4[2,0],xmm0[2,0]
     450:      	movups	xmmword ptr [rdx + r9 + 0x50], xmm4
     456:      	movlhps	xmm6, xmm7              # xmm6 = xmm6[0],xmm7[0]
     459:      	movaps	xmm0, xmm9
     45d:      	movlhps	xmm0, xmm8              # xmm0 = xmm0[0],xmm8[0]
     461:      	shufps	xmm6, xmm0, 0x88        # xmm6 = xmm6[0,2],xmm0[0,2]
     465:      	movups	xmmword ptr [rdx + r9 + 0x18], xmm6
     46b:      	shufps	xmm8, xmm9, 0x11        # xmm8 = xmm8[1,0],xmm9[1,0]
     470:      	movaps	xmm0, xmm11
     474:      	shufps	xmm0, xmm10, 0x11       # xmm0 = xmm0[1,0],xmm10[1,0]
     479:      	shufps	xmm8, xmm0, 0x22        # xmm8 = xmm8[2,0],xmm0[2,0]
     47e:      	movups	xmmword ptr [rdx + r9 + 0x60], xmm8
     484:      	movlhps	xmm10, xmm11            # xmm10 = xmm10[0],xmm11[0]
     488:      	movaps	xmm0, xmm13
     48c:      	movlhps	xmm0, xmm12             # xmm0 = xmm0[0],xmm12[0]
     490:      	shufps	xmm10, xmm0, 0x88       # xmm10 = xmm10[0,2],xmm0[0,2]
     495:      	movups	xmmword ptr [rdx + r9 + 0x28], xmm10
     49b:      	shufps	xmm12, xmm13, 0x11      # xmm12 = xmm12[1,0],xmm13[1,0]
     4a0:      	movaps	xmm0, xmm15
     4a4:      	shufps	xmm0, xmm14, 0x11       # xmm0 = xmm0[1,0],xmm14[1,0]
     4a9:      	shufps	xmm12, xmm0, 0x22       # xmm12 = xmm12[2,0],xmm0[2,0]
     4ae:      	movups	xmmword ptr [rdx + r9 + 0x70], xmm12
     4b4:      	movss	dword ptr [rdx + r9 + 0x38], xmm14
     4bb:      	movss	dword ptr [rdx + r9 + 0x3c], xmm15
     4c2:      	sub	r9, -0x80
     4c6:      	add	r10, -0x2
     4ca:      	jne	0x160 <mag_div_vec2f8_independent+0x160>
     4d0:      	cmp	r8, rax
     4d3:      	je	0xff <mag_div_vec2f8_independent+0xff>
     4d9:      	jmp	0x88 <mag_div_vec2f8_independent+0x88>
0000000000000000 <mag_div_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x20 <mag_div_vec2f_dependent+0x20>
       5:      	cmp	r8, 0x1
       9:      	jne	0x27 <mag_div_vec2f_dependent+0x27>
       b:      	movss	xmm1, dword ptr [rip]   # 0x13 <mag_div_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3b800000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0x96 <mag_div_vec2f_dependent+0x96>
      1b:      	jmp	0xb4 <mag_div_vec2f_dependent+0xb4>
      20:      	xorps	xmm0, xmm0
      23:      	movlps	qword ptr [rdx], xmm0
      26:      	ret
      27:      	mov	r11, r8
      2a:      	and	r11, -0x2
      2e:      	lea	r9, [rcx - 0x10]
      32:      	movss	xmm0, dword ptr [rip]   # 0x3a <mag_div_vec2f_dependent+0x3a>
		0000000000000036:  IMAGE_REL_AMD64_REL32	__real@3e800000
      3a:      	xor	eax, eax
      3c:      	movss	xmm1, dword ptr [rip]   # 0x44 <mag_div_vec2f_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3c800000
      44:      	nop	word ptr cs:[rax + rax]
      50:      	mulss	xmm0, xmm1
      54:      	addss	xmm0, dword ptr [r9 + 0x18]
      5a:      	divss	xmm0, dword ptr [r9 + 0x10]
      60:      	mov	r10, qword ptr [r9 + 0x20]
      64:      	mulss	xmm0, xmm1
      68:      	addss	xmm0, dword ptr [r9 + 0x28]
      6e:      	add	r9, 0x20
      72:      	movd	xmm2, r10d
      77:      	divss	xmm0, xmm2
      7b:      	add	rax, 0x2
      7f:      	cmp	r11, rax
      82:      	jne	0x50 <mag_div_vec2f_dependent+0x50>
      84:      	movss	xmm1, dword ptr [rip]   # 0x8c <mag_div_vec2f_dependent+0x8c>
		0000000000000088:  IMAGE_REL_AMD64_REL32	__real@3c800000
      8c:      	mulss	xmm1, xmm0
      90:      	test	r8b, 0x1
      94:      	je	0xb4 <mag_div_vec2f_dependent+0xb4>
      96:      	shl	rax, 0x4
      9a:      	lea	r9, [rcx + rax]
      9e:      	addss	xmm1, dword ptr [rcx + rax + 0x8]
      a4:      	mov	r10, qword ptr [rcx + rax]
      a8:      	movd	xmm0, r10d
      ad:      	divss	xmm1, xmm0
      b1:      	movaps	xmm0, xmm1
      b4:      	movss	xmm1, dword ptr [r9 + 0xc]
      ba:      	shr	r10, 0x20
      be:      	movd	xmm2, r10d
      c3:      	divss	xmm1, xmm2
      c7:      	unpcklps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
      ca:      	movlps	qword ptr [rdx], xmm0
      cd:      	ret
0000000000000000 <mag_div_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x74 <mag_div_vec2f_independent+0x74>
       5:      	cmp	r8, 0x1
       9:      	je	0x2b <mag_div_vec2f_independent+0x2b>
       b:      	lea	rax, [rdx + 8*r8]
       f:      	mov	r9, r8
      12:      	shl	r9, 0x4
      16:      	add	r9, rcx
      19:      	cmp	rdx, r9
      1c:      	setb	r9b
      20:      	cmp	rcx, rax
      23:      	setb	al
      26:      	test	r9b, al
      29:      	je	0x75 <mag_div_vec2f_independent+0x75>
      2b:      	xor	eax, eax
      2d:      	mov	r9, rax
      30:      	shl	r9, 0x4
      34:      	add	rcx, r9
      37:      	add	rcx, 0x8
      3b:      	nop	dword ptr [rax + rax]
      40:      	movss	xmm0, dword ptr [rcx]
      44:      	movss	xmm1, dword ptr [rcx + 0x4]
      49:      	divss	xmm0, dword ptr [rcx - 0x8]
      4e:      	divss	xmm1, dword ptr [rcx - 0x4]
      53:      	movd	r9d, xmm0
      58:      	movd	r10d, xmm1
      5d:      	shl	r10, 0x20
      61:      	or	r9, r10
      64:      	mov	qword ptr [rdx + 8*rax], r9
      68:      	inc	rax
      6b:      	add	rcx, 0x10
      6f:      	cmp	r8, rax
      72:      	jne	0x40 <mag_div_vec2f_independent+0x40>
      74:      	ret
      75:      	mov	rax, r8
      78:      	and	rax, -0x2
      7c:      	xor	r9d, r9d
      7f:      	mov	r10, rcx
      82:      	nop	word ptr cs:[rax + rax]
      90:      	movups	xmm0, xmmword ptr [r10]
      94:      	movups	xmm1, xmmword ptr [r10 + 0x10]
      99:      	movaps	xmm2, xmm0
      9c:      	movlhps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0]
      9f:      	unpckhpd	xmm0, xmm1              # xmm0 = xmm0[1],xmm1[1]
      a3:      	divps	xmm0, xmm2
      a6:      	movups	xmmword ptr [rdx + 8*r9], xmm0
      ab:      	add	r9, 0x2
      af:      	add	r10, 0x20
      b3:      	cmp	rax, r9
      b6:      	jne	0x90 <mag_div_vec2f_independent+0x90>
      b8:      	cmp	r8, rax
      bb:      	je	0x74 <mag_div_vec2f_independent+0x74>
      bd:      	jmp	0x2d <mag_div_vec2f_independent+0x2d>
0000000000000000 <mag_dot_vec2d2_independent>:
       0:      	sub	rsp, 0x18
       4:      	movapd	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0x9d <mag_dot_vec2d2_independent+0x9d>
      12:      	cmp	r8, 0x1
      16:      	je	0x3e <mag_dot_vec2d2_independent+0x3e>
      18:      	mov	rax, r8
      1b:      	shl	rax, 0x4
      1f:      	add	rax, rdx
      22:      	mov	r9, r8
      25:      	shl	r9, 0x6
      29:      	add	r9, rcx
      2c:      	cmp	rdx, r9
      2f:      	setb	r9b
      33:      	cmp	rcx, rax
      36:      	setb	al
      39:      	test	r9b, al
      3c:      	je	0xa6 <mag_dot_vec2d2_independent+0xa6>
      3e:      	xor	eax, eax
      40:      	sub	r8, rax
      43:      	shl	rax, 0x4
      47:      	xorpd	xmm0, xmm0
      4b:      	nop	dword ptr [rax + rax]
      50:      	movupd	xmm1, xmmword ptr [rcx + 4*rax]
      55:      	movupd	xmm2, xmmword ptr [rcx + 4*rax + 0x10]
      5b:      	movupd	xmm3, xmmword ptr [rcx + 4*rax + 0x20]
      61:      	movupd	xmm4, xmmword ptr [rcx + 4*rax + 0x30]
      67:      	movapd	xmm5, xmm1
      6b:      	unpcklpd	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0]
      6f:      	movapd	xmm6, xmm3
      73:      	unpcklpd	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0]
      77:      	mulpd	xmm6, xmm5
      7b:      	addpd	xmm6, xmm0
      7f:      	unpckhpd	xmm1, xmm2              # xmm1 = xmm1[1],xmm2[1]
      83:      	unpckhpd	xmm3, xmm4              # xmm3 = xmm3[1],xmm4[1]
      87:      	mulpd	xmm3, xmm1
      8b:      	addpd	xmm3, xmm6
      8f:      	movupd	xmmword ptr [rdx + rax], xmm3
      94:      	add	rax, 0x10
      98:      	dec	r8
      9b:      	jne	0x50 <mag_dot_vec2d2_independent+0x50>
      9d:      	movaps	xmm6, xmmword ptr [rsp]
      a1:      	add	rsp, 0x18
      a5:      	ret
      a6:      	mov	rax, r8
      a9:      	and	rax, -0x2
      ad:      	xor	r9d, r9d
      b0:      	xorpd	xmm0, xmm0
      b4:      	mov	r10, rax
      b7:      	nop	word ptr [rax + rax]
      c0:      	movsd	xmm2, qword ptr [rcx + 4*r9]
      c6:      	movsd	xmm3, qword ptr [rcx + 4*r9 + 0x8]
      cd:      	movsd	xmm4, qword ptr [rcx + 4*r9 + 0x10]
      d4:      	movhpd	xmm2, qword ptr [rcx + 4*r9 + 0x40] # xmm2 = xmm2[0],mem[0]
      db:      	movhpd	xmm3, qword ptr [rcx + 4*r9 + 0x48] # xmm3 = xmm3[0],mem[0]
      e2:      	movsd	xmm5, qword ptr [rcx + 4*r9 + 0x18]
      e9:      	movsd	xmm1, qword ptr [rcx + 4*r9 + 0x20]
      f0:      	movhpd	xmm1, qword ptr [rcx + 4*r9 + 0x60] # xmm1 = xmm1[0],mem[0]
      f7:      	mulpd	xmm1, xmm2
      fb:      	movsd	xmm2, qword ptr [rcx + 4*r9 + 0x28]
     102:      	movhpd	xmm2, qword ptr [rcx + 4*r9 + 0x68] # xmm2 = xmm2[0],mem[0]
     109:      	mulpd	xmm2, xmm3
     10d:      	addpd	xmm1, xmm0
     111:      	movhpd	xmm4, qword ptr [rcx + 4*r9 + 0x50] # xmm4 = xmm4[0],mem[0]
     118:      	addpd	xmm1, xmm2
     11c:      	movhpd	xmm5, qword ptr [rcx + 4*r9 + 0x58] # xmm5 = xmm5[0],mem[0]
     123:      	movsd	xmm2, qword ptr [rcx + 4*r9 + 0x30]
     12a:      	movhpd	xmm2, qword ptr [rcx + 4*r9 + 0x70] # xmm2 = xmm2[0],mem[0]
     131:      	mulpd	xmm2, xmm4
     135:      	movsd	xmm3, qword ptr [rcx + 4*r9 + 0x38]
     13c:      	movhpd	xmm3, qword ptr [rcx + 4*r9 + 0x78] # xmm3 = xmm3[0],mem[0]
     143:      	mulpd	xmm3, xmm5
     147:      	addpd	xmm2, xmm0
     14b:      	addpd	xmm2, xmm3
     14f:      	movapd	xmm3, xmm1
     153:      	unpcklpd	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0]
     157:      	movhlps	xmm2, xmm1              # xmm2 = xmm1[1],xmm2[1]
     15a:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm2
     160:      	movupd	xmmword ptr [rdx + r9], xmm3
     166:      	add	r9, 0x20
     16a:      	add	r10, -0x2
     16e:      	jne	0xc0 <mag_dot_vec2d2_independent+0xc0>
     174:      	cmp	r8, rax
     177:      	je	0x9d <mag_dot_vec2d2_independent+0x9d>
     17d:      	jmp	0x40 <mag_dot_vec2d2_independent+0x40>
0000000000000000 <mag_dot_vec2d4_independent>:
       0:      	sub	rsp, 0x48
       4:      	movapd	xmmword ptr [rsp + 0x30], xmm9
       b:      	movapd	xmmword ptr [rsp + 0x20], xmm8
      12:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      18:      	movaps	xmmword ptr [rsp], xmm6
      1c:      	test	r8, r8
      1f:      	je	0x11c <mag_dot_vec2d4_independent+0x11c>
      25:      	cmp	r8, 0x1
      29:      	je	0x55 <mag_dot_vec2d4_independent+0x55>
      2b:      	mov	rax, r8
      2e:      	shl	rax, 0x5
      32:      	add	rax, rdx
      35:      	mov	r9, r8
      38:      	shl	r9, 0x7
      3c:      	add	r9, rcx
      3f:      	cmp	rdx, r9
      42:      	setb	r9b
      46:      	cmp	rcx, rax
      49:      	setb	al
      4c:      	test	r9b, al
      4f:      	je	0x136 <mag_dot_vec2d4_independent+0x136>
      55:      	xor	eax, eax
      57:      	mov	r9, rax
      5a:      	shl	r9, 0x7
      5e:      	add	rcx, r9
      61:      	sub	r8, rax
      64:      	shl	rax, 0x5
      68:      	add	rdx, rax
      6b:      	mov	eax, 0x10
      70:      	xorpd	xmm0, xmm0
      74:      	nop	word ptr cs:[rax + rax]
      80:      	movupd	xmm3, xmmword ptr [rcx + 4*rax + 0x10]
      86:      	movupd	xmm1, xmmword ptr [rcx + 4*rax]
      8b:      	movupd	xmm4, xmmword ptr [rcx + 4*rax - 0x40]
      91:      	movupd	xmm5, xmmword ptr [rcx + 4*rax - 0x30]
      97:      	movupd	xmm2, xmmword ptr [rcx + 4*rax - 0x20]
      9d:      	movupd	xmm6, xmmword ptr [rcx + 4*rax - 0x10]
      a3:      	movapd	xmm7, xmm4
      a7:      	unpcklpd	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0]
      ab:      	movapd	xmm8, xmm1
      b0:      	unpcklpd	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
      b5:      	mulpd	xmm8, xmm7
      ba:      	addpd	xmm8, xmm0
      bf:      	unpckhpd	xmm4, xmm5              # xmm4 = xmm4[1],xmm5[1]
      c3:      	unpckhpd	xmm1, xmm3              # xmm1 = xmm1[1],xmm3[1]
      c7:      	mulpd	xmm1, xmm4
      cb:      	addpd	xmm1, xmm8
      d0:      	movupd	xmm3, xmmword ptr [rcx + 4*rax + 0x30]
      d6:      	movupd	xmm4, xmmword ptr [rcx + 4*rax + 0x20]
      dc:      	movapd	xmm5, xmm2
      e0:      	unpcklpd	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0]
      e4:      	movapd	xmm7, xmm4
      e8:      	unpcklpd	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
      ec:      	mulpd	xmm7, xmm5
      f0:      	addpd	xmm7, xmm0
      f4:      	unpckhpd	xmm2, xmm6              # xmm2 = xmm2[1],xmm6[1]
      f8:      	unpckhpd	xmm4, xmm3              # xmm4 = xmm4[1],xmm3[1]
      fc:      	mulpd	xmm4, xmm2
     100:      	addpd	xmm4, xmm7
     104:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm1
     10a:      	movupd	xmmword ptr [rdx + rax], xmm4
     10f:      	add	rax, 0x20
     113:      	dec	r8
     116:      	jne	0x80 <mag_dot_vec2d4_independent+0x80>
     11c:      	movaps	xmm6, xmmword ptr [rsp]
     120:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     125:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     12b:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     131:      	add	rsp, 0x48
     135:      	ret
     136:      	mov	rax, r8
     139:      	and	rax, -0x2
     13d:      	xor	r9d, r9d
     140:      	xorpd	xmm0, xmm0
     144:      	mov	r10, rax
     147:      	nop	word ptr [rax + rax]
     150:      	movsd	xmm8, qword ptr [rcx + 4*r9]
     156:      	movsd	xmm4, qword ptr [rcx + 4*r9 + 0x8]
     15d:      	movhpd	xmm8, qword ptr [rcx + 4*r9 + 0x80] # xmm8 = xmm8[0],mem[0]
     167:      	movhpd	xmm4, qword ptr [rcx + 4*r9 + 0x88] # xmm4 = xmm4[0],mem[0]
     171:      	movsd	xmm6, qword ptr [rcx + 4*r9 + 0x10]
     178:      	movsd	xmm1, qword ptr [rcx + 4*r9 + 0x40]
     17f:      	movhpd	xmm1, qword ptr [rcx + 4*r9 + 0xc0] # xmm1 = xmm1[0],mem[0]
     189:      	movsd	xmm7, qword ptr [rcx + 4*r9 + 0x18]
     190:      	movsd	xmm3, qword ptr [rcx + 4*r9 + 0x48]
     197:      	movhpd	xmm3, qword ptr [rcx + 4*r9 + 0xc8] # xmm3 = xmm3[0],mem[0]
     1a1:      	movhpd	xmm6, qword ptr [rcx + 4*r9 + 0x90] # xmm6 = xmm6[0],mem[0]
     1ab:      	movhpd	xmm7, qword ptr [rcx + 4*r9 + 0x98] # xmm7 = xmm7[0],mem[0]
     1b5:      	movsd	xmm2, qword ptr [rcx + 4*r9 + 0x50]
     1bc:      	movhpd	xmm2, qword ptr [rcx + 4*r9 + 0xd0] # xmm2 = xmm2[0],mem[0]
     1c6:      	movsd	xmm5, qword ptr [rcx + 4*r9 + 0x58]
     1cd:      	movhpd	xmm5, qword ptr [rcx + 4*r9 + 0xd8] # xmm5 = xmm5[0],mem[0]
     1d7:      	mulpd	xmm1, xmm8
     1dc:      	movsd	xmm8, qword ptr [rcx + 4*r9 + 0x20]
     1e3:      	movhpd	xmm8, qword ptr [rcx + 4*r9 + 0xa0] # xmm8 = xmm8[0],mem[0]
     1ed:      	mulpd	xmm3, xmm4
     1f1:      	movsd	xmm9, qword ptr [rcx + 4*r9 + 0x28]
     1f8:      	movhpd	xmm9, qword ptr [rcx + 4*r9 + 0xa8] # xmm9 = xmm9[0],mem[0]
     202:      	mulpd	xmm2, xmm6
     206:      	movsd	xmm4, qword ptr [rcx + 4*r9 + 0x60]
     20d:      	movhpd	xmm4, qword ptr [rcx + 4*r9 + 0xe0] # xmm4 = xmm4[0],mem[0]
     217:      	mulpd	xmm5, xmm7
     21b:      	movsd	xmm7, qword ptr [rcx + 4*r9 + 0x68]
     222:      	movhpd	xmm7, qword ptr [rcx + 4*r9 + 0xe8] # xmm7 = xmm7[0],mem[0]
     22c:      	mulpd	xmm4, xmm8
     231:      	movsd	xmm8, qword ptr [rcx + 4*r9 + 0x30]
     238:      	movhpd	xmm8, qword ptr [rcx + 4*r9 + 0xb0] # xmm8 = xmm8[0],mem[0]
     242:      	mulpd	xmm7, xmm9
     247:      	movsd	xmm9, qword ptr [rcx + 4*r9 + 0x38]
     24e:      	movhpd	xmm9, qword ptr [rcx + 4*r9 + 0xb8] # xmm9 = xmm9[0],mem[0]
     258:      	movsd	xmm6, qword ptr [rcx + 4*r9 + 0x70]
     25f:      	movhpd	xmm6, qword ptr [rcx + 4*r9 + 0xf0] # xmm6 = xmm6[0],mem[0]
     269:      	mulpd	xmm6, xmm8
     26e:      	movsd	xmm8, qword ptr [rcx + 4*r9 + 0x78]
     275:      	movhpd	xmm8, qword ptr [rcx + 4*r9 + 0xf8] # xmm8 = xmm8[0],mem[0]
     27f:      	mulpd	xmm8, xmm9
     284:      	addpd	xmm1, xmm0
     288:      	addpd	xmm1, xmm3
     28c:      	addpd	xmm2, xmm0
     290:      	addpd	xmm2, xmm5
     294:      	addpd	xmm4, xmm0
     298:      	addpd	xmm4, xmm7
     29c:      	addpd	xmm6, xmm0
     2a0:      	addpd	xmm6, xmm8
     2a5:      	movapd	xmm3, xmm1
     2a9:      	unpcklpd	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0]
     2ad:      	movapd	xmm5, xmm4
     2b1:      	unpcklpd	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0]
     2b5:      	movhlps	xmm2, xmm1              # xmm2 = xmm1[1],xmm2[1]
     2b8:      	movhlps	xmm6, xmm4              # xmm6 = xmm4[1],xmm6[1]
     2bb:      	movups	xmmword ptr [rdx + r9 + 0x30], xmm6
     2c1:      	movups	xmmword ptr [rdx + r9 + 0x20], xmm2
     2c7:      	movupd	xmmword ptr [rdx + r9 + 0x10], xmm5
     2ce:      	movupd	xmmword ptr [rdx + r9], xmm3
     2d4:      	add	r9, 0x40
     2d8:      	add	r10, -0x2
     2dc:      	jne	0x150 <mag_dot_vec2d4_independent+0x150>
     2e2:      	cmp	r8, rax
     2e5:      	je	0x11c <mag_dot_vec2d4_independent+0x11c>
     2eb:      	jmp	0x57 <mag_dot_vec2d4_independent+0x57>
0000000000000000 <mag_dot_vec2d8_independent>:
       0:      	sub	rsp, 0xd8
       7:      	movapd	xmmword ptr [rsp + 0xc0], xmm15
      11:      	movaps	xmmword ptr [rsp + 0xb0], xmm14
      1a:      	movapd	xmmword ptr [rsp + 0xa0], xmm13
      24:      	movapd	xmmword ptr [rsp + 0x90], xmm12
      2e:      	movaps	xmmword ptr [rsp + 0x80], xmm11
      37:      	movapd	xmmword ptr [rsp + 0x70], xmm10
      3e:      	movaps	xmmword ptr [rsp + 0x60], xmm9
      44:      	movapd	xmmword ptr [rsp + 0x50], xmm8
      4b:      	movaps	xmmword ptr [rsp + 0x40], xmm7
      50:      	movaps	xmmword ptr [rsp + 0x30], xmm6
      55:      	test	r8, r8
      58:      	je	0x1f0 <mag_dot_vec2d8_independent+0x1f0>
      5e:      	cmp	r8, 0x1
      62:      	je	0x8e <mag_dot_vec2d8_independent+0x8e>
      64:      	mov	rax, r8
      67:      	shl	rax, 0x6
      6b:      	add	rax, rdx
      6e:      	mov	r9, r8
      71:      	shl	r9, 0x8
      75:      	add	r9, rcx
      78:      	cmp	rdx, r9
      7b:      	setb	r9b
      7f:      	cmp	rcx, rax
      82:      	setb	al
      85:      	test	r9b, al
      88:      	je	0x241 <mag_dot_vec2d8_independent+0x241>
      8e:      	xor	eax, eax
      90:      	mov	r9, rax
      93:      	shl	r9, 0x8
      97:      	add	rcx, r9
      9a:      	sub	r8, rax
      9d:      	shl	rax, 0x6
      a1:      	add	rdx, rax
      a4:      	mov	eax, 0x30
      a9:      	xorpd	xmm0, xmm0
      ad:      	nop	dword ptr [rax]
      b0:      	movupd	xmm2, xmmword ptr [rcx + 4*rax - 0x30]
      b6:      	movupd	xmm1, xmmword ptr [rcx + 4*rax - 0x40]
      bc:      	movupd	xmm4, xmmword ptr [rcx + 4*rax - 0xc0]
      c5:      	movupd	xmm5, xmmword ptr [rcx + 4*rax - 0xb0]
      ce:      	movupd	xmm3, xmmword ptr [rcx + 4*rax - 0xa0]
      d7:      	movupd	xmm6, xmmword ptr [rcx + 4*rax - 0x90]
      e0:      	movapd	xmm7, xmm4
      e4:      	unpcklpd	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0]
      e8:      	movapd	xmm8, xmm1
      ed:      	unpcklpd	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0]
      f2:      	mulpd	xmm8, xmm7
      f7:      	addpd	xmm8, xmm0
      fc:      	unpckhpd	xmm4, xmm5              # xmm4 = xmm4[1],xmm5[1]
     100:      	unpckhpd	xmm1, xmm2              # xmm1 = xmm1[1],xmm2[1]
     104:      	mulpd	xmm1, xmm4
     108:      	addpd	xmm1, xmm8
     10d:      	movupd	xmm4, xmmword ptr [rcx + 4*rax - 0x10]
     113:      	movupd	xmm2, xmmword ptr [rcx + 4*rax - 0x20]
     119:      	movapd	xmm5, xmm3
     11d:      	unpcklpd	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0]
     121:      	movapd	xmm7, xmm2
     125:      	unpcklpd	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0]
     129:      	mulpd	xmm7, xmm5
     12d:      	addpd	xmm7, xmm0
     131:      	unpckhpd	xmm3, xmm6              # xmm3 = xmm3[1],xmm6[1]
     135:      	unpckhpd	xmm2, xmm4              # xmm2 = xmm2[1],xmm4[1]
     139:      	mulpd	xmm2, xmm3
     13d:      	addpd	xmm2, xmm7
     141:      	movupd	xmm4, xmmword ptr [rcx + 4*rax - 0x70]
     147:      	movupd	xmm5, xmmword ptr [rcx + 4*rax - 0x80]
     14d:      	movupd	xmm6, xmmword ptr [rcx + 4*rax + 0x10]
     153:      	movupd	xmm3, xmmword ptr [rcx + 4*rax]
     158:      	movapd	xmm7, xmm5
     15c:      	unpcklpd	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0]
     160:      	movapd	xmm8, xmm3
     165:      	unpcklpd	xmm8, xmm6              # xmm8 = xmm8[0],xmm6[0]
     16a:      	mulpd	xmm8, xmm7
     16f:      	addpd	xmm8, xmm0
     174:      	unpckhpd	xmm5, xmm4              # xmm5 = xmm5[1],xmm4[1]
     178:      	unpckhpd	xmm3, xmm6              # xmm3 = xmm3[1],xmm6[1]
     17c:      	mulpd	xmm3, xmm5
     180:      	addpd	xmm3, xmm8
     185:      	movupd	xmm4, xmmword ptr [rcx + 4*rax - 0x50]
     18b:      	movupd	xmm5, xmmword ptr [rcx + 4*rax - 0x60]
     191:      	movupd	xmm6, xmmword ptr [rcx + 4*rax + 0x30]
     197:      	movupd	xmm7, xmmword ptr [rcx + 4*rax + 0x20]
     19d:      	movapd	xmm8, xmm5
     1a2:      	unpcklpd	xmm8, xmm4              # xmm8 = xmm8[0],xmm4[0]
     1a7:      	movapd	xmm9, xmm7
     1ac:      	unpcklpd	xmm9, xmm6              # xmm9 = xmm9[0],xmm6[0]
     1b1:      	mulpd	xmm9, xmm8
     1b6:      	addpd	xmm9, xmm0
     1bb:      	unpckhpd	xmm5, xmm4              # xmm5 = xmm5[1],xmm4[1]
     1bf:      	unpckhpd	xmm7, xmm6              # xmm7 = xmm7[1],xmm6[1]
     1c3:      	mulpd	xmm7, xmm5
     1c7:      	addpd	xmm7, xmm9
     1cc:      	movupd	xmmword ptr [rdx + rax - 0x30], xmm1
     1d2:      	movupd	xmmword ptr [rdx + rax - 0x20], xmm2
     1d8:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm3
     1de:      	movupd	xmmword ptr [rdx + rax], xmm7
     1e3:      	add	rax, 0x40
     1e7:      	dec	r8
     1ea:      	jne	0xb0 <mag_dot_vec2d8_independent+0xb0>
     1f0:      	movaps	xmm6, xmmword ptr [rsp + 0x30]
     1f5:      	movaps	xmm7, xmmword ptr [rsp + 0x40]
     1fa:      	movaps	xmm8, xmmword ptr [rsp + 0x50]
     200:      	movaps	xmm9, xmmword ptr [rsp + 0x60]
     206:      	movaps	xmm10, xmmword ptr [rsp + 0x70]
     20c:      	movaps	xmm11, xmmword ptr [rsp + 0x80]
     215:      	movaps	xmm12, xmmword ptr [rsp + 0x90]
     21e:      	movaps	xmm13, xmmword ptr [rsp + 0xa0]
     227:      	movaps	xmm14, xmmword ptr [rsp + 0xb0]
     230:      	movaps	xmm15, xmmword ptr [rsp + 0xc0]
     239:      	add	rsp, 0xd8
     240:      	ret
     241:      	mov	rax, r8
     244:      	and	rax, -0x2
     248:      	lea	r9, [rcx + 0x1f8]
     24f:      	xor	r10d, r10d
     252:      	mov	r11, rax
     255:      	nop	word ptr cs:[rax + rax]
     260:      	movsd	xmm7, qword ptr [r9 + 4*r10 - 0x1f8]
     26a:      	movsd	xmm12, qword ptr [r9 + 4*r10 - 0x1f0]
     274:      	movhpd	xmm7, qword ptr [r9 + 4*r10 - 0xf8] # xmm7 = xmm7[0],mem[0]
     27e:      	movhpd	xmm12, qword ptr [r9 + 4*r10 - 0xf0] # xmm12 = xmm12[0],mem[0]
     288:      	movsd	xmm13, qword ptr [r9 + 4*r10 - 0x1e8]
     292:      	movsd	xmm6, qword ptr [r9 + 4*r10 - 0x178]
     29c:      	movhpd	xmm6, qword ptr [r9 + 4*r10 - 0x78] # xmm6 = xmm6[0],mem[0]
     2a3:      	movsd	xmm9, qword ptr [r9 + 4*r10 - 0x1e0]
     2ad:      	movsd	xmm0, qword ptr [r9 + 4*r10 - 0x170]
     2b7:      	movhpd	xmm0, qword ptr [r9 + 4*r10 - 0x70] # xmm0 = xmm0[0],mem[0]
     2be:      	movapd	xmm2, xmm0
     2c2:      	movhpd	xmm13, qword ptr [r9 + 4*r10 - 0xe8] # xmm13 = xmm13[0],mem[0]
     2cc:      	movhpd	xmm9, qword ptr [r9 + 4*r10 - 0xe0] # xmm9 = xmm9[0],mem[0]
     2d6:      	movsd	xmm1, qword ptr [r9 + 4*r10 - 0x168]
     2e0:      	movhpd	xmm1, qword ptr [r9 + 4*r10 - 0x68] # xmm1 = xmm1[0],mem[0]
     2e7:      	movsd	xmm0, qword ptr [r9 + 4*r10 - 0x160]
     2f1:      	movhps	xmm0, qword ptr [r9 + 4*r10 - 0x60] # xmm0 = xmm0[0,1],mem[0,1]
     2f7:      	movaps	xmmword ptr [rsp + 0x10], xmm0
     2fc:      	movsd	xmm15, qword ptr [r9 + 4*r10 - 0x1d8]
     306:      	movhpd	xmm15, qword ptr [r9 + 4*r10 - 0xd8] # xmm15 = xmm15[0],mem[0]
     310:      	movsd	xmm14, qword ptr [r9 + 4*r10 - 0x1d0]
     31a:      	movhpd	xmm14, qword ptr [r9 + 4*r10 - 0xd0] # xmm14 = xmm14[0],mem[0]
     324:      	movsd	xmm3, qword ptr [r9 + 4*r10 - 0x158]
     32e:      	movhpd	xmm3, qword ptr [r9 + 4*r10 - 0x58] # xmm3 = xmm3[0],mem[0]
     335:      	movsd	xmm0, qword ptr [r9 + 4*r10 - 0x150]
     33f:      	movhps	xmm0, qword ptr [r9 + 4*r10 - 0x50] # xmm0 = xmm0[0,1],mem[0,1]
     345:      	movaps	xmmword ptr [rsp], xmm0
     349:      	movsd	xmm11, qword ptr [r9 + 4*r10 - 0x1c8]
     353:      	movhpd	xmm11, qword ptr [r9 + 4*r10 - 0xc8] # xmm11 = xmm11[0],mem[0]
     35d:      	movsd	xmm8, qword ptr [r9 + 4*r10 - 0x1c0]
     367:      	movhpd	xmm8, qword ptr [r9 + 4*r10 - 0xc0] # xmm8 = xmm8[0],mem[0]
     371:      	movsd	xmm4, qword ptr [r9 + 4*r10 - 0x148]
     37b:      	movhpd	xmm4, qword ptr [r9 + 4*r10 - 0x48] # xmm4 = xmm4[0],mem[0]
     382:      	movsd	xmm10, qword ptr [r9 + 4*r10 - 0x140]
     38c:      	movhpd	xmm10, qword ptr [r9 + 4*r10 - 0x40] # xmm10 = xmm10[0],mem[0]
     393:      	movsd	xmm0, qword ptr [r9 + 4*r10 - 0x1b8]
     39d:      	movhpd	xmm0, qword ptr [r9 + 4*r10 - 0xb8] # xmm0 = xmm0[0],mem[0]
     3a7:      	movsd	xmm5, qword ptr [r9 + 4*r10 - 0x1b0]
     3b1:      	movhpd	xmm5, qword ptr [r9 + 4*r10 - 0xb0] # xmm5 = xmm5[0],mem[0]
     3bb:      	mulpd	xmm6, xmm7
     3bf:      	movsd	xmm7, qword ptr [r9 + 4*r10 - 0x138]
     3c9:      	movhpd	xmm7, qword ptr [r9 + 4*r10 - 0x38] # xmm7 = xmm7[0],mem[0]
     3d0:      	mulpd	xmm2, xmm12
     3d5:      	movapd	xmmword ptr [rsp + 0x20], xmm2
     3db:      	movsd	xmm12, qword ptr [r9 + 4*r10 - 0x130]
     3e5:      	movhpd	xmm12, qword ptr [r9 + 4*r10 - 0x30] # xmm12 = xmm12[0],mem[0]
     3ec:      	mulpd	xmm1, xmm13
     3f1:      	movsd	xmm13, qword ptr [r9 + 4*r10 - 0x1a8]
     3fb:      	movhpd	xmm13, qword ptr [r9 + 4*r10 - 0xa8] # xmm13 = xmm13[0],mem[0]
     405:      	movapd	xmm2, xmmword ptr [rsp + 0x10]
     40b:      	mulpd	xmm2, xmm9
     410:      	movapd	xmmword ptr [rsp + 0x10], xmm2
     416:      	movsd	xmm2, qword ptr [r9 + 4*r10 - 0x1a0]
     420:      	movhpd	xmm2, qword ptr [r9 + 4*r10 - 0xa0] # xmm2 = xmm2[0],mem[0]
     42a:      	mulpd	xmm3, xmm15
     42f:      	movsd	xmm9, qword ptr [r9 + 4*r10 - 0x128]
     439:      	movhpd	xmm9, qword ptr [r9 + 4*r10 - 0x28] # xmm9 = xmm9[0],mem[0]
     440:      	movapd	xmm15, xmmword ptr [rsp]
     446:      	mulpd	xmm15, xmm14
     44b:      	movapd	xmmword ptr [rsp], xmm15
     451:      	movsd	xmm15, qword ptr [r9 + 4*r10 - 0x120]
     45b:      	movhpd	xmm15, qword ptr [r9 + 4*r10 - 0x20] # xmm15 = xmm15[0],mem[0]
     462:      	mulpd	xmm4, xmm11
     467:      	movsd	xmm14, qword ptr [r9 + 4*r10 - 0x198]
     471:      	movhpd	xmm14, qword ptr [r9 + 4*r10 - 0x98] # xmm14 = xmm14[0],mem[0]
     47b:      	mulpd	xmm10, xmm8
     480:      	movsd	xmm8, qword ptr [r9 + 4*r10 - 0x190]
     48a:      	movhpd	xmm8, qword ptr [r9 + 4*r10 - 0x90] # xmm8 = xmm8[0],mem[0]
     494:      	mulpd	xmm7, xmm0
     498:      	movsd	xmm11, qword ptr [r9 + 4*r10 - 0x118]
     4a2:      	movhpd	xmm11, qword ptr [r9 + 4*r10 - 0x18] # xmm11 = xmm11[0],mem[0]
     4a9:      	mulpd	xmm12, xmm5
     4ae:      	movsd	xmm0, qword ptr [r9 + 4*r10 - 0x110]
     4b8:      	movhpd	xmm0, qword ptr [r9 + 4*r10 - 0x10] # xmm0 = xmm0[0],mem[0]
     4bf:      	mulpd	xmm9, xmm13
     4c4:      	movsd	xmm5, qword ptr [r9 + 4*r10 - 0x188]
     4ce:      	movhpd	xmm5, qword ptr [r9 + 4*r10 - 0x88] # xmm5 = xmm5[0],mem[0]
     4d8:      	mulpd	xmm15, xmm2
     4dd:      	movsd	xmm13, qword ptr [r9 + 4*r10 - 0x180]
     4e7:      	movhpd	xmm13, qword ptr [r9 + 4*r10 - 0x80] # xmm13 = xmm13[0],mem[0]
     4ee:      	mulpd	xmm11, xmm14
     4f3:      	movsd	xmm14, qword ptr [r9 + 4*r10 - 0x108]
     4fd:      	movhpd	xmm14, qword ptr [r9 + 4*r10 - 0x8] # xmm14 = xmm14[0],mem[0]
     504:      	mulpd	xmm0, xmm8
     509:      	movsd	xmm2, qword ptr [r9 + 4*r10 - 0x100]
     513:      	movhpd	xmm2, qword ptr [r9 + 4*r10] # xmm2 = xmm2[0],mem[0]
     519:      	mulpd	xmm14, xmm5
     51e:      	mulpd	xmm2, xmm13
     523:      	xorpd	xmm5, xmm5
     527:      	addpd	xmm6, xmm5
     52b:      	addpd	xmm6, xmmword ptr [rsp + 0x20]
     531:      	addpd	xmm1, xmm5
     535:      	addpd	xmm1, xmmword ptr [rsp + 0x10]
     53b:      	addpd	xmm3, xmm5
     53f:      	addpd	xmm3, xmmword ptr [rsp]
     544:      	addpd	xmm4, xmm5
     548:      	addpd	xmm4, xmm10
     54d:      	addpd	xmm7, xmm5
     551:      	addpd	xmm7, xmm12
     556:      	addpd	xmm9, xmm5
     55b:      	addpd	xmm9, xmm15
     560:      	addpd	xmm11, xmm5
     565:      	addpd	xmm11, xmm0
     56a:      	addpd	xmm14, xmm5
     56f:      	addpd	xmm14, xmm2
     574:      	movapd	xmm0, xmm6
     578:      	unpcklpd	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     57c:      	movhlps	xmm1, xmm6              # xmm1 = xmm6[1],xmm1[1]
     57f:      	movapd	xmm2, xmm3
     583:      	unpcklpd	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0]
     587:      	movhlps	xmm4, xmm3              # xmm4 = xmm3[1],xmm4[1]
     58a:      	movapd	xmm3, xmm7
     58e:      	unpcklpd	xmm3, xmm9              # xmm3 = xmm3[0],xmm9[0]
     593:      	movhlps	xmm9, xmm7              # xmm9 = xmm7[1],xmm9[1]
     597:      	movapd	xmm5, xmm11
     59c:      	unpcklpd	xmm5, xmm14             # xmm5 = xmm5[0],xmm14[0]
     5a1:      	movhlps	xmm14, xmm11            # xmm14 = xmm11[1],xmm14[1]
     5a5:      	movups	xmmword ptr [rdx + r10 + 0x70], xmm14
     5ab:      	movups	xmmword ptr [rdx + r10 + 0x60], xmm9
     5b1:      	movups	xmmword ptr [rdx + r10 + 0x50], xmm4
     5b7:      	movups	xmmword ptr [rdx + r10 + 0x40], xmm1
     5bd:      	movupd	xmmword ptr [rdx + r10 + 0x30], xmm5
     5c4:      	movupd	xmmword ptr [rdx + r10 + 0x20], xmm3
     5cb:      	movupd	xmmword ptr [rdx + r10 + 0x10], xmm2
     5d2:      	movupd	xmmword ptr [rdx + r10], xmm0
     5d8:      	sub	r10, -0x80
     5dc:      	add	r11, -0x2
     5e0:      	jne	0x260 <mag_dot_vec2d8_independent+0x260>
     5e6:      	cmp	r8, rax
     5e9:      	je	0x1f0 <mag_dot_vec2d8_independent+0x1f0>
     5ef:      	jmp	0x90 <mag_dot_vec2d8_independent+0x90>
0000000000000000 <mag_dot_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <mag_dot_vec2d_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x2c <mag_dot_vec2d_dependent+0x2c>
       b:      	movsd	xmm1, qword ptr [rip]   # 0x13 <mag_dot_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xc6 <mag_dot_vec2d_dependent+0xc6>
      1f:      	jmp	0xf3 <mag_dot_vec2d_dependent+0xf3>
      24:      	xorps	xmm0, xmm0
      27:      	movsd	qword ptr [rdx], xmm0
      2b:      	ret
      2c:      	mov	r9, r8
      2f:      	and	r9, -0x2
      33:      	lea	r10, [rcx + 0x38]
      37:      	movsd	xmm0, qword ptr [rip]   # 0x3f <mag_dot_vec2d_dependent+0x3f>
		000000000000003b:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      3f:      	xor	eax, eax
      41:      	movsd	xmm1, qword ptr [rip]   # 0x49 <mag_dot_vec2d_dependent+0x49>
		0000000000000045:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      49:      	xorpd	xmm2, xmm2
      4d:      	nop	dword ptr [rax]
      50:      	mulsd	xmm0, xmm1
      54:      	addsd	xmm0, qword ptr [r10 - 0x28]
      5a:      	movhpd	xmm0, qword ptr [r10 - 0x20] # xmm0 = xmm0[0],mem[0]
      60:      	movupd	xmm3, xmmword ptr [r10 - 0x38]
      66:      	mulpd	xmm3, xmm0
      6a:      	movapd	xmm0, xmm3
      6e:      	addsd	xmm0, xmm2
      72:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      76:      	addsd	xmm3, xmm0
      7a:      	mulsd	xmm3, xmm1
      7e:      	addsd	xmm3, qword ptr [r10 - 0x8]
      84:      	movupd	xmm0, xmmword ptr [r10 - 0x18]
      8a:      	movhpd	xmm3, qword ptr [r10]   # xmm3 = xmm3[0],mem[0]
      8f:      	mulpd	xmm3, xmm0
      93:      	movapd	xmm4, xmm3
      97:      	addsd	xmm4, xmm2
      9b:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      9f:      	movapd	xmm0, xmm3
      a3:      	addsd	xmm0, xmm4
      a7:      	add	rax, 0x2
      ab:      	add	r10, 0x40
      af:      	cmp	r9, rax
      b2:      	jne	0x50 <mag_dot_vec2d_dependent+0x50>
      b4:      	movsd	xmm1, qword ptr [rip]   # 0xbc <mag_dot_vec2d_dependent+0xbc>
		00000000000000b8:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      bc:      	mulsd	xmm1, xmm0
      c0:      	test	r8b, 0x1
      c4:      	je	0xf3 <mag_dot_vec2d_dependent+0xf3>
      c6:      	shl	rax, 0x5
      ca:      	addsd	xmm1, qword ptr [rcx + rax + 0x10]
      d0:      	movupd	xmm0, xmmword ptr [rcx + rax]
      d5:      	movhpd	xmm1, qword ptr [rcx + rax + 0x18] # xmm1 = xmm1[0],mem[0]
      db:      	mulpd	xmm1, xmm0
      df:      	xorpd	xmm0, xmm0
      e3:      	addsd	xmm0, xmm1
      e7:      	unpckhpd	xmm1, xmm1              # xmm1 = xmm1[1,1]
      eb:      	addsd	xmm1, xmm0
      ef:      	movapd	xmm0, xmm1
      f3:      	movsd	qword ptr [rdx], xmm0
      f7:      	ret
0000000000000000 <mag_dot_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x15b <mag_dot_vec2d_independent+0x15b>
       9:      	cmp	r8, 0x4
       d:      	jb	0x33 <mag_dot_vec2d_independent+0x33>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	mov	r9, r8
      16:      	shl	r9, 0x5
      1a:      	add	r9, rcx
      1d:      	cmp	rdx, r9
      20:      	setb	r9b
      24:      	cmp	rcx, rax
      27:      	setb	al
      2a:      	test	r9b, al
      2d:      	je	0xe5 <mag_dot_vec2d_independent+0xe5>
      33:      	xor	eax, eax
      35:      	mov	r9, rax
      38:      	or	r9, 0x1
      3c:      	test	r8b, 0x1
      40:      	je	0x72 <mag_dot_vec2d_independent+0x72>
      42:      	mov	r10, rax
      45:      	shl	r10, 0x5
      49:      	movupd	xmm0, xmmword ptr [rcx + r10]
      4f:      	movupd	xmm1, xmmword ptr [rcx + r10 + 0x10]
      56:      	mulpd	xmm1, xmm0
      5a:      	xorpd	xmm0, xmm0
      5e:      	addsd	xmm0, xmm1
      62:      	unpckhpd	xmm1, xmm1              # xmm1 = xmm1[1,1]
      66:      	addsd	xmm1, xmm0
      6a:      	movsd	qword ptr [rdx + 8*rax], xmm1
      6f:      	mov	rax, r9
      72:      	cmp	r8, r9
      75:      	je	0x15b <mag_dot_vec2d_independent+0x15b>
      7b:      	mov	r9, rax
      7e:      	shl	r9, 0x5
      82:      	add	rcx, r9
      85:      	add	rcx, 0x30
      89:      	xorpd	xmm0, xmm0
      8d:      	nop	dword ptr [rax]
      90:      	movupd	xmm1, xmmword ptr [rcx - 0x30]
      95:      	movupd	xmm2, xmmword ptr [rcx - 0x20]
      9a:      	mulpd	xmm2, xmm1
      9e:      	movapd	xmm1, xmm2
      a2:      	addsd	xmm1, xmm0
      a6:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
      aa:      	addsd	xmm2, xmm1
      ae:      	movsd	qword ptr [rdx + 8*rax], xmm2
      b3:      	movupd	xmm1, xmmword ptr [rcx - 0x10]
      b8:      	movupd	xmm2, xmmword ptr [rcx]
      bc:      	mulpd	xmm2, xmm1
      c0:      	movapd	xmm1, xmm2
      c4:      	addsd	xmm1, xmm0
      c8:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
      cc:      	addsd	xmm2, xmm1
      d0:      	movsd	qword ptr [rdx + 8*rax + 0x8], xmm2
      d6:      	add	rax, 0x2
      da:      	add	rcx, 0x40
      de:      	cmp	r8, rax
      e1:      	jne	0x90 <mag_dot_vec2d_independent+0x90>
      e3:      	jmp	0x15b <mag_dot_vec2d_independent+0x15b>
      e5:      	mov	rax, r8
      e8:      	and	rax, -0x2
      ec:      	lea	r9, [rcx + 0x38]
      f0:      	xor	r10d, r10d
      f3:      	xorpd	xmm0, xmm0
      f7:      	nop	word ptr [rax + rax]
     100:      	movsd	xmm1, qword ptr [r9 - 0x38]
     106:      	movsd	xmm2, qword ptr [r9 - 0x30]
     10c:      	movsd	xmm3, qword ptr [r9 - 0x28]
     112:      	movsd	xmm4, qword ptr [r9 - 0x20]
     118:      	movhpd	xmm1, qword ptr [r9 - 0x18] # xmm1 = xmm1[0],mem[0]
     11e:      	movhpd	xmm2, qword ptr [r9 - 0x10] # xmm2 = xmm2[0],mem[0]
     124:      	movhpd	xmm3, qword ptr [r9 - 0x8] # xmm3 = xmm3[0],mem[0]
     12a:      	mulpd	xmm3, xmm1
     12e:      	addpd	xmm3, xmm0
     132:      	movhpd	xmm4, qword ptr [r9]    # xmm4 = xmm4[0],mem[0]
     137:      	mulpd	xmm4, xmm2
     13b:      	addpd	xmm4, xmm3
     13f:      	movupd	xmmword ptr [rdx + 8*r10], xmm4
     145:      	add	r10, 0x2
     149:      	add	r9, 0x40
     14d:      	cmp	rax, r10
     150:      	jne	0x100 <mag_dot_vec2d_independent+0x100>
     152:      	cmp	r8, rax
     155:      	jne	0x35 <mag_dot_vec2d_independent+0x35>
     15b:      	ret
0000000000000000 <mag_dot_vec2f4_independent>:
       0:      	sub	rsp, 0x28
       4:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       9:      	movaps	xmmword ptr [rsp], xmm6
       d:      	test	r8, r8
      10:      	je	0x92 <mag_dot_vec2f4_independent+0x92>
      16:      	cmp	r8, 0x1
      1a:      	je	0x42 <mag_dot_vec2f4_independent+0x42>
      1c:      	mov	rax, r8
      1f:      	shl	rax, 0x4
      23:      	add	rax, rdx
      26:      	mov	r9, r8
      29:      	shl	r9, 0x6
      2d:      	add	r9, rcx
      30:      	cmp	rdx, r9
      33:      	setb	r9b
      37:      	cmp	rcx, rax
      3a:      	setb	al
      3d:      	test	r9b, al
      40:      	je	0xa0 <mag_dot_vec2f4_independent+0xa0>
      42:      	xor	eax, eax
      44:      	sub	r8, rax
      47:      	shl	rax, 0x4
      4b:      	xorps	xmm0, xmm0
      4e:      	nop
      50:      	movups	xmm1, xmmword ptr [rcx + 4*rax]
      54:      	movups	xmm2, xmmword ptr [rcx + 4*rax + 0x10]
      59:      	movups	xmm3, xmmword ptr [rcx + 4*rax + 0x20]
      5e:      	movups	xmm4, xmmword ptr [rcx + 4*rax + 0x30]
      63:      	movaps	xmm5, xmm3
      66:      	shufps	xmm5, xmm4, 0x88        # xmm5 = xmm5[0,2],xmm4[0,2]
      6a:      	shufps	xmm3, xmm4, 0xdd        # xmm3 = xmm3[1,3],xmm4[1,3]
      6e:      	movaps	xmm4, xmm1
      71:      	shufps	xmm4, xmm2, 0x88        # xmm4 = xmm4[0,2],xmm2[0,2]
      75:      	mulps	xmm4, xmm5
      78:      	addps	xmm4, xmm0
      7b:      	shufps	xmm1, xmm2, 0xdd        # xmm1 = xmm1[1,3],xmm2[1,3]
      7f:      	mulps	xmm1, xmm3
      82:      	addps	xmm1, xmm4
      85:      	movups	xmmword ptr [rdx + rax], xmm1
      89:      	add	rax, 0x10
      8d:      	dec	r8
      90:      	jne	0x50 <mag_dot_vec2f4_independent+0x50>
      92:      	movaps	xmm6, xmmword ptr [rsp]
      96:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      9b:      	add	rsp, 0x28
      9f:      	ret
      a0:      	mov	rax, r8
      a3:      	and	rax, -0x2
      a7:      	xor	r9d, r9d
      aa:      	xorps	xmm0, xmm0
      ad:      	mov	r10, rax
      b0:      	movsd	xmm1, qword ptr [rcx + 4*r9 + 0x48]
      b7:      	movsd	xmm2, qword ptr [rcx + 4*r9 + 0x8]
      be:      	movlhps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0]
      c1:      	movsd	xmm1, qword ptr [rcx + 4*r9 + 0x40]
      c8:      	movsd	xmm3, qword ptr [rcx + 4*r9]
      ce:      	movlhps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0]
      d1:      	movaps	xmm4, xmm3
      d4:      	shufps	xmm4, xmm2, 0x88        # xmm4 = xmm4[0,2],xmm2[0,2]
      d8:      	movsd	xmm1, qword ptr [rcx + 4*r9 + 0x68]
      df:      	movsd	xmm5, qword ptr [rcx + 4*r9 + 0x28]
      e6:      	movlhps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0]
      e9:      	movsd	xmm6, qword ptr [rcx + 4*r9 + 0x60]
      f0:      	movsd	xmm1, qword ptr [rcx + 4*r9 + 0x20]
      f7:      	movlhps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0]
      fa:      	movaps	xmm6, xmm1
      fd:      	shufps	xmm6, xmm5, 0x88        # xmm6 = xmm6[0,2],xmm5[0,2]
     101:      	mulps	xmm6, xmm4
     104:      	addps	xmm6, xmm0
     107:      	shufps	xmm3, xmm2, 0xdd        # xmm3 = xmm3[1,3],xmm2[1,3]
     10b:      	shufps	xmm1, xmm5, 0xdd        # xmm1 = xmm1[1,3],xmm5[1,3]
     10f:      	mulps	xmm1, xmm3
     112:      	addps	xmm1, xmm6
     115:      	movsd	xmm2, qword ptr [rcx + 4*r9 + 0x58]
     11c:      	movsd	xmm3, qword ptr [rcx + 4*r9 + 0x18]
     123:      	movlhps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0]
     126:      	movsd	xmm2, qword ptr [rcx + 4*r9 + 0x50]
     12d:      	movsd	xmm4, qword ptr [rcx + 4*r9 + 0x10]
     134:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     137:      	movaps	xmm2, xmm4
     13a:      	shufps	xmm2, xmm3, 0x88        # xmm2 = xmm2[0,2],xmm3[0,2]
     13e:      	movsd	xmm5, qword ptr [rcx + 4*r9 + 0x78]
     145:      	movsd	xmm6, qword ptr [rcx + 4*r9 + 0x38]
     14c:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     14f:      	movsd	xmm5, qword ptr [rcx + 4*r9 + 0x70]
     156:      	movsd	xmm7, qword ptr [rcx + 4*r9 + 0x30]
     15d:      	movlhps	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0]
     160:      	movaps	xmm5, xmm7
     163:      	shufps	xmm5, xmm6, 0x88        # xmm5 = xmm5[0,2],xmm6[0,2]
     167:      	mulps	xmm5, xmm2
     16a:      	addps	xmm5, xmm0
     16d:      	shufps	xmm4, xmm3, 0xdd        # xmm4 = xmm4[1,3],xmm3[1,3]
     171:      	shufps	xmm7, xmm6, 0xdd        # xmm7 = xmm7[1,3],xmm6[1,3]
     175:      	mulps	xmm7, xmm4
     178:      	addps	xmm7, xmm5
     17b:      	movaps	xmm2, xmm1
     17e:      	shufps	xmm2, xmm7, 0x88        # xmm2 = xmm2[0,2],xmm7[0,2]
     182:      	shufps	xmm1, xmm7, 0xdd        # xmm1 = xmm1[1,3],xmm7[1,3]
     186:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm1
     18c:      	movups	xmmword ptr [rdx + r9], xmm2
     191:      	add	r9, 0x20
     195:      	add	r10, -0x2
     199:      	jne	0xb0 <mag_dot_vec2f4_independent+0xb0>
     19f:      	cmp	r8, rax
     1a2:      	je	0x92 <mag_dot_vec2f4_independent+0x92>
     1a8:      	jmp	0x44 <mag_dot_vec2f4_independent+0x44>
0000000000000000 <mag_dot_vec2f8_independent>:
       0:      	sub	rsp, 0x88
       7:      	movaps	xmmword ptr [rsp + 0x70], xmm13
       d:      	movaps	xmmword ptr [rsp + 0x60], xmm12
      13:      	movaps	xmmword ptr [rsp + 0x50], xmm11
      19:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      1f:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      25:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      2b:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      30:      	movaps	xmmword ptr [rsp], xmm6
      34:      	test	r8, r8
      37:      	je	0x10d <mag_dot_vec2f8_independent+0x10d>
      3d:      	cmp	r8, 0x1
      41:      	je	0x6d <mag_dot_vec2f8_independent+0x6d>
      43:      	mov	rax, r8
      46:      	shl	rax, 0x5
      4a:      	add	rax, rdx
      4d:      	mov	r9, r8
      50:      	shl	r9, 0x7
      54:      	add	r9, rcx
      57:      	cmp	rdx, r9
      5a:      	setb	r9b
      5e:      	cmp	rcx, rax
      61:      	setb	al
      64:      	test	r9b, al
      67:      	je	0x142 <mag_dot_vec2f8_independent+0x142>
      6d:      	xor	eax, eax
      6f:      	mov	r9, rax
      72:      	shl	r9, 0x7
      76:      	add	rcx, r9
      79:      	sub	r8, rax
      7c:      	shl	rax, 0x5
      80:      	add	rdx, rax
      83:      	mov	eax, 0x10
      88:      	xorps	xmm0, xmm0
      8b:      	nop	dword ptr [rax + rax]
      90:      	movups	xmm1, xmmword ptr [rcx + 4*rax + 0x10]
      95:      	movups	xmm2, xmmword ptr [rcx + 4*rax]
      99:      	movaps	xmm3, xmm2
      9c:      	shufps	xmm3, xmm1, 0x88        # xmm3 = xmm3[0,2],xmm1[0,2]
      a0:      	shufps	xmm2, xmm1, 0xdd        # xmm2 = xmm2[1,3],xmm1[1,3]
      a4:      	movups	xmm1, xmmword ptr [rcx + 4*rax - 0x40]
      a9:      	movups	xmm4, xmmword ptr [rcx + 4*rax - 0x30]
      ae:      	movups	xmm5, xmmword ptr [rcx + 4*rax - 0x20]
      b3:      	movups	xmm6, xmmword ptr [rcx + 4*rax - 0x10]
      b8:      	movaps	xmm7, xmm1
      bb:      	shufps	xmm7, xmm4, 0x88        # xmm7 = xmm7[0,2],xmm4[0,2]
      bf:      	mulps	xmm7, xmm3
      c2:      	shufps	xmm1, xmm4, 0xdd        # xmm1 = xmm1[1,3],xmm4[1,3]
      c6:      	mulps	xmm1, xmm2
      c9:      	addps	xmm7, xmm0
      cc:      	addps	xmm7, xmm1
      cf:      	movups	xmm1, xmmword ptr [rcx + 4*rax + 0x30]
      d4:      	movups	xmm2, xmmword ptr [rcx + 4*rax + 0x20]
      d9:      	movaps	xmm3, xmm2
      dc:      	shufps	xmm3, xmm1, 0x88        # xmm3 = xmm3[0,2],xmm1[0,2]
      e0:      	shufps	xmm2, xmm1, 0xdd        # xmm2 = xmm2[1,3],xmm1[1,3]
      e4:      	movaps	xmm1, xmm5
      e7:      	shufps	xmm1, xmm6, 0x88        # xmm1 = xmm1[0,2],xmm6[0,2]
      eb:      	mulps	xmm1, xmm3
      ee:      	shufps	xmm5, xmm6, 0xdd        # xmm5 = xmm5[1,3],xmm6[1,3]
      f2:      	mulps	xmm5, xmm2
      f5:      	addps	xmm1, xmm0
      f8:      	addps	xmm1, xmm5
      fb:      	movups	xmmword ptr [rdx + rax - 0x10], xmm7
     100:      	movups	xmmword ptr [rdx + rax], xmm1
     104:      	add	rax, 0x20
     108:      	dec	r8
     10b:      	jne	0x90 <mag_dot_vec2f8_independent+0x90>
     10d:      	movaps	xmm6, xmmword ptr [rsp]
     111:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     116:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     11c:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     122:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     128:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     12e:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     134:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     13a:      	add	rsp, 0x88
     141:      	ret
     142:      	mov	rax, r8
     145:      	and	rax, -0x2
     149:      	xor	r9d, r9d
     14c:      	xorps	xmm0, xmm0
     14f:      	mov	r10, rax
     152:      	nop	word ptr cs:[rax + rax]
     160:      	movsd	xmm1, qword ptr [rcx + 4*r9 + 0x98]
     16a:      	movsd	xmm4, qword ptr [rcx + 4*r9 + 0x18]
     171:      	movlhps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0]
     174:      	movsd	xmm1, qword ptr [rcx + 4*r9 + 0x90]
     17e:      	movsd	xmm3, qword ptr [rcx + 4*r9 + 0x10]
     185:      	movlhps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0]
     188:      	movsd	xmm1, qword ptr [rcx + 4*r9 + 0x88]
     192:      	movsd	xmm6, qword ptr [rcx + 4*r9 + 0x8]
     199:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
     19c:      	movsd	xmm1, qword ptr [rcx + 4*r9 + 0x80]
     1a6:      	movsd	xmm5, qword ptr [rcx + 4*r9]
     1ac:      	movlhps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0]
     1af:      	movaps	xmm7, xmm5
     1b2:      	shufps	xmm7, xmm6, 0x88        # xmm7 = xmm7[0,2],xmm6[0,2]
     1b6:      	movaps	xmm8, xmm3
     1ba:      	shufps	xmm8, xmm4, 0x88        # xmm8 = xmm8[0,2],xmm4[0,2]
     1bf:      	movsd	xmm1, qword ptr [rcx + 4*r9 + 0xd8]
     1c9:      	movsd	xmm9, qword ptr [rcx + 4*r9 + 0x58]
     1d0:      	movlhps	xmm9, xmm1              # xmm9 = xmm9[0],xmm1[0]
     1d4:      	movsd	xmm2, qword ptr [rcx + 4*r9 + 0xd0]
     1de:      	movsd	xmm1, qword ptr [rcx + 4*r9 + 0x50]
     1e5:      	movlhps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0]
     1e8:      	movsd	xmm2, qword ptr [rcx + 4*r9 + 0xc8]
     1f2:      	movsd	xmm10, qword ptr [rcx + 4*r9 + 0x48]
     1f9:      	movlhps	xmm10, xmm2             # xmm10 = xmm10[0],xmm2[0]
     1fd:      	movsd	xmm11, qword ptr [rcx + 4*r9 + 0xc0]
     207:      	movsd	xmm2, qword ptr [rcx + 4*r9 + 0x40]
     20e:      	movlhps	xmm2, xmm11             # xmm2 = xmm2[0],xmm11[0]
     212:      	movaps	xmm11, xmm2
     216:      	shufps	xmm11, xmm10, 0x88      # xmm11 = xmm11[0,2],xmm10[0,2]
     21b:      	mulps	xmm11, xmm7
     21f:      	movaps	xmm7, xmm1
     222:      	shufps	xmm7, xmm9, 0x88        # xmm7 = xmm7[0,2],xmm9[0,2]
     227:      	mulps	xmm7, xmm8
     22b:      	addps	xmm11, xmm0
     22f:      	addps	xmm7, xmm0
     232:      	shufps	xmm3, xmm4, 0xdd        # xmm3 = xmm3[1,3],xmm4[1,3]
     236:      	shufps	xmm5, xmm6, 0xdd        # xmm5 = xmm5[1,3],xmm6[1,3]
     23a:      	shufps	xmm1, xmm9, 0xdd        # xmm1 = xmm1[1,3],xmm9[1,3]
     23f:      	mulps	xmm1, xmm3
     242:      	addps	xmm1, xmm7
     245:      	shufps	xmm2, xmm10, 0xdd       # xmm2 = xmm2[1,3],xmm10[1,3]
     24a:      	mulps	xmm2, xmm5
     24d:      	addps	xmm2, xmm11
     251:      	movsd	xmm3, qword ptr [rcx + 4*r9 + 0xb8]
     25b:      	movsd	xmm4, qword ptr [rcx + 4*r9 + 0x38]
     262:      	movlhps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0]
     265:      	movsd	xmm5, qword ptr [rcx + 4*r9 + 0xb0]
     26f:      	movsd	xmm3, qword ptr [rcx + 4*r9 + 0x30]
     276:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     279:      	movsd	xmm5, qword ptr [rcx + 4*r9 + 0xa8]
     283:      	movsd	xmm7, qword ptr [rcx + 4*r9 + 0x28]
     28a:      	movlhps	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0]
     28d:      	movsd	xmm6, qword ptr [rcx + 4*r9 + 0xa0]
     297:      	movsd	xmm5, qword ptr [rcx + 4*r9 + 0x20]
     29e:      	movlhps	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0]
     2a1:      	movaps	xmm9, xmm5
     2a5:      	shufps	xmm9, xmm7, 0x88        # xmm9 = xmm9[0,2],xmm7[0,2]
     2aa:      	movaps	xmm10, xmm3
     2ae:      	shufps	xmm10, xmm4, 0x88       # xmm10 = xmm10[0,2],xmm4[0,2]
     2b3:      	movsd	xmm6, qword ptr [rcx + 4*r9 + 0xf8]
     2bd:      	movsd	xmm11, qword ptr [rcx + 4*r9 + 0x78]
     2c4:      	movlhps	xmm11, xmm6             # xmm11 = xmm11[0],xmm6[0]
     2c8:      	movsd	xmm8, qword ptr [rcx + 4*r9 + 0xf0]
     2d2:      	movsd	xmm6, qword ptr [rcx + 4*r9 + 0x70]
     2d9:      	movlhps	xmm6, xmm8              # xmm6 = xmm6[0],xmm8[0]
     2dd:      	movsd	xmm8, qword ptr [rcx + 4*r9 + 0xe8]
     2e7:      	movsd	xmm12, qword ptr [rcx + 4*r9 + 0x68]
     2ee:      	movlhps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0]
     2f2:      	movsd	xmm13, qword ptr [rcx + 4*r9 + 0xe0]
     2fc:      	movsd	xmm8, qword ptr [rcx + 4*r9 + 0x60]
     303:      	movlhps	xmm8, xmm13             # xmm8 = xmm8[0],xmm13[0]
     307:      	movaps	xmm13, xmm8
     30b:      	shufps	xmm13, xmm12, 0x88      # xmm13 = xmm13[0,2],xmm12[0,2]
     310:      	mulps	xmm13, xmm9
     314:      	movaps	xmm9, xmm6
     318:      	shufps	xmm9, xmm11, 0x88       # xmm9 = xmm9[0,2],xmm11[0,2]
     31d:      	mulps	xmm9, xmm10
     321:      	addps	xmm13, xmm0
     325:      	addps	xmm9, xmm0
     329:      	shufps	xmm3, xmm4, 0xdd        # xmm3 = xmm3[1,3],xmm4[1,3]
     32d:      	shufps	xmm5, xmm7, 0xdd        # xmm5 = xmm5[1,3],xmm7[1,3]
     331:      	shufps	xmm6, xmm11, 0xdd       # xmm6 = xmm6[1,3],xmm11[1,3]
     336:      	mulps	xmm6, xmm3
     339:      	addps	xmm6, xmm9
     33d:      	shufps	xmm8, xmm12, 0xdd       # xmm8 = xmm8[1,3],xmm12[1,3]
     342:      	mulps	xmm8, xmm5
     346:      	addps	xmm8, xmm13
     34a:      	movaps	xmm3, xmm2
     34d:      	shufps	xmm3, xmm1, 0x88        # xmm3 = xmm3[0,2],xmm1[0,2]
     351:      	movaps	xmm4, xmm8
     355:      	shufps	xmm4, xmm6, 0x88        # xmm4 = xmm4[0,2],xmm6[0,2]
     359:      	shufps	xmm2, xmm1, 0xdd        # xmm2 = xmm2[1,3],xmm1[1,3]
     35d:      	shufps	xmm8, xmm6, 0xdd        # xmm8 = xmm8[1,3],xmm6[1,3]
     362:      	movups	xmmword ptr [rdx + r9 + 0x30], xmm8
     368:      	movups	xmmword ptr [rdx + r9 + 0x20], xmm2
     36e:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm4
     374:      	movups	xmmword ptr [rdx + r9], xmm3
     379:      	add	r9, 0x40
     37d:      	add	r10, -0x2
     381:      	jne	0x160 <mag_dot_vec2f8_independent+0x160>
     387:      	cmp	r8, rax
     38a:      	je	0x10d <mag_dot_vec2f8_independent+0x10d>
     390:      	jmp	0x6f <mag_dot_vec2f8_independent+0x6f>
0000000000000000 <mag_dot_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x4d <mag_dot_vec2f_dependent+0x4d>
       5:      	add	rcx, 0xc
       9:      	movss	xmm0, dword ptr [rip]   # 0x11 <mag_dot_vec2f_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	movss	xmm1, dword ptr [rip]   # 0x19 <mag_dot_vec2f_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e000000
      19:      	xorps	xmm2, xmm2
      1c:      	nop	dword ptr [rax]
      20:      	movss	xmm3, dword ptr [rcx]
      24:      	mulss	xmm0, xmm1
      28:      	addss	xmm0, dword ptr [rcx - 0x4]
      2d:      	mulss	xmm0, dword ptr [rcx - 0xc]
      32:      	mulss	xmm3, dword ptr [rcx - 0x8]
      37:      	addss	xmm0, xmm2
      3b:      	addss	xmm0, xmm3
      3f:      	add	rcx, 0x10
      43:      	dec	r8
      46:      	jne	0x20 <mag_dot_vec2f_dependent+0x20>
      48:      	movss	dword ptr [rdx], xmm0
      4c:      	ret
      4d:      	xorps	xmm0, xmm0
      50:      	movss	dword ptr [rdx], xmm0
      54:      	ret
0000000000000000 <mag_dot_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x6c <mag_dot_vec2f_independent+0x6c>
       5:      	cmp	r8, 0x4
       9:      	jb	0x2b <mag_dot_vec2f_independent+0x2b>
       b:      	lea	rax, [rdx + 4*r8]
       f:      	mov	r9, r8
      12:      	shl	r9, 0x4
      16:      	add	r9, rcx
      19:      	cmp	rdx, r9
      1c:      	setb	r9b
      20:      	cmp	rcx, rax
      23:      	setb	al
      26:      	test	r9b, al
      29:      	je	0x6d <mag_dot_vec2f_independent+0x6d>
      2b:      	xor	eax, eax
      2d:      	mov	r9, rax
      30:      	shl	r9, 0x4
      34:      	add	rcx, r9
      37:      	add	rcx, 0x8
      3b:      	xorps	xmm0, xmm0
      3e:      	nop
      40:      	movss	xmm1, dword ptr [rcx - 0x8]
      45:      	movss	xmm2, dword ptr [rcx - 0x4]
      4a:      	mulss	xmm1, dword ptr [rcx]
      4e:      	addss	xmm1, xmm0
      52:      	mulss	xmm2, dword ptr [rcx + 0x4]
      57:      	addss	xmm2, xmm1
      5b:      	movss	dword ptr [rdx + 4*rax], xmm2
      60:      	inc	rax
      63:      	add	rcx, 0x10
      67:      	cmp	r8, rax
      6a:      	jne	0x40 <mag_dot_vec2f_independent+0x40>
      6c:      	ret
      6d:      	mov	rax, r8
      70:      	and	rax, -0x2
      74:      	xor	r9d, r9d
      77:      	xorps	xmm0, xmm0
      7a:      	mov	r10, rcx
      7d:      	nop	dword ptr [rax]
      80:      	movdqu	xmm1, xmmword ptr [r10]
      85:      	movdqu	xmm2, xmmword ptr [r10 + 0x10]
      8b:      	movdqa	xmm3, xmm1
      8f:      	punpcklqdq	xmm3, xmm2      # xmm3 = xmm3[0],xmm2[0]
      93:      	movdqa	xmm4, xmm1
      97:      	punpckhqdq	xmm4, xmm2      # xmm4 = xmm4[1],xmm2[1]
      9b:      	movdqa	xmm5, xmm1
      9f:      	punpckhdq	xmm5, xmm2      # xmm5 = xmm5[2],xmm2[2],xmm5[3],xmm2[3]
      a3:      	pshufd	xmm4, xmm4, 0xed        # xmm4 = xmm4[1,3,2,3]
      a8:      	punpckldq	xmm1, xmm2      # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
      ac:      	mulps	xmm1, xmm5
      af:      	addps	xmm1, xmm0
      b2:      	pshufd	xmm2, xmm3, 0xed        # xmm2 = xmm3[1,3,2,3]
      b7:      	mulps	xmm2, xmm4
      ba:      	addps	xmm2, xmm1
      bd:      	movlps	qword ptr [rdx + 4*r9], xmm2
      c2:      	add	r9, 0x2
      c6:      	add	r10, 0x20
      ca:      	cmp	rax, r9
      cd:      	jne	0x80 <mag_dot_vec2f_independent+0x80>
      cf:      	cmp	r8, rax
      d2:      	je	0x6c <mag_dot_vec2f_independent+0x6c>
      d4:      	jmp	0x2d <mag_dot_vec2f_independent+0x2d>
0000000000000000 <mag_exp_vec2d2_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x68
       9:      	movaps	xmmword ptr [rsp + 0x50], xmm9
       f:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      15:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      1a:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      1f:      	test	r8, r8
      22:      	je	0xa4 <mag_exp_vec2d2_independent+0xa4>
      28:      	mov	rsi, r8
      2b:      	mov	rdi, rdx
      2e:      	mov	rbx, rcx
      31:      	mov	r14d, 0x18
      37:      	nop	word ptr [rax + rax]
      40:      	movsd	xmm0, qword ptr [rbx + r14 - 0x18]
      47:      	movsd	xmm6, qword ptr [rbx + r14 - 0x10]
      4e:      	call	0x53 <mag_exp_vec2d2_independent+0x53>
		000000000000004f:  IMAGE_REL_AMD64_REL32	exp
      53:      	movaps	xmm7, xmm0
      56:      	movaps	xmm0, xmm6
      59:      	call	0x5e <mag_exp_vec2d2_independent+0x5e>
		000000000000005a:  IMAGE_REL_AMD64_REL32	exp
      5e:      	movaps	xmm6, xmm0
      61:      	movsd	xmm0, qword ptr [rbx + r14 - 0x8]
      68:      	movsd	xmm8, qword ptr [rbx + r14]
      6e:      	call	0x73 <mag_exp_vec2d2_independent+0x73>
		000000000000006f:  IMAGE_REL_AMD64_REL32	exp
      73:      	movaps	xmm9, xmm0
      77:      	movaps	xmm0, xmm8
      7b:      	call	0x80 <mag_exp_vec2d2_independent+0x80>
		000000000000007c:  IMAGE_REL_AMD64_REL32	exp
      80:      	movsd	qword ptr [rdi + r14 - 0x18], xmm7
      87:      	movsd	qword ptr [rdi + r14 - 0x10], xmm6
      8e:      	movsd	qword ptr [rdi + r14 - 0x8], xmm9
      95:      	movsd	qword ptr [rdi + r14], xmm0
      9b:      	add	r14, 0x20
      9f:      	dec	rsi
      a2:      	jne	0x40 <mag_exp_vec2d2_independent+0x40>
      a4:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      a9:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      ae:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      b4:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
      ba:      	add	rsp, 0x68
      be:      	pop	rbx
      bf:      	pop	rdi
      c0:      	pop	rsi
      c1:      	pop	r14
      c3:      	ret
0000000000000000 <mag_exp_vec2d4_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0xa8
       c:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      15:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      1e:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      24:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      2a:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      30:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      36:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      3b:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      40:      	test	r8, r8
      43:      	je	0x12c <mag_exp_vec2d4_independent+0x12c>
      49:      	mov	rsi, r8
      4c:      	mov	rdi, rdx
      4f:      	mov	rbx, rcx
      52:      	mov	r14d, 0x38
      58:      	nop	dword ptr [rax + rax]
      60:      	movsd	xmm0, qword ptr [rbx + r14 - 0x38]
      67:      	movsd	xmm7, qword ptr [rbx + r14 - 0x30]
      6e:      	call	0x73 <mag_exp_vec2d4_independent+0x73>
		000000000000006f:  IMAGE_REL_AMD64_REL32	exp
      73:      	movaps	xmm6, xmm0
      76:      	movaps	xmm0, xmm7
      79:      	call	0x7e <mag_exp_vec2d4_independent+0x7e>
		000000000000007a:  IMAGE_REL_AMD64_REL32	exp
      7e:      	movaps	xmm7, xmm0
      81:      	movsd	xmm0, qword ptr [rbx + r14 - 0x28]
      88:      	movsd	xmm8, qword ptr [rbx + r14 - 0x20]
      8f:      	call	0x94 <mag_exp_vec2d4_independent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	exp
      94:      	movaps	xmm9, xmm0
      98:      	movaps	xmm0, xmm8
      9c:      	call	0xa1 <mag_exp_vec2d4_independent+0xa1>
		000000000000009d:  IMAGE_REL_AMD64_REL32	exp
      a1:      	movaps	xmm8, xmm0
      a5:      	movsd	xmm0, qword ptr [rbx + r14 - 0x18]
      ac:      	movsd	xmm10, qword ptr [rbx + r14 - 0x10]
      b3:      	call	0xb8 <mag_exp_vec2d4_independent+0xb8>
		00000000000000b4:  IMAGE_REL_AMD64_REL32	exp
      b8:      	movaps	xmm11, xmm0
      bc:      	movaps	xmm0, xmm10
      c0:      	call	0xc5 <mag_exp_vec2d4_independent+0xc5>
		00000000000000c1:  IMAGE_REL_AMD64_REL32	exp
      c5:      	movaps	xmm10, xmm0
      c9:      	movsd	xmm0, qword ptr [rbx + r14 - 0x8]
      d0:      	movsd	xmm12, qword ptr [rbx + r14]
      d6:      	call	0xdb <mag_exp_vec2d4_independent+0xdb>
		00000000000000d7:  IMAGE_REL_AMD64_REL32	exp
      db:      	movaps	xmm13, xmm0
      df:      	movaps	xmm0, xmm12
      e3:      	call	0xe8 <mag_exp_vec2d4_independent+0xe8>
		00000000000000e4:  IMAGE_REL_AMD64_REL32	exp
      e8:      	movsd	qword ptr [rdi + r14 - 0x38], xmm6
      ef:      	movsd	qword ptr [rdi + r14 - 0x30], xmm7
      f6:      	movsd	qword ptr [rdi + r14 - 0x28], xmm9
      fd:      	movsd	qword ptr [rdi + r14 - 0x20], xmm8
     104:      	movsd	qword ptr [rdi + r14 - 0x18], xmm11
     10b:      	movsd	qword ptr [rdi + r14 - 0x10], xmm10
     112:      	movsd	qword ptr [rdi + r14 - 0x8], xmm13
     119:      	movsd	qword ptr [rdi + r14], xmm0
     11f:      	add	r14, 0x40
     123:      	dec	rsi
     126:      	jne	0x60 <mag_exp_vec2d4_independent+0x60>
     12c:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     131:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     136:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     13c:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     142:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     148:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     14e:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     157:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     160:      	add	rsp, 0xa8
     167:      	pop	rbx
     168:      	pop	rdi
     169:      	pop	rsi
     16a:      	pop	r14
     16c:      	ret
0000000000000000 <mag_exp_vec2d8_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0xf8
       c:      	movaps	xmmword ptr [rsp + 0xe0], xmm15
      15:      	movaps	xmmword ptr [rsp + 0xd0], xmm14
      1e:      	movaps	xmmword ptr [rsp + 0xc0], xmm13
      27:      	movaps	xmmword ptr [rsp + 0xb0], xmm12
      30:      	movaps	xmmword ptr [rsp + 0xa0], xmm11
      39:      	movaps	xmmword ptr [rsp + 0x90], xmm10
      42:      	movaps	xmmword ptr [rsp + 0x80], xmm9
      4b:      	movaps	xmmword ptr [rsp + 0x70], xmm8
      51:      	movaps	xmmword ptr [rsp + 0x60], xmm7
      56:      	movaps	xmmword ptr [rsp + 0x50], xmm6
      5b:      	test	r8, r8
      5e:      	je	0x23f <mag_exp_vec2d8_independent+0x23f>
      64:      	mov	rsi, r8
      67:      	mov	rdi, rdx
      6a:      	mov	rbx, rcx
      6d:      	mov	r14d, 0x78
      73:      	nop	word ptr cs:[rax + rax]
      80:      	movsd	xmm0, qword ptr [rbx + r14 - 0x78]
      87:      	movsd	xmm6, qword ptr [rbx + r14 - 0x70]
      8e:      	call	0x93 <mag_exp_vec2d8_independent+0x93>
		000000000000008f:  IMAGE_REL_AMD64_REL32	exp
      93:      	movsd	qword ptr [rsp + 0x48], xmm0
      99:      	movaps	xmm0, xmm6
      9c:      	call	0xa1 <mag_exp_vec2d8_independent+0xa1>
		000000000000009d:  IMAGE_REL_AMD64_REL32	exp
      a1:      	movsd	qword ptr [rsp + 0x40], xmm0
      a7:      	movsd	xmm0, qword ptr [rbx + r14 - 0x68]
      ae:      	movsd	xmm6, qword ptr [rbx + r14 - 0x60]
      b5:      	call	0xba <mag_exp_vec2d8_independent+0xba>
		00000000000000b6:  IMAGE_REL_AMD64_REL32	exp
      ba:      	movsd	qword ptr [rsp + 0x38], xmm0
      c0:      	movaps	xmm0, xmm6
      c3:      	call	0xc8 <mag_exp_vec2d8_independent+0xc8>
		00000000000000c4:  IMAGE_REL_AMD64_REL32	exp
      c8:      	movsd	qword ptr [rsp + 0x30], xmm0
      ce:      	movsd	xmm0, qword ptr [rbx + r14 - 0x58]
      d5:      	movsd	xmm6, qword ptr [rbx + r14 - 0x50]
      dc:      	call	0xe1 <mag_exp_vec2d8_independent+0xe1>
		00000000000000dd:  IMAGE_REL_AMD64_REL32	exp
      e1:      	movsd	qword ptr [rsp + 0x28], xmm0
      e7:      	movaps	xmm0, xmm6
      ea:      	call	0xef <mag_exp_vec2d8_independent+0xef>
		00000000000000eb:  IMAGE_REL_AMD64_REL32	exp
      ef:      	movsd	qword ptr [rsp + 0x20], xmm0
      f5:      	movsd	xmm0, qword ptr [rbx + r14 - 0x48]
      fc:      	movsd	xmm6, qword ptr [rbx + r14 - 0x40]
     103:      	call	0x108 <mag_exp_vec2d8_independent+0x108>
		0000000000000104:  IMAGE_REL_AMD64_REL32	exp
     108:      	movaps	xmm12, xmm0
     10c:      	movaps	xmm0, xmm6
     10f:      	call	0x114 <mag_exp_vec2d8_independent+0x114>
		0000000000000110:  IMAGE_REL_AMD64_REL32	exp
     114:      	movaps	xmm13, xmm0
     118:      	movsd	xmm0, qword ptr [rbx + r14 - 0x38]
     11f:      	movsd	xmm6, qword ptr [rbx + r14 - 0x30]
     126:      	call	0x12b <mag_exp_vec2d8_independent+0x12b>
		0000000000000127:  IMAGE_REL_AMD64_REL32	exp
     12b:      	movaps	xmm14, xmm0
     12f:      	movaps	xmm0, xmm6
     132:      	call	0x137 <mag_exp_vec2d8_independent+0x137>
		0000000000000133:  IMAGE_REL_AMD64_REL32	exp
     137:      	movaps	xmm15, xmm0
     13b:      	movsd	xmm0, qword ptr [rbx + r14 - 0x28]
     142:      	movsd	xmm7, qword ptr [rbx + r14 - 0x20]
     149:      	call	0x14e <mag_exp_vec2d8_independent+0x14e>
		000000000000014a:  IMAGE_REL_AMD64_REL32	exp
     14e:      	movaps	xmm6, xmm0
     151:      	movaps	xmm0, xmm7
     154:      	call	0x159 <mag_exp_vec2d8_independent+0x159>
		0000000000000155:  IMAGE_REL_AMD64_REL32	exp
     159:      	movaps	xmm7, xmm0
     15c:      	movsd	xmm0, qword ptr [rbx + r14 - 0x18]
     163:      	movsd	xmm8, qword ptr [rbx + r14 - 0x10]
     16a:      	call	0x16f <mag_exp_vec2d8_independent+0x16f>
		000000000000016b:  IMAGE_REL_AMD64_REL32	exp
     16f:      	movaps	xmm9, xmm0
     173:      	movaps	xmm0, xmm8
     177:      	call	0x17c <mag_exp_vec2d8_independent+0x17c>
		0000000000000178:  IMAGE_REL_AMD64_REL32	exp
     17c:      	movaps	xmm8, xmm0
     180:      	movsd	xmm0, qword ptr [rbx + r14 - 0x8]
     187:      	movsd	xmm10, qword ptr [rbx + r14]
     18d:      	call	0x192 <mag_exp_vec2d8_independent+0x192>
		000000000000018e:  IMAGE_REL_AMD64_REL32	exp
     192:      	movaps	xmm11, xmm0
     196:      	movaps	xmm0, xmm10
     19a:      	call	0x19f <mag_exp_vec2d8_independent+0x19f>
		000000000000019b:  IMAGE_REL_AMD64_REL32	exp
     19f:      	movsd	xmm1, qword ptr [rsp + 0x48]
     1a5:      	movsd	qword ptr [rdi + r14 - 0x78], xmm1
     1ac:      	movsd	xmm1, qword ptr [rsp + 0x40]
     1b2:      	movsd	qword ptr [rdi + r14 - 0x70], xmm1
     1b9:      	movsd	xmm1, qword ptr [rsp + 0x38]
     1bf:      	movsd	qword ptr [rdi + r14 - 0x68], xmm1
     1c6:      	movsd	xmm1, qword ptr [rsp + 0x30]
     1cc:      	movsd	qword ptr [rdi + r14 - 0x60], xmm1
     1d3:      	movsd	xmm1, qword ptr [rsp + 0x28]
     1d9:      	movsd	qword ptr [rdi + r14 - 0x58], xmm1
     1e0:      	movsd	xmm1, qword ptr [rsp + 0x20]
     1e6:      	movsd	qword ptr [rdi + r14 - 0x50], xmm1
     1ed:      	movsd	qword ptr [rdi + r14 - 0x48], xmm12
     1f4:      	movsd	qword ptr [rdi + r14 - 0x40], xmm13
     1fb:      	movsd	qword ptr [rdi + r14 - 0x38], xmm14
     202:      	movsd	qword ptr [rdi + r14 - 0x30], xmm15
     209:      	movsd	qword ptr [rdi + r14 - 0x28], xmm6
     210:      	movsd	qword ptr [rdi + r14 - 0x20], xmm7
     217:      	movsd	qword ptr [rdi + r14 - 0x18], xmm9
     21e:      	movsd	qword ptr [rdi + r14 - 0x10], xmm8
     225:      	movsd	qword ptr [rdi + r14 - 0x8], xmm11
     22c:      	movsd	qword ptr [rdi + r14], xmm0
     232:      	sub	r14, -0x80
     236:      	dec	rsi
     239:      	jne	0x80 <mag_exp_vec2d8_independent+0x80>
     23f:      	movaps	xmm6, xmmword ptr [rsp + 0x50]
     244:      	movaps	xmm7, xmmword ptr [rsp + 0x60]
     249:      	movaps	xmm8, xmmword ptr [rsp + 0x70]
     24f:      	movaps	xmm9, xmmword ptr [rsp + 0x80]
     258:      	movaps	xmm10, xmmword ptr [rsp + 0x90]
     261:      	movaps	xmm11, xmmword ptr [rsp + 0xa0]
     26a:      	movaps	xmm12, xmmword ptr [rsp + 0xb0]
     273:      	movaps	xmm13, xmmword ptr [rsp + 0xc0]
     27c:      	movaps	xmm14, xmmword ptr [rsp + 0xd0]
     285:      	movaps	xmm15, xmmword ptr [rsp + 0xe0]
     28e:      	add	rsp, 0xf8
     295:      	pop	rbx
     296:      	pop	rdi
     297:      	pop	rsi
     298:      	pop	r14
     29a:      	ret
0000000000000000 <mag_exp_vec2d_dependent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0x50
       7:      	movapd	xmmword ptr [rsp + 0x40], xmm8
       e:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      13:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      19:      	mov	rsi, rdx
      1c:      	test	r8, r8
      1f:      	je	0x6e <mag_exp_vec2d_dependent+0x6e>
      21:      	mov	rdi, r8
      24:      	mov	rbx, rcx
      27:      	add	rbx, 0x8
      2b:      	movsd	xmm6, qword ptr [rip]   # 0x33 <mag_exp_vec2d_dependent+0x33>
		000000000000002f:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      33:      	movsd	xmm8, qword ptr [rip]   # 0x3c <mag_exp_vec2d_dependent+0x3c>
		0000000000000038:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      3c:      	nop	dword ptr [rax]
      40:      	movsd	xmm7, qword ptr [rbx]
      44:      	mulsd	xmm6, xmm8
      49:      	addsd	xmm6, qword ptr [rbx - 0x8]
      4e:      	movapd	xmm0, xmm6
      52:      	call	0x57 <mag_exp_vec2d_dependent+0x57>
		0000000000000053:  IMAGE_REL_AMD64_REL32	exp
      57:      	movapd	xmm6, xmm0
      5b:      	movaps	xmm0, xmm7
      5e:      	call	0x63 <mag_exp_vec2d_dependent+0x63>
		000000000000005f:  IMAGE_REL_AMD64_REL32	exp
      63:      	add	rbx, 0x10
      67:      	dec	rdi
      6a:      	jne	0x40 <mag_exp_vec2d_dependent+0x40>
      6c:      	jmp	0x75 <mag_exp_vec2d_dependent+0x75>
      6e:      	xorpd	xmm6, xmm6
      72:      	xorps	xmm0, xmm0
      75:      	movsd	qword ptr [rsi], xmm6
      79:      	movsd	qword ptr [rsi + 0x8], xmm0
      7e:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      83:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      88:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      8e:      	add	rsp, 0x50
      92:      	pop	rbx
      93:      	pop	rdi
      94:      	pop	rsi
      95:      	ret
0000000000000000 <mag_exp_vec2d_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x48
       9:      	movaps	xmmword ptr [rsp + 0x30], xmm7
       e:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      13:      	test	r8, r8
      16:      	je	0x63 <mag_exp_vec2d_independent+0x63>
      18:      	mov	rsi, r8
      1b:      	mov	rdi, rdx
      1e:      	mov	rbx, rcx
      21:      	mov	r14d, 0x8
      27:      	nop	word ptr [rax + rax]
      30:      	movsd	xmm0, qword ptr [rbx + r14 - 0x8]
      37:      	movsd	xmm6, qword ptr [rbx + r14]
      3d:      	call	0x42 <mag_exp_vec2d_independent+0x42>
		000000000000003e:  IMAGE_REL_AMD64_REL32	exp
      42:      	movaps	xmm7, xmm0
      45:      	movaps	xmm0, xmm6
      48:      	call	0x4d <mag_exp_vec2d_independent+0x4d>
		0000000000000049:  IMAGE_REL_AMD64_REL32	exp
      4d:      	movsd	qword ptr [rdi + r14 - 0x8], xmm7
      54:      	movsd	qword ptr [rdi + r14], xmm0
      5a:      	add	r14, 0x10
      5e:      	dec	rsi
      61:      	jne	0x30 <mag_exp_vec2d_independent+0x30>
      63:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      68:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      6d:      	add	rsp, 0x48
      71:      	pop	rbx
      72:      	pop	rdi
      73:      	pop	rsi
      74:      	pop	r14
      76:      	ret
0000000000000000 <mag_exp_vec2f4_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xa0
       e:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      17:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      20:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      26:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      2c:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      32:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      38:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      3d:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      42:      	test	r8, r8
      45:      	je	0x12c <mag_exp_vec2f4_independent+0x12c>
      4b:      	mov	rsi, r8
      4e:      	mov	rdi, rdx
      51:      	mov	rbx, rcx
      54:      	mov	r14d, 0x18
      5a:      	mov	r15, qword ptr [rip]    # 0x61 <mag_exp_vec2f4_independent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	__imp_expf
      61:      	nop	word ptr cs:[rax + rax]
      70:      	movss	xmm0, dword ptr [rbx + r14 - 0x18]
      77:      	movss	xmm7, dword ptr [rbx + r14 - 0x14]
      7e:      	call	r15
      81:      	movaps	xmm6, xmm0
      84:      	movaps	xmm0, xmm7
      87:      	call	r15
      8a:      	movaps	xmm7, xmm0
      8d:      	movss	xmm0, dword ptr [rbx + r14 - 0x10]
      94:      	movss	xmm8, dword ptr [rbx + r14 - 0xc]
      9b:      	call	r15
      9e:      	movaps	xmm9, xmm0
      a2:      	movaps	xmm0, xmm8
      a6:      	call	r15
      a9:      	movaps	xmm8, xmm0
      ad:      	movss	xmm0, dword ptr [rbx + r14 - 0x8]
      b4:      	movss	xmm10, dword ptr [rbx + r14 - 0x4]
      bb:      	call	r15
      be:      	movaps	xmm11, xmm0
      c2:      	movaps	xmm0, xmm10
      c6:      	call	r15
      c9:      	movaps	xmm10, xmm0
      cd:      	movss	xmm0, dword ptr [rbx + r14]
      d3:      	movss	xmm12, dword ptr [rbx + r14 + 0x4]
      da:      	call	r15
      dd:      	movaps	xmm13, xmm0
      e1:      	movaps	xmm0, xmm12
      e5:      	call	r15
      e8:      	movss	dword ptr [rdi + r14 - 0x18], xmm6
      ef:      	movss	dword ptr [rdi + r14 - 0x14], xmm7
      f6:      	movss	dword ptr [rdi + r14 - 0x10], xmm9
      fd:      	movss	dword ptr [rdi + r14 - 0xc], xmm8
     104:      	movss	dword ptr [rdi + r14 - 0x8], xmm11
     10b:      	movss	dword ptr [rdi + r14 - 0x4], xmm10
     112:      	movss	dword ptr [rdi + r14], xmm13
     118:      	movss	dword ptr [rdi + r14 + 0x4], xmm0
     11f:      	add	r14, 0x20
     123:      	dec	rsi
     126:      	jne	0x70 <mag_exp_vec2f4_independent+0x70>
     12c:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     131:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     136:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     13c:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     142:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     148:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     14e:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     157:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     160:      	add	rsp, 0xa0
     167:      	pop	rbx
     168:      	pop	rdi
     169:      	pop	rsi
     16a:      	pop	r14
     16c:      	pop	r15
     16e:      	ret
0000000000000000 <mag_exp_vec2f8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xe0
       e:      	movaps	xmmword ptr [rsp + 0xd0], xmm15
      17:      	movaps	xmmword ptr [rsp + 0xc0], xmm14
      20:      	movaps	xmmword ptr [rsp + 0xb0], xmm13
      29:      	movaps	xmmword ptr [rsp + 0xa0], xmm12
      32:      	movaps	xmmword ptr [rsp + 0x90], xmm11
      3b:      	movaps	xmmword ptr [rsp + 0x80], xmm10
      44:      	movaps	xmmword ptr [rsp + 0x70], xmm9
      4a:      	movaps	xmmword ptr [rsp + 0x60], xmm8
      50:      	movaps	xmmword ptr [rsp + 0x50], xmm7
      55:      	movaps	xmmword ptr [rsp + 0x40], xmm6
      5a:      	test	r8, r8
      5d:      	je	0x21f <mag_exp_vec2f8_independent+0x21f>
      63:      	mov	rsi, r8
      66:      	mov	rdi, rdx
      69:      	mov	rbx, rcx
      6c:      	mov	r14d, 0x38
      72:      	mov	r15, qword ptr [rip]    # 0x79 <mag_exp_vec2f8_independent+0x79>
		0000000000000075:  IMAGE_REL_AMD64_REL32	__imp_expf
      79:      	nop	dword ptr [rax]
      80:      	movss	xmm0, dword ptr [rbx + r14 - 0x38]
      87:      	movss	xmm6, dword ptr [rbx + r14 - 0x34]
      8e:      	call	r15
      91:      	movss	dword ptr [rsp + 0x3c], xmm0
      97:      	movaps	xmm0, xmm6
      9a:      	call	r15
      9d:      	movss	dword ptr [rsp + 0x38], xmm0
      a3:      	movss	xmm0, dword ptr [rbx + r14 - 0x30]
      aa:      	movss	xmm6, dword ptr [rbx + r14 - 0x2c]
      b1:      	call	r15
      b4:      	movss	dword ptr [rsp + 0x34], xmm0
      ba:      	movaps	xmm0, xmm6
      bd:      	call	r15
      c0:      	movss	dword ptr [rsp + 0x30], xmm0
      c6:      	movss	xmm0, dword ptr [rbx + r14 - 0x28]
      cd:      	movss	xmm6, dword ptr [rbx + r14 - 0x24]
      d4:      	call	r15
      d7:      	movss	dword ptr [rsp + 0x2c], xmm0
      dd:      	movaps	xmm0, xmm6
      e0:      	call	r15
      e3:      	movss	dword ptr [rsp + 0x28], xmm0
      e9:      	movss	xmm0, dword ptr [rbx + r14 - 0x20]
      f0:      	movss	xmm6, dword ptr [rbx + r14 - 0x1c]
      f7:      	call	r15
      fa:      	movaps	xmm12, xmm0
      fe:      	movaps	xmm0, xmm6
     101:      	call	r15
     104:      	movaps	xmm13, xmm0
     108:      	movss	xmm0, dword ptr [rbx + r14 - 0x18]
     10f:      	movss	xmm6, dword ptr [rbx + r14 - 0x14]
     116:      	call	r15
     119:      	movaps	xmm14, xmm0
     11d:      	movaps	xmm0, xmm6
     120:      	call	r15
     123:      	movaps	xmm15, xmm0
     127:      	movss	xmm0, dword ptr [rbx + r14 - 0x10]
     12e:      	movss	xmm7, dword ptr [rbx + r14 - 0xc]
     135:      	call	r15
     138:      	movaps	xmm6, xmm0
     13b:      	movaps	xmm0, xmm7
     13e:      	call	r15
     141:      	movaps	xmm7, xmm0
     144:      	movss	xmm0, dword ptr [rbx + r14 - 0x8]
     14b:      	movss	xmm8, dword ptr [rbx + r14 - 0x4]
     152:      	call	r15
     155:      	movaps	xmm9, xmm0
     159:      	movaps	xmm0, xmm8
     15d:      	call	r15
     160:      	movaps	xmm8, xmm0
     164:      	movss	xmm0, dword ptr [rbx + r14]
     16a:      	movss	xmm10, dword ptr [rbx + r14 + 0x4]
     171:      	call	r15
     174:      	movaps	xmm11, xmm0
     178:      	movaps	xmm0, xmm10
     17c:      	call	r15
     17f:      	movss	xmm1, dword ptr [rsp + 0x3c]
     185:      	movss	dword ptr [rdi + r14 - 0x38], xmm1
     18c:      	movss	xmm1, dword ptr [rsp + 0x38]
     192:      	movss	dword ptr [rdi + r14 - 0x34], xmm1
     199:      	movss	xmm1, dword ptr [rsp + 0x34]
     19f:      	movss	dword ptr [rdi + r14 - 0x30], xmm1
     1a6:      	movss	xmm1, dword ptr [rsp + 0x30]
     1ac:      	movss	dword ptr [rdi + r14 - 0x2c], xmm1
     1b3:      	movss	xmm1, dword ptr [rsp + 0x2c]
     1b9:      	movss	dword ptr [rdi + r14 - 0x28], xmm1
     1c0:      	movss	xmm1, dword ptr [rsp + 0x28]
     1c6:      	movss	dword ptr [rdi + r14 - 0x24], xmm1
     1cd:      	movss	dword ptr [rdi + r14 - 0x20], xmm12
     1d4:      	movss	dword ptr [rdi + r14 - 0x1c], xmm13
     1db:      	movss	dword ptr [rdi + r14 - 0x18], xmm14
     1e2:      	movss	dword ptr [rdi + r14 - 0x14], xmm15
     1e9:      	movss	dword ptr [rdi + r14 - 0x10], xmm6
     1f0:      	movss	dword ptr [rdi + r14 - 0xc], xmm7
     1f7:      	movss	dword ptr [rdi + r14 - 0x8], xmm9
     1fe:      	movss	dword ptr [rdi + r14 - 0x4], xmm8
     205:      	movss	dword ptr [rdi + r14], xmm11
     20b:      	movss	dword ptr [rdi + r14 + 0x4], xmm0
     212:      	add	r14, 0x40
     216:      	dec	rsi
     219:      	jne	0x80 <mag_exp_vec2f8_independent+0x80>
     21f:      	movaps	xmm6, xmmword ptr [rsp + 0x40]
     224:      	movaps	xmm7, xmmword ptr [rsp + 0x50]
     229:      	movaps	xmm8, xmmword ptr [rsp + 0x60]
     22f:      	movaps	xmm9, xmmword ptr [rsp + 0x70]
     235:      	movaps	xmm10, xmmword ptr [rsp + 0x80]
     23e:      	movaps	xmm11, xmmword ptr [rsp + 0x90]
     247:      	movaps	xmm12, xmmword ptr [rsp + 0xa0]
     250:      	movaps	xmm13, xmmword ptr [rsp + 0xb0]
     259:      	movaps	xmm14, xmmword ptr [rsp + 0xc0]
     262:      	movaps	xmm15, xmmword ptr [rsp + 0xd0]
     26b:      	add	rsp, 0xe0
     272:      	pop	rbx
     273:      	pop	rdi
     274:      	pop	rsi
     275:      	pop	r14
     277:      	pop	r15
     279:      	ret
0000000000000000 <mag_exp_vec2f_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x50
       b:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      11:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      16:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      1b:      	mov	rsi, rdx
      1e:      	test	r8, r8
      21:      	je	0x7e <mag_exp_vec2f_dependent+0x7e>
      23:      	mov	rdi, r8
      26:      	mov	rbx, rcx
      29:      	movss	xmm6, dword ptr [rip]   # 0x31 <mag_exp_vec2f_dependent+0x31>
		000000000000002d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      31:      	xor	r14d, r14d
      34:      	movss	xmm8, dword ptr [rip]   # 0x3d <mag_exp_vec2f_dependent+0x3d>
		0000000000000039:  IMAGE_REL_AMD64_REL32	__real@3c800000
      3d:      	mov	r15, qword ptr [rip]    # 0x44 <mag_exp_vec2f_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__imp_expf
      44:      	nop	word ptr cs:[rax + rax]
      50:      	movss	xmm7, dword ptr [rbx + 8*r14 + 0x4]
      57:      	mulss	xmm6, xmm8
      5c:      	addss	xmm6, dword ptr [rbx + 8*r14]
      62:      	movaps	xmm0, xmm6
      65:      	call	r15
      68:      	movaps	xmm6, xmm0
      6b:      	movaps	xmm0, xmm7
      6e:      	call	r15
      71:      	inc	r14
      74:      	cmp	rdi, r14
      77:      	jne	0x50 <mag_exp_vec2f_dependent+0x50>
      79:      	unpcklps	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
      7c:      	jmp	0x81 <mag_exp_vec2f_dependent+0x81>
      7e:      	xorps	xmm6, xmm6
      81:      	movlps	qword ptr [rsi], xmm6
      84:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      89:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      8e:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      94:      	add	rsp, 0x50
      98:      	pop	rbx
      99:      	pop	rdi
      9a:      	pop	rsi
      9b:      	pop	r14
      9d:      	pop	r15
      9f:      	ret
0000000000000000 <mag_exp_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x40
       b:      	movdqa	xmmword ptr [rsp + 0x30], xmm7
      11:      	movdqa	xmmword ptr [rsp + 0x20], xmm6
      17:      	test	r8, r8
      1a:      	je	0x66 <mag_exp_vec2f_independent+0x66>
      1c:      	mov	rsi, r8
      1f:      	mov	rdi, rdx
      22:      	mov	rbx, rcx
      25:      	xor	r14d, r14d
      28:      	mov	r15, qword ptr [rip]    # 0x2f <mag_exp_vec2f_independent+0x2f>
		000000000000002b:  IMAGE_REL_AMD64_REL32	__imp_expf
      2f:      	nop
      30:      	movd	xmm0, dword ptr [rbx + 8*r14]
      36:      	movd	xmm6, dword ptr [rbx + 8*r14 + 0x4]
      3d:      	call	r15
      40:      	movdqa	xmm7, xmm0
      44:      	movdqa	xmm0, xmm6
      48:      	call	r15
      4b:      	movd	eax, xmm7
      4f:      	movd	ecx, xmm0
      53:      	shl	rcx, 0x20
      57:      	or	rax, rcx
      5a:      	mov	qword ptr [rdi + 8*r14], rax
      5e:      	inc	r14
      61:      	cmp	rsi, r14
      64:      	jne	0x30 <mag_exp_vec2f_independent+0x30>
      66:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      6b:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      70:      	add	rsp, 0x40
      74:      	pop	rbx
      75:      	pop	rdi
      76:      	pop	rsi
      77:      	pop	r14
      79:      	pop	r15
      7b:      	ret
0000000000000000 <mag_floor_vec2d2_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x68
       9:      	movaps	xmmword ptr [rsp + 0x50], xmm9
       f:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      15:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      1a:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      1f:      	test	r8, r8
      22:      	je	0xa4 <mag_floor_vec2d2_independent+0xa4>
      28:      	mov	rsi, r8
      2b:      	mov	rdi, rdx
      2e:      	mov	rbx, rcx
      31:      	mov	r14d, 0x18
      37:      	nop	word ptr [rax + rax]
      40:      	movsd	xmm0, qword ptr [rbx + r14 - 0x18]
      47:      	movsd	xmm6, qword ptr [rbx + r14 - 0x10]
      4e:      	call	0x53 <mag_floor_vec2d2_independent+0x53>
		000000000000004f:  IMAGE_REL_AMD64_REL32	floor
      53:      	movaps	xmm7, xmm0
      56:      	movaps	xmm0, xmm6
      59:      	call	0x5e <mag_floor_vec2d2_independent+0x5e>
		000000000000005a:  IMAGE_REL_AMD64_REL32	floor
      5e:      	movaps	xmm6, xmm0
      61:      	movsd	xmm0, qword ptr [rbx + r14 - 0x8]
      68:      	movsd	xmm8, qword ptr [rbx + r14]
      6e:      	call	0x73 <mag_floor_vec2d2_independent+0x73>
		000000000000006f:  IMAGE_REL_AMD64_REL32	floor
      73:      	movaps	xmm9, xmm0
      77:      	movaps	xmm0, xmm8
      7b:      	call	0x80 <mag_floor_vec2d2_independent+0x80>
		000000000000007c:  IMAGE_REL_AMD64_REL32	floor
      80:      	movsd	qword ptr [rdi + r14 - 0x18], xmm7
      87:      	movsd	qword ptr [rdi + r14 - 0x10], xmm6
      8e:      	movsd	qword ptr [rdi + r14 - 0x8], xmm9
      95:      	movsd	qword ptr [rdi + r14], xmm0
      9b:      	add	r14, 0x20
      9f:      	dec	rsi
      a2:      	jne	0x40 <mag_floor_vec2d2_independent+0x40>
      a4:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      a9:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      ae:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      b4:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
      ba:      	add	rsp, 0x68
      be:      	pop	rbx
      bf:      	pop	rdi
      c0:      	pop	rsi
      c1:      	pop	r14
      c3:      	ret
0000000000000000 <mag_floor_vec2d4_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0xa8
       c:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      15:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      1e:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      24:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      2a:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      30:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      36:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      3b:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      40:      	test	r8, r8
      43:      	je	0x12c <mag_floor_vec2d4_independent+0x12c>
      49:      	mov	rsi, r8
      4c:      	mov	rdi, rdx
      4f:      	mov	rbx, rcx
      52:      	mov	r14d, 0x38
      58:      	nop	dword ptr [rax + rax]
      60:      	movsd	xmm0, qword ptr [rbx + r14 - 0x38]
      67:      	movsd	xmm7, qword ptr [rbx + r14 - 0x30]
      6e:      	call	0x73 <mag_floor_vec2d4_independent+0x73>
		000000000000006f:  IMAGE_REL_AMD64_REL32	floor
      73:      	movaps	xmm6, xmm0
      76:      	movaps	xmm0, xmm7
      79:      	call	0x7e <mag_floor_vec2d4_independent+0x7e>
		000000000000007a:  IMAGE_REL_AMD64_REL32	floor
      7e:      	movaps	xmm7, xmm0
      81:      	movsd	xmm0, qword ptr [rbx + r14 - 0x28]
      88:      	movsd	xmm8, qword ptr [rbx + r14 - 0x20]
      8f:      	call	0x94 <mag_floor_vec2d4_independent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	floor
      94:      	movaps	xmm9, xmm0
      98:      	movaps	xmm0, xmm8
      9c:      	call	0xa1 <mag_floor_vec2d4_independent+0xa1>
		000000000000009d:  IMAGE_REL_AMD64_REL32	floor
      a1:      	movaps	xmm8, xmm0
      a5:      	movsd	xmm0, qword ptr [rbx + r14 - 0x18]
      ac:      	movsd	xmm10, qword ptr [rbx + r14 - 0x10]
      b3:      	call	0xb8 <mag_floor_vec2d4_independent+0xb8>
		00000000000000b4:  IMAGE_REL_AMD64_REL32	floor
      b8:      	movaps	xmm11, xmm0
      bc:      	movaps	xmm0, xmm10
      c0:      	call	0xc5 <mag_floor_vec2d4_independent+0xc5>
		00000000000000c1:  IMAGE_REL_AMD64_REL32	floor
      c5:      	movaps	xmm10, xmm0
      c9:      	movsd	xmm0, qword ptr [rbx + r14 - 0x8]
      d0:      	movsd	xmm12, qword ptr [rbx + r14]
      d6:      	call	0xdb <mag_floor_vec2d4_independent+0xdb>
		00000000000000d7:  IMAGE_REL_AMD64_REL32	floor
      db:      	movaps	xmm13, xmm0
      df:      	movaps	xmm0, xmm12
      e3:      	call	0xe8 <mag_floor_vec2d4_independent+0xe8>
		00000000000000e4:  IMAGE_REL_AMD64_REL32	floor
      e8:      	movsd	qword ptr [rdi + r14 - 0x38], xmm6
      ef:      	movsd	qword ptr [rdi + r14 - 0x30], xmm7
      f6:      	movsd	qword ptr [rdi + r14 - 0x28], xmm9
      fd:      	movsd	qword ptr [rdi + r14 - 0x20], xmm8
     104:      	movsd	qword ptr [rdi + r14 - 0x18], xmm11
     10b:      	movsd	qword ptr [rdi + r14 - 0x10], xmm10
     112:      	movsd	qword ptr [rdi + r14 - 0x8], xmm13
     119:      	movsd	qword ptr [rdi + r14], xmm0
     11f:      	add	r14, 0x40
     123:      	dec	rsi
     126:      	jne	0x60 <mag_floor_vec2d4_independent+0x60>
     12c:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     131:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     136:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     13c:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     142:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     148:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     14e:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     157:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     160:      	add	rsp, 0xa8
     167:      	pop	rbx
     168:      	pop	rdi
     169:      	pop	rsi
     16a:      	pop	r14
     16c:      	ret
0000000000000000 <mag_floor_vec2d8_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0xf8
       c:      	movaps	xmmword ptr [rsp + 0xe0], xmm15
      15:      	movaps	xmmword ptr [rsp + 0xd0], xmm14
      1e:      	movaps	xmmword ptr [rsp + 0xc0], xmm13
      27:      	movaps	xmmword ptr [rsp + 0xb0], xmm12
      30:      	movaps	xmmword ptr [rsp + 0xa0], xmm11
      39:      	movaps	xmmword ptr [rsp + 0x90], xmm10
      42:      	movaps	xmmword ptr [rsp + 0x80], xmm9
      4b:      	movaps	xmmword ptr [rsp + 0x70], xmm8
      51:      	movaps	xmmword ptr [rsp + 0x60], xmm7
      56:      	movaps	xmmword ptr [rsp + 0x50], xmm6
      5b:      	test	r8, r8
      5e:      	je	0x23f <mag_floor_vec2d8_independent+0x23f>
      64:      	mov	rsi, r8
      67:      	mov	rdi, rdx
      6a:      	mov	rbx, rcx
      6d:      	mov	r14d, 0x78
      73:      	nop	word ptr cs:[rax + rax]
      80:      	movsd	xmm0, qword ptr [rbx + r14 - 0x78]
      87:      	movsd	xmm6, qword ptr [rbx + r14 - 0x70]
      8e:      	call	0x93 <mag_floor_vec2d8_independent+0x93>
		000000000000008f:  IMAGE_REL_AMD64_REL32	floor
      93:      	movsd	qword ptr [rsp + 0x48], xmm0
      99:      	movaps	xmm0, xmm6
      9c:      	call	0xa1 <mag_floor_vec2d8_independent+0xa1>
		000000000000009d:  IMAGE_REL_AMD64_REL32	floor
      a1:      	movsd	qword ptr [rsp + 0x40], xmm0
      a7:      	movsd	xmm0, qword ptr [rbx + r14 - 0x68]
      ae:      	movsd	xmm6, qword ptr [rbx + r14 - 0x60]
      b5:      	call	0xba <mag_floor_vec2d8_independent+0xba>
		00000000000000b6:  IMAGE_REL_AMD64_REL32	floor
      ba:      	movsd	qword ptr [rsp + 0x38], xmm0
      c0:      	movaps	xmm0, xmm6
      c3:      	call	0xc8 <mag_floor_vec2d8_independent+0xc8>
		00000000000000c4:  IMAGE_REL_AMD64_REL32	floor
      c8:      	movsd	qword ptr [rsp + 0x30], xmm0
      ce:      	movsd	xmm0, qword ptr [rbx + r14 - 0x58]
      d5:      	movsd	xmm6, qword ptr [rbx + r14 - 0x50]
      dc:      	call	0xe1 <mag_floor_vec2d8_independent+0xe1>
		00000000000000dd:  IMAGE_REL_AMD64_REL32	floor
      e1:      	movsd	qword ptr [rsp + 0x28], xmm0
      e7:      	movaps	xmm0, xmm6
      ea:      	call	0xef <mag_floor_vec2d8_independent+0xef>
		00000000000000eb:  IMAGE_REL_AMD64_REL32	floor
      ef:      	movsd	qword ptr [rsp + 0x20], xmm0
      f5:      	movsd	xmm0, qword ptr [rbx + r14 - 0x48]
      fc:      	movsd	xmm6, qword ptr [rbx + r14 - 0x40]
     103:      	call	0x108 <mag_floor_vec2d8_independent+0x108>
		0000000000000104:  IMAGE_REL_AMD64_REL32	floor
     108:      	movaps	xmm12, xmm0
     10c:      	movaps	xmm0, xmm6
     10f:      	call	0x114 <mag_floor_vec2d8_independent+0x114>
		0000000000000110:  IMAGE_REL_AMD64_REL32	floor
     114:      	movaps	xmm13, xmm0
     118:      	movsd	xmm0, qword ptr [rbx + r14 - 0x38]
     11f:      	movsd	xmm6, qword ptr [rbx + r14 - 0x30]
     126:      	call	0x12b <mag_floor_vec2d8_independent+0x12b>
		0000000000000127:  IMAGE_REL_AMD64_REL32	floor
     12b:      	movaps	xmm14, xmm0
     12f:      	movaps	xmm0, xmm6
     132:      	call	0x137 <mag_floor_vec2d8_independent+0x137>
		0000000000000133:  IMAGE_REL_AMD64_REL32	floor
     137:      	movaps	xmm15, xmm0
     13b:      	movsd	xmm0, qword ptr [rbx + r14 - 0x28]
     142:      	movsd	xmm7, qword ptr [rbx + r14 - 0x20]
     149:      	call	0x14e <mag_floor_vec2d8_independent+0x14e>
		000000000000014a:  IMAGE_REL_AMD64_REL32	floor
     14e:      	movaps	xmm6, xmm0
     151:      	movaps	xmm0, xmm7
     154:      	call	0x159 <mag_floor_vec2d8_independent+0x159>
		0000000000000155:  IMAGE_REL_AMD64_REL32	floor
     159:      	movaps	xmm7, xmm0
     15c:      	movsd	xmm0, qword ptr [rbx + r14 - 0x18]
     163:      	movsd	xmm8, qword ptr [rbx + r14 - 0x10]
     16a:      	call	0x16f <mag_floor_vec2d8_independent+0x16f>
		000000000000016b:  IMAGE_REL_AMD64_REL32	floor
     16f:      	movaps	xmm9, xmm0
     173:      	movaps	xmm0, xmm8
     177:      	call	0x17c <mag_floor_vec2d8_independent+0x17c>
		0000000000000178:  IMAGE_REL_AMD64_REL32	floor
     17c:      	movaps	xmm8, xmm0
     180:      	movsd	xmm0, qword ptr [rbx + r14 - 0x8]
     187:      	movsd	xmm10, qword ptr [rbx + r14]
     18d:      	call	0x192 <mag_floor_vec2d8_independent+0x192>
		000000000000018e:  IMAGE_REL_AMD64_REL32	floor
     192:      	movaps	xmm11, xmm0
     196:      	movaps	xmm0, xmm10
     19a:      	call	0x19f <mag_floor_vec2d8_independent+0x19f>
		000000000000019b:  IMAGE_REL_AMD64_REL32	floor
     19f:      	movsd	xmm1, qword ptr [rsp + 0x48]
     1a5:      	movsd	qword ptr [rdi + r14 - 0x78], xmm1
     1ac:      	movsd	xmm1, qword ptr [rsp + 0x40]
     1b2:      	movsd	qword ptr [rdi + r14 - 0x70], xmm1
     1b9:      	movsd	xmm1, qword ptr [rsp + 0x38]
     1bf:      	movsd	qword ptr [rdi + r14 - 0x68], xmm1
     1c6:      	movsd	xmm1, qword ptr [rsp + 0x30]
     1cc:      	movsd	qword ptr [rdi + r14 - 0x60], xmm1
     1d3:      	movsd	xmm1, qword ptr [rsp + 0x28]
     1d9:      	movsd	qword ptr [rdi + r14 - 0x58], xmm1
     1e0:      	movsd	xmm1, qword ptr [rsp + 0x20]
     1e6:      	movsd	qword ptr [rdi + r14 - 0x50], xmm1
     1ed:      	movsd	qword ptr [rdi + r14 - 0x48], xmm12
     1f4:      	movsd	qword ptr [rdi + r14 - 0x40], xmm13
     1fb:      	movsd	qword ptr [rdi + r14 - 0x38], xmm14
     202:      	movsd	qword ptr [rdi + r14 - 0x30], xmm15
     209:      	movsd	qword ptr [rdi + r14 - 0x28], xmm6
     210:      	movsd	qword ptr [rdi + r14 - 0x20], xmm7
     217:      	movsd	qword ptr [rdi + r14 - 0x18], xmm9
     21e:      	movsd	qword ptr [rdi + r14 - 0x10], xmm8
     225:      	movsd	qword ptr [rdi + r14 - 0x8], xmm11
     22c:      	movsd	qword ptr [rdi + r14], xmm0
     232:      	sub	r14, -0x80
     236:      	dec	rsi
     239:      	jne	0x80 <mag_floor_vec2d8_independent+0x80>
     23f:      	movaps	xmm6, xmmword ptr [rsp + 0x50]
     244:      	movaps	xmm7, xmmword ptr [rsp + 0x60]
     249:      	movaps	xmm8, xmmword ptr [rsp + 0x70]
     24f:      	movaps	xmm9, xmmword ptr [rsp + 0x80]
     258:      	movaps	xmm10, xmmword ptr [rsp + 0x90]
     261:      	movaps	xmm11, xmmword ptr [rsp + 0xa0]
     26a:      	movaps	xmm12, xmmword ptr [rsp + 0xb0]
     273:      	movaps	xmm13, xmmword ptr [rsp + 0xc0]
     27c:      	movaps	xmm14, xmmword ptr [rsp + 0xd0]
     285:      	movaps	xmm15, xmmword ptr [rsp + 0xe0]
     28e:      	add	rsp, 0xf8
     295:      	pop	rbx
     296:      	pop	rdi
     297:      	pop	rsi
     298:      	pop	r14
     29a:      	ret
0000000000000000 <mag_floor_vec2d_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbx
       b:      	sub	rsp, 0x30
       f:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      15:      	mov	rsi, rdx
      18:      	test	r8, r8
      1b:      	je	0x3d <mag_floor_vec2d_dependent+0x3d>
      1d:      	mov	rdi, r8
      20:      	mov	rbx, rcx
      23:      	mov	r14d, edi
      26:      	and	r14d, 0x3
      2a:      	cmp	r8, 0x4
      2e:      	jae	0x49 <mag_floor_vec2d_dependent+0x49>
      30:      	movsd	xmm0, qword ptr [rip]   # 0x38 <mag_floor_vec2d_dependent+0x38>
		0000000000000034:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      38:      	xor	r15d, r15d
      3b:      	jmp	0xb9 <mag_floor_vec2d_dependent+0xb9>
      3d:      	xorpd	xmm1, xmm1
      41:      	xorps	xmm0, xmm0
      44:      	jmp	0x10e <mag_floor_vec2d_dependent+0x10e>
      49:      	mov	r12, rdi
      4c:      	and	r12, -0x4
      50:      	lea	r13, [rbx + 0x30]
      54:      	movsd	xmm0, qword ptr [rip]   # 0x5c <mag_floor_vec2d_dependent+0x5c>
		0000000000000058:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      5c:      	xor	r15d, r15d
      5f:      	movsd	xmm6, qword ptr [rip]   # 0x67 <mag_floor_vec2d_dependent+0x67>
		0000000000000063:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      67:      	nop	word ptr [rax + rax]
      70:      	mulsd	xmm0, xmm6
      74:      	addsd	xmm0, qword ptr [r13 - 0x30]
      7a:      	call	0x7f <mag_floor_vec2d_dependent+0x7f>
		000000000000007b:  IMAGE_REL_AMD64_REL32	floor
      7f:      	mulsd	xmm0, xmm6
      83:      	addsd	xmm0, qword ptr [r13 - 0x20]
      89:      	call	0x8e <mag_floor_vec2d_dependent+0x8e>
		000000000000008a:  IMAGE_REL_AMD64_REL32	floor
      8e:      	mulsd	xmm0, xmm6
      92:      	addsd	xmm0, qword ptr [r13 - 0x10]
      98:      	call	0x9d <mag_floor_vec2d_dependent+0x9d>
		0000000000000099:  IMAGE_REL_AMD64_REL32	floor
      9d:      	mulsd	xmm0, xmm6
      a1:      	addsd	xmm0, qword ptr [r13]
      a7:      	call	0xac <mag_floor_vec2d_dependent+0xac>
		00000000000000a8:  IMAGE_REL_AMD64_REL32	floor
      ac:      	add	r15, 0x4
      b0:      	add	r13, 0x40
      b4:      	cmp	r12, r15
      b7:      	jne	0x70 <mag_floor_vec2d_dependent+0x70>
      b9:      	shl	rdi, 0x4
      bd:      	test	r14, r14
      c0:      	je	0xf8 <mag_floor_vec2d_dependent+0xf8>
      c2:      	shl	r15, 0x4
      c6:      	add	r15, rbx
      c9:      	shl	r14d, 0x4
      cd:      	xor	r12d, r12d
      d0:      	movsd	xmm6, qword ptr [rip]   # 0xd8 <mag_floor_vec2d_dependent+0xd8>
		00000000000000d4:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      d8:      	nop	dword ptr [rax + rax]
      e0:      	mulsd	xmm0, xmm6
      e4:      	addsd	xmm0, qword ptr [r15 + r12]
      ea:      	call	0xef <mag_floor_vec2d_dependent+0xef>
		00000000000000eb:  IMAGE_REL_AMD64_REL32	floor
      ef:      	add	r12, 0x10
      f3:      	cmp	r14, r12
      f6:      	jne	0xe0 <mag_floor_vec2d_dependent+0xe0>
      f8:      	movsd	xmm1, qword ptr [rbx + rdi - 0x8]
      fe:      	movapd	xmm6, xmm0
     102:      	movaps	xmm0, xmm1
     105:      	call	0x10a <mag_floor_vec2d_dependent+0x10a>
		0000000000000106:  IMAGE_REL_AMD64_REL32	floor
     10a:      	movapd	xmm1, xmm6
     10e:      	movsd	qword ptr [rsi], xmm1
     112:      	movsd	qword ptr [rsi + 0x8], xmm0
     117:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     11c:      	add	rsp, 0x30
     120:      	pop	rbx
     121:      	pop	rdi
     122:      	pop	rsi
     123:      	pop	r12
     125:      	pop	r13
     127:      	pop	r14
     129:      	pop	r15
     12b:      	ret
0000000000000000 <mag_floor_vec2d_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x48
       d:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      12:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      17:      	test	r8, r8
      1a:      	je	0xe6 <mag_floor_vec2d_independent+0xe6>
      20:      	mov	rbx, r8
      23:      	mov	rsi, rdx
      26:      	mov	rdi, rcx
      29:      	cmp	r8, 0x1
      2d:      	jne	0x34 <mag_floor_vec2d_independent+0x34>
      2f:      	xor	r14d, r14d
      32:      	jmp	0xb3 <mag_floor_vec2d_independent+0xb3>
      34:      	mov	r15, rbx
      37:      	and	r15, -0x2
      3b:      	mov	r12d, 0x18
      41:      	xor	r14d, r14d
      44:      	nop	word ptr cs:[rax + rax]
      50:      	movsd	xmm0, qword ptr [rdi + r12 - 0x18]
      57:      	movsd	xmm6, qword ptr [rdi + r12 - 0x10]
      5e:      	call	0x63 <mag_floor_vec2d_independent+0x63>
		000000000000005f:  IMAGE_REL_AMD64_REL32	floor
      63:      	movaps	xmm7, xmm0
      66:      	movaps	xmm0, xmm6
      69:      	call	0x6e <mag_floor_vec2d_independent+0x6e>
		000000000000006a:  IMAGE_REL_AMD64_REL32	floor
      6e:      	movsd	qword ptr [rsi + r12 - 0x18], xmm7
      75:      	movsd	qword ptr [rsi + r12 - 0x10], xmm0
      7c:      	movsd	xmm0, qword ptr [rdi + r12 - 0x8]
      83:      	movsd	xmm6, qword ptr [rdi + r12]
      89:      	call	0x8e <mag_floor_vec2d_independent+0x8e>
		000000000000008a:  IMAGE_REL_AMD64_REL32	floor
      8e:      	movaps	xmm7, xmm0
      91:      	movaps	xmm0, xmm6
      94:      	call	0x99 <mag_floor_vec2d_independent+0x99>
		0000000000000095:  IMAGE_REL_AMD64_REL32	floor
      99:      	movsd	qword ptr [rsi + r12 - 0x8], xmm7
      a0:      	movsd	qword ptr [rsi + r12], xmm0
      a6:      	add	r14, 0x2
      aa:      	add	r12, 0x20
      ae:      	cmp	r15, r14
      b1:      	jne	0x50 <mag_floor_vec2d_independent+0x50>
      b3:      	test	bl, 0x1
      b6:      	je	0xe6 <mag_floor_vec2d_independent+0xe6>
      b8:      	shl	r14, 0x4
      bc:      	movsd	xmm0, qword ptr [rdi + r14]
      c2:      	movsd	xmm6, qword ptr [rdi + r14 + 0x8]
      c9:      	call	0xce <mag_floor_vec2d_independent+0xce>
		00000000000000ca:  IMAGE_REL_AMD64_REL32	floor
      ce:      	movaps	xmm7, xmm0
      d1:      	movaps	xmm0, xmm6
      d4:      	call	0xd9 <mag_floor_vec2d_independent+0xd9>
		00000000000000d5:  IMAGE_REL_AMD64_REL32	floor
      d9:      	movsd	qword ptr [rsi + r14], xmm7
      df:      	movsd	qword ptr [rsi + r14 + 0x8], xmm0
      e6:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      eb:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      f0:      	add	rsp, 0x48
      f4:      	pop	rbx
      f5:      	pop	rdi
      f6:      	pop	rsi
      f7:      	pop	r12
      f9:      	pop	r14
      fb:      	pop	r15
      fd:      	ret
0000000000000000 <mag_floor_vec2f4_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0xa8
       c:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      15:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      1e:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      24:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      2a:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      30:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      36:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      3b:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      40:      	test	r8, r8
      43:      	je	0x12c <mag_floor_vec2f4_independent+0x12c>
      49:      	mov	rsi, r8
      4c:      	mov	rdi, rdx
      4f:      	mov	rbx, rcx
      52:      	mov	r14d, 0x18
      58:      	nop	dword ptr [rax + rax]
      60:      	movss	xmm0, dword ptr [rbx + r14 - 0x18]
      67:      	movss	xmm7, dword ptr [rbx + r14 - 0x14]
      6e:      	call	0x73 <mag_floor_vec2f4_independent+0x73>
		000000000000006f:  IMAGE_REL_AMD64_REL32	floorf
      73:      	movaps	xmm6, xmm0
      76:      	movaps	xmm0, xmm7
      79:      	call	0x7e <mag_floor_vec2f4_independent+0x7e>
		000000000000007a:  IMAGE_REL_AMD64_REL32	floorf
      7e:      	movaps	xmm7, xmm0
      81:      	movss	xmm0, dword ptr [rbx + r14 - 0x10]
      88:      	movss	xmm8, dword ptr [rbx + r14 - 0xc]
      8f:      	call	0x94 <mag_floor_vec2f4_independent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	floorf
      94:      	movaps	xmm9, xmm0
      98:      	movaps	xmm0, xmm8
      9c:      	call	0xa1 <mag_floor_vec2f4_independent+0xa1>
		000000000000009d:  IMAGE_REL_AMD64_REL32	floorf
      a1:      	movaps	xmm8, xmm0
      a5:      	movss	xmm0, dword ptr [rbx + r14 - 0x8]
      ac:      	movss	xmm10, dword ptr [rbx + r14 - 0x4]
      b3:      	call	0xb8 <mag_floor_vec2f4_independent+0xb8>
		00000000000000b4:  IMAGE_REL_AMD64_REL32	floorf
      b8:      	movaps	xmm11, xmm0
      bc:      	movaps	xmm0, xmm10
      c0:      	call	0xc5 <mag_floor_vec2f4_independent+0xc5>
		00000000000000c1:  IMAGE_REL_AMD64_REL32	floorf
      c5:      	movaps	xmm10, xmm0
      c9:      	movss	xmm0, dword ptr [rbx + r14]
      cf:      	movss	xmm12, dword ptr [rbx + r14 + 0x4]
      d6:      	call	0xdb <mag_floor_vec2f4_independent+0xdb>
		00000000000000d7:  IMAGE_REL_AMD64_REL32	floorf
      db:      	movaps	xmm13, xmm0
      df:      	movaps	xmm0, xmm12
      e3:      	call	0xe8 <mag_floor_vec2f4_independent+0xe8>
		00000000000000e4:  IMAGE_REL_AMD64_REL32	floorf
      e8:      	movss	dword ptr [rdi + r14 - 0x18], xmm6
      ef:      	movss	dword ptr [rdi + r14 - 0x14], xmm7
      f6:      	movss	dword ptr [rdi + r14 - 0x10], xmm9
      fd:      	movss	dword ptr [rdi + r14 - 0xc], xmm8
     104:      	movss	dword ptr [rdi + r14 - 0x8], xmm11
     10b:      	movss	dword ptr [rdi + r14 - 0x4], xmm10
     112:      	movss	dword ptr [rdi + r14], xmm13
     118:      	movss	dword ptr [rdi + r14 + 0x4], xmm0
     11f:      	add	r14, 0x20
     123:      	dec	rsi
     126:      	jne	0x60 <mag_floor_vec2f4_independent+0x60>
     12c:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     131:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     136:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     13c:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     142:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     148:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     14e:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     157:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     160:      	add	rsp, 0xa8
     167:      	pop	rbx
     168:      	pop	rdi
     169:      	pop	rsi
     16a:      	pop	r14
     16c:      	ret
0000000000000000 <mag_floor_vec2f8_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0xe8
       c:      	movaps	xmmword ptr [rsp + 0xd0], xmm15
      15:      	movaps	xmmword ptr [rsp + 0xc0], xmm14
      1e:      	movaps	xmmword ptr [rsp + 0xb0], xmm13
      27:      	movaps	xmmword ptr [rsp + 0xa0], xmm12
      30:      	movaps	xmmword ptr [rsp + 0x90], xmm11
      39:      	movaps	xmmword ptr [rsp + 0x80], xmm10
      42:      	movaps	xmmword ptr [rsp + 0x70], xmm9
      48:      	movaps	xmmword ptr [rsp + 0x60], xmm8
      4e:      	movaps	xmmword ptr [rsp + 0x50], xmm7
      53:      	movaps	xmmword ptr [rsp + 0x40], xmm6
      58:      	test	r8, r8
      5b:      	je	0x22f <mag_floor_vec2f8_independent+0x22f>
      61:      	mov	rsi, r8
      64:      	mov	rdi, rdx
      67:      	mov	rbx, rcx
      6a:      	mov	r14d, 0x38
      70:      	movss	xmm0, dword ptr [rbx + r14 - 0x38]
      77:      	movss	xmm6, dword ptr [rbx + r14 - 0x34]
      7e:      	call	0x83 <mag_floor_vec2f8_independent+0x83>
		000000000000007f:  IMAGE_REL_AMD64_REL32	floorf
      83:      	movss	dword ptr [rsp + 0x3c], xmm0
      89:      	movaps	xmm0, xmm6
      8c:      	call	0x91 <mag_floor_vec2f8_independent+0x91>
		000000000000008d:  IMAGE_REL_AMD64_REL32	floorf
      91:      	movss	dword ptr [rsp + 0x38], xmm0
      97:      	movss	xmm0, dword ptr [rbx + r14 - 0x30]
      9e:      	movss	xmm6, dword ptr [rbx + r14 - 0x2c]
      a5:      	call	0xaa <mag_floor_vec2f8_independent+0xaa>
		00000000000000a6:  IMAGE_REL_AMD64_REL32	floorf
      aa:      	movss	dword ptr [rsp + 0x34], xmm0
      b0:      	movaps	xmm0, xmm6
      b3:      	call	0xb8 <mag_floor_vec2f8_independent+0xb8>
		00000000000000b4:  IMAGE_REL_AMD64_REL32	floorf
      b8:      	movss	dword ptr [rsp + 0x30], xmm0
      be:      	movss	xmm0, dword ptr [rbx + r14 - 0x28]
      c5:      	movss	xmm6, dword ptr [rbx + r14 - 0x24]
      cc:      	call	0xd1 <mag_floor_vec2f8_independent+0xd1>
		00000000000000cd:  IMAGE_REL_AMD64_REL32	floorf
      d1:      	movss	dword ptr [rsp + 0x2c], xmm0
      d7:      	movaps	xmm0, xmm6
      da:      	call	0xdf <mag_floor_vec2f8_independent+0xdf>
		00000000000000db:  IMAGE_REL_AMD64_REL32	floorf
      df:      	movss	dword ptr [rsp + 0x28], xmm0
      e5:      	movss	xmm0, dword ptr [rbx + r14 - 0x20]
      ec:      	movss	xmm6, dword ptr [rbx + r14 - 0x1c]
      f3:      	call	0xf8 <mag_floor_vec2f8_independent+0xf8>
		00000000000000f4:  IMAGE_REL_AMD64_REL32	floorf
      f8:      	movaps	xmm12, xmm0
      fc:      	movaps	xmm0, xmm6
      ff:      	call	0x104 <mag_floor_vec2f8_independent+0x104>
		0000000000000100:  IMAGE_REL_AMD64_REL32	floorf
     104:      	movaps	xmm13, xmm0
     108:      	movss	xmm0, dword ptr [rbx + r14 - 0x18]
     10f:      	movss	xmm6, dword ptr [rbx + r14 - 0x14]
     116:      	call	0x11b <mag_floor_vec2f8_independent+0x11b>
		0000000000000117:  IMAGE_REL_AMD64_REL32	floorf
     11b:      	movaps	xmm14, xmm0
     11f:      	movaps	xmm0, xmm6
     122:      	call	0x127 <mag_floor_vec2f8_independent+0x127>
		0000000000000123:  IMAGE_REL_AMD64_REL32	floorf
     127:      	movaps	xmm15, xmm0
     12b:      	movss	xmm0, dword ptr [rbx + r14 - 0x10]
     132:      	movss	xmm7, dword ptr [rbx + r14 - 0xc]
     139:      	call	0x13e <mag_floor_vec2f8_independent+0x13e>
		000000000000013a:  IMAGE_REL_AMD64_REL32	floorf
     13e:      	movaps	xmm6, xmm0
     141:      	movaps	xmm0, xmm7
     144:      	call	0x149 <mag_floor_vec2f8_independent+0x149>
		0000000000000145:  IMAGE_REL_AMD64_REL32	floorf
     149:      	movaps	xmm7, xmm0
     14c:      	movss	xmm0, dword ptr [rbx + r14 - 0x8]
     153:      	movss	xmm8, dword ptr [rbx + r14 - 0x4]
     15a:      	call	0x15f <mag_floor_vec2f8_independent+0x15f>
		000000000000015b:  IMAGE_REL_AMD64_REL32	floorf
     15f:      	movaps	xmm9, xmm0
     163:      	movaps	xmm0, xmm8
     167:      	call	0x16c <mag_floor_vec2f8_independent+0x16c>
		0000000000000168:  IMAGE_REL_AMD64_REL32	floorf
     16c:      	movaps	xmm8, xmm0
     170:      	movss	xmm0, dword ptr [rbx + r14]
     176:      	movss	xmm10, dword ptr [rbx + r14 + 0x4]
     17d:      	call	0x182 <mag_floor_vec2f8_independent+0x182>
		000000000000017e:  IMAGE_REL_AMD64_REL32	floorf
     182:      	movaps	xmm11, xmm0
     186:      	movaps	xmm0, xmm10
     18a:      	call	0x18f <mag_floor_vec2f8_independent+0x18f>
		000000000000018b:  IMAGE_REL_AMD64_REL32	floorf
     18f:      	movss	xmm1, dword ptr [rsp + 0x3c]
     195:      	movss	dword ptr [rdi + r14 - 0x38], xmm1
     19c:      	movss	xmm1, dword ptr [rsp + 0x38]
     1a2:      	movss	dword ptr [rdi + r14 - 0x34], xmm1
     1a9:      	movss	xmm1, dword ptr [rsp + 0x34]
     1af:      	movss	dword ptr [rdi + r14 - 0x30], xmm1
     1b6:      	movss	xmm1, dword ptr [rsp + 0x30]
     1bc:      	movss	dword ptr [rdi + r14 - 0x2c], xmm1
     1c3:      	movss	xmm1, dword ptr [rsp + 0x2c]
     1c9:      	movss	dword ptr [rdi + r14 - 0x28], xmm1
     1d0:      	movss	xmm1, dword ptr [rsp + 0x28]
     1d6:      	movss	dword ptr [rdi + r14 - 0x24], xmm1
     1dd:      	movss	dword ptr [rdi + r14 - 0x20], xmm12
     1e4:      	movss	dword ptr [rdi + r14 - 0x1c], xmm13
     1eb:      	movss	dword ptr [rdi + r14 - 0x18], xmm14
     1f2:      	movss	dword ptr [rdi + r14 - 0x14], xmm15
     1f9:      	movss	dword ptr [rdi + r14 - 0x10], xmm6
     200:      	movss	dword ptr [rdi + r14 - 0xc], xmm7
     207:      	movss	dword ptr [rdi + r14 - 0x8], xmm9
     20e:      	movss	dword ptr [rdi + r14 - 0x4], xmm8
     215:      	movss	dword ptr [rdi + r14], xmm11
     21b:      	movss	dword ptr [rdi + r14 + 0x4], xmm0
     222:      	add	r14, 0x40
     226:      	dec	rsi
     229:      	jne	0x70 <mag_floor_vec2f8_independent+0x70>
     22f:      	movaps	xmm6, xmmword ptr [rsp + 0x40]
     234:      	movaps	xmm7, xmmword ptr [rsp + 0x50]
     239:      	movaps	xmm8, xmmword ptr [rsp + 0x60]
     23f:      	movaps	xmm9, xmmword ptr [rsp + 0x70]
     245:      	movaps	xmm10, xmmword ptr [rsp + 0x80]
     24e:      	movaps	xmm11, xmmword ptr [rsp + 0x90]
     257:      	movaps	xmm12, xmmword ptr [rsp + 0xa0]
     260:      	movaps	xmm13, xmmword ptr [rsp + 0xb0]
     269:      	movaps	xmm14, xmmword ptr [rsp + 0xc0]
     272:      	movaps	xmm15, xmmword ptr [rsp + 0xd0]
     27b:      	add	rsp, 0xe8
     282:      	pop	rbx
     283:      	pop	rdi
     284:      	pop	rsi
     285:      	pop	r14
     287:      	ret
0000000000000000 <mag_floor_vec2f_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x30
       b:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      10:      	mov	rsi, rdx
      13:      	test	r8, r8
      16:      	je	0x40 <mag_floor_vec2f_dependent+0x40>
      18:      	mov	rbx, r8
      1b:      	mov	rdi, rcx
      1e:      	mov	r14d, ebx
      21:      	and	r14d, 0x3
      25:      	cmp	r8, 0x4
      29:      	jae	0x48 <mag_floor_vec2f_dependent+0x48>
      2b:      	movss	xmm0, dword ptr [rip]   # 0x33 <mag_floor_vec2f_dependent+0x33>
		000000000000002f:  IMAGE_REL_AMD64_REL32	__real@3e800000
      33:      	xor	r15d, r15d
      36:      	test	r14, r14
      39:      	jne	0xb1 <mag_floor_vec2f_dependent+0xb1>
      3b:      	jmp	0xd7 <mag_floor_vec2f_dependent+0xd7>
      40:      	xorps	xmm1, xmm1
      43:      	jmp	0xee <mag_floor_vec2f_dependent+0xee>
      48:      	and	rbx, -0x4
      4c:      	movss	xmm0, dword ptr [rip]   # 0x54 <mag_floor_vec2f_dependent+0x54>
		0000000000000050:  IMAGE_REL_AMD64_REL32	__real@3e800000
      54:      	xor	r15d, r15d
      57:      	movss	xmm6, dword ptr [rip]   # 0x5f <mag_floor_vec2f_dependent+0x5f>
		000000000000005b:  IMAGE_REL_AMD64_REL32	__real@3c800000
      5f:      	nop
      60:      	mulss	xmm0, xmm6
      64:      	addss	xmm0, dword ptr [rdi + 8*r15]
      6a:      	call	0x6f <mag_floor_vec2f_dependent+0x6f>
		000000000000006b:  IMAGE_REL_AMD64_REL32	floorf
      6f:      	mulss	xmm0, xmm6
      73:      	addss	xmm0, dword ptr [rdi + 8*r15 + 0x8]
      7a:      	call	0x7f <mag_floor_vec2f_dependent+0x7f>
		000000000000007b:  IMAGE_REL_AMD64_REL32	floorf
      7f:      	mulss	xmm0, xmm6
      83:      	addss	xmm0, dword ptr [rdi + 8*r15 + 0x10]
      8a:      	call	0x8f <mag_floor_vec2f_dependent+0x8f>
		000000000000008b:  IMAGE_REL_AMD64_REL32	floorf
      8f:      	mulss	xmm0, xmm6
      93:      	addss	xmm0, dword ptr [rdi + 8*r15 + 0x18]
      9a:      	call	0x9f <mag_floor_vec2f_dependent+0x9f>
		000000000000009b:  IMAGE_REL_AMD64_REL32	floorf
      9f:      	add	r15, 0x4
      a3:      	cmp	rbx, r15
      a6:      	jne	0x60 <mag_floor_vec2f_dependent+0x60>
      a8:      	lea	rbx, [r15 - 0x1]
      ac:      	test	r14, r14
      af:      	je	0xd7 <mag_floor_vec2f_dependent+0xd7>
      b1:      	dec	r15
      b4:      	movss	xmm6, dword ptr [rip]   # 0xbc <mag_floor_vec2f_dependent+0xbc>
		00000000000000b8:  IMAGE_REL_AMD64_REL32	__real@3c800000
      bc:      	mov	rbx, r15
      bf:      	nop
      c0:      	mulss	xmm0, xmm6
      c4:      	addss	xmm0, dword ptr [rdi + 8*rbx + 0x8]
      ca:      	call	0xcf <mag_floor_vec2f_dependent+0xcf>
		00000000000000cb:  IMAGE_REL_AMD64_REL32	floorf
      cf:      	inc	rbx
      d2:      	dec	r14
      d5:      	jne	0xc0 <mag_floor_vec2f_dependent+0xc0>
      d7:      	movss	xmm1, dword ptr [rdi + 8*rbx + 0x4]
      dd:      	movaps	xmm6, xmm0
      e0:      	movaps	xmm0, xmm1
      e3:      	call	0xe8 <mag_floor_vec2f_dependent+0xe8>
		00000000000000e4:  IMAGE_REL_AMD64_REL32	floorf
      e8:      	movaps	xmm1, xmm6
      eb:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
      ee:      	movlps	qword ptr [rsi], xmm1
      f1:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      f6:      	add	rsp, 0x30
      fa:      	pop	rbx
      fb:      	pop	rdi
      fc:      	pop	rsi
      fd:      	pop	r14
      ff:      	pop	r15
     101:      	ret
0000000000000000 <mag_floor_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x50
       b:      	movdqa	xmmword ptr [rsp + 0x40], xmm8
      12:      	movdqa	xmmword ptr [rsp + 0x30], xmm7
      18:      	movdqa	xmmword ptr [rsp + 0x20], xmm6
      1e:      	test	r8, r8
      21:      	je	0x184 <mag_floor_vec2f_independent+0x184>
      27:      	mov	rsi, r8
      2a:      	mov	rdi, rdx
      2d:      	mov	rbx, rcx
      30:      	cmp	r8, 0x1
      34:      	je	0x46 <mag_floor_vec2f_independent+0x46>
      36:      	mov	rax, rdi
      39:      	sub	rax, rbx
      3c:      	cmp	rax, 0x10
      40:      	jae	0x111 <mag_floor_vec2f_independent+0x111>
      46:      	xor	r14d, r14d
      49:      	mov	r15, r14
      4c:      	or	r15, 0x1
      50:      	test	sil, 0x1
      54:      	je	0x8b <mag_floor_vec2f_independent+0x8b>
      56:      	movd	xmm0, dword ptr [rbx + 8*r14]
      5c:      	movd	xmm6, dword ptr [rbx + 8*r14 + 0x4]
      63:      	call	0x68 <mag_floor_vec2f_independent+0x68>
		0000000000000064:  IMAGE_REL_AMD64_REL32	floorf
      68:      	movdqa	xmm7, xmm0
      6c:      	movdqa	xmm0, xmm6
      70:      	call	0x75 <mag_floor_vec2f_independent+0x75>
		0000000000000071:  IMAGE_REL_AMD64_REL32	floorf
      75:      	movd	eax, xmm7
      79:      	movd	ecx, xmm0
      7d:      	shl	rcx, 0x20
      81:      	or	rax, rcx
      84:      	mov	qword ptr [rdi + 8*r14], rax
      88:      	mov	r14, r15
      8b:      	cmp	rsi, r15
      8e:      	je	0x184 <mag_floor_vec2f_independent+0x184>
      94:      	nop	word ptr cs:[rax + rax]
      a0:      	movd	xmm0, dword ptr [rbx + 8*r14]
      a6:      	movd	xmm6, dword ptr [rbx + 8*r14 + 0x4]
      ad:      	call	0xb2 <mag_floor_vec2f_independent+0xb2>
		00000000000000ae:  IMAGE_REL_AMD64_REL32	floorf
      b2:      	movdqa	xmm7, xmm0
      b6:      	movdqa	xmm0, xmm6
      ba:      	call	0xbf <mag_floor_vec2f_independent+0xbf>
		00000000000000bb:  IMAGE_REL_AMD64_REL32	floorf
      bf:      	movd	eax, xmm7
      c3:      	movd	ecx, xmm0
      c7:      	shl	rcx, 0x20
      cb:      	or	rax, rcx
      ce:      	mov	qword ptr [rdi + 8*r14], rax
      d2:      	movd	xmm0, dword ptr [rbx + 8*r14 + 0x8]
      d9:      	movd	xmm6, dword ptr [rbx + 8*r14 + 0xc]
      e0:      	call	0xe5 <mag_floor_vec2f_independent+0xe5>
		00000000000000e1:  IMAGE_REL_AMD64_REL32	floorf
      e5:      	movdqa	xmm7, xmm0
      e9:      	movdqa	xmm0, xmm6
      ed:      	call	0xf2 <mag_floor_vec2f_independent+0xf2>
		00000000000000ee:  IMAGE_REL_AMD64_REL32	floorf
      f2:      	movd	eax, xmm7
      f6:      	movd	ecx, xmm0
      fa:      	shl	rcx, 0x20
      fe:      	or	rax, rcx
     101:      	mov	qword ptr [rdi + 8*r14 + 0x8], rax
     106:      	add	r14, 0x2
     10a:      	cmp	rsi, r14
     10d:      	jne	0xa0 <mag_floor_vec2f_independent+0xa0>
     10f:      	jmp	0x184 <mag_floor_vec2f_independent+0x184>
     111:      	mov	r14, rsi
     114:      	and	r14, -0x2
     118:      	xor	r15d, r15d
     11b:      	nop	dword ptr [rax + rax]
     120:      	movdqu	xmm6, xmmword ptr [rbx + 8*r15]
     126:      	movdqa	xmm7, xmm6
     12a:      	psrlq	xmm7, 0x20
     12f:      	movdqa	xmm0, xmm6
     133:      	call	0x138 <mag_floor_vec2f_independent+0x138>
		0000000000000134:  IMAGE_REL_AMD64_REL32	floorf
     138:      	movdqa	xmm8, xmm0
     13d:      	pshufd	xmm0, xmm6, 0xaa        # xmm0 = xmm6[2,2,2,2]
     142:      	call	0x147 <mag_floor_vec2f_independent+0x147>
		0000000000000143:  IMAGE_REL_AMD64_REL32	floorf
     147:      	punpckldq	xmm8, xmm0      # xmm8 = xmm8[0],xmm0[0],xmm8[1],xmm0[1]
     14c:      	pshufd	xmm0, xmm6, 0xff        # xmm0 = xmm6[3,3,3,3]
     151:      	call	0x156 <mag_floor_vec2f_independent+0x156>
		0000000000000152:  IMAGE_REL_AMD64_REL32	floorf
     156:      	movdqa	xmm6, xmm0
     15a:      	movdqa	xmm0, xmm7
     15e:      	call	0x163 <mag_floor_vec2f_independent+0x163>
		000000000000015f:  IMAGE_REL_AMD64_REL32	floorf
     163:      	punpckldq	xmm0, xmm6      # xmm0 = xmm0[0],xmm6[0],xmm0[1],xmm6[1]
     167:      	punpckldq	xmm8, xmm0      # xmm8 = xmm8[0],xmm0[0],xmm8[1],xmm0[1]
     16c:      	movdqu	xmmword ptr [rdi + 8*r15], xmm8
     172:      	add	r15, 0x2
     176:      	cmp	r14, r15
     179:      	jne	0x120 <mag_floor_vec2f_independent+0x120>
     17b:      	cmp	rsi, r14
     17e:      	jne	0x49 <mag_floor_vec2f_independent+0x49>
     184:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     189:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     18e:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     194:      	add	rsp, 0x50
     198:      	pop	rbx
     199:      	pop	rdi
     19a:      	pop	rsi
     19b:      	pop	r14
     19d:      	pop	r15
     19f:      	ret
0000000000000000 <mag_mod_vec2d2_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x78
       9:      	movaps	xmmword ptr [rsp + 0x60], xmm10
       f:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      15:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      1b:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      20:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      25:      	test	r8, r8
      28:      	je	0xcb <mag_mod_vec2d2_independent+0xcb>
      2e:      	mov	rsi, r8
      31:      	mov	rdi, rdx
      34:      	mov	rbx, rcx
      37:      	mov	r14d, 0x18
      3d:      	nop	dword ptr [rax]
      40:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x30]
      47:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0x28]
      4e:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x10]
      55:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x8]
      5c:      	call	0x61 <mag_mod_vec2d2_independent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	fmod
      61:      	movaps	xmm8, xmm0
      65:      	movaps	xmm0, xmm7
      68:      	movaps	xmm1, xmm6
      6b:      	call	0x70 <mag_mod_vec2d2_independent+0x70>
		000000000000006c:  IMAGE_REL_AMD64_REL32	fmod
      70:      	movaps	xmm6, xmm0
      73:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x20]
      7a:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x18]
      81:      	movsd	xmm0, qword ptr [rbx + 2*r14]
      87:      	movsd	xmm9, qword ptr [rbx + 2*r14 + 0x8]
      8e:      	call	0x93 <mag_mod_vec2d2_independent+0x93>
		000000000000008f:  IMAGE_REL_AMD64_REL32	fmod
      93:      	movaps	xmm10, xmm0
      97:      	movaps	xmm0, xmm9
      9b:      	movaps	xmm1, xmm7
      9e:      	call	0xa3 <mag_mod_vec2d2_independent+0xa3>
		000000000000009f:  IMAGE_REL_AMD64_REL32	fmod
      a3:      	movsd	qword ptr [rdi + r14 - 0x18], xmm8
      aa:      	movsd	qword ptr [rdi + r14 - 0x10], xmm6
      b1:      	movsd	qword ptr [rdi + r14 - 0x8], xmm10
      b8:      	movsd	qword ptr [rdi + r14], xmm0
      be:      	add	r14, 0x20
      c2:      	dec	rsi
      c5:      	jne	0x40 <mag_mod_vec2d2_independent+0x40>
      cb:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      d0:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      d5:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      db:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
      e1:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
      e7:      	add	rsp, 0x78
      eb:      	pop	rbx
      ec:      	pop	rdi
      ed:      	pop	rsi
      ee:      	pop	r14
      f0:      	ret
0000000000000000 <mag_mod_vec2d4_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0xb8
       c:      	movaps	xmmword ptr [rsp + 0xa0], xmm14
      15:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      1e:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      27:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      2d:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      33:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      39:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      3f:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      44:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      49:      	test	r8, r8
      4c:      	je	0x184 <mag_mod_vec2d4_independent+0x184>
      52:      	mov	rsi, r8
      55:      	mov	rdi, rdx
      58:      	mov	rbx, rcx
      5b:      	mov	r14d, 0x38
      61:      	nop	word ptr cs:[rax + rax]
      70:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x70]
      77:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x68]
      7e:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x30]
      85:      	movsd	xmm8, qword ptr [rbx + 2*r14 - 0x28]
      8c:      	call	0x91 <mag_mod_vec2d4_independent+0x91>
		000000000000008d:  IMAGE_REL_AMD64_REL32	fmod
      91:      	movaps	xmm6, xmm0
      94:      	movaps	xmm0, xmm8
      98:      	movaps	xmm1, xmm7
      9b:      	call	0xa0 <mag_mod_vec2d4_independent+0xa0>
		000000000000009c:  IMAGE_REL_AMD64_REL32	fmod
      a0:      	movaps	xmm7, xmm0
      a3:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x60]
      aa:      	movsd	xmm9, qword ptr [rbx + 2*r14 - 0x58]
      b1:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x20]
      b8:      	movsd	xmm10, qword ptr [rbx + 2*r14 - 0x18]
      bf:      	call	0xc4 <mag_mod_vec2d4_independent+0xc4>
		00000000000000c0:  IMAGE_REL_AMD64_REL32	fmod
      c4:      	movaps	xmm8, xmm0
      c8:      	movaps	xmm0, xmm10
      cc:      	movaps	xmm1, xmm9
      d0:      	call	0xd5 <mag_mod_vec2d4_independent+0xd5>
		00000000000000d1:  IMAGE_REL_AMD64_REL32	fmod
      d5:      	movaps	xmm9, xmm0
      d9:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x50]
      e0:      	movsd	xmm10, qword ptr [rbx + 2*r14 - 0x48]
      e7:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x10]
      ee:      	movsd	xmm11, qword ptr [rbx + 2*r14 - 0x8]
      f5:      	call	0xfa <mag_mod_vec2d4_independent+0xfa>
		00000000000000f6:  IMAGE_REL_AMD64_REL32	fmod
      fa:      	movaps	xmm12, xmm0
      fe:      	movaps	xmm0, xmm11
     102:      	movaps	xmm1, xmm10
     106:      	call	0x10b <mag_mod_vec2d4_independent+0x10b>
		0000000000000107:  IMAGE_REL_AMD64_REL32	fmod
     10b:      	movaps	xmm10, xmm0
     10f:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x40]
     116:      	movsd	xmm11, qword ptr [rbx + 2*r14 - 0x38]
     11d:      	movsd	xmm0, qword ptr [rbx + 2*r14]
     123:      	movsd	xmm13, qword ptr [rbx + 2*r14 + 0x8]
     12a:      	call	0x12f <mag_mod_vec2d4_independent+0x12f>
		000000000000012b:  IMAGE_REL_AMD64_REL32	fmod
     12f:      	movaps	xmm14, xmm0
     133:      	movaps	xmm0, xmm13
     137:      	movaps	xmm1, xmm11
     13b:      	call	0x140 <mag_mod_vec2d4_independent+0x140>
		000000000000013c:  IMAGE_REL_AMD64_REL32	fmod
     140:      	movsd	qword ptr [rdi + r14 - 0x38], xmm6
     147:      	movsd	qword ptr [rdi + r14 - 0x30], xmm7
     14e:      	movsd	qword ptr [rdi + r14 - 0x28], xmm8
     155:      	movsd	qword ptr [rdi + r14 - 0x20], xmm9
     15c:      	movsd	qword ptr [rdi + r14 - 0x18], xmm12
     163:      	movsd	qword ptr [rdi + r14 - 0x10], xmm10
     16a:      	movsd	qword ptr [rdi + r14 - 0x8], xmm14
     171:      	movsd	qword ptr [rdi + r14], xmm0
     177:      	add	r14, 0x40
     17b:      	dec	rsi
     17e:      	jne	0x70 <mag_mod_vec2d4_independent+0x70>
     184:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     189:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     18e:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     194:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     19a:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     1a0:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     1a6:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     1af:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     1b8:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     1c1:      	add	rsp, 0xb8
     1c8:      	pop	rbx
     1c9:      	pop	rdi
     1ca:      	pop	rsi
     1cb:      	pop	r14
     1cd:      	ret
0000000000000000 <mag_mod_vec2d8_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x108
       c:      	movaps	xmmword ptr [rsp + 0xf0], xmm15
      15:      	movaps	xmmword ptr [rsp + 0xe0], xmm14
      1e:      	movaps	xmmword ptr [rsp + 0xd0], xmm13
      27:      	movaps	xmmword ptr [rsp + 0xc0], xmm12
      30:      	movaps	xmmword ptr [rsp + 0xb0], xmm11
      39:      	movaps	xmmword ptr [rsp + 0xa0], xmm10
      42:      	movaps	xmmword ptr [rsp + 0x90], xmm9
      4b:      	movaps	xmmword ptr [rsp + 0x80], xmm8
      54:      	movaps	xmmword ptr [rsp + 0x70], xmm7
      59:      	movaps	xmmword ptr [rsp + 0x60], xmm6
      5e:      	test	r8, r8
      61:      	je	0x2fc <mag_mod_vec2d8_independent+0x2fc>
      67:      	mov	rsi, r8
      6a:      	mov	rdi, rdx
      6d:      	mov	rbx, rcx
      70:      	mov	r14d, 0x78
      76:      	nop	word ptr cs:[rax + rax]
      80:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0xf0]
      8a:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0xe8]
      94:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x70]
      9b:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x68]
      a2:      	call	0xa7 <mag_mod_vec2d8_independent+0xa7>
		00000000000000a3:  IMAGE_REL_AMD64_REL32	fmod
      a7:      	movsd	qword ptr [rsp + 0x58], xmm0
      ad:      	movaps	xmm0, xmm7
      b0:      	movaps	xmm1, xmm6
      b3:      	call	0xb8 <mag_mod_vec2d8_independent+0xb8>
		00000000000000b4:  IMAGE_REL_AMD64_REL32	fmod
      b8:      	movsd	qword ptr [rsp + 0x50], xmm0
      be:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0xe0]
      c8:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0xd8]
      d2:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x60]
      d9:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x58]
      e0:      	call	0xe5 <mag_mod_vec2d8_independent+0xe5>
		00000000000000e1:  IMAGE_REL_AMD64_REL32	fmod
      e5:      	movsd	qword ptr [rsp + 0x48], xmm0
      eb:      	movaps	xmm0, xmm7
      ee:      	movaps	xmm1, xmm6
      f1:      	call	0xf6 <mag_mod_vec2d8_independent+0xf6>
		00000000000000f2:  IMAGE_REL_AMD64_REL32	fmod
      f6:      	movsd	qword ptr [rsp + 0x40], xmm0
      fc:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0xd0]
     106:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0xc8]
     110:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x50]
     117:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x48]
     11e:      	call	0x123 <mag_mod_vec2d8_independent+0x123>
		000000000000011f:  IMAGE_REL_AMD64_REL32	fmod
     123:      	movsd	qword ptr [rsp + 0x38], xmm0
     129:      	movaps	xmm0, xmm7
     12c:      	movaps	xmm1, xmm6
     12f:      	call	0x134 <mag_mod_vec2d8_independent+0x134>
		0000000000000130:  IMAGE_REL_AMD64_REL32	fmod
     134:      	movsd	qword ptr [rsp + 0x30], xmm0
     13a:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0xc0]
     144:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0xb8]
     14e:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x40]
     155:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x38]
     15c:      	call	0x161 <mag_mod_vec2d8_independent+0x161>
		000000000000015d:  IMAGE_REL_AMD64_REL32	fmod
     161:      	movsd	qword ptr [rsp + 0x28], xmm0
     167:      	movaps	xmm0, xmm7
     16a:      	movaps	xmm1, xmm6
     16d:      	call	0x172 <mag_mod_vec2d8_independent+0x172>
		000000000000016e:  IMAGE_REL_AMD64_REL32	fmod
     172:      	movaps	xmm13, xmm0
     176:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0xb0]
     180:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0xa8]
     18a:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x30]
     191:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x28]
     198:      	call	0x19d <mag_mod_vec2d8_independent+0x19d>
		0000000000000199:  IMAGE_REL_AMD64_REL32	fmod
     19d:      	movaps	xmm14, xmm0
     1a1:      	movaps	xmm0, xmm7
     1a4:      	movaps	xmm1, xmm6
     1a7:      	call	0x1ac <mag_mod_vec2d8_independent+0x1ac>
		00000000000001a8:  IMAGE_REL_AMD64_REL32	fmod
     1ac:      	movaps	xmm15, xmm0
     1b0:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0xa0]
     1ba:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x98]
     1c4:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x20]
     1cb:      	movsd	xmm8, qword ptr [rbx + 2*r14 - 0x18]
     1d2:      	call	0x1d7 <mag_mod_vec2d8_independent+0x1d7>
		00000000000001d3:  IMAGE_REL_AMD64_REL32	fmod
     1d7:      	movaps	xmm6, xmm0
     1da:      	movaps	xmm0, xmm8
     1de:      	movaps	xmm1, xmm7
     1e1:      	call	0x1e6 <mag_mod_vec2d8_independent+0x1e6>
		00000000000001e2:  IMAGE_REL_AMD64_REL32	fmod
     1e6:      	movaps	xmm7, xmm0
     1e9:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x90]
     1f3:      	movsd	xmm9, qword ptr [rbx + 2*r14 - 0x88]
     1fd:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x10]
     204:      	movsd	xmm10, qword ptr [rbx + 2*r14 - 0x8]
     20b:      	call	0x210 <mag_mod_vec2d8_independent+0x210>
		000000000000020c:  IMAGE_REL_AMD64_REL32	fmod
     210:      	movaps	xmm8, xmm0
     214:      	movaps	xmm0, xmm10
     218:      	movaps	xmm1, xmm9
     21c:      	call	0x221 <mag_mod_vec2d8_independent+0x221>
		000000000000021d:  IMAGE_REL_AMD64_REL32	fmod
     221:      	movaps	xmm9, xmm0
     225:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x80]
     22c:      	movsd	xmm10, qword ptr [rbx + 2*r14 - 0x78]
     233:      	movsd	xmm0, qword ptr [rbx + 2*r14]
     239:      	movsd	xmm11, qword ptr [rbx + 2*r14 + 0x8]
     240:      	call	0x245 <mag_mod_vec2d8_independent+0x245>
		0000000000000241:  IMAGE_REL_AMD64_REL32	fmod
     245:      	movaps	xmm12, xmm0
     249:      	movaps	xmm0, xmm11
     24d:      	movaps	xmm1, xmm10
     251:      	call	0x256 <mag_mod_vec2d8_independent+0x256>
		0000000000000252:  IMAGE_REL_AMD64_REL32	fmod
     256:      	movsd	xmm1, qword ptr [rsp + 0x58]
     25c:      	movsd	qword ptr [rdi + r14 - 0x78], xmm1
     263:      	movsd	xmm1, qword ptr [rsp + 0x50]
     269:      	movsd	qword ptr [rdi + r14 - 0x70], xmm1
     270:      	movsd	xmm1, qword ptr [rsp + 0x48]
     276:      	movsd	qword ptr [rdi + r14 - 0x68], xmm1
     27d:      	movsd	xmm1, qword ptr [rsp + 0x40]
     283:      	movsd	qword ptr [rdi + r14 - 0x60], xmm1
     28a:      	movsd	xmm1, qword ptr [rsp + 0x38]
     290:      	movsd	qword ptr [rdi + r14 - 0x58], xmm1
     297:      	movsd	xmm1, qword ptr [rsp + 0x30]
     29d:      	movsd	qword ptr [rdi + r14 - 0x50], xmm1
     2a4:      	movsd	xmm1, qword ptr [rsp + 0x28]
     2aa:      	movsd	qword ptr [rdi + r14 - 0x48], xmm1
     2b1:      	movsd	qword ptr [rdi + r14 - 0x40], xmm13
     2b8:      	movsd	qword ptr [rdi + r14 - 0x38], xmm14
     2bf:      	movsd	qword ptr [rdi + r14 - 0x30], xmm15
     2c6:      	movsd	qword ptr [rdi + r14 - 0x28], xmm6
     2cd:      	movsd	qword ptr [rdi + r14 - 0x20], xmm7
     2d4:      	movsd	qword ptr [rdi + r14 - 0x18], xmm8
     2db:      	movsd	qword ptr [rdi + r14 - 0x10], xmm9
     2e2:      	movsd	qword ptr [rdi + r14 - 0x8], xmm12
     2e9:      	movsd	qword ptr [rdi + r14], xmm0
     2ef:      	sub	r14, -0x80
     2f3:      	dec	rsi
     2f6:      	jne	0x80 <mag_mod_vec2d8_independent+0x80>
     2fc:      	movaps	xmm6, xmmword ptr [rsp + 0x60]
     301:      	movaps	xmm7, xmmword ptr [rsp + 0x70]
     306:      	movaps	xmm8, xmmword ptr [rsp + 0x80]
     30f:      	movaps	xmm9, xmmword ptr [rsp + 0x90]
     318:      	movaps	xmm10, xmmword ptr [rsp + 0xa0]
     321:      	movaps	xmm11, xmmword ptr [rsp + 0xb0]
     32a:      	movaps	xmm12, xmmword ptr [rsp + 0xc0]
     333:      	movaps	xmm13, xmmword ptr [rsp + 0xd0]
     33c:      	movaps	xmm14, xmmword ptr [rsp + 0xe0]
     345:      	movaps	xmm15, xmmword ptr [rsp + 0xf0]
     34e:      	add	rsp, 0x108
     355:      	pop	rbx
     356:      	pop	rdi
     357:      	pop	rsi
     358:      	pop	r14
     35a:      	ret
0000000000000000 <mag_mod_vec2d_dependent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0x60
       7:      	movapd	xmmword ptr [rsp + 0x50], xmm9
       e:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      14:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      19:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      1f:      	mov	rsi, rdx
      22:      	test	r8, r8
      25:      	je	0x8d <mag_mod_vec2d_dependent+0x8d>
      27:      	mov	rdi, r8
      2a:      	mov	rbx, rcx
      2d:      	add	rbx, 0x18
      31:      	movsd	xmm6, qword ptr [rip]   # 0x39 <mag_mod_vec2d_dependent+0x39>
		0000000000000035:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      39:      	movsd	xmm9, qword ptr [rip]   # 0x42 <mag_mod_vec2d_dependent+0x42>
		000000000000003e:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      42:      	nop	word ptr cs:[rax + rax]
      50:      	movsd	xmm1, qword ptr [rbx - 0x18]
      55:      	movsd	xmm7, qword ptr [rbx - 0x10]
      5a:      	movsd	xmm8, qword ptr [rbx]
      5f:      	mulsd	xmm6, xmm9
      64:      	addsd	xmm6, qword ptr [rbx - 0x8]
      69:      	movapd	xmm0, xmm6
      6d:      	call	0x72 <mag_mod_vec2d_dependent+0x72>
		000000000000006e:  IMAGE_REL_AMD64_REL32	fmod
      72:      	movapd	xmm6, xmm0
      76:      	movaps	xmm0, xmm8
      7a:      	movaps	xmm1, xmm7
      7d:      	call	0x82 <mag_mod_vec2d_dependent+0x82>
		000000000000007e:  IMAGE_REL_AMD64_REL32	fmod
      82:      	add	rbx, 0x20
      86:      	dec	rdi
      89:      	jne	0x50 <mag_mod_vec2d_dependent+0x50>
      8b:      	jmp	0x94 <mag_mod_vec2d_dependent+0x94>
      8d:      	xorpd	xmm6, xmm6
      91:      	xorps	xmm0, xmm0
      94:      	movsd	qword ptr [rsi], xmm6
      98:      	movsd	qword ptr [rsi + 0x8], xmm0
      9d:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      a2:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      a7:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      ad:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
      b3:      	add	rsp, 0x60
      b7:      	pop	rbx
      b8:      	pop	rdi
      b9:      	pop	rsi
      ba:      	ret
0000000000000000 <mag_mod_vec2d_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x58
       9:      	movaps	xmmword ptr [rsp + 0x40], xmm8
       f:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      14:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      19:      	test	r8, r8
      1c:      	je	0x75 <mag_mod_vec2d_independent+0x75>
      1e:      	mov	rsi, r8
      21:      	mov	rdi, rdx
      24:      	mov	rbx, rcx
      27:      	mov	r14d, 0x8
      2d:      	nop	dword ptr [rax]
      30:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x10]
      37:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0x8]
      3e:      	movsd	xmm0, qword ptr [rbx + 2*r14]
      44:      	movsd	xmm7, qword ptr [rbx + 2*r14 + 0x8]
      4b:      	call	0x50 <mag_mod_vec2d_independent+0x50>
		000000000000004c:  IMAGE_REL_AMD64_REL32	fmod
      50:      	movaps	xmm8, xmm0
      54:      	movaps	xmm0, xmm7
      57:      	movaps	xmm1, xmm6
      5a:      	call	0x5f <mag_mod_vec2d_independent+0x5f>
		000000000000005b:  IMAGE_REL_AMD64_REL32	fmod
      5f:      	movsd	qword ptr [rdi + r14 - 0x8], xmm8
      66:      	movsd	qword ptr [rdi + r14], xmm0
      6c:      	add	r14, 0x10
      70:      	dec	rsi
      73:      	jne	0x30 <mag_mod_vec2d_independent+0x30>
      75:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      7a:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      7f:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      85:      	add	rsp, 0x58
      89:      	pop	rbx
      8a:      	pop	rdi
      8b:      	pop	rsi
      8c:      	pop	r14
      8e:      	ret
0000000000000000 <mag_mod_vec2f4_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xb0
       e:      	movaps	xmmword ptr [rsp + 0xa0], xmm14
      17:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      20:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      29:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      2f:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      35:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      3b:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      41:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      46:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      4b:      	test	r8, r8
      4e:      	je	0x174 <mag_mod_vec2f4_independent+0x174>
      54:      	mov	rsi, r8
      57:      	mov	rdi, rdx
      5a:      	mov	rbx, rcx
      5d:      	mov	r14d, 0x1c
      63:      	mov	r15, qword ptr [rip]    # 0x6a <mag_mod_vec2f4_independent+0x6a>
		0000000000000066:  IMAGE_REL_AMD64_REL32	__imp_fmodf
      6a:      	nop	word ptr [rax + rax]
      70:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x38]
      77:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x34]
      7e:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x18]
      85:      	movss	xmm8, dword ptr [rbx + 2*r14 - 0x14]
      8c:      	call	r15
      8f:      	movaps	xmm6, xmm0
      92:      	movaps	xmm0, xmm8
      96:      	movaps	xmm1, xmm7
      99:      	call	r15
      9c:      	movaps	xmm7, xmm0
      9f:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x30]
      a6:      	movss	xmm9, dword ptr [rbx + 2*r14 - 0x2c]
      ad:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x10]
      b4:      	movss	xmm10, dword ptr [rbx + 2*r14 - 0xc]
      bb:      	call	r15
      be:      	movaps	xmm8, xmm0
      c2:      	movaps	xmm0, xmm10
      c6:      	movaps	xmm1, xmm9
      ca:      	call	r15
      cd:      	movaps	xmm9, xmm0
      d1:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x28]
      d8:      	movss	xmm10, dword ptr [rbx + 2*r14 - 0x24]
      df:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x8]
      e6:      	movss	xmm11, dword ptr [rbx + 2*r14 - 0x4]
      ed:      	call	r15
      f0:      	movaps	xmm12, xmm0
      f4:      	movaps	xmm0, xmm11
      f8:      	movaps	xmm1, xmm10
      fc:      	call	r15
      ff:      	movaps	xmm10, xmm0
     103:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x20]
     10a:      	movss	xmm11, dword ptr [rbx + 2*r14 - 0x1c]
     111:      	movss	xmm0, dword ptr [rbx + 2*r14]
     117:      	movss	xmm13, dword ptr [rbx + 2*r14 + 0x4]
     11e:      	call	r15
     121:      	movaps	xmm14, xmm0
     125:      	movaps	xmm0, xmm13
     129:      	movaps	xmm1, xmm11
     12d:      	call	r15
     130:      	movss	dword ptr [rdi + r14 - 0x1c], xmm6
     137:      	movss	dword ptr [rdi + r14 - 0x18], xmm7
     13e:      	movss	dword ptr [rdi + r14 - 0x14], xmm8
     145:      	movss	dword ptr [rdi + r14 - 0x10], xmm9
     14c:      	movss	dword ptr [rdi + r14 - 0xc], xmm12
     153:      	movss	dword ptr [rdi + r14 - 0x8], xmm10
     15a:      	movss	dword ptr [rdi + r14 - 0x4], xmm14
     161:      	movss	dword ptr [rdi + r14], xmm0
     167:      	add	r14, 0x20
     16b:      	dec	rsi
     16e:      	jne	0x70 <mag_mod_vec2f4_independent+0x70>
     174:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     179:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     17e:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     184:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     18a:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     190:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     196:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     19f:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     1a8:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     1b1:      	add	rsp, 0xb0
     1b8:      	pop	rbx
     1b9:      	pop	rdi
     1ba:      	pop	rsi
     1bb:      	pop	r14
     1bd:      	pop	r15
     1bf:      	ret
0000000000000000 <mag_mod_vec2f8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xe0
       e:      	movaps	xmmword ptr [rsp + 0xd0], xmm15
      17:      	movaps	xmmword ptr [rsp + 0xc0], xmm14
      20:      	movaps	xmmword ptr [rsp + 0xb0], xmm13
      29:      	movaps	xmmword ptr [rsp + 0xa0], xmm12
      32:      	movaps	xmmword ptr [rsp + 0x90], xmm11
      3b:      	movaps	xmmword ptr [rsp + 0x80], xmm10
      44:      	movaps	xmmword ptr [rsp + 0x70], xmm9
      4a:      	movaps	xmmword ptr [rsp + 0x60], xmm8
      50:      	movaps	xmmword ptr [rsp + 0x50], xmm7
      55:      	movaps	xmmword ptr [rsp + 0x40], xmm6
      5a:      	test	r8, r8
      5d:      	je	0x2b2 <mag_mod_vec2f8_independent+0x2b2>
      63:      	mov	rsi, r8
      66:      	mov	rdi, rdx
      69:      	mov	rbx, rcx
      6c:      	mov	r14d, 0x3c
      72:      	mov	r15, qword ptr [rip]    # 0x79 <mag_mod_vec2f8_independent+0x79>
		0000000000000075:  IMAGE_REL_AMD64_REL32	__imp_fmodf
      79:      	nop	dword ptr [rax]
      80:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x78]
      87:      	movss	xmm6, dword ptr [rbx + 2*r14 - 0x74]
      8e:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x38]
      95:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x34]
      9c:      	call	r15
      9f:      	movss	dword ptr [rsp + 0x3c], xmm0
      a5:      	movaps	xmm0, xmm7
      a8:      	movaps	xmm1, xmm6
      ab:      	call	r15
      ae:      	movss	dword ptr [rsp + 0x38], xmm0
      b4:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x70]
      bb:      	movss	xmm6, dword ptr [rbx + 2*r14 - 0x6c]
      c2:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x30]
      c9:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x2c]
      d0:      	call	r15
      d3:      	movss	dword ptr [rsp + 0x34], xmm0
      d9:      	movaps	xmm0, xmm7
      dc:      	movaps	xmm1, xmm6
      df:      	call	r15
      e2:      	movss	dword ptr [rsp + 0x30], xmm0
      e8:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x68]
      ef:      	movss	xmm6, dword ptr [rbx + 2*r14 - 0x64]
      f6:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x28]
      fd:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x24]
     104:      	call	r15
     107:      	movss	dword ptr [rsp + 0x2c], xmm0
     10d:      	movaps	xmm0, xmm7
     110:      	movaps	xmm1, xmm6
     113:      	call	r15
     116:      	movss	dword ptr [rsp + 0x28], xmm0
     11c:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x60]
     123:      	movss	xmm6, dword ptr [rbx + 2*r14 - 0x5c]
     12a:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x20]
     131:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x1c]
     138:      	call	r15
     13b:      	movss	dword ptr [rsp + 0x24], xmm0
     141:      	movaps	xmm0, xmm7
     144:      	movaps	xmm1, xmm6
     147:      	call	r15
     14a:      	movaps	xmm13, xmm0
     14e:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x58]
     155:      	movss	xmm6, dword ptr [rbx + 2*r14 - 0x54]
     15c:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x18]
     163:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x14]
     16a:      	call	r15
     16d:      	movaps	xmm14, xmm0
     171:      	movaps	xmm0, xmm7
     174:      	movaps	xmm1, xmm6
     177:      	call	r15
     17a:      	movaps	xmm15, xmm0
     17e:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x50]
     185:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x4c]
     18c:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x10]
     193:      	movss	xmm8, dword ptr [rbx + 2*r14 - 0xc]
     19a:      	call	r15
     19d:      	movaps	xmm6, xmm0
     1a0:      	movaps	xmm0, xmm8
     1a4:      	movaps	xmm1, xmm7
     1a7:      	call	r15
     1aa:      	movaps	xmm7, xmm0
     1ad:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x48]
     1b4:      	movss	xmm9, dword ptr [rbx + 2*r14 - 0x44]
     1bb:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x8]
     1c2:      	movss	xmm10, dword ptr [rbx + 2*r14 - 0x4]
     1c9:      	call	r15
     1cc:      	movaps	xmm8, xmm0
     1d0:      	movaps	xmm0, xmm10
     1d4:      	movaps	xmm1, xmm9
     1d8:      	call	r15
     1db:      	movaps	xmm9, xmm0
     1df:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x40]
     1e6:      	movss	xmm10, dword ptr [rbx + 2*r14 - 0x3c]
     1ed:      	movss	xmm0, dword ptr [rbx + 2*r14]
     1f3:      	movss	xmm11, dword ptr [rbx + 2*r14 + 0x4]
     1fa:      	call	r15
     1fd:      	movaps	xmm12, xmm0
     201:      	movaps	xmm0, xmm11
     205:      	movaps	xmm1, xmm10
     209:      	call	r15
     20c:      	movss	xmm1, dword ptr [rsp + 0x3c]
     212:      	movss	dword ptr [rdi + r14 - 0x3c], xmm1
     219:      	movss	xmm1, dword ptr [rsp + 0x38]
     21f:      	movss	dword ptr [rdi + r14 - 0x38], xmm1
     226:      	movss	xmm1, dword ptr [rsp + 0x34]
     22c:      	movss	dword ptr [rdi + r14 - 0x34], xmm1
     233:      	movss	xmm1, dword ptr [rsp + 0x30]
     239:      	movss	dword ptr [rdi + r14 - 0x30], xmm1
     240:      	movss	xmm1, dword ptr [rsp + 0x2c]
     246:      	movss	dword ptr [rdi + r14 - 0x2c], xmm1
     24d:      	movss	xmm1, dword ptr [rsp + 0x28]
     253:      	movss	dword ptr [rdi + r14 - 0x28], xmm1
     25a:      	movss	xmm1, dword ptr [rsp + 0x24]
     260:      	movss	dword ptr [rdi + r14 - 0x24], xmm1
     267:      	movss	dword ptr [rdi + r14 - 0x20], xmm13
     26e:      	movss	dword ptr [rdi + r14 - 0x1c], xmm14
     275:      	movss	dword ptr [rdi + r14 - 0x18], xmm15
     27c:      	movss	dword ptr [rdi + r14 - 0x14], xmm6
     283:      	movss	dword ptr [rdi + r14 - 0x10], xmm7
     28a:      	movss	dword ptr [rdi + r14 - 0xc], xmm8
     291:      	movss	dword ptr [rdi + r14 - 0x8], xmm9
     298:      	movss	dword ptr [rdi + r14 - 0x4], xmm12
     29f:      	movss	dword ptr [rdi + r14], xmm0
     2a5:      	add	r14, 0x40
     2a9:      	dec	rsi
     2ac:      	jne	0x80 <mag_mod_vec2f8_independent+0x80>
     2b2:      	movaps	xmm6, xmmword ptr [rsp + 0x40]
     2b7:      	movaps	xmm7, xmmword ptr [rsp + 0x50]
     2bc:      	movaps	xmm8, xmmword ptr [rsp + 0x60]
     2c2:      	movaps	xmm9, xmmword ptr [rsp + 0x70]
     2c8:      	movaps	xmm10, xmmword ptr [rsp + 0x80]
     2d1:      	movaps	xmm11, xmmword ptr [rsp + 0x90]
     2da:      	movaps	xmm12, xmmword ptr [rsp + 0xa0]
     2e3:      	movaps	xmm13, xmmword ptr [rsp + 0xb0]
     2ec:      	movaps	xmm14, xmmword ptr [rsp + 0xc0]
     2f5:      	movaps	xmm15, xmmword ptr [rsp + 0xd0]
     2fe:      	add	rsp, 0xe0
     305:      	pop	rbx
     306:      	pop	rdi
     307:      	pop	rsi
     308:      	pop	r14
     30a:      	pop	r15
     30c:      	ret
0000000000000000 <mag_mod_vec2f_dependent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x68
       9:      	movaps	xmmword ptr [rsp + 0x50], xmm9
       f:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      15:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      1a:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      1f:      	mov	rsi, rdx
      22:      	test	r8, r8
      25:      	je	0x8a <mag_mod_vec2f_dependent+0x8a>
      27:      	mov	rdi, r8
      2a:      	mov	rbx, rcx
      2d:      	add	rbx, 0xc
      31:      	movss	xmm6, dword ptr [rip]   # 0x39 <mag_mod_vec2f_dependent+0x39>
		0000000000000035:  IMAGE_REL_AMD64_REL32	__real@3e800000
      39:      	movss	xmm9, dword ptr [rip]   # 0x42 <mag_mod_vec2f_dependent+0x42>
		000000000000003e:  IMAGE_REL_AMD64_REL32	__real@3c800000
      42:      	mov	r14, qword ptr [rip]    # 0x49 <mag_mod_vec2f_dependent+0x49>
		0000000000000045:  IMAGE_REL_AMD64_REL32	__imp_fmodf
      49:      	nop	dword ptr [rax]
      50:      	movss	xmm7, dword ptr [rbx]
      54:      	mulss	xmm6, xmm9
      59:      	addss	xmm6, dword ptr [rbx - 0x4]
      5e:      	movss	xmm1, dword ptr [rbx - 0xc]
      63:      	movss	xmm8, dword ptr [rbx - 0x8]
      69:      	movaps	xmm0, xmm6
      6c:      	call	r14
      6f:      	movaps	xmm6, xmm0
      72:      	movaps	xmm0, xmm7
      75:      	movaps	xmm1, xmm8
      79:      	call	r14
      7c:      	add	rbx, 0x10
      80:      	dec	rdi
      83:      	jne	0x50 <mag_mod_vec2f_dependent+0x50>
      85:      	unpcklps	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
      88:      	jmp	0x8d <mag_mod_vec2f_dependent+0x8d>
      8a:      	xorps	xmm6, xmm6
      8d:      	movlps	qword ptr [rsi], xmm6
      90:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      95:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      9a:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      a0:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
      a6:      	add	rsp, 0x68
      aa:      	pop	rbx
      ab:      	pop	rdi
      ac:      	pop	rsi
      ad:      	pop	r14
      af:      	ret
0000000000000000 <mag_mod_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x50
       b:      	movdqa	xmmword ptr [rsp + 0x40], xmm8
      12:      	movdqa	xmmword ptr [rsp + 0x30], xmm7
      18:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      1d:      	test	r8, r8
      20:      	je	0x85 <mag_mod_vec2f_independent+0x85>
      22:      	mov	rsi, r8
      25:      	mov	rdi, rdx
      28:      	mov	rbx, rcx
      2b:      	add	rbx, 0x8
      2f:      	xor	r14d, r14d
      32:      	mov	r15, qword ptr [rip]    # 0x39 <mag_mod_vec2f_independent+0x39>
		0000000000000035:  IMAGE_REL_AMD64_REL32	__imp_fmodf
      39:      	nop	dword ptr [rax]
      40:      	movss	xmm1, dword ptr [rbx - 0x8]
      45:      	movss	xmm6, dword ptr [rbx - 0x4]
      4a:      	movd	xmm0, dword ptr [rbx]
      4e:      	movd	xmm7, dword ptr [rbx + 0x4]
      53:      	call	r15
      56:      	movdqa	xmm8, xmm0
      5b:      	movdqa	xmm0, xmm7
      5f:      	movaps	xmm1, xmm6
      62:      	call	r15
      65:      	movd	eax, xmm8
      6a:      	movd	ecx, xmm0
      6e:      	shl	rcx, 0x20
      72:      	or	rax, rcx
      75:      	mov	qword ptr [rdi + 8*r14], rax
      79:      	inc	r14
      7c:      	add	rbx, 0x10
      80:      	cmp	rsi, r14
      83:      	jne	0x40 <mag_mod_vec2f_independent+0x40>
      85:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      8a:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      8f:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      95:      	add	rsp, 0x50
      99:      	pop	rbx
      9a:      	pop	rdi
      9b:      	pop	rsi
      9c:      	pop	r14
      9e:      	pop	r15
      a0:      	ret
0000000000000000 <mag_normalized_vec2d2_independent>:
       0:      	sub	rsp, 0x28
       4:      	movapd	xmmword ptr [rsp + 0x10], xmm7
       a:      	movapd	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0xd5 <mag_normalized_vec2d2_independent+0xd5>
      18:      	cmp	r8, 0x1
      1c:      	je	0x42 <mag_normalized_vec2d2_independent+0x42>
      1e:      	mov	rax, r8
      21:      	shl	rax, 0x5
      25:      	lea	r9, [rdx + rax]
      29:      	add	rax, rcx
      2c:      	cmp	rdx, rax
      2f:      	setb	al
      32:      	cmp	rcx, r9
      35:      	setb	r9b
      39:      	test	al, r9b
      3c:      	je	0xe3 <mag_normalized_vec2d2_independent+0xe3>
      42:      	xor	eax, eax
      44:      	sub	r8, rax
      47:      	shl	rax, 0x5
      4b:      	or	rax, 0x10
      4f:      	movsd	xmm0, qword ptr [rip]   # 0x57 <mag_normalized_vec2d2_independent+0x57>
		0000000000000053:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      57:      	nop	word ptr [rax + rax]
      60:      	movupd	xmm1, xmmword ptr [rcx + rax - 0x10]
      66:      	movupd	xmm2, xmmword ptr [rcx + rax]
      6b:      	movapd	xmm3, xmm1
      6f:      	mulpd	xmm3, xmm1
      73:      	movapd	xmm4, xmm3
      77:      	unpckhpd	xmm4, xmm3              # xmm4 = xmm4[1],xmm3[1]
      7b:      	addsd	xmm4, xmm3
      7f:      	xorps	xmm3, xmm3
      82:      	sqrtsd	xmm3, xmm4
      86:      	movapd	xmm4, xmm0
      8a:      	divsd	xmm4, xmm3
      8e:      	unpcklpd	xmm4, xmm4              # xmm4 = xmm4[0,0]
      92:      	mulpd	xmm4, xmm1
      96:      	movapd	xmm1, xmm2
      9a:      	mulpd	xmm1, xmm2
      9e:      	movapd	xmm3, xmm1
      a2:      	unpckhpd	xmm3, xmm1              # xmm3 = xmm3[1],xmm1[1]
      a6:      	addsd	xmm3, xmm1
      aa:      	xorps	xmm1, xmm1
      ad:      	sqrtsd	xmm1, xmm3
      b1:      	movapd	xmm3, xmm0
      b5:      	divsd	xmm3, xmm1
      b9:      	unpcklpd	xmm3, xmm3              # xmm3 = xmm3[0,0]
      bd:      	mulpd	xmm3, xmm2
      c1:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm4
      c7:      	movupd	xmmword ptr [rdx + rax], xmm3
      cc:      	add	rax, 0x20
      d0:      	dec	r8
      d3:      	jne	0x60 <mag_normalized_vec2d2_independent+0x60>
      d5:      	movaps	xmm6, xmmword ptr [rsp]
      d9:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      de:      	add	rsp, 0x28
      e2:      	ret
      e3:      	mov	rax, r8
      e6:      	and	rax, -0x2
      ea:      	xor	r9d, r9d
      ed:      	movapd	xmm0, xmmword ptr [rip] # 0xf5 <mag_normalized_vec2d2_independent+0xf5>
		00000000000000f1:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      f5:      	mov	r10, rax
      f8:      	nop	dword ptr [rax + rax]
     100:      	movsd	xmm4, qword ptr [rcx + r9]
     106:      	movsd	xmm1, qword ptr [rcx + r9 + 0x8]
     10d:      	movsd	xmm3, qword ptr [rcx + r9 + 0x10]
     114:      	movsd	xmm2, qword ptr [rcx + r9 + 0x18]
     11b:      	movhpd	xmm4, qword ptr [rcx + r9 + 0x20] # xmm4 = xmm4[0],mem[0]
     122:      	movhpd	xmm1, qword ptr [rcx + r9 + 0x28] # xmm1 = xmm1[0],mem[0]
     129:      	movapd	xmm5, xmm4
     12d:      	mulpd	xmm5, xmm4
     131:      	movapd	xmm6, xmm1
     135:      	mulpd	xmm6, xmm1
     139:      	addpd	xmm6, xmm5
     13d:      	sqrtpd	xmm5, xmm6
     141:      	movapd	xmm6, xmm0
     145:      	divpd	xmm6, xmm5
     149:      	movhpd	xmm3, qword ptr [rcx + r9 + 0x30] # xmm3 = xmm3[0],mem[0]
     150:      	movhpd	xmm2, qword ptr [rcx + r9 + 0x38] # xmm2 = xmm2[0],mem[0]
     157:      	movapd	xmm5, xmm3
     15b:      	mulpd	xmm5, xmm3
     15f:      	movapd	xmm7, xmm2
     163:      	mulpd	xmm7, xmm2
     167:      	addpd	xmm7, xmm5
     16b:      	sqrtpd	xmm5, xmm7
     16f:      	movapd	xmm7, xmm0
     173:      	divpd	xmm7, xmm5
     177:      	mulpd	xmm1, xmm6
     17b:      	mulpd	xmm6, xmm4
     17f:      	mulpd	xmm2, xmm7
     183:      	mulpd	xmm7, xmm3
     187:      	movapd	xmm3, xmm6
     18b:      	unpcklpd	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0]
     18f:      	movapd	xmm4, xmm7
     193:      	unpcklpd	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     197:      	unpckhpd	xmm6, xmm1              # xmm6 = xmm6[1],xmm1[1]
     19b:      	unpckhpd	xmm7, xmm2              # xmm7 = xmm7[1],xmm2[1]
     19f:      	movupd	xmmword ptr [rdx + r9 + 0x30], xmm7
     1a6:      	movupd	xmmword ptr [rdx + r9 + 0x20], xmm6
     1ad:      	movupd	xmmword ptr [rdx + r9 + 0x10], xmm4
     1b4:      	movupd	xmmword ptr [rdx + r9], xmm3
     1ba:      	add	r9, 0x40
     1be:      	add	r10, -0x2
     1c2:      	jne	0x100 <mag_normalized_vec2d2_independent+0x100>
     1c8:      	cmp	r8, rax
     1cb:      	je	0xd5 <mag_normalized_vec2d2_independent+0xd5>
     1d1:      	jmp	0x44 <mag_normalized_vec2d2_independent+0x44>
0000000000000000 <mag_normalized_vec2d4_independent>:
       0:      	sub	rsp, 0x88
       7:      	movapd	xmmword ptr [rsp + 0x70], xmm13
       e:      	movapd	xmmword ptr [rsp + 0x60], xmm12
      15:      	movapd	xmmword ptr [rsp + 0x50], xmm11
      1c:      	movapd	xmmword ptr [rsp + 0x40], xmm10
      23:      	movapd	xmmword ptr [rsp + 0x30], xmm9
      2a:      	movapd	xmmword ptr [rsp + 0x20], xmm8
      31:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      37:      	movapd	xmmword ptr [rsp], xmm6
      3c:      	test	r8, r8
      3f:      	je	0x171 <mag_normalized_vec2d4_independent+0x171>
      45:      	cmp	r8, 0x1
      49:      	je	0x6f <mag_normalized_vec2d4_independent+0x6f>
      4b:      	mov	rax, r8
      4e:      	shl	rax, 0x6
      52:      	lea	r9, [rdx + rax]
      56:      	add	rax, rcx
      59:      	cmp	rdx, rax
      5c:      	setb	al
      5f:      	cmp	rcx, r9
      62:      	setb	r9b
      66:      	test	al, r9b
      69:      	je	0x1a6 <mag_normalized_vec2d4_independent+0x1a6>
      6f:      	xor	eax, eax
      71:      	sub	r8, rax
      74:      	shl	rax, 0x6
      78:      	or	rax, 0x30
      7c:      	movsd	xmm0, qword ptr [rip]   # 0x84 <mag_normalized_vec2d4_independent+0x84>
		0000000000000080:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      84:      	nop	word ptr cs:[rax + rax]
      90:      	movupd	xmm4, xmmword ptr [rcx + rax - 0x30]
      96:      	movupd	xmm5, xmmword ptr [rcx + rax - 0x20]
      9c:      	movupd	xmm3, xmmword ptr [rcx + rax - 0x10]
      a2:      	movupd	xmm1, xmmword ptr [rcx + rax]
      a7:      	movapd	xmm2, xmm4
      ab:      	mulpd	xmm2, xmm4
      af:      	movapd	xmm6, xmm2
      b3:      	unpckhpd	xmm6, xmm2              # xmm6 = xmm6[1],xmm2[1]
      b7:      	addsd	xmm6, xmm2
      bb:      	sqrtsd	xmm6, xmm6
      bf:      	movapd	xmm2, xmm0
      c3:      	divsd	xmm2, xmm6
      c7:      	unpcklpd	xmm2, xmm2              # xmm2 = xmm2[0,0]
      cb:      	mulpd	xmm2, xmm4
      cf:      	movapd	xmm4, xmm5
      d3:      	mulpd	xmm4, xmm5
      d7:      	movapd	xmm6, xmm4
      db:      	unpckhpd	xmm6, xmm4              # xmm6 = xmm6[1],xmm4[1]
      df:      	addsd	xmm6, xmm4
      e3:      	sqrtsd	xmm6, xmm6
      e7:      	movapd	xmm4, xmm0
      eb:      	divsd	xmm4, xmm6
      ef:      	unpcklpd	xmm4, xmm4              # xmm4 = xmm4[0,0]
      f3:      	mulpd	xmm4, xmm5
      f7:      	movapd	xmm5, xmm3
      fb:      	mulpd	xmm5, xmm3
      ff:      	movapd	xmm6, xmm5
     103:      	unpckhpd	xmm6, xmm5              # xmm6 = xmm6[1],xmm5[1]
     107:      	addsd	xmm6, xmm5
     10b:      	xorps	xmm5, xmm5
     10e:      	sqrtsd	xmm5, xmm6
     112:      	movapd	xmm6, xmm0
     116:      	divsd	xmm6, xmm5
     11a:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
     11e:      	mulpd	xmm6, xmm3
     122:      	movapd	xmm3, xmm1
     126:      	mulpd	xmm3, xmm1
     12a:      	movapd	xmm5, xmm3
     12e:      	unpckhpd	xmm5, xmm3              # xmm5 = xmm5[1],xmm3[1]
     132:      	addsd	xmm5, xmm3
     136:      	xorps	xmm3, xmm3
     139:      	sqrtsd	xmm3, xmm5
     13d:      	movapd	xmm5, xmm0
     141:      	divsd	xmm5, xmm3
     145:      	unpcklpd	xmm5, xmm5              # xmm5 = xmm5[0,0]
     149:      	mulpd	xmm5, xmm1
     14d:      	movupd	xmmword ptr [rdx + rax - 0x30], xmm2
     153:      	movupd	xmmword ptr [rdx + rax - 0x20], xmm4
     159:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm6
     15f:      	movupd	xmmword ptr [rdx + rax], xmm5
     164:      	add	rax, 0x40
     168:      	dec	r8
     16b:      	jne	0x90 <mag_normalized_vec2d4_independent+0x90>
     171:      	movaps	xmm6, xmmword ptr [rsp]
     175:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     17a:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     180:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     186:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     18c:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     192:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     198:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     19e:      	add	rsp, 0x88
     1a5:      	ret
     1a6:      	mov	rax, r8
     1a9:      	and	rax, -0x2
     1ad:      	xor	r9d, r9d
     1b0:      	movapd	xmm0, xmmword ptr [rip] # 0x1b8 <mag_normalized_vec2d4_independent+0x1b8>
		00000000000001b4:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
     1b8:      	mov	r10, rax
     1bb:      	nop	dword ptr [rax + rax]
     1c0:      	movsd	xmm6, qword ptr [rcx + r9]
     1c6:      	movsd	xmm1, qword ptr [rcx + r9 + 0x8]
     1cd:      	movsd	xmm5, qword ptr [rcx + r9 + 0x10]
     1d4:      	movsd	xmm2, qword ptr [rcx + r9 + 0x18]
     1db:      	movhpd	xmm6, qword ptr [rcx + r9 + 0x40] # xmm6 = xmm6[0],mem[0]
     1e2:      	movhpd	xmm1, qword ptr [rcx + r9 + 0x48] # xmm1 = xmm1[0],mem[0]
     1e9:      	movapd	xmm3, xmm6
     1ed:      	mulpd	xmm3, xmm6
     1f1:      	movapd	xmm4, xmm1
     1f5:      	mulpd	xmm4, xmm1
     1f9:      	addpd	xmm4, xmm3
     1fd:      	sqrtpd	xmm4, xmm4
     201:      	movapd	xmm3, xmm0
     205:      	divpd	xmm3, xmm4
     209:      	movhpd	xmm5, qword ptr [rcx + r9 + 0x50] # xmm5 = xmm5[0],mem[0]
     210:      	movhpd	xmm2, qword ptr [rcx + r9 + 0x58] # xmm2 = xmm2[0],mem[0]
     217:      	movapd	xmm4, xmm5
     21b:      	mulpd	xmm4, xmm5
     21f:      	movapd	xmm7, xmm2
     223:      	mulpd	xmm7, xmm2
     227:      	addpd	xmm7, xmm4
     22b:      	sqrtpd	xmm7, xmm7
     22f:      	movapd	xmm4, xmm0
     233:      	movsd	xmm10, qword ptr [rcx + r9 + 0x20]
     23a:      	movhpd	xmm10, qword ptr [rcx + r9 + 0x60] # xmm10 = xmm10[0],mem[0]
     241:      	divpd	xmm4, xmm7
     245:      	movsd	xmm7, qword ptr [rcx + r9 + 0x28]
     24c:      	movhpd	xmm7, qword ptr [rcx + r9 + 0x68] # xmm7 = xmm7[0],mem[0]
     253:      	movapd	xmm8, xmm10
     258:      	mulpd	xmm8, xmm10
     25d:      	movapd	xmm9, xmm7
     262:      	mulpd	xmm9, xmm7
     267:      	addpd	xmm9, xmm8
     26c:      	sqrtpd	xmm9, xmm9
     271:      	movapd	xmm8, xmm0
     276:      	divpd	xmm8, xmm9
     27b:      	movsd	xmm12, qword ptr [rcx + r9 + 0x30]
     282:      	movhpd	xmm12, qword ptr [rcx + r9 + 0x70] # xmm12 = xmm12[0],mem[0]
     289:      	movsd	xmm9, qword ptr [rcx + r9 + 0x38]
     290:      	movhpd	xmm9, qword ptr [rcx + r9 + 0x78] # xmm9 = xmm9[0],mem[0]
     297:      	movapd	xmm11, xmm12
     29c:      	mulpd	xmm11, xmm12
     2a1:      	movapd	xmm13, xmm9
     2a6:      	mulpd	xmm13, xmm9
     2ab:      	addpd	xmm13, xmm11
     2b0:      	sqrtpd	xmm13, xmm13
     2b5:      	movapd	xmm11, xmm0
     2ba:      	divpd	xmm11, xmm13
     2bf:      	mulpd	xmm1, xmm3
     2c3:      	mulpd	xmm3, xmm6
     2c7:      	mulpd	xmm2, xmm4
     2cb:      	mulpd	xmm4, xmm5
     2cf:      	mulpd	xmm7, xmm8
     2d4:      	mulpd	xmm8, xmm10
     2d9:      	mulpd	xmm9, xmm11
     2de:      	mulpd	xmm11, xmm12
     2e3:      	movapd	xmm5, xmm3
     2e7:      	unpcklpd	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0]
     2eb:      	movapd	xmm6, xmm4
     2ef:      	unpcklpd	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     2f3:      	movapd	xmm10, xmm8
     2f8:      	unpcklpd	xmm10, xmm7             # xmm10 = xmm10[0],xmm7[0]
     2fd:      	movapd	xmm12, xmm11
     302:      	unpcklpd	xmm12, xmm9             # xmm12 = xmm12[0],xmm9[0]
     307:      	unpckhpd	xmm3, xmm1              # xmm3 = xmm3[1],xmm1[1]
     30b:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     30f:      	unpckhpd	xmm8, xmm7              # xmm8 = xmm8[1],xmm7[1]
     314:      	unpckhpd	xmm11, xmm9             # xmm11 = xmm11[1],xmm9[1]
     319:      	movupd	xmmword ptr [rdx + r9 + 0x70], xmm11
     320:      	movupd	xmmword ptr [rdx + r9 + 0x60], xmm8
     327:      	movupd	xmmword ptr [rdx + r9 + 0x50], xmm4
     32e:      	movupd	xmmword ptr [rdx + r9 + 0x40], xmm3
     335:      	movupd	xmmword ptr [rdx + r9 + 0x30], xmm12
     33c:      	movupd	xmmword ptr [rdx + r9 + 0x20], xmm10
     343:      	movupd	xmmword ptr [rdx + r9 + 0x10], xmm6
     34a:      	movupd	xmmword ptr [rdx + r9], xmm5
     350:      	sub	r9, -0x80
     354:      	add	r10, -0x2
     358:      	jne	0x1c0 <mag_normalized_vec2d4_independent+0x1c0>
     35e:      	cmp	r8, rax
     361:      	je	0x171 <mag_normalized_vec2d4_independent+0x171>
     367:      	jmp	0x71 <mag_normalized_vec2d4_independent+0x71>
0000000000000000 <mag_normalized_vec2d8_independent>:
       0:      	sub	rsp, 0xc8
       7:      	movaps	xmmword ptr [rsp + 0xb0], xmm15
      10:      	movaps	xmmword ptr [rsp + 0xa0], xmm14
      19:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      22:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      2b:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      31:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      37:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      3d:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      43:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      48:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      4d:      	test	r8, r8
      50:      	je	0x26e <mag_normalized_vec2d8_independent+0x26e>
      56:      	cmp	r8, 0x1
      5a:      	je	0x80 <mag_normalized_vec2d8_independent+0x80>
      5c:      	mov	rax, r8
      5f:      	shl	rax, 0x7
      63:      	lea	r9, [rdx + rax]
      67:      	add	rax, rcx
      6a:      	cmp	rdx, rax
      6d:      	setb	al
      70:      	cmp	rcx, r9
      73:      	setb	r9b
      77:      	test	al, r9b
      7a:      	je	0x2bc <mag_normalized_vec2d8_independent+0x2bc>
      80:      	xor	eax, eax
      82:      	sub	r8, rax
      85:      	shl	rax, 0x7
      89:      	or	rax, 0x70
      8d:      	movsd	xmm0, qword ptr [rip]   # 0x95 <mag_normalized_vec2d8_independent+0x95>
		0000000000000091:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      95:      	nop	word ptr cs:[rax + rax]
      a0:      	movupd	xmm2, xmmword ptr [rcx + rax - 0x70]
      a6:      	movupd	xmm3, xmmword ptr [rcx + rax - 0x60]
      ac:      	movupd	xmm4, xmmword ptr [rcx + rax - 0x50]
      b2:      	movupd	xmm5, xmmword ptr [rcx + rax - 0x40]
      b8:      	movapd	xmm1, xmm2
      bc:      	mulpd	xmm1, xmm2
      c0:      	movapd	xmm6, xmm1
      c4:      	unpckhpd	xmm6, xmm1              # xmm6 = xmm6[1],xmm1[1]
      c8:      	addsd	xmm6, xmm1
      cc:      	sqrtsd	xmm6, xmm6
      d0:      	movapd	xmm1, xmm0
      d4:      	divsd	xmm1, xmm6
      d8:      	unpcklpd	xmm1, xmm1              # xmm1 = xmm1[0,0]
      dc:      	mulpd	xmm1, xmm2
      e0:      	movapd	xmm2, xmm3
      e4:      	mulpd	xmm2, xmm3
      e8:      	movapd	xmm6, xmm2
      ec:      	unpckhpd	xmm6, xmm2              # xmm6 = xmm6[1],xmm2[1]
      f0:      	addsd	xmm6, xmm2
      f4:      	sqrtsd	xmm6, xmm6
      f8:      	movapd	xmm2, xmm0
      fc:      	divsd	xmm2, xmm6
     100:      	unpcklpd	xmm2, xmm2              # xmm2 = xmm2[0,0]
     104:      	mulpd	xmm2, xmm3
     108:      	movapd	xmm3, xmm4
     10c:      	mulpd	xmm3, xmm4
     110:      	movapd	xmm6, xmm3
     114:      	unpckhpd	xmm6, xmm3              # xmm6 = xmm6[1],xmm3[1]
     118:      	addsd	xmm6, xmm3
     11c:      	sqrtsd	xmm6, xmm6
     120:      	movapd	xmm3, xmm0
     124:      	divsd	xmm3, xmm6
     128:      	unpcklpd	xmm3, xmm3              # xmm3 = xmm3[0,0]
     12c:      	mulpd	xmm3, xmm4
     130:      	movapd	xmm4, xmm5
     134:      	mulpd	xmm4, xmm5
     138:      	movapd	xmm6, xmm4
     13c:      	unpckhpd	xmm6, xmm4              # xmm6 = xmm6[1],xmm4[1]
     140:      	addsd	xmm6, xmm4
     144:      	sqrtsd	xmm6, xmm6
     148:      	movapd	xmm4, xmm0
     14c:      	divsd	xmm4, xmm6
     150:      	unpcklpd	xmm4, xmm4              # xmm4 = xmm4[0,0]
     154:      	mulpd	xmm4, xmm5
     158:      	movupd	xmm6, xmmword ptr [rcx + rax - 0x30]
     15e:      	movapd	xmm5, xmm6
     162:      	mulpd	xmm5, xmm6
     166:      	movapd	xmm7, xmm5
     16a:      	unpckhpd	xmm7, xmm5              # xmm7 = xmm7[1],xmm5[1]
     16e:      	addsd	xmm7, xmm5
     172:      	sqrtsd	xmm7, xmm7
     176:      	movapd	xmm5, xmm0
     17a:      	divsd	xmm5, xmm7
     17e:      	unpcklpd	xmm5, xmm5              # xmm5 = xmm5[0,0]
     182:      	mulpd	xmm5, xmm6
     186:      	movupd	xmm7, xmmword ptr [rcx + rax - 0x20]
     18c:      	movapd	xmm6, xmm7
     190:      	mulpd	xmm6, xmm7
     194:      	movapd	xmm8, xmm6
     199:      	unpckhpd	xmm8, xmm6              # xmm8 = xmm8[1],xmm6[1]
     19e:      	addsd	xmm8, xmm6
     1a3:      	sqrtsd	xmm8, xmm8
     1a8:      	movapd	xmm6, xmm0
     1ac:      	divsd	xmm6, xmm8
     1b1:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
     1b5:      	mulpd	xmm6, xmm7
     1b9:      	movupd	xmm7, xmmword ptr [rcx + rax - 0x10]
     1bf:      	movapd	xmm8, xmm7
     1c4:      	mulpd	xmm8, xmm7
     1c9:      	movapd	xmm9, xmm8
     1ce:      	unpckhpd	xmm9, xmm8              # xmm9 = xmm9[1],xmm8[1]
     1d3:      	addsd	xmm9, xmm8
     1d8:      	xorps	xmm8, xmm8
     1dc:      	sqrtsd	xmm8, xmm9
     1e1:      	movapd	xmm9, xmm0
     1e6:      	divsd	xmm9, xmm8
     1eb:      	unpcklpd	xmm9, xmm9              # xmm9 = xmm9[0,0]
     1f0:      	mulpd	xmm9, xmm7
     1f5:      	movupd	xmm7, xmmword ptr [rcx + rax]
     1fa:      	movapd	xmm8, xmm7
     1ff:      	mulpd	xmm8, xmm7
     204:      	movapd	xmm10, xmm8
     209:      	unpckhpd	xmm10, xmm8             # xmm10 = xmm10[1],xmm8[1]
     20e:      	addsd	xmm10, xmm8
     213:      	xorps	xmm8, xmm8
     217:      	sqrtsd	xmm8, xmm10
     21c:      	movapd	xmm10, xmm0
     221:      	divsd	xmm10, xmm8
     226:      	unpcklpd	xmm10, xmm10            # xmm10 = xmm10[0,0]
     22b:      	mulpd	xmm10, xmm7
     230:      	movupd	xmmword ptr [rdx + rax - 0x70], xmm1
     236:      	movupd	xmmword ptr [rdx + rax - 0x60], xmm2
     23c:      	movupd	xmmword ptr [rdx + rax - 0x50], xmm3
     242:      	movupd	xmmword ptr [rdx + rax - 0x40], xmm4
     248:      	movupd	xmmword ptr [rdx + rax - 0x30], xmm5
     24e:      	movupd	xmmword ptr [rdx + rax - 0x20], xmm6
     254:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm9
     25b:      	movupd	xmmword ptr [rdx + rax], xmm10
     261:      	sub	rax, -0x80
     265:      	dec	r8
     268:      	jne	0xa0 <mag_normalized_vec2d8_independent+0xa0>
     26e:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     273:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     278:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     27e:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     284:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     28a:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     290:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     299:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     2a2:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     2ab:      	movaps	xmm15, xmmword ptr [rsp + 0xb0]
     2b4:      	add	rsp, 0xc8
     2bb:      	ret
     2bc:      	mov	rax, r8
     2bf:      	and	rax, -0x2
     2c3:      	xor	r9d, r9d
     2c6:      	mov	r10, rax
     2c9:      	nop	dword ptr [rax]
     2d0:      	movsd	xmm1, qword ptr [rcx + r9]
     2d6:      	movsd	xmm4, qword ptr [rcx + r9 + 0x8]
     2dd:      	movsd	xmm6, qword ptr [rcx + r9 + 0x10]
     2e4:      	movhpd	xmm1, qword ptr [rcx + r9 + 0x80] # xmm1 = xmm1[0],mem[0]
     2ee:      	movsd	xmm0, qword ptr [rcx + r9 + 0x18]
     2f5:      	movhpd	xmm4, qword ptr [rcx + r9 + 0x88] # xmm4 = xmm4[0],mem[0]
     2ff:      	movapd	xmm3, xmm1
     303:      	movapd	xmm2, xmm1
     307:      	mulpd	xmm3, xmm1
     30b:      	movapd	xmm5, xmm4
     30f:      	mulpd	xmm5, xmm4
     313:      	addpd	xmm5, xmm3
     317:      	sqrtpd	xmm5, xmm5
     31b:      	movapd	xmm1, xmmword ptr [rip] # 0x323 <mag_normalized_vec2d8_independent+0x323>
		000000000000031f:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
     323:      	movapd	xmm3, xmm1
     327:      	movapd	xmm7, xmm1
     32b:      	divpd	xmm3, xmm5
     32f:      	mulpd	xmm2, xmm3
     333:      	movapd	xmmword ptr [rsp + 0x10], xmm2
     339:      	movapd	xmm1, xmm6
     33d:      	movhpd	xmm1, qword ptr [rcx + r9 + 0x90] # xmm1 = xmm1[0],mem[0]
     347:      	movhpd	xmm0, qword ptr [rcx + r9 + 0x98] # xmm0 = xmm0[0],mem[0]
     351:      	mulpd	xmm3, xmm4
     355:      	movapd	xmm4, xmm1
     359:      	mulpd	xmm4, xmm1
     35d:      	movapd	xmm5, xmm0
     361:      	mulpd	xmm5, xmm0
     365:      	addpd	xmm5, xmm4
     369:      	sqrtpd	xmm5, xmm5
     36d:      	movapd	xmm4, xmm7
     371:      	divpd	xmm4, xmm5
     375:      	movsd	xmm5, qword ptr [rcx + r9 + 0x20]
     37c:      	movhpd	xmm5, qword ptr [rcx + r9 + 0xa0] # xmm5 = xmm5[0],mem[0]
     386:      	mulpd	xmm1, xmm4
     38a:      	movapd	xmmword ptr [rsp], xmm1
     38f:      	movsd	xmm8, qword ptr [rcx + r9 + 0x28]
     396:      	movhpd	xmm8, qword ptr [rcx + r9 + 0xa8] # xmm8 = xmm8[0],mem[0]
     3a0:      	mulpd	xmm4, xmm0
     3a4:      	movapd	xmm0, xmm5
     3a8:      	mulpd	xmm0, xmm5
     3ac:      	movapd	xmm6, xmm8
     3b1:      	mulpd	xmm6, xmm8
     3b6:      	addpd	xmm6, xmm0
     3ba:      	sqrtpd	xmm0, xmm6
     3be:      	movapd	xmm6, xmm7
     3c2:      	movapd	xmm1, xmm7
     3c6:      	divpd	xmm6, xmm0
     3ca:      	movsd	xmm7, qword ptr [rcx + r9 + 0x30]
     3d1:      	movhpd	xmm7, qword ptr [rcx + r9 + 0xb0] # xmm7 = xmm7[0],mem[0]
     3db:      	mulpd	xmm5, xmm6
     3df:      	movsd	xmm0, qword ptr [rcx + r9 + 0x38]
     3e6:      	movhpd	xmm0, qword ptr [rcx + r9 + 0xb8] # xmm0 = xmm0[0],mem[0]
     3f0:      	mulpd	xmm6, xmm8
     3f5:      	movapd	xmm8, xmm7
     3fa:      	mulpd	xmm8, xmm7
     3ff:      	movapd	xmm9, xmm0
     404:      	mulpd	xmm9, xmm0
     409:      	addpd	xmm9, xmm8
     40e:      	sqrtpd	xmm9, xmm9
     413:      	movapd	xmm8, xmm1
     418:      	divpd	xmm8, xmm9
     41d:      	movsd	xmm9, qword ptr [rcx + r9 + 0x40]
     424:      	movhpd	xmm9, qword ptr [rcx + r9 + 0xc0] # xmm9 = xmm9[0],mem[0]
     42e:      	mulpd	xmm7, xmm8
     433:      	movsd	xmm12, qword ptr [rcx + r9 + 0x48]
     43a:      	movhpd	xmm12, qword ptr [rcx + r9 + 0xc8] # xmm12 = xmm12[0],mem[0]
     444:      	mulpd	xmm8, xmm0
     449:      	movapd	xmm0, xmm9
     44e:      	mulpd	xmm0, xmm9
     453:      	movapd	xmm10, xmm12
     458:      	mulpd	xmm10, xmm12
     45d:      	addpd	xmm10, xmm0
     462:      	sqrtpd	xmm0, xmm10
     467:      	movapd	xmm10, xmm1
     46c:      	divpd	xmm10, xmm0
     471:      	movsd	xmm11, qword ptr [rcx + r9 + 0x50]
     478:      	movhpd	xmm11, qword ptr [rcx + r9 + 0xd0] # xmm11 = xmm11[0],mem[0]
     482:      	mulpd	xmm9, xmm10
     487:      	movsd	xmm0, qword ptr [rcx + r9 + 0x58]
     48e:      	movhpd	xmm0, qword ptr [rcx + r9 + 0xd8] # xmm0 = xmm0[0],mem[0]
     498:      	mulpd	xmm10, xmm12
     49d:      	movapd	xmm12, xmm11
     4a2:      	mulpd	xmm12, xmm11
     4a7:      	movapd	xmm13, xmm0
     4ac:      	mulpd	xmm13, xmm0
     4b1:      	addpd	xmm13, xmm12
     4b6:      	sqrtpd	xmm13, xmm13
     4bb:      	movapd	xmm12, xmm1
     4c0:      	movapd	xmm2, xmm1
     4c4:      	divpd	xmm12, xmm13
     4c9:      	movsd	xmm13, qword ptr [rcx + r9 + 0x60]
     4d0:      	movhpd	xmm13, qword ptr [rcx + r9 + 0xe0] # xmm13 = xmm13[0],mem[0]
     4da:      	mulpd	xmm11, xmm12
     4df:      	movsd	xmm1, qword ptr [rcx + r9 + 0x68]
     4e6:      	movhpd	xmm1, qword ptr [rcx + r9 + 0xe8] # xmm1 = xmm1[0],mem[0]
     4f0:      	mulpd	xmm12, xmm0
     4f5:      	movapd	xmm0, xmm13
     4fa:      	mulpd	xmm0, xmm13
     4ff:      	movapd	xmm14, xmm1
     504:      	mulpd	xmm14, xmm1
     509:      	addpd	xmm14, xmm0
     50e:      	sqrtpd	xmm0, xmm14
     513:      	movapd	xmm14, xmm2
     518:      	divpd	xmm14, xmm0
     51d:      	movsd	xmm15, qword ptr [rcx + r9 + 0x70]
     524:      	movhpd	xmm15, qword ptr [rcx + r9 + 0xf0] # xmm15 = xmm15[0],mem[0]
     52e:      	mulpd	xmm13, xmm14
     533:      	movsd	xmm2, qword ptr [rcx + r9 + 0x78]
     53a:      	movhpd	xmm2, qword ptr [rcx + r9 + 0xf8] # xmm2 = xmm2[0],mem[0]
     544:      	mulpd	xmm14, xmm1
     549:      	movapd	xmm1, xmm15
     54e:      	mulpd	xmm1, xmm15
     553:      	movapd	xmm0, xmm2
     557:      	mulpd	xmm0, xmm2
     55b:      	addpd	xmm0, xmm1
     55f:      	sqrtpd	xmm0, xmm0
     563:      	movapd	xmm1, xmmword ptr [rip] # 0x56b <mag_normalized_vec2d8_independent+0x56b>
		0000000000000567:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
     56b:      	divpd	xmm1, xmm0
     56f:      	mulpd	xmm15, xmm1
     574:      	mulpd	xmm1, xmm2
     578:      	movapd	xmm2, xmmword ptr [rsp + 0x10]
     57e:      	movapd	xmm0, xmm2
     582:      	unpcklpd	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0]
     586:      	movupd	xmmword ptr [rdx + r9], xmm0
     58c:      	movaps	xmm0, xmmword ptr [rsp]
     590:      	movlps	qword ptr [rdx + r9 + 0x10], xmm0
     596:      	movhlps	xmm0, xmm3              # xmm0 = xmm3[1],xmm0[1]
     599:      	movups	xmmword ptr [rdx + r9 + 0x88], xmm0
     5a2:      	movapd	xmm0, xmm4
     5a6:      	unpcklpd	xmm0, xmm5              # xmm0 = xmm0[0],xmm5[0]
     5aa:      	movupd	xmmword ptr [rdx + r9 + 0x18], xmm0
     5b1:      	movhlps	xmm5, xmm4              # xmm5 = xmm4[1],xmm5[1]
     5b4:      	movups	xmmword ptr [rdx + r9 + 0x98], xmm5
     5bd:      	movapd	xmm0, xmm6
     5c1:      	unpcklpd	xmm0, xmm7              # xmm0 = xmm0[0],xmm7[0]
     5c5:      	movupd	xmmword ptr [rdx + r9 + 0x28], xmm0
     5cc:      	movhlps	xmm7, xmm6              # xmm7 = xmm6[1],xmm7[1]
     5cf:      	movups	xmmword ptr [rdx + r9 + 0xa8], xmm7
     5d8:      	movapd	xmm0, xmm8
     5dd:      	unpcklpd	xmm0, xmm9              # xmm0 = xmm0[0],xmm9[0]
     5e2:      	movupd	xmmword ptr [rdx + r9 + 0x38], xmm0
     5e9:      	movhlps	xmm9, xmm8              # xmm9 = xmm8[1],xmm9[1]
     5ed:      	movups	xmmword ptr [rdx + r9 + 0xb8], xmm9
     5f6:      	movapd	xmm0, xmm10
     5fb:      	unpcklpd	xmm0, xmm11             # xmm0 = xmm0[0],xmm11[0]
     600:      	movupd	xmmword ptr [rdx + r9 + 0x48], xmm0
     607:      	movhlps	xmm11, xmm10            # xmm11 = xmm10[1],xmm11[1]
     60b:      	movups	xmmword ptr [rdx + r9 + 0xc8], xmm11
     614:      	movapd	xmm0, xmm12
     619:      	unpcklpd	xmm0, xmm13             # xmm0 = xmm0[0],xmm13[0]
     61e:      	movupd	xmmword ptr [rdx + r9 + 0x58], xmm0
     625:      	movhlps	xmm13, xmm12            # xmm13 = xmm12[1],xmm13[1]
     629:      	movups	xmmword ptr [rdx + r9 + 0xd8], xmm13
     632:      	movapd	xmm0, xmm14
     637:      	unpcklpd	xmm0, xmm15             # xmm0 = xmm0[0],xmm15[0]
     63c:      	movupd	xmmword ptr [rdx + r9 + 0x68], xmm0
     643:      	movhlps	xmm15, xmm14            # xmm15 = xmm14[1],xmm15[1]
     647:      	movups	xmmword ptr [rdx + r9 + 0xe8], xmm15
     650:      	movapd	xmm0, xmm2
     654:      	movsd	xmm0, xmm1              # xmm0 = xmm1[0],xmm0[1]
     658:      	movupd	xmmword ptr [rdx + r9 + 0x78], xmm0
     65f:      	movhpd	qword ptr [rdx + r9 + 0xf8], xmm1
     669:      	add	r9, 0x100
     670:      	add	r10, -0x2
     674:      	jne	0x2d0 <mag_normalized_vec2d8_independent+0x2d0>
     67a:      	cmp	r8, rax
     67d:      	je	0x26e <mag_normalized_vec2d8_independent+0x26e>
     683:      	jmp	0x82 <mag_normalized_vec2d8_independent+0x82>
0000000000000000 <mag_normalized_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <mag_normalized_vec2d_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x34 <mag_normalized_vec2d_dependent+0x34>
       b:      	movsd	xmm2, qword ptr [rip]   # 0x13 <mag_normalized_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xe8 <mag_normalized_vec2d_dependent+0xe8>
      1f:      	jmp	0x126 <mag_normalized_vec2d_dependent+0x126>
      24:      	xorps	xmm1, xmm1
      27:      	xorps	xmm0, xmm0
      2a:      	movsd	qword ptr [rdx], xmm1
      2e:      	movsd	qword ptr [rdx + 0x8], xmm0
      33:      	ret
      34:      	mov	r9, r8
      37:      	and	r9, -0x2
      3b:      	lea	r10, [rcx + 0x18]
      3f:      	movsd	xmm1, qword ptr [rip]   # 0x47 <mag_normalized_vec2d_dependent+0x47>
		0000000000000043:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      47:      	xor	eax, eax
      49:      	movsd	xmm2, qword ptr [rip]   # 0x51 <mag_normalized_vec2d_dependent+0x51>
		000000000000004d:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      51:      	movsd	xmm3, qword ptr [rip]   # 0x59 <mag_normalized_vec2d_dependent+0x59>
		0000000000000055:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      59:      	nop	dword ptr [rax]
      60:      	mulsd	xmm1, xmm2
      64:      	addsd	xmm1, qword ptr [r10 - 0x18]
      6a:      	movapd	xmm4, xmm1
      6e:      	mulsd	xmm4, xmm1
      72:      	movsd	xmm5, qword ptr [r10 - 0x10]
      78:      	movsd	xmm0, qword ptr [r10]
      7d:      	mulsd	xmm5, xmm5
      81:      	addsd	xmm5, xmm4
      85:      	xorps	xmm4, xmm4
      88:      	sqrtsd	xmm4, xmm5
      8c:      	movapd	xmm5, xmm3
      90:      	divsd	xmm5, xmm4
      94:      	mulsd	xmm5, xmm1
      98:      	mulsd	xmm5, xmm2
      9c:      	addsd	xmm5, qword ptr [r10 - 0x8]
      a2:      	movapd	xmm1, xmm5
      a6:      	mulsd	xmm5, xmm5
      aa:      	movapd	xmm4, xmm0
      ae:      	mulsd	xmm4, xmm0
      b2:      	addsd	xmm4, xmm5
      b6:      	xorps	xmm5, xmm5
      b9:      	sqrtsd	xmm5, xmm4
      bd:      	movapd	xmm4, xmm3
      c1:      	divsd	xmm4, xmm5
      c5:      	mulsd	xmm1, xmm4
      c9:      	add	rax, 0x2
      cd:      	add	r10, 0x20
      d1:      	cmp	r9, rax
      d4:      	jne	0x60 <mag_normalized_vec2d_dependent+0x60>
      d6:      	movsd	xmm2, qword ptr [rip]   # 0xde <mag_normalized_vec2d_dependent+0xde>
		00000000000000da:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      de:      	mulsd	xmm2, xmm1
      e2:      	test	r8b, 0x1
      e6:      	je	0x126 <mag_normalized_vec2d_dependent+0x126>
      e8:      	shl	rax, 0x4
      ec:      	movsd	xmm0, qword ptr [rcx + rax + 0x8]
      f2:      	addsd	xmm2, qword ptr [rcx + rax]
      f7:      	movapd	xmm1, xmm2
      fb:      	mulsd	xmm1, xmm2
      ff:      	movapd	xmm3, xmm0
     103:      	mulsd	xmm3, xmm0
     107:      	addsd	xmm3, xmm1
     10b:      	xorps	xmm1, xmm1
     10e:      	sqrtsd	xmm1, xmm3
     112:      	movsd	xmm4, qword ptr [rip]   # 0x11a <mag_normalized_vec2d_dependent+0x11a>
		0000000000000116:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     11a:      	divsd	xmm4, xmm1
     11e:      	mulsd	xmm2, xmm4
     122:      	movapd	xmm1, xmm2
     126:      	mulsd	xmm0, xmm4
     12a:      	movsd	qword ptr [rdx], xmm1
     12e:      	movsd	qword ptr [rdx + 0x8], xmm0
     133:      	ret
0000000000000000 <mag_normalized_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x19b <mag_normalized_vec2d_independent+0x19b>
       9:      	cmp	r8, 0x1
       d:      	je	0x33 <mag_normalized_vec2d_independent+0x33>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x4
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0x11b <mag_normalized_vec2d_independent+0x11b>
      33:      	xor	eax, eax
      35:      	mov	r9, rax
      38:      	or	r9, 0x1
      3c:      	test	r8b, 0x1
      40:      	je	0x82 <mag_normalized_vec2d_independent+0x82>
      42:      	shl	rax, 0x4
      46:      	movupd	xmm0, xmmword ptr [rcx + rax]
      4b:      	movapd	xmm1, xmm0
      4f:      	mulpd	xmm1, xmm0
      53:      	movapd	xmm2, xmm1
      57:      	unpckhpd	xmm2, xmm1              # xmm2 = xmm2[1],xmm1[1]
      5b:      	addsd	xmm2, xmm1
      5f:      	xorps	xmm1, xmm1
      62:      	sqrtsd	xmm1, xmm2
      66:      	movsd	xmm2, qword ptr [rip]   # 0x6e <mag_normalized_vec2d_independent+0x6e>
		000000000000006a:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      6e:      	divsd	xmm2, xmm1
      72:      	unpcklpd	xmm2, xmm2              # xmm2 = xmm2[0,0]
      76:      	mulpd	xmm2, xmm0
      7a:      	movupd	xmmword ptr [rdx + rax], xmm2
      7f:      	mov	rax, r9
      82:      	cmp	r8, r9
      85:      	je	0x19b <mag_normalized_vec2d_independent+0x19b>
      8b:      	sub	r8, rax
      8e:      	shl	rax, 0x4
      92:      	add	rax, 0x10
      96:      	movsd	xmm0, qword ptr [rip]   # 0x9e <mag_normalized_vec2d_independent+0x9e>
		000000000000009a:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      9e:      	nop
      a0:      	movupd	xmm1, xmmword ptr [rcx + rax - 0x10]
      a6:      	movapd	xmm2, xmm1
      aa:      	mulpd	xmm2, xmm1
      ae:      	movapd	xmm3, xmm2
      b2:      	unpckhpd	xmm3, xmm2              # xmm3 = xmm3[1],xmm2[1]
      b6:      	addsd	xmm3, xmm2
      ba:      	xorps	xmm2, xmm2
      bd:      	sqrtsd	xmm2, xmm3
      c1:      	movapd	xmm3, xmm0
      c5:      	divsd	xmm3, xmm2
      c9:      	unpcklpd	xmm3, xmm3              # xmm3 = xmm3[0,0]
      cd:      	mulpd	xmm3, xmm1
      d1:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm3
      d7:      	movupd	xmm1, xmmword ptr [rcx + rax]
      dc:      	movapd	xmm2, xmm1
      e0:      	mulpd	xmm2, xmm1
      e4:      	movapd	xmm3, xmm2
      e8:      	unpckhpd	xmm3, xmm2              # xmm3 = xmm3[1],xmm2[1]
      ec:      	addsd	xmm3, xmm2
      f0:      	xorps	xmm2, xmm2
      f3:      	sqrtsd	xmm2, xmm3
      f7:      	movapd	xmm3, xmm0
      fb:      	divsd	xmm3, xmm2
      ff:      	unpcklpd	xmm3, xmm3              # xmm3 = xmm3[0,0]
     103:      	mulpd	xmm3, xmm1
     107:      	movupd	xmmword ptr [rdx + rax], xmm3
     10c:      	add	rax, 0x20
     110:      	add	r8, -0x2
     114:      	jne	0xa0 <mag_normalized_vec2d_independent+0xa0>
     116:      	jmp	0x19b <mag_normalized_vec2d_independent+0x19b>
     11b:      	mov	rax, r8
     11e:      	and	rax, -0x2
     122:      	xor	r9d, r9d
     125:      	movapd	xmm0, xmmword ptr [rip] # 0x12d <mag_normalized_vec2d_independent+0x12d>
		0000000000000129:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
     12d:      	mov	r10, rax
     130:      	movupd	xmm1, xmmword ptr [rcx + r9]
     136:      	movupd	xmm2, xmmword ptr [rcx + r9 + 0x10]
     13d:      	movapd	xmm3, xmm1
     141:      	unpcklpd	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0]
     145:      	unpckhpd	xmm1, xmm2              # xmm1 = xmm1[1],xmm2[1]
     149:      	movapd	xmm2, xmm3
     14d:      	mulpd	xmm2, xmm3
     151:      	movapd	xmm4, xmm1
     155:      	mulpd	xmm4, xmm1
     159:      	addpd	xmm4, xmm2
     15d:      	sqrtpd	xmm2, xmm4
     161:      	movapd	xmm4, xmm0
     165:      	divpd	xmm4, xmm2
     169:      	mulpd	xmm3, xmm4
     16d:      	mulpd	xmm4, xmm1
     171:      	movapd	xmm1, xmm3
     175:      	unpcklpd	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0]
     179:      	movhlps	xmm4, xmm3              # xmm4 = xmm3[1],xmm4[1]
     17c:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm4
     182:      	movupd	xmmword ptr [rdx + r9], xmm1
     188:      	add	r9, 0x20
     18c:      	add	r10, -0x2
     190:      	jne	0x130 <mag_normalized_vec2d_independent+0x130>
     192:      	cmp	r8, rax
     195:      	jne	0x35 <mag_normalized_vec2d_independent+0x35>
     19b:      	ret
0000000000000000 <mag_normalized_vec2f4_independent>:
       0:      	sub	rsp, 0x48
       4:      	movaps	xmmword ptr [rsp + 0x30], xmm9
       a:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      10:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      15:      	movaps	xmmword ptr [rsp], xmm6
      19:      	test	r8, r8
      1c:      	je	0xd3 <mag_normalized_vec2f4_independent+0xd3>
      22:      	cmp	r8, 0x1
      26:      	je	0x4c <mag_normalized_vec2f4_independent+0x4c>
      28:      	mov	rax, r8
      2b:      	shl	rax, 0x5
      2f:      	lea	r9, [rdx + rax]
      33:      	add	rax, rcx
      36:      	cmp	rdx, rax
      39:      	setb	al
      3c:      	cmp	rcx, r9
      3f:      	setb	r9b
      43:      	test	al, r9b
      46:      	je	0xed <mag_normalized_vec2f4_independent+0xed>
      4c:      	xor	eax, eax
      4e:      	sub	r8, rax
      51:      	shl	rax, 0x5
      55:      	or	rax, 0x10
      59:      	movaps	xmm0, xmmword ptr [rip] # 0x60 <mag_normalized_vec2f4_independent+0x60>
		000000000000005c:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
      60:      	movdqu	xmm2, xmmword ptr [rcx + rax - 0x10]
      66:      	movdqu	xmm1, xmmword ptr [rcx + rax]
      6b:      	pshufd	xmm3, xmm2, 0xe8        # xmm3 = xmm2[0,2,2,3]
      70:      	movdqa	xmm4, xmm2
      74:      	psrlq	xmm4, 0x20
      79:      	pshufd	xmm4, xmm4, 0xe8        # xmm4 = xmm4[0,2,2,3]
      7e:      	mulps	xmm3, xmm3
      81:      	mulps	xmm4, xmm4
      84:      	addps	xmm4, xmm3
      87:      	sqrtps	xmm3, xmm4
      8a:      	unpcklps	xmm3, xmm3              # xmm3 = xmm3[0,0,1,1]
      8d:      	movaps	xmm4, xmm0
      90:      	divps	xmm4, xmm3
      93:      	mulps	xmm4, xmm2
      96:      	pshufd	xmm2, xmm1, 0xe8        # xmm2 = xmm1[0,2,2,3]
      9b:      	movdqa	xmm3, xmm1
      9f:      	psrlq	xmm3, 0x20
      a4:      	pshufd	xmm3, xmm3, 0xe8        # xmm3 = xmm3[0,2,2,3]
      a9:      	mulps	xmm2, xmm2
      ac:      	mulps	xmm3, xmm3
      af:      	addps	xmm3, xmm2
      b2:      	sqrtps	xmm2, xmm3
      b5:      	unpcklps	xmm2, xmm2              # xmm2 = xmm2[0,0,1,1]
      b8:      	movaps	xmm3, xmm0
      bb:      	divps	xmm3, xmm2
      be:      	mulps	xmm3, xmm1
      c1:      	movups	xmmword ptr [rdx + rax - 0x10], xmm4
      c6:      	movups	xmmword ptr [rdx + rax], xmm3
      ca:      	add	rax, 0x20
      ce:      	dec	r8
      d1:      	jne	0x60 <mag_normalized_vec2f4_independent+0x60>
      d3:      	movaps	xmm6, xmmword ptr [rsp]
      d7:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      dc:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
      e2:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
      e8:      	add	rsp, 0x48
      ec:      	ret
      ed:      	mov	rax, r8
      f0:      	and	rax, -0x2
      f4:      	xor	r9d, r9d
      f7:      	movaps	xmm0, xmmword ptr [rip] # 0xfe <mag_normalized_vec2f4_independent+0xfe>
		00000000000000fa:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
      fe:      	mov	r10, rax
     101:      	nop	word ptr cs:[rax + rax]
     110:      	movq	xmm1, qword ptr [rcx + r9 + 0x20]
     117:      	movq	xmm2, qword ptr [rcx + r9]
     11d:      	punpcklqdq	xmm2, xmm1      # xmm2 = xmm2[0],xmm1[0]
     121:      	pshufd	xmm1, xmm2, 0xe8        # xmm1 = xmm2[0,2,2,3]
     126:      	psrlq	xmm2, 0x20
     12b:      	pshufd	xmm3, xmm2, 0xe8        # xmm3 = xmm2[0,2,2,3]
     130:      	movdqa	xmm2, xmm1
     134:      	mulps	xmm2, xmm1
     137:      	punpcklqdq	xmm1, xmm3      # xmm1 = xmm1[0],xmm3[0]
     13b:      	mulps	xmm3, xmm3
     13e:      	addps	xmm3, xmm2
     141:      	sqrtps	xmm3, xmm3
     144:      	movq	xmm2, qword ptr [rcx + r9 + 0x28]
     14b:      	movq	xmm4, qword ptr [rcx + r9 + 0x8]
     152:      	punpcklqdq	xmm4, xmm2      # xmm4 = xmm4[0],xmm2[0]
     156:      	pshufd	xmm2, xmm4, 0xe8        # xmm2 = xmm4[0,2,2,3]
     15b:      	psrlq	xmm4, 0x20
     160:      	pshufd	xmm4, xmm4, 0xe8        # xmm4 = xmm4[0,2,2,3]
     165:      	movdqa	xmm5, xmm2
     169:      	mulps	xmm5, xmm2
     16c:      	punpcklqdq	xmm2, xmm4      # xmm2 = xmm2[0],xmm4[0]
     170:      	mulps	xmm4, xmm4
     173:      	addps	xmm4, xmm5
     176:      	sqrtps	xmm5, xmm4
     179:      	movq	xmm4, qword ptr [rcx + r9 + 0x30]
     180:      	movq	xmm6, qword ptr [rcx + r9 + 0x10]
     187:      	punpcklqdq	xmm6, xmm4      # xmm6 = xmm6[0],xmm4[0]
     18b:      	pshufd	xmm4, xmm6, 0xe8        # xmm4 = xmm6[0,2,2,3]
     190:      	psrlq	xmm6, 0x20
     195:      	pshufd	xmm6, xmm6, 0xe8        # xmm6 = xmm6[0,2,2,3]
     19a:      	movdqa	xmm7, xmm4
     19e:      	mulps	xmm7, xmm4
     1a1:      	punpcklqdq	xmm4, xmm6      # xmm4 = xmm4[0],xmm6[0]
     1a5:      	mulps	xmm6, xmm6
     1a8:      	addps	xmm6, xmm7
     1ab:      	sqrtps	xmm7, xmm6
     1ae:      	movq	xmm6, qword ptr [rcx + r9 + 0x38]
     1b5:      	movq	xmm8, qword ptr [rcx + r9 + 0x18]
     1bc:      	punpcklqdq	xmm8, xmm6      # xmm8 = xmm8[0],xmm6[0]
     1c1:      	pshufd	xmm6, xmm8, 0xe8        # xmm6 = xmm8[0,2,2,3]
     1c7:      	psrlq	xmm8, 0x20
     1cd:      	pshufd	xmm8, xmm8, 0xe8        # xmm8 = xmm8[0,2,2,3]
     1d3:      	movdqa	xmm9, xmm6
     1d8:      	mulps	xmm9, xmm6
     1dc:      	punpcklqdq	xmm6, xmm8      # xmm6 = xmm6[0],xmm8[0]
     1e1:      	mulps	xmm8, xmm8
     1e5:      	addps	xmm8, xmm9
     1e9:      	sqrtps	xmm8, xmm8
     1ed:      	movlhps	xmm3, xmm3              # xmm3 = xmm3[0,0]
     1f0:      	movaps	xmm9, xmm0
     1f4:      	divps	xmm9, xmm3
     1f8:      	mulps	xmm1, xmm9
     1fc:      	movlhps	xmm5, xmm5              # xmm5 = xmm5[0,0]
     1ff:      	movaps	xmm3, xmm0
     202:      	divps	xmm3, xmm5
     205:      	mulps	xmm2, xmm3
     208:      	movlhps	xmm7, xmm7              # xmm7 = xmm7[0,0]
     20b:      	movaps	xmm3, xmm0
     20e:      	divps	xmm3, xmm7
     211:      	mulps	xmm4, xmm3
     214:      	movlhps	xmm8, xmm8              # xmm8 = xmm8[0,0]
     218:      	movaps	xmm3, xmm0
     21b:      	divps	xmm3, xmm8
     21f:      	mulps	xmm6, xmm3
     222:      	movaps	xmm3, xmm1
     225:      	shufps	xmm3, xmm2, 0x88        # xmm3 = xmm3[0,2],xmm2[0,2]
     229:      	movaps	xmm5, xmm4
     22c:      	shufps	xmm5, xmm6, 0x88        # xmm5 = xmm5[0,2],xmm6[0,2]
     230:      	shufps	xmm1, xmm2, 0xdd        # xmm1 = xmm1[1,3],xmm2[1,3]
     234:      	shufps	xmm4, xmm6, 0xdd        # xmm4 = xmm4[1,3],xmm6[1,3]
     238:      	movups	xmmword ptr [rdx + r9 + 0x30], xmm4
     23e:      	movups	xmmword ptr [rdx + r9 + 0x20], xmm1
     244:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm5
     24a:      	movups	xmmword ptr [rdx + r9], xmm3
     24f:      	add	r9, 0x40
     253:      	add	r10, -0x2
     257:      	jne	0x110 <mag_normalized_vec2f4_independent+0x110>
     25d:      	cmp	r8, rax
     260:      	je	0xd3 <mag_normalized_vec2f4_independent+0xd3>
     266:      	jmp	0x4e <mag_normalized_vec2f4_independent+0x4e>
0000000000000000 <mag_normalized_vec2f8_independent>:
       0:      	sub	rsp, 0xe8
       7:      	movaps	xmmword ptr [rsp + 0xd0], xmm15
      10:      	movaps	xmmword ptr [rsp + 0xc0], xmm14
      19:      	movaps	xmmword ptr [rsp + 0xb0], xmm13
      22:      	movaps	xmmword ptr [rsp + 0xa0], xmm12
      2b:      	movaps	xmmword ptr [rsp + 0x90], xmm11
      34:      	movaps	xmmword ptr [rsp + 0x80], xmm10
      3d:      	movaps	xmmword ptr [rsp + 0x70], xmm9
      43:      	movaps	xmmword ptr [rsp + 0x60], xmm8
      49:      	movaps	xmmword ptr [rsp + 0x50], xmm7
      4e:      	movaps	xmmword ptr [rsp + 0x40], xmm6
      53:      	test	r8, r8
      56:      	je	0x183 <mag_normalized_vec2f8_independent+0x183>
      5c:      	cmp	r8, 0x1
      60:      	je	0x86 <mag_normalized_vec2f8_independent+0x86>
      62:      	mov	rax, r8
      65:      	shl	rax, 0x6
      69:      	lea	r9, [rdx + rax]
      6d:      	add	rax, rcx
      70:      	cmp	rdx, rax
      73:      	setb	al
      76:      	cmp	rcx, r9
      79:      	setb	r9b
      7d:      	test	al, r9b
      80:      	je	0x1d7 <mag_normalized_vec2f8_independent+0x1d7>
      86:      	xor	eax, eax
      88:      	sub	r8, rax
      8b:      	shl	rax, 0x6
      8f:      	or	rax, 0x30
      93:      	movaps	xmm0, xmmword ptr [rip] # 0x9a <mag_normalized_vec2f8_independent+0x9a>
		0000000000000096:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
      9a:      	nop	word ptr [rax + rax]
      a0:      	movdqu	xmm4, xmmword ptr [rcx + rax - 0x30]
      a6:      	movdqu	xmm5, xmmword ptr [rcx + rax - 0x20]
      ac:      	movdqu	xmm3, xmmword ptr [rcx + rax - 0x10]
      b2:      	movdqu	xmm1, xmmword ptr [rcx + rax]
      b7:      	pshufd	xmm2, xmm4, 0xe8        # xmm2 = xmm4[0,2,2,3]
      bc:      	movdqa	xmm6, xmm4
      c0:      	psrlq	xmm6, 0x20
      c5:      	pshufd	xmm6, xmm6, 0xe8        # xmm6 = xmm6[0,2,2,3]
      ca:      	mulps	xmm2, xmm2
      cd:      	mulps	xmm6, xmm6
      d0:      	addps	xmm6, xmm2
      d3:      	sqrtps	xmm6, xmm6
      d6:      	unpcklps	xmm6, xmm6              # xmm6 = xmm6[0,0,1,1]
      d9:      	movaps	xmm2, xmm0
      dc:      	divps	xmm2, xmm6
      df:      	mulps	xmm2, xmm4
      e2:      	pshufd	xmm4, xmm5, 0xe8        # xmm4 = xmm5[0,2,2,3]
      e7:      	movdqa	xmm6, xmm5
      eb:      	psrlq	xmm6, 0x20
      f0:      	pshufd	xmm6, xmm6, 0xe8        # xmm6 = xmm6[0,2,2,3]
      f5:      	mulps	xmm4, xmm4
      f8:      	mulps	xmm6, xmm6
      fb:      	addps	xmm6, xmm4
      fe:      	sqrtps	xmm6, xmm6
     101:      	unpcklps	xmm6, xmm6              # xmm6 = xmm6[0,0,1,1]
     104:      	movaps	xmm4, xmm0
     107:      	divps	xmm4, xmm6
     10a:      	mulps	xmm4, xmm5
     10d:      	pshufd	xmm5, xmm3, 0xe8        # xmm5 = xmm3[0,2,2,3]
     112:      	movdqa	xmm6, xmm3
     116:      	psrlq	xmm6, 0x20
     11b:      	pshufd	xmm6, xmm6, 0xe8        # xmm6 = xmm6[0,2,2,3]
     120:      	mulps	xmm5, xmm5
     123:      	mulps	xmm6, xmm6
     126:      	addps	xmm6, xmm5
     129:      	sqrtps	xmm5, xmm6
     12c:      	unpcklps	xmm5, xmm5              # xmm5 = xmm5[0,0,1,1]
     12f:      	movaps	xmm6, xmm0
     132:      	divps	xmm6, xmm5
     135:      	mulps	xmm6, xmm3
     138:      	pshufd	xmm3, xmm1, 0xe8        # xmm3 = xmm1[0,2,2,3]
     13d:      	movdqa	xmm5, xmm1
     141:      	psrlq	xmm5, 0x20
     146:      	pshufd	xmm5, xmm5, 0xe8        # xmm5 = xmm5[0,2,2,3]
     14b:      	mulps	xmm3, xmm3
     14e:      	mulps	xmm5, xmm5
     151:      	addps	xmm5, xmm3
     154:      	sqrtps	xmm3, xmm5
     157:      	unpcklps	xmm3, xmm3              # xmm3 = xmm3[0,0,1,1]
     15a:      	movaps	xmm5, xmm0
     15d:      	divps	xmm5, xmm3
     160:      	mulps	xmm5, xmm1
     163:      	movups	xmmword ptr [rdx + rax - 0x30], xmm2
     168:      	movups	xmmword ptr [rdx + rax - 0x20], xmm4
     16d:      	movups	xmmword ptr [rdx + rax - 0x10], xmm6
     172:      	movups	xmmword ptr [rdx + rax], xmm5
     176:      	add	rax, 0x40
     17a:      	dec	r8
     17d:      	jne	0xa0 <mag_normalized_vec2f8_independent+0xa0>
     183:      	movaps	xmm6, xmmword ptr [rsp + 0x40]
     188:      	movaps	xmm7, xmmword ptr [rsp + 0x50]
     18d:      	movaps	xmm8, xmmword ptr [rsp + 0x60]
     193:      	movaps	xmm9, xmmword ptr [rsp + 0x70]
     199:      	movaps	xmm10, xmmword ptr [rsp + 0x80]
     1a2:      	movaps	xmm11, xmmword ptr [rsp + 0x90]
     1ab:      	movaps	xmm12, xmmword ptr [rsp + 0xa0]
     1b4:      	movaps	xmm13, xmmword ptr [rsp + 0xb0]
     1bd:      	movaps	xmm14, xmmword ptr [rsp + 0xc0]
     1c6:      	movaps	xmm15, xmmword ptr [rsp + 0xd0]
     1cf:      	add	rsp, 0xe8
     1d6:      	ret
     1d7:      	mov	rax, r8
     1da:      	and	rax, -0x2
     1de:      	xor	r9d, r9d
     1e1:      	mov	r10, rax
     1e4:      	nop	word ptr cs:[rax + rax]
     1f0:      	movq	xmm0, qword ptr [rcx + r9 + 0x40]
     1f7:      	movq	xmm2, qword ptr [rcx + r9]
     1fd:      	punpcklqdq	xmm2, xmm0      # xmm2 = xmm2[0],xmm0[0]
     201:      	pshufd	xmm4, xmm2, 0xe8        # xmm4 = xmm2[0,2,2,3]
     206:      	psrlq	xmm2, 0x20
     20b:      	pshufd	xmm0, xmm2, 0xe8        # xmm0 = xmm2[0,2,2,3]
     210:      	movdqa	xmm2, xmm4
     214:      	mulps	xmm2, xmm4
     217:      	movdqa	xmm3, xmm0
     21b:      	mulps	xmm3, xmm0
     21e:      	addps	xmm3, xmm2
     221:      	sqrtps	xmm3, xmm3
     224:      	movaps	xmm2, xmmword ptr [rip] # 0x22b <mag_normalized_vec2f8_independent+0x22b>
		0000000000000227:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000003f8000003f800000
     22b:      	movaps	xmm1, xmm2
     22e:      	divps	xmm1, xmm3
     231:      	mulps	xmm4, xmm1
     234:      	movaps	xmmword ptr [rsp + 0x20], xmm4
     239:      	mulps	xmm1, xmm0
     23c:      	movaps	xmmword ptr [rsp + 0x30], xmm1
     241:      	movq	xmm0, qword ptr [rcx + r9 + 0x48]
     248:      	movq	xmm4, qword ptr [rcx + r9 + 0x8]
     24f:      	punpcklqdq	xmm4, xmm0      # xmm4 = xmm4[0],xmm0[0]
     253:      	pshufd	xmm1, xmm4, 0xe8        # xmm1 = xmm4[0,2,2,3]
     258:      	psrlq	xmm4, 0x20
     25d:      	pshufd	xmm0, xmm4, 0xe8        # xmm0 = xmm4[0,2,2,3]
     262:      	movdqa	xmm4, xmm1
     266:      	mulps	xmm4, xmm1
     269:      	movdqa	xmm5, xmm0
     26d:      	mulps	xmm5, xmm0
     270:      	addps	xmm5, xmm4
     273:      	sqrtps	xmm5, xmm5
     276:      	movaps	xmm3, xmm2
     279:      	divps	xmm3, xmm5
     27c:      	mulps	xmm1, xmm3
     27f:      	movaps	xmm5, xmm1
     282:      	mulps	xmm3, xmm0
     285:      	movq	xmm0, qword ptr [rcx + r9 + 0x50]
     28c:      	movq	xmm6, qword ptr [rcx + r9 + 0x10]
     293:      	punpcklqdq	xmm6, xmm0      # xmm6 = xmm6[0],xmm0[0]
     297:      	pshufd	xmm1, xmm6, 0xe8        # xmm1 = xmm6[0,2,2,3]
     29c:      	psrlq	xmm6, 0x20
     2a1:      	pshufd	xmm0, xmm6, 0xe8        # xmm0 = xmm6[0,2,2,3]
     2a6:      	movdqa	xmm6, xmm1
     2aa:      	mulps	xmm6, xmm1
     2ad:      	movdqa	xmm7, xmm0
     2b1:      	mulps	xmm7, xmm0
     2b4:      	addps	xmm7, xmm6
     2b7:      	sqrtps	xmm6, xmm7
     2ba:      	movaps	xmm7, xmm2
     2bd:      	movaps	xmm4, xmm2
     2c0:      	divps	xmm7, xmm6
     2c3:      	mulps	xmm1, xmm7
     2c6:      	movaps	xmmword ptr [rsp + 0x10], xmm1
     2cb:      	mulps	xmm7, xmm0
     2ce:      	movq	xmm0, qword ptr [rcx + r9 + 0x58]
     2d5:      	movq	xmm8, qword ptr [rcx + r9 + 0x18]
     2dc:      	punpcklqdq	xmm8, xmm0      # xmm8 = xmm8[0],xmm0[0]
     2e1:      	pshufd	xmm1, xmm8, 0xe8        # xmm1 = xmm8[0,2,2,3]
     2e7:      	psrlq	xmm8, 0x20
     2ed:      	pshufd	xmm0, xmm8, 0xe8        # xmm0 = xmm8[0,2,2,3]
     2f3:      	movdqa	xmm8, xmm1
     2f8:      	mulps	xmm8, xmm1
     2fc:      	movdqa	xmm9, xmm0
     301:      	mulps	xmm9, xmm0
     305:      	addps	xmm9, xmm8
     309:      	sqrtps	xmm9, xmm9
     30d:      	movaps	xmm8, xmm2
     311:      	divps	xmm8, xmm9
     315:      	mulps	xmm1, xmm8
     319:      	movaps	xmmword ptr [rsp], xmm1
     31d:      	mulps	xmm8, xmm0
     321:      	movq	xmm0, qword ptr [rcx + r9 + 0x60]
     328:      	movq	xmm10, qword ptr [rcx + r9 + 0x20]
     32f:      	punpcklqdq	xmm10, xmm0     # xmm10 = xmm10[0],xmm0[0]
     334:      	pshufd	xmm9, xmm10, 0xe8       # xmm9 = xmm10[0,2,2,3]
     33a:      	psrlq	xmm10, 0x20
     340:      	pshufd	xmm0, xmm10, 0xe8       # xmm0 = xmm10[0,2,2,3]
     346:      	movdqa	xmm10, xmm9
     34b:      	mulps	xmm10, xmm9
     34f:      	movdqa	xmm11, xmm0
     354:      	mulps	xmm11, xmm0
     358:      	addps	xmm11, xmm10
     35c:      	sqrtps	xmm11, xmm11
     360:      	movaps	xmm10, xmm2
     364:      	divps	xmm10, xmm11
     368:      	mulps	xmm9, xmm10
     36c:      	mulps	xmm10, xmm0
     370:      	movq	xmm0, qword ptr [rcx + r9 + 0x68]
     377:      	movq	xmm12, qword ptr [rcx + r9 + 0x28]
     37e:      	punpcklqdq	xmm12, xmm0     # xmm12 = xmm12[0],xmm0[0]
     383:      	pshufd	xmm11, xmm12, 0xe8      # xmm11 = xmm12[0,2,2,3]
     389:      	psrlq	xmm12, 0x20
     38f:      	pshufd	xmm0, xmm12, 0xe8       # xmm0 = xmm12[0,2,2,3]
     395:      	movdqa	xmm12, xmm11
     39a:      	mulps	xmm12, xmm11
     39e:      	movdqa	xmm13, xmm0
     3a3:      	mulps	xmm13, xmm0
     3a7:      	addps	xmm13, xmm12
     3ab:      	sqrtps	xmm13, xmm13
     3af:      	movaps	xmm12, xmm2
     3b3:      	divps	xmm12, xmm13
     3b7:      	mulps	xmm11, xmm12
     3bb:      	mulps	xmm12, xmm0
     3bf:      	movq	xmm0, qword ptr [rcx + r9 + 0x70]
     3c6:      	movq	xmm14, qword ptr [rcx + r9 + 0x30]
     3cd:      	punpcklqdq	xmm14, xmm0     # xmm14 = xmm14[0],xmm0[0]
     3d2:      	pshufd	xmm13, xmm14, 0xe8      # xmm13 = xmm14[0,2,2,3]
     3d8:      	psrlq	xmm14, 0x20
     3de:      	pshufd	xmm0, xmm14, 0xe8       # xmm0 = xmm14[0,2,2,3]
     3e4:      	movdqa	xmm14, xmm13
     3e9:      	mulps	xmm14, xmm13
     3ed:      	movdqa	xmm15, xmm0
     3f2:      	mulps	xmm15, xmm0
     3f6:      	addps	xmm15, xmm14
     3fa:      	sqrtps	xmm15, xmm15
     3fe:      	movaps	xmm14, xmm2
     402:      	divps	xmm14, xmm15
     406:      	mulps	xmm13, xmm14
     40a:      	mulps	xmm14, xmm0
     40e:      	movq	xmm15, qword ptr [rcx + r9 + 0x78]
     415:      	movq	xmm0, qword ptr [rcx + r9 + 0x38]
     41c:      	punpcklqdq	xmm0, xmm15     # xmm0 = xmm0[0],xmm15[0]
     421:      	pshufd	xmm15, xmm0, 0xe8       # xmm15 = xmm0[0,2,2,3]
     427:      	psrlq	xmm0, 0x20
     42c:      	pshufd	xmm2, xmm0, 0xe8        # xmm2 = xmm0[0,2,2,3]
     431:      	movdqa	xmm0, xmm15
     436:      	mulps	xmm0, xmm15
     43a:      	movdqa	xmm1, xmm2
     43e:      	mulps	xmm1, xmm2
     441:      	addps	xmm1, xmm0
     444:      	sqrtps	xmm1, xmm1
     447:      	movaps	xmm0, xmm4
     44a:      	divps	xmm0, xmm1
     44d:      	mulps	xmm15, xmm0
     451:      	mulps	xmm0, xmm2
     454:      	movaps	xmm6, xmm5
     457:      	movaps	xmm1, xmm5
     45a:      	movaps	xmm5, xmm3
     45d:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
     460:      	movaps	xmm4, xmmword ptr [rsp + 0x20]
     465:      	movaps	xmm2, xmm4
     468:      	movaps	xmm3, xmmword ptr [rsp + 0x30]
     46d:      	movlhps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0]
     470:      	shufps	xmm2, xmm1, 0x88        # xmm2 = xmm2[0,2],xmm1[0,2]
     474:      	movups	xmmword ptr [rdx + r9], xmm2
     479:      	shufps	xmm3, xmm4, 0x11        # xmm3 = xmm3[1,0],xmm4[1,0]
     47d:      	shufps	xmm5, xmm6, 0x11        # xmm5 = xmm5[1,0],xmm6[1,0]
     481:      	shufps	xmm3, xmm5, 0x22        # xmm3 = xmm3[2,0],xmm5[2,0]
     485:      	movups	xmmword ptr [rdx + r9 + 0x40], xmm3
     48b:      	movaps	xmm4, xmmword ptr [rsp]
     48f:      	movaps	xmm1, xmm4
     492:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
     496:      	movaps	xmm3, xmmword ptr [rsp + 0x10]
     49b:      	movaps	xmm2, xmm3
     49e:      	movlhps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0]
     4a1:      	shufps	xmm2, xmm1, 0x88        # xmm2 = xmm2[0,2],xmm1[0,2]
     4a5:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm2
     4ab:      	shufps	xmm7, xmm3, 0x11        # xmm7 = xmm7[1,0],xmm3[1,0]
     4af:      	shufps	xmm8, xmm4, 0x11        # xmm8 = xmm8[1,0],xmm4[1,0]
     4b4:      	shufps	xmm7, xmm8, 0x22        # xmm7 = xmm7[2,0],xmm8[2,0]
     4b9:      	movups	xmmword ptr [rdx + r9 + 0x50], xmm7
     4bf:      	movaps	xmm1, xmm11
     4c3:      	movlhps	xmm1, xmm12             # xmm1 = xmm1[0],xmm12[0]
     4c7:      	movaps	xmm2, xmm9
     4cb:      	movlhps	xmm2, xmm10             # xmm2 = xmm2[0],xmm10[0]
     4cf:      	shufps	xmm2, xmm1, 0x88        # xmm2 = xmm2[0,2],xmm1[0,2]
     4d3:      	movups	xmmword ptr [rdx + r9 + 0x20], xmm2
     4d9:      	shufps	xmm10, xmm9, 0x11       # xmm10 = xmm10[1,0],xmm9[1,0]
     4de:      	shufps	xmm12, xmm11, 0x11      # xmm12 = xmm12[1,0],xmm11[1,0]
     4e3:      	shufps	xmm10, xmm12, 0x22      # xmm10 = xmm10[2,0],xmm12[2,0]
     4e8:      	movups	xmmword ptr [rdx + r9 + 0x60], xmm10
     4ee:      	movaps	xmm1, xmm15
     4f2:      	movlhps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0]
     4f5:      	movaps	xmm2, xmm13
     4f9:      	movlhps	xmm2, xmm14             # xmm2 = xmm2[0],xmm14[0]
     4fd:      	shufps	xmm2, xmm1, 0x88        # xmm2 = xmm2[0,2],xmm1[0,2]
     501:      	movups	xmmword ptr [rdx + r9 + 0x30], xmm2
     507:      	shufps	xmm14, xmm13, 0x11      # xmm14 = xmm14[1,0],xmm13[1,0]
     50c:      	shufps	xmm0, xmm15, 0x11       # xmm0 = xmm0[1,0],xmm15[1,0]
     511:      	shufps	xmm14, xmm0, 0x22       # xmm14 = xmm14[2,0],xmm0[2,0]
     516:      	movups	xmmword ptr [rdx + r9 + 0x70], xmm14
     51c:      	sub	r9, -0x80
     520:      	add	r10, -0x2
     524:      	jne	0x1f0 <mag_normalized_vec2f8_independent+0x1f0>
     52a:      	cmp	r8, rax
     52d:      	je	0x183 <mag_normalized_vec2f8_independent+0x183>
     533:      	jmp	0x88 <mag_normalized_vec2f8_independent+0x88>
0000000000000000 <mag_normalized_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <mag_normalized_vec2f_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x2b <mag_normalized_vec2f_dependent+0x2b>
       b:      	movss	xmm2, dword ptr [rip]   # 0x13 <mag_normalized_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3b800000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xcf <mag_normalized_vec2f_dependent+0xcf>
      1f:      	jmp	0x106 <mag_normalized_vec2f_dependent+0x106>
      24:      	xorps	xmm1, xmm1
      27:      	movlps	qword ptr [rdx], xmm1
      2a:      	ret
      2b:      	mov	r9, r8
      2e:      	and	r9, -0x2
      32:      	movss	xmm1, dword ptr [rip]   # 0x3a <mag_normalized_vec2f_dependent+0x3a>
		0000000000000036:  IMAGE_REL_AMD64_REL32	__real@3e800000
      3a:      	xor	eax, eax
      3c:      	movss	xmm2, dword ptr [rip]   # 0x44 <mag_normalized_vec2f_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3c800000
      44:      	movss	xmm3, dword ptr [rip]   # 0x4c <mag_normalized_vec2f_dependent+0x4c>
		0000000000000048:  IMAGE_REL_AMD64_REL32	__real@3f800000
      4c:      	nop	dword ptr [rax]
      50:      	mulss	xmm1, xmm2
      54:      	addss	xmm1, dword ptr [rcx + 8*rax]
      59:      	movaps	xmm4, xmm1
      5c:      	mulss	xmm4, xmm1
      60:      	movss	xmm5, dword ptr [rcx + 8*rax + 0x4]
      66:      	movss	xmm0, dword ptr [rcx + 8*rax + 0xc]
      6c:      	mulss	xmm5, xmm5
      70:      	addss	xmm5, xmm4
      74:      	xorps	xmm4, xmm4
      77:      	sqrtss	xmm4, xmm5
      7b:      	movaps	xmm5, xmm3
      7e:      	divss	xmm5, xmm4
      82:      	mulss	xmm5, xmm1
      86:      	mulss	xmm5, xmm2
      8a:      	addss	xmm5, dword ptr [rcx + 8*rax + 0x8]
      90:      	movaps	xmm1, xmm5
      93:      	mulss	xmm5, xmm5
      97:      	movaps	xmm4, xmm0
      9a:      	mulss	xmm4, xmm0
      9e:      	addss	xmm4, xmm5
      a2:      	xorps	xmm5, xmm5
      a5:      	sqrtss	xmm5, xmm4
      a9:      	movaps	xmm4, xmm3
      ac:      	divss	xmm4, xmm5
      b0:      	mulss	xmm1, xmm4
      b4:      	add	rax, 0x2
      b8:      	cmp	r9, rax
      bb:      	jne	0x50 <mag_normalized_vec2f_dependent+0x50>
      bd:      	movss	xmm2, dword ptr [rip]   # 0xc5 <mag_normalized_vec2f_dependent+0xc5>
		00000000000000c1:  IMAGE_REL_AMD64_REL32	__real@3c800000
      c5:      	mulss	xmm2, xmm1
      c9:      	test	r8b, 0x1
      cd:      	je	0x106 <mag_normalized_vec2f_dependent+0x106>
      cf:      	movss	xmm0, dword ptr [rcx + 8*rax + 0x4]
      d5:      	addss	xmm2, dword ptr [rcx + 8*rax]
      da:      	movaps	xmm1, xmm2
      dd:      	mulss	xmm1, xmm2
      e1:      	movaps	xmm3, xmm0
      e4:      	mulss	xmm3, xmm0
      e8:      	addss	xmm3, xmm1
      ec:      	xorps	xmm1, xmm1
      ef:      	sqrtss	xmm1, xmm3
      f3:      	movss	xmm4, dword ptr [rip]   # 0xfb <mag_normalized_vec2f_dependent+0xfb>
		00000000000000f7:  IMAGE_REL_AMD64_REL32	__real@3f800000
      fb:      	divss	xmm4, xmm1
      ff:      	mulss	xmm2, xmm4
     103:      	movaps	xmm1, xmm2
     106:      	mulss	xmm0, xmm4
     10a:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     10d:      	movlps	qword ptr [rdx], xmm1
     110:      	ret
0000000000000000 <mag_normalized_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x80 <mag_normalized_vec2f_independent+0x80>
       5:      	cmp	r8, 0x1
       9:      	je	0x17 <mag_normalized_vec2f_independent+0x17>
       b:      	mov	rax, rdx
       e:      	sub	rax, rcx
      11:      	cmp	rax, 0x10
      15:      	jae	0x81 <mag_normalized_vec2f_independent+0x81>
      17:      	xor	eax, eax
      19:      	movss	xmm0, dword ptr [rip]   # 0x21 <mag_normalized_vec2f_independent+0x21>
		000000000000001d:  IMAGE_REL_AMD64_REL32	__real@3f800000
      21:      	nop	word ptr cs:[rax + rax]
      30:      	movss	xmm1, dword ptr [rcx + 8*rax]
      35:      	movss	xmm2, dword ptr [rcx + 8*rax + 0x4]
      3b:      	movaps	xmm3, xmm1
      3e:      	mulss	xmm3, xmm1
      42:      	movaps	xmm4, xmm2
      45:      	mulss	xmm4, xmm2
      49:      	addss	xmm4, xmm3
      4d:      	xorps	xmm3, xmm3
      50:      	sqrtss	xmm3, xmm4
      54:      	movaps	xmm4, xmm0
      57:      	divss	xmm4, xmm3
      5b:      	mulss	xmm1, xmm4
      5f:      	mulss	xmm4, xmm2
      63:      	movd	r9d, xmm1
      68:      	movd	r10d, xmm4
      6d:      	shl	r10, 0x20
      71:      	or	r9, r10
      74:      	mov	qword ptr [rdx + 8*rax], r9
      78:      	inc	rax
      7b:      	cmp	r8, rax
      7e:      	jne	0x30 <mag_normalized_vec2f_independent+0x30>
      80:      	ret
      81:      	mov	rax, r8
      84:      	and	rax, -0x2
      88:      	xor	r9d, r9d
      8b:      	movaps	xmm0, xmmword ptr [rip] # 0x92 <mag_normalized_vec2f_independent+0x92>
		000000000000008e:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
      92:      	nop	word ptr cs:[rax + rax]
      a0:      	movdqu	xmm1, xmmword ptr [rcx + 8*r9]
      a6:      	pshufd	xmm2, xmm1, 0xe8        # xmm2 = xmm1[0,2,2,3]
      ab:      	movdqa	xmm3, xmm1
      af:      	psrlq	xmm3, 0x20
      b4:      	pshufd	xmm3, xmm3, 0xe8        # xmm3 = xmm3[0,2,2,3]
      b9:      	mulps	xmm2, xmm2
      bc:      	mulps	xmm3, xmm3
      bf:      	addps	xmm3, xmm2
      c2:      	sqrtps	xmm2, xmm3
      c5:      	unpcklps	xmm2, xmm2              # xmm2 = xmm2[0,0,1,1]
      c8:      	movaps	xmm3, xmm0
      cb:      	divps	xmm3, xmm2
      ce:      	mulps	xmm3, xmm1
      d1:      	movups	xmmword ptr [rdx + 8*r9], xmm3
      d6:      	add	r9, 0x2
      da:      	cmp	rax, r9
      dd:      	jne	0xa0 <mag_normalized_vec2f_independent+0xa0>
      df:      	cmp	r8, rax
      e2:      	je	0x80 <mag_normalized_vec2f_independent+0x80>
      e4:      	jmp	0x19 <mag_normalized_vec2f_independent+0x19>
0000000000000000 <mag_pow_vector_vec2d2_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x78
       9:      	movaps	xmmword ptr [rsp + 0x60], xmm10
       f:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      15:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      1b:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      20:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      25:      	test	r8, r8
      28:      	je	0xcb <mag_pow_vector_vec2d2_independent+0xcb>
      2e:      	mov	rsi, r8
      31:      	mov	rdi, rdx
      34:      	mov	rbx, rcx
      37:      	mov	r14d, 0x18
      3d:      	nop	dword ptr [rax]
      40:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x30]
      47:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0x28]
      4e:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x10]
      55:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x8]
      5c:      	call	0x61 <mag_pow_vector_vec2d2_independent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	pow
      61:      	movaps	xmm8, xmm0
      65:      	movaps	xmm0, xmm7
      68:      	movaps	xmm1, xmm6
      6b:      	call	0x70 <mag_pow_vector_vec2d2_independent+0x70>
		000000000000006c:  IMAGE_REL_AMD64_REL32	pow
      70:      	movaps	xmm6, xmm0
      73:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x20]
      7a:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x18]
      81:      	movsd	xmm0, qword ptr [rbx + 2*r14]
      87:      	movsd	xmm9, qword ptr [rbx + 2*r14 + 0x8]
      8e:      	call	0x93 <mag_pow_vector_vec2d2_independent+0x93>
		000000000000008f:  IMAGE_REL_AMD64_REL32	pow
      93:      	movaps	xmm10, xmm0
      97:      	movaps	xmm0, xmm9
      9b:      	movaps	xmm1, xmm7
      9e:      	call	0xa3 <mag_pow_vector_vec2d2_independent+0xa3>
		000000000000009f:  IMAGE_REL_AMD64_REL32	pow
      a3:      	movsd	qword ptr [rdi + r14 - 0x18], xmm8
      aa:      	movsd	qword ptr [rdi + r14 - 0x10], xmm6
      b1:      	movsd	qword ptr [rdi + r14 - 0x8], xmm10
      b8:      	movsd	qword ptr [rdi + r14], xmm0
      be:      	add	r14, 0x20
      c2:      	dec	rsi
      c5:      	jne	0x40 <mag_pow_vector_vec2d2_independent+0x40>
      cb:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      d0:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      d5:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      db:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
      e1:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
      e7:      	add	rsp, 0x78
      eb:      	pop	rbx
      ec:      	pop	rdi
      ed:      	pop	rsi
      ee:      	pop	r14
      f0:      	ret
0000000000000000 <mag_pow_vector_vec2d4_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0xb8
       c:      	movaps	xmmword ptr [rsp + 0xa0], xmm14
      15:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      1e:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      27:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      2d:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      33:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      39:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      3f:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      44:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      49:      	test	r8, r8
      4c:      	je	0x184 <mag_pow_vector_vec2d4_independent+0x184>
      52:      	mov	rsi, r8
      55:      	mov	rdi, rdx
      58:      	mov	rbx, rcx
      5b:      	mov	r14d, 0x38
      61:      	nop	word ptr cs:[rax + rax]
      70:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x70]
      77:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x68]
      7e:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x30]
      85:      	movsd	xmm8, qword ptr [rbx + 2*r14 - 0x28]
      8c:      	call	0x91 <mag_pow_vector_vec2d4_independent+0x91>
		000000000000008d:  IMAGE_REL_AMD64_REL32	pow
      91:      	movaps	xmm6, xmm0
      94:      	movaps	xmm0, xmm8
      98:      	movaps	xmm1, xmm7
      9b:      	call	0xa0 <mag_pow_vector_vec2d4_independent+0xa0>
		000000000000009c:  IMAGE_REL_AMD64_REL32	pow
      a0:      	movaps	xmm7, xmm0
      a3:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x60]
      aa:      	movsd	xmm9, qword ptr [rbx + 2*r14 - 0x58]
      b1:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x20]
      b8:      	movsd	xmm10, qword ptr [rbx + 2*r14 - 0x18]
      bf:      	call	0xc4 <mag_pow_vector_vec2d4_independent+0xc4>
		00000000000000c0:  IMAGE_REL_AMD64_REL32	pow
      c4:      	movaps	xmm8, xmm0
      c8:      	movaps	xmm0, xmm10
      cc:      	movaps	xmm1, xmm9
      d0:      	call	0xd5 <mag_pow_vector_vec2d4_independent+0xd5>
		00000000000000d1:  IMAGE_REL_AMD64_REL32	pow
      d5:      	movaps	xmm9, xmm0
      d9:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x50]
      e0:      	movsd	xmm10, qword ptr [rbx + 2*r14 - 0x48]
      e7:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x10]
      ee:      	movsd	xmm11, qword ptr [rbx + 2*r14 - 0x8]
      f5:      	call	0xfa <mag_pow_vector_vec2d4_independent+0xfa>
		00000000000000f6:  IMAGE_REL_AMD64_REL32	pow
      fa:      	movaps	xmm12, xmm0
      fe:      	movaps	xmm0, xmm11
     102:      	movaps	xmm1, xmm10
     106:      	call	0x10b <mag_pow_vector_vec2d4_independent+0x10b>
		0000000000000107:  IMAGE_REL_AMD64_REL32	pow
     10b:      	movaps	xmm10, xmm0
     10f:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x40]
     116:      	movsd	xmm11, qword ptr [rbx + 2*r14 - 0x38]
     11d:      	movsd	xmm0, qword ptr [rbx + 2*r14]
     123:      	movsd	xmm13, qword ptr [rbx + 2*r14 + 0x8]
     12a:      	call	0x12f <mag_pow_vector_vec2d4_independent+0x12f>
		000000000000012b:  IMAGE_REL_AMD64_REL32	pow
     12f:      	movaps	xmm14, xmm0
     133:      	movaps	xmm0, xmm13
     137:      	movaps	xmm1, xmm11
     13b:      	call	0x140 <mag_pow_vector_vec2d4_independent+0x140>
		000000000000013c:  IMAGE_REL_AMD64_REL32	pow
     140:      	movsd	qword ptr [rdi + r14 - 0x38], xmm6
     147:      	movsd	qword ptr [rdi + r14 - 0x30], xmm7
     14e:      	movsd	qword ptr [rdi + r14 - 0x28], xmm8
     155:      	movsd	qword ptr [rdi + r14 - 0x20], xmm9
     15c:      	movsd	qword ptr [rdi + r14 - 0x18], xmm12
     163:      	movsd	qword ptr [rdi + r14 - 0x10], xmm10
     16a:      	movsd	qword ptr [rdi + r14 - 0x8], xmm14
     171:      	movsd	qword ptr [rdi + r14], xmm0
     177:      	add	r14, 0x40
     17b:      	dec	rsi
     17e:      	jne	0x70 <mag_pow_vector_vec2d4_independent+0x70>
     184:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     189:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     18e:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     194:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     19a:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     1a0:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     1a6:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     1af:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     1b8:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     1c1:      	add	rsp, 0xb8
     1c8:      	pop	rbx
     1c9:      	pop	rdi
     1ca:      	pop	rsi
     1cb:      	pop	r14
     1cd:      	ret
0000000000000000 <mag_pow_vector_vec2d8_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x108
       c:      	movaps	xmmword ptr [rsp + 0xf0], xmm15
      15:      	movaps	xmmword ptr [rsp + 0xe0], xmm14
      1e:      	movaps	xmmword ptr [rsp + 0xd0], xmm13
      27:      	movaps	xmmword ptr [rsp + 0xc0], xmm12
      30:      	movaps	xmmword ptr [rsp + 0xb0], xmm11
      39:      	movaps	xmmword ptr [rsp + 0xa0], xmm10
      42:      	movaps	xmmword ptr [rsp + 0x90], xmm9
      4b:      	movaps	xmmword ptr [rsp + 0x80], xmm8
      54:      	movaps	xmmword ptr [rsp + 0x70], xmm7
      59:      	movaps	xmmword ptr [rsp + 0x60], xmm6
      5e:      	test	r8, r8
      61:      	je	0x2fc <mag_pow_vector_vec2d8_independent+0x2fc>
      67:      	mov	rsi, r8
      6a:      	mov	rdi, rdx
      6d:      	mov	rbx, rcx
      70:      	mov	r14d, 0x78
      76:      	nop	word ptr cs:[rax + rax]
      80:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0xf0]
      8a:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0xe8]
      94:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x70]
      9b:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x68]
      a2:      	call	0xa7 <mag_pow_vector_vec2d8_independent+0xa7>
		00000000000000a3:  IMAGE_REL_AMD64_REL32	pow
      a7:      	movsd	qword ptr [rsp + 0x58], xmm0
      ad:      	movaps	xmm0, xmm7
      b0:      	movaps	xmm1, xmm6
      b3:      	call	0xb8 <mag_pow_vector_vec2d8_independent+0xb8>
		00000000000000b4:  IMAGE_REL_AMD64_REL32	pow
      b8:      	movsd	qword ptr [rsp + 0x50], xmm0
      be:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0xe0]
      c8:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0xd8]
      d2:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x60]
      d9:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x58]
      e0:      	call	0xe5 <mag_pow_vector_vec2d8_independent+0xe5>
		00000000000000e1:  IMAGE_REL_AMD64_REL32	pow
      e5:      	movsd	qword ptr [rsp + 0x48], xmm0
      eb:      	movaps	xmm0, xmm7
      ee:      	movaps	xmm1, xmm6
      f1:      	call	0xf6 <mag_pow_vector_vec2d8_independent+0xf6>
		00000000000000f2:  IMAGE_REL_AMD64_REL32	pow
      f6:      	movsd	qword ptr [rsp + 0x40], xmm0
      fc:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0xd0]
     106:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0xc8]
     110:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x50]
     117:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x48]
     11e:      	call	0x123 <mag_pow_vector_vec2d8_independent+0x123>
		000000000000011f:  IMAGE_REL_AMD64_REL32	pow
     123:      	movsd	qword ptr [rsp + 0x38], xmm0
     129:      	movaps	xmm0, xmm7
     12c:      	movaps	xmm1, xmm6
     12f:      	call	0x134 <mag_pow_vector_vec2d8_independent+0x134>
		0000000000000130:  IMAGE_REL_AMD64_REL32	pow
     134:      	movsd	qword ptr [rsp + 0x30], xmm0
     13a:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0xc0]
     144:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0xb8]
     14e:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x40]
     155:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x38]
     15c:      	call	0x161 <mag_pow_vector_vec2d8_independent+0x161>
		000000000000015d:  IMAGE_REL_AMD64_REL32	pow
     161:      	movsd	qword ptr [rsp + 0x28], xmm0
     167:      	movaps	xmm0, xmm7
     16a:      	movaps	xmm1, xmm6
     16d:      	call	0x172 <mag_pow_vector_vec2d8_independent+0x172>
		000000000000016e:  IMAGE_REL_AMD64_REL32	pow
     172:      	movaps	xmm13, xmm0
     176:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0xb0]
     180:      	movsd	xmm6, qword ptr [rbx + 2*r14 - 0xa8]
     18a:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x30]
     191:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x28]
     198:      	call	0x19d <mag_pow_vector_vec2d8_independent+0x19d>
		0000000000000199:  IMAGE_REL_AMD64_REL32	pow
     19d:      	movaps	xmm14, xmm0
     1a1:      	movaps	xmm0, xmm7
     1a4:      	movaps	xmm1, xmm6
     1a7:      	call	0x1ac <mag_pow_vector_vec2d8_independent+0x1ac>
		00000000000001a8:  IMAGE_REL_AMD64_REL32	pow
     1ac:      	movaps	xmm15, xmm0
     1b0:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0xa0]
     1ba:      	movsd	xmm7, qword ptr [rbx + 2*r14 - 0x98]
     1c4:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x20]
     1cb:      	movsd	xmm8, qword ptr [rbx + 2*r14 - 0x18]
     1d2:      	call	0x1d7 <mag_pow_vector_vec2d8_independent+0x1d7>
		00000000000001d3:  IMAGE_REL_AMD64_REL32	pow
     1d7:      	movaps	xmm6, xmm0
     1da:      	movaps	xmm0, xmm8
     1de:      	movaps	xmm1, xmm7
     1e1:      	call	0x1e6 <mag_pow_vector_vec2d8_independent+0x1e6>
		00000000000001e2:  IMAGE_REL_AMD64_REL32	pow
     1e6:      	movaps	xmm7, xmm0
     1e9:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x90]
     1f3:      	movsd	xmm9, qword ptr [rbx + 2*r14 - 0x88]
     1fd:      	movsd	xmm0, qword ptr [rbx + 2*r14 - 0x10]
     204:      	movsd	xmm10, qword ptr [rbx + 2*r14 - 0x8]
     20b:      	call	0x210 <mag_pow_vector_vec2d8_independent+0x210>
		000000000000020c:  IMAGE_REL_AMD64_REL32	pow
     210:      	movaps	xmm8, xmm0
     214:      	movaps	xmm0, xmm10
     218:      	movaps	xmm1, xmm9
     21c:      	call	0x221 <mag_pow_vector_vec2d8_independent+0x221>
		000000000000021d:  IMAGE_REL_AMD64_REL32	pow
     221:      	movaps	xmm9, xmm0
     225:      	movsd	xmm1, qword ptr [rbx + 2*r14 - 0x80]
     22c:      	movsd	xmm10, qword ptr [rbx + 2*r14 - 0x78]
     233:      	movsd	xmm0, qword ptr [rbx + 2*r14]
     239:      	movsd	xmm11, qword ptr [rbx + 2*r14 + 0x8]
     240:      	call	0x245 <mag_pow_vector_vec2d8_independent+0x245>
		0000000000000241:  IMAGE_REL_AMD64_REL32	pow
     245:      	movaps	xmm12, xmm0
     249:      	movaps	xmm0, xmm11
     24d:      	movaps	xmm1, xmm10
     251:      	call	0x256 <mag_pow_vector_vec2d8_independent+0x256>
		0000000000000252:  IMAGE_REL_AMD64_REL32	pow
     256:      	movsd	xmm1, qword ptr [rsp + 0x58]
     25c:      	movsd	qword ptr [rdi + r14 - 0x78], xmm1
     263:      	movsd	xmm1, qword ptr [rsp + 0x50]
     269:      	movsd	qword ptr [rdi + r14 - 0x70], xmm1
     270:      	movsd	xmm1, qword ptr [rsp + 0x48]
     276:      	movsd	qword ptr [rdi + r14 - 0x68], xmm1
     27d:      	movsd	xmm1, qword ptr [rsp + 0x40]
     283:      	movsd	qword ptr [rdi + r14 - 0x60], xmm1
     28a:      	movsd	xmm1, qword ptr [rsp + 0x38]
     290:      	movsd	qword ptr [rdi + r14 - 0x58], xmm1
     297:      	movsd	xmm1, qword ptr [rsp + 0x30]
     29d:      	movsd	qword ptr [rdi + r14 - 0x50], xmm1
     2a4:      	movsd	xmm1, qword ptr [rsp + 0x28]
     2aa:      	movsd	qword ptr [rdi + r14 - 0x48], xmm1
     2b1:      	movsd	qword ptr [rdi + r14 - 0x40], xmm13
     2b8:      	movsd	qword ptr [rdi + r14 - 0x38], xmm14
     2bf:      	movsd	qword ptr [rdi + r14 - 0x30], xmm15
     2c6:      	movsd	qword ptr [rdi + r14 - 0x28], xmm6
     2cd:      	movsd	qword ptr [rdi + r14 - 0x20], xmm7
     2d4:      	movsd	qword ptr [rdi + r14 - 0x18], xmm8
     2db:      	movsd	qword ptr [rdi + r14 - 0x10], xmm9
     2e2:      	movsd	qword ptr [rdi + r14 - 0x8], xmm12
     2e9:      	movsd	qword ptr [rdi + r14], xmm0
     2ef:      	sub	r14, -0x80
     2f3:      	dec	rsi
     2f6:      	jne	0x80 <mag_pow_vector_vec2d8_independent+0x80>
     2fc:      	movaps	xmm6, xmmword ptr [rsp + 0x60]
     301:      	movaps	xmm7, xmmword ptr [rsp + 0x70]
     306:      	movaps	xmm8, xmmword ptr [rsp + 0x80]
     30f:      	movaps	xmm9, xmmword ptr [rsp + 0x90]
     318:      	movaps	xmm10, xmmword ptr [rsp + 0xa0]
     321:      	movaps	xmm11, xmmword ptr [rsp + 0xb0]
     32a:      	movaps	xmm12, xmmword ptr [rsp + 0xc0]
     333:      	movaps	xmm13, xmmword ptr [rsp + 0xd0]
     33c:      	movaps	xmm14, xmmword ptr [rsp + 0xe0]
     345:      	movaps	xmm15, xmmword ptr [rsp + 0xf0]
     34e:      	add	rsp, 0x108
     355:      	pop	rbx
     356:      	pop	rdi
     357:      	pop	rsi
     358:      	pop	r14
     35a:      	ret
0000000000000000 <mag_pow_vector_vec2d_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x68
       d:      	movapd	xmmword ptr [rsp + 0x50], xmm9
      14:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      1a:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      1f:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      25:      	mov	rsi, rdx
      28:      	test	r8, r8
      2b:      	je	0x4c <mag_pow_vector_vec2d_dependent+0x4c>
      2d:      	cmp	r8, 0x1
      31:      	jne	0x58 <mag_pow_vector_vec2d_dependent+0x58>
      33:      	movsd	xmm2, qword ptr [rip]   # 0x3b <mag_pow_vector_vec2d_dependent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      3b:      	xor	edi, edi
      3d:      	test	r8b, 0x1
      41:      	jne	0x118 <mag_pow_vector_vec2d_dependent+0x118>
      47:      	jmp	0x14d <mag_pow_vector_vec2d_dependent+0x14d>
      4c:      	xorpd	xmm6, xmm6
      50:      	xorps	xmm0, xmm0
      53:      	jmp	0x14d <mag_pow_vector_vec2d_dependent+0x14d>
      58:      	mov	rbx, r8
      5b:      	mov	r15, r8
      5e:      	and	r15, -0x2
      62:      	mov	r14, rcx
      65:      	lea	r12, [rcx + 0x38]
      69:      	movsd	xmm6, qword ptr [rip]   # 0x71 <mag_pow_vector_vec2d_dependent+0x71>
		000000000000006d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      71:      	xor	edi, edi
      73:      	movsd	xmm9, qword ptr [rip]   # 0x7c <mag_pow_vector_vec2d_dependent+0x7c>
		0000000000000078:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      7c:      	nop	dword ptr [rax]
      80:      	movsd	xmm1, qword ptr [r12 - 0x38]
      87:      	movsd	xmm7, qword ptr [r12 - 0x30]
      8e:      	movsd	xmm8, qword ptr [r12 - 0x20]
      95:      	mulsd	xmm6, xmm9
      9a:      	addsd	xmm6, qword ptr [r12 - 0x28]
      a1:      	movapd	xmm0, xmm6
      a5:      	call	0xaa <mag_pow_vector_vec2d_dependent+0xaa>
		00000000000000a6:  IMAGE_REL_AMD64_REL32	pow
      aa:      	movapd	xmm6, xmm0
      ae:      	movaps	xmm0, xmm8
      b2:      	movaps	xmm1, xmm7
      b5:      	call	0xba <mag_pow_vector_vec2d_dependent+0xba>
		00000000000000b6:  IMAGE_REL_AMD64_REL32	pow
      ba:      	movsd	xmm1, qword ptr [r12 - 0x18]
      c1:      	movsd	xmm7, qword ptr [r12 - 0x10]
      c8:      	movsd	xmm8, qword ptr [r12]
      ce:      	mulsd	xmm6, xmm9
      d3:      	addsd	xmm6, qword ptr [r12 - 0x8]
      da:      	movapd	xmm0, xmm6
      de:      	call	0xe3 <mag_pow_vector_vec2d_dependent+0xe3>
		00000000000000df:  IMAGE_REL_AMD64_REL32	pow
      e3:      	movapd	xmm6, xmm0
      e7:      	movaps	xmm0, xmm8
      eb:      	movaps	xmm1, xmm7
      ee:      	call	0xf3 <mag_pow_vector_vec2d_dependent+0xf3>
		00000000000000ef:  IMAGE_REL_AMD64_REL32	pow
      f3:      	add	rdi, 0x2
      f7:      	add	r12, 0x40
      fb:      	cmp	r15, rdi
      fe:      	jne	0x80 <mag_pow_vector_vec2d_dependent+0x80>
     100:      	movapd	xmm2, xmm6
     104:      	mulsd	xmm2, qword ptr [rip]   # 0x10c <mag_pow_vector_vec2d_dependent+0x10c>
		0000000000000108:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
     10c:      	mov	rcx, r14
     10f:      	mov	r8, rbx
     112:      	test	r8b, 0x1
     116:      	je	0x14d <mag_pow_vector_vec2d_dependent+0x14d>
     118:      	shl	rdi, 0x5
     11c:      	movsd	xmm1, qword ptr [rcx + rdi]
     121:      	movsd	xmm7, qword ptr [rcx + rdi + 0x8]
     127:      	movsd	xmm8, qword ptr [rcx + rdi + 0x18]
     12e:      	addsd	xmm2, qword ptr [rcx + rdi + 0x10]
     134:      	movapd	xmm0, xmm2
     138:      	call	0x13d <mag_pow_vector_vec2d_dependent+0x13d>
		0000000000000139:  IMAGE_REL_AMD64_REL32	pow
     13d:      	movapd	xmm6, xmm0
     141:      	movaps	xmm0, xmm8
     145:      	movaps	xmm1, xmm7
     148:      	call	0x14d <mag_pow_vector_vec2d_dependent+0x14d>
		0000000000000149:  IMAGE_REL_AMD64_REL32	pow
     14d:      	movsd	qword ptr [rsi], xmm6
     151:      	movsd	qword ptr [rsi + 0x8], xmm0
     156:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     15b:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     160:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     166:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     16c:      	add	rsp, 0x68
     170:      	pop	rbx
     171:      	pop	rdi
     172:      	pop	rsi
     173:      	pop	r12
     175:      	pop	r14
     177:      	pop	r15
     179:      	ret
0000000000000000 <mag_pow_vector_vec2d_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x58
       d:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      13:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      18:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      1d:      	test	r8, r8
      20:      	je	0x123 <mag_pow_vector_vec2d_independent+0x123>
      26:      	mov	rbx, r8
      29:      	mov	rsi, rdx
      2c:      	mov	rdi, rcx
      2f:      	cmp	r8, 0x1
      33:      	jne	0x3d <mag_pow_vector_vec2d_independent+0x3d>
      35:      	xor	r14d, r14d
      38:      	jmp	0xdb <mag_pow_vector_vec2d_independent+0xdb>
      3d:      	mov	r15, rbx
      40:      	and	r15, -0x2
      44:      	mov	r12d, 0x18
      4a:      	xor	r14d, r14d
      4d:      	nop	dword ptr [rax]
      50:      	movsd	xmm1, qword ptr [rdi + 2*r12 - 0x30]
      57:      	movsd	xmm6, qword ptr [rdi + 2*r12 - 0x28]
      5e:      	movsd	xmm0, qword ptr [rdi + 2*r12 - 0x20]
      65:      	movsd	xmm7, qword ptr [rdi + 2*r12 - 0x18]
      6c:      	call	0x71 <mag_pow_vector_vec2d_independent+0x71>
		000000000000006d:  IMAGE_REL_AMD64_REL32	pow
      71:      	movaps	xmm8, xmm0
      75:      	movaps	xmm0, xmm7
      78:      	movaps	xmm1, xmm6
      7b:      	call	0x80 <mag_pow_vector_vec2d_independent+0x80>
		000000000000007c:  IMAGE_REL_AMD64_REL32	pow
      80:      	movsd	qword ptr [rsi + r12 - 0x18], xmm8
      87:      	movsd	qword ptr [rsi + r12 - 0x10], xmm0
      8e:      	movsd	xmm1, qword ptr [rdi + 2*r12 - 0x10]
      95:      	movsd	xmm6, qword ptr [rdi + 2*r12 - 0x8]
      9c:      	movsd	xmm0, qword ptr [rdi + 2*r12]
      a2:      	movsd	xmm7, qword ptr [rdi + 2*r12 + 0x8]
      a9:      	call	0xae <mag_pow_vector_vec2d_independent+0xae>
		00000000000000aa:  IMAGE_REL_AMD64_REL32	pow
      ae:      	movaps	xmm8, xmm0
      b2:      	movaps	xmm0, xmm7
      b5:      	movaps	xmm1, xmm6
      b8:      	call	0xbd <mag_pow_vector_vec2d_independent+0xbd>
		00000000000000b9:  IMAGE_REL_AMD64_REL32	pow
      bd:      	movsd	qword ptr [rsi + r12 - 0x8], xmm8
      c4:      	movsd	qword ptr [rsi + r12], xmm0
      ca:      	add	r14, 0x2
      ce:      	add	r12, 0x20
      d2:      	cmp	r15, r14
      d5:      	jne	0x50 <mag_pow_vector_vec2d_independent+0x50>
      db:      	test	bl, 0x1
      de:      	je	0x123 <mag_pow_vector_vec2d_independent+0x123>
      e0:      	mov	rax, r14
      e3:      	shl	rax, 0x5
      e7:      	movsd	xmm1, qword ptr [rdi + rax]
      ec:      	movsd	xmm6, qword ptr [rdi + rax + 0x8]
      f2:      	movsd	xmm0, qword ptr [rdi + rax + 0x10]
      f8:      	movsd	xmm7, qword ptr [rdi + rax + 0x18]
      fe:      	call	0x103 <mag_pow_vector_vec2d_independent+0x103>
		00000000000000ff:  IMAGE_REL_AMD64_REL32	pow
     103:      	movaps	xmm8, xmm0
     107:      	movaps	xmm0, xmm7
     10a:      	movaps	xmm1, xmm6
     10d:      	call	0x112 <mag_pow_vector_vec2d_independent+0x112>
		000000000000010e:  IMAGE_REL_AMD64_REL32	pow
     112:      	shl	r14, 0x4
     116:      	movsd	qword ptr [rsi + r14], xmm8
     11c:      	movsd	qword ptr [rsi + r14 + 0x8], xmm0
     123:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     128:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     12d:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     133:      	add	rsp, 0x58
     137:      	pop	rbx
     138:      	pop	rdi
     139:      	pop	rsi
     13a:      	pop	r12
     13c:      	pop	r14
     13e:      	pop	r15
     140:      	ret
0000000000000000 <mag_pow_vector_vec2f4_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xb0
       e:      	movaps	xmmword ptr [rsp + 0xa0], xmm14
      17:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      20:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      29:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      2f:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      35:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      3b:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      41:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      46:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      4b:      	test	r8, r8
      4e:      	je	0x174 <mag_pow_vector_vec2f4_independent+0x174>
      54:      	mov	rsi, r8
      57:      	mov	rdi, rdx
      5a:      	mov	rbx, rcx
      5d:      	mov	r14d, 0x1c
      63:      	mov	r15, qword ptr [rip]    # 0x6a <mag_pow_vector_vec2f4_independent+0x6a>
		0000000000000066:  IMAGE_REL_AMD64_REL32	__imp_powf
      6a:      	nop	word ptr [rax + rax]
      70:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x38]
      77:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x34]
      7e:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x18]
      85:      	movss	xmm8, dword ptr [rbx + 2*r14 - 0x14]
      8c:      	call	r15
      8f:      	movaps	xmm6, xmm0
      92:      	movaps	xmm0, xmm8
      96:      	movaps	xmm1, xmm7
      99:      	call	r15
      9c:      	movaps	xmm7, xmm0
      9f:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x30]
      a6:      	movss	xmm9, dword ptr [rbx + 2*r14 - 0x2c]
      ad:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x10]
      b4:      	movss	xmm10, dword ptr [rbx + 2*r14 - 0xc]
      bb:      	call	r15
      be:      	movaps	xmm8, xmm0
      c2:      	movaps	xmm0, xmm10
      c6:      	movaps	xmm1, xmm9
      ca:      	call	r15
      cd:      	movaps	xmm9, xmm0
      d1:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x28]
      d8:      	movss	xmm10, dword ptr [rbx + 2*r14 - 0x24]
      df:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x8]
      e6:      	movss	xmm11, dword ptr [rbx + 2*r14 - 0x4]
      ed:      	call	r15
      f0:      	movaps	xmm12, xmm0
      f4:      	movaps	xmm0, xmm11
      f8:      	movaps	xmm1, xmm10
      fc:      	call	r15
      ff:      	movaps	xmm10, xmm0
     103:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x20]
     10a:      	movss	xmm11, dword ptr [rbx + 2*r14 - 0x1c]
     111:      	movss	xmm0, dword ptr [rbx + 2*r14]
     117:      	movss	xmm13, dword ptr [rbx + 2*r14 + 0x4]
     11e:      	call	r15
     121:      	movaps	xmm14, xmm0
     125:      	movaps	xmm0, xmm13
     129:      	movaps	xmm1, xmm11
     12d:      	call	r15
     130:      	movss	dword ptr [rdi + r14 - 0x1c], xmm6
     137:      	movss	dword ptr [rdi + r14 - 0x18], xmm7
     13e:      	movss	dword ptr [rdi + r14 - 0x14], xmm8
     145:      	movss	dword ptr [rdi + r14 - 0x10], xmm9
     14c:      	movss	dword ptr [rdi + r14 - 0xc], xmm12
     153:      	movss	dword ptr [rdi + r14 - 0x8], xmm10
     15a:      	movss	dword ptr [rdi + r14 - 0x4], xmm14
     161:      	movss	dword ptr [rdi + r14], xmm0
     167:      	add	r14, 0x20
     16b:      	dec	rsi
     16e:      	jne	0x70 <mag_pow_vector_vec2f4_independent+0x70>
     174:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     179:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     17e:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     184:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     18a:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     190:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     196:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     19f:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     1a8:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     1b1:      	add	rsp, 0xb0
     1b8:      	pop	rbx
     1b9:      	pop	rdi
     1ba:      	pop	rsi
     1bb:      	pop	r14
     1bd:      	pop	r15
     1bf:      	ret
0000000000000000 <mag_pow_vector_vec2f8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xe0
       e:      	movaps	xmmword ptr [rsp + 0xd0], xmm15
      17:      	movaps	xmmword ptr [rsp + 0xc0], xmm14
      20:      	movaps	xmmword ptr [rsp + 0xb0], xmm13
      29:      	movaps	xmmword ptr [rsp + 0xa0], xmm12
      32:      	movaps	xmmword ptr [rsp + 0x90], xmm11
      3b:      	movaps	xmmword ptr [rsp + 0x80], xmm10
      44:      	movaps	xmmword ptr [rsp + 0x70], xmm9
      4a:      	movaps	xmmword ptr [rsp + 0x60], xmm8
      50:      	movaps	xmmword ptr [rsp + 0x50], xmm7
      55:      	movaps	xmmword ptr [rsp + 0x40], xmm6
      5a:      	test	r8, r8
      5d:      	je	0x2b2 <mag_pow_vector_vec2f8_independent+0x2b2>
      63:      	mov	rsi, r8
      66:      	mov	rdi, rdx
      69:      	mov	rbx, rcx
      6c:      	mov	r14d, 0x3c
      72:      	mov	r15, qword ptr [rip]    # 0x79 <mag_pow_vector_vec2f8_independent+0x79>
		0000000000000075:  IMAGE_REL_AMD64_REL32	__imp_powf
      79:      	nop	dword ptr [rax]
      80:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x78]
      87:      	movss	xmm6, dword ptr [rbx + 2*r14 - 0x74]
      8e:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x38]
      95:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x34]
      9c:      	call	r15
      9f:      	movss	dword ptr [rsp + 0x3c], xmm0
      a5:      	movaps	xmm0, xmm7
      a8:      	movaps	xmm1, xmm6
      ab:      	call	r15
      ae:      	movss	dword ptr [rsp + 0x38], xmm0
      b4:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x70]
      bb:      	movss	xmm6, dword ptr [rbx + 2*r14 - 0x6c]
      c2:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x30]
      c9:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x2c]
      d0:      	call	r15
      d3:      	movss	dword ptr [rsp + 0x34], xmm0
      d9:      	movaps	xmm0, xmm7
      dc:      	movaps	xmm1, xmm6
      df:      	call	r15
      e2:      	movss	dword ptr [rsp + 0x30], xmm0
      e8:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x68]
      ef:      	movss	xmm6, dword ptr [rbx + 2*r14 - 0x64]
      f6:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x28]
      fd:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x24]
     104:      	call	r15
     107:      	movss	dword ptr [rsp + 0x2c], xmm0
     10d:      	movaps	xmm0, xmm7
     110:      	movaps	xmm1, xmm6
     113:      	call	r15
     116:      	movss	dword ptr [rsp + 0x28], xmm0
     11c:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x60]
     123:      	movss	xmm6, dword ptr [rbx + 2*r14 - 0x5c]
     12a:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x20]
     131:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x1c]
     138:      	call	r15
     13b:      	movss	dword ptr [rsp + 0x24], xmm0
     141:      	movaps	xmm0, xmm7
     144:      	movaps	xmm1, xmm6
     147:      	call	r15
     14a:      	movaps	xmm13, xmm0
     14e:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x58]
     155:      	movss	xmm6, dword ptr [rbx + 2*r14 - 0x54]
     15c:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x18]
     163:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x14]
     16a:      	call	r15
     16d:      	movaps	xmm14, xmm0
     171:      	movaps	xmm0, xmm7
     174:      	movaps	xmm1, xmm6
     177:      	call	r15
     17a:      	movaps	xmm15, xmm0
     17e:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x50]
     185:      	movss	xmm7, dword ptr [rbx + 2*r14 - 0x4c]
     18c:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x10]
     193:      	movss	xmm8, dword ptr [rbx + 2*r14 - 0xc]
     19a:      	call	r15
     19d:      	movaps	xmm6, xmm0
     1a0:      	movaps	xmm0, xmm8
     1a4:      	movaps	xmm1, xmm7
     1a7:      	call	r15
     1aa:      	movaps	xmm7, xmm0
     1ad:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x48]
     1b4:      	movss	xmm9, dword ptr [rbx + 2*r14 - 0x44]
     1bb:      	movss	xmm0, dword ptr [rbx + 2*r14 - 0x8]
     1c2:      	movss	xmm10, dword ptr [rbx + 2*r14 - 0x4]
     1c9:      	call	r15
     1cc:      	movaps	xmm8, xmm0
     1d0:      	movaps	xmm0, xmm10
     1d4:      	movaps	xmm1, xmm9
     1d8:      	call	r15
     1db:      	movaps	xmm9, xmm0
     1df:      	movss	xmm1, dword ptr [rbx + 2*r14 - 0x40]
     1e6:      	movss	xmm10, dword ptr [rbx + 2*r14 - 0x3c]
     1ed:      	movss	xmm0, dword ptr [rbx + 2*r14]
     1f3:      	movss	xmm11, dword ptr [rbx + 2*r14 + 0x4]
     1fa:      	call	r15
     1fd:      	movaps	xmm12, xmm0
     201:      	movaps	xmm0, xmm11
     205:      	movaps	xmm1, xmm10
     209:      	call	r15
     20c:      	movss	xmm1, dword ptr [rsp + 0x3c]
     212:      	movss	dword ptr [rdi + r14 - 0x3c], xmm1
     219:      	movss	xmm1, dword ptr [rsp + 0x38]
     21f:      	movss	dword ptr [rdi + r14 - 0x38], xmm1
     226:      	movss	xmm1, dword ptr [rsp + 0x34]
     22c:      	movss	dword ptr [rdi + r14 - 0x34], xmm1
     233:      	movss	xmm1, dword ptr [rsp + 0x30]
     239:      	movss	dword ptr [rdi + r14 - 0x30], xmm1
     240:      	movss	xmm1, dword ptr [rsp + 0x2c]
     246:      	movss	dword ptr [rdi + r14 - 0x2c], xmm1
     24d:      	movss	xmm1, dword ptr [rsp + 0x28]
     253:      	movss	dword ptr [rdi + r14 - 0x28], xmm1
     25a:      	movss	xmm1, dword ptr [rsp + 0x24]
     260:      	movss	dword ptr [rdi + r14 - 0x24], xmm1
     267:      	movss	dword ptr [rdi + r14 - 0x20], xmm13
     26e:      	movss	dword ptr [rdi + r14 - 0x1c], xmm14
     275:      	movss	dword ptr [rdi + r14 - 0x18], xmm15
     27c:      	movss	dword ptr [rdi + r14 - 0x14], xmm6
     283:      	movss	dword ptr [rdi + r14 - 0x10], xmm7
     28a:      	movss	dword ptr [rdi + r14 - 0xc], xmm8
     291:      	movss	dword ptr [rdi + r14 - 0x8], xmm9
     298:      	movss	dword ptr [rdi + r14 - 0x4], xmm12
     29f:      	movss	dword ptr [rdi + r14], xmm0
     2a5:      	add	r14, 0x40
     2a9:      	dec	rsi
     2ac:      	jne	0x80 <mag_pow_vector_vec2f8_independent+0x80>
     2b2:      	movaps	xmm6, xmmword ptr [rsp + 0x40]
     2b7:      	movaps	xmm7, xmmword ptr [rsp + 0x50]
     2bc:      	movaps	xmm8, xmmword ptr [rsp + 0x60]
     2c2:      	movaps	xmm9, xmmword ptr [rsp + 0x70]
     2c8:      	movaps	xmm10, xmmword ptr [rsp + 0x80]
     2d1:      	movaps	xmm11, xmmword ptr [rsp + 0x90]
     2da:      	movaps	xmm12, xmmword ptr [rsp + 0xa0]
     2e3:      	movaps	xmm13, xmmword ptr [rsp + 0xb0]
     2ec:      	movaps	xmm14, xmmword ptr [rsp + 0xc0]
     2f5:      	movaps	xmm15, xmmword ptr [rsp + 0xd0]
     2fe:      	add	rsp, 0xe0
     305:      	pop	rbx
     306:      	pop	rdi
     307:      	pop	rsi
     308:      	pop	r14
     30a:      	pop	r15
     30c:      	ret
0000000000000000 <mag_pow_vector_vec2f_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbx
       b:      	sub	rsp, 0x60
       f:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      15:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      1b:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      20:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      25:      	mov	rsi, rdx
      28:      	test	r8, r8
      2b:      	je	0x4c <mag_pow_vector_vec2f_dependent+0x4c>
      2d:      	cmp	r8, 0x1
      31:      	jne	0x54 <mag_pow_vector_vec2f_dependent+0x54>
      33:      	movss	xmm2, dword ptr [rip]   # 0x3b <mag_pow_vector_vec2f_dependent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3b800000
      3b:      	xor	edi, edi
      3d:      	test	r8b, 0x1
      41:      	jne	0x10b <mag_pow_vector_vec2f_dependent+0x10b>
      47:      	jmp	0x13f <mag_pow_vector_vec2f_dependent+0x13f>
      4c:      	xorps	xmm6, xmm6
      4f:      	jmp	0x142 <mag_pow_vector_vec2f_dependent+0x142>
      54:      	mov	rbx, r8
      57:      	mov	r15, r8
      5a:      	and	r15, -0x2
      5e:      	mov	r14, rcx
      61:      	lea	r12, [rcx + 0x1c]
      65:      	movss	xmm6, dword ptr [rip]   # 0x6d <mag_pow_vector_vec2f_dependent+0x6d>
		0000000000000069:  IMAGE_REL_AMD64_REL32	__real@3e800000
      6d:      	xor	edi, edi
      6f:      	movss	xmm9, dword ptr [rip]   # 0x78 <mag_pow_vector_vec2f_dependent+0x78>
		0000000000000074:  IMAGE_REL_AMD64_REL32	__real@3c800000
      78:      	mov	r13, qword ptr [rip]    # 0x7f <mag_pow_vector_vec2f_dependent+0x7f>
		000000000000007b:  IMAGE_REL_AMD64_REL32	__imp_powf
      7f:      	nop
      80:      	movss	xmm7, dword ptr [r12 - 0x10]
      87:      	mulss	xmm6, xmm9
      8c:      	addss	xmm6, dword ptr [r12 - 0x14]
      93:      	movss	xmm1, dword ptr [r12 - 0x1c]
      9a:      	movss	xmm8, dword ptr [r12 - 0x18]
      a1:      	movaps	xmm0, xmm6
      a4:      	call	r13
      a7:      	movaps	xmm6, xmm0
      aa:      	movaps	xmm0, xmm7
      ad:      	movaps	xmm1, xmm8
      b1:      	call	r13
      b4:      	movss	xmm7, dword ptr [r12]
      ba:      	mulss	xmm6, xmm9
      bf:      	addss	xmm6, dword ptr [r12 - 0x4]
      c6:      	movss	xmm1, dword ptr [r12 - 0xc]
      cd:      	movss	xmm8, dword ptr [r12 - 0x8]
      d4:      	movaps	xmm0, xmm6
      d7:      	call	r13
      da:      	movaps	xmm6, xmm0
      dd:      	movaps	xmm0, xmm7
      e0:      	movaps	xmm1, xmm8
      e4:      	call	r13
      e7:      	add	rdi, 0x2
      eb:      	add	r12, 0x20
      ef:      	cmp	r15, rdi
      f2:      	jne	0x80 <mag_pow_vector_vec2f_dependent+0x80>
      f4:      	movaps	xmm2, xmm6
      f7:      	mulss	xmm2, dword ptr [rip]   # 0xff <mag_pow_vector_vec2f_dependent+0xff>
		00000000000000fb:  IMAGE_REL_AMD64_REL32	__real@3c800000
      ff:      	mov	rcx, r14
     102:      	mov	r8, rbx
     105:      	test	r8b, 0x1
     109:      	je	0x13f <mag_pow_vector_vec2f_dependent+0x13f>
     10b:      	shl	rdi, 0x4
     10f:      	movss	xmm7, dword ptr [rcx + rdi + 0xc]
     115:      	addss	xmm2, dword ptr [rcx + rdi + 0x8]
     11b:      	movss	xmm1, dword ptr [rcx + rdi]
     120:      	movss	xmm8, dword ptr [rcx + rdi + 0x4]
     127:      	mov	rdi, qword ptr [rip]    # 0x12e <mag_pow_vector_vec2f_dependent+0x12e>
		000000000000012a:  IMAGE_REL_AMD64_REL32	__imp_powf
     12e:      	movaps	xmm0, xmm2
     131:      	call	rdi
     133:      	movaps	xmm6, xmm0
     136:      	movaps	xmm0, xmm7
     139:      	movaps	xmm1, xmm8
     13d:      	call	rdi
     13f:      	unpcklps	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
     142:      	movlps	qword ptr [rsi], xmm6
     145:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     14a:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     14f:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     155:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     15b:      	add	rsp, 0x60
     15f:      	pop	rbx
     160:      	pop	rdi
     161:      	pop	rsi
     162:      	pop	r12
     164:      	pop	r13
     166:      	pop	r14
     168:      	pop	r15
     16a:      	ret
0000000000000000 <mag_pow_vector_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x50
       b:      	movdqa	xmmword ptr [rsp + 0x40], xmm8
      12:      	movdqa	xmmword ptr [rsp + 0x30], xmm7
      18:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      1d:      	test	r8, r8
      20:      	je	0x85 <mag_pow_vector_vec2f_independent+0x85>
      22:      	mov	rsi, r8
      25:      	mov	rdi, rdx
      28:      	mov	rbx, rcx
      2b:      	add	rbx, 0x8
      2f:      	xor	r14d, r14d
      32:      	mov	r15, qword ptr [rip]    # 0x39 <mag_pow_vector_vec2f_independent+0x39>
		0000000000000035:  IMAGE_REL_AMD64_REL32	__imp_powf
      39:      	nop	dword ptr [rax]
      40:      	movss	xmm1, dword ptr [rbx - 0x8]
      45:      	movss	xmm6, dword ptr [rbx - 0x4]
      4a:      	movd	xmm0, dword ptr [rbx]
      4e:      	movd	xmm7, dword ptr [rbx + 0x4]
      53:      	call	r15
      56:      	movdqa	xmm8, xmm0
      5b:      	movdqa	xmm0, xmm7
      5f:      	movaps	xmm1, xmm6
      62:      	call	r15
      65:      	movd	eax, xmm8
      6a:      	movd	ecx, xmm0
      6e:      	shl	rcx, 0x20
      72:      	or	rax, rcx
      75:      	mov	qword ptr [rdi + 8*r14], rax
      79:      	inc	r14
      7c:      	add	rbx, 0x10
      80:      	cmp	rsi, r14
      83:      	jne	0x40 <mag_pow_vector_vec2f_independent+0x40>
      85:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      8a:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      8f:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
      95:      	add	rsp, 0x50
      99:      	pop	rbx
      9a:      	pop	rdi
      9b:      	pop	rsi
      9c:      	pop	r14
      9e:      	pop	r15
      a0:      	ret
0000000000000000 <mag_select_vec2d2_independent>:
       0:      	sub	rsp, 0x68
       4:      	test	r8, r8
       7:      	je	0x93 <mag_select_vec2d2_independent+0x93>
       d:      	lea	rax, [rsp + 0x28]
      12:      	lea	r9, [rsp + 0x38]
      17:      	lea	r10, [rsp + 0x10]
      1c:      	jmp	0x54 <mag_select_vec2d2_independent+0x54>
      1e:      	nop
      20:      	movups	xmm0, xmmword ptr [r11]
      24:      	movaps	xmmword ptr [rsp + 0x50], xmm0
      29:      	movups	xmmword ptr [r10], xmm0
      2d:      	movaps	xmm0, xmmword ptr [rsp]
      31:      	movaps	xmm1, xmmword ptr [rsp + 0x10]
      36:      	movaps	xmmword ptr [rsp + 0x20], xmm0
      3b:      	movaps	xmmword ptr [rsp + 0x30], xmm1
      40:      	movups	xmmword ptr [rdx + 0x10], xmm1
      44:      	movups	xmmword ptr [rdx], xmm0
      47:      	add	rcx, 0x48
      4b:      	add	rdx, 0x20
      4f:      	dec	r8
      52:      	je	0x93 <mag_select_vec2d2_independent+0x93>
      54:      	cmp	byte ptr [rcx], 0x0
      57:      	movups	xmm0, xmmword ptr [rcx + 0x8]
      5b:      	movups	xmmword ptr [rax], xmm0
      5e:      	movups	xmm0, xmmword ptr [rcx + 0x28]
      62:      	movups	xmmword ptr [r9], xmm0
      66:      	mov	r11, r9
      69:      	jne	0x6e <mag_select_vec2d2_independent+0x6e>
      6b:      	mov	r11, rax
      6e:      	movups	xmm0, xmmword ptr [r11]
      72:      	movaps	xmmword ptr [rsp], xmm0
      76:      	cmp	byte ptr [rcx + 0x1], 0x0
      7a:      	movups	xmm0, xmmword ptr [rcx + 0x18]
      7e:      	movups	xmmword ptr [rax], xmm0
      81:      	movups	xmm0, xmmword ptr [rcx + 0x38]
      85:      	movups	xmmword ptr [r9], xmm0
      89:      	mov	r11, r9
      8c:      	jne	0x20 <mag_select_vec2d2_independent+0x20>
      8e:      	mov	r11, rax
      91:      	jmp	0x20 <mag_select_vec2d2_independent+0x20>
      93:      	add	rsp, 0x68
      97:      	ret
0000000000000000 <mag_select_vec2d4_independent>:
       0:      	sub	rsp, 0x98
       7:      	test	r8, r8
       a:      	je	0x121 <mag_select_vec2d4_independent+0x121>
      10:      	lea	rax, [rsp + 0x18]
      15:      	lea	r9, [rsp + 0x28]
      1a:      	lea	r10, [rsp + 0x60]
      1f:      	jmp	0x8b <mag_select_vec2d4_independent+0x8b>
      21:      	nop	word ptr cs:[rax + rax]
      30:      	movups	xmm0, xmmword ptr [r11]
      34:      	movaps	xmmword ptr [rsp], xmm0
      38:      	movups	xmmword ptr [r10 + 0x20], xmm0
      3d:      	movaps	xmm0, xmmword ptr [rsp + 0x50]
      42:      	movaps	xmm1, xmmword ptr [rsp + 0x60]
      47:      	movaps	xmm2, xmmword ptr [rsp + 0x70]
      4c:      	movaps	xmm3, xmmword ptr [rsp + 0x80]
      54:      	movaps	xmmword ptr [rsp + 0x10], xmm0
      59:      	movaps	xmmword ptr [rsp + 0x20], xmm1
      5e:      	movaps	xmmword ptr [rsp + 0x30], xmm2
      63:      	movaps	xmmword ptr [rsp + 0x40], xmm3
      68:      	movups	xmmword ptr [rdx + 0x30], xmm3
      6c:      	movups	xmmword ptr [rdx + 0x20], xmm2
      70:      	movups	xmmword ptr [rdx + 0x10], xmm1
      74:      	movups	xmmword ptr [rdx], xmm0
      77:      	add	rcx, 0x88
      7e:      	add	rdx, 0x40
      82:      	dec	r8
      85:      	je	0x121 <mag_select_vec2d4_independent+0x121>
      8b:      	cmp	byte ptr [rcx], 0x0
      8e:      	movups	xmm0, xmmword ptr [rcx + 0x8]
      92:      	movups	xmmword ptr [rax], xmm0
      95:      	movups	xmm0, xmmword ptr [rcx + 0x48]
      99:      	movups	xmmword ptr [r9], xmm0
      9d:      	mov	r11, r9
      a0:      	jne	0xa5 <mag_select_vec2d4_independent+0xa5>
      a2:      	mov	r11, rax
      a5:      	movups	xmm0, xmmword ptr [r11]
      a9:      	movaps	xmmword ptr [rsp + 0x50], xmm0
      ae:      	cmp	byte ptr [rcx + 0x1], 0x0
      b2:      	movups	xmm0, xmmword ptr [rcx + 0x18]
      b6:      	movups	xmmword ptr [rax], xmm0
      b9:      	movups	xmm0, xmmword ptr [rcx + 0x58]
      bd:      	movups	xmmword ptr [r9], xmm0
      c1:      	mov	r11, r9
      c4:      	jne	0xc9 <mag_select_vec2d4_independent+0xc9>
      c6:      	mov	r11, rax
      c9:      	movups	xmm0, xmmword ptr [r11]
      cd:      	movaps	xmmword ptr [rsp], xmm0
      d1:      	movups	xmmword ptr [r10], xmm0
      d5:      	cmp	byte ptr [rcx + 0x2], 0x0
      d9:      	movups	xmm0, xmmword ptr [rcx + 0x28]
      dd:      	movups	xmmword ptr [rax], xmm0
      e0:      	movups	xmm0, xmmword ptr [rcx + 0x68]
      e4:      	movups	xmmword ptr [r9], xmm0
      e8:      	mov	r11, r9
      eb:      	jne	0xf0 <mag_select_vec2d4_independent+0xf0>
      ed:      	mov	r11, rax
      f0:      	movups	xmm0, xmmword ptr [r11]
      f4:      	movaps	xmmword ptr [rsp], xmm0
      f8:      	movups	xmmword ptr [r10 + 0x10], xmm0
      fd:      	cmp	byte ptr [rcx + 0x3], 0x0
     101:      	movups	xmm0, xmmword ptr [rcx + 0x38]
     105:      	movups	xmmword ptr [rax], xmm0
     108:      	movups	xmm0, xmmword ptr [rcx + 0x78]
     10c:      	movups	xmmword ptr [r9], xmm0
     110:      	mov	r11, r9
     113:      	jne	0x30 <mag_select_vec2d4_independent+0x30>
     119:      	mov	r11, rax
     11c:      	jmp	0x30 <mag_select_vec2d4_independent+0x30>
     121:      	add	rsp, 0x98
     128:      	ret
0000000000000000 <mag_select_vec2d8_independent>:
       0:      	sub	rsp, 0x138
       7:      	movaps	xmmword ptr [rsp + 0x120], xmm7
       f:      	movaps	xmmword ptr [rsp + 0x110], xmm6
      17:      	test	r8, r8
      1a:      	je	0x23c <mag_select_vec2d8_independent+0x23c>
      20:      	lea	rax, [rsp + 0x18]
      25:      	lea	r9, [rsp + 0x28]
      2a:      	lea	r10, [rsp + 0xa0]
      32:      	jmp	0xeb <mag_select_vec2d8_independent+0xeb>
      37:      	nop	word ptr [rax + rax]
      40:      	movups	xmm0, xmmword ptr [r11]
      44:      	movaps	xmmword ptr [rsp], xmm0
      48:      	movups	xmmword ptr [r10 + 0x60], xmm0
      4d:      	movaps	xmm0, xmmword ptr [rsp + 0x90]
      55:      	movaps	xmm1, xmmword ptr [rsp + 0xa0]
      5d:      	movaps	xmm2, xmmword ptr [rsp + 0xb0]
      65:      	movaps	xmm3, xmmword ptr [rsp + 0xc0]
      6d:      	movaps	xmmword ptr [rsp + 0x10], xmm0
      72:      	movaps	xmmword ptr [rsp + 0x20], xmm1
      77:      	movaps	xmmword ptr [rsp + 0x30], xmm2
      7c:      	movaps	xmmword ptr [rsp + 0x40], xmm3
      81:      	movaps	xmm4, xmmword ptr [rsp + 0xd0]
      89:      	movaps	xmmword ptr [rsp + 0x50], xmm4
      8e:      	movaps	xmm5, xmmword ptr [rsp + 0xe0]
      96:      	movaps	xmmword ptr [rsp + 0x60], xmm5
      9b:      	movaps	xmm6, xmmword ptr [rsp + 0xf0]
      a3:      	movaps	xmmword ptr [rsp + 0x70], xmm6
      a8:      	movaps	xmm7, xmmword ptr [rsp + 0x100]
      b0:      	movaps	xmmword ptr [rsp + 0x80], xmm7
      b8:      	movups	xmmword ptr [rdx + 0x70], xmm7
      bc:      	movups	xmmword ptr [rdx + 0x60], xmm6
      c0:      	movups	xmmword ptr [rdx + 0x50], xmm5
      c4:      	movups	xmmword ptr [rdx + 0x40], xmm4
      c8:      	movups	xmmword ptr [rdx + 0x30], xmm3
      cc:      	movups	xmmword ptr [rdx + 0x20], xmm2
      d0:      	movups	xmmword ptr [rdx + 0x10], xmm1
      d4:      	movups	xmmword ptr [rdx], xmm0
      d7:      	add	rcx, 0x108
      de:      	sub	rdx, -0x80
      e2:      	dec	r8
      e5:      	je	0x23c <mag_select_vec2d8_independent+0x23c>
      eb:      	cmp	byte ptr [rcx], 0x0
      ee:      	movups	xmm0, xmmword ptr [rcx + 0x8]
      f2:      	movups	xmmword ptr [rax], xmm0
      f5:      	movups	xmm0, xmmword ptr [rcx + 0x88]
      fc:      	movups	xmmword ptr [r9], xmm0
     100:      	mov	r11, r9
     103:      	jne	0x108 <mag_select_vec2d8_independent+0x108>
     105:      	mov	r11, rax
     108:      	movups	xmm0, xmmword ptr [r11]
     10c:      	movaps	xmmword ptr [rsp + 0x90], xmm0
     114:      	cmp	byte ptr [rcx + 0x1], 0x0
     118:      	movups	xmm0, xmmword ptr [rcx + 0x18]
     11c:      	movups	xmmword ptr [rax], xmm0
     11f:      	movups	xmm0, xmmword ptr [rcx + 0x98]
     126:      	movups	xmmword ptr [r9], xmm0
     12a:      	mov	r11, r9
     12d:      	jne	0x132 <mag_select_vec2d8_independent+0x132>
     12f:      	mov	r11, rax
     132:      	movups	xmm0, xmmword ptr [r11]
     136:      	movaps	xmmword ptr [rsp], xmm0
     13a:      	movups	xmmword ptr [r10], xmm0
     13e:      	cmp	byte ptr [rcx + 0x2], 0x0
     142:      	movups	xmm0, xmmword ptr [rcx + 0x28]
     146:      	movups	xmmword ptr [rax], xmm0
     149:      	movups	xmm0, xmmword ptr [rcx + 0xa8]
     150:      	movups	xmmword ptr [r9], xmm0
     154:      	mov	r11, r9
     157:      	jne	0x15c <mag_select_vec2d8_independent+0x15c>
     159:      	mov	r11, rax
     15c:      	movups	xmm0, xmmword ptr [r11]
     160:      	movaps	xmmword ptr [rsp], xmm0
     164:      	movups	xmmword ptr [r10 + 0x10], xmm0
     169:      	cmp	byte ptr [rcx + 0x3], 0x0
     16d:      	movups	xmm0, xmmword ptr [rcx + 0x38]
     171:      	movups	xmmword ptr [rax], xmm0
     174:      	movups	xmm0, xmmword ptr [rcx + 0xb8]
     17b:      	movups	xmmword ptr [r9], xmm0
     17f:      	mov	r11, r9
     182:      	jne	0x187 <mag_select_vec2d8_independent+0x187>
     184:      	mov	r11, rax
     187:      	movups	xmm0, xmmword ptr [r11]
     18b:      	movaps	xmmword ptr [rsp], xmm0
     18f:      	movups	xmmword ptr [r10 + 0x20], xmm0
     194:      	cmp	byte ptr [rcx + 0x4], 0x0
     198:      	movups	xmm0, xmmword ptr [rcx + 0x48]
     19c:      	movups	xmmword ptr [rax], xmm0
     19f:      	movups	xmm0, xmmword ptr [rcx + 0xc8]
     1a6:      	movups	xmmword ptr [r9], xmm0
     1aa:      	mov	r11, r9
     1ad:      	jne	0x1b2 <mag_select_vec2d8_independent+0x1b2>
     1af:      	mov	r11, rax
     1b2:      	movups	xmm0, xmmword ptr [r11]
     1b6:      	movaps	xmmword ptr [rsp], xmm0
     1ba:      	movups	xmmword ptr [r10 + 0x30], xmm0
     1bf:      	cmp	byte ptr [rcx + 0x5], 0x0
     1c3:      	movups	xmm0, xmmword ptr [rcx + 0x58]
     1c7:      	movups	xmmword ptr [rax], xmm0
     1ca:      	movups	xmm0, xmmword ptr [rcx + 0xd8]
     1d1:      	movups	xmmword ptr [r9], xmm0
     1d5:      	mov	r11, r9
     1d8:      	jne	0x1dd <mag_select_vec2d8_independent+0x1dd>
     1da:      	mov	r11, rax
     1dd:      	movups	xmm0, xmmword ptr [r11]
     1e1:      	movaps	xmmword ptr [rsp], xmm0
     1e5:      	movups	xmmword ptr [r10 + 0x40], xmm0
     1ea:      	cmp	byte ptr [rcx + 0x6], 0x0
     1ee:      	movups	xmm0, xmmword ptr [rcx + 0x68]
     1f2:      	movups	xmmword ptr [rax], xmm0
     1f5:      	movups	xmm0, xmmword ptr [rcx + 0xe8]
     1fc:      	movups	xmmword ptr [r9], xmm0
     200:      	mov	r11, r9
     203:      	jne	0x208 <mag_select_vec2d8_independent+0x208>
     205:      	mov	r11, rax
     208:      	movups	xmm0, xmmword ptr [r11]
     20c:      	movaps	xmmword ptr [rsp], xmm0
     210:      	movups	xmmword ptr [r10 + 0x50], xmm0
     215:      	cmp	byte ptr [rcx + 0x7], 0x0
     219:      	movups	xmm0, xmmword ptr [rcx + 0x78]
     21d:      	movups	xmmword ptr [rax], xmm0
     220:      	movups	xmm0, xmmword ptr [rcx + 0xf8]
     227:      	movups	xmmword ptr [r9], xmm0
     22b:      	mov	r11, r9
     22e:      	jne	0x40 <mag_select_vec2d8_independent+0x40>
     234:      	mov	r11, rax
     237:      	jmp	0x40 <mag_select_vec2d8_independent+0x40>
     23c:      	movaps	xmm6, xmmword ptr [rsp + 0x110]
     244:      	movaps	xmm7, xmmword ptr [rsp + 0x120]
     24c:      	add	rsp, 0x138
     253:      	ret
0000000000000000 <mag_select_vec2d_independent>:
       0:      	sub	rsp, 0x38
       4:      	test	r8, r8
       7:      	je	0x54 <mag_select_vec2d_independent+0x54>
       9:      	lea	rax, [rsp + 0x18]
       e:      	lea	r9, [rsp + 0x28]
      13:      	jmp	0x38 <mag_select_vec2d_independent+0x38>
      15:      	nop	word ptr cs:[rax + rax]
      20:      	movups	xmm0, xmmword ptr [r10]
      24:      	movaps	xmmword ptr [rsp], xmm0
      28:      	movups	xmmword ptr [rdx], xmm0
      2b:      	add	rcx, 0x28
      2f:      	add	rdx, 0x10
      33:      	dec	r8
      36:      	je	0x54 <mag_select_vec2d_independent+0x54>
      38:      	cmp	byte ptr [rcx], 0x0
      3b:      	movups	xmm0, xmmword ptr [rcx + 0x8]
      3f:      	movups	xmmword ptr [rax], xmm0
      42:      	movups	xmm0, xmmword ptr [rcx + 0x18]
      46:      	movups	xmmword ptr [r9], xmm0
      4a:      	mov	r10, r9
      4d:      	jne	0x20 <mag_select_vec2d_independent+0x20>
      4f:      	mov	r10, rax
      52:      	jmp	0x20 <mag_select_vec2d_independent+0x20>
      54:      	add	rsp, 0x38
      58:      	ret
0000000000000000 <mag_select_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x7c <mag_select_vec2f4_independent+0x7c>
       5:      	nop	word ptr cs:[rax + rax]
      10:      	movd	xmm0, dword ptr [rcx]
      14:      	punpcklbw	xmm0, xmm0      # xmm0 = xmm0[0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7]
      18:      	punpcklwd	xmm0, xmm0      # xmm0 = xmm0[0,0,1,1,2,2,3,3]
      1c:      	movdqu	xmm1, xmmword ptr [rcx + 0x4]
      21:      	movdqu	xmm2, xmmword ptr [rcx + 0x14]
      26:      	movdqu	xmm3, xmmword ptr [rcx + 0x24]
      2b:      	movdqu	xmm4, xmmword ptr [rcx + 0x34]
      30:      	pshufd	xmm5, xmm0, 0x50        # xmm5 = xmm0[0,0,1,1]
      35:      	pslld	xmm5, 0x1f
      3a:      	psrad	xmm5, 0x1f
      3f:      	pand	xmm3, xmm5
      43:      	pandn	xmm5, xmm1
      47:      	por	xmm5, xmm3
      4b:      	pshufd	xmm0, xmm0, 0xfa        # xmm0 = xmm0[2,2,3,3]
      50:      	pslld	xmm0, 0x1f
      55:      	psrad	xmm0, 0x1f
      5a:      	pand	xmm4, xmm0
      5e:      	pandn	xmm0, xmm2
      62:      	por	xmm0, xmm4
      66:      	movdqu	xmmword ptr [rdx + 0x10], xmm0
      6b:      	movdqu	xmmword ptr [rdx], xmm5
      6f:      	add	rcx, 0x44
      73:      	add	rdx, 0x20
      77:      	dec	r8
      7a:      	jne	0x10 <mag_select_vec2f4_independent+0x10>
      7c:      	ret
0000000000000000 <mag_select_vec2f8_independent>:
       0:      	sub	rsp, 0x28
       4:      	movdqa	xmmword ptr [rsp + 0x10], xmm7
       a:      	movdqa	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0xf4 <mag_select_vec2f8_independent+0xf4>
      18:      	add	rdx, 0x20
      1c:      	nop	dword ptr [rax]
      20:      	movd	xmm2, dword ptr [rcx]
      24:      	punpcklbw	xmm2, xmm2      # xmm2 = xmm2[0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7]
      28:      	punpcklwd	xmm2, xmm2      # xmm2 = xmm2[0,0,1,1,2,2,3,3]
      2c:      	movdqu	xmm4, xmmword ptr [rcx + 0x48]
      31:      	movdqu	xmm5, xmmword ptr [rcx + 0x58]
      36:      	pshufd	xmm0, xmm2, 0xfa        # xmm0 = xmm2[2,2,3,3]
      3b:      	pslld	xmm0, 0x1f
      40:      	psrad	xmm0, 0x1f
      45:      	movdqu	xmm6, xmmword ptr [rcx + 0x8]
      4a:      	movdqu	xmm7, xmmword ptr [rcx + 0x18]
      4f:      	movdqu	xmm1, xmmword ptr [rcx + 0x28]
      54:      	movdqu	xmm3, xmmword ptr [rcx + 0x38]
      59:      	pand	xmm5, xmm0
      5d:      	pandn	xmm0, xmm7
      61:      	por	xmm0, xmm5
      65:      	pshufd	xmm2, xmm2, 0x50        # xmm2 = xmm2[0,0,1,1]
      6a:      	pslld	xmm2, 0x1f
      6f:      	psrad	xmm2, 0x1f
      74:      	pand	xmm4, xmm2
      78:      	pandn	xmm2, xmm6
      7c:      	por	xmm2, xmm4
      80:      	movd	xmm4, dword ptr [rcx + 0x4]
      85:      	punpcklbw	xmm4, xmm4      # xmm4 = xmm4[0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7]
      89:      	punpcklwd	xmm4, xmm4      # xmm4 = xmm4[0,0,1,1,2,2,3,3]
      8d:      	movdqu	xmm5, xmmword ptr [rcx + 0x68]
      92:      	movdqu	xmm6, xmmword ptr [rcx + 0x78]
      97:      	pshufd	xmm7, xmm4, 0xfa        # xmm7 = xmm4[2,2,3,3]
      9c:      	pslld	xmm7, 0x1f
      a1:      	psrad	xmm7, 0x1f
      a6:      	pand	xmm6, xmm7
      aa:      	pandn	xmm7, xmm3
      ae:      	por	xmm7, xmm6
      b2:      	pshufd	xmm3, xmm4, 0x50        # xmm3 = xmm4[0,0,1,1]
      b7:      	pslld	xmm3, 0x1f
      bc:      	psrad	xmm3, 0x1f
      c1:      	pand	xmm5, xmm3
      c5:      	pandn	xmm3, xmm1
      c9:      	por	xmm3, xmm5
      cd:      	movdqu	xmmword ptr [rdx - 0x20], xmm2
      d2:      	movdqu	xmmword ptr [rdx - 0x10], xmm0
      d7:      	movdqu	xmmword ptr [rdx], xmm3
      db:      	movdqu	xmmword ptr [rdx + 0x10], xmm7
      e0:      	add	rcx, 0x88
      e7:      	add	rdx, 0x40
      eb:      	dec	r8
      ee:      	jne	0x20 <mag_select_vec2f8_independent+0x20>
      f4:      	movaps	xmm6, xmmword ptr [rsp]
      f8:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      fd:      	add	rsp, 0x28
     101:      	ret
0000000000000000 <mag_select_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x73 <mag_select_vec2f_independent+0x73>
       5:      	cmp	r8, 0x1
       9:      	jne	0xf <mag_select_vec2f_independent+0xf>
       b:      	xor	eax, eax
       d:      	jmp	0x57 <mag_select_vec2f_independent+0x57>
       f:      	mov	r9, r8
      12:      	and	r9, -0x2
      16:      	lea	r10, [rcx + 0x20]
      1a:      	xor	eax, eax
      1c:      	nop	dword ptr [rax]
      20:      	movzx	r11d, byte ptr [r10 - 0x20]
      25:      	shl	r11d, 0x3
      29:      	or	r11, -0x1c
      2d:      	mov	r11, qword ptr [r10 + r11]
      31:      	mov	qword ptr [rdx + 8*rax], r11
      35:      	cmp	byte ptr [r10 - 0xc], 0x0
      3a:      	lea	r11, [r10 - 0x8]
      3e:      	cmovne	r11, r10
      42:      	mov	r11, qword ptr [r11]
      45:      	mov	qword ptr [rdx + 8*rax + 0x8], r11
      4a:      	add	rax, 0x2
      4e:      	add	r10, 0x28
      52:      	cmp	r9, rax
      55:      	jne	0x20 <mag_select_vec2f_independent+0x20>
      57:      	test	r8b, 0x1
      5b:      	je	0x73 <mag_select_vec2f_independent+0x73>
      5d:      	lea	r8, [rax + 4*rax]
      61:      	lea	r9, [rcx + 4*r8]
      65:      	movzx	ecx, byte ptr [rcx + 4*r8]
      6a:      	mov	rcx, qword ptr [r9 + 8*rcx + 0x4]
      6f:      	mov	qword ptr [rdx + 8*rax], rcx
      73:      	ret
0000000000000000 <mag_step_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x83 <mag_step_vec2d2_independent+0x83>
       5:      	mov	eax, 0x18
       a:      	movsd	xmm0, qword ptr [rip]   # 0x12 <mag_step_vec2d2_independent+0x12>
		000000000000000e:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      12:      	nop	word ptr cs:[rax + rax]
      20:      	movsd	xmm1, qword ptr [rcx + 2*rax - 0x10]
      26:      	movsd	xmm2, qword ptr [rcx + 2*rax - 0x8]
      2c:      	cmplesd	xmm1, qword ptr [rcx + 2*rax - 0x30]
      33:      	cmplesd	xmm2, qword ptr [rcx + 2*rax - 0x28]
      3a:      	andpd	xmm1, xmm0
      3e:      	andpd	xmm2, xmm0
      42:      	movsd	xmm3, qword ptr [rcx + 2*rax]
      47:      	movsd	xmm4, qword ptr [rcx + 2*rax + 0x8]
      4d:      	cmplesd	xmm3, qword ptr [rcx + 2*rax - 0x20]
      54:      	cmplesd	xmm4, qword ptr [rcx + 2*rax - 0x18]
      5b:      	andpd	xmm3, xmm0
      5f:      	andpd	xmm4, xmm0
      63:      	movlpd	qword ptr [rdx + rax - 0x18], xmm1
      69:      	movlpd	qword ptr [rdx + rax - 0x10], xmm2
      6f:      	movlpd	qword ptr [rdx + rax - 0x8], xmm3
      75:      	movlpd	qword ptr [rdx + rax], xmm4
      7a:      	add	rax, 0x20
      7e:      	dec	r8
      81:      	jne	0x20 <mag_step_vec2d2_independent+0x20>
      83:      	ret
0000000000000000 <mag_step_vec2d4_independent>:
       0:      	sub	rsp, 0x38
       4:      	movapd	xmmword ptr [rsp + 0x20], xmm8
       b:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      11:      	movapd	xmmword ptr [rsp], xmm6
      16:      	test	r8, r8
      19:      	je	0xf7 <mag_step_vec2d4_independent+0xf7>
      1f:      	mov	eax, 0x38
      24:      	movsd	xmm0, qword ptr [rip]   # 0x2c <mag_step_vec2d4_independent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      2c:      	nop	dword ptr [rax]
      30:      	movsd	xmm1, qword ptr [rcx + 2*rax - 0x30]
      36:      	movsd	xmm2, qword ptr [rcx + 2*rax - 0x28]
      3c:      	cmplesd	xmm1, qword ptr [rcx + 2*rax - 0x70]
      43:      	cmplesd	xmm2, qword ptr [rcx + 2*rax - 0x68]
      4a:      	andpd	xmm1, xmm0
      4e:      	andpd	xmm2, xmm0
      52:      	movsd	xmm3, qword ptr [rcx + 2*rax - 0x20]
      58:      	movsd	xmm4, qword ptr [rcx + 2*rax - 0x18]
      5e:      	cmplesd	xmm3, qword ptr [rcx + 2*rax - 0x60]
      65:      	cmplesd	xmm4, qword ptr [rcx + 2*rax - 0x58]
      6c:      	andpd	xmm3, xmm0
      70:      	andpd	xmm4, xmm0
      74:      	movsd	xmm5, qword ptr [rcx + 2*rax - 0x10]
      7a:      	movsd	xmm6, qword ptr [rcx + 2*rax - 0x8]
      80:      	cmplesd	xmm5, qword ptr [rcx + 2*rax - 0x50]
      87:      	cmplesd	xmm6, qword ptr [rcx + 2*rax - 0x48]
      8e:      	andpd	xmm5, xmm0
      92:      	andpd	xmm6, xmm0
      96:      	movsd	xmm7, qword ptr [rcx + 2*rax]
      9b:      	movsd	xmm8, qword ptr [rcx + 2*rax + 0x8]
      a2:      	cmplesd	xmm7, qword ptr [rcx + 2*rax - 0x40]
      a9:      	cmplesd	xmm8, qword ptr [rcx + 2*rax - 0x38]
      b1:      	andpd	xmm7, xmm0
      b5:      	andpd	xmm8, xmm0
      ba:      	movlpd	qword ptr [rdx + rax - 0x38], xmm1
      c0:      	movlpd	qword ptr [rdx + rax - 0x30], xmm2
      c6:      	movlpd	qword ptr [rdx + rax - 0x28], xmm3
      cc:      	movlpd	qword ptr [rdx + rax - 0x20], xmm4
      d2:      	movlpd	qword ptr [rdx + rax - 0x18], xmm5
      d8:      	movlpd	qword ptr [rdx + rax - 0x10], xmm6
      de:      	movlpd	qword ptr [rdx + rax - 0x8], xmm7
      e4:      	movlpd	qword ptr [rdx + rax], xmm8
      ea:      	add	rax, 0x40
      ee:      	dec	r8
      f1:      	jne	0x30 <mag_step_vec2d4_independent+0x30>
      f7:      	movaps	xmm6, xmmword ptr [rsp]
      fb:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     100:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     106:      	add	rsp, 0x38
     10a:      	ret
0000000000000000 <mag_step_vec2d8_independent>:
       0:      	sub	rsp, 0xb8
       7:      	movapd	xmmword ptr [rsp + 0xa0], xmm15
      11:      	movapd	xmmword ptr [rsp + 0x90], xmm14
      1b:      	movapd	xmmword ptr [rsp + 0x80], xmm13
      25:      	movapd	xmmword ptr [rsp + 0x70], xmm12
      2c:      	movapd	xmmword ptr [rsp + 0x60], xmm11
      33:      	movapd	xmmword ptr [rsp + 0x50], xmm10
      3a:      	movapd	xmmword ptr [rsp + 0x40], xmm9
      41:      	movapd	xmmword ptr [rsp + 0x30], xmm8
      48:      	movapd	xmmword ptr [rsp + 0x20], xmm7
      4e:      	movapd	xmmword ptr [rsp + 0x10], xmm6
      54:      	test	r8, r8
      57:      	je	0x247 <mag_step_vec2d8_independent+0x247>
      5d:      	mov	eax, 0x78
      62:      	nop	word ptr cs:[rax + rax]
      70:      	movsd	xmm2, qword ptr [rcx + 2*rax - 0x70]
      76:      	movsd	xmm0, qword ptr [rcx + 2*rax - 0x68]
      7c:      	cmplesd	xmm2, qword ptr [rcx + 2*rax - 0xf0]
      86:      	cmplesd	xmm0, qword ptr [rcx + 2*rax - 0xe8]
      90:      	movapd	xmmword ptr [rsp], xmm0
      95:      	movsd	xmm4, qword ptr [rcx + 2*rax - 0x60]
      9b:      	movsd	xmm3, qword ptr [rcx + 2*rax - 0x58]
      a1:      	cmplesd	xmm4, qword ptr [rcx + 2*rax - 0xe0]
      ab:      	cmplesd	xmm3, qword ptr [rcx + 2*rax - 0xd8]
      b5:      	movsd	xmm6, qword ptr [rcx + 2*rax - 0x50]
      bb:      	movsd	xmm5, qword ptr [rcx + 2*rax - 0x48]
      c1:      	cmplesd	xmm6, qword ptr [rcx + 2*rax - 0xd0]
      cb:      	cmplesd	xmm5, qword ptr [rcx + 2*rax - 0xc8]
      d5:      	movsd	xmm8, qword ptr [rcx + 2*rax - 0x40]
      dc:      	movsd	xmm7, qword ptr [rcx + 2*rax - 0x38]
      e2:      	cmplesd	xmm8, qword ptr [rcx + 2*rax - 0xc0]
      ed:      	cmplesd	xmm7, qword ptr [rcx + 2*rax - 0xb8]
      f7:      	movsd	xmm10, qword ptr [rcx + 2*rax - 0x30]
      fe:      	movsd	xmm9, qword ptr [rcx + 2*rax - 0x28]
     105:      	cmplesd	xmm10, qword ptr [rcx + 2*rax - 0xb0]
     110:      	cmplesd	xmm9, qword ptr [rcx + 2*rax - 0xa8]
     11b:      	movsd	xmm12, qword ptr [rcx + 2*rax - 0x20]
     122:      	movsd	xmm11, qword ptr [rcx + 2*rax - 0x18]
     129:      	cmplesd	xmm12, qword ptr [rcx + 2*rax - 0xa0]
     134:      	cmplesd	xmm11, qword ptr [rcx + 2*rax - 0x98]
     13f:      	movsd	xmm14, qword ptr [rcx + 2*rax - 0x10]
     146:      	movsd	xmm13, qword ptr [rcx + 2*rax - 0x8]
     14d:      	cmplesd	xmm14, qword ptr [rcx + 2*rax - 0x90]
     158:      	cmplesd	xmm13, qword ptr [rcx + 2*rax - 0x88]
     163:      	movsd	xmm0, qword ptr [rip]   # 0x16b <mag_step_vec2d8_independent+0x16b>
		0000000000000167:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     16b:      	andpd	xmm2, xmm0
     16f:      	movsd	xmm15, qword ptr [rcx + 2*rax]
     175:      	cmplesd	xmm15, qword ptr [rcx + 2*rax - 0x80]
     17d:      	movsd	xmm1, qword ptr [rcx + 2*rax + 0x8]
     183:      	cmplesd	xmm1, qword ptr [rcx + 2*rax - 0x78]
     18a:      	movlpd	qword ptr [rdx + rax - 0x78], xmm2
     190:      	movapd	xmm2, xmmword ptr [rsp]
     195:      	andpd	xmm2, xmm0
     199:      	movlpd	qword ptr [rdx + rax - 0x70], xmm2
     19f:      	andpd	xmm4, xmm0
     1a3:      	movlpd	qword ptr [rdx + rax - 0x68], xmm4
     1a9:      	andpd	xmm3, xmm0
     1ad:      	movlpd	qword ptr [rdx + rax - 0x60], xmm3
     1b3:      	andpd	xmm6, xmm0
     1b7:      	movlpd	qword ptr [rdx + rax - 0x58], xmm6
     1bd:      	andpd	xmm5, xmm0
     1c1:      	movlpd	qword ptr [rdx + rax - 0x50], xmm5
     1c7:      	andpd	xmm8, xmm0
     1cc:      	movlpd	qword ptr [rdx + rax - 0x48], xmm8
     1d3:      	andpd	xmm7, xmm0
     1d7:      	movlpd	qword ptr [rdx + rax - 0x40], xmm7
     1dd:      	andpd	xmm10, xmm0
     1e2:      	movlpd	qword ptr [rdx + rax - 0x38], xmm10
     1e9:      	andpd	xmm9, xmm0
     1ee:      	movlpd	qword ptr [rdx + rax - 0x30], xmm9
     1f5:      	andpd	xmm12, xmm0
     1fa:      	movlpd	qword ptr [rdx + rax - 0x28], xmm12
     201:      	andpd	xmm11, xmm0
     206:      	movlpd	qword ptr [rdx + rax - 0x20], xmm11
     20d:      	andpd	xmm14, xmm0
     212:      	movlpd	qword ptr [rdx + rax - 0x18], xmm14
     219:      	andpd	xmm13, xmm0
     21e:      	movlpd	qword ptr [rdx + rax - 0x10], xmm13
     225:      	andpd	xmm15, xmm0
     22a:      	movlpd	qword ptr [rdx + rax - 0x8], xmm15
     231:      	andpd	xmm1, xmm0
     235:      	movlpd	qword ptr [rdx + rax], xmm1
     23a:      	sub	rax, -0x80
     23e:      	dec	r8
     241:      	jne	0x70 <mag_step_vec2d8_independent+0x70>
     247:      	movaps	xmm6, xmmword ptr [rsp + 0x10]
     24c:      	movaps	xmm7, xmmword ptr [rsp + 0x20]
     251:      	movaps	xmm8, xmmword ptr [rsp + 0x30]
     257:      	movaps	xmm9, xmmword ptr [rsp + 0x40]
     25d:      	movaps	xmm10, xmmword ptr [rsp + 0x50]
     263:      	movaps	xmm11, xmmword ptr [rsp + 0x60]
     269:      	movaps	xmm12, xmmword ptr [rsp + 0x70]
     26f:      	movaps	xmm13, xmmword ptr [rsp + 0x80]
     278:      	movaps	xmm14, xmmword ptr [rsp + 0x90]
     281:      	movaps	xmm15, xmmword ptr [rsp + 0xa0]
     28a:      	add	rsp, 0xb8
     291:      	ret
0000000000000000 <mag_step_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x55 <mag_step_vec2d_independent+0x55>
       5:      	mov	eax, 0x8
       a:      	movsd	xmm0, qword ptr [rip]   # 0x12 <mag_step_vec2d_independent+0x12>
		000000000000000e:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      12:      	nop	word ptr cs:[rax + rax]
      20:      	movsd	xmm1, qword ptr [rcx + 2*rax]
      25:      	movsd	xmm2, qword ptr [rcx + 2*rax + 0x8]
      2b:      	cmplesd	xmm1, qword ptr [rcx + 2*rax - 0x10]
      32:      	andpd	xmm1, xmm0
      36:      	cmplesd	xmm2, qword ptr [rcx + 2*rax - 0x8]
      3d:      	andpd	xmm2, xmm0
      41:      	movlpd	qword ptr [rdx + rax - 0x8], xmm1
      47:      	movlpd	qword ptr [rdx + rax], xmm2
      4c:      	add	rax, 0x10
      50:      	dec	r8
      53:      	jne	0x20 <mag_step_vec2d_independent+0x20>
      55:      	ret
0000000000000000 <mag_step_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x43 <mag_step_vec2f4_independent+0x43>
       5:      	xor	eax, eax
       7:      	movaps	xmm0, xmmword ptr [rip] # 0xe <mag_step_vec2f4_independent+0xe>
		000000000000000a:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
       e:      	nop
      10:      	movups	xmm1, xmmword ptr [rcx + 2*rax]
      14:      	movups	xmm2, xmmword ptr [rcx + 2*rax + 0x10]
      19:      	movups	xmm3, xmmword ptr [rcx + 2*rax + 0x20]
      1e:      	cmpleps	xmm3, xmm1
      22:      	movups	xmm1, xmmword ptr [rcx + 2*rax + 0x30]
      27:      	cmpleps	xmm1, xmm2
      2b:      	andps	xmm3, xmm0
      2e:      	andps	xmm1, xmm0
      31:      	movups	xmmword ptr [rdx + rax + 0x10], xmm1
      36:      	movups	xmmword ptr [rdx + rax], xmm3
      3a:      	add	rax, 0x20
      3e:      	dec	r8
      41:      	jne	0x10 <mag_step_vec2f4_independent+0x10>
      43:      	ret
0000000000000000 <mag_step_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x7f <mag_step_vec2f8_independent+0x7f>
       5:      	mov	eax, 0x20
       a:      	movaps	xmm0, xmmword ptr [rip] # 0x11 <mag_step_vec2f8_independent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
      11:      	nop	word ptr cs:[rax + rax]
      20:      	movups	xmm1, xmmword ptr [rcx + 2*rax]
      24:      	movups	xmm2, xmmword ptr [rcx + 2*rax + 0x10]
      29:      	movups	xmm3, xmmword ptr [rcx + 2*rax - 0x40]
      2e:      	cmpleps	xmm1, xmm3
      32:      	movups	xmm3, xmmword ptr [rcx + 2*rax - 0x30]
      37:      	cmpleps	xmm2, xmm3
      3b:      	movups	xmm3, xmmword ptr [rcx + 2*rax - 0x20]
      40:      	movups	xmm4, xmmword ptr [rcx + 2*rax - 0x10]
      45:      	andps	xmm2, xmm0
      48:      	andps	xmm1, xmm0
      4b:      	movups	xmm5, xmmword ptr [rcx + 2*rax + 0x20]
      50:      	cmpleps	xmm5, xmm3
      54:      	movups	xmm3, xmmword ptr [rcx + 2*rax + 0x30]
      59:      	cmpleps	xmm3, xmm4
      5d:      	andps	xmm3, xmm0
      60:      	andps	xmm5, xmm0
      63:      	movups	xmmword ptr [rdx + rax - 0x20], xmm1
      68:      	movups	xmmword ptr [rdx + rax - 0x10], xmm2
      6d:      	movups	xmmword ptr [rdx + rax], xmm5
      71:      	movups	xmmword ptr [rdx + rax + 0x10], xmm3
      76:      	add	rax, 0x40
      7a:      	dec	r8
      7d:      	jne	0x20 <mag_step_vec2f8_independent+0x20>
      7f:      	ret
0000000000000000 <mag_step_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x5c <mag_step_vec2f_independent+0x5c>
       5:      	add	rcx, 0x8
       9:      	xor	eax, eax
       b:      	movss	xmm0, dword ptr [rip]   # 0x13 <mag_step_vec2f_independent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f800000
      13:      	nop	word ptr cs:[rax + rax]
      20:      	movss	xmm1, dword ptr [rcx]
      24:      	movss	xmm2, dword ptr [rcx + 0x4]
      29:      	cmpless	xmm1, dword ptr [rcx - 0x8]
      2f:      	andps	xmm1, xmm0
      32:      	cmpless	xmm2, dword ptr [rcx - 0x4]
      38:      	andps	xmm2, xmm0
      3b:      	movd	r9d, xmm1
      40:      	movd	r10d, xmm2
      45:      	shl	r10, 0x20
      49:      	or	r9, r10
      4c:      	mov	qword ptr [rdx + 8*rax], r9
      50:      	inc	rax
      53:      	add	rcx, 0x10
      57:      	cmp	r8, rax
      5a:      	jne	0x20 <mag_step_vec2f_independent+0x20>
      5c:      	ret
0000000000000000 <mag_swizzle_yx_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x9f <mag_swizzle_yx_vec2d2_independent+0x9f>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <mag_swizzle_yx_vec2d2_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x7b <mag_swizzle_yx_vec2d2_independent+0x7b>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x30
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x30]
      36:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x20]
      3c:      	shufps	xmm0, xmm0, 0x4e        # xmm0 = xmm0[2,3,0,1]
      40:      	movups	xmmword ptr [rdx + r10 - 0x30], xmm0
      46:      	shufps	xmm1, xmm1, 0x4e        # xmm1 = xmm1[2,3,0,1]
      4a:      	movups	xmmword ptr [rdx + r10 - 0x20], xmm1
      50:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x10]
      56:      	movups	xmm1, xmmword ptr [rcx + r10]
      5b:      	shufps	xmm0, xmm0, 0x4e        # xmm0 = xmm0[2,3,0,1]
      5f:      	movups	xmmword ptr [rdx + r10 - 0x10], xmm0
      65:      	shufps	xmm1, xmm1, 0x4e        # xmm1 = xmm1[2,3,0,1]
      69:      	movups	xmmword ptr [rdx + r10], xmm1
      6e:      	add	rax, 0x2
      72:      	add	r10, 0x40
      76:      	cmp	r9, rax
      79:      	jne	0x30 <mag_swizzle_yx_vec2d2_independent+0x30>
      7b:      	test	r8b, 0x1
      7f:      	je	0x9f <mag_swizzle_yx_vec2d2_independent+0x9f>
      81:      	shl	rax, 0x5
      85:      	movups	xmm0, xmmword ptr [rcx + rax]
      89:      	movups	xmm1, xmmword ptr [rcx + rax + 0x10]
      8e:      	shufps	xmm0, xmm0, 0x4e        # xmm0 = xmm0[2,3,0,1]
      92:      	movups	xmmword ptr [rdx + rax], xmm0
      96:      	shufps	xmm1, xmm1, 0x4e        # xmm1 = xmm1[2,3,0,1]
      9a:      	movups	xmmword ptr [rdx + rax + 0x10], xmm1
      9f:      	ret
0000000000000000 <mag_swizzle_yx_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x4f <mag_swizzle_yx_vec2d4_independent+0x4f>
       5:      	mov	eax, 0x30
       a:      	nop	word ptr [rax + rax]
      10:      	movups	xmm0, xmmword ptr [rcx + rax - 0x30]
      15:      	movups	xmm1, xmmword ptr [rcx + rax - 0x20]
      1a:      	movups	xmm2, xmmword ptr [rcx + rax - 0x10]
      1f:      	movups	xmm3, xmmword ptr [rcx + rax]
      23:      	shufps	xmm0, xmm0, 0x4e        # xmm0 = xmm0[2,3,0,1]
      27:      	shufps	xmm1, xmm1, 0x4e        # xmm1 = xmm1[2,3,0,1]
      2b:      	shufps	xmm2, xmm2, 0x4e        # xmm2 = xmm2[2,3,0,1]
      2f:      	movups	xmmword ptr [rdx + rax - 0x30], xmm0
      34:      	movups	xmmword ptr [rdx + rax - 0x20], xmm1
      39:      	movups	xmmword ptr [rdx + rax - 0x10], xmm2
      3e:      	shufps	xmm3, xmm3, 0x4e        # xmm3 = xmm3[2,3,0,1]
      42:      	movups	xmmword ptr [rdx + rax], xmm3
      46:      	add	rax, 0x40
      4a:      	dec	r8
      4d:      	jne	0x10 <mag_swizzle_yx_vec2d4_independent+0x10>
      4f:      	ret
0000000000000000 <mag_swizzle_yx_vec2d8_independent>:
       0:      	sub	rsp, 0x28
       4:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       9:      	movaps	xmmword ptr [rsp], xmm6
       d:      	test	r8, r8
      10:      	je	0x97 <mag_swizzle_yx_vec2d8_independent+0x97>
      16:      	mov	eax, 0x70
      1b:      	nop	dword ptr [rax + rax]
      20:      	movups	xmm0, xmmword ptr [rcx + rax - 0x70]
      25:      	movups	xmm1, xmmword ptr [rcx + rax - 0x60]
      2a:      	movups	xmm2, xmmword ptr [rcx + rax - 0x50]
      2f:      	movups	xmm3, xmmword ptr [rcx + rax - 0x40]
      34:      	shufps	xmm0, xmm0, 0x4e        # xmm0 = xmm0[2,3,0,1]
      38:      	shufps	xmm1, xmm1, 0x4e        # xmm1 = xmm1[2,3,0,1]
      3c:      	shufps	xmm2, xmm2, 0x4e        # xmm2 = xmm2[2,3,0,1]
      40:      	shufps	xmm3, xmm3, 0x4e        # xmm3 = xmm3[2,3,0,1]
      44:      	movups	xmm4, xmmword ptr [rcx + rax - 0x30]
      49:      	shufps	xmm4, xmm4, 0x4e        # xmm4 = xmm4[2,3,0,1]
      4d:      	movups	xmm5, xmmword ptr [rcx + rax - 0x20]
      52:      	shufps	xmm5, xmm5, 0x4e        # xmm5 = xmm5[2,3,0,1]
      56:      	movups	xmm6, xmmword ptr [rcx + rax - 0x10]
      5b:      	shufps	xmm6, xmm6, 0x4e        # xmm6 = xmm6[2,3,0,1]
      5f:      	movups	xmm7, xmmword ptr [rcx + rax]
      63:      	movups	xmmword ptr [rdx + rax - 0x70], xmm0
      68:      	movups	xmmword ptr [rdx + rax - 0x60], xmm1
      6d:      	movups	xmmword ptr [rdx + rax - 0x50], xmm2
      72:      	movups	xmmword ptr [rdx + rax - 0x40], xmm3
      77:      	movups	xmmword ptr [rdx + rax - 0x30], xmm4
      7c:      	movups	xmmword ptr [rdx + rax - 0x20], xmm5
      81:      	movups	xmmword ptr [rdx + rax - 0x10], xmm6
      86:      	shufps	xmm7, xmm7, 0x4e        # xmm7 = xmm7[2,3,0,1]
      8a:      	movups	xmmword ptr [rdx + rax], xmm7
      8e:      	sub	rax, -0x80
      92:      	dec	r8
      95:      	jne	0x20 <mag_swizzle_yx_vec2d8_independent+0x20>
      97:      	movaps	xmm6, xmmword ptr [rsp]
      9b:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      a0:      	add	rsp, 0x28
      a4:      	ret
0000000000000000 <mag_swizzle_yx_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x61 <mag_swizzle_yx_vec2d_independent+0x61>
       5:      	cmp	r8, 0x1
       9:      	jne	0xf <mag_swizzle_yx_vec2d_independent+0xf>
       b:      	xor	eax, eax
       d:      	jmp	0x4b <mag_swizzle_yx_vec2d_independent+0x4b>
       f:      	mov	r9, r8
      12:      	and	r9, -0x2
      16:      	mov	r10d, 0x10
      1c:      	xor	eax, eax
      1e:      	nop
      20:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x10]
      26:      	shufps	xmm0, xmm0, 0x4e        # xmm0 = xmm0[2,3,0,1]
      2a:      	movups	xmmword ptr [rdx + r10 - 0x10], xmm0
      30:      	movups	xmm0, xmmword ptr [rcx + r10]
      35:      	shufps	xmm0, xmm0, 0x4e        # xmm0 = xmm0[2,3,0,1]
      39:      	movups	xmmword ptr [rdx + r10], xmm0
      3e:      	add	rax, 0x2
      42:      	add	r10, 0x20
      46:      	cmp	r9, rax
      49:      	jne	0x20 <mag_swizzle_yx_vec2d_independent+0x20>
      4b:      	test	r8b, 0x1
      4f:      	je	0x61 <mag_swizzle_yx_vec2d_independent+0x61>
      51:      	shl	rax, 0x4
      55:      	movups	xmm0, xmmword ptr [rcx + rax]
      59:      	shufps	xmm0, xmm0, 0x4e        # xmm0 = xmm0[2,3,0,1]
      5d:      	movups	xmmword ptr [rdx + rax], xmm0
      61:      	ret
0000000000000000 <mag_swizzle_yx_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x39 <mag_swizzle_yx_vec2f4_independent+0x39>
       5:      	xor	eax, eax
       7:      	nop	word ptr [rax + rax]
      10:      	movdqu	xmm0, xmmword ptr [rcx + rax]
      15:      	movdqu	xmm1, xmmword ptr [rcx + rax + 0x10]
      1b:      	pshufd	xmm0, xmm0, 0xb1        # xmm0 = xmm0[1,0,3,2]
      20:      	pshufd	xmm1, xmm1, 0xb1        # xmm1 = xmm1[1,0,3,2]
      25:      	movdqu	xmmword ptr [rdx + rax + 0x10], xmm1
      2b:      	movdqu	xmmword ptr [rdx + rax], xmm0
      30:      	add	rax, 0x20
      34:      	dec	r8
      37:      	jne	0x10 <mag_swizzle_yx_vec2f4_independent+0x10>
      39:      	ret
0000000000000000 <mag_swizzle_yx_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x5b <mag_swizzle_yx_vec2f8_independent+0x5b>
       5:      	mov	eax, 0x20
       a:      	nop	word ptr [rax + rax]
      10:      	movdqu	xmm0, xmmword ptr [rcx + rax - 0x20]
      16:      	movdqu	xmm1, xmmword ptr [rcx + rax - 0x10]
      1c:      	movdqu	xmm2, xmmword ptr [rcx + rax]
      21:      	movdqu	xmm3, xmmword ptr [rcx + rax + 0x10]
      27:      	pshufd	xmm1, xmm1, 0xb1        # xmm1 = xmm1[1,0,3,2]
      2c:      	pshufd	xmm0, xmm0, 0xb1        # xmm0 = xmm0[1,0,3,2]
      31:      	pshufd	xmm3, xmm3, 0xb1        # xmm3 = xmm3[1,0,3,2]
      36:      	pshufd	xmm2, xmm2, 0xb1        # xmm2 = xmm2[1,0,3,2]
      3b:      	movdqu	xmmword ptr [rdx + rax - 0x20], xmm0
      41:      	movdqu	xmmword ptr [rdx + rax - 0x10], xmm1
      47:      	movdqu	xmmword ptr [rdx + rax], xmm2
      4c:      	movdqu	xmmword ptr [rdx + rax + 0x10], xmm3
      52:      	add	rax, 0x40
      56:      	dec	r8
      59:      	jne	0x10 <mag_swizzle_yx_vec2f8_independent+0x10>
      5b:      	ret
0000000000000000 <mag_swizzle_yx_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0xef <mag_swizzle_yx_vec2f_independent+0xef>
       9:      	cmp	r8, 0x4
       d:      	setb	al
      10:      	mov	r9, rdx
      13:      	sub	r9, rcx
      16:      	cmp	r9, 0x20
      1a:      	setb	r9b
      1e:      	or	r9b, al
      21:      	je	0x27 <mag_swizzle_yx_vec2f_independent+0x27>
      23:      	xor	eax, eax
      25:      	jmp	0x72 <mag_swizzle_yx_vec2f_independent+0x72>
      27:      	mov	rax, r8
      2a:      	and	rax, -0x4
      2e:      	xor	r9d, r9d
      31:      	nop	word ptr cs:[rax + rax]
      40:      	movdqu	xmm0, xmmword ptr [rcx + 8*r9]
      46:      	movdqu	xmm1, xmmword ptr [rcx + 8*r9 + 0x10]
      4d:      	pshufd	xmm0, xmm0, 0xb1        # xmm0 = xmm0[1,0,3,2]
      52:      	pshufd	xmm1, xmm1, 0xb1        # xmm1 = xmm1[1,0,3,2]
      57:      	movdqu	xmmword ptr [rdx + 8*r9], xmm0
      5d:      	movdqu	xmmword ptr [rdx + 8*r9 + 0x10], xmm1
      64:      	add	r9, 0x4
      68:      	cmp	rax, r9
      6b:      	jne	0x40 <mag_swizzle_yx_vec2f_independent+0x40>
      6d:      	cmp	r8, rax
      70:      	je	0xef <mag_swizzle_yx_vec2f_independent+0xef>
      72:      	mov	r10, r8
      75:      	mov	r9, rax
      78:      	and	r10, 0x3
      7c:      	je	0xa4 <mag_swizzle_yx_vec2f_independent+0xa4>
      7e:      	mov	r9, rax
      81:      	nop	word ptr cs:[rax + rax]
      90:      	mov	r11, qword ptr [rcx + 8*r9]
      94:      	rol	r11, 0x20
      98:      	mov	qword ptr [rdx + 8*r9], r11
      9c:      	inc	r9
      9f:      	dec	r10
      a2:      	jne	0x90 <mag_swizzle_yx_vec2f_independent+0x90>
      a4:      	sub	rax, r8
      a7:      	cmp	rax, -0x4
      ab:      	ja	0xef <mag_swizzle_yx_vec2f_independent+0xef>
      ad:      	nop	dword ptr [rax]
      b0:      	mov	rax, qword ptr [rcx + 8*r9]
      b4:      	rol	rax, 0x20
      b8:      	mov	qword ptr [rdx + 8*r9], rax
      bc:      	mov	rax, qword ptr [rcx + 8*r9 + 0x8]
      c1:      	rol	rax, 0x20
      c5:      	mov	qword ptr [rdx + 8*r9 + 0x8], rax
      ca:      	mov	rax, qword ptr [rcx + 8*r9 + 0x10]
      cf:      	rol	rax, 0x20
      d3:      	mov	qword ptr [rdx + 8*r9 + 0x10], rax
      d8:      	mov	rax, qword ptr [rcx + 8*r9 + 0x18]
      dd:      	rol	rax, 0x20
      e1:      	mov	qword ptr [rdx + 8*r9 + 0x18], rax
      e6:      	add	r9, 0x4
      ea:      	cmp	r8, r9
      ed:      	jne	0xb0 <mag_swizzle_yx_vec2f_independent+0xb0>
      ef:      	ret
