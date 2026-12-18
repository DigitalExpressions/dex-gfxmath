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
      30:      	vmovapd	xmm0, xmmword ptr [rcx + 2*r10 - 0x60]
      37:      	vaddpd	xmm0, xmm0, xmmword ptr [rcx + 2*r10 - 0x40]
      3e:      	vmovapd	xmm1, xmmword ptr [rcx + 2*r10 - 0x50]
      45:      	vaddpd	xmm1, xmm1, xmmword ptr [rcx + 2*r10 - 0x30]
      4c:      	vmovapd	xmmword ptr [rdx + r10 - 0x30], xmm0
      53:      	vmovapd	xmmword ptr [rdx + r10 - 0x20], xmm1
      5a:      	vmovapd	xmm0, xmmword ptr [rcx + 2*r10 - 0x20]
      61:      	vaddpd	xmm0, xmm0, xmmword ptr [rcx + 2*r10]
      67:      	vmovapd	xmm1, xmmword ptr [rcx + 2*r10 - 0x10]
      6e:      	vaddpd	xmm1, xmm1, xmmword ptr [rcx + 2*r10 + 0x10]
      75:      	vmovapd	xmmword ptr [rdx + r10 - 0x10], xmm0
      7c:      	vmovapd	xmmword ptr [rdx + r10], xmm1
      82:      	add	rax, 0x2
      86:      	add	r10, 0x40
      8a:      	cmp	r9, rax
      8d:      	jne	0x30 <dex_add_vec2d2_independent+0x30>
      8f:      	test	r8b, 0x1
      93:      	je	0xc6 <dex_add_vec2d2_independent+0xc6>
      95:      	mov	r8, rax
      98:      	shl	r8, 0x6
      9c:      	vmovapd	xmm0, xmmword ptr [rcx + r8]
      a2:      	vmovapd	xmm1, xmmword ptr [rcx + r8 + 0x10]
      a9:      	vaddpd	xmm0, xmm0, xmmword ptr [rcx + r8 + 0x20]
      b0:      	vaddpd	xmm1, xmm1, xmmword ptr [rcx + r8 + 0x30]
      b7:      	shl	rax, 0x5
      bb:      	vmovapd	xmmword ptr [rdx + rax], xmm0
      c0:      	vmovapd	xmmword ptr [rdx + rax + 0x10], xmm1
      c6:      	ret
0000000000000000 <dex_add_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0xcc <dex_add_vec2d4_independent+0xcc>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_add_vec2d4_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x95 <dex_add_vec2d4_independent+0x95>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0x60
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	vmovapd	ymm0, ymmword ptr [rcx + 2*r10 - 0xc0]
      3a:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx + 2*r10 - 0x80]
      41:      	vmovapd	ymm1, ymmword ptr [rcx + 2*r10 - 0xa0]
      4b:      	vaddpd	ymm1, ymm1, ymmword ptr [rcx + 2*r10 - 0x60]
      52:      	vmovapd	ymmword ptr [rdx + r10 - 0x60], ymm0
      59:      	vmovapd	ymmword ptr [rdx + r10 - 0x40], ymm1
      60:      	vmovapd	ymm0, ymmword ptr [rcx + 2*r10 - 0x40]
      67:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx + 2*r10]
      6d:      	vmovapd	ymm1, ymmword ptr [rcx + 2*r10 - 0x20]
      74:      	vaddpd	ymm1, ymm1, ymmword ptr [rcx + 2*r10 + 0x20]
      7b:      	vmovapd	ymmword ptr [rdx + r10 - 0x20], ymm0
      82:      	vmovapd	ymmword ptr [rdx + r10], ymm1
      88:      	add	rax, 0x2
      8c:      	sub	r10, -0x80
      90:      	cmp	r9, rax
      93:      	jne	0x30 <dex_add_vec2d4_independent+0x30>
      95:      	test	r8b, 0x1
      99:      	je	0xcc <dex_add_vec2d4_independent+0xcc>
      9b:      	mov	r8, rax
      9e:      	shl	r8, 0x7
      a2:      	vmovapd	ymm0, ymmword ptr [rcx + r8]
      a8:      	vmovapd	ymm1, ymmword ptr [rcx + r8 + 0x20]
      af:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx + r8 + 0x40]
      b6:      	vaddpd	ymm1, ymm1, ymmword ptr [rcx + r8 + 0x60]
      bd:      	shl	rax, 0x6
      c1:      	vmovapd	ymmword ptr [rdx + rax], ymm0
      c6:      	vmovapd	ymmword ptr [rdx + rax + 0x20], ymm1
      cc:      	vzeroupper
      cf:      	ret
0000000000000000 <dex_add_vec2d8_independent>:
       0:      	test	r8, r8
       3:      	je	0x65 <dex_add_vec2d8_independent+0x65>
       5:      	mov	eax, 0x60
       a:      	nop	word ptr [rax + rax]
      10:      	vmovapd	ymm0, ymmword ptr [rcx + 2*rax - 0xc0]
      19:      	vmovapd	ymm1, ymmword ptr [rcx + 2*rax - 0xa0]
      22:      	vmovapd	ymm2, ymmword ptr [rcx + 2*rax - 0x80]
      28:      	vmovapd	ymm3, ymmword ptr [rcx + 2*rax - 0x60]
      2e:      	vaddpd	ymm1, ymm1, ymmword ptr [rcx + 2*rax - 0x20]
      34:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx + 2*rax - 0x40]
      3a:      	vaddpd	ymm3, ymm3, ymmword ptr [rcx + 2*rax + 0x20]
      40:      	vaddpd	ymm2, ymm2, ymmword ptr [rcx + 2*rax]
      45:      	vmovapd	ymmword ptr [rdx + rax - 0x60], ymm0
      4b:      	vmovapd	ymmword ptr [rdx + rax - 0x40], ymm1
      51:      	vmovapd	ymmword ptr [rdx + rax - 0x20], ymm2
      57:      	vmovapd	ymmword ptr [rdx + rax], ymm3
      5c:      	sub	rax, -0x80
      60:      	dec	r8
      63:      	jne	0x10 <dex_add_vec2d8_independent+0x10>
      65:      	vzeroupper
      68:      	ret
0000000000000000 <dex_add_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x27 <dex_add_vec2d_dependent+0x27>
       5:      	cmp	r8, 0x1
       9:      	jne	0x39 <dex_add_vec2d_dependent+0x39>
       b:      	vmovsd	xmm1, qword ptr [rip]   # 0x13 <dex_add_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x5
      1c:      	test	r8b, 0x1
      20:      	jne	0xa1 <dex_add_vec2d_dependent+0xa1>
      22:      	jmp	0xb0 <dex_add_vec2d_dependent+0xb0>
      27:      	vxorps	xmm1, xmm1, xmm1
      2b:      	vxorps	xmm0, xmm0, xmm0
      2f:      	vmovsd	qword ptr [rdx], xmm0
      33:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      38:      	ret
      39:      	mov	r9, r8
      3c:      	and	r9, -0x2
      40:      	lea	r10, [rcx + 0x30]
      44:      	vmovsd	xmm0, qword ptr [rip]   # 0x4c <dex_add_vec2d_dependent+0x4c>
		0000000000000048:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      4c:      	xor	eax, eax
      4e:      	vmovsd	xmm1, qword ptr [rip]   # 0x56 <dex_add_vec2d_dependent+0x56>
		0000000000000052:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      56:      	nop	word ptr cs:[rax + rax]
      60:      	vmulsd	xmm0, xmm0, xmm1
      64:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x20]
      6a:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x30]
      70:      	vmulsd	xmm0, xmm0, xmm1
      74:      	vaddsd	xmm0, xmm0, qword ptr [r10]
      79:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x10]
      7f:      	add	rax, 0x2
      83:      	add	r10, 0x40
      87:      	cmp	r9, rax
      8a:      	jne	0x60 <dex_add_vec2d_dependent+0x60>
      8c:      	vmulsd	xmm1, xmm0, qword ptr [rip] # 0x94 <dex_add_vec2d_dependent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      94:      	mov	r9, r8
      97:      	shl	r9, 0x5
      9b:      	test	r8b, 0x1
      9f:      	je	0xb0 <dex_add_vec2d_dependent+0xb0>
      a1:      	shl	rax, 0x5
      a5:      	vaddsd	xmm0, xmm1, qword ptr [rcx + rax + 0x10]
      ab:      	vaddsd	xmm0, xmm0, qword ptr [rcx + rax]
      b0:      	vmovsd	xmm1, qword ptr [rcx + r9 - 0x18]
      b7:      	vaddsd	xmm1, xmm1, qword ptr [rcx + r9 - 0x8]
      be:      	vmovsd	qword ptr [rdx], xmm0
      c2:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      c7:      	ret
0000000000000000 <dex_add_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x162 <dex_add_vec2d_independent+0x162>
       9:      	cmp	r8, 0x8
       d:      	jb	0x39 <dex_add_vec2d_independent+0x39>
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
      33:      	je	0xc1 <dex_add_vec2d_independent+0xc1>
      39:      	xor	eax, eax
      3b:      	mov	r9, rax
      3e:      	or	r9, 0x1
      42:      	test	r8b, 0x1
      46:      	je	0x68 <dex_add_vec2d_independent+0x68>
      48:      	mov	r10, rax
      4b:      	shl	r10, 0x5
      4f:      	shl	rax, 0x4
      53:      	vmovupd	xmm0, xmmword ptr [rcx + r10]
      59:      	vaddpd	xmm0, xmm0, xmmword ptr [rcx + r10 + 0x10]
      60:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      65:      	mov	rax, r9
      68:      	cmp	r8, r9
      6b:      	je	0x162 <dex_add_vec2d_independent+0x162>
      71:      	sub	r8, rax
      74:      	mov	r9, rax
      77:      	shl	r9, 0x5
      7b:      	add	rcx, r9
      7e:      	shl	rax, 0x4
      82:      	add	rdx, rax
      85:      	mov	eax, 0x10
      8a:      	nop	word ptr [rax + rax]
      90:      	vmovupd	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      96:      	vaddpd	xmm0, xmm0, xmmword ptr [rcx + 2*rax - 0x10]
      9c:      	vmovupd	xmmword ptr [rdx + rax - 0x10], xmm0
      a2:      	vmovupd	xmm0, xmmword ptr [rcx + 2*rax]
      a7:      	vaddpd	xmm0, xmm0, xmmword ptr [rcx + 2*rax + 0x10]
      ad:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      b2:      	add	rax, 0x20
      b6:      	add	r8, -0x2
      ba:      	jne	0x90 <dex_add_vec2d_independent+0x90>
      bc:      	jmp	0x162 <dex_add_vec2d_independent+0x162>
      c1:      	mov	rax, r8
      c4:      	and	rax, -0x4
      c8:      	xor	r9d, r9d
      cb:      	mov	r10, rax
      ce:      	nop
      d0:      	vmovupd	ymm0, ymmword ptr [rcx + 2*r9]
      d6:      	vmovupd	ymm1, ymmword ptr [rcx + 2*r9 + 0x20]
      dd:      	vmovupd	ymm2, ymmword ptr [rcx + 2*r9 + 0x40]
      e4:      	vmovupd	ymm3, ymmword ptr [rcx + 2*r9 + 0x60]
      eb:      	vperm2f128	ymm4, ymm0, ymm2, 0x20 # ymm4 = ymm0[0,1],ymm2[0,1]
      f1:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
      f7:      	vperm2f128	ymm0, ymm0, ymm2, 0x31 # ymm0 = ymm0[2,3],ymm2[2,3]
      fd:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
     103:      	vunpcklpd	ymm2, ymm4, ymm5 # ymm2 = ymm4[0],ymm5[0],ymm4[2],ymm5[2]
     107:      	vunpcklpd	ymm3, ymm0, ymm1 # ymm3 = ymm0[0],ymm1[0],ymm0[2],ymm1[2]
     10b:      	vaddpd	ymm2, ymm2, ymm3
     10f:      	vunpckhpd	ymm3, ymm4, ymm5 # ymm3 = ymm4[1],ymm5[1],ymm4[3],ymm5[3]
     113:      	vunpckhpd	ymm0, ymm0, ymm1 # ymm0 = ymm0[1],ymm1[1],ymm0[3],ymm1[3]
     117:      	vaddpd	ymm0, ymm3, ymm0
     11b:      	vpermpd	ymm1, ymm0, 0x60        # ymm1 = ymm0[0,0,2,1]
     121:      	vpermpd	ymm3, ymm2, 0xd4        # ymm3 = ymm2[0,1,1,3]
     127:      	vblendpd	ymm1, ymm3, ymm1, 0xa   # ymm1 = ymm3[0],ymm1[1],ymm3[2],ymm1[3]
     12d:      	vpermpd	ymm0, ymm0, 0xe6        # ymm0 = ymm0[2,1,2,3]
     133:      	vpermpd	ymm2, ymm2, 0xe6        # ymm2 = ymm2[2,1,2,3]
     139:      	vshufpd	ymm0, ymm2, ymm0, 0xc   # ymm0 = ymm2[0],ymm0[0],ymm2[3],ymm0[3]
     13e:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm0
     145:      	vmovupd	ymmword ptr [rdx + r9], ymm1
     14b:      	add	r9, 0x40
     14f:      	add	r10, -0x4
     153:      	jne	0xd0 <dex_add_vec2d_independent+0xd0>
     159:      	cmp	r8, rax
     15c:      	jne	0x3b <dex_add_vec2d_independent+0x3b>
     162:      	vzeroupper
     165:      	ret
0000000000000000 <dex_add_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0xc6 <dex_add_vec2f4_independent+0xc6>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_add_vec2f4_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x8f <dex_add_vec2f4_independent+0x8f>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x30
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	vmovaps	xmm0, xmmword ptr [rcx + 2*r10 - 0x60]
      37:      	vaddps	xmm0, xmm0, xmmword ptr [rcx + 2*r10 - 0x40]
      3e:      	vmovaps	xmm1, xmmword ptr [rcx + 2*r10 - 0x50]
      45:      	vaddps	xmm1, xmm1, xmmword ptr [rcx + 2*r10 - 0x30]
      4c:      	vmovaps	xmmword ptr [rdx + r10 - 0x30], xmm0
      53:      	vmovaps	xmmword ptr [rdx + r10 - 0x20], xmm1
      5a:      	vmovaps	xmm0, xmmword ptr [rcx + 2*r10 - 0x20]
      61:      	vaddps	xmm0, xmm0, xmmword ptr [rcx + 2*r10]
      67:      	vmovaps	xmm1, xmmword ptr [rcx + 2*r10 - 0x10]
      6e:      	vaddps	xmm1, xmm1, xmmword ptr [rcx + 2*r10 + 0x10]
      75:      	vmovaps	xmmword ptr [rdx + r10 - 0x10], xmm0
      7c:      	vmovaps	xmmword ptr [rdx + r10], xmm1
      82:      	add	rax, 0x2
      86:      	add	r10, 0x40
      8a:      	cmp	r9, rax
      8d:      	jne	0x30 <dex_add_vec2f4_independent+0x30>
      8f:      	test	r8b, 0x1
      93:      	je	0xc6 <dex_add_vec2f4_independent+0xc6>
      95:      	mov	r8, rax
      98:      	shl	r8, 0x6
      9c:      	vmovaps	xmm0, xmmword ptr [rcx + r8]
      a2:      	vmovaps	xmm1, xmmword ptr [rcx + r8 + 0x10]
      a9:      	vaddps	xmm0, xmm0, xmmword ptr [rcx + r8 + 0x20]
      b0:      	vaddps	xmm1, xmm1, xmmword ptr [rcx + r8 + 0x30]
      b7:      	shl	rax, 0x5
      bb:      	vmovaps	xmmword ptr [rdx + rax], xmm0
      c0:      	vmovaps	xmmword ptr [rdx + rax + 0x10], xmm1
      c6:      	ret
0000000000000000 <dex_add_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0xcc <dex_add_vec2f8_independent+0xcc>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_add_vec2f8_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x95 <dex_add_vec2f8_independent+0x95>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0x60
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	vmovaps	ymm0, ymmword ptr [rcx + 2*r10 - 0xc0]
      3a:      	vaddps	ymm0, ymm0, ymmword ptr [rcx + 2*r10 - 0x80]
      41:      	vmovaps	ymm1, ymmword ptr [rcx + 2*r10 - 0xa0]
      4b:      	vaddps	ymm1, ymm1, ymmword ptr [rcx + 2*r10 - 0x60]
      52:      	vmovaps	ymmword ptr [rdx + r10 - 0x60], ymm0
      59:      	vmovaps	ymmword ptr [rdx + r10 - 0x40], ymm1
      60:      	vmovaps	ymm0, ymmword ptr [rcx + 2*r10 - 0x40]
      67:      	vaddps	ymm0, ymm0, ymmword ptr [rcx + 2*r10]
      6d:      	vmovaps	ymm1, ymmword ptr [rcx + 2*r10 - 0x20]
      74:      	vaddps	ymm1, ymm1, ymmword ptr [rcx + 2*r10 + 0x20]
      7b:      	vmovaps	ymmword ptr [rdx + r10 - 0x20], ymm0
      82:      	vmovaps	ymmword ptr [rdx + r10], ymm1
      88:      	add	rax, 0x2
      8c:      	sub	r10, -0x80
      90:      	cmp	r9, rax
      93:      	jne	0x30 <dex_add_vec2f8_independent+0x30>
      95:      	test	r8b, 0x1
      99:      	je	0xcc <dex_add_vec2f8_independent+0xcc>
      9b:      	mov	r8, rax
      9e:      	shl	r8, 0x7
      a2:      	vmovaps	ymm0, ymmword ptr [rcx + r8]
      a8:      	vmovaps	ymm1, ymmword ptr [rcx + r8 + 0x20]
      af:      	vaddps	ymm0, ymm0, ymmword ptr [rcx + r8 + 0x40]
      b6:      	vaddps	ymm1, ymm1, ymmword ptr [rcx + r8 + 0x60]
      bd:      	shl	rax, 0x6
      c1:      	vmovaps	ymmword ptr [rdx + rax], ymm0
      c6:      	vmovaps	ymmword ptr [rdx + rax + 0x20], ymm1
      cc:      	vzeroupper
      cf:      	ret
0000000000000000 <dex_add_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x27 <dex_add_vec2f_dependent+0x27>
       5:      	cmp	r8, 0x1
       9:      	jne	0x39 <dex_add_vec2f_dependent+0x39>
       b:      	vmovss	xmm1, dword ptr [rip]   # 0x13 <dex_add_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3b800000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x4
      1c:      	test	r8b, 0x1
      20:      	jne	0xa1 <dex_add_vec2f_dependent+0xa1>
      22:      	jmp	0xb0 <dex_add_vec2f_dependent+0xb0>
      27:      	vxorps	xmm0, xmm0, xmm0
      2b:      	vxorps	xmm1, xmm1, xmm1
      2f:      	vmovss	dword ptr [rdx], xmm0
      33:      	vmovss	dword ptr [rdx + 0x4], xmm1
      38:      	ret
      39:      	mov	r9, r8
      3c:      	and	r9, -0x2
      40:      	lea	r10, [rcx + 0x18]
      44:      	vmovss	xmm0, dword ptr [rip]   # 0x4c <dex_add_vec2f_dependent+0x4c>
		0000000000000048:  IMAGE_REL_AMD64_REL32	__real@3e800000
      4c:      	xor	eax, eax
      4e:      	vmovss	xmm1, dword ptr [rip]   # 0x56 <dex_add_vec2f_dependent+0x56>
		0000000000000052:  IMAGE_REL_AMD64_REL32	__real@3c800000
      56:      	nop	word ptr cs:[rax + rax]
      60:      	vmulss	xmm0, xmm0, xmm1
      64:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x10]
      6a:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x18]
      70:      	vmulss	xmm0, xmm0, xmm1
      74:      	vaddss	xmm0, xmm0, dword ptr [r10]
      79:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x8]
      7f:      	add	rax, 0x2
      83:      	add	r10, 0x20
      87:      	cmp	r9, rax
      8a:      	jne	0x60 <dex_add_vec2f_dependent+0x60>
      8c:      	vmulss	xmm1, xmm0, dword ptr [rip] # 0x94 <dex_add_vec2f_dependent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3c800000
      94:      	mov	r9, r8
      97:      	shl	r9, 0x4
      9b:      	test	r8b, 0x1
      9f:      	je	0xb0 <dex_add_vec2f_dependent+0xb0>
      a1:      	shl	rax, 0x4
      a5:      	vaddss	xmm0, xmm1, dword ptr [rcx + rax + 0x8]
      ab:      	vaddss	xmm0, xmm0, dword ptr [rcx + rax]
      b0:      	vmovss	xmm1, dword ptr [rcx + r9 - 0xc]
      b7:      	vaddss	xmm1, xmm1, dword ptr [rcx + r9 - 0x4]
      be:      	vmovss	dword ptr [rdx], xmm0
      c2:      	vmovss	dword ptr [rdx + 0x4], xmm1
      c7:      	ret
0000000000000000 <dex_add_vec2f_independent>:
       0:      	sub	rsp, 0xa8
       7:      	vmovaps	xmmword ptr [rsp + 0x90], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0x80], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0x70], xmm13
      1f:      	vmovaps	xmmword ptr [rsp + 0x60], xmm12
      25:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
      2b:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      31:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      37:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      3d:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      43:      	vmovaps	xmmword ptr [rsp], xmm6
      48:      	test	r8, r8
      4b:      	je	0x249 <dex_add_vec2f_independent+0x249>
      51:      	cmp	r8, 0x8
      55:      	jb	0x7b <dex_add_vec2f_independent+0x7b>
      57:      	lea	rax, [rdx + 8*r8]
      5b:      	mov	r9, r8
      5e:      	shl	r9, 0x4
      62:      	add	r9, rcx
      65:      	cmp	rdx, r9
      68:      	setb	r9b
      6c:      	cmp	rcx, rax
      6f:      	setb	al
      72:      	test	r9b, al
      75:      	je	0x108 <dex_add_vec2f_independent+0x108>
      7b:      	xor	eax, eax
      7d:      	mov	r9, rax
      80:      	or	r9, 0x1
      84:      	test	r8b, 0x1
      88:      	je	0xaa <dex_add_vec2f_independent+0xaa>
      8a:      	mov	r10, rax
      8d:      	shl	r10, 0x4
      91:      	vmovsd	xmm0, qword ptr [rcx + r10]
      97:      	vmovsd	xmm1, qword ptr [rcx + r10 + 0x8]
      9e:      	vaddps	xmm0, xmm0, xmm1
      a2:      	vmovlps	qword ptr [rdx + 8*rax], xmm0
      a7:      	mov	rax, r9
      aa:      	cmp	r8, r9
      ad:      	je	0x249 <dex_add_vec2f_independent+0x249>
      b3:      	mov	r9, rax
      b6:      	shl	r9, 0x4
      ba:      	add	rcx, r9
      bd:      	add	rcx, 0x18
      c1:      	nop	word ptr cs:[rax + rax]
      d0:      	vmovsd	xmm0, qword ptr [rcx - 0x18]
      d5:      	vmovsd	xmm1, qword ptr [rcx - 0x10]
      da:      	vaddps	xmm0, xmm0, xmm1
      de:      	vmovlps	qword ptr [rdx + 8*rax], xmm0
      e3:      	vmovsd	xmm0, qword ptr [rcx - 0x8]
      e8:      	vmovsd	xmm1, qword ptr [rcx]
      ec:      	vaddps	xmm0, xmm0, xmm1
      f0:      	vmovlps	qword ptr [rdx + 8*rax + 0x8], xmm0
      f6:      	add	rax, 0x2
      fa:      	add	rcx, 0x20
      fe:      	cmp	r8, rax
     101:      	jne	0xd0 <dex_add_vec2f_independent+0xd0>
     103:      	jmp	0x249 <dex_add_vec2f_independent+0x249>
     108:      	mov	rax, r8
     10b:      	and	rax, -0x8
     10f:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x118 <dex_add_vec2f_independent+0x118>
		0000000000000114:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     118:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x121 <dex_add_vec2f_independent+0x121>
		000000000000011d:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     121:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x12a <dex_add_vec2f_independent+0x12a>
		0000000000000126:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     12a:      	xor	r9d, r9d
     12d:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x136 <dex_add_vec2f_independent+0x136>
		0000000000000132:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     136:      	mov	r10, rcx
     139:      	nop	dword ptr [rax]
     140:      	vmovups	ymm4, ymmword ptr [r10]
     145:      	vmovups	ymm7, ymmword ptr [r10 + 0x20]
     14b:      	vmovups	ymm5, ymmword ptr [r10 + 0x40]
     151:      	vmovups	ymm6, ymmword ptr [r10 + 0x60]
     157:      	vpermps	ymm8, ymm0, ymm6
     15c:      	vpermps	ymm9, ymm0, ymm5
     161:      	vblendps	ymm8, ymm9, ymm8, 0xc0  # ymm8 = ymm9[0,1,2,3,4,5],ymm8[6,7]
     167:      	vpermps	ymm9, ymm0, ymm7
     16c:      	vmovups	xmm10, xmmword ptr [r10]
     171:      	vmovups	xmm11, xmmword ptr [r10 + 0x10]
     177:      	vmovups	xmm12, xmmword ptr [r10 + 0x20]
     17d:      	vunpcklps	xmm13, xmm10, xmm11 # xmm13 = xmm10[0],xmm11[0],xmm10[1],xmm11[1]
     182:      	vblendps	xmm9, xmm9, xmm13, 0x3  # xmm9 = xmm13[0,1],xmm9[2,3]
     188:      	vblendps	ymm8, ymm9, ymm8, 0xf0  # ymm8 = ymm9[0,1,2,3],ymm8[4,5,6,7]
     18e:      	vpermps	ymm9, ymm1, ymm6
     193:      	vpermps	ymm13, ymm1, ymm5
     198:      	vblendps	ymm9, ymm13, ymm9, 0xc0 # ymm9 = ymm13[0,1,2,3,4,5],ymm9[6,7]
     19e:      	vmovups	xmm13, xmmword ptr [r10 + 0x30]
     1a4:      	vunpcklps	xmm14, xmm12, xmm13 # xmm14 = xmm12[0],xmm13[0],xmm12[1],xmm13[1]
     1a9:      	vpermps	ymm15, ymm1, ymm4
     1ae:      	vblendps	xmm14, xmm14, xmm15, 0x3 # xmm14 = xmm15[0,1],xmm14[2,3]
     1b4:      	vblendps	ymm9, ymm14, ymm9, 0xf0 # ymm9 = ymm14[0,1,2,3],ymm9[4,5,6,7]
     1ba:      	vpermps	ymm14, ymm2, ymm6
     1bf:      	vpermps	ymm15, ymm2, ymm5
     1c4:      	vblendps	ymm14, ymm15, ymm14, 0xc0 # ymm14 = ymm15[0,1,2,3,4,5],ymm14[6,7]
     1ca:      	vpermps	ymm7, ymm2, ymm7
     1cf:      	vunpckhps	xmm10, xmm10, xmm11 # xmm10 = xmm10[2],xmm11[2],xmm10[3],xmm11[3]
     1d4:      	vblendps	xmm7, xmm7, xmm10, 0x3  # xmm7 = xmm10[0,1],xmm7[2,3]
     1da:      	vblendps	ymm7, ymm7, ymm14, 0xf0 # ymm7 = ymm7[0,1,2,3],ymm14[4,5,6,7]
     1e0:      	vaddps	ymm7, ymm8, ymm7
     1e4:      	vpermps	ymm6, ymm3, ymm6
     1e9:      	vpermps	ymm5, ymm3, ymm5
     1ee:      	vblendps	ymm5, ymm5, ymm6, 0xc0  # ymm5 = ymm5[0,1,2,3,4,5],ymm6[6,7]
     1f4:      	vunpckhps	xmm6, xmm12, xmm13 # xmm6 = xmm12[2],xmm13[2],xmm12[3],xmm13[3]
     1f9:      	vpermps	ymm4, ymm3, ymm4
     1fe:      	vblendps	xmm4, xmm6, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm6[2,3]
     204:      	vblendps	ymm4, ymm4, ymm5, 0xf0  # ymm4 = ymm4[0,1,2,3],ymm5[4,5,6,7]
     20a:      	vaddps	ymm4, ymm9, ymm4
     20e:      	vunpckhps	ymm5, ymm7, ymm4 # ymm5 = ymm7[2],ymm4[2],ymm7[3],ymm4[3],ymm7[6],ymm4[6],ymm7[7],ymm4[7]
     212:      	vunpcklps	ymm4, ymm7, ymm4 # ymm4 = ymm7[0],ymm4[0],ymm7[1],ymm4[1],ymm7[4],ymm4[4],ymm7[5],ymm4[5]
     216:      	vperm2f128	ymm6, ymm4, ymm5, 0x31 # ymm6 = ymm4[2,3],ymm5[2,3]
     21c:      	vperm2f128	ymm4, ymm4, ymm5, 0x20 # ymm4 = ymm4[0,1],ymm5[0,1]
     222:      	vmovups	ymmword ptr [rdx + 8*r9], ymm4
     228:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x20], ymm6
     22f:      	add	r9, 0x8
     233:      	sub	r10, -0x80
     237:      	cmp	rax, r9
     23a:      	jne	0x140 <dex_add_vec2f_independent+0x140>
     240:      	cmp	r8, rax
     243:      	jne	0x7d <dex_add_vec2f_independent+0x7d>
     249:      	vmovaps	xmm6, xmmword ptr [rsp]
     24e:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     254:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     25a:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     260:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     266:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     26c:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     272:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     278:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     281:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     28a:      	add	rsp, 0xa8
     291:      	vzeroupper
     294:      	ret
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
      30:      	vmovapd	xmm0, xmmword ptr [rcx + 2*r10 - 0x40]
      37:      	vdivpd	xmm0, xmm0, xmmword ptr [rcx + 2*r10 - 0x60]
      3e:      	vmovapd	xmm1, xmmword ptr [rcx + 2*r10 - 0x30]
      45:      	vdivpd	xmm1, xmm1, xmmword ptr [rcx + 2*r10 - 0x50]
      4c:      	vmovapd	xmmword ptr [rdx + r10 - 0x30], xmm0
      53:      	vmovapd	xmmword ptr [rdx + r10 - 0x20], xmm1
      5a:      	vmovapd	xmm0, xmmword ptr [rcx + 2*r10]
      60:      	vdivpd	xmm0, xmm0, xmmword ptr [rcx + 2*r10 - 0x20]
      67:      	vmovapd	xmm1, xmmword ptr [rcx + 2*r10 + 0x10]
      6e:      	vdivpd	xmm1, xmm1, xmmword ptr [rcx + 2*r10 - 0x10]
      75:      	vmovapd	xmmword ptr [rdx + r10 - 0x10], xmm0
      7c:      	vmovapd	xmmword ptr [rdx + r10], xmm1
      82:      	add	rax, 0x2
      86:      	add	r10, 0x40
      8a:      	cmp	r9, rax
      8d:      	jne	0x30 <dex_div_vec2d2_independent+0x30>
      8f:      	test	r8b, 0x1
      93:      	je	0xc6 <dex_div_vec2d2_independent+0xc6>
      95:      	mov	r8, rax
      98:      	shl	r8, 0x6
      9c:      	vmovapd	xmm0, xmmword ptr [rcx + r8 + 0x20]
      a3:      	vmovapd	xmm1, xmmword ptr [rcx + r8 + 0x30]
      aa:      	vdivpd	xmm0, xmm0, xmmword ptr [rcx + r8]
      b0:      	vdivpd	xmm1, xmm1, xmmword ptr [rcx + r8 + 0x10]
      b7:      	shl	rax, 0x5
      bb:      	vmovapd	xmmword ptr [rdx + rax], xmm0
      c0:      	vmovapd	xmmword ptr [rdx + rax + 0x10], xmm1
      c6:      	ret
0000000000000000 <dex_div_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0xcc <dex_div_vec2d4_independent+0xcc>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_div_vec2d4_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x95 <dex_div_vec2d4_independent+0x95>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0x60
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	vmovapd	ymm0, ymmword ptr [rcx + 2*r10 - 0x80]
      37:      	vmovapd	ymm1, ymmword ptr [rcx + 2*r10 - 0x60]
      3e:      	vdivpd	ymm0, ymm0, ymmword ptr [rcx + 2*r10 - 0xc0]
      48:      	vdivpd	ymm1, ymm1, ymmword ptr [rcx + 2*r10 - 0xa0]
      52:      	vmovapd	ymmword ptr [rdx + r10 - 0x60], ymm0
      59:      	vmovapd	ymmword ptr [rdx + r10 - 0x40], ymm1
      60:      	vmovapd	ymm0, ymmword ptr [rcx + 2*r10]
      66:      	vmovapd	ymm1, ymmword ptr [rcx + 2*r10 + 0x20]
      6d:      	vdivpd	ymm0, ymm0, ymmword ptr [rcx + 2*r10 - 0x40]
      74:      	vdivpd	ymm1, ymm1, ymmword ptr [rcx + 2*r10 - 0x20]
      7b:      	vmovapd	ymmword ptr [rdx + r10 - 0x20], ymm0
      82:      	vmovapd	ymmword ptr [rdx + r10], ymm1
      88:      	add	rax, 0x2
      8c:      	sub	r10, -0x80
      90:      	cmp	r9, rax
      93:      	jne	0x30 <dex_div_vec2d4_independent+0x30>
      95:      	test	r8b, 0x1
      99:      	je	0xcc <dex_div_vec2d4_independent+0xcc>
      9b:      	mov	r8, rax
      9e:      	shl	r8, 0x7
      a2:      	vmovapd	ymm0, ymmword ptr [rcx + r8 + 0x40]
      a9:      	vmovapd	ymm1, ymmword ptr [rcx + r8 + 0x60]
      b0:      	vdivpd	ymm0, ymm0, ymmword ptr [rcx + r8]
      b6:      	vdivpd	ymm1, ymm1, ymmword ptr [rcx + r8 + 0x20]
      bd:      	shl	rax, 0x6
      c1:      	vmovapd	ymmword ptr [rdx + rax], ymm0
      c6:      	vmovapd	ymmword ptr [rdx + rax + 0x20], ymm1
      cc:      	vzeroupper
      cf:      	ret
0000000000000000 <dex_div_vec2d8_independent>:
       0:      	test	r8, r8
       3:      	je	0x65 <dex_div_vec2d8_independent+0x65>
       5:      	mov	eax, 0x60
       a:      	nop	word ptr [rax + rax]
      10:      	vmovapd	ymm0, ymmword ptr [rcx + 2*rax - 0x40]
      16:      	vmovapd	ymm1, ymmword ptr [rcx + 2*rax - 0x20]
      1c:      	vmovapd	ymm2, ymmword ptr [rcx + 2*rax]
      21:      	vmovapd	ymm3, ymmword ptr [rcx + 2*rax + 0x20]
      27:      	vdivpd	ymm1, ymm1, ymmword ptr [rcx + 2*rax - 0xa0]
      30:      	vdivpd	ymm0, ymm0, ymmword ptr [rcx + 2*rax - 0xc0]
      39:      	vdivpd	ymm3, ymm3, ymmword ptr [rcx + 2*rax - 0x60]
      3f:      	vdivpd	ymm2, ymm2, ymmword ptr [rcx + 2*rax - 0x80]
      45:      	vmovapd	ymmword ptr [rdx + rax - 0x60], ymm0
      4b:      	vmovapd	ymmword ptr [rdx + rax - 0x40], ymm1
      51:      	vmovapd	ymmword ptr [rdx + rax - 0x20], ymm2
      57:      	vmovapd	ymmword ptr [rdx + rax], ymm3
      5c:      	sub	rax, -0x80
      60:      	dec	r8
      63:      	jne	0x10 <dex_div_vec2d8_independent+0x10>
      65:      	vzeroupper
      68:      	ret
0000000000000000 <dex_div_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x27 <dex_div_vec2d_dependent+0x27>
       5:      	cmp	r8, 0x1
       9:      	jne	0x39 <dex_div_vec2d_dependent+0x39>
       b:      	vmovsd	xmm1, qword ptr [rip]   # 0x13 <dex_div_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x5
      1c:      	test	r8b, 0x1
      20:      	jne	0xa1 <dex_div_vec2d_dependent+0xa1>
      22:      	jmp	0xb0 <dex_div_vec2d_dependent+0xb0>
      27:      	vxorps	xmm1, xmm1, xmm1
      2b:      	vxorps	xmm0, xmm0, xmm0
      2f:      	vmovsd	qword ptr [rdx], xmm0
      33:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      38:      	ret
      39:      	mov	r9, r8
      3c:      	and	r9, -0x2
      40:      	lea	r10, [rcx + 0x30]
      44:      	vmovsd	xmm0, qword ptr [rip]   # 0x4c <dex_div_vec2d_dependent+0x4c>
		0000000000000048:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      4c:      	xor	eax, eax
      4e:      	vmovsd	xmm1, qword ptr [rip]   # 0x56 <dex_div_vec2d_dependent+0x56>
		0000000000000052:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      56:      	nop	word ptr cs:[rax + rax]
      60:      	vmulsd	xmm0, xmm0, xmm1
      64:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x20]
      6a:      	vdivsd	xmm0, xmm0, qword ptr [r10 - 0x30]
      70:      	vmulsd	xmm0, xmm0, xmm1
      74:      	vaddsd	xmm0, xmm0, qword ptr [r10]
      79:      	vdivsd	xmm0, xmm0, qword ptr [r10 - 0x10]
      7f:      	add	rax, 0x2
      83:      	add	r10, 0x40
      87:      	cmp	r9, rax
      8a:      	jne	0x60 <dex_div_vec2d_dependent+0x60>
      8c:      	vmulsd	xmm1, xmm0, qword ptr [rip] # 0x94 <dex_div_vec2d_dependent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      94:      	mov	r9, r8
      97:      	shl	r9, 0x5
      9b:      	test	r8b, 0x1
      9f:      	je	0xb0 <dex_div_vec2d_dependent+0xb0>
      a1:      	shl	rax, 0x5
      a5:      	vaddsd	xmm0, xmm1, qword ptr [rcx + rax + 0x10]
      ab:      	vdivsd	xmm0, xmm0, qword ptr [rcx + rax]
      b0:      	vmovsd	xmm1, qword ptr [rcx + r9 - 0x8]
      b7:      	vdivsd	xmm1, xmm1, qword ptr [rcx + r9 - 0x18]
      be:      	vmovsd	qword ptr [rdx], xmm0
      c2:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      c7:      	ret
0000000000000000 <dex_div_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x162 <dex_div_vec2d_independent+0x162>
       9:      	cmp	r8, 0x4
       d:      	jb	0x39 <dex_div_vec2d_independent+0x39>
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
      33:      	je	0xc1 <dex_div_vec2d_independent+0xc1>
      39:      	xor	eax, eax
      3b:      	mov	r9, rax
      3e:      	or	r9, 0x1
      42:      	test	r8b, 0x1
      46:      	je	0x68 <dex_div_vec2d_independent+0x68>
      48:      	mov	r10, rax
      4b:      	shl	r10, 0x5
      4f:      	shl	rax, 0x4
      53:      	vmovupd	xmm0, xmmword ptr [rcx + r10 + 0x10]
      5a:      	vdivpd	xmm0, xmm0, xmmword ptr [rcx + r10]
      60:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      65:      	mov	rax, r9
      68:      	cmp	r8, r9
      6b:      	je	0x162 <dex_div_vec2d_independent+0x162>
      71:      	sub	r8, rax
      74:      	mov	r9, rax
      77:      	shl	r9, 0x5
      7b:      	add	rcx, r9
      7e:      	shl	rax, 0x4
      82:      	add	rdx, rax
      85:      	mov	eax, 0x10
      8a:      	nop	word ptr [rax + rax]
      90:      	vmovupd	xmm0, xmmword ptr [rcx + 2*rax - 0x10]
      96:      	vdivpd	xmm0, xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      9c:      	vmovupd	xmmword ptr [rdx + rax - 0x10], xmm0
      a2:      	vmovupd	xmm0, xmmword ptr [rcx + 2*rax + 0x10]
      a8:      	vdivpd	xmm0, xmm0, xmmword ptr [rcx + 2*rax]
      ad:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      b2:      	add	rax, 0x20
      b6:      	add	r8, -0x2
      ba:      	jne	0x90 <dex_div_vec2d_independent+0x90>
      bc:      	jmp	0x162 <dex_div_vec2d_independent+0x162>
      c1:      	mov	rax, r8
      c4:      	and	rax, -0x4
      c8:      	xor	r9d, r9d
      cb:      	mov	r10, rax
      ce:      	nop
      d0:      	vmovupd	ymm0, ymmword ptr [rcx + 2*r9]
      d6:      	vmovupd	ymm1, ymmword ptr [rcx + 2*r9 + 0x20]
      dd:      	vmovupd	ymm2, ymmword ptr [rcx + 2*r9 + 0x40]
      e4:      	vmovupd	ymm3, ymmword ptr [rcx + 2*r9 + 0x60]
      eb:      	vperm2f128	ymm4, ymm0, ymm2, 0x20 # ymm4 = ymm0[0,1],ymm2[0,1]
      f1:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
      f7:      	vperm2f128	ymm0, ymm0, ymm2, 0x31 # ymm0 = ymm0[2,3],ymm2[2,3]
      fd:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
     103:      	vunpcklpd	ymm2, ymm4, ymm5 # ymm2 = ymm4[0],ymm5[0],ymm4[2],ymm5[2]
     107:      	vunpcklpd	ymm3, ymm0, ymm1 # ymm3 = ymm0[0],ymm1[0],ymm0[2],ymm1[2]
     10b:      	vdivpd	ymm2, ymm3, ymm2
     10f:      	vunpckhpd	ymm3, ymm4, ymm5 # ymm3 = ymm4[1],ymm5[1],ymm4[3],ymm5[3]
     113:      	vunpckhpd	ymm0, ymm0, ymm1 # ymm0 = ymm0[1],ymm1[1],ymm0[3],ymm1[3]
     117:      	vdivpd	ymm0, ymm0, ymm3
     11b:      	vpermpd	ymm1, ymm0, 0x60        # ymm1 = ymm0[0,0,2,1]
     121:      	vpermpd	ymm3, ymm2, 0xd4        # ymm3 = ymm2[0,1,1,3]
     127:      	vblendpd	ymm1, ymm3, ymm1, 0xa   # ymm1 = ymm3[0],ymm1[1],ymm3[2],ymm1[3]
     12d:      	vpermpd	ymm0, ymm0, 0xe6        # ymm0 = ymm0[2,1,2,3]
     133:      	vpermpd	ymm2, ymm2, 0xe6        # ymm2 = ymm2[2,1,2,3]
     139:      	vshufpd	ymm0, ymm2, ymm0, 0xc   # ymm0 = ymm2[0],ymm0[0],ymm2[3],ymm0[3]
     13e:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm0
     145:      	vmovupd	ymmword ptr [rdx + r9], ymm1
     14b:      	add	r9, 0x40
     14f:      	add	r10, -0x4
     153:      	jne	0xd0 <dex_div_vec2d_independent+0xd0>
     159:      	cmp	r8, rax
     15c:      	jne	0x3b <dex_div_vec2d_independent+0x3b>
     162:      	vzeroupper
     165:      	ret
0000000000000000 <dex_div_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0xc6 <dex_div_vec2f4_independent+0xc6>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_div_vec2f4_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x8f <dex_div_vec2f4_independent+0x8f>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x30
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	vmovaps	xmm0, xmmword ptr [rcx + 2*r10 - 0x40]
      37:      	vdivps	xmm0, xmm0, xmmword ptr [rcx + 2*r10 - 0x60]
      3e:      	vmovaps	xmm1, xmmword ptr [rcx + 2*r10 - 0x30]
      45:      	vdivps	xmm1, xmm1, xmmword ptr [rcx + 2*r10 - 0x50]
      4c:      	vmovaps	xmmword ptr [rdx + r10 - 0x30], xmm0
      53:      	vmovaps	xmmword ptr [rdx + r10 - 0x20], xmm1
      5a:      	vmovaps	xmm0, xmmword ptr [rcx + 2*r10]
      60:      	vdivps	xmm0, xmm0, xmmword ptr [rcx + 2*r10 - 0x20]
      67:      	vmovaps	xmm1, xmmword ptr [rcx + 2*r10 + 0x10]
      6e:      	vdivps	xmm1, xmm1, xmmword ptr [rcx + 2*r10 - 0x10]
      75:      	vmovaps	xmmword ptr [rdx + r10 - 0x10], xmm0
      7c:      	vmovaps	xmmword ptr [rdx + r10], xmm1
      82:      	add	rax, 0x2
      86:      	add	r10, 0x40
      8a:      	cmp	r9, rax
      8d:      	jne	0x30 <dex_div_vec2f4_independent+0x30>
      8f:      	test	r8b, 0x1
      93:      	je	0xc6 <dex_div_vec2f4_independent+0xc6>
      95:      	mov	r8, rax
      98:      	shl	r8, 0x6
      9c:      	vmovaps	xmm0, xmmword ptr [rcx + r8 + 0x20]
      a3:      	vmovaps	xmm1, xmmword ptr [rcx + r8 + 0x30]
      aa:      	vdivps	xmm0, xmm0, xmmword ptr [rcx + r8]
      b0:      	vdivps	xmm1, xmm1, xmmword ptr [rcx + r8 + 0x10]
      b7:      	shl	rax, 0x5
      bb:      	vmovaps	xmmword ptr [rdx + rax], xmm0
      c0:      	vmovaps	xmmword ptr [rdx + rax + 0x10], xmm1
      c6:      	ret
0000000000000000 <dex_div_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0xcc <dex_div_vec2f8_independent+0xcc>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_div_vec2f8_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x95 <dex_div_vec2f8_independent+0x95>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0x60
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	vmovaps	ymm0, ymmword ptr [rcx + 2*r10 - 0x80]
      37:      	vmovaps	ymm1, ymmword ptr [rcx + 2*r10 - 0x60]
      3e:      	vdivps	ymm0, ymm0, ymmword ptr [rcx + 2*r10 - 0xc0]
      48:      	vdivps	ymm1, ymm1, ymmword ptr [rcx + 2*r10 - 0xa0]
      52:      	vmovaps	ymmword ptr [rdx + r10 - 0x60], ymm0
      59:      	vmovaps	ymmword ptr [rdx + r10 - 0x40], ymm1
      60:      	vmovaps	ymm0, ymmword ptr [rcx + 2*r10]
      66:      	vmovaps	ymm1, ymmword ptr [rcx + 2*r10 + 0x20]
      6d:      	vdivps	ymm0, ymm0, ymmword ptr [rcx + 2*r10 - 0x40]
      74:      	vdivps	ymm1, ymm1, ymmword ptr [rcx + 2*r10 - 0x20]
      7b:      	vmovaps	ymmword ptr [rdx + r10 - 0x20], ymm0
      82:      	vmovaps	ymmword ptr [rdx + r10], ymm1
      88:      	add	rax, 0x2
      8c:      	sub	r10, -0x80
      90:      	cmp	r9, rax
      93:      	jne	0x30 <dex_div_vec2f8_independent+0x30>
      95:      	test	r8b, 0x1
      99:      	je	0xcc <dex_div_vec2f8_independent+0xcc>
      9b:      	mov	r8, rax
      9e:      	shl	r8, 0x7
      a2:      	vmovaps	ymm0, ymmword ptr [rcx + r8 + 0x40]
      a9:      	vmovaps	ymm1, ymmword ptr [rcx + r8 + 0x60]
      b0:      	vdivps	ymm0, ymm0, ymmword ptr [rcx + r8]
      b6:      	vdivps	ymm1, ymm1, ymmword ptr [rcx + r8 + 0x20]
      bd:      	shl	rax, 0x6
      c1:      	vmovaps	ymmword ptr [rdx + rax], ymm0
      c6:      	vmovaps	ymmword ptr [rdx + rax + 0x20], ymm1
      cc:      	vzeroupper
      cf:      	ret
0000000000000000 <dex_div_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x27 <dex_div_vec2f_dependent+0x27>
       5:      	cmp	r8, 0x1
       9:      	jne	0x39 <dex_div_vec2f_dependent+0x39>
       b:      	vmovss	xmm1, dword ptr [rip]   # 0x13 <dex_div_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3b800000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x4
      1c:      	test	r8b, 0x1
      20:      	jne	0xa1 <dex_div_vec2f_dependent+0xa1>
      22:      	jmp	0xb0 <dex_div_vec2f_dependent+0xb0>
      27:      	vxorps	xmm0, xmm0, xmm0
      2b:      	vxorps	xmm1, xmm1, xmm1
      2f:      	vmovss	dword ptr [rdx], xmm0
      33:      	vmovss	dword ptr [rdx + 0x4], xmm1
      38:      	ret
      39:      	mov	r9, r8
      3c:      	and	r9, -0x2
      40:      	lea	r10, [rcx + 0x18]
      44:      	vmovss	xmm0, dword ptr [rip]   # 0x4c <dex_div_vec2f_dependent+0x4c>
		0000000000000048:  IMAGE_REL_AMD64_REL32	__real@3e800000
      4c:      	xor	eax, eax
      4e:      	vmovss	xmm1, dword ptr [rip]   # 0x56 <dex_div_vec2f_dependent+0x56>
		0000000000000052:  IMAGE_REL_AMD64_REL32	__real@3c800000
      56:      	nop	word ptr cs:[rax + rax]
      60:      	vmulss	xmm0, xmm0, xmm1
      64:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x10]
      6a:      	vdivss	xmm0, xmm0, dword ptr [r10 - 0x18]
      70:      	vmulss	xmm0, xmm0, xmm1
      74:      	vaddss	xmm0, xmm0, dword ptr [r10]
      79:      	vdivss	xmm0, xmm0, dword ptr [r10 - 0x8]
      7f:      	add	rax, 0x2
      83:      	add	r10, 0x20
      87:      	cmp	r9, rax
      8a:      	jne	0x60 <dex_div_vec2f_dependent+0x60>
      8c:      	vmulss	xmm1, xmm0, dword ptr [rip] # 0x94 <dex_div_vec2f_dependent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3c800000
      94:      	mov	r9, r8
      97:      	shl	r9, 0x4
      9b:      	test	r8b, 0x1
      9f:      	je	0xb0 <dex_div_vec2f_dependent+0xb0>
      a1:      	shl	rax, 0x4
      a5:      	vaddss	xmm0, xmm1, dword ptr [rcx + rax + 0x8]
      ab:      	vdivss	xmm0, xmm0, dword ptr [rcx + rax]
      b0:      	vmovss	xmm1, dword ptr [rcx + r9 - 0x4]
      b7:      	vdivss	xmm1, xmm1, dword ptr [rcx + r9 - 0xc]
      be:      	vmovss	dword ptr [rdx], xmm0
      c2:      	vmovss	dword ptr [rdx + 0x4], xmm1
      c7:      	ret
0000000000000000 <dex_div_vec2f_independent>:
       0:      	sub	rsp, 0xc8
       7:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0x90], xmm13
      22:      	vmovaps	xmmword ptr [rsp + 0x80], xmm12
      2b:      	vmovaps	xmmword ptr [rsp + 0x70], xmm11
      31:      	vmovaps	xmmword ptr [rsp + 0x60], xmm10
      37:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      3d:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      43:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      49:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      4f:      	test	r8, r8
      52:      	je	0x24f <dex_div_vec2f_independent+0x24f>
      58:      	cmp	r8, 0x8
      5c:      	jb	0x82 <dex_div_vec2f_independent+0x82>
      5e:      	lea	rax, [rdx + 8*r8]
      62:      	mov	r9, r8
      65:      	shl	r9, 0x4
      69:      	add	r9, rcx
      6c:      	cmp	rdx, r9
      6f:      	setb	r9b
      73:      	cmp	rcx, rax
      76:      	setb	al
      79:      	test	r9b, al
      7c:      	je	0x108 <dex_div_vec2f_independent+0x108>
      82:      	xor	eax, eax
      84:      	mov	r9, rax
      87:      	or	r9, 0x1
      8b:      	test	r8b, 0x1
      8f:      	je	0xb1 <dex_div_vec2f_independent+0xb1>
      91:      	mov	r10, rax
      94:      	shl	r10, 0x4
      98:      	vmovsd	xmm0, qword ptr [rcx + r10]
      9e:      	vmovsd	xmm1, qword ptr [rcx + r10 + 0x8]
      a5:      	vdivps	xmm0, xmm1, xmm0
      a9:      	vmovlps	qword ptr [rdx + 8*rax], xmm0
      ae:      	mov	rax, r9
      b1:      	cmp	r8, r9
      b4:      	je	0x24f <dex_div_vec2f_independent+0x24f>
      ba:      	mov	r9, rax
      bd:      	shl	r9, 0x4
      c1:      	add	rcx, r9
      c4:      	add	rcx, 0x18
      c8:      	nop	dword ptr [rax + rax]
      d0:      	vmovsd	xmm0, qword ptr [rcx - 0x18]
      d5:      	vmovsd	xmm1, qword ptr [rcx - 0x10]
      da:      	vdivps	xmm0, xmm1, xmm0
      de:      	vmovlps	qword ptr [rdx + 8*rax], xmm0
      e3:      	vmovsd	xmm0, qword ptr [rcx - 0x8]
      e8:      	vmovsd	xmm1, qword ptr [rcx]
      ec:      	vdivps	xmm0, xmm1, xmm0
      f0:      	vmovlps	qword ptr [rdx + 8*rax + 0x8], xmm0
      f6:      	add	rax, 0x2
      fa:      	add	rcx, 0x20
      fe:      	cmp	r8, rax
     101:      	jne	0xd0 <dex_div_vec2f_independent+0xd0>
     103:      	jmp	0x24f <dex_div_vec2f_independent+0x24f>
     108:      	mov	rax, r8
     10b:      	and	rax, -0x8
     10f:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x118 <dex_div_vec2f_independent+0x118>
		0000000000000114:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     118:      	vmovups	ymmword ptr [rsp], ymm0
     11d:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x126 <dex_div_vec2f_independent+0x126>
		0000000000000122:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     126:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x12f <dex_div_vec2f_independent+0x12f>
		000000000000012b:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     12f:      	xor	r9d, r9d
     132:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x13b <dex_div_vec2f_independent+0x13b>
		0000000000000137:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     13b:      	mov	r10, rcx
     13e:      	nop
     140:      	vmovups	ymm4, ymmword ptr [r10]
     145:      	vmovups	ymm7, ymmword ptr [r10 + 0x20]
     14b:      	vmovups	ymm5, ymmword ptr [r10 + 0x40]
     151:      	vmovups	ymm6, ymmword ptr [r10 + 0x60]
     157:      	vmovups	ymm0, ymmword ptr [rsp]
     15c:      	vpermps	ymm8, ymm0, ymm6
     161:      	vpermps	ymm9, ymm0, ymm5
     166:      	vblendps	ymm8, ymm9, ymm8, 0xc0  # ymm8 = ymm9[0,1,2,3,4,5],ymm8[6,7]
     16c:      	vpermps	ymm9, ymm0, ymm7
     171:      	vmovups	xmm10, xmmword ptr [r10]
     176:      	vmovups	xmm11, xmmword ptr [r10 + 0x10]
     17c:      	vmovups	xmm12, xmmword ptr [r10 + 0x20]
     182:      	vunpcklps	xmm13, xmm10, xmm11 # xmm13 = xmm10[0],xmm11[0],xmm10[1],xmm11[1]
     187:      	vblendps	xmm9, xmm9, xmm13, 0x3  # xmm9 = xmm13[0,1],xmm9[2,3]
     18d:      	vblendps	ymm8, ymm9, ymm8, 0xf0  # ymm8 = ymm9[0,1,2,3],ymm8[4,5,6,7]
     193:      	vpermps	ymm9, ymm1, ymm6
     198:      	vpermps	ymm13, ymm1, ymm5
     19d:      	vblendps	ymm9, ymm13, ymm9, 0xc0 # ymm9 = ymm13[0,1,2,3,4,5],ymm9[6,7]
     1a3:      	vmovups	xmm13, xmmword ptr [r10 + 0x30]
     1a9:      	vunpcklps	xmm14, xmm12, xmm13 # xmm14 = xmm12[0],xmm13[0],xmm12[1],xmm13[1]
     1ae:      	vpermps	ymm15, ymm1, ymm4
     1b3:      	vblendps	xmm14, xmm14, xmm15, 0x3 # xmm14 = xmm15[0,1],xmm14[2,3]
     1b9:      	vpermps	ymm15, ymm2, ymm6
     1be:      	vpermps	ymm0, ymm2, ymm5
     1c3:      	vblendps	ymm0, ymm0, ymm15, 0xc0 # ymm0 = ymm0[0,1,2,3,4,5],ymm15[6,7]
     1c9:      	vpermps	ymm7, ymm2, ymm7
     1ce:      	vunpckhps	xmm10, xmm10, xmm11 # xmm10 = xmm10[2],xmm11[2],xmm10[3],xmm11[3]
     1d3:      	vblendps	xmm7, xmm7, xmm10, 0x3  # xmm7 = xmm10[0,1],xmm7[2,3]
     1d9:      	vblendps	ymm0, ymm7, ymm0, 0xf0  # ymm0 = ymm7[0,1,2,3],ymm0[4,5,6,7]
     1df:      	vdivps	ymm0, ymm0, ymm8
     1e4:      	vblendps	ymm7, ymm14, ymm9, 0xf0 # ymm7 = ymm14[0,1,2,3],ymm9[4,5,6,7]
     1ea:      	vpermps	ymm6, ymm3, ymm6
     1ef:      	vpermps	ymm5, ymm3, ymm5
     1f4:      	vblendps	ymm5, ymm5, ymm6, 0xc0  # ymm5 = ymm5[0,1,2,3,4,5],ymm6[6,7]
     1fa:      	vunpckhps	xmm6, xmm12, xmm13 # xmm6 = xmm12[2],xmm13[2],xmm12[3],xmm13[3]
     1ff:      	vpermps	ymm4, ymm3, ymm4
     204:      	vblendps	xmm4, xmm6, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm6[2,3]
     20a:      	vblendps	ymm4, ymm4, ymm5, 0xf0  # ymm4 = ymm4[0,1,2,3],ymm5[4,5,6,7]
     210:      	vdivps	ymm4, ymm4, ymm7
     214:      	vunpckhps	ymm5, ymm0, ymm4 # ymm5 = ymm0[2],ymm4[2],ymm0[3],ymm4[3],ymm0[6],ymm4[6],ymm0[7],ymm4[7]
     218:      	vunpcklps	ymm0, ymm0, ymm4 # ymm0 = ymm0[0],ymm4[0],ymm0[1],ymm4[1],ymm0[4],ymm4[4],ymm0[5],ymm4[5]
     21c:      	vperm2f128	ymm4, ymm0, ymm5, 0x31 # ymm4 = ymm0[2,3],ymm5[2,3]
     222:      	vperm2f128	ymm0, ymm0, ymm5, 0x20 # ymm0 = ymm0[0,1],ymm5[0,1]
     228:      	vmovups	ymmword ptr [rdx + 8*r9], ymm0
     22e:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x20], ymm4
     235:      	add	r9, 0x8
     239:      	sub	r10, -0x80
     23d:      	cmp	rax, r9
     240:      	jne	0x140 <dex_div_vec2f_independent+0x140>
     246:      	cmp	r8, rax
     249:      	jne	0x84 <dex_div_vec2f_independent+0x84>
     24f:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     255:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     25b:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     261:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     267:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     26d:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     273:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     27c:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     285:      	vmovaps	xmm14, xmmword ptr [rsp + 0xa0]
     28e:      	vmovaps	xmm15, xmmword ptr [rsp + 0xb0]
     297:      	add	rsp, 0xc8
     29e:      	vzeroupper
     2a1:      	ret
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
      30:      	vmovapd	xmm0, xmmword ptr [rcx + 4*r10 - 0x30]
      37:      	vmulpd	xmm0, xmm0, xmmword ptr [rcx + 4*r10 - 0x10]
      3e:      	vmovapd	xmm1, xmmword ptr [rcx + 4*r10 - 0x40]
      45:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx + 4*r10 - 0x20]
      4c:      	vaddpd	xmm0, xmm1, xmm0
      50:      	vmovapd	xmmword ptr [rdx + r10 - 0x10], xmm0
      57:      	vmovapd	xmm0, xmmword ptr [rcx + 4*r10 + 0x10]
      5e:      	vmulpd	xmm0, xmm0, xmmword ptr [rcx + 4*r10 + 0x30]
      65:      	vmovapd	xmm1, xmmword ptr [rcx + 4*r10]
      6b:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx + 4*r10 + 0x20]
      72:      	vaddpd	xmm0, xmm1, xmm0
      76:      	vmovapd	xmmword ptr [rdx + r10], xmm0
      7c:      	add	rax, 0x2
      80:      	add	r10, 0x20
      84:      	cmp	r9, rax
      87:      	jne	0x30 <dex_dot_vec2d2_independent+0x30>
      89:      	test	r8b, 0x1
      8d:      	je	0xbe <dex_dot_vec2d2_independent+0xbe>
      8f:      	mov	r8, rax
      92:      	shl	r8, 0x6
      96:      	vmovapd	xmm0, xmmword ptr [rcx + r8]
      9c:      	vmovapd	xmm1, xmmword ptr [rcx + r8 + 0x10]
      a3:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx + r8 + 0x30]
      aa:      	vmulpd	xmm0, xmm0, xmmword ptr [rcx + r8 + 0x20]
      b1:      	vaddpd	xmm0, xmm0, xmm1
      b5:      	shl	rax, 0x4
      b9:      	vmovapd	xmmword ptr [rdx + rax], xmm0
      be:      	ret
0000000000000000 <dex_dot_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0xbe <dex_dot_vec2d4_independent+0xbe>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_dot_vec2d4_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x89 <dex_dot_vec2d4_independent+0x89>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x20
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	vmovapd	ymm0, ymmword ptr [rcx + 4*r10 - 0x60]
      37:      	vmulpd	ymm0, ymm0, ymmword ptr [rcx + 4*r10 - 0x20]
      3e:      	vmovapd	ymm1, ymmword ptr [rcx + 4*r10 - 0x80]
      45:      	vmulpd	ymm1, ymm1, ymmword ptr [rcx + 4*r10 - 0x40]
      4c:      	vaddpd	ymm0, ymm1, ymm0
      50:      	vmovapd	ymmword ptr [rdx + r10 - 0x20], ymm0
      57:      	vmovapd	ymm0, ymmword ptr [rcx + 4*r10 + 0x20]
      5e:      	vmulpd	ymm0, ymm0, ymmword ptr [rcx + 4*r10 + 0x60]
      65:      	vmovapd	ymm1, ymmword ptr [rcx + 4*r10]
      6b:      	vmulpd	ymm1, ymm1, ymmword ptr [rcx + 4*r10 + 0x40]
      72:      	vaddpd	ymm0, ymm1, ymm0
      76:      	vmovapd	ymmword ptr [rdx + r10], ymm0
      7c:      	add	rax, 0x2
      80:      	add	r10, 0x40
      84:      	cmp	r9, rax
      87:      	jne	0x30 <dex_dot_vec2d4_independent+0x30>
      89:      	test	r8b, 0x1
      8d:      	je	0xbe <dex_dot_vec2d4_independent+0xbe>
      8f:      	mov	r8, rax
      92:      	shl	r8, 0x7
      96:      	vmovapd	ymm0, ymmword ptr [rcx + r8]
      9c:      	vmovapd	ymm1, ymmword ptr [rcx + r8 + 0x20]
      a3:      	vmulpd	ymm1, ymm1, ymmword ptr [rcx + r8 + 0x60]
      aa:      	vmulpd	ymm0, ymm0, ymmword ptr [rcx + r8 + 0x40]
      b1:      	vaddpd	ymm0, ymm0, ymm1
      b5:      	shl	rax, 0x5
      b9:      	vmovapd	ymmword ptr [rdx + rax], ymm0
      be:      	vzeroupper
      c1:      	ret
0000000000000000 <dex_dot_vec2d8_independent>:
       0:      	test	r8, r8
       3:      	je	0x5b <dex_dot_vec2d8_independent+0x5b>
       5:      	mov	eax, 0x20
       a:      	nop	word ptr [rax + rax]
      10:      	vmovapd	ymm0, ymmword ptr [rcx + 4*rax - 0x80]
      16:      	vmovapd	ymm1, ymmword ptr [rcx + 4*rax - 0x60]
      1c:      	vmovapd	ymm2, ymmword ptr [rcx + 4*rax - 0x40]
      22:      	vmovapd	ymm3, ymmword ptr [rcx + 4*rax - 0x20]
      28:      	vmulpd	ymm3, ymm3, ymmword ptr [rcx + 4*rax + 0x60]
      2e:      	vmulpd	ymm2, ymm2, ymmword ptr [rcx + 4*rax + 0x40]
      34:      	vmulpd	ymm1, ymm1, ymmword ptr [rcx + 4*rax + 0x20]
      3a:      	vaddpd	ymm1, ymm1, ymm3
      3e:      	vmulpd	ymm0, ymm0, ymmword ptr [rcx + 4*rax]
      43:      	vaddpd	ymm0, ymm0, ymm2
      47:      	vmovapd	ymmword ptr [rdx + rax - 0x20], ymm0
      4d:      	vmovapd	ymmword ptr [rdx + rax], ymm1
      52:      	add	rax, 0x40
      56:      	dec	r8
      59:      	jne	0x10 <dex_dot_vec2d8_independent+0x10>
      5b:      	vzeroupper
      5e:      	ret
0000000000000000 <dex_dot_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec2d_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x2d <dex_dot_vec2d_dependent+0x2d>
       b:      	vmovsd	xmm1, qword ptr [rip]   # 0x13 <dex_dot_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xaa <dex_dot_vec2d_dependent+0xaa>
      1f:      	jmp	0xc9 <dex_dot_vec2d_dependent+0xc9>
      24:      	vxorps	xmm0, xmm0, xmm0
      28:      	vmovsd	qword ptr [rdx], xmm0
      2c:      	ret
      2d:      	mov	r9, r8
      30:      	and	r9, -0x2
      34:      	lea	r10, [rcx + 0x38]
      38:      	vmovsd	xmm0, qword ptr [rip]   # 0x40 <dex_dot_vec2d_dependent+0x40>
		000000000000003c:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      40:      	xor	eax, eax
      42:      	vmovsd	xmm1, qword ptr [rip]   # 0x4a <dex_dot_vec2d_dependent+0x4a>
		0000000000000046:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      4a:      	nop	word ptr [rax + rax]
      50:      	vmulsd	xmm0, xmm0, xmm1
      54:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x28]
      5a:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x38]
      60:      	vmovsd	xmm2, qword ptr [r10 - 0x30]
      66:      	vmovsd	xmm3, qword ptr [r10 - 0x10]
      6c:      	vmulsd	xmm2, xmm2, qword ptr [r10 - 0x20]
      72:      	vaddsd	xmm0, xmm0, xmm2
      76:      	vmulsd	xmm0, xmm0, xmm1
      7a:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x8]
      80:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x18]
      86:      	vmulsd	xmm2, xmm3, qword ptr [r10]
      8b:      	vaddsd	xmm0, xmm0, xmm2
      8f:      	add	rax, 0x2
      93:      	add	r10, 0x40
      97:      	cmp	r9, rax
      9a:      	jne	0x50 <dex_dot_vec2d_dependent+0x50>
      9c:      	vmulsd	xmm1, xmm0, qword ptr [rip] # 0xa4 <dex_dot_vec2d_dependent+0xa4>
		00000000000000a0:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      a4:      	test	r8b, 0x1
      a8:      	je	0xc9 <dex_dot_vec2d_dependent+0xc9>
      aa:      	shl	rax, 0x5
      ae:      	vaddsd	xmm0, xmm1, qword ptr [rcx + rax + 0x10]
      b4:      	vmulsd	xmm0, xmm0, qword ptr [rcx + rax]
      b9:      	vmovsd	xmm1, qword ptr [rcx + rax + 0x8]
      bf:      	vmulsd	xmm1, xmm1, qword ptr [rcx + rax + 0x18]
      c5:      	vaddsd	xmm0, xmm0, xmm1
      c9:      	vmovsd	qword ptr [rdx], xmm0
      cd:      	ret
0000000000000000 <dex_dot_vec2d_independent>:
       0:      	sub	rsp, 0x38
       4:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
       a:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      10:      	vmovapd	xmmword ptr [rsp], xmm6
      15:      	test	r8, r8
      18:      	je	0xcd <dex_dot_vec2d_independent+0xcd>
      1e:      	cmp	r8, 0x4
      22:      	jb	0x48 <dex_dot_vec2d_independent+0x48>
      24:      	lea	rax, [rdx + 8*r8]
      28:      	mov	r9, r8
      2b:      	shl	r9, 0x5
      2f:      	add	r9, rcx
      32:      	cmp	rdx, r9
      35:      	setb	r9b
      39:      	cmp	rcx, rax
      3c:      	setb	al
      3f:      	test	r9b, al
      42:      	je	0xe6 <dex_dot_vec2d_independent+0xe6>
      48:      	xor	eax, eax
      4a:      	mov	r9, rax
      4d:      	or	r9, 0x1
      51:      	test	r8b, 0x1
      55:      	je	0x7c <dex_dot_vec2d_independent+0x7c>
      57:      	mov	r10, rax
      5a:      	shl	r10, 0x5
      5e:      	vmovupd	xmm0, xmmword ptr [rcx + r10]
      64:      	vmulpd	xmm0, xmm0, xmmword ptr [rcx + r10 + 0x10]
      6b:      	vshufpd	xmm1, xmm0, xmm0, 0x1   # xmm1 = xmm0[1,0]
      70:      	vaddsd	xmm0, xmm0, xmm1
      74:      	vmovsd	qword ptr [rdx + 8*rax], xmm0
      79:      	mov	rax, r9
      7c:      	cmp	r8, r9
      7f:      	je	0xcd <dex_dot_vec2d_independent+0xcd>
      81:      	mov	r9, rax
      84:      	shl	r9, 0x5
      88:      	add	rcx, r9
      8b:      	add	rcx, 0x30
      8f:      	nop
      90:      	vmovupd	xmm0, xmmword ptr [rcx - 0x30]
      95:      	vmulpd	xmm0, xmm0, xmmword ptr [rcx - 0x20]
      9a:      	vshufpd	xmm1, xmm0, xmm0, 0x1   # xmm1 = xmm0[1,0]
      9f:      	vaddsd	xmm0, xmm0, xmm1
      a3:      	vmovsd	qword ptr [rdx + 8*rax], xmm0
      a8:      	vmovupd	xmm0, xmmword ptr [rcx - 0x10]
      ad:      	vmulpd	xmm0, xmm0, xmmword ptr [rcx]
      b1:      	vshufpd	xmm1, xmm0, xmm0, 0x1   # xmm1 = xmm0[1,0]
      b6:      	vaddsd	xmm0, xmm0, xmm1
      ba:      	vmovsd	qword ptr [rdx + 8*rax + 0x8], xmm0
      c0:      	add	rax, 0x2
      c4:      	add	rcx, 0x40
      c8:      	cmp	r8, rax
      cb:      	jne	0x90 <dex_dot_vec2d_independent+0x90>
      cd:      	vmovaps	xmm6, xmmword ptr [rsp]
      d2:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      d8:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      de:      	add	rsp, 0x38
      e2:      	vzeroupper
      e5:      	ret
      e6:      	cmp	r8, 0x10
      ea:      	jae	0xf3 <dex_dot_vec2d_independent+0xf3>
      ec:      	xor	eax, eax
      ee:      	jmp	0x29b <dex_dot_vec2d_independent+0x29b>
      f3:      	mov	rax, r8
      f6:      	and	rax, -0x10
      fa:      	lea	r9, [rcx + 0x180]
     101:      	xor	r10d, r10d
     104:      	nop	word ptr cs:[rax + rax]
     110:      	vmovupd	ymm0, ymmword ptr [r9 - 0x180]
     119:      	vmovupd	ymm1, ymmword ptr [r9 - 0x160]
     122:      	vmovupd	ymm2, ymmword ptr [r9 - 0x140]
     12b:      	vmovupd	ymm3, ymmword ptr [r9 - 0x120]
     134:      	vperm2f128	ymm4, ymm0, ymm2, 0x20 # ymm4 = ymm0[0,1],ymm2[0,1]
     13a:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
     140:      	vperm2f128	ymm0, ymm0, ymm2, 0x31 # ymm0 = ymm0[2,3],ymm2[2,3]
     146:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
     14c:      	vunpcklpd	ymm2, ymm4, ymm5 # ymm2 = ymm4[0],ymm5[0],ymm4[2],ymm5[2]
     150:      	vunpcklpd	ymm3, ymm0, ymm1 # ymm3 = ymm0[0],ymm1[0],ymm0[2],ymm1[2]
     154:      	vmulpd	ymm2, ymm2, ymm3
     158:      	vunpckhpd	ymm3, ymm4, ymm5 # ymm3 = ymm4[1],ymm5[1],ymm4[3],ymm5[3]
     15c:      	vunpckhpd	ymm0, ymm0, ymm1 # ymm0 = ymm0[1],ymm1[1],ymm0[3],ymm1[3]
     160:      	vmulpd	ymm0, ymm3, ymm0
     164:      	vaddpd	ymm0, ymm2, ymm0
     168:      	vmovupd	ymm1, ymmword ptr [r9 - 0x100]
     171:      	vmovupd	ymm2, ymmword ptr [r9 - 0xe0]
     17a:      	vmovupd	ymm3, ymmword ptr [r9 - 0xc0]
     183:      	vmovupd	ymm4, ymmword ptr [r9 - 0xa0]
     18c:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
     192:      	vperm2f128	ymm6, ymm2, ymm4, 0x20 # ymm6 = ymm2[0,1],ymm4[0,1]
     198:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
     19e:      	vperm2f128	ymm2, ymm2, ymm4, 0x31 # ymm2 = ymm2[2,3],ymm4[2,3]
     1a4:      	vunpcklpd	ymm3, ymm5, ymm6 # ymm3 = ymm5[0],ymm6[0],ymm5[2],ymm6[2]
     1a8:      	vunpcklpd	ymm4, ymm1, ymm2 # ymm4 = ymm1[0],ymm2[0],ymm1[2],ymm2[2]
     1ac:      	vmulpd	ymm3, ymm3, ymm4
     1b0:      	vunpckhpd	ymm4, ymm5, ymm6 # ymm4 = ymm5[1],ymm6[1],ymm5[3],ymm6[3]
     1b4:      	vunpckhpd	ymm1, ymm1, ymm2 # ymm1 = ymm1[1],ymm2[1],ymm1[3],ymm2[3]
     1b8:      	vmulpd	ymm1, ymm4, ymm1
     1bc:      	vaddpd	ymm1, ymm3, ymm1
     1c0:      	vmovupd	ymm2, ymmword ptr [r9 - 0x80]
     1c6:      	vmovupd	ymm3, ymmword ptr [r9 - 0x60]
     1cc:      	vmovupd	ymm4, ymmword ptr [r9 - 0x40]
     1d2:      	vmovupd	ymm5, ymmword ptr [r9 - 0x20]
     1d8:      	vperm2f128	ymm6, ymm2, ymm4, 0x20 # ymm6 = ymm2[0,1],ymm4[0,1]
     1de:      	vperm2f128	ymm7, ymm3, ymm5, 0x20 # ymm7 = ymm3[0,1],ymm5[0,1]
     1e4:      	vperm2f128	ymm2, ymm2, ymm4, 0x31 # ymm2 = ymm2[2,3],ymm4[2,3]
     1ea:      	vperm2f128	ymm3, ymm3, ymm5, 0x31 # ymm3 = ymm3[2,3],ymm5[2,3]
     1f0:      	vunpcklpd	ymm4, ymm6, ymm7 # ymm4 = ymm6[0],ymm7[0],ymm6[2],ymm7[2]
     1f4:      	vunpcklpd	ymm5, ymm2, ymm3 # ymm5 = ymm2[0],ymm3[0],ymm2[2],ymm3[2]
     1f8:      	vmulpd	ymm4, ymm4, ymm5
     1fc:      	vunpckhpd	ymm5, ymm6, ymm7 # ymm5 = ymm6[1],ymm7[1],ymm6[3],ymm7[3]
     200:      	vunpckhpd	ymm2, ymm2, ymm3 # ymm2 = ymm2[1],ymm3[1],ymm2[3],ymm3[3]
     204:      	vmulpd	ymm2, ymm5, ymm2
     208:      	vaddpd	ymm2, ymm4, ymm2
     20c:      	vmovupd	ymm3, ymmword ptr [r9]
     211:      	vmovupd	ymm4, ymmword ptr [r9 + 0x20]
     217:      	vmovupd	ymm5, ymmword ptr [r9 + 0x40]
     21d:      	vmovupd	ymm6, ymmword ptr [r9 + 0x60]
     223:      	vperm2f128	ymm7, ymm3, ymm5, 0x20 # ymm7 = ymm3[0,1],ymm5[0,1]
     229:      	vperm2f128	ymm8, ymm4, ymm6, 0x20 # ymm8 = ymm4[0,1],ymm6[0,1]
     22f:      	vperm2f128	ymm3, ymm3, ymm5, 0x31 # ymm3 = ymm3[2,3],ymm5[2,3]
     235:      	vperm2f128	ymm4, ymm4, ymm6, 0x31 # ymm4 = ymm4[2,3],ymm6[2,3]
     23b:      	vunpcklpd	ymm5, ymm7, ymm8 # ymm5 = ymm7[0],ymm8[0],ymm7[2],ymm8[2]
     240:      	vunpcklpd	ymm6, ymm3, ymm4 # ymm6 = ymm3[0],ymm4[0],ymm3[2],ymm4[2]
     244:      	vmulpd	ymm5, ymm5, ymm6
     248:      	vunpckhpd	ymm6, ymm7, ymm8 # ymm6 = ymm7[1],ymm8[1],ymm7[3],ymm8[3]
     24d:      	vunpckhpd	ymm3, ymm3, ymm4 # ymm3 = ymm3[1],ymm4[1],ymm3[3],ymm4[3]
     251:      	vmulpd	ymm3, ymm6, ymm3
     255:      	vaddpd	ymm3, ymm5, ymm3
     259:      	vmovupd	ymmword ptr [rdx + 8*r10], ymm0
     25f:      	vmovupd	ymmword ptr [rdx + 8*r10 + 0x20], ymm1
     266:      	vmovupd	ymmword ptr [rdx + 8*r10 + 0x40], ymm2
     26d:      	vmovupd	ymmword ptr [rdx + 8*r10 + 0x60], ymm3
     274:      	add	r10, 0x10
     278:      	add	r9, 0x200
     27f:      	cmp	rax, r10
     282:      	jne	0x110 <dex_dot_vec2d_independent+0x110>
     288:      	cmp	r8, rax
     28b:      	je	0xcd <dex_dot_vec2d_independent+0xcd>
     291:      	test	r8b, 0xc
     295:      	je	0x4a <dex_dot_vec2d_independent+0x4a>
     29b:      	mov	r9, rax
     29e:      	mov	rax, r8
     2a1:      	and	rax, -0x4
     2a5:      	mov	r10, r9
     2a8:      	shl	r10, 0x5
     2ac:      	add	r10, rcx
     2af:      	nop
     2b0:      	vmovupd	ymm0, ymmword ptr [r10]
     2b5:      	vmovupd	ymm1, ymmword ptr [r10 + 0x20]
     2bb:      	vmovupd	ymm2, ymmword ptr [r10 + 0x40]
     2c1:      	vmovupd	ymm3, ymmword ptr [r10 + 0x60]
     2c7:      	vperm2f128	ymm4, ymm0, ymm2, 0x20 # ymm4 = ymm0[0,1],ymm2[0,1]
     2cd:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
     2d3:      	vperm2f128	ymm0, ymm0, ymm2, 0x31 # ymm0 = ymm0[2,3],ymm2[2,3]
     2d9:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
     2df:      	vunpcklpd	ymm2, ymm4, ymm5 # ymm2 = ymm4[0],ymm5[0],ymm4[2],ymm5[2]
     2e3:      	vunpcklpd	ymm3, ymm0, ymm1 # ymm3 = ymm0[0],ymm1[0],ymm0[2],ymm1[2]
     2e7:      	vmulpd	ymm2, ymm2, ymm3
     2eb:      	vunpckhpd	ymm3, ymm4, ymm5 # ymm3 = ymm4[1],ymm5[1],ymm4[3],ymm5[3]
     2ef:      	vunpckhpd	ymm0, ymm0, ymm1 # ymm0 = ymm0[1],ymm1[1],ymm0[3],ymm1[3]
     2f3:      	vmulpd	ymm0, ymm3, ymm0
     2f7:      	vaddpd	ymm0, ymm2, ymm0
     2fb:      	vmovupd	ymmword ptr [rdx + 8*r9], ymm0
     301:      	add	r9, 0x4
     305:      	sub	r10, -0x80
     309:      	cmp	rax, r9
     30c:      	jne	0x2b0 <dex_dot_vec2d_independent+0x2b0>
     30e:      	cmp	r8, rax
     311:      	je	0xcd <dex_dot_vec2d_independent+0xcd>
     317:      	jmp	0x4a <dex_dot_vec2d_independent+0x4a>
0000000000000000 <dex_dot_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0xbe <dex_dot_vec2f4_independent+0xbe>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_dot_vec2f4_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x89 <dex_dot_vec2f4_independent+0x89>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x10
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	vmovaps	xmm0, xmmword ptr [rcx + 4*r10 - 0x30]
      37:      	vmulps	xmm0, xmm0, xmmword ptr [rcx + 4*r10 - 0x10]
      3e:      	vmovaps	xmm1, xmmword ptr [rcx + 4*r10 - 0x40]
      45:      	vmulps	xmm1, xmm1, xmmword ptr [rcx + 4*r10 - 0x20]
      4c:      	vaddps	xmm0, xmm1, xmm0
      50:      	vmovaps	xmmword ptr [rdx + r10 - 0x10], xmm0
      57:      	vmovaps	xmm0, xmmword ptr [rcx + 4*r10 + 0x10]
      5e:      	vmulps	xmm0, xmm0, xmmword ptr [rcx + 4*r10 + 0x30]
      65:      	vmovaps	xmm1, xmmword ptr [rcx + 4*r10]
      6b:      	vmulps	xmm1, xmm1, xmmword ptr [rcx + 4*r10 + 0x20]
      72:      	vaddps	xmm0, xmm1, xmm0
      76:      	vmovaps	xmmword ptr [rdx + r10], xmm0
      7c:      	add	rax, 0x2
      80:      	add	r10, 0x20
      84:      	cmp	r9, rax
      87:      	jne	0x30 <dex_dot_vec2f4_independent+0x30>
      89:      	test	r8b, 0x1
      8d:      	je	0xbe <dex_dot_vec2f4_independent+0xbe>
      8f:      	mov	r8, rax
      92:      	shl	r8, 0x6
      96:      	vmovaps	xmm0, xmmword ptr [rcx + r8]
      9c:      	vmovaps	xmm1, xmmword ptr [rcx + r8 + 0x10]
      a3:      	vmulps	xmm1, xmm1, xmmword ptr [rcx + r8 + 0x30]
      aa:      	vmulps	xmm0, xmm0, xmmword ptr [rcx + r8 + 0x20]
      b1:      	vaddps	xmm0, xmm0, xmm1
      b5:      	shl	rax, 0x4
      b9:      	vmovaps	xmmword ptr [rdx + rax], xmm0
      be:      	ret
0000000000000000 <dex_dot_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0xbe <dex_dot_vec2f8_independent+0xbe>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_dot_vec2f8_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x89 <dex_dot_vec2f8_independent+0x89>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x20
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	vmovaps	ymm0, ymmword ptr [rcx + 4*r10 - 0x60]
      37:      	vmulps	ymm0, ymm0, ymmword ptr [rcx + 4*r10 - 0x20]
      3e:      	vmovaps	ymm1, ymmword ptr [rcx + 4*r10 - 0x80]
      45:      	vmulps	ymm1, ymm1, ymmword ptr [rcx + 4*r10 - 0x40]
      4c:      	vaddps	ymm0, ymm1, ymm0
      50:      	vmovaps	ymmword ptr [rdx + r10 - 0x20], ymm0
      57:      	vmovaps	ymm0, ymmword ptr [rcx + 4*r10 + 0x20]
      5e:      	vmulps	ymm0, ymm0, ymmword ptr [rcx + 4*r10 + 0x60]
      65:      	vmovaps	ymm1, ymmword ptr [rcx + 4*r10]
      6b:      	vmulps	ymm1, ymm1, ymmword ptr [rcx + 4*r10 + 0x40]
      72:      	vaddps	ymm0, ymm1, ymm0
      76:      	vmovaps	ymmword ptr [rdx + r10], ymm0
      7c:      	add	rax, 0x2
      80:      	add	r10, 0x40
      84:      	cmp	r9, rax
      87:      	jne	0x30 <dex_dot_vec2f8_independent+0x30>
      89:      	test	r8b, 0x1
      8d:      	je	0xbe <dex_dot_vec2f8_independent+0xbe>
      8f:      	mov	r8, rax
      92:      	shl	r8, 0x7
      96:      	vmovaps	ymm0, ymmword ptr [rcx + r8]
      9c:      	vmovaps	ymm1, ymmword ptr [rcx + r8 + 0x20]
      a3:      	vmulps	ymm1, ymm1, ymmword ptr [rcx + r8 + 0x60]
      aa:      	vmulps	ymm0, ymm0, ymmword ptr [rcx + r8 + 0x40]
      b1:      	vaddps	ymm0, ymm0, ymm1
      b5:      	shl	rax, 0x5
      b9:      	vmovaps	ymmword ptr [rdx + rax], ymm0
      be:      	vzeroupper
      c1:      	ret
0000000000000000 <dex_dot_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec2f_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x2d <dex_dot_vec2f_dependent+0x2d>
       b:      	vmovss	xmm1, dword ptr [rip]   # 0x13 <dex_dot_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3d000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xaa <dex_dot_vec2f_dependent+0xaa>
      1f:      	jmp	0xc9 <dex_dot_vec2f_dependent+0xc9>
      24:      	vxorps	xmm0, xmm0, xmm0
      28:      	vmovss	dword ptr [rdx], xmm0
      2c:      	ret
      2d:      	mov	r9, r8
      30:      	and	r9, -0x2
      34:      	lea	r10, [rcx + 0x1c]
      38:      	vmovss	xmm0, dword ptr [rip]   # 0x40 <dex_dot_vec2f_dependent+0x40>
		000000000000003c:  IMAGE_REL_AMD64_REL32	__real@3e800000
      40:      	xor	eax, eax
      42:      	vmovss	xmm1, dword ptr [rip]   # 0x4a <dex_dot_vec2f_dependent+0x4a>
		0000000000000046:  IMAGE_REL_AMD64_REL32	__real@3e000000
      4a:      	nop	word ptr [rax + rax]
      50:      	vmulss	xmm0, xmm0, xmm1
      54:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x14]
      5a:      	vmulss	xmm0, xmm0, dword ptr [r10 - 0x1c]
      60:      	vmovss	xmm2, dword ptr [r10 - 0x18]
      66:      	vmovss	xmm3, dword ptr [r10 - 0x8]
      6c:      	vmulss	xmm2, xmm2, dword ptr [r10 - 0x10]
      72:      	vaddss	xmm0, xmm0, xmm2
      76:      	vmulss	xmm0, xmm0, xmm1
      7a:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x4]
      80:      	vmulss	xmm0, xmm0, dword ptr [r10 - 0xc]
      86:      	vmulss	xmm2, xmm3, dword ptr [r10]
      8b:      	vaddss	xmm0, xmm0, xmm2
      8f:      	add	rax, 0x2
      93:      	add	r10, 0x20
      97:      	cmp	r9, rax
      9a:      	jne	0x50 <dex_dot_vec2f_dependent+0x50>
      9c:      	vmulss	xmm1, xmm0, dword ptr [rip] # 0xa4 <dex_dot_vec2f_dependent+0xa4>
		00000000000000a0:  IMAGE_REL_AMD64_REL32	__real@3e000000
      a4:      	test	r8b, 0x1
      a8:      	je	0xc9 <dex_dot_vec2f_dependent+0xc9>
      aa:      	shl	rax, 0x4
      ae:      	vaddss	xmm0, xmm1, dword ptr [rcx + rax + 0x8]
      b4:      	vmulss	xmm0, xmm0, dword ptr [rcx + rax]
      b9:      	vmovss	xmm1, dword ptr [rcx + rax + 0x4]
      bf:      	vmulss	xmm1, xmm1, dword ptr [rcx + rax + 0xc]
      c5:      	vaddss	xmm0, xmm0, xmm1
      c9:      	vmovss	dword ptr [rdx], xmm0
      cd:      	ret
0000000000000000 <dex_dot_vec2f_independent>:
       0:      	sub	rsp, 0xa8
       7:      	vmovaps	xmmword ptr [rsp + 0x90], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0x80], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0x70], xmm13
      1f:      	vmovaps	xmmword ptr [rsp + 0x60], xmm12
      25:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
      2b:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      31:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      37:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      3d:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      43:      	vmovaps	xmmword ptr [rsp], xmm6
      48:      	test	r8, r8
      4b:      	je	0x242 <dex_dot_vec2f_independent+0x242>
      51:      	cmp	r8, 0x8
      55:      	jb	0x7b <dex_dot_vec2f_independent+0x7b>
      57:      	lea	rax, [rdx + 4*r8]
      5b:      	mov	r9, r8
      5e:      	shl	r9, 0x4
      62:      	add	r9, rcx
      65:      	cmp	rdx, r9
      68:      	setb	r9b
      6c:      	cmp	rcx, rax
      6f:      	setb	al
      72:      	test	r9b, al
      75:      	je	0x118 <dex_dot_vec2f_independent+0x118>
      7b:      	xor	eax, eax
      7d:      	mov	r9, rax
      80:      	or	r9, 0x1
      84:      	test	r8b, 0x1
      88:      	je	0xb2 <dex_dot_vec2f_independent+0xb2>
      8a:      	mov	r10, rax
      8d:      	shl	r10, 0x4
      91:      	vmovsd	xmm0, qword ptr [rcx + r10]
      97:      	vmovsd	xmm1, qword ptr [rcx + r10 + 0x8]
      9e:      	vmulps	xmm0, xmm0, xmm1
      a2:      	vmovshdup	xmm1, xmm0      # xmm1 = xmm0[1,1,3,3]
      a6:      	vaddss	xmm0, xmm0, xmm1
      aa:      	vmovss	dword ptr [rdx + 4*rax], xmm0
      af:      	mov	rax, r9
      b2:      	cmp	r8, r9
      b5:      	je	0x242 <dex_dot_vec2f_independent+0x242>
      bb:      	mov	r9, rax
      be:      	shl	r9, 0x4
      c2:      	add	rcx, r9
      c5:      	add	rcx, 0x18
      c9:      	nop	dword ptr [rax]
      d0:      	vmovsd	xmm0, qword ptr [rcx - 0x18]
      d5:      	vmovsd	xmm1, qword ptr [rcx - 0x10]
      da:      	vmulps	xmm0, xmm0, xmm1
      de:      	vmovshdup	xmm1, xmm0      # xmm1 = xmm0[1,1,3,3]
      e2:      	vaddss	xmm0, xmm0, xmm1
      e6:      	vmovss	dword ptr [rdx + 4*rax], xmm0
      eb:      	vmovsd	xmm0, qword ptr [rcx - 0x8]
      f0:      	vmovsd	xmm1, qword ptr [rcx]
      f4:      	vmulps	xmm0, xmm0, xmm1
      f8:      	vmovshdup	xmm1, xmm0      # xmm1 = xmm0[1,1,3,3]
      fc:      	vaddss	xmm0, xmm0, xmm1
     100:      	vmovss	dword ptr [rdx + 4*rax + 0x4], xmm0
     106:      	add	rax, 0x2
     10a:      	add	rcx, 0x20
     10e:      	cmp	r8, rax
     111:      	jne	0xd0 <dex_dot_vec2f_independent+0xd0>
     113:      	jmp	0x242 <dex_dot_vec2f_independent+0x242>
     118:      	mov	rax, r8
     11b:      	and	rax, -0x8
     11f:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x128 <dex_dot_vec2f_independent+0x128>
		0000000000000124:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     128:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x131 <dex_dot_vec2f_independent+0x131>
		000000000000012d:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     131:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x13a <dex_dot_vec2f_independent+0x13a>
		0000000000000136:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     13a:      	xor	r9d, r9d
     13d:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x146 <dex_dot_vec2f_independent+0x146>
		0000000000000142:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     146:      	mov	r10, rcx
     149:      	nop	dword ptr [rax]
     150:      	vmovups	ymm4, ymmword ptr [r10]
     155:      	vmovups	ymm7, ymmword ptr [r10 + 0x20]
     15b:      	vmovups	ymm5, ymmword ptr [r10 + 0x40]
     161:      	vmovups	ymm6, ymmword ptr [r10 + 0x60]
     167:      	vpermps	ymm8, ymm0, ymm6
     16c:      	vpermps	ymm9, ymm0, ymm5
     171:      	vblendps	ymm8, ymm9, ymm8, 0xc0  # ymm8 = ymm9[0,1,2,3,4,5],ymm8[6,7]
     177:      	vpermps	ymm9, ymm0, ymm7
     17c:      	vmovups	xmm10, xmmword ptr [r10]
     181:      	vmovups	xmm11, xmmword ptr [r10 + 0x10]
     187:      	vmovups	xmm12, xmmword ptr [r10 + 0x20]
     18d:      	vunpcklps	xmm13, xmm10, xmm11 # xmm13 = xmm10[0],xmm11[0],xmm10[1],xmm11[1]
     192:      	vblendps	xmm9, xmm9, xmm13, 0x3  # xmm9 = xmm13[0,1],xmm9[2,3]
     198:      	vblendps	ymm8, ymm9, ymm8, 0xf0  # ymm8 = ymm9[0,1,2,3],ymm8[4,5,6,7]
     19e:      	vpermps	ymm9, ymm1, ymm6
     1a3:      	vpermps	ymm13, ymm1, ymm5
     1a8:      	vblendps	ymm9, ymm13, ymm9, 0xc0 # ymm9 = ymm13[0,1,2,3,4,5],ymm9[6,7]
     1ae:      	vmovups	xmm13, xmmword ptr [r10 + 0x30]
     1b4:      	vunpcklps	xmm14, xmm12, xmm13 # xmm14 = xmm12[0],xmm13[0],xmm12[1],xmm13[1]
     1b9:      	vpermps	ymm15, ymm1, ymm4
     1be:      	vblendps	xmm14, xmm14, xmm15, 0x3 # xmm14 = xmm15[0,1],xmm14[2,3]
     1c4:      	vblendps	ymm9, ymm14, ymm9, 0xf0 # ymm9 = ymm14[0,1,2,3],ymm9[4,5,6,7]
     1ca:      	vpermps	ymm14, ymm2, ymm6
     1cf:      	vpermps	ymm15, ymm2, ymm5
     1d4:      	vblendps	ymm14, ymm15, ymm14, 0xc0 # ymm14 = ymm15[0,1,2,3,4,5],ymm14[6,7]
     1da:      	vpermps	ymm7, ymm2, ymm7
     1df:      	vunpckhps	xmm10, xmm10, xmm11 # xmm10 = xmm10[2],xmm11[2],xmm10[3],xmm11[3]
     1e4:      	vblendps	xmm7, xmm7, xmm10, 0x3  # xmm7 = xmm10[0,1],xmm7[2,3]
     1ea:      	vblendps	ymm7, ymm7, ymm14, 0xf0 # ymm7 = ymm7[0,1,2,3],ymm14[4,5,6,7]
     1f0:      	vmulps	ymm7, ymm8, ymm7
     1f4:      	vpermps	ymm6, ymm3, ymm6
     1f9:      	vpermps	ymm5, ymm3, ymm5
     1fe:      	vblendps	ymm5, ymm5, ymm6, 0xc0  # ymm5 = ymm5[0,1,2,3,4,5],ymm6[6,7]
     204:      	vunpckhps	xmm6, xmm12, xmm13 # xmm6 = xmm12[2],xmm13[2],xmm12[3],xmm13[3]
     209:      	vpermps	ymm4, ymm3, ymm4
     20e:      	vblendps	xmm4, xmm6, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm6[2,3]
     214:      	vblendps	ymm4, ymm4, ymm5, 0xf0  # ymm4 = ymm4[0,1,2,3],ymm5[4,5,6,7]
     21a:      	vmulps	ymm4, ymm9, ymm4
     21e:      	vaddps	ymm4, ymm7, ymm4
     222:      	vmovups	ymmword ptr [rdx + 4*r9], ymm4
     228:      	add	r9, 0x8
     22c:      	sub	r10, -0x80
     230:      	cmp	rax, r9
     233:      	jne	0x150 <dex_dot_vec2f_independent+0x150>
     239:      	cmp	r8, rax
     23c:      	jne	0x7d <dex_dot_vec2f_independent+0x7d>
     242:      	vmovaps	xmm6, xmmword ptr [rsp]
     247:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     24d:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     253:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     259:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     25f:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     265:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     26b:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     271:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     27a:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     283:      	add	rsp, 0xa8
     28a:      	vzeroupper
     28d:      	ret
0000000000000000 <dex_exp_vec2d2_independent>:
       0:      	sub	rsp, 0xa8
       7:      	vmovapd	xmmword ptr [rsp + 0x90], xmm15
      10:      	vmovapd	xmmword ptr [rsp + 0x80], xmm14
      19:      	vmovapd	xmmword ptr [rsp + 0x70], xmm13
      1f:      	vmovapd	xmmword ptr [rsp + 0x60], xmm12
      25:      	vmovapd	xmmword ptr [rsp + 0x50], xmm11
      2b:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
      31:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      37:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      3d:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      43:      	vmovapd	xmmword ptr [rsp], xmm6
      48:      	test	r8, r8
      4b:      	je	0x2e9 <dex_exp_vec2d2_independent+0x2e9>
      51:      	mov	eax, 0x10
      56:      	vmovddup	xmm11, qword ptr [rip]  # xmm11 = mem[0,0]
                                                # 0x5e <dex_exp_vec2d2_independent+0x5e>
		000000000000005a:  IMAGE_REL_AMD64_REL32	__real@3ff71547652b82fe
      5e:      	vmovddup	xmm13, qword ptr [rip]  # xmm13 = mem[0,0]
                                                # 0x66 <dex_exp_vec2d2_independent+0x66>
		0000000000000062:  IMAGE_REL_AMD64_REL32	__real@3de6124613a86d09
      66:      	vmovddup	xmm14, qword ptr [rip]  # xmm14 = mem[0,0]
                                                # 0x6e <dex_exp_vec2d2_independent+0x6e>
		000000000000006a:  IMAGE_REL_AMD64_REL32	__real@3e21eed8eff8d898
      6e:      	vmovddup	xmm15, qword ptr [rip]  # xmm15 = mem[0,0]
                                                # 0x76 <dex_exp_vec2d2_independent+0x76>
		0000000000000072:  IMAGE_REL_AMD64_REL32	__real@43300000000003ff
      76:      	vmovddup	xmm0, qword ptr [rip]   # xmm0 = mem[0,0]
                                                # 0x7e <dex_exp_vec2d2_independent+0x7e>
		000000000000007a:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      7e:      	vmovddup	xmm1, qword ptr [rip]   # xmm1 = mem[0,0]
                                                # 0x86 <dex_exp_vec2d2_independent+0x86>
		0000000000000082:  IMAGE_REL_AMD64_REL32	__real@7fffffffffffffff
      86:      	vmovddup	xmm2, qword ptr [rip]   # xmm2 = mem[0,0]
                                                # 0x8e <dex_exp_vec2d2_independent+0x8e>
		000000000000008a:  IMAGE_REL_AMD64_REL32	__real@4086231eb851eb85
      8e:      	vpbroadcastq	xmm3, qword ptr [rip] # 0x97 <dex_exp_vec2d2_independent+0x97>
		0000000000000093:  IMAGE_REL_AMD64_REL32	__real@7fefffffffffffff
      97:      	jmp	0xbd <dex_exp_vec2d2_independent+0xbd>
      99:      	nop	dword ptr [rax]
      a0:      	vmovapd	xmmword ptr [rdx + rax - 0x10], xmm4
      a6:      	vmovapd	xmmword ptr [rdx + rax], xmm6
      ab:      	add	rax, 0x20
      af:      	dec	r8
      b2:      	vmovapd	xmm11, xmm12
      b7:      	je	0x2e9 <dex_exp_vec2d2_independent+0x2e9>
      bd:      	vmovapd	xmm6, xmmword ptr [rcx + rax - 0x10]
      c3:      	vmulpd	xmm4, xmm11, xmm6
      c7:      	vroundpd	xmm4, xmm4, 0x8
      cd:      	vmulpd	xmm5, xmm4, xmmword ptr [rip] # 0xd5 <dex_exp_vec2d2_independent+0xd5>
		00000000000000d1:  IMAGE_REL_AMD64_REL32	__xmm@bfe62e4000000000bfe62e4000000000
      d5:      	vaddpd	xmm5, xmm6, xmm5
      d9:      	vmulpd	xmm7, xmm4, xmmword ptr [rip] # 0xe1 <dex_exp_vec2d2_independent+0xe1>
		00000000000000dd:  IMAGE_REL_AMD64_REL32	__xmm@beb7f7d1cf79abcabeb7f7d1cf79abca
      e1:      	vaddpd	xmm5, xmm5, xmm7
      e5:      	vmulpd	xmm7, xmm5, xmm5
      e9:      	vmulpd	xmm8, xmm7, xmm7
      ed:      	vmulpd	xmm9, xmm5, xmmword ptr [rip] # 0xf5 <dex_exp_vec2d2_independent+0xf5>
		00000000000000f1:  IMAGE_REL_AMD64_REL32	__xmm@3f811111111111113f81111111111111
      f5:      	vaddpd	xmm9, xmm9, xmmword ptr [rip] # 0xfd <dex_exp_vec2d2_independent+0xfd>
		00000000000000f9:  IMAGE_REL_AMD64_REL32	__xmm@3fa55555555555553fa5555555555555
      fd:      	vmulpd	xmm10, xmm5, xmmword ptr [rip] # 0x105 <dex_exp_vec2d2_independent+0x105>
		0000000000000101:  IMAGE_REL_AMD64_REL32	__xmm@3f2a01a01a01a01a3f2a01a01a01a01a
     105:      	vaddpd	xmm10, xmm10, xmmword ptr [rip] # 0x10d <dex_exp_vec2d2_independent+0x10d>
		0000000000000109:  IMAGE_REL_AMD64_REL32	__xmm@3f56c16c16c16c173f56c16c16c16c17
     10d:      	vmulpd	xmm10, xmm10, xmm7
     111:      	vaddpd	xmm9, xmm9, xmm10
     116:      	vmulpd	xmm10, xmm5, xmmword ptr [rip] # 0x11e <dex_exp_vec2d2_independent+0x11e>
		000000000000011a:  IMAGE_REL_AMD64_REL32	__xmm@3fc55555555555553fc5555555555555
     11e:      	vaddpd	xmm10, xmm10, xmmword ptr [rip] # 0x126 <dex_exp_vec2d2_independent+0x126>
		0000000000000122:  IMAGE_REL_AMD64_REL32	__xmm@3fe00000000000003fe0000000000000
     126:      	vmulpd	xmm10, xmm10, xmm7
     12a:      	vaddpd	xmm10, xmm10, xmm5
     12e:      	vmulpd	xmm9, xmm8, xmm9
     133:      	vaddpd	xmm9, xmm10, xmm9
     138:      	vmulpd	xmm10, xmm5, xmmword ptr [rip] # 0x140 <dex_exp_vec2d2_independent+0x140>
		000000000000013c:  IMAGE_REL_AMD64_REL32	__xmm@3e5ae64567f544e43e5ae64567f544e4
     140:      	vaddpd	xmm10, xmm10, xmmword ptr [rip] # 0x148 <dex_exp_vec2d2_independent+0x148>
		0000000000000144:  IMAGE_REL_AMD64_REL32	__xmm@3e927e4fb7789f5c3e927e4fb7789f5c
     148:      	vmulpd	xmm7, xmm10, xmm7
     14c:      	vmulpd	xmm10, xmm5, xmmword ptr [rip] # 0x154 <dex_exp_vec2d2_independent+0x154>
		0000000000000150:  IMAGE_REL_AMD64_REL32	__xmm@3ec71de3a556c7343ec71de3a556c734
     154:      	vaddpd	xmm10, xmm10, xmmword ptr [rip] # 0x15c <dex_exp_vec2d2_independent+0x15c>
		0000000000000158:  IMAGE_REL_AMD64_REL32	__xmm@3efa01a01a01a01a3efa01a01a01a01a
     15c:      	vaddpd	xmm7, xmm10, xmm7
     160:      	vmulpd	xmm5, xmm13, xmm5
     164:      	vaddpd	xmm5, xmm14, xmm5
     168:      	vmulpd	xmm5, xmm8, xmm5
     16c:      	vaddpd	xmm5, xmm5, xmm7
     170:      	vmulpd	xmm7, xmm8, xmm8
     175:      	vmulpd	xmm5, xmm7, xmm5
     179:      	vaddpd	xmm5, xmm9, xmm5
     17d:      	vaddpd	xmm4, xmm15, xmm4
     181:      	vpsllq	xmm4, xmm4, 0x34
     186:      	vaddpd	xmm5, xmm5, xmm0
     18a:      	vmulpd	xmm4, xmm5, xmm4
     18e:      	vandpd	xmm5, xmm6, xmm1
     192:      	vcmpnltpd	xmm7, xmm5, xmm2
     197:      	vpcmpgtq	xmm5, xmm5, xmm3
     19c:      	vorpd	xmm7, xmm7, xmm5
     1a0:      	vmovapd	xmm5, xmmword ptr [rcx + rax]
     1a5:      	vtestpd	xmm7, xmm7
     1aa:      	je	0x1cf <dex_exp_vec2d2_independent+0x1cf>
     1ac:      	vmovddup	xmm8, qword ptr [rip]   # xmm8 = mem[0,0]
                                                # 0x1b4 <dex_exp_vec2d2_independent+0x1b4>
		00000000000001b0:  IMAGE_REL_AMD64_REL32	__real@7ff0000000000000
     1b4:      	vblendvpd	xmm8, xmm8, xmmword ptr [rip - 0x1], xmm6 # 0x1bd <dex_exp_vec2d2_independent+0x1bd>
		00000000000001b9:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000000000000000000
     1be:      	vblendvpd	xmm4, xmm4, xmm8, xmm7
     1c4:      	vcmpunordpd	xmm7, xmm6, xmm6
     1c9:      	vblendvpd	xmm4, xmm4, xmm6, xmm7
     1cf:      	vmovapd	xmm12, xmm11
     1d4:      	vmulpd	xmm6, xmm11, xmm5
     1d8:      	vroundpd	xmm6, xmm6, 0x8
     1de:      	vmulpd	xmm7, xmm6, xmmword ptr [rip] # 0x1e6 <dex_exp_vec2d2_independent+0x1e6>
		00000000000001e2:  IMAGE_REL_AMD64_REL32	__xmm@bfe62e4000000000bfe62e4000000000
     1e6:      	vaddpd	xmm7, xmm5, xmm7
     1ea:      	vmulpd	xmm8, xmm6, xmmword ptr [rip] # 0x1f2 <dex_exp_vec2d2_independent+0x1f2>
		00000000000001ee:  IMAGE_REL_AMD64_REL32	__xmm@beb7f7d1cf79abcabeb7f7d1cf79abca
     1f2:      	vaddpd	xmm7, xmm8, xmm7
     1f6:      	vmulpd	xmm8, xmm7, xmm7
     1fa:      	vmulpd	xmm9, xmm8, xmm8
     1ff:      	vmulpd	xmm10, xmm7, xmmword ptr [rip] # 0x207 <dex_exp_vec2d2_independent+0x207>
		0000000000000203:  IMAGE_REL_AMD64_REL32	__xmm@3f811111111111113f81111111111111
     207:      	vaddpd	xmm10, xmm10, xmmword ptr [rip] # 0x20f <dex_exp_vec2d2_independent+0x20f>
		000000000000020b:  IMAGE_REL_AMD64_REL32	__xmm@3fa55555555555553fa5555555555555
     20f:      	vmulpd	xmm11, xmm7, xmmword ptr [rip] # 0x217 <dex_exp_vec2d2_independent+0x217>
		0000000000000213:  IMAGE_REL_AMD64_REL32	__xmm@3f2a01a01a01a01a3f2a01a01a01a01a
     217:      	vaddpd	xmm11, xmm11, xmmword ptr [rip] # 0x21f <dex_exp_vec2d2_independent+0x21f>
		000000000000021b:  IMAGE_REL_AMD64_REL32	__xmm@3f56c16c16c16c173f56c16c16c16c17
     21f:      	vmulpd	xmm11, xmm8, xmm11
     224:      	vaddpd	xmm10, xmm10, xmm11
     229:      	vmulpd	xmm11, xmm7, xmmword ptr [rip] # 0x231 <dex_exp_vec2d2_independent+0x231>
		000000000000022d:  IMAGE_REL_AMD64_REL32	__xmm@3fc55555555555553fc5555555555555
     231:      	vaddpd	xmm11, xmm11, xmmword ptr [rip] # 0x239 <dex_exp_vec2d2_independent+0x239>
		0000000000000235:  IMAGE_REL_AMD64_REL32	__xmm@3fe00000000000003fe0000000000000
     239:      	vmulpd	xmm11, xmm8, xmm11
     23e:      	vaddpd	xmm11, xmm11, xmm7
     242:      	vmulpd	xmm10, xmm9, xmm10
     247:      	vaddpd	xmm10, xmm11, xmm10
     24c:      	vmulpd	xmm11, xmm7, xmmword ptr [rip] # 0x254 <dex_exp_vec2d2_independent+0x254>
		0000000000000250:  IMAGE_REL_AMD64_REL32	__xmm@3e5ae64567f544e43e5ae64567f544e4
     254:      	vaddpd	xmm11, xmm11, xmmword ptr [rip] # 0x25c <dex_exp_vec2d2_independent+0x25c>
		0000000000000258:  IMAGE_REL_AMD64_REL32	__xmm@3e927e4fb7789f5c3e927e4fb7789f5c
     25c:      	vmulpd	xmm8, xmm8, xmm11
     261:      	vmulpd	xmm11, xmm7, xmmword ptr [rip] # 0x269 <dex_exp_vec2d2_independent+0x269>
		0000000000000265:  IMAGE_REL_AMD64_REL32	__xmm@3ec71de3a556c7343ec71de3a556c734
     269:      	vaddpd	xmm11, xmm11, xmmword ptr [rip] # 0x271 <dex_exp_vec2d2_independent+0x271>
		000000000000026d:  IMAGE_REL_AMD64_REL32	__xmm@3efa01a01a01a01a3efa01a01a01a01a
     271:      	vaddpd	xmm8, xmm11, xmm8
     276:      	vmulpd	xmm7, xmm13, xmm7
     27a:      	vaddpd	xmm7, xmm14, xmm7
     27e:      	vmulpd	xmm7, xmm9, xmm7
     282:      	vaddpd	xmm7, xmm8, xmm7
     286:      	vmulpd	xmm8, xmm9, xmm9
     28b:      	vmulpd	xmm7, xmm8, xmm7
     28f:      	vaddpd	xmm7, xmm10, xmm7
     293:      	vaddpd	xmm6, xmm15, xmm6
     297:      	vpsllq	xmm6, xmm6, 0x34
     29c:      	vaddpd	xmm7, xmm7, xmm0
     2a0:      	vmulpd	xmm6, xmm7, xmm6
     2a4:      	vandpd	xmm7, xmm5, xmm1
     2a8:      	vcmpnltpd	xmm8, xmm7, xmm2
     2ad:      	vpcmpgtq	xmm7, xmm7, xmm3
     2b2:      	vorpd	xmm7, xmm8, xmm7
     2b6:      	vtestpd	xmm7, xmm7
     2bb:      	je	0xa0 <dex_exp_vec2d2_independent+0xa0>
     2c1:      	vmovddup	xmm8, qword ptr [rip]   # xmm8 = mem[0,0]
                                                # 0x2c9 <dex_exp_vec2d2_independent+0x2c9>
		00000000000002c5:  IMAGE_REL_AMD64_REL32	__real@7ff0000000000000
     2c9:      	vblendvpd	xmm8, xmm8, xmmword ptr [rip - 0x1], xmm5 # 0x2d2 <dex_exp_vec2d2_independent+0x2d2>
		00000000000002ce:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000000000000000000
     2d3:      	vblendvpd	xmm6, xmm6, xmm8, xmm7
     2d9:      	vcmpunordpd	xmm7, xmm5, xmm5
     2de:      	vblendvpd	xmm6, xmm6, xmm5, xmm7
     2e4:      	jmp	0xa0 <dex_exp_vec2d2_independent+0xa0>
     2e9:      	vmovaps	xmm6, xmmword ptr [rsp]
     2ee:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     2f4:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     2fa:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     300:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     306:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     30c:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     312:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     318:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     321:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     32a:      	add	rsp, 0xa8
     331:      	ret
0000000000000000 <dex_exp_vec2d4_independent>:
       0:      	sub	rsp, 0xa8
       7:      	vmovapd	xmmword ptr [rsp + 0x90], xmm15
      10:      	vmovapd	xmmword ptr [rsp + 0x80], xmm14
      19:      	vmovapd	xmmword ptr [rsp + 0x70], xmm13
      1f:      	vmovapd	xmmword ptr [rsp + 0x60], xmm12
      25:      	vmovapd	xmmword ptr [rsp + 0x50], xmm11
      2b:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
      31:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      37:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      3d:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      43:      	vmovapd	xmmword ptr [rsp], xmm6
      48:      	test	r8, r8
      4b:      	je	0x3d3 <dex_exp_vec2d4_independent+0x3d3>
      51:      	mov	eax, 0x20
      56:      	vbroadcastsd	ymm12, qword ptr [rip] # 0x5f <dex_exp_vec2d4_independent+0x5f>
		000000000000005b:  IMAGE_REL_AMD64_REL32	__real@3ff71547652b82fe
      5f:      	vbroadcastsd	ymm14, qword ptr [rip] # 0x68 <dex_exp_vec2d4_independent+0x68>
		0000000000000064:  IMAGE_REL_AMD64_REL32	__real@3f81111111111111
      68:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x71 <dex_exp_vec2d4_independent+0x71>
		000000000000006d:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      71:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x7a <dex_exp_vec2d4_independent+0x7a>
		0000000000000076:  IMAGE_REL_AMD64_REL32	__real@7fffffffffffffff
      7a:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x83 <dex_exp_vec2d4_independent+0x83>
		000000000000007f:  IMAGE_REL_AMD64_REL32	__real@4086231eb851eb85
      83:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x8c <dex_exp_vec2d4_independent+0x8c>
		0000000000000088:  IMAGE_REL_AMD64_REL32	__real@7ff0000000000000
      8c:      	vpcmpeqd	ymm4, ymm4, ymm4
      90:      	jmp	0xc2 <dex_exp_vec2d4_independent+0xc2>
      92:      	nop	word ptr cs:[rax + rax]
      a0:      	vmovapd	ymmword ptr [rdx + rax - 0x20], ymm5
      a6:      	vmovapd	ymmword ptr [rdx + rax], ymm7
      ab:      	add	rax, 0x40
      af:      	dec	r8
      b2:      	vmovapd	ymm12, ymm13
      b7:      	vmovapd	ymm14, ymm15
      bc:      	je	0x3d3 <dex_exp_vec2d4_independent+0x3d3>
      c2:      	vmovapd	ymm7, ymmword ptr [rcx + rax - 0x20]
      c8:      	vmulpd	ymm5, ymm12, ymm7
      cc:      	vroundpd	ymm5, ymm5, 0x8
      d2:      	vbroadcastsd	ymm6, qword ptr [rip] # 0xdb <dex_exp_vec2d4_independent+0xdb>
		00000000000000d7:  IMAGE_REL_AMD64_REL32	__real@bfe62e4000000000
      db:      	vmulpd	ymm6, ymm5, ymm6
      df:      	vaddpd	ymm6, ymm7, ymm6
      e3:      	vbroadcastsd	ymm8, qword ptr [rip] # 0xec <dex_exp_vec2d4_independent+0xec>
		00000000000000e8:  IMAGE_REL_AMD64_REL32	__real@beb7f7d1cf79abca
      ec:      	vmulpd	ymm8, ymm8, ymm5
      f0:      	vaddpd	ymm6, ymm8, ymm6
      f4:      	vmulpd	ymm8, ymm6, ymm6
      f8:      	vmulpd	ymm9, ymm8, ymm8
      fd:      	vmulpd	ymm10, ymm14, ymm6
     101:      	vbroadcastsd	ymm11, qword ptr [rip] # 0x10a <dex_exp_vec2d4_independent+0x10a>
		0000000000000106:  IMAGE_REL_AMD64_REL32	__real@3fa5555555555555
     10a:      	vaddpd	ymm10, ymm10, ymm11
     10f:      	vbroadcastsd	ymm11, qword ptr [rip] # 0x118 <dex_exp_vec2d4_independent+0x118>
		0000000000000114:  IMAGE_REL_AMD64_REL32	__real@3f2a01a01a01a01a
     118:      	vmulpd	ymm11, ymm11, ymm6
     11c:      	vbroadcastsd	ymm13, qword ptr [rip] # 0x125 <dex_exp_vec2d4_independent+0x125>
		0000000000000121:  IMAGE_REL_AMD64_REL32	__real@3f56c16c16c16c17
     125:      	vaddpd	ymm11, ymm11, ymm13
     12a:      	vmulpd	ymm11, ymm8, ymm11
     12f:      	vaddpd	ymm10, ymm10, ymm11
     134:      	vbroadcastsd	ymm11, qword ptr [rip] # 0x13d <dex_exp_vec2d4_independent+0x13d>
		0000000000000139:  IMAGE_REL_AMD64_REL32	__real@3fc5555555555555
     13d:      	vmulpd	ymm11, ymm11, ymm6
     141:      	vbroadcastsd	ymm13, qword ptr [rip] # 0x14a <dex_exp_vec2d4_independent+0x14a>
		0000000000000146:  IMAGE_REL_AMD64_REL32	__real@3fe0000000000000
     14a:      	vaddpd	ymm11, ymm11, ymm13
     14f:      	vmulpd	ymm11, ymm8, ymm11
     154:      	vaddpd	ymm11, ymm11, ymm6
     158:      	vmulpd	ymm10, ymm9, ymm10
     15d:      	vaddpd	ymm10, ymm11, ymm10
     162:      	vbroadcastsd	ymm11, qword ptr [rip] # 0x16b <dex_exp_vec2d4_independent+0x16b>
		0000000000000167:  IMAGE_REL_AMD64_REL32	__real@3e5ae64567f544e4
     16b:      	vmulpd	ymm11, ymm11, ymm6
     16f:      	vbroadcastsd	ymm13, qword ptr [rip] # 0x178 <dex_exp_vec2d4_independent+0x178>
		0000000000000174:  IMAGE_REL_AMD64_REL32	__real@3e927e4fb7789f5c
     178:      	vaddpd	ymm11, ymm11, ymm13
     17d:      	vmulpd	ymm8, ymm8, ymm11
     182:      	vbroadcastsd	ymm11, qword ptr [rip] # 0x18b <dex_exp_vec2d4_independent+0x18b>
		0000000000000187:  IMAGE_REL_AMD64_REL32	__real@3ec71de3a556c734
     18b:      	vmulpd	ymm11, ymm11, ymm6
     18f:      	vbroadcastsd	ymm13, qword ptr [rip] # 0x198 <dex_exp_vec2d4_independent+0x198>
		0000000000000194:  IMAGE_REL_AMD64_REL32	__real@3efa01a01a01a01a
     198:      	vaddpd	ymm11, ymm11, ymm13
     19d:      	vaddpd	ymm8, ymm11, ymm8
     1a2:      	vbroadcastsd	ymm11, qword ptr [rip] # 0x1ab <dex_exp_vec2d4_independent+0x1ab>
		00000000000001a7:  IMAGE_REL_AMD64_REL32	__real@3de6124613a86d09
     1ab:      	vmulpd	ymm6, ymm11, ymm6
     1af:      	vbroadcastsd	ymm11, qword ptr [rip] # 0x1b8 <dex_exp_vec2d4_independent+0x1b8>
		00000000000001b4:  IMAGE_REL_AMD64_REL32	__real@3e21eed8eff8d898
     1b8:      	vaddpd	ymm6, ymm11, ymm6
     1bc:      	vmulpd	ymm6, ymm9, ymm6
     1c0:      	vaddpd	ymm6, ymm8, ymm6
     1c4:      	vmulpd	ymm8, ymm9, ymm9
     1c9:      	vmulpd	ymm6, ymm8, ymm6
     1cd:      	vaddpd	ymm6, ymm10, ymm6
     1d1:      	vbroadcastsd	ymm8, qword ptr [rip] # 0x1da <dex_exp_vec2d4_independent+0x1da>
		00000000000001d6:  IMAGE_REL_AMD64_REL32	__real@43300000000003ff
     1da:      	vaddpd	ymm5, ymm8, ymm5
     1de:      	vpsllq	ymm5, ymm5, 0x34
     1e3:      	vaddpd	ymm6, ymm6, ymm0
     1e7:      	vmulpd	ymm5, ymm6, ymm5
     1eb:      	vandpd	ymm6, ymm7, ymm1
     1ef:      	vcmpltpd	ymm8, ymm6, ymm2
     1f4:      	vcmpneq_oqpd	ymm6, ymm6, ymm3
     1f9:      	vandpd	ymm8, ymm8, ymm6
     1fd:      	vmovapd	ymm6, ymmword ptr [rcx + rax]
     202:      	vptest	ymm8, ymm4
     207:      	jb	0x23f <dex_exp_vec2d4_independent+0x23f>
     209:      	vextracti128	xmm9, ymm8, 0x1
     20f:      	vpackssdw	xmm8, xmm8, xmm9
     214:      	vpsrad	ymm9, ymm7, 0x1f
     219:      	vblendvpd	ymm9, ymm3, ymmword ptr [rip - 0x1], ymm9 # 0x222 <dex_exp_vec2d4_independent+0x222>
		000000000000021e:  IMAGE_REL_AMD64_REL32	__ymm@0000000000000000000000000000000000000000000000000000000000000000
     223:      	vpslld	xmm8, xmm8, 0x1f
     229:      	vpmovsxdq	ymm8, xmm8
     22e:      	vblendvpd	ymm5, ymm9, ymm5, ymm8
     234:      	vcmpunordpd	ymm8, ymm7, ymm7
     239:      	vblendvpd	ymm5, ymm5, ymm7, ymm8
     23f:      	vmovapd	ymm13, ymm12
     244:      	vmulpd	ymm7, ymm12, ymm6
     248:      	vroundpd	ymm7, ymm7, 0x8
     24e:      	vbroadcastsd	ymm8, qword ptr [rip] # 0x257 <dex_exp_vec2d4_independent+0x257>
		0000000000000253:  IMAGE_REL_AMD64_REL32	__real@bfe62e4000000000
     257:      	vmulpd	ymm8, ymm8, ymm7
     25b:      	vaddpd	ymm8, ymm8, ymm6
     25f:      	vbroadcastsd	ymm9, qword ptr [rip] # 0x268 <dex_exp_vec2d4_independent+0x268>
		0000000000000264:  IMAGE_REL_AMD64_REL32	__real@beb7f7d1cf79abca
     268:      	vmulpd	ymm9, ymm9, ymm7
     26c:      	vaddpd	ymm8, ymm8, ymm9
     271:      	vmulpd	ymm9, ymm8, ymm8
     276:      	vmulpd	ymm10, ymm9, ymm9
     27b:      	vmovapd	ymm15, ymm14
     280:      	vmulpd	ymm11, ymm8, ymm14
     285:      	vbroadcastsd	ymm12, qword ptr [rip] # 0x28e <dex_exp_vec2d4_independent+0x28e>
		000000000000028a:  IMAGE_REL_AMD64_REL32	__real@3fa5555555555555
     28e:      	vaddpd	ymm11, ymm11, ymm12
     293:      	vbroadcastsd	ymm12, qword ptr [rip] # 0x29c <dex_exp_vec2d4_independent+0x29c>
		0000000000000298:  IMAGE_REL_AMD64_REL32	__real@3f2a01a01a01a01a
     29c:      	vmulpd	ymm12, ymm8, ymm12
     2a1:      	vbroadcastsd	ymm14, qword ptr [rip] # 0x2aa <dex_exp_vec2d4_independent+0x2aa>
		00000000000002a6:  IMAGE_REL_AMD64_REL32	__real@3f56c16c16c16c17
     2aa:      	vaddpd	ymm12, ymm12, ymm14
     2af:      	vmulpd	ymm12, ymm9, ymm12
     2b4:      	vaddpd	ymm11, ymm11, ymm12
     2b9:      	vbroadcastsd	ymm12, qword ptr [rip] # 0x2c2 <dex_exp_vec2d4_independent+0x2c2>
		00000000000002be:  IMAGE_REL_AMD64_REL32	__real@3fc5555555555555
     2c2:      	vmulpd	ymm12, ymm8, ymm12
     2c7:      	vbroadcastsd	ymm14, qword ptr [rip] # 0x2d0 <dex_exp_vec2d4_independent+0x2d0>
		00000000000002cc:  IMAGE_REL_AMD64_REL32	__real@3fe0000000000000
     2d0:      	vaddpd	ymm12, ymm12, ymm14
     2d5:      	vmulpd	ymm12, ymm9, ymm12
     2da:      	vaddpd	ymm12, ymm8, ymm12
     2df:      	vmulpd	ymm11, ymm10, ymm11
     2e4:      	vaddpd	ymm11, ymm12, ymm11
     2e9:      	vbroadcastsd	ymm12, qword ptr [rip] # 0x2f2 <dex_exp_vec2d4_independent+0x2f2>
		00000000000002ee:  IMAGE_REL_AMD64_REL32	__real@3e5ae64567f544e4
     2f2:      	vmulpd	ymm12, ymm8, ymm12
     2f7:      	vbroadcastsd	ymm14, qword ptr [rip] # 0x300 <dex_exp_vec2d4_independent+0x300>
		00000000000002fc:  IMAGE_REL_AMD64_REL32	__real@3e927e4fb7789f5c
     300:      	vaddpd	ymm12, ymm12, ymm14
     305:      	vmulpd	ymm9, ymm9, ymm12
     30a:      	vbroadcastsd	ymm12, qword ptr [rip] # 0x313 <dex_exp_vec2d4_independent+0x313>
		000000000000030f:  IMAGE_REL_AMD64_REL32	__real@3ec71de3a556c734
     313:      	vmulpd	ymm12, ymm8, ymm12
     318:      	vbroadcastsd	ymm14, qword ptr [rip] # 0x321 <dex_exp_vec2d4_independent+0x321>
		000000000000031d:  IMAGE_REL_AMD64_REL32	__real@3efa01a01a01a01a
     321:      	vaddpd	ymm12, ymm12, ymm14
     326:      	vaddpd	ymm9, ymm12, ymm9
     32b:      	vbroadcastsd	ymm12, qword ptr [rip] # 0x334 <dex_exp_vec2d4_independent+0x334>
		0000000000000330:  IMAGE_REL_AMD64_REL32	__real@3de6124613a86d09
     334:      	vmulpd	ymm8, ymm8, ymm12
     339:      	vbroadcastsd	ymm12, qword ptr [rip] # 0x342 <dex_exp_vec2d4_independent+0x342>
		000000000000033e:  IMAGE_REL_AMD64_REL32	__real@3e21eed8eff8d898
     342:      	vaddpd	ymm8, ymm8, ymm12
     347:      	vmulpd	ymm8, ymm10, ymm8
     34c:      	vaddpd	ymm8, ymm8, ymm9
     351:      	vmulpd	ymm9, ymm10, ymm10
     356:      	vmulpd	ymm8, ymm9, ymm8
     35b:      	vaddpd	ymm8, ymm11, ymm8
     360:      	vbroadcastsd	ymm9, qword ptr [rip] # 0x369 <dex_exp_vec2d4_independent+0x369>
		0000000000000365:  IMAGE_REL_AMD64_REL32	__real@43300000000003ff
     369:      	vaddpd	ymm7, ymm9, ymm7
     36d:      	vpsllq	ymm7, ymm7, 0x34
     372:      	vaddpd	ymm8, ymm8, ymm0
     376:      	vmulpd	ymm7, ymm8, ymm7
     37a:      	vandpd	ymm8, ymm6, ymm1
     37e:      	vcmpltpd	ymm9, ymm8, ymm2
     383:      	vcmpneq_oqpd	ymm8, ymm8, ymm3
     388:      	vandpd	ymm8, ymm9, ymm8
     38d:      	vptest	ymm8, ymm4
     392:      	jb	0xa0 <dex_exp_vec2d4_independent+0xa0>
     398:      	vextracti128	xmm9, ymm8, 0x1
     39e:      	vpackssdw	xmm8, xmm8, xmm9
     3a3:      	vpsrad	ymm9, ymm6, 0x1f
     3a8:      	vblendvpd	ymm9, ymm3, ymmword ptr [rip - 0x1], ymm9 # 0x3b1 <dex_exp_vec2d4_independent+0x3b1>
		00000000000003ad:  IMAGE_REL_AMD64_REL32	__ymm@0000000000000000000000000000000000000000000000000000000000000000
     3b2:      	vpslld	xmm8, xmm8, 0x1f
     3b8:      	vpmovsxdq	ymm8, xmm8
     3bd:      	vblendvpd	ymm7, ymm9, ymm7, ymm8
     3c3:      	vcmpunordpd	ymm8, ymm6, ymm6
     3c8:      	vblendvpd	ymm7, ymm7, ymm6, ymm8
     3ce:      	jmp	0xa0 <dex_exp_vec2d4_independent+0xa0>
     3d3:      	vmovaps	xmm6, xmmword ptr [rsp]
     3d8:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     3de:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     3e4:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     3ea:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     3f0:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     3f6:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     3fc:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     402:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     40b:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     414:      	add	rsp, 0xa8
     41b:      	vzeroupper
     41e:      	ret
0000000000000000 <dex_exp_vec2d8_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	rsi
       6:      	push	rdi
       7:      	push	rbx
       8:      	sub	rsp, 0xc8
       f:      	lea	rbp, [rsp + 0x80]
      17:      	and	rsp, -0x20
      1b:      	mov	rax, qword ptr [rip]    # 0x22 <dex_exp_vec2d8_independent+0x22>
		000000000000001e:  IMAGE_REL_AMD64_REL32	__security_cookie
      22:      	xor	rax, rbp
      25:      	mov	qword ptr [rsp + 0xc0], rax
      2d:      	test	r8, r8
      30:      	je	0x9c <dex_exp_vec2d8_independent+0x9c>
      32:      	mov	rsi, r8
      35:      	mov	rdi, rdx
      38:      	mov	rbx, rcx
      3b:      	lea	r14, [rsp + 0xbf]
      43:      	lea	r15, [rsp + 0x20]
      48:      	nop	dword ptr [rax + rax]
      50:      	mov	rcx, r14
      53:      	mov	rdx, r15
      56:      	mov	r8, rbx
      59:      	vzeroupper
      5c:      	call	0x61 <dex_exp_vec2d8_independent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	??$?RV?$vec2@VVec8d@@@dex@@@<lambda_1>@?0??gfx@?$Fixture@Uexp_spec@vecbench@@N$07@vecbench@@SA@AEBV?$tuple@V?$vec2@VVec8d@@@dex@@@std@@@Z@QEBA?A?<auto>@@AEBV?$vec2@VVec8d@@@dex@@@Z
      61:      	vmovaps	ymm0, ymmword ptr [rsp + 0x20]
      67:      	vmovaps	ymm1, ymmword ptr [rsp + 0x40]
      6d:      	vmovaps	ymm2, ymmword ptr [rsp + 0x60]
      73:      	vmovaps	ymm3, ymmword ptr [rsp + 0x80]
      7c:      	vmovaps	ymmword ptr [rdi + 0x60], ymm3
      81:      	vmovaps	ymmword ptr [rdi + 0x40], ymm2
      86:      	vmovaps	ymmword ptr [rdi + 0x20], ymm1
      8b:      	vmovaps	ymmword ptr [rdi], ymm0
      8f:      	sub	rbx, -0x80
      93:      	sub	rdi, -0x80
      97:      	dec	rsi
      9a:      	jne	0x50 <dex_exp_vec2d8_independent+0x50>
      9c:      	mov	rcx, qword ptr [rsp + 0xc0]
      a4:      	xor	rcx, rbp
      a7:      	cmp	rcx, qword ptr [rip]    # 0xae <dex_exp_vec2d8_independent+0xae>
		00000000000000aa:  IMAGE_REL_AMD64_REL32	__security_cookie
      ae:      	jne	0xc0 <dex_exp_vec2d8_independent+0xc0>
      b0:      	lea	rsp, [rbp + 0x48]
      b4:      	pop	rbx
      b5:      	pop	rdi
      b6:      	pop	rsi
      b7:      	pop	r14
      b9:      	pop	r15
      bb:      	pop	rbp
      bc:      	vzeroupper
      bf:      	ret
      c0:      	vzeroupper
      c3:      	call	0xc8 <dex_exp_vec2d8_independent+0xc8>
		00000000000000c4:  IMAGE_REL_AMD64_REL32	__security_check_cookie
      c8:      	int3
0000000000000000 <dex_exp_vec2d_dependent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0x50
       7:      	vmovapd	xmmword ptr [rsp + 0x40], xmm8
       d:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      13:      	vmovapd	xmmword ptr [rsp + 0x20], xmm6
      19:      	mov	rsi, rdx
      1c:      	test	r8, r8
      1f:      	je	0x6a <dex_exp_vec2d_dependent+0x6a>
      21:      	mov	rdi, r8
      24:      	mov	rbx, rcx
      27:      	add	rbx, 0x8
      2b:      	vmovsd	xmm6, qword ptr [rip]   # 0x33 <dex_exp_vec2d_dependent+0x33>
		000000000000002f:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      33:      	vmovsd	xmm8, qword ptr [rip]   # 0x3b <dex_exp_vec2d_dependent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      3b:      	nop	dword ptr [rax + rax]
      40:      	vmovsd	xmm7, qword ptr [rbx]
      44:      	vmulsd	xmm0, xmm8, xmm6
      48:      	vaddsd	xmm0, xmm0, qword ptr [rbx - 0x8]
      4d:      	call	0x52 <dex_exp_vec2d_dependent+0x52>
		000000000000004e:  IMAGE_REL_AMD64_REL32	exp
      52:      	vmovapd	xmm6, xmm0
      56:      	vmovaps	xmm0, xmm7
      5a:      	call	0x5f <dex_exp_vec2d_dependent+0x5f>
		000000000000005b:  IMAGE_REL_AMD64_REL32	exp
      5f:      	add	rbx, 0x10
      63:      	dec	rdi
      66:      	jne	0x40 <dex_exp_vec2d_dependent+0x40>
      68:      	jmp	0x72 <dex_exp_vec2d_dependent+0x72>
      6a:      	vxorps	xmm0, xmm0, xmm0
      6e:      	vxorpd	xmm6, xmm6, xmm6
      72:      	vmovsd	qword ptr [rsi], xmm6
      76:      	vmovsd	qword ptr [rsi + 0x8], xmm0
      7b:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      81:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      87:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
      8d:      	add	rsp, 0x50
      91:      	pop	rbx
      92:      	pop	rdi
      93:      	pop	rsi
      94:      	ret
0000000000000000 <dex_exp_vec2d_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x48
       9:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
       f:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      15:      	test	r8, r8
      18:      	je	0x65 <dex_exp_vec2d_independent+0x65>
      1a:      	mov	rsi, r8
      1d:      	mov	rdi, rdx
      20:      	mov	rbx, rcx
      23:      	mov	r14d, 0x8
      29:      	nop	dword ptr [rax]
      30:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x8]
      37:      	vmovsd	xmm6, qword ptr [rbx + r14]
      3d:      	call	0x42 <dex_exp_vec2d_independent+0x42>
		000000000000003e:  IMAGE_REL_AMD64_REL32	exp
      42:      	vmovaps	xmm7, xmm0
      46:      	vmovaps	xmm0, xmm6
      4a:      	call	0x4f <dex_exp_vec2d_independent+0x4f>
		000000000000004b:  IMAGE_REL_AMD64_REL32	exp
      4f:      	vmovsd	qword ptr [rdi + r14 - 0x8], xmm7
      56:      	vmovsd	qword ptr [rdi + r14], xmm0
      5c:      	add	r14, 0x10
      60:      	dec	rsi
      63:      	jne	0x30 <dex_exp_vec2d_independent+0x30>
      65:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      6b:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      71:      	add	rsp, 0x48
      75:      	pop	rbx
      76:      	pop	rdi
      77:      	pop	rsi
      78:      	pop	r14
      7a:      	ret
0000000000000000 <dex_exp_vec2f4_independent>:
       0:      	sub	rsp, 0xa8
       7:      	vmovaps	xmmword ptr [rsp + 0x90], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0x80], xmm14
      19:      	vmovdqa	xmmword ptr [rsp + 0x70], xmm13
      1f:      	vmovaps	xmmword ptr [rsp + 0x60], xmm12
      25:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
      2b:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      31:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      37:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      3d:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      43:      	vmovaps	xmmword ptr [rsp], xmm6
      48:      	test	r8, r8
      4b:      	je	0x28f <dex_exp_vec2f4_independent+0x28f>
      51:      	mov	eax, 0x10
      56:      	vbroadcastss	xmm4, dword ptr [rip] # 0x5f <dex_exp_vec2f4_independent+0x5f>
		000000000000005b:  IMAGE_REL_AMD64_REL32	__real@3fb8aa3b
      5f:      	vbroadcastss	xmm6, dword ptr [rip] # 0x68 <dex_exp_vec2f4_independent+0x68>
		0000000000000064:  IMAGE_REL_AMD64_REL32	__real@39500d01
      68:      	vbroadcastss	xmm8, dword ptr [rip] # 0x71 <dex_exp_vec2f4_independent+0x71>
		000000000000006d:  IMAGE_REL_AMD64_REL32	__real@3d2aaaab
      71:      	vbroadcastss	xmm9, dword ptr [rip] # 0x7a <dex_exp_vec2f4_independent+0x7a>
		0000000000000076:  IMAGE_REL_AMD64_REL32	__real@4b00007f
      7a:      	vbroadcastss	xmm10, dword ptr [rip] # 0x83 <dex_exp_vec2f4_independent+0x83>
		000000000000007f:  IMAGE_REL_AMD64_REL32	__real@3f800000
      83:      	vbroadcastss	xmm11, dword ptr [rip] # 0x8c <dex_exp_vec2f4_independent+0x8c>
		0000000000000088:  IMAGE_REL_AMD64_REL32	__real@7fffffff
      8c:      	vbroadcastss	xmm12, dword ptr [rip] # 0x95 <dex_exp_vec2f4_independent+0x95>
		0000000000000091:  IMAGE_REL_AMD64_REL32	__real@42ae999a
      95:      	vpbroadcastd	xmm13, dword ptr [rip] # 0x9e <dex_exp_vec2f4_independent+0x9e>
		000000000000009a:  IMAGE_REL_AMD64_REL32	__real@7f7fffff
      9e:      	jmp	0xc0 <dex_exp_vec2f4_independent+0xc0>
      a0:      	vmovaps	xmmword ptr [rdx + rax - 0x10], xmm14
      a6:      	vmovaps	xmmword ptr [rdx + rax], xmm0
      ab:      	add	rax, 0x20
      af:      	dec	r8
      b2:      	vmovaps	xmm4, xmm5
      b6:      	vmovaps	xmm6, xmm7
      ba:      	je	0x28f <dex_exp_vec2f4_independent+0x28f>
      c0:      	vmovaps	xmm0, xmmword ptr [rcx + rax - 0x10]
      c6:      	vmulps	xmm1, xmm0, xmm4
      ca:      	vroundps	xmm1, xmm1, 0x8
      d0:      	vbroadcastss	xmm2, dword ptr [rip] # 0xd9 <dex_exp_vec2f4_independent+0xd9>
		00000000000000d5:  IMAGE_REL_AMD64_REL32	__real@bf318000
      d9:      	vmulps	xmm14, xmm1, xmm2
      dd:      	vaddps	xmm14, xmm14, xmm0
      e1:      	vbroadcastss	xmm2, dword ptr [rip] # 0xea <dex_exp_vec2f4_independent+0xea>
		00000000000000e6:  IMAGE_REL_AMD64_REL32	__real@395e8083
      ea:      	vmulps	xmm15, xmm1, xmm2
      ee:      	vaddps	xmm14, xmm15, xmm14
      f3:      	vmulps	xmm15, xmm14, xmm14
      f8:      	vmulps	xmm2, xmm15, xmm15
      fd:      	vmulps	xmm3, xmm14, xmm6
     101:      	vbroadcastss	xmm5, dword ptr [rip] # 0x10a <dex_exp_vec2f4_independent+0x10a>
		0000000000000106:  IMAGE_REL_AMD64_REL32	__real@3ab60b61
     10a:      	vaddps	xmm3, xmm3, xmm5
     10e:      	vmulps	xmm2, xmm2, xmm3
     112:      	vbroadcastss	xmm3, dword ptr [rip] # 0x11b <dex_exp_vec2f4_independent+0x11b>
		0000000000000117:  IMAGE_REL_AMD64_REL32	__real@3e2aaaab
     11b:      	vmulps	xmm3, xmm14, xmm3
     11f:      	vbroadcastss	xmm5, dword ptr [rip] # 0x128 <dex_exp_vec2f4_independent+0x128>
		0000000000000124:  IMAGE_REL_AMD64_REL32	__real@3f000000
     128:      	vaddps	xmm3, xmm3, xmm5
     12c:      	vaddps	xmm2, xmm3, xmm2
     130:      	vbroadcastss	xmm3, dword ptr [rip] # 0x139 <dex_exp_vec2f4_independent+0x139>
		0000000000000135:  IMAGE_REL_AMD64_REL32	__real@3c088889
     139:      	vmulps	xmm3, xmm14, xmm3
     13d:      	vaddps	xmm3, xmm8, xmm3
     141:      	vmulps	xmm3, xmm15, xmm3
     145:      	vaddps	xmm2, xmm3, xmm2
     149:      	vmulps	xmm2, xmm15, xmm2
     14d:      	vaddps	xmm2, xmm14, xmm2
     151:      	vaddps	xmm1, xmm9, xmm1
     155:      	vpslld	xmm1, xmm1, 0x17
     15a:      	vaddps	xmm2, xmm10, xmm2
     15e:      	vmulps	xmm14, xmm2, xmm1
     162:      	vandps	xmm1, xmm11, xmm0
     166:      	vcmpnltps	xmm2, xmm1, xmm12
     16c:      	vpcmpgtd	xmm1, xmm1, xmm13
     171:      	vorps	xmm1, xmm2, xmm1
     175:      	vmovaps	xmm15, xmmword ptr [rcx + rax]
     17a:      	vtestps	xmm1, xmm1
     17f:      	je	0x1a5 <dex_exp_vec2f4_independent+0x1a5>
     181:      	vbroadcastss	xmm2, dword ptr [rip] # 0x18a <dex_exp_vec2f4_independent+0x18a>
		0000000000000186:  IMAGE_REL_AMD64_REL32	__real@7f800000
     18a:      	vblendvps	xmm2, xmm2, xmmword ptr [rip - 0x1], xmm0 # 0x193 <dex_exp_vec2f4_independent+0x193>
		000000000000018f:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000000000000000000
     194:      	vblendvps	xmm1, xmm14, xmm2, xmm1
     19a:      	vcmpunordps	xmm2, xmm0, xmm0
     19f:      	vblendvps	xmm14, xmm1, xmm0, xmm2
     1a5:      	vmovaps	xmm5, xmm4
     1a9:      	vmulps	xmm0, xmm15, xmm4
     1ad:      	vroundps	xmm0, xmm0, 0x8
     1b3:      	vbroadcastss	xmm1, dword ptr [rip] # 0x1bc <dex_exp_vec2f4_independent+0x1bc>
		00000000000001b8:  IMAGE_REL_AMD64_REL32	__real@bf318000
     1bc:      	vmulps	xmm1, xmm0, xmm1
     1c0:      	vaddps	xmm1, xmm15, xmm1
     1c4:      	vbroadcastss	xmm2, dword ptr [rip] # 0x1cd <dex_exp_vec2f4_independent+0x1cd>
		00000000000001c9:  IMAGE_REL_AMD64_REL32	__real@395e8083
     1cd:      	vmulps	xmm2, xmm0, xmm2
     1d1:      	vaddps	xmm1, xmm2, xmm1
     1d5:      	vmulps	xmm2, xmm1, xmm1
     1d9:      	vmulps	xmm3, xmm2, xmm2
     1dd:      	vmovaps	xmm7, xmm6
     1e1:      	vmulps	xmm4, xmm1, xmm6
     1e5:      	vbroadcastss	xmm6, dword ptr [rip] # 0x1ee <dex_exp_vec2f4_independent+0x1ee>
		00000000000001ea:  IMAGE_REL_AMD64_REL32	__real@3ab60b61
     1ee:      	vaddps	xmm4, xmm4, xmm6
     1f2:      	vmulps	xmm3, xmm3, xmm4
     1f6:      	vbroadcastss	xmm4, dword ptr [rip] # 0x1ff <dex_exp_vec2f4_independent+0x1ff>
		00000000000001fb:  IMAGE_REL_AMD64_REL32	__real@3e2aaaab
     1ff:      	vmulps	xmm4, xmm1, xmm4
     203:      	vbroadcastss	xmm6, dword ptr [rip] # 0x20c <dex_exp_vec2f4_independent+0x20c>
		0000000000000208:  IMAGE_REL_AMD64_REL32	__real@3f000000
     20c:      	vaddps	xmm4, xmm4, xmm6
     210:      	vaddps	xmm3, xmm4, xmm3
     214:      	vbroadcastss	xmm4, dword ptr [rip] # 0x21d <dex_exp_vec2f4_independent+0x21d>
		0000000000000219:  IMAGE_REL_AMD64_REL32	__real@3c088889
     21d:      	vmulps	xmm4, xmm1, xmm4
     221:      	vaddps	xmm4, xmm8, xmm4
     225:      	vmulps	xmm4, xmm2, xmm4
     229:      	vaddps	xmm3, xmm4, xmm3
     22d:      	vmulps	xmm2, xmm2, xmm3
     231:      	vaddps	xmm1, xmm1, xmm2
     235:      	vaddps	xmm0, xmm9, xmm0
     239:      	vpslld	xmm0, xmm0, 0x17
     23e:      	vaddps	xmm1, xmm10, xmm1
     242:      	vmulps	xmm0, xmm1, xmm0
     246:      	vandps	xmm1, xmm15, xmm11
     24b:      	vcmpnltps	xmm2, xmm1, xmm12
     251:      	vpcmpgtd	xmm1, xmm1, xmm13
     256:      	vorps	xmm1, xmm2, xmm1
     25a:      	vtestps	xmm1, xmm1
     25f:      	je	0xa0 <dex_exp_vec2f4_independent+0xa0>
     265:      	vbroadcastss	xmm2, dword ptr [rip] # 0x26e <dex_exp_vec2f4_independent+0x26e>
		000000000000026a:  IMAGE_REL_AMD64_REL32	__real@7f800000
     26e:      	vblendvps	xmm2, xmm2, xmmword ptr [rip - 0x1], xmm15 # 0x277 <dex_exp_vec2f4_independent+0x277>
		0000000000000273:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000000000000000000
     278:      	vblendvps	xmm0, xmm0, xmm2, xmm1
     27e:      	vcmpunordps	xmm1, xmm15, xmm15
     284:      	vblendvps	xmm0, xmm0, xmm15, xmm1
     28a:      	jmp	0xa0 <dex_exp_vec2f4_independent+0xa0>
     28f:      	vmovaps	xmm6, xmmword ptr [rsp]
     294:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     29a:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     2a0:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     2a6:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     2ac:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     2b2:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     2b8:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     2be:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     2c7:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     2d0:      	add	rsp, 0xa8
     2d7:      	ret
0000000000000000 <dex_exp_vec2f8_independent>:
       0:      	sub	rsp, 0xa8
       7:      	vmovaps	xmmword ptr [rsp + 0x90], xmm15
      10:      	vmovdqa	xmmword ptr [rsp + 0x80], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0x70], xmm13
      1f:      	vmovaps	xmmword ptr [rsp + 0x60], xmm12
      25:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
      2b:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      31:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      37:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      3d:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      43:      	vmovaps	xmmword ptr [rsp], xmm6
      48:      	test	r8, r8
      4b:      	je	0x2a9 <dex_exp_vec2f8_independent+0x2a9>
      51:      	mov	eax, 0x20
      56:      	vbroadcastss	ymm5, dword ptr [rip] # 0x5f <dex_exp_vec2f8_independent+0x5f>
		000000000000005b:  IMAGE_REL_AMD64_REL32	__real@3fb8aa3b
      5f:      	vbroadcastss	ymm7, dword ptr [rip] # 0x68 <dex_exp_vec2f8_independent+0x68>
		0000000000000064:  IMAGE_REL_AMD64_REL32	__real@39500d01
      68:      	vbroadcastss	ymm9, dword ptr [rip] # 0x71 <dex_exp_vec2f8_independent+0x71>
		000000000000006d:  IMAGE_REL_AMD64_REL32	__real@4b00007f
      71:      	vbroadcastss	ymm10, dword ptr [rip] # 0x7a <dex_exp_vec2f8_independent+0x7a>
		0000000000000076:  IMAGE_REL_AMD64_REL32	__real@3f800000
      7a:      	vbroadcastss	ymm11, dword ptr [rip] # 0x83 <dex_exp_vec2f8_independent+0x83>
		000000000000007f:  IMAGE_REL_AMD64_REL32	__real@7fffffff
      83:      	vbroadcastss	ymm12, dword ptr [rip] # 0x8c <dex_exp_vec2f8_independent+0x8c>
		0000000000000088:  IMAGE_REL_AMD64_REL32	__real@42ae999a
      8c:      	vbroadcastss	ymm13, dword ptr [rip] # 0x95 <dex_exp_vec2f8_independent+0x95>
		0000000000000091:  IMAGE_REL_AMD64_REL32	__real@7f800000
      95:      	vpcmpeqd	ymm14, ymm14, ymm14
      9a:      	jmp	0xc0 <dex_exp_vec2f8_independent+0xc0>
      9c:      	nop	dword ptr [rax]
      a0:      	vmovaps	ymmword ptr [rdx + rax - 0x20], ymm15
      a6:      	vmovaps	ymmword ptr [rdx + rax], ymm1
      ab:      	add	rax, 0x40
      af:      	dec	r8
      b2:      	vmovaps	ymm5, ymm6
      b6:      	vmovaps	ymm7, ymm8
      ba:      	je	0x2a9 <dex_exp_vec2f8_independent+0x2a9>
      c0:      	vmovaps	ymm1, ymmword ptr [rcx + rax - 0x20]
      c6:      	vmulps	ymm0, ymm1, ymm5
      ca:      	vroundps	ymm0, ymm0, 0x8
      d0:      	vbroadcastss	ymm2, dword ptr [rip] # 0xd9 <dex_exp_vec2f8_independent+0xd9>
		00000000000000d5:  IMAGE_REL_AMD64_REL32	__real@bf318000
      d9:      	vmulps	ymm2, ymm0, ymm2
      dd:      	vaddps	ymm2, ymm1, ymm2
      e1:      	vbroadcastss	ymm3, dword ptr [rip] # 0xea <dex_exp_vec2f8_independent+0xea>
		00000000000000e6:  IMAGE_REL_AMD64_REL32	__real@395e8083
      ea:      	vmulps	ymm15, ymm0, ymm3
      ee:      	vaddps	ymm2, ymm15, ymm2
      f2:      	vmulps	ymm15, ymm2, ymm2
      f6:      	vmulps	ymm3, ymm15, ymm15
      fb:      	vmulps	ymm4, ymm2, ymm7
      ff:      	vbroadcastss	ymm6, dword ptr [rip] # 0x108 <dex_exp_vec2f8_independent+0x108>
		0000000000000104:  IMAGE_REL_AMD64_REL32	__real@3ab60b61
     108:      	vaddps	ymm4, ymm4, ymm6
     10c:      	vmulps	ymm3, ymm3, ymm4
     110:      	vbroadcastss	ymm4, dword ptr [rip] # 0x119 <dex_exp_vec2f8_independent+0x119>
		0000000000000115:  IMAGE_REL_AMD64_REL32	__real@3e2aaaab
     119:      	vmulps	ymm4, ymm2, ymm4
     11d:      	vbroadcastss	ymm6, dword ptr [rip] # 0x126 <dex_exp_vec2f8_independent+0x126>
		0000000000000122:  IMAGE_REL_AMD64_REL32	__real@3f000000
     126:      	vaddps	ymm4, ymm4, ymm6
     12a:      	vaddps	ymm3, ymm4, ymm3
     12e:      	vbroadcastss	ymm4, dword ptr [rip] # 0x137 <dex_exp_vec2f8_independent+0x137>
		0000000000000133:  IMAGE_REL_AMD64_REL32	__real@3c088889
     137:      	vmulps	ymm4, ymm2, ymm4
     13b:      	vbroadcastss	ymm6, dword ptr [rip] # 0x144 <dex_exp_vec2f8_independent+0x144>
		0000000000000140:  IMAGE_REL_AMD64_REL32	__real@3d2aaaab
     144:      	vaddps	ymm4, ymm4, ymm6
     148:      	vmulps	ymm4, ymm15, ymm4
     14c:      	vaddps	ymm3, ymm4, ymm3
     150:      	vmulps	ymm3, ymm15, ymm3
     154:      	vaddps	ymm2, ymm2, ymm3
     158:      	vaddps	ymm0, ymm9, ymm0
     15c:      	vpslld	ymm0, ymm0, 0x17
     161:      	vaddps	ymm2, ymm10, ymm2
     165:      	vmulps	ymm15, ymm2, ymm0
     169:      	vandps	ymm0, ymm11, ymm1
     16d:      	vcmpltps	ymm2, ymm0, ymm12
     173:      	vcmpneq_oqps	ymm0, ymm13, ymm0
     178:      	vandps	ymm2, ymm2, ymm0
     17c:      	vmovaps	ymm0, ymmword ptr [rcx + rax]
     181:      	vtestps	ymm2, ymm14
     186:      	jb	0x1b2 <dex_exp_vec2f8_independent+0x1b2>
     188:      	vextractf128	xmm3, ymm2, 0x1
     18e:      	vblendvps	ymm4, ymm13, ymmword ptr [rip - 0x1], ymm1 # 0x197 <dex_exp_vec2f8_independent+0x197>
		0000000000000193:  IMAGE_REL_AMD64_REL32	__ymm@0000000000000000000000000000000000000000000000000000000000000000
     198:      	vpackssdw	xmm2, xmm2, xmm3
     19c:      	vpmovsxwd	ymm2, xmm2
     1a1:      	vblendvps	ymm2, ymm4, ymm15, ymm2
     1a7:      	vcmpunordps	ymm3, ymm1, ymm1
     1ac:      	vblendvps	ymm15, ymm2, ymm1, ymm3
     1b2:      	vmovaps	ymm6, ymm5
     1b6:      	vmulps	ymm1, ymm0, ymm5
     1ba:      	vroundps	ymm1, ymm1, 0x8
     1c0:      	vbroadcastss	ymm2, dword ptr [rip] # 0x1c9 <dex_exp_vec2f8_independent+0x1c9>
		00000000000001c5:  IMAGE_REL_AMD64_REL32	__real@bf318000
     1c9:      	vmulps	ymm2, ymm1, ymm2
     1cd:      	vaddps	ymm2, ymm0, ymm2
     1d1:      	vbroadcastss	ymm3, dword ptr [rip] # 0x1da <dex_exp_vec2f8_independent+0x1da>
		00000000000001d6:  IMAGE_REL_AMD64_REL32	__real@395e8083
     1da:      	vmulps	ymm3, ymm1, ymm3
     1de:      	vaddps	ymm2, ymm3, ymm2
     1e2:      	vmulps	ymm3, ymm2, ymm2
     1e6:      	vmulps	ymm4, ymm3, ymm3
     1ea:      	vmovaps	ymm8, ymm7
     1ee:      	vmulps	ymm5, ymm2, ymm7
     1f2:      	vbroadcastss	ymm7, dword ptr [rip] # 0x1fb <dex_exp_vec2f8_independent+0x1fb>
		00000000000001f7:  IMAGE_REL_AMD64_REL32	__real@3ab60b61
     1fb:      	vaddps	ymm5, ymm5, ymm7
     1ff:      	vmulps	ymm4, ymm4, ymm5
     203:      	vbroadcastss	ymm5, dword ptr [rip] # 0x20c <dex_exp_vec2f8_independent+0x20c>
		0000000000000208:  IMAGE_REL_AMD64_REL32	__real@3e2aaaab
     20c:      	vmulps	ymm5, ymm2, ymm5
     210:      	vbroadcastss	ymm7, dword ptr [rip] # 0x219 <dex_exp_vec2f8_independent+0x219>
		0000000000000215:  IMAGE_REL_AMD64_REL32	__real@3f000000
     219:      	vaddps	ymm5, ymm5, ymm7
     21d:      	vaddps	ymm4, ymm5, ymm4
     221:      	vbroadcastss	ymm5, dword ptr [rip] # 0x22a <dex_exp_vec2f8_independent+0x22a>
		0000000000000226:  IMAGE_REL_AMD64_REL32	__real@3c088889
     22a:      	vmulps	ymm5, ymm2, ymm5
     22e:      	vbroadcastss	ymm7, dword ptr [rip] # 0x237 <dex_exp_vec2f8_independent+0x237>
		0000000000000233:  IMAGE_REL_AMD64_REL32	__real@3d2aaaab
     237:      	vaddps	ymm5, ymm5, ymm7
     23b:      	vmulps	ymm5, ymm3, ymm5
     23f:      	vaddps	ymm4, ymm5, ymm4
     243:      	vmulps	ymm3, ymm3, ymm4
     247:      	vaddps	ymm2, ymm2, ymm3
     24b:      	vaddps	ymm1, ymm9, ymm1
     24f:      	vpslld	ymm1, ymm1, 0x17
     254:      	vaddps	ymm2, ymm10, ymm2
     258:      	vmulps	ymm1, ymm2, ymm1
     25c:      	vandps	ymm2, ymm11, ymm0
     260:      	vcmpltps	ymm3, ymm2, ymm12
     266:      	vcmpneq_oqps	ymm2, ymm13, ymm2
     26b:      	vandps	ymm2, ymm3, ymm2
     26f:      	vtestps	ymm2, ymm14
     274:      	jb	0xa0 <dex_exp_vec2f8_independent+0xa0>
     27a:      	vextractf128	xmm3, ymm2, 0x1
     280:      	vblendvps	ymm4, ymm13, ymmword ptr [rip - 0x1], ymm0 # 0x289 <dex_exp_vec2f8_independent+0x289>
		0000000000000285:  IMAGE_REL_AMD64_REL32	__ymm@0000000000000000000000000000000000000000000000000000000000000000
     28a:      	vpackssdw	xmm2, xmm2, xmm3
     28e:      	vpmovsxwd	ymm2, xmm2
     293:      	vblendvps	ymm1, ymm4, ymm1, ymm2
     299:      	vcmpunordps	ymm2, ymm0, ymm0
     29e:      	vblendvps	ymm1, ymm1, ymm0, ymm2
     2a4:      	jmp	0xa0 <dex_exp_vec2f8_independent+0xa0>
     2a9:      	vmovaps	xmm6, xmmword ptr [rsp]
     2ae:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     2b4:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     2ba:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     2c0:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     2c6:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     2cc:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     2d2:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     2d8:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     2e1:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     2ea:      	add	rsp, 0xa8
     2f1:      	vzeroupper
     2f4:      	ret
0000000000000000 <dex_exp_vec2f_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x50
       b:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      11:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      17:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      1d:      	mov	rsi, rdx
      20:      	test	r8, r8
      23:      	je	0x79 <dex_exp_vec2f_dependent+0x79>
      25:      	mov	rdi, r8
      28:      	mov	rbx, rcx
      2b:      	vmovss	xmm6, dword ptr [rip]   # 0x33 <dex_exp_vec2f_dependent+0x33>
		000000000000002f:  IMAGE_REL_AMD64_REL32	__real@3e800000
      33:      	xor	r14d, r14d
      36:      	vmovss	xmm8, dword ptr [rip]   # 0x3e <dex_exp_vec2f_dependent+0x3e>
		000000000000003a:  IMAGE_REL_AMD64_REL32	__real@3c800000
      3e:      	mov	r15, qword ptr [rip]    # 0x45 <dex_exp_vec2f_dependent+0x45>
		0000000000000041:  IMAGE_REL_AMD64_REL32	__imp_expf
      45:      	nop	word ptr cs:[rax + rax]
      50:      	vmovss	xmm7, dword ptr [rbx + 8*r14 + 0x4]
      57:      	vmulss	xmm0, xmm8, xmm6
      5b:      	vaddss	xmm0, xmm0, dword ptr [rbx + 8*r14]
      61:      	call	r15
      64:      	vmovaps	xmm6, xmm0
      68:      	vmovaps	xmm0, xmm7
      6c:      	call	r15
      6f:      	inc	r14
      72:      	cmp	rdi, r14
      75:      	jne	0x50 <dex_exp_vec2f_dependent+0x50>
      77:      	jmp	0x81 <dex_exp_vec2f_dependent+0x81>
      79:      	vxorps	xmm6, xmm6, xmm6
      7d:      	vxorps	xmm0, xmm0, xmm0
      81:      	vmovss	dword ptr [rsi], xmm6
      85:      	vmovss	dword ptr [rsi + 0x4], xmm0
      8a:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      90:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      96:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
      9c:      	add	rsp, 0x50
      a0:      	pop	rbx
      a1:      	pop	rdi
      a2:      	pop	rsi
      a3:      	pop	r14
      a5:      	pop	r15
      a7:      	ret
0000000000000000 <dex_exp_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x40
       b:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      11:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      17:      	test	r8, r8
      1a:      	je	0x60 <dex_exp_vec2f_independent+0x60>
      1c:      	mov	rsi, r8
      1f:      	mov	rdi, rdx
      22:      	mov	rbx, rcx
      25:      	xor	r14d, r14d
      28:      	mov	r15, qword ptr [rip]    # 0x2f <dex_exp_vec2f_independent+0x2f>
		000000000000002b:  IMAGE_REL_AMD64_REL32	__imp_expf
      2f:      	nop
      30:      	vmovss	xmm0, dword ptr [rbx + 8*r14]
      36:      	vmovss	xmm6, dword ptr [rbx + 8*r14 + 0x4]
      3d:      	call	r15
      40:      	vmovaps	xmm7, xmm0
      44:      	vmovaps	xmm0, xmm6
      48:      	call	r15
      4b:      	vmovss	dword ptr [rdi + 8*r14], xmm7
      51:      	vmovss	dword ptr [rdi + 8*r14 + 0x4], xmm0
      58:      	inc	r14
      5b:      	cmp	rsi, r14
      5e:      	jne	0x30 <dex_exp_vec2f_independent+0x30>
      60:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      66:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      6c:      	add	rsp, 0x40
      70:      	pop	rbx
      71:      	pop	rdi
      72:      	pop	rsi
      73:      	pop	r14
      75:      	pop	r15
      77:      	ret
0000000000000000 <dex_floor_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x9b <dex_floor_vec2d2_independent+0x9b>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_floor_vec2d2_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x77 <dex_floor_vec2d2_independent+0x77>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x30
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	vroundpd	xmm0, xmmword ptr [rcx + r10 - 0x30], 0x9
      38:      	vroundpd	xmm1, xmmword ptr [rcx + r10 - 0x20], 0x9
      40:      	vmovapd	xmmword ptr [rdx + r10 - 0x30], xmm0
      47:      	vmovapd	xmmword ptr [rdx + r10 - 0x20], xmm1
      4e:      	vroundpd	xmm0, xmmword ptr [rcx + r10 - 0x10], 0x9
      56:      	vroundpd	xmm1, xmmword ptr [rcx + r10], 0x9
      5d:      	vmovapd	xmmword ptr [rdx + r10 - 0x10], xmm0
      64:      	vmovapd	xmmword ptr [rdx + r10], xmm1
      6a:      	add	rax, 0x2
      6e:      	add	r10, 0x40
      72:      	cmp	r9, rax
      75:      	jne	0x30 <dex_floor_vec2d2_independent+0x30>
      77:      	test	r8b, 0x1
      7b:      	je	0x9b <dex_floor_vec2d2_independent+0x9b>
      7d:      	shl	rax, 0x5
      81:      	vroundpd	xmm0, xmmword ptr [rcx + rax], 0x9
      88:      	vroundpd	xmm1, xmmword ptr [rcx + rax + 0x10], 0x9
      90:      	vmovapd	xmmword ptr [rdx + rax], xmm0
      95:      	vmovapd	xmmword ptr [rdx + rax + 0x10], xmm1
      9b:      	ret
0000000000000000 <dex_floor_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x9b <dex_floor_vec2d4_independent+0x9b>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_floor_vec2d4_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x77 <dex_floor_vec2d4_independent+0x77>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x60
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	vroundpd	ymm0, ymmword ptr [rcx + r10 - 0x60], 0x9
      38:      	vroundpd	ymm1, ymmword ptr [rcx + r10 - 0x40], 0x9
      40:      	vmovapd	ymmword ptr [rdx + r10 - 0x60], ymm0
      47:      	vmovapd	ymmword ptr [rdx + r10 - 0x40], ymm1
      4e:      	vroundpd	ymm0, ymmword ptr [rcx + r10 - 0x20], 0x9
      56:      	vroundpd	ymm1, ymmword ptr [rcx + r10], 0x9
      5d:      	vmovapd	ymmword ptr [rdx + r10 - 0x20], ymm0
      64:      	vmovapd	ymmword ptr [rdx + r10], ymm1
      6a:      	add	rax, 0x2
      6e:      	sub	r10, -0x80
      72:      	cmp	r9, rax
      75:      	jne	0x30 <dex_floor_vec2d4_independent+0x30>
      77:      	test	r8b, 0x1
      7b:      	je	0x9b <dex_floor_vec2d4_independent+0x9b>
      7d:      	shl	rax, 0x6
      81:      	vroundpd	ymm0, ymmword ptr [rcx + rax], 0x9
      88:      	vroundpd	ymm1, ymmword ptr [rcx + rax + 0x20], 0x9
      90:      	vmovapd	ymmword ptr [rdx + rax], ymm0
      95:      	vmovapd	ymmword ptr [rdx + rax + 0x20], ymm1
      9b:      	vzeroupper
      9e:      	ret
0000000000000000 <dex_floor_vec2d8_independent>:
       0:      	test	r8, r8
       3:      	je	0x4f <dex_floor_vec2d8_independent+0x4f>
       5:      	mov	eax, 0x60
       a:      	nop	word ptr [rax + rax]
      10:      	vroundpd	ymm0, ymmword ptr [rcx + rax - 0x40], 0x9
      18:      	vroundpd	ymm1, ymmword ptr [rcx + rax - 0x60], 0x9
      20:      	vroundpd	ymm2, ymmword ptr [rcx + rax], 0x9
      27:      	vroundpd	ymm3, ymmword ptr [rcx + rax - 0x20], 0x9
      2f:      	vmovapd	ymmword ptr [rdx + rax - 0x60], ymm1
      35:      	vmovapd	ymmword ptr [rdx + rax - 0x40], ymm0
      3b:      	vmovapd	ymmword ptr [rdx + rax - 0x20], ymm3
      41:      	vmovapd	ymmword ptr [rdx + rax], ymm2
      46:      	sub	rax, -0x80
      4a:      	dec	r8
      4d:      	jne	0x10 <dex_floor_vec2d8_independent+0x10>
      4f:      	vzeroupper
      52:      	ret
0000000000000000 <dex_floor_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x1e <dex_floor_vec2d_dependent+0x1e>
       5:      	mov	eax, r8d
       8:      	and	eax, 0x3
       b:      	cmp	r8, 0x4
       f:      	jae	0x30 <dex_floor_vec2d_dependent+0x30>
      11:      	vmovsd	xmm0, qword ptr [rip]   # 0x19 <dex_floor_vec2d_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      19:      	xor	r9d, r9d
      1c:      	jmp	0x9c <dex_floor_vec2d_dependent+0x9c>
      1e:      	vxorps	xmm1, xmm1, xmm1
      22:      	vxorps	xmm0, xmm0, xmm0
      26:      	vmovsd	qword ptr [rdx], xmm0
      2a:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      2f:      	ret
      30:      	mov	r10, r8
      33:      	and	r10, -0x4
      37:      	lea	r11, [rcx + 0x30]
      3b:      	vmovsd	xmm0, qword ptr [rip]   # 0x43 <dex_floor_vec2d_dependent+0x43>
		000000000000003f:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      43:      	xor	r9d, r9d
      46:      	vmovsd	xmm1, qword ptr [rip]   # 0x4e <dex_floor_vec2d_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      4e:      	nop
      50:      	vmulsd	xmm0, xmm0, xmm1
      54:      	vaddsd	xmm0, xmm0, qword ptr [r11 - 0x30]
      5a:      	vroundsd	xmm0, xmm0, xmm0, 0x9
      60:      	vmulsd	xmm0, xmm0, xmm1
      64:      	vaddsd	xmm0, xmm0, qword ptr [r11 - 0x20]
      6a:      	vroundsd	xmm0, xmm0, xmm0, 0x9
      70:      	vmulsd	xmm0, xmm0, xmm1
      74:      	vaddsd	xmm0, xmm0, qword ptr [r11 - 0x10]
      7a:      	vroundsd	xmm0, xmm0, xmm0, 0x9
      80:      	vmulsd	xmm0, xmm0, xmm1
      84:      	vaddsd	xmm0, xmm0, qword ptr [r11]
      89:      	vroundsd	xmm0, xmm0, xmm0, 0x9
      8f:      	add	r9, 0x4
      93:      	add	r11, 0x40
      97:      	cmp	r10, r9
      9a:      	jne	0x50 <dex_floor_vec2d_dependent+0x50>
      9c:      	shl	r8, 0x4
      a0:      	test	rax, rax
      a3:      	je	0xd9 <dex_floor_vec2d_dependent+0xd9>
      a5:      	shl	r9, 0x4
      a9:      	add	r9, rcx
      ac:      	shl	eax, 0x4
      af:      	xor	r10d, r10d
      b2:      	vmovsd	xmm1, qword ptr [rip]   # 0xba <dex_floor_vec2d_dependent+0xba>
		00000000000000b6:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      ba:      	nop	word ptr [rax + rax]
      c0:      	vmulsd	xmm0, xmm0, xmm1
      c4:      	vaddsd	xmm0, xmm0, qword ptr [r9 + r10]
      ca:      	vroundsd	xmm0, xmm0, xmm0, 0x9
      d0:      	add	r10, 0x10
      d4:      	cmp	rax, r10
      d7:      	jne	0xc0 <dex_floor_vec2d_dependent+0xc0>
      d9:      	vmovsd	xmm1, qword ptr [rcx + r8 - 0x8]
      e0:      	vroundsd	xmm1, xmm1, xmm1, 0x9
      e6:      	vmovsd	qword ptr [rdx], xmm0
      ea:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      ef:      	ret
0000000000000000 <dex_floor_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0xfd <dex_floor_vec2d_independent+0xfd>
       9:      	cmp	r8, 0x8
       d:      	jb	0x2f <dex_floor_vec2d_independent+0x2f>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x4
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0x96 <dex_floor_vec2d_independent+0x96>
      2f:      	xor	eax, eax
      31:      	mov	r9, rax
      34:      	or	r9, 0x1
      38:      	test	r8b, 0x1
      3c:      	je	0x51 <dex_floor_vec2d_independent+0x51>
      3e:      	shl	rax, 0x4
      42:      	vroundpd	xmm0, xmmword ptr [rcx + rax], 0x9
      49:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      4e:      	mov	rax, r9
      51:      	cmp	r8, r9
      54:      	je	0xfd <dex_floor_vec2d_independent+0xfd>
      5a:      	sub	r8, rax
      5d:      	shl	rax, 0x4
      61:      	add	rax, 0x10
      65:      	nop	word ptr cs:[rax + rax]
      70:      	vroundpd	xmm0, xmmword ptr [rcx + rax - 0x10], 0x9
      78:      	vmovupd	xmmword ptr [rdx + rax - 0x10], xmm0
      7e:      	vroundpd	xmm0, xmmword ptr [rcx + rax], 0x9
      85:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      8a:      	add	rax, 0x20
      8e:      	add	r8, -0x2
      92:      	jne	0x70 <dex_floor_vec2d_independent+0x70>
      94:      	jmp	0xfd <dex_floor_vec2d_independent+0xfd>
      96:      	mov	rax, r8
      99:      	and	rax, -0x8
      9d:      	mov	r9d, 0x40
      a3:      	mov	r10, rax
      a6:      	nop	word ptr cs:[rax + rax]
      b0:      	vroundpd	ymm0, ymmword ptr [rcx + r9 - 0x20], 0x9
      b8:      	vroundpd	ymm1, ymmword ptr [rcx + r9 - 0x40], 0x9
      c0:      	vroundpd	ymm2, ymmword ptr [rcx + r9 + 0x20], 0x9
      c8:      	vroundpd	ymm3, ymmword ptr [rcx + r9], 0x9
      cf:      	vmovupd	ymmword ptr [rdx + r9 - 0x40], ymm1
      d6:      	vmovupd	ymmword ptr [rdx + r9 - 0x20], ymm0
      dd:      	vmovupd	ymmword ptr [rdx + r9], ymm3
      e3:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm2
      ea:      	sub	r9, -0x80
      ee:      	add	r10, -0x8
      f2:      	jne	0xb0 <dex_floor_vec2d_independent+0xb0>
      f4:      	cmp	r8, rax
      f7:      	jne	0x31 <dex_floor_vec2d_independent+0x31>
      fd:      	vzeroupper
     100:      	ret
0000000000000000 <dex_floor_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x9b <dex_floor_vec2f4_independent+0x9b>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_floor_vec2f4_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x77 <dex_floor_vec2f4_independent+0x77>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x30
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	vroundps	xmm0, xmmword ptr [rcx + r10 - 0x30], 0x9
      38:      	vroundps	xmm1, xmmword ptr [rcx + r10 - 0x20], 0x9
      40:      	vmovaps	xmmword ptr [rdx + r10 - 0x30], xmm0
      47:      	vmovaps	xmmword ptr [rdx + r10 - 0x20], xmm1
      4e:      	vroundps	xmm0, xmmword ptr [rcx + r10 - 0x10], 0x9
      56:      	vroundps	xmm1, xmmword ptr [rcx + r10], 0x9
      5d:      	vmovaps	xmmword ptr [rdx + r10 - 0x10], xmm0
      64:      	vmovaps	xmmword ptr [rdx + r10], xmm1
      6a:      	add	rax, 0x2
      6e:      	add	r10, 0x40
      72:      	cmp	r9, rax
      75:      	jne	0x30 <dex_floor_vec2f4_independent+0x30>
      77:      	test	r8b, 0x1
      7b:      	je	0x9b <dex_floor_vec2f4_independent+0x9b>
      7d:      	shl	rax, 0x5
      81:      	vroundps	xmm0, xmmword ptr [rcx + rax], 0x9
      88:      	vroundps	xmm1, xmmword ptr [rcx + rax + 0x10], 0x9
      90:      	vmovaps	xmmword ptr [rdx + rax], xmm0
      95:      	vmovaps	xmmword ptr [rdx + rax + 0x10], xmm1
      9b:      	ret
0000000000000000 <dex_floor_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x9b <dex_floor_vec2f8_independent+0x9b>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_floor_vec2f8_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x77 <dex_floor_vec2f8_independent+0x77>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x60
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	vroundps	ymm0, ymmword ptr [rcx + r10 - 0x60], 0x9
      38:      	vroundps	ymm1, ymmword ptr [rcx + r10 - 0x40], 0x9
      40:      	vmovaps	ymmword ptr [rdx + r10 - 0x60], ymm0
      47:      	vmovaps	ymmword ptr [rdx + r10 - 0x40], ymm1
      4e:      	vroundps	ymm0, ymmword ptr [rcx + r10 - 0x20], 0x9
      56:      	vroundps	ymm1, ymmword ptr [rcx + r10], 0x9
      5d:      	vmovaps	ymmword ptr [rdx + r10 - 0x20], ymm0
      64:      	vmovaps	ymmword ptr [rdx + r10], ymm1
      6a:      	add	rax, 0x2
      6e:      	sub	r10, -0x80
      72:      	cmp	r9, rax
      75:      	jne	0x30 <dex_floor_vec2f8_independent+0x30>
      77:      	test	r8b, 0x1
      7b:      	je	0x9b <dex_floor_vec2f8_independent+0x9b>
      7d:      	shl	rax, 0x6
      81:      	vroundps	ymm0, ymmword ptr [rcx + rax], 0x9
      88:      	vroundps	ymm1, ymmword ptr [rcx + rax + 0x20], 0x9
      90:      	vmovaps	ymmword ptr [rdx + rax], ymm0
      95:      	vmovaps	ymmword ptr [rdx + rax + 0x20], ymm1
      9b:      	vzeroupper
      9e:      	ret
0000000000000000 <dex_floor_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x1e <dex_floor_vec2f_dependent+0x1e>
       5:      	mov	eax, r8d
       8:      	and	eax, 0x3
       b:      	cmp	r8, 0x4
       f:      	jae	0x30 <dex_floor_vec2f_dependent+0x30>
      11:      	vmovss	xmm0, dword ptr [rip]   # 0x19 <dex_floor_vec2f_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e800000
      19:      	xor	r9d, r9d
      1c:      	jmp	0x9c <dex_floor_vec2f_dependent+0x9c>
      1e:      	vxorps	xmm0, xmm0, xmm0
      22:      	vxorps	xmm1, xmm1, xmm1
      26:      	vmovss	dword ptr [rdx], xmm0
      2a:      	vmovss	dword ptr [rdx + 0x4], xmm1
      2f:      	ret
      30:      	mov	r10, r8
      33:      	and	r10, -0x4
      37:      	vmovss	xmm0, dword ptr [rip]   # 0x3f <dex_floor_vec2f_dependent+0x3f>
		000000000000003b:  IMAGE_REL_AMD64_REL32	__real@3e800000
      3f:      	xor	r9d, r9d
      42:      	vmovss	xmm1, dword ptr [rip]   # 0x4a <dex_floor_vec2f_dependent+0x4a>
		0000000000000046:  IMAGE_REL_AMD64_REL32	__real@3c800000
      4a:      	nop	word ptr [rax + rax]
      50:      	vmulss	xmm0, xmm0, xmm1
      54:      	vaddss	xmm0, xmm0, dword ptr [rcx + 8*r9]
      5a:      	vroundss	xmm0, xmm0, xmm0, 0x9
      60:      	vmulss	xmm0, xmm0, xmm1
      64:      	vaddss	xmm0, xmm0, dword ptr [rcx + 8*r9 + 0x8]
      6b:      	vroundss	xmm0, xmm0, xmm0, 0x9
      71:      	vmulss	xmm0, xmm0, xmm1
      75:      	vaddss	xmm0, xmm0, dword ptr [rcx + 8*r9 + 0x10]
      7c:      	vroundss	xmm0, xmm0, xmm0, 0x9
      82:      	vmulss	xmm0, xmm0, xmm1
      86:      	vaddss	xmm0, xmm0, dword ptr [rcx + 8*r9 + 0x18]
      8d:      	vroundss	xmm0, xmm0, xmm0, 0x9
      93:      	add	r9, 0x4
      97:      	cmp	r10, r9
      9a:      	jne	0x50 <dex_floor_vec2f_dependent+0x50>
      9c:      	test	rax, rax
      9f:      	je	0xc8 <dex_floor_vec2f_dependent+0xc8>
      a1:      	lea	r9, [rcx + 8*r9]
      a5:      	xor	r10d, r10d
      a8:      	vmovss	xmm1, dword ptr [rip]   # 0xb0 <dex_floor_vec2f_dependent+0xb0>
		00000000000000ac:  IMAGE_REL_AMD64_REL32	__real@3c800000
      b0:      	vmulss	xmm0, xmm0, xmm1
      b4:      	vaddss	xmm0, xmm0, dword ptr [r9 + 8*r10]
      ba:      	vroundss	xmm0, xmm0, xmm0, 0x9
      c0:      	inc	r10
      c3:      	cmp	rax, r10
      c6:      	jne	0xb0 <dex_floor_vec2f_dependent+0xb0>
      c8:      	vmovss	xmm1, dword ptr [rcx + 8*r8 - 0x4]
      cf:      	vroundss	xmm1, xmm1, xmm1, 0x9
      d5:      	vmovss	dword ptr [rdx], xmm0
      d9:      	vmovss	dword ptr [rdx + 0x4], xmm1
      de:      	ret
0000000000000000 <dex_floor_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0xc7 <dex_floor_vec2f_independent+0xc7>
       9:      	cmp	r8, 0x4
       d:      	jb	0x2d <dex_floor_vec2f_independent+0x2d>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	lea	r9, [rcx + 8*r8]
      17:      	cmp	rdx, r9
      1a:      	setb	r9b
      1e:      	cmp	rcx, rax
      21:      	setb	al
      24:      	test	r9b, al
      27:      	je	0xcb <dex_floor_vec2f_independent+0xcb>
      2d:      	xor	eax, eax
      2f:      	mov	r10, r8
      32:      	mov	r9, rax
      35:      	and	r10, 0x3
      39:      	je	0x5a <dex_floor_vec2f_independent+0x5a>
      3b:      	mov	r9, rax
      3e:      	nop
      40:      	vmovsd	xmm0, qword ptr [rcx + 8*r9]
      46:      	vroundps	xmm0, xmm0, 0x9
      4c:      	vmovlps	qword ptr [rdx + 8*r9], xmm0
      52:      	inc	r9
      55:      	dec	r10
      58:      	jne	0x40 <dex_floor_vec2f_independent+0x40>
      5a:      	sub	rax, r8
      5d:      	cmp	rax, -0x4
      61:      	ja	0xc7 <dex_floor_vec2f_independent+0xc7>
      63:      	nop	word ptr cs:[rax + rax]
      70:      	vmovsd	xmm0, qword ptr [rcx + 8*r9]
      76:      	vroundps	xmm0, xmm0, 0x9
      7c:      	vmovlps	qword ptr [rdx + 8*r9], xmm0
      82:      	vmovsd	xmm0, qword ptr [rcx + 8*r9 + 0x8]
      89:      	vroundps	xmm0, xmm0, 0x9
      8f:      	vmovlps	qword ptr [rdx + 8*r9 + 0x8], xmm0
      96:      	vmovsd	xmm0, qword ptr [rcx + 8*r9 + 0x10]
      9d:      	vroundps	xmm0, xmm0, 0x9
      a3:      	vmovlps	qword ptr [rdx + 8*r9 + 0x10], xmm0
      aa:      	vmovsd	xmm0, qword ptr [rcx + 8*r9 + 0x18]
      b1:      	vroundps	xmm0, xmm0, 0x9
      b7:      	vmovlps	qword ptr [rdx + 8*r9 + 0x18], xmm0
      be:      	add	r9, 0x4
      c2:      	cmp	r8, r9
      c5:      	jne	0x70 <dex_floor_vec2f_independent+0x70>
      c7:      	vzeroupper
      ca:      	ret
      cb:      	cmp	r8, 0x10
      cf:      	jae	0xd5 <dex_floor_vec2f_independent+0xd5>
      d1:      	xor	eax, eax
      d3:      	jmp	0x132 <dex_floor_vec2f_independent+0x132>
      d5:      	mov	rax, r8
      d8:      	and	rax, -0x10
      dc:      	xor	r9d, r9d
      df:      	nop
      e0:      	vroundps	ymm0, ymmword ptr [rcx + 8*r9 + 0x20], 0x9
      e8:      	vroundps	ymm1, ymmword ptr [rcx + 8*r9], 0x9
      ef:      	vroundps	ymm2, ymmword ptr [rcx + 8*r9 + 0x60], 0x9
      f7:      	vroundps	ymm3, ymmword ptr [rcx + 8*r9 + 0x40], 0x9
      ff:      	vmovups	ymmword ptr [rdx + 8*r9], ymm1
     105:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x20], ymm0
     10c:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x40], ymm3
     113:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x60], ymm2
     11a:      	add	r9, 0x10
     11e:      	cmp	rax, r9
     121:      	jne	0xe0 <dex_floor_vec2f_independent+0xe0>
     123:      	cmp	r8, rax
     126:      	je	0xc7 <dex_floor_vec2f_independent+0xc7>
     128:      	test	r8b, 0xc
     12c:      	je	0x2f <dex_floor_vec2f_independent+0x2f>
     132:      	mov	r9, rax
     135:      	mov	rax, r8
     138:      	and	rax, -0x4
     13c:      	nop	dword ptr [rax]
     140:      	vroundps	ymm0, ymmword ptr [rcx + 8*r9], 0x9
     147:      	vmovups	ymmword ptr [rdx + 8*r9], ymm0
     14d:      	add	r9, 0x4
     151:      	cmp	rax, r9
     154:      	jne	0x140 <dex_floor_vec2f_independent+0x140>
     156:      	cmp	r8, rax
     159:      	je	0xc7 <dex_floor_vec2f_independent+0xc7>
     15f:      	jmp	0x2f <dex_floor_vec2f_independent+0x2f>
0000000000000000 <dex_mod_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x5f <dex_mod_vec2d2_independent+0x5f>
       5:      	mov	eax, 0x10
       a:      	nop	word ptr [rax + rax]
      10:      	vmovapd	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      16:      	vmovapd	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      1c:      	vmovapd	xmm2, xmmword ptr [rcx + 2*rax]
      21:      	vmovapd	xmm3, xmmword ptr [rcx + 2*rax + 0x10]
      27:      	vdivpd	xmm4, xmm2, xmm0
      2b:      	vdivpd	xmm5, xmm3, xmm1
      2f:      	vroundpd	xmm4, xmm4, 0xb
      35:      	vroundpd	xmm5, xmm5, 0xb
      3b:      	vmulpd	xmm0, xmm0, xmm4
      3f:      	vmulpd	xmm1, xmm1, xmm5
      43:      	vsubpd	xmm0, xmm2, xmm0
      47:      	vsubpd	xmm1, xmm3, xmm1
      4b:      	vmovapd	xmmword ptr [rdx + rax - 0x10], xmm0
      51:      	vmovapd	xmmword ptr [rdx + rax], xmm1
      56:      	add	rax, 0x20
      5a:      	dec	r8
      5d:      	jne	0x10 <dex_mod_vec2d2_independent+0x10>
      5f:      	ret
0000000000000000 <dex_mod_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x5f <dex_mod_vec2d4_independent+0x5f>
       5:      	mov	eax, 0x20
       a:      	nop	word ptr [rax + rax]
      10:      	vmovapd	ymm0, ymmword ptr [rcx + 2*rax - 0x40]
      16:      	vmovapd	ymm1, ymmword ptr [rcx + 2*rax - 0x20]
      1c:      	vmovapd	ymm2, ymmword ptr [rcx + 2*rax]
      21:      	vdivpd	ymm3, ymm2, ymm0
      25:      	vmovapd	ymm4, ymmword ptr [rcx + 2*rax + 0x20]
      2b:      	vdivpd	ymm5, ymm4, ymm1
      2f:      	vroundpd	ymm3, ymm3, 0xb
      35:      	vroundpd	ymm5, ymm5, 0xb
      3b:      	vmulpd	ymm0, ymm0, ymm3
      3f:      	vmulpd	ymm1, ymm1, ymm5
      43:      	vsubpd	ymm0, ymm2, ymm0
      47:      	vsubpd	ymm1, ymm4, ymm1
      4b:      	vmovapd	ymmword ptr [rdx + rax - 0x20], ymm0
      51:      	vmovapd	ymmword ptr [rdx + rax], ymm1
      56:      	add	rax, 0x40
      5a:      	dec	r8
      5d:      	jne	0x10 <dex_mod_vec2d4_independent+0x10>
      5f:      	vzeroupper
      62:      	ret
0000000000000000 <dex_mod_vec2d8_independent>:
       0:      	sub	rsp, 0x68
       4:      	vmovapd	xmmword ptr [rsp + 0x50], xmm11
       a:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
      10:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      16:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      1c:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      22:      	vmovapd	xmmword ptr [rsp], xmm6
      27:      	test	r8, r8
      2a:      	je	0xe1 <dex_mod_vec2d8_independent+0xe1>
      30:      	mov	eax, 0x60
      35:      	nop	word ptr cs:[rax + rax]
      40:      	vmovapd	ymm0, ymmword ptr [rcx + 2*rax - 0xc0]
      49:      	vmovapd	ymm1, ymmword ptr [rcx + 2*rax - 0xa0]
      52:      	vmovapd	ymm2, ymmword ptr [rcx + 2*rax - 0x80]
      58:      	vmovapd	ymm3, ymmword ptr [rcx + 2*rax - 0x60]
      5e:      	vmovapd	ymm4, ymmword ptr [rcx + 2*rax - 0x20]
      64:      	vdivpd	ymm5, ymm4, ymm1
      68:      	vmovapd	ymm6, ymmword ptr [rcx + 2*rax - 0x40]
      6e:      	vdivpd	ymm7, ymm6, ymm0
      72:      	vmovapd	ymm8, ymmword ptr [rcx + 2*rax + 0x20]
      78:      	vdivpd	ymm9, ymm8, ymm3
      7c:      	vmovapd	ymm10, ymmword ptr [rcx + 2*rax]
      81:      	vdivpd	ymm11, ymm10, ymm2
      85:      	vroundpd	ymm5, ymm5, 0xb
      8b:      	vroundpd	ymm7, ymm7, 0xb
      91:      	vroundpd	ymm9, ymm9, 0xb
      97:      	vroundpd	ymm11, ymm11, 0xb
      9d:      	vmulpd	ymm1, ymm1, ymm5
      a1:      	vmulpd	ymm0, ymm0, ymm7
      a5:      	vmulpd	ymm3, ymm9, ymm3
      a9:      	vmulpd	ymm2, ymm11, ymm2
      ad:      	vsubpd	ymm1, ymm4, ymm1
      b1:      	vsubpd	ymm0, ymm6, ymm0
      b5:      	vsubpd	ymm3, ymm8, ymm3
      b9:      	vsubpd	ymm2, ymm10, ymm2
      bd:      	vmovapd	ymmword ptr [rdx + rax - 0x60], ymm0
      c3:      	vmovapd	ymmword ptr [rdx + rax - 0x40], ymm1
      c9:      	vmovapd	ymmword ptr [rdx + rax - 0x20], ymm2
      cf:      	vmovapd	ymmword ptr [rdx + rax], ymm3
      d4:      	sub	rax, -0x80
      d8:      	dec	r8
      db:      	jne	0x40 <dex_mod_vec2d8_independent+0x40>
      e1:      	vmovaps	xmm6, xmmword ptr [rsp]
      e6:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      ec:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      f2:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      f8:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      fe:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     104:      	add	rsp, 0x68
     108:      	vzeroupper
     10b:      	ret
0000000000000000 <dex_mod_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x2b <dex_mod_vec2d_dependent+0x2b>
       5:      	cmp	r8, 0x1
       9:      	jne	0x3d <dex_mod_vec2d_dependent+0x3d>
       b:      	vmovsd	xmm1, qword ptr [rip]   # 0x13 <dex_mod_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x5
      1c:      	test	r8b, 0x1
      20:      	jne	0xc5 <dex_mod_vec2d_dependent+0xc5>
      26:      	jmp	0xe6 <dex_mod_vec2d_dependent+0xe6>
      2b:      	vxorps	xmm1, xmm1, xmm1
      2f:      	vxorps	xmm0, xmm0, xmm0
      33:      	vmovsd	qword ptr [rdx], xmm0
      37:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      3c:      	ret
      3d:      	mov	r9, r8
      40:      	and	r9, -0x2
      44:      	lea	r10, [rcx + 0x30]
      48:      	vmovsd	xmm0, qword ptr [rip]   # 0x50 <dex_mod_vec2d_dependent+0x50>
		000000000000004c:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      50:      	xor	eax, eax
      52:      	vmovsd	xmm1, qword ptr [rip]   # 0x5a <dex_mod_vec2d_dependent+0x5a>
		0000000000000056:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      5a:      	nop	word ptr [rax + rax]
      60:      	vmulsd	xmm0, xmm0, xmm1
      64:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x20]
      6a:      	vmovsd	xmm2, qword ptr [r10 - 0x30]
      70:      	vdivsd	xmm3, xmm0, xmm2
      74:      	vroundsd	xmm3, xmm3, xmm3, 0xb
      7a:      	vmulsd	xmm2, xmm2, xmm3
      7e:      	vsubsd	xmm0, xmm0, xmm2
      82:      	vmulsd	xmm0, xmm0, xmm1
      86:      	vaddsd	xmm0, xmm0, qword ptr [r10]
      8b:      	vmovsd	xmm2, qword ptr [r10 - 0x10]
      91:      	vdivsd	xmm3, xmm0, xmm2
      95:      	vroundsd	xmm3, xmm3, xmm3, 0xb
      9b:      	vmulsd	xmm2, xmm2, xmm3
      9f:      	vsubsd	xmm0, xmm0, xmm2
      a3:      	add	rax, 0x2
      a7:      	add	r10, 0x40
      ab:      	cmp	r9, rax
      ae:      	jne	0x60 <dex_mod_vec2d_dependent+0x60>
      b0:      	vmulsd	xmm1, xmm0, qword ptr [rip] # 0xb8 <dex_mod_vec2d_dependent+0xb8>
		00000000000000b4:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      b8:      	mov	r9, r8
      bb:      	shl	r9, 0x5
      bf:      	test	r8b, 0x1
      c3:      	je	0xe6 <dex_mod_vec2d_dependent+0xe6>
      c5:      	shl	rax, 0x5
      c9:      	vmovsd	xmm0, qword ptr [rcx + rax]
      ce:      	vaddsd	xmm1, xmm1, qword ptr [rcx + rax + 0x10]
      d4:      	vdivsd	xmm2, xmm1, xmm0
      d8:      	vroundsd	xmm2, xmm2, xmm2, 0xb
      de:      	vmulsd	xmm0, xmm0, xmm2
      e2:      	vsubsd	xmm0, xmm1, xmm0
      e6:      	vmovsd	xmm1, qword ptr [rcx + r9 - 0x18]
      ed:      	vmovsd	xmm2, qword ptr [rcx + r9 - 0x8]
      f4:      	vdivsd	xmm3, xmm2, xmm1
      f8:      	vroundsd	xmm3, xmm3, xmm3, 0xb
      fe:      	vmulsd	xmm1, xmm1, xmm3
     102:      	vsubsd	xmm1, xmm2, xmm1
     106:      	vmovsd	qword ptr [rdx], xmm0
     10a:      	vmovsd	qword ptr [rdx + 0x8], xmm1
     10f:      	ret
0000000000000000 <dex_mod_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x1be <dex_mod_vec2d_independent+0x1be>
       9:      	cmp	r8, 0x4
       d:      	jb	0x39 <dex_mod_vec2d_independent+0x39>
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
      33:      	je	0xf5 <dex_mod_vec2d_independent+0xf5>
      39:      	xor	eax, eax
      3b:      	mov	r9, rax
      3e:      	or	r9, 0x1
      42:      	test	r8b, 0x1
      46:      	je	0x7a <dex_mod_vec2d_independent+0x7a>
      48:      	mov	r10, rax
      4b:      	shl	r10, 0x5
      4f:      	shl	rax, 0x4
      53:      	vmovupd	xmm0, xmmword ptr [rcx + r10]
      59:      	vmovupd	xmm1, xmmword ptr [rcx + r10 + 0x10]
      60:      	vdivpd	xmm2, xmm1, xmm0
      64:      	vroundpd	xmm2, xmm2, 0xb
      6a:      	vmulpd	xmm0, xmm0, xmm2
      6e:      	vsubpd	xmm0, xmm1, xmm0
      72:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      77:      	mov	rax, r9
      7a:      	cmp	r8, r9
      7d:      	je	0x1be <dex_mod_vec2d_independent+0x1be>
      83:      	sub	r8, rax
      86:      	mov	r9, rax
      89:      	shl	r9, 0x5
      8d:      	add	rcx, r9
      90:      	shl	rax, 0x4
      94:      	add	rdx, rax
      97:      	mov	eax, 0x10
      9c:      	nop	dword ptr [rax]
      a0:      	vmovupd	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      a6:      	vmovupd	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      ac:      	vdivpd	xmm2, xmm1, xmm0
      b0:      	vroundpd	xmm2, xmm2, 0xb
      b6:      	vmulpd	xmm0, xmm0, xmm2
      ba:      	vsubpd	xmm0, xmm1, xmm0
      be:      	vmovupd	xmmword ptr [rdx + rax - 0x10], xmm0
      c4:      	vmovupd	xmm0, xmmword ptr [rcx + 2*rax]
      c9:      	vmovupd	xmm1, xmmword ptr [rcx + 2*rax + 0x10]
      cf:      	vdivpd	xmm2, xmm1, xmm0
      d3:      	vroundpd	xmm2, xmm2, 0xb
      d9:      	vmulpd	xmm0, xmm0, xmm2
      dd:      	vsubpd	xmm0, xmm1, xmm0
      e1:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      e6:      	add	rax, 0x20
      ea:      	add	r8, -0x2
      ee:      	jne	0xa0 <dex_mod_vec2d_independent+0xa0>
      f0:      	jmp	0x1be <dex_mod_vec2d_independent+0x1be>
      f5:      	mov	rax, r8
      f8:      	and	rax, -0x4
      fc:      	xor	r9d, r9d
      ff:      	mov	r10, rax
     102:      	nop	word ptr cs:[rax + rax]
     110:      	vmovupd	ymm0, ymmword ptr [rcx + 2*r9]
     116:      	vmovupd	ymm1, ymmword ptr [rcx + 2*r9 + 0x20]
     11d:      	vmovupd	ymm2, ymmword ptr [rcx + 2*r9 + 0x40]
     124:      	vmovupd	ymm3, ymmword ptr [rcx + 2*r9 + 0x60]
     12b:      	vperm2f128	ymm4, ymm0, ymm2, 0x20 # ymm4 = ymm0[0,1],ymm2[0,1]
     131:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
     137:      	vperm2f128	ymm0, ymm0, ymm2, 0x31 # ymm0 = ymm0[2,3],ymm2[2,3]
     13d:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
     143:      	vunpcklpd	ymm2, ymm4, ymm5 # ymm2 = ymm4[0],ymm5[0],ymm4[2],ymm5[2]
     147:      	vunpcklpd	ymm3, ymm0, ymm1 # ymm3 = ymm0[0],ymm1[0],ymm0[2],ymm1[2]
     14b:      	vunpckhpd	ymm4, ymm4, ymm5 # ymm4 = ymm4[1],ymm5[1],ymm4[3],ymm5[3]
     14f:      	vdivpd	ymm5, ymm3, ymm2
     153:      	vunpckhpd	ymm0, ymm0, ymm1 # ymm0 = ymm0[1],ymm1[1],ymm0[3],ymm1[3]
     157:      	vdivpd	ymm1, ymm0, ymm4
     15b:      	vroundpd	ymm5, ymm5, 0xb
     161:      	vroundpd	ymm1, ymm1, 0xb
     167:      	vmulpd	ymm2, ymm2, ymm5
     16b:      	vmulpd	ymm1, ymm4, ymm1
     16f:      	vsubpd	ymm2, ymm3, ymm2
     173:      	vsubpd	ymm0, ymm0, ymm1
     177:      	vpermpd	ymm1, ymm0, 0x60        # ymm1 = ymm0[0,0,2,1]
     17d:      	vpermpd	ymm3, ymm2, 0xd4        # ymm3 = ymm2[0,1,1,3]
     183:      	vblendpd	ymm1, ymm3, ymm1, 0xa   # ymm1 = ymm3[0],ymm1[1],ymm3[2],ymm1[3]
     189:      	vpermpd	ymm0, ymm0, 0xe6        # ymm0 = ymm0[2,1,2,3]
     18f:      	vpermpd	ymm2, ymm2, 0xe6        # ymm2 = ymm2[2,1,2,3]
     195:      	vshufpd	ymm0, ymm2, ymm0, 0xc   # ymm0 = ymm2[0],ymm0[0],ymm2[3],ymm0[3]
     19a:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm0
     1a1:      	vmovupd	ymmword ptr [rdx + r9], ymm1
     1a7:      	add	r9, 0x40
     1ab:      	add	r10, -0x4
     1af:      	jne	0x110 <dex_mod_vec2d_independent+0x110>
     1b5:      	cmp	r8, rax
     1b8:      	jne	0x3b <dex_mod_vec2d_independent+0x3b>
     1be:      	vzeroupper
     1c1:      	ret
0000000000000000 <dex_mod_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x5f <dex_mod_vec2f4_independent+0x5f>
       5:      	mov	eax, 0x10
       a:      	nop	word ptr [rax + rax]
      10:      	vmovaps	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      16:      	vmovaps	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      1c:      	vmovaps	xmm2, xmmword ptr [rcx + 2*rax]
      21:      	vmovaps	xmm3, xmmword ptr [rcx + 2*rax + 0x10]
      27:      	vdivps	xmm4, xmm2, xmm0
      2b:      	vdivps	xmm5, xmm3, xmm1
      2f:      	vroundps	xmm4, xmm4, 0xb
      35:      	vroundps	xmm5, xmm5, 0xb
      3b:      	vmulps	xmm0, xmm0, xmm4
      3f:      	vmulps	xmm1, xmm1, xmm5
      43:      	vsubps	xmm0, xmm2, xmm0
      47:      	vsubps	xmm1, xmm3, xmm1
      4b:      	vmovaps	xmmword ptr [rdx + rax - 0x10], xmm0
      51:      	vmovaps	xmmword ptr [rdx + rax], xmm1
      56:      	add	rax, 0x20
      5a:      	dec	r8
      5d:      	jne	0x10 <dex_mod_vec2f4_independent+0x10>
      5f:      	ret
0000000000000000 <dex_mod_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x5f <dex_mod_vec2f8_independent+0x5f>
       5:      	mov	eax, 0x20
       a:      	nop	word ptr [rax + rax]
      10:      	vmovaps	ymm0, ymmword ptr [rcx + 2*rax - 0x40]
      16:      	vmovaps	ymm1, ymmword ptr [rcx + 2*rax - 0x20]
      1c:      	vmovaps	ymm2, ymmword ptr [rcx + 2*rax]
      21:      	vdivps	ymm3, ymm2, ymm0
      25:      	vmovaps	ymm4, ymmword ptr [rcx + 2*rax + 0x20]
      2b:      	vdivps	ymm5, ymm4, ymm1
      2f:      	vroundps	ymm3, ymm3, 0xb
      35:      	vroundps	ymm5, ymm5, 0xb
      3b:      	vmulps	ymm0, ymm0, ymm3
      3f:      	vmulps	ymm1, ymm1, ymm5
      43:      	vsubps	ymm0, ymm2, ymm0
      47:      	vsubps	ymm1, ymm4, ymm1
      4b:      	vmovaps	ymmword ptr [rdx + rax - 0x20], ymm0
      51:      	vmovaps	ymmword ptr [rdx + rax], ymm1
      56:      	add	rax, 0x40
      5a:      	dec	r8
      5d:      	jne	0x10 <dex_mod_vec2f8_independent+0x10>
      5f:      	vzeroupper
      62:      	ret
0000000000000000 <dex_mod_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x2b <dex_mod_vec2f_dependent+0x2b>
       5:      	cmp	r8, 0x1
       9:      	jne	0x3d <dex_mod_vec2f_dependent+0x3d>
       b:      	vmovss	xmm1, dword ptr [rip]   # 0x13 <dex_mod_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3b800000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x4
      1c:      	test	r8b, 0x1
      20:      	jne	0xc5 <dex_mod_vec2f_dependent+0xc5>
      26:      	jmp	0xe6 <dex_mod_vec2f_dependent+0xe6>
      2b:      	vxorps	xmm0, xmm0, xmm0
      2f:      	vxorps	xmm1, xmm1, xmm1
      33:      	vmovss	dword ptr [rdx], xmm0
      37:      	vmovss	dword ptr [rdx + 0x4], xmm1
      3c:      	ret
      3d:      	mov	r9, r8
      40:      	and	r9, -0x2
      44:      	lea	r10, [rcx + 0x18]
      48:      	vmovss	xmm0, dword ptr [rip]   # 0x50 <dex_mod_vec2f_dependent+0x50>
		000000000000004c:  IMAGE_REL_AMD64_REL32	__real@3e800000
      50:      	xor	eax, eax
      52:      	vmovss	xmm1, dword ptr [rip]   # 0x5a <dex_mod_vec2f_dependent+0x5a>
		0000000000000056:  IMAGE_REL_AMD64_REL32	__real@3c800000
      5a:      	nop	word ptr [rax + rax]
      60:      	vmulss	xmm0, xmm0, xmm1
      64:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x10]
      6a:      	vmovss	xmm2, dword ptr [r10 - 0x18]
      70:      	vdivss	xmm3, xmm0, xmm2
      74:      	vroundss	xmm3, xmm3, xmm3, 0xb
      7a:      	vmulss	xmm2, xmm2, xmm3
      7e:      	vsubss	xmm0, xmm0, xmm2
      82:      	vmulss	xmm0, xmm0, xmm1
      86:      	vaddss	xmm0, xmm0, dword ptr [r10]
      8b:      	vmovss	xmm2, dword ptr [r10 - 0x8]
      91:      	vdivss	xmm3, xmm0, xmm2
      95:      	vroundss	xmm3, xmm3, xmm3, 0xb
      9b:      	vmulss	xmm2, xmm2, xmm3
      9f:      	vsubss	xmm0, xmm0, xmm2
      a3:      	add	rax, 0x2
      a7:      	add	r10, 0x20
      ab:      	cmp	r9, rax
      ae:      	jne	0x60 <dex_mod_vec2f_dependent+0x60>
      b0:      	vmulss	xmm1, xmm0, dword ptr [rip] # 0xb8 <dex_mod_vec2f_dependent+0xb8>
		00000000000000b4:  IMAGE_REL_AMD64_REL32	__real@3c800000
      b8:      	mov	r9, r8
      bb:      	shl	r9, 0x4
      bf:      	test	r8b, 0x1
      c3:      	je	0xe6 <dex_mod_vec2f_dependent+0xe6>
      c5:      	shl	rax, 0x4
      c9:      	vmovss	xmm0, dword ptr [rcx + rax]
      ce:      	vaddss	xmm1, xmm1, dword ptr [rcx + rax + 0x8]
      d4:      	vdivss	xmm2, xmm1, xmm0
      d8:      	vroundss	xmm2, xmm2, xmm2, 0xb
      de:      	vmulss	xmm0, xmm0, xmm2
      e2:      	vsubss	xmm0, xmm1, xmm0
      e6:      	vmovss	xmm1, dword ptr [rcx + r9 - 0xc]
      ed:      	vmovss	xmm2, dword ptr [rcx + r9 - 0x4]
      f4:      	vdivss	xmm3, xmm2, xmm1
      f8:      	vroundss	xmm3, xmm3, xmm3, 0xb
      fe:      	vmulss	xmm1, xmm1, xmm3
     102:      	vsubss	xmm1, xmm2, xmm1
     106:      	vmovss	dword ptr [rdx], xmm0
     10a:      	vmovss	dword ptr [rdx + 0x4], xmm1
     10f:      	ret
0000000000000000 <dex_mod_vec2f_independent>:
       0:      	sub	rsp, 0x128
       7:      	vmovaps	xmmword ptr [rsp + 0x110], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0x100], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0xf0], xmm13
      22:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm12
      2b:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm11
      34:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm10
      3d:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm9
      46:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm8
      4f:      	vmovaps	xmmword ptr [rsp + 0x90], xmm7
      58:      	vmovaps	xmmword ptr [rsp + 0x80], xmm6
      61:      	test	r8, r8
      64:      	je	0x2cd <dex_mod_vec2f_independent+0x2cd>
      6a:      	cmp	r8, 0x8
      6e:      	jb	0x94 <dex_mod_vec2f_independent+0x94>
      70:      	lea	rax, [rdx + 8*r8]
      74:      	mov	r9, r8
      77:      	shl	r9, 0x4
      7b:      	add	r9, rcx
      7e:      	cmp	rdx, r9
      81:      	setb	r9b
      85:      	cmp	rcx, rax
      88:      	setb	al
      8b:      	test	r9b, al
      8e:      	je	0x144 <dex_mod_vec2f_independent+0x144>
      94:      	xor	eax, eax
      96:      	mov	r9, rax
      99:      	or	r9, 0x1
      9d:      	test	r8b, 0x1
      a1:      	je	0xd1 <dex_mod_vec2f_independent+0xd1>
      a3:      	mov	r10, rax
      a6:      	shl	r10, 0x4
      aa:      	vmovsd	xmm0, qword ptr [rcx + r10]
      b0:      	vmovsd	xmm1, qword ptr [rcx + r10 + 0x8]
      b7:      	vdivps	xmm2, xmm1, xmm0
      bb:      	vroundps	xmm2, xmm2, 0xb
      c1:      	vmulps	xmm0, xmm0, xmm2
      c5:      	vsubps	xmm0, xmm1, xmm0
      c9:      	vmovlps	qword ptr [rdx + 8*rax], xmm0
      ce:      	mov	rax, r9
      d1:      	cmp	r8, r9
      d4:      	je	0x2cd <dex_mod_vec2f_independent+0x2cd>
      da:      	mov	r9, rax
      dd:      	shl	r9, 0x4
      e1:      	add	rcx, r9
      e4:      	add	rcx, 0x18
      e8:      	nop	dword ptr [rax + rax]
      f0:      	vmovsd	xmm0, qword ptr [rcx - 0x18]
      f5:      	vmovsd	xmm1, qword ptr [rcx - 0x10]
      fa:      	vdivps	xmm2, xmm1, xmm0
      fe:      	vroundps	xmm2, xmm2, 0xb
     104:      	vmulps	xmm0, xmm0, xmm2
     108:      	vsubps	xmm0, xmm1, xmm0
     10c:      	vmovlps	qword ptr [rdx + 8*rax], xmm0
     111:      	vmovsd	xmm0, qword ptr [rcx - 0x8]
     116:      	vmovsd	xmm1, qword ptr [rcx]
     11a:      	vdivps	xmm2, xmm1, xmm0
     11e:      	vroundps	xmm2, xmm2, 0xb
     124:      	vmulps	xmm0, xmm0, xmm2
     128:      	vsubps	xmm0, xmm1, xmm0
     12c:      	vmovlps	qword ptr [rdx + 8*rax + 0x8], xmm0
     132:      	add	rax, 0x2
     136:      	add	rcx, 0x20
     13a:      	cmp	r8, rax
     13d:      	jne	0xf0 <dex_mod_vec2f_independent+0xf0>
     13f:      	jmp	0x2cd <dex_mod_vec2f_independent+0x2cd>
     144:      	mov	rax, r8
     147:      	and	rax, -0x8
     14b:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x154 <dex_mod_vec2f_independent+0x154>
		0000000000000150:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     154:      	vmovups	ymmword ptr [rsp + 0x60], ymm0
     15a:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x163 <dex_mod_vec2f_independent+0x163>
		000000000000015f:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     163:      	vmovups	ymmword ptr [rsp + 0x40], ymm0
     169:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x172 <dex_mod_vec2f_independent+0x172>
		000000000000016e:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     172:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     178:      	xor	r9d, r9d
     17b:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x184 <dex_mod_vec2f_independent+0x184>
		0000000000000180:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     184:      	vmovups	ymmword ptr [rsp], ymm0
     189:      	mov	r10, rcx
     18c:      	nop	dword ptr [rax]
     190:      	vmovups	ymm4, ymmword ptr [r10]
     195:      	vmovups	ymm7, ymmword ptr [r10 + 0x20]
     19b:      	vmovups	ymm5, ymmword ptr [r10 + 0x40]
     1a1:      	vmovups	ymm6, ymmword ptr [r10 + 0x60]
     1a7:      	vmovups	ymm0, ymmword ptr [rsp + 0x60]
     1ad:      	vpermps	ymm8, ymm0, ymm6
     1b2:      	vpermps	ymm9, ymm0, ymm5
     1b7:      	vpermps	ymm10, ymm0, ymm7
     1bc:      	vmovups	xmm11, xmmword ptr [r10]
     1c1:      	vmovups	xmm12, xmmword ptr [r10 + 0x10]
     1c7:      	vblendps	ymm9, ymm9, ymm8, 0xc0  # ymm9 = ymm9[0,1,2,3,4,5],ymm8[6,7]
     1cd:      	vmovups	xmm8, xmmword ptr [r10 + 0x20]
     1d3:      	vunpcklps	xmm13, xmm11, xmm12 # xmm13 = xmm11[0],xmm12[0],xmm11[1],xmm12[1]
     1d8:      	vmovups	ymm1, ymmword ptr [rsp + 0x40]
     1de:      	vpermps	ymm14, ymm1, ymm6
     1e3:      	vblendps	xmm10, xmm10, xmm13, 0x3 # xmm10 = xmm13[0,1],xmm10[2,3]
     1e9:      	vpermps	ymm13, ymm1, ymm5
     1ee:      	vmovups	xmm15, xmmword ptr [r10 + 0x30]
     1f4:      	vunpcklps	xmm0, xmm8, xmm15 # xmm0 = xmm8[0],xmm15[0],xmm8[1],xmm15[1]
     1f9:      	vblendps	ymm13, ymm13, ymm14, 0xc0 # ymm13 = ymm13[0,1,2,3,4,5],ymm14[6,7]
     1ff:      	vpermps	ymm14, ymm1, ymm4
     204:      	vmovups	ymm3, ymmword ptr [rsp + 0x20]
     20a:      	vpermps	ymm1, ymm3, ymm6
     20f:      	vpermps	ymm2, ymm3, ymm5
     214:      	vblendps	xmm0, xmm0, xmm14, 0x3  # xmm0 = xmm14[0,1],xmm0[2,3]
     21a:      	vblendps	ymm1, ymm2, ymm1, 0xc0  # ymm1 = ymm2[0,1,2,3,4,5],ymm1[6,7]
     220:      	vunpckhps	xmm2, xmm11, xmm12 # xmm2 = xmm11[2],xmm12[2],xmm11[3],xmm12[3]
     225:      	vpermps	ymm7, ymm3, ymm7
     22a:      	vblendps	ymm9, ymm10, ymm9, 0xf0 # ymm9 = ymm10[0,1,2,3],ymm9[4,5,6,7]
     230:      	vblendps	xmm2, xmm7, xmm2, 0x3   # xmm2 = xmm2[0,1],xmm7[2,3]
     236:      	vmovups	ymm3, ymmword ptr [rsp]
     23b:      	vpermps	ymm6, ymm3, ymm6
     240:      	vpermps	ymm5, ymm3, ymm5
     245:      	vblendps	ymm0, ymm0, ymm13, 0xf0 # ymm0 = ymm0[0,1,2,3],ymm13[4,5,6,7]
     24b:      	vblendps	ymm5, ymm5, ymm6, 0xc0  # ymm5 = ymm5[0,1,2,3,4,5],ymm6[6,7]
     251:      	vunpckhps	xmm6, xmm8, xmm15 # xmm6 = xmm8[2],xmm15[2],xmm8[3],xmm15[3]
     256:      	vpermps	ymm4, ymm3, ymm4
     25b:      	vblendps	ymm1, ymm2, ymm1, 0xf0  # ymm1 = ymm2[0,1,2,3],ymm1[4,5,6,7]
     261:      	vblendps	xmm2, xmm6, xmm4, 0x3   # xmm2 = xmm4[0,1],xmm6[2,3]
     267:      	vdivps	ymm4, ymm1, ymm9
     26c:      	vblendps	ymm2, ymm2, ymm5, 0xf0  # ymm2 = ymm2[0,1,2,3],ymm5[4,5,6,7]
     272:      	vdivps	ymm5, ymm2, ymm0
     276:      	vroundps	ymm4, ymm4, 0xb
     27c:      	vroundps	ymm5, ymm5, 0xb
     282:      	vmulps	ymm4, ymm9, ymm4
     286:      	vmulps	ymm0, ymm0, ymm5
     28a:      	vsubps	ymm1, ymm1, ymm4
     28e:      	vsubps	ymm0, ymm2, ymm0
     292:      	vunpckhps	ymm2, ymm1, ymm0 # ymm2 = ymm1[2],ymm0[2],ymm1[3],ymm0[3],ymm1[6],ymm0[6],ymm1[7],ymm0[7]
     296:      	vunpcklps	ymm0, ymm1, ymm0 # ymm0 = ymm1[0],ymm0[0],ymm1[1],ymm0[1],ymm1[4],ymm0[4],ymm1[5],ymm0[5]
     29a:      	vperm2f128	ymm1, ymm0, ymm2, 0x31 # ymm1 = ymm0[2,3],ymm2[2,3]
     2a0:      	vperm2f128	ymm0, ymm0, ymm2, 0x20 # ymm0 = ymm0[0,1],ymm2[0,1]
     2a6:      	vmovups	ymmword ptr [rdx + 8*r9], ymm0
     2ac:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x20], ymm1
     2b3:      	add	r9, 0x8
     2b7:      	sub	r10, -0x80
     2bb:      	cmp	rax, r9
     2be:      	jne	0x190 <dex_mod_vec2f_independent+0x190>
     2c4:      	cmp	r8, rax
     2c7:      	jne	0x96 <dex_mod_vec2f_independent+0x96>
     2cd:      	vmovaps	xmm6, xmmword ptr [rsp + 0x80]
     2d6:      	vmovaps	xmm7, xmmword ptr [rsp + 0x90]
     2df:      	vmovaps	xmm8, xmmword ptr [rsp + 0xa0]
     2e8:      	vmovaps	xmm9, xmmword ptr [rsp + 0xb0]
     2f1:      	vmovaps	xmm10, xmmword ptr [rsp + 0xc0]
     2fa:      	vmovaps	xmm11, xmmword ptr [rsp + 0xd0]
     303:      	vmovaps	xmm12, xmmword ptr [rsp + 0xe0]
     30c:      	vmovaps	xmm13, xmmword ptr [rsp + 0xf0]
     315:      	vmovaps	xmm14, xmmword ptr [rsp + 0x100]
     31e:      	vmovaps	xmm15, xmmword ptr [rsp + 0x110]
     327:      	add	rsp, 0x128
     32e:      	vzeroupper
     331:      	ret
0000000000000000 <dex_normalized_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x5f <dex_normalized_vec2d2_independent+0x5f>
       5:      	mov	eax, 0x10
       a:      	vmovddup	xmm0, qword ptr [rip]   # xmm0 = mem[0,0]
                                                # 0x12 <dex_normalized_vec2d2_independent+0x12>
		000000000000000e:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      12:      	vmovddup	xmm1, qword ptr [rip]   # xmm1 = mem[0,0]
                                                # 0x1a <dex_normalized_vec2d2_independent+0x1a>
		0000000000000016:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      1a:      	nop	word ptr [rax + rax]
      20:      	vmovapd	xmm2, xmmword ptr [rcx + rax - 0x10]
      26:      	vmovapd	xmm3, xmmword ptr [rcx + rax]
      2b:      	vmulpd	xmm4, xmm3, xmm3
      2f:      	vmulpd	xmm5, xmm2, xmm2
      33:      	vaddpd	xmm4, xmm5, xmm4
      37:      	vsqrtpd	xmm4, xmm4
      3b:      	vaddpd	xmm4, xmm4, xmm0
      3f:      	vdivpd	xmm4, xmm1, xmm4
      43:      	vmulpd	xmm2, xmm2, xmm4
      47:      	vmulpd	xmm3, xmm3, xmm4
      4b:      	vmovapd	xmmword ptr [rdx + rax - 0x10], xmm2
      51:      	vmovapd	xmmword ptr [rdx + rax], xmm3
      56:      	add	rax, 0x20
      5a:      	dec	r8
      5d:      	jne	0x20 <dex_normalized_vec2d2_independent+0x20>
      5f:      	ret
0000000000000000 <dex_normalized_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x5f <dex_normalized_vec2d4_independent+0x5f>
       5:      	mov	eax, 0x20
       a:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x13 <dex_normalized_vec2d4_independent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      13:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x1c <dex_normalized_vec2d4_independent+0x1c>
		0000000000000018:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      1c:      	nop	dword ptr [rax]
      20:      	vmovapd	ymm2, ymmword ptr [rcx + rax - 0x20]
      26:      	vmovapd	ymm3, ymmword ptr [rcx + rax]
      2b:      	vmulpd	ymm4, ymm3, ymm3
      2f:      	vmulpd	ymm5, ymm2, ymm2
      33:      	vaddpd	ymm4, ymm5, ymm4
      37:      	vsqrtpd	ymm4, ymm4
      3b:      	vaddpd	ymm4, ymm4, ymm0
      3f:      	vdivpd	ymm4, ymm1, ymm4
      43:      	vmulpd	ymm2, ymm2, ymm4
      47:      	vmulpd	ymm3, ymm3, ymm4
      4b:      	vmovapd	ymmword ptr [rdx + rax - 0x20], ymm2
      51:      	vmovapd	ymmword ptr [rdx + rax], ymm3
      56:      	add	rax, 0x40
      5a:      	dec	r8
      5d:      	jne	0x20 <dex_normalized_vec2d4_independent+0x20>
      5f:      	vzeroupper
      62:      	ret
0000000000000000 <dex_normalized_vec2d8_independent>:
       0:      	sub	rsp, 0x38
       4:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
       a:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      10:      	vmovapd	xmmword ptr [rsp], xmm6
      15:      	test	r8, r8
      18:      	je	0xb7 <dex_normalized_vec2d8_independent+0xb7>
      1e:      	mov	eax, 0x60
      23:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x2c <dex_normalized_vec2d8_independent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      2c:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x35 <dex_normalized_vec2d8_independent+0x35>
		0000000000000031:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      35:      	nop	word ptr cs:[rax + rax]
      40:      	vmovapd	ymm2, ymmword ptr [rcx + rax - 0x60]
      46:      	vmovapd	ymm3, ymmword ptr [rcx + rax - 0x40]
      4c:      	vmovapd	ymm4, ymmword ptr [rcx + rax - 0x20]
      52:      	vmovapd	ymm5, ymmword ptr [rcx + rax]
      57:      	vmulpd	ymm6, ymm5, ymm5
      5b:      	vmulpd	ymm7, ymm4, ymm4
      5f:      	vmulpd	ymm8, ymm3, ymm3
      63:      	vaddpd	ymm6, ymm8, ymm6
      67:      	vmulpd	ymm8, ymm2, ymm2
      6b:      	vsqrtpd	ymm6, ymm6
      6f:      	vaddpd	ymm7, ymm8, ymm7
      73:      	vsqrtpd	ymm7, ymm7
      77:      	vaddpd	ymm6, ymm6, ymm0
      7b:      	vdivpd	ymm6, ymm1, ymm6
      7f:      	vaddpd	ymm7, ymm7, ymm0
      83:      	vdivpd	ymm7, ymm1, ymm7
      87:      	vmulpd	ymm3, ymm3, ymm6
      8b:      	vmulpd	ymm2, ymm2, ymm7
      8f:      	vmulpd	ymm5, ymm5, ymm6
      93:      	vmulpd	ymm4, ymm4, ymm7
      97:      	vmovapd	ymmword ptr [rdx + rax - 0x60], ymm2
      9d:      	vmovapd	ymmword ptr [rdx + rax - 0x40], ymm3
      a3:      	vmovapd	ymmword ptr [rdx + rax - 0x20], ymm4
      a9:      	vmovapd	ymmword ptr [rdx + rax], ymm5
      ae:      	sub	rax, -0x80
      b2:      	dec	r8
      b5:      	jne	0x40 <dex_normalized_vec2d8_independent+0x40>
      b7:      	vmovaps	xmm6, xmmword ptr [rsp]
      bc:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      c2:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      c8:      	add	rsp, 0x38
      cc:      	vzeroupper
      cf:      	ret
0000000000000000 <dex_normalized_vec2d_dependent>:
       0:      	sub	rsp, 0x18
       4:      	vmovapd	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0x2d <dex_normalized_vec2d_dependent+0x2d>
       e:      	cmp	r8, 0x1
      12:      	jne	0x3a <dex_normalized_vec2d_dependent+0x3a>
      14:      	vmovsd	xmm3, qword ptr [rip]   # 0x1c <dex_normalized_vec2d_dependent+0x1c>
		0000000000000018:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      1c:      	xor	eax, eax
      1e:      	test	r8b, 0x1
      22:      	jne	0xe2 <dex_normalized_vec2d_dependent+0xe2>
      28:      	jmp	0x119 <dex_normalized_vec2d_dependent+0x119>
      2d:      	vxorpd	xmm0, xmm0, xmm0
      31:      	vxorpd	xmm1, xmm1, xmm1
      35:      	jmp	0x11d <dex_normalized_vec2d_dependent+0x11d>
      3a:      	mov	r9, r8
      3d:      	and	r9, -0x2
      41:      	lea	r10, [rcx + 0x18]
      45:      	vmovsd	xmm1, qword ptr [rip]   # 0x4d <dex_normalized_vec2d_dependent+0x4d>
		0000000000000049:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      4d:      	xor	eax, eax
      4f:      	vmovsd	xmm3, qword ptr [rip]   # 0x57 <dex_normalized_vec2d_dependent+0x57>
		0000000000000053:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      57:      	vmovsd	xmm4, qword ptr [rip]   # 0x5f <dex_normalized_vec2d_dependent+0x5f>
		000000000000005b:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      5f:      	vmovsd	xmm5, qword ptr [rip]   # 0x67 <dex_normalized_vec2d_dependent+0x67>
		0000000000000063:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      67:      	nop	word ptr [rax + rax]
      70:      	vmulsd	xmm0, xmm1, xmm3
      74:      	vaddsd	xmm1, xmm0, qword ptr [r10 - 0x18]
      7a:      	vmulsd	xmm2, xmm1, xmm1
      7e:      	vmovsd	xmm6, qword ptr [r10 - 0x10]
      84:      	vmovsd	xmm0, qword ptr [r10]
      89:      	vmulsd	xmm6, xmm6, xmm6
      8d:      	vaddsd	xmm2, xmm2, xmm6
      91:      	vsqrtsd	xmm2, xmm2, xmm2
      95:      	vaddsd	xmm2, xmm2, xmm4
      99:      	vdivsd	xmm2, xmm5, xmm2
      9d:      	vmulsd	xmm1, xmm1, xmm2
      a1:      	vmulsd	xmm1, xmm1, xmm3
      a5:      	vaddsd	xmm1, xmm1, qword ptr [r10 - 0x8]
      ab:      	vmulsd	xmm2, xmm1, xmm1
      af:      	vmulsd	xmm6, xmm0, xmm0
      b3:      	vaddsd	xmm2, xmm2, xmm6
      b7:      	vsqrtsd	xmm2, xmm2, xmm2
      bb:      	vaddsd	xmm2, xmm2, xmm4
      bf:      	vdivsd	xmm2, xmm5, xmm2
      c3:      	vmulsd	xmm1, xmm1, xmm2
      c7:      	add	rax, 0x2
      cb:      	add	r10, 0x20
      cf:      	cmp	r9, rax
      d2:      	jne	0x70 <dex_normalized_vec2d_dependent+0x70>
      d4:      	vmulsd	xmm3, xmm1, qword ptr [rip] # 0xdc <dex_normalized_vec2d_dependent+0xdc>
		00000000000000d8:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      dc:      	test	r8b, 0x1
      e0:      	je	0x119 <dex_normalized_vec2d_dependent+0x119>
      e2:      	shl	rax, 0x4
      e6:      	vmovsd	xmm0, qword ptr [rcx + rax + 0x8]
      ec:      	vaddsd	xmm1, xmm3, qword ptr [rcx + rax]
      f1:      	vmulsd	xmm2, xmm1, xmm1
      f5:      	vmulsd	xmm3, xmm0, xmm0
      f9:      	vaddsd	xmm2, xmm2, xmm3
      fd:      	vsqrtsd	xmm2, xmm2, xmm2
     101:      	vaddsd	xmm2, xmm2, qword ptr [rip] # 0x109 <dex_normalized_vec2d_dependent+0x109>
		0000000000000105:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
     109:      	vmovsd	xmm3, qword ptr [rip]   # 0x111 <dex_normalized_vec2d_dependent+0x111>
		000000000000010d:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     111:      	vdivsd	xmm2, xmm3, xmm2
     115:      	vmulsd	xmm1, xmm1, xmm2
     119:      	vmulsd	xmm0, xmm0, xmm2
     11d:      	vmovsd	qword ptr [rdx], xmm1
     121:      	vmovsd	qword ptr [rdx + 0x8], xmm0
     126:      	vmovaps	xmm6, xmmword ptr [rsp]
     12b:      	add	rsp, 0x18
     12f:      	ret
0000000000000000 <dex_normalized_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x84 <dex_normalized_vec2d_independent+0x84>
       5:      	cmp	r8, 0x4
       9:      	jb	0x2b <dex_normalized_vec2d_independent+0x2b>
       b:      	mov	rax, r8
       e:      	shl	rax, 0x4
      12:      	lea	r9, [rdx + rax]
      16:      	add	rax, rcx
      19:      	cmp	rdx, rax
      1c:      	setb	al
      1f:      	cmp	rcx, r9
      22:      	setb	r9b
      26:      	test	al, r9b
      29:      	je	0x88 <dex_normalized_vec2d_independent+0x88>
      2b:      	xor	eax, eax
      2d:      	sub	r8, rax
      30:      	shl	rax, 0x4
      34:      	vmovsd	xmm0, qword ptr [rip]   # 0x3c <dex_normalized_vec2d_independent+0x3c>
		0000000000000038:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      3c:      	vmovsd	xmm1, qword ptr [rip]   # 0x44 <dex_normalized_vec2d_independent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      44:      	nop	word ptr cs:[rax + rax]
      50:      	vmovupd	xmm2, xmmword ptr [rcx + rax]
      55:      	vmulpd	xmm3, xmm2, xmm2
      59:      	vshufpd	xmm4, xmm3, xmm3, 0x1   # xmm4 = xmm3[1,0]
      5e:      	vaddsd	xmm3, xmm3, xmm4
      62:      	vsqrtsd	xmm3, xmm3, xmm3
      66:      	vaddsd	xmm3, xmm3, xmm0
      6a:      	vdivsd	xmm3, xmm1, xmm3
      6e:      	vmovddup	xmm3, xmm3              # xmm3 = xmm3[0,0]
      72:      	vmulpd	xmm2, xmm2, xmm3
      76:      	vmovupd	xmmword ptr [rdx + rax], xmm2
      7b:      	add	rax, 0x10
      7f:      	dec	r8
      82:      	jne	0x50 <dex_normalized_vec2d_independent+0x50>
      84:      	vzeroupper
      87:      	ret
      88:      	mov	rax, r8
      8b:      	and	rax, -0x4
      8f:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x98 <dex_normalized_vec2d_independent+0x98>
		0000000000000094:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      98:      	xor	r9d, r9d
      9b:      	vbroadcastsd	ymm1, qword ptr [rip] # 0xa4 <dex_normalized_vec2d_independent+0xa4>
		00000000000000a0:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      a4:      	mov	r10, rax
      a7:      	nop	word ptr [rax + rax]
      b0:      	vmovupd	ymm2, ymmword ptr [rcx + r9]
      b6:      	vmovupd	ymm3, ymmword ptr [rcx + r9 + 0x20]
      bd:      	vperm2f128	ymm4, ymm2, ymm3, 0x31 # ymm4 = ymm2[2,3],ymm3[2,3]
      c3:      	vperm2f128	ymm2, ymm2, ymm3, 0x20 # ymm2 = ymm2[0,1],ymm3[0,1]
      c9:      	vunpcklpd	ymm3, ymm2, ymm4 # ymm3 = ymm2[0],ymm4[0],ymm2[2],ymm4[2]
      cd:      	vunpckhpd	ymm2, ymm2, ymm4 # ymm2 = ymm2[1],ymm4[1],ymm2[3],ymm4[3]
      d1:      	vmulpd	ymm4, ymm3, ymm3
      d5:      	vmulpd	ymm5, ymm2, ymm2
      d9:      	vaddpd	ymm4, ymm4, ymm5
      dd:      	vsqrtpd	ymm4, ymm4
      e1:      	vaddpd	ymm4, ymm4, ymm0
      e5:      	vdivpd	ymm4, ymm1, ymm4
      e9:      	vmulpd	ymm3, ymm3, ymm4
      ed:      	vmulpd	ymm2, ymm2, ymm4
      f1:      	vpermpd	ymm4, ymm2, 0x60        # ymm4 = ymm2[0,0,2,1]
      f7:      	vpermpd	ymm5, ymm3, 0xd4        # ymm5 = ymm3[0,1,1,3]
      fd:      	vblendpd	ymm4, ymm5, ymm4, 0xa   # ymm4 = ymm5[0],ymm4[1],ymm5[2],ymm4[3]
     103:      	vpermpd	ymm2, ymm2, 0xe6        # ymm2 = ymm2[2,1,2,3]
     109:      	vpermpd	ymm3, ymm3, 0xe6        # ymm3 = ymm3[2,1,2,3]
     10f:      	vshufpd	ymm2, ymm3, ymm2, 0xc   # ymm2 = ymm3[0],ymm2[0],ymm3[3],ymm2[3]
     114:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm2
     11b:      	vmovupd	ymmword ptr [rdx + r9], ymm4
     121:      	add	r9, 0x40
     125:      	add	r10, -0x4
     129:      	jne	0xb0 <dex_normalized_vec2d_independent+0xb0>
     12b:      	cmp	r8, rax
     12e:      	je	0x84 <dex_normalized_vec2d_independent+0x84>
     134:      	jmp	0x2d <dex_normalized_vec2d_independent+0x2d>
0000000000000000 <dex_normalized_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x5f <dex_normalized_vec2f4_independent+0x5f>
       5:      	mov	eax, 0x10
       a:      	vbroadcastss	xmm0, dword ptr [rip] # 0x13 <dex_normalized_vec2f4_independent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@34000000
      13:      	vbroadcastss	xmm1, dword ptr [rip] # 0x1c <dex_normalized_vec2f4_independent+0x1c>
		0000000000000018:  IMAGE_REL_AMD64_REL32	__real@3f800000
      1c:      	nop	dword ptr [rax]
      20:      	vmovaps	xmm2, xmmword ptr [rcx + rax - 0x10]
      26:      	vmovaps	xmm3, xmmword ptr [rcx + rax]
      2b:      	vmulps	xmm4, xmm3, xmm3
      2f:      	vmulps	xmm5, xmm2, xmm2
      33:      	vaddps	xmm4, xmm5, xmm4
      37:      	vsqrtps	xmm4, xmm4
      3b:      	vaddps	xmm4, xmm4, xmm0
      3f:      	vdivps	xmm4, xmm1, xmm4
      43:      	vmulps	xmm2, xmm2, xmm4
      47:      	vmulps	xmm3, xmm3, xmm4
      4b:      	vmovaps	xmmword ptr [rdx + rax - 0x10], xmm2
      51:      	vmovaps	xmmword ptr [rdx + rax], xmm3
      56:      	add	rax, 0x20
      5a:      	dec	r8
      5d:      	jne	0x20 <dex_normalized_vec2f4_independent+0x20>
      5f:      	ret
0000000000000000 <dex_normalized_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x5f <dex_normalized_vec2f8_independent+0x5f>
       5:      	mov	eax, 0x20
       a:      	vbroadcastss	ymm0, dword ptr [rip] # 0x13 <dex_normalized_vec2f8_independent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@34000000
      13:      	vbroadcastss	ymm1, dword ptr [rip] # 0x1c <dex_normalized_vec2f8_independent+0x1c>
		0000000000000018:  IMAGE_REL_AMD64_REL32	__real@3f800000
      1c:      	nop	dword ptr [rax]
      20:      	vmovaps	ymm2, ymmword ptr [rcx + rax - 0x20]
      26:      	vmovaps	ymm3, ymmword ptr [rcx + rax]
      2b:      	vmulps	ymm4, ymm3, ymm3
      2f:      	vmulps	ymm5, ymm2, ymm2
      33:      	vaddps	ymm4, ymm5, ymm4
      37:      	vsqrtps	ymm4, ymm4
      3b:      	vaddps	ymm4, ymm4, ymm0
      3f:      	vdivps	ymm4, ymm1, ymm4
      43:      	vmulps	ymm2, ymm2, ymm4
      47:      	vmulps	ymm3, ymm3, ymm4
      4b:      	vmovaps	ymmword ptr [rdx + rax - 0x20], ymm2
      51:      	vmovaps	ymmword ptr [rdx + rax], ymm3
      56:      	add	rax, 0x40
      5a:      	dec	r8
      5d:      	jne	0x20 <dex_normalized_vec2f8_independent+0x20>
      5f:      	vzeroupper
      62:      	ret
0000000000000000 <dex_normalized_vec2f_dependent>:
       0:      	sub	rsp, 0x18
       4:      	vmovaps	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0x2d <dex_normalized_vec2f_dependent+0x2d>
       e:      	cmp	r8, 0x1
      12:      	jne	0x3a <dex_normalized_vec2f_dependent+0x3a>
      14:      	vmovss	xmm3, dword ptr [rip]   # 0x1c <dex_normalized_vec2f_dependent+0x1c>
		0000000000000018:  IMAGE_REL_AMD64_REL32	__real@3b800000
      1c:      	xor	eax, eax
      1e:      	test	r8b, 0x1
      22:      	jne	0xde <dex_normalized_vec2f_dependent+0xde>
      28:      	jmp	0x111 <dex_normalized_vec2f_dependent+0x111>
      2d:      	vxorps	xmm1, xmm1, xmm1
      31:      	vxorps	xmm0, xmm0, xmm0
      35:      	jmp	0x115 <dex_normalized_vec2f_dependent+0x115>
      3a:      	mov	r9, r8
      3d:      	and	r9, -0x2
      41:      	vmovss	xmm1, dword ptr [rip]   # 0x49 <dex_normalized_vec2f_dependent+0x49>
		0000000000000045:  IMAGE_REL_AMD64_REL32	__real@3e800000
      49:      	xor	eax, eax
      4b:      	vmovss	xmm3, dword ptr [rip]   # 0x53 <dex_normalized_vec2f_dependent+0x53>
		000000000000004f:  IMAGE_REL_AMD64_REL32	__real@3c800000
      53:      	vmovss	xmm4, dword ptr [rip]   # 0x5b <dex_normalized_vec2f_dependent+0x5b>
		0000000000000057:  IMAGE_REL_AMD64_REL32	__real@34000000
      5b:      	vmovss	xmm5, dword ptr [rip]   # 0x63 <dex_normalized_vec2f_dependent+0x63>
		000000000000005f:  IMAGE_REL_AMD64_REL32	__real@3f800000
      63:      	nop	word ptr cs:[rax + rax]
      70:      	vmulss	xmm0, xmm1, xmm3
      74:      	vaddss	xmm1, xmm0, dword ptr [rcx + 8*rax]
      79:      	vmulss	xmm2, xmm1, xmm1
      7d:      	vmovss	xmm6, dword ptr [rcx + 8*rax + 0x4]
      83:      	vmovss	xmm0, dword ptr [rcx + 8*rax + 0xc]
      89:      	vmulss	xmm6, xmm6, xmm6
      8d:      	vaddss	xmm2, xmm2, xmm6
      91:      	vsqrtss	xmm2, xmm2, xmm2
      95:      	vaddss	xmm2, xmm2, xmm4
      99:      	vdivss	xmm2, xmm5, xmm2
      9d:      	vmulss	xmm1, xmm1, xmm2
      a1:      	vmulss	xmm1, xmm1, xmm3
      a5:      	vaddss	xmm1, xmm1, dword ptr [rcx + 8*rax + 0x8]
      ab:      	vmulss	xmm2, xmm1, xmm1
      af:      	vmulss	xmm6, xmm0, xmm0
      b3:      	vaddss	xmm2, xmm2, xmm6
      b7:      	vsqrtss	xmm2, xmm2, xmm2
      bb:      	vaddss	xmm2, xmm2, xmm4
      bf:      	vdivss	xmm2, xmm5, xmm2
      c3:      	vmulss	xmm1, xmm1, xmm2
      c7:      	add	rax, 0x2
      cb:      	cmp	r9, rax
      ce:      	jne	0x70 <dex_normalized_vec2f_dependent+0x70>
      d0:      	vmulss	xmm3, xmm1, dword ptr [rip] # 0xd8 <dex_normalized_vec2f_dependent+0xd8>
		00000000000000d4:  IMAGE_REL_AMD64_REL32	__real@3c800000
      d8:      	test	r8b, 0x1
      dc:      	je	0x111 <dex_normalized_vec2f_dependent+0x111>
      de:      	vmovss	xmm0, dword ptr [rcx + 8*rax + 0x4]
      e4:      	vaddss	xmm1, xmm3, dword ptr [rcx + 8*rax]
      e9:      	vmulss	xmm2, xmm1, xmm1
      ed:      	vmulss	xmm3, xmm0, xmm0
      f1:      	vaddss	xmm2, xmm2, xmm3
      f5:      	vsqrtss	xmm2, xmm2, xmm2
      f9:      	vaddss	xmm2, xmm2, dword ptr [rip] # 0x101 <dex_normalized_vec2f_dependent+0x101>
		00000000000000fd:  IMAGE_REL_AMD64_REL32	__real@34000000
     101:      	vmovss	xmm3, dword ptr [rip]   # 0x109 <dex_normalized_vec2f_dependent+0x109>
		0000000000000105:  IMAGE_REL_AMD64_REL32	__real@3f800000
     109:      	vdivss	xmm2, xmm3, xmm2
     10d:      	vmulss	xmm1, xmm1, xmm2
     111:      	vmulss	xmm0, xmm0, xmm2
     115:      	vmovss	dword ptr [rdx], xmm1
     119:      	vmovss	dword ptr [rdx + 0x4], xmm0
     11e:      	vmovaps	xmm6, xmmword ptr [rsp]
     123:      	add	rsp, 0x18
     127:      	ret
0000000000000000 <dex_normalized_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x196 <dex_normalized_vec2f_independent+0x196>
       9:      	cmp	r8, 0x8
       d:      	jb	0x2d <dex_normalized_vec2f_independent+0x2d>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	lea	r9, [rcx + 8*r8]
      17:      	cmp	rdx, r9
      1a:      	setb	r9b
      1e:      	cmp	rcx, rax
      21:      	setb	al
      24:      	test	r9b, al
      27:      	je	0xf6 <dex_normalized_vec2f_independent+0xf6>
      2d:      	xor	eax, eax
      2f:      	mov	r9, rax
      32:      	or	r9, 0x1
      36:      	test	r8b, 0x1
      3a:      	je	0x76 <dex_normalized_vec2f_independent+0x76>
      3c:      	vmovsd	xmm0, qword ptr [rcx + 8*rax]
      41:      	vmulps	xmm1, xmm0, xmm0
      45:      	vmovshdup	xmm2, xmm1      # xmm2 = xmm1[1,1,3,3]
      49:      	vaddss	xmm1, xmm1, xmm2
      4d:      	vsqrtss	xmm1, xmm1, xmm1
      51:      	vaddss	xmm1, xmm1, dword ptr [rip] # 0x59 <dex_normalized_vec2f_independent+0x59>
		0000000000000055:  IMAGE_REL_AMD64_REL32	__real@34000000
      59:      	vmovss	xmm2, dword ptr [rip]   # 0x61 <dex_normalized_vec2f_independent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	__real@3f800000
      61:      	vdivss	xmm1, xmm2, xmm1
      65:      	vbroadcastss	xmm1, xmm1
      6a:      	vmulps	xmm0, xmm0, xmm1
      6e:      	vmovlps	qword ptr [rdx + 8*rax], xmm0
      73:      	mov	rax, r9
      76:      	cmp	r8, r9
      79:      	je	0x196 <dex_normalized_vec2f_independent+0x196>
      7f:      	vmovss	xmm0, dword ptr [rip]   # 0x87 <dex_normalized_vec2f_independent+0x87>
		0000000000000083:  IMAGE_REL_AMD64_REL32	__real@34000000
      87:      	vmovss	xmm1, dword ptr [rip]   # 0x8f <dex_normalized_vec2f_independent+0x8f>
		000000000000008b:  IMAGE_REL_AMD64_REL32	__real@3f800000
      8f:      	nop
      90:      	vmovsd	xmm2, qword ptr [rcx + 8*rax]
      95:      	vmulps	xmm3, xmm2, xmm2
      99:      	vmovshdup	xmm4, xmm3      # xmm4 = xmm3[1,1,3,3]
      9d:      	vaddss	xmm3, xmm3, xmm4
      a1:      	vsqrtss	xmm3, xmm3, xmm3
      a5:      	vaddss	xmm3, xmm3, xmm0
      a9:      	vdivss	xmm3, xmm1, xmm3
      ad:      	vbroadcastss	xmm3, xmm3
      b2:      	vmulps	xmm2, xmm2, xmm3
      b6:      	vmovlps	qword ptr [rdx + 8*rax], xmm2
      bb:      	vmovsd	xmm2, qword ptr [rcx + 8*rax + 0x8]
      c1:      	vmulps	xmm3, xmm2, xmm2
      c5:      	vmovshdup	xmm4, xmm3      # xmm4 = xmm3[1,1,3,3]
      c9:      	vaddss	xmm3, xmm3, xmm4
      cd:      	vsqrtss	xmm3, xmm3, xmm3
      d1:      	vaddss	xmm3, xmm3, xmm0
      d5:      	vdivss	xmm3, xmm1, xmm3
      d9:      	vbroadcastss	xmm3, xmm3
      de:      	vmulps	xmm2, xmm2, xmm3
      e2:      	vmovlps	qword ptr [rdx + 8*rax + 0x8], xmm2
      e8:      	add	rax, 0x2
      ec:      	cmp	r8, rax
      ef:      	jne	0x90 <dex_normalized_vec2f_independent+0x90>
      f1:      	jmp	0x196 <dex_normalized_vec2f_independent+0x196>
      f6:      	mov	rax, r8
      f9:      	and	rax, -0x8
      fd:      	xor	r9d, r9d
     100:      	vbroadcastss	ymm0, dword ptr [rip] # 0x109 <dex_normalized_vec2f_independent+0x109>
		0000000000000105:  IMAGE_REL_AMD64_REL32	__real@34000000
     109:      	vbroadcastss	ymm1, dword ptr [rip] # 0x112 <dex_normalized_vec2f_independent+0x112>
		000000000000010e:  IMAGE_REL_AMD64_REL32	__real@3f800000
     112:      	nop	word ptr cs:[rax + rax]
     120:      	vmovups	ymm2, ymmword ptr [rcx + 8*r9]
     126:      	vmovups	ymm3, ymmword ptr [rcx + 8*r9 + 0x20]
     12d:      	vshufps	ymm4, ymm2, ymm3, 0x88  # ymm4 = ymm2[0,2],ymm3[0,2],ymm2[4,6],ymm3[4,6]
     132:      	vpermpd	ymm4, ymm4, 0xd8        # ymm4 = ymm4[0,2,1,3]
     138:      	vshufps	ymm2, ymm2, ymm3, 0xdd  # ymm2 = ymm2[1,3],ymm3[1,3],ymm2[5,7],ymm3[5,7]
     13d:      	vpermpd	ymm2, ymm2, 0xd8        # ymm2 = ymm2[0,2,1,3]
     143:      	vmulps	ymm3, ymm4, ymm4
     147:      	vmulps	ymm5, ymm2, ymm2
     14b:      	vaddps	ymm3, ymm3, ymm5
     14f:      	vsqrtps	ymm3, ymm3
     153:      	vaddps	ymm3, ymm3, ymm0
     157:      	vdivps	ymm3, ymm1, ymm3
     15b:      	vmulps	ymm4, ymm4, ymm3
     15f:      	vmulps	ymm2, ymm2, ymm3
     163:      	vunpckhps	ymm3, ymm4, ymm2 # ymm3 = ymm4[2],ymm2[2],ymm4[3],ymm2[3],ymm4[6],ymm2[6],ymm4[7],ymm2[7]
     167:      	vunpcklps	ymm2, ymm4, ymm2 # ymm2 = ymm4[0],ymm2[0],ymm4[1],ymm2[1],ymm4[4],ymm2[4],ymm4[5],ymm2[5]
     16b:      	vperm2f128	ymm4, ymm2, ymm3, 0x20 # ymm4 = ymm2[0,1],ymm3[0,1]
     171:      	vperm2f128	ymm2, ymm2, ymm3, 0x31 # ymm2 = ymm2[2,3],ymm3[2,3]
     177:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x20], ymm2
     17e:      	vmovups	ymmword ptr [rdx + 8*r9], ymm4
     184:      	add	r9, 0x8
     188:      	cmp	rax, r9
     18b:      	jne	0x120 <dex_normalized_vec2f_independent+0x120>
     18d:      	cmp	r8, rax
     190:      	jne	0x2f <dex_normalized_vec2f_independent+0x2f>
     196:      	vzeroupper
     199:      	ret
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
      26:      	je	0xd6 <dex_pow_vector_vec2d2_independent+0xd6>
      2c:      	mov	rsi, r8
      2f:      	mov	rdi, rdx
      32:      	mov	rbx, rcx
      35:      	add	rbx, 0x20
      39:      	xor	r12d, r12d
      3c:      	lea	r13, [rbp + 0x20]
      40:      	lea	r14, [rbp + 0x10]
      44:      	lea	r15, [rbp + 0x30]
      48:      	nop	dword ptr [rax + rax]
      50:      	vmovups	ymm0, ymmword ptr [rbx + 2*r12 - 0x20]
      57:      	vmovups	ymmword ptr [rbp - 0x60], ymm0
      5c:      	vmovups	ymm0, ymmword ptr [rbx + 2*r12]
      62:      	lea	rax, [rbp - 0x40]
      66:      	vmovups	ymmword ptr [rax], ymm0
      6a:      	vmovaps	xmm0, xmmword ptr [rbx + 2*r12 - 0x20]
      71:      	vmovaps	xmmword ptr [rbp + 0x10], xmm0
      76:      	vmovaps	xmm0, xmmword ptr [rbx + 2*r12]
      7c:      	vmovaps	xmmword ptr [rbp + 0x20], xmm0
      81:      	mov	rcx, rbp
      84:      	mov	rdx, r13
      87:      	mov	r8, r14
      8a:      	vzeroupper
      8d:      	call	0x92 <dex_pow_vector_vec2d2_independent+0x92>
		000000000000008e:  IMAGE_REL_AMD64_REL32	??$pow@VVec2d@@@@YA?AVVec2d@@V0@0@Z
      92:      	mov	rcx, r15
      95:      	lea	rdx, [rbp - 0x30]
      99:      	lea	r8, [rbp - 0x50]
      9d:      	call	0xa2 <dex_pow_vector_vec2d2_independent+0xa2>
		000000000000009e:  IMAGE_REL_AMD64_REL32	??$pow@VVec2d@@@@YA?AVVec2d@@V0@0@Z
      a2:      	vmovaps	xmm0, xmmword ptr [rbp]
      a7:      	vmovaps	xmmword ptr [rbp - 0x20], xmm0
      ac:      	vmovaps	xmm0, xmmword ptr [rbp + 0x30]
      b1:      	lea	rax, [rbp - 0x10]
      b5:      	vmovaps	xmmword ptr [rax], xmm0
      b9:      	vmovups	ymm0, ymmword ptr [rbp - 0x20]
      be:      	vmovups	ymmword ptr [rbp - 0x60], ymm0
      c3:      	vmovups	ymmword ptr [rdi + r12], ymm0
      c9:      	add	r12, 0x20
      cd:      	dec	rsi
      d0:      	jne	0x50 <dex_pow_vector_vec2d2_independent+0x50>
      d6:      	add	rsp, 0xc8
      dd:      	pop	rbx
      de:      	pop	rdi
      df:      	pop	rsi
      e0:      	pop	r12
      e2:      	pop	r13
      e4:      	pop	r14
      e6:      	pop	r15
      e8:      	pop	rbp
      e9:      	vzeroupper
      ec:      	ret
      ed:      	nop	dword ptr [rax]
0000000000000000 <dex_pow_vector_vec2d4_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	r13
       7:      	push	r12
       9:      	push	rsi
       a:      	push	rdi
       b:      	push	rbx
       c:      	sub	rsp, 0x178
      13:      	lea	rbp, [rsp + 0x80]
      1b:      	and	rsp, -0x20
      1f:      	mov	rbx, rsp
      22:      	mov	qword ptr [rbx + 0x168], rbp
      29:      	mov	qword ptr [rbp + 0xf0], -0x2
      34:      	test	r8, r8
      37:      	je	0x134 <dex_pow_vector_vec2d4_independent+0x134>
      3d:      	mov	rsi, r8
      40:      	mov	rdi, rdx
      43:      	mov	r14, rcx
      46:      	lea	r15, [rbx + 0x120]
      4d:      	add	r14, 0x40
      51:      	xor	r12d, r12d
      54:      	lea	r13, [rbx + 0x60]
      58:      	nop	dword ptr [rax + rax]
      60:      	vmovaps	ymm0, ymmword ptr [r14 + 2*r12 - 0x40]
      67:      	vmovaps	ymm1, ymmword ptr [r14 + 2*r12 - 0x20]
      6e:      	vmovaps	ymmword ptr [rbx + 0x100], ymm1
      76:      	vmovaps	ymmword ptr [rbx + 0xe0], ymm0
      7e:      	vmovaps	ymm0, ymmword ptr [r14 + 2*r12]
      84:      	vmovaps	ymm1, ymmword ptr [r14 + 2*r12 + 0x20]
      8b:      	vmovaps	ymmword ptr [r15 + 0x20], ymm1
      91:      	vmovaps	ymmword ptr [r15], ymm0
      96:      	vmovaps	ymm0, ymmword ptr [r14 + 2*r12 - 0x40]
      9d:      	vmovaps	ymmword ptr [rbx + 0xa0], ymm0
      a5:      	vmovaps	ymm0, ymmword ptr [r14 + 2*r12]
      ab:      	vmovaps	ymmword ptr [rbx + 0x80], ymm0
      b3:      	lea	rcx, [rbx + 0xc0]
      ba:      	lea	rdx, [rbx + 0x80]
      c1:      	lea	r8, [rbx + 0xa0]
      c8:      	vzeroupper
      cb:      	call	0xd0 <dex_pow_vector_vec2d4_independent+0xd0>
		00000000000000cc:  IMAGE_REL_AMD64_REL32	??$pow@VVec4d@@@@YA?AVVec4d@@V0@0@Z
      d0:      	mov	rcx, r13
      d3:      	lea	rdx, [rbx + 0x140]
      da:      	lea	r8, [rbx + 0x100]
      e1:      	call	0xe6 <dex_pow_vector_vec2d4_independent+0xe6>
		00000000000000e2:  IMAGE_REL_AMD64_REL32	??$pow@VVec4d@@@@YA?AVVec4d@@V0@0@Z
      e6:      	vmovaps	ymm0, ymmword ptr [rbx + 0xc0]
      ee:      	vmovaps	ymmword ptr [rbx + 0x20], ymm0
      f3:      	vmovaps	ymm0, ymmword ptr [rbx + 0x60]
      f8:      	lea	rax, [rbx + 0x40]
      fc:      	vmovaps	ymmword ptr [rax], ymm0
     100:      	vmovaps	ymm0, ymmword ptr [rbx + 0x20]
     105:      	vmovaps	ymm1, ymmword ptr [rbx + 0x40]
     10a:      	vmovaps	ymmword ptr [rbx + 0xe0], ymm0
     112:      	vmovaps	ymmword ptr [rbx + 0x100], ymm1
     11a:      	vmovaps	ymmword ptr [rdi + r12 + 0x20], ymm1
     121:      	vmovaps	ymmword ptr [rdi + r12], ymm0
     127:      	add	r12, 0x40
     12b:      	dec	rsi
     12e:      	jne	0x60 <dex_pow_vector_vec2d4_independent+0x60>
     134:      	lea	rsp, [rbp + 0xf8]
     13b:      	pop	rbx
     13c:      	pop	rdi
     13d:      	pop	rsi
     13e:      	pop	r12
     140:      	pop	r13
     142:      	pop	r14
     144:      	pop	r15
     146:      	pop	rbp
     147:      	vzeroupper
     14a:      	ret
     14b:      	nop	dword ptr [rax + rax]
0000000000000000 <dex_pow_vector_vec2d8_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	r13
       7:      	push	r12
       9:      	push	rsi
       a:      	push	rdi
       b:      	push	rbx
       c:      	sub	rsp, 0x2b8
      13:      	lea	rbp, [rsp + 0x80]
      1b:      	and	rsp, -0x20
      1f:      	mov	rbx, rsp
      22:      	mov	qword ptr [rbx + 0x2a8], rbp
      29:      	mov	qword ptr [rbp + 0x230], -0x2
      34:      	test	r8, r8
      37:      	je	0x1d6 <dex_pow_vector_vec2d8_independent+0x1d6>
      3d:      	mov	rsi, r8
      40:      	mov	rdi, rdx
      43:      	mov	r14, rcx
      46:      	lea	r15, [rbx + 0x220]
      4d:      	lea	r12, [rbx + 0x60]
      51:      	sub	r14, -0x80
      55:      	xor	r13d, r13d
      58:      	nop	dword ptr [rax + rax]
      60:      	vmovaps	ymm0, ymmword ptr [r14 + 2*r13 - 0x80]
      67:      	vmovaps	ymm1, ymmword ptr [r14 + 2*r13 - 0x60]
      6e:      	vmovaps	ymm2, ymmword ptr [r14 + 2*r13 - 0x40]
      75:      	vmovaps	ymm3, ymmword ptr [r14 + 2*r13 - 0x20]
      7c:      	vmovaps	ymmword ptr [rbx + 0x200], ymm3
      84:      	vmovaps	ymmword ptr [rbx + 0x1e0], ymm2
      8c:      	vmovaps	ymmword ptr [rbx + 0x1c0], ymm1
      94:      	vmovaps	ymmword ptr [rbx + 0x1a0], ymm0
      9c:      	vmovaps	ymm0, ymmword ptr [r14 + 2*r13]
      a2:      	vmovaps	ymm1, ymmword ptr [r14 + 2*r13 + 0x20]
      a9:      	vmovaps	ymm2, ymmword ptr [r14 + 2*r13 + 0x40]
      b0:      	vmovaps	ymm3, ymmword ptr [r14 + 2*r13 + 0x60]
      b7:      	vmovaps	ymmword ptr [r15 + 0x60], ymm3
      bd:      	vmovaps	ymmword ptr [r15 + 0x40], ymm2
      c3:      	vmovaps	ymmword ptr [r15 + 0x20], ymm1
      c9:      	vmovaps	ymmword ptr [r15], ymm0
      ce:      	vmovaps	ymm0, ymmword ptr [r14 + 2*r13 - 0x80]
      d5:      	vmovaps	ymm1, ymmword ptr [r14 + 2*r13 - 0x60]
      dc:      	vmovaps	ymmword ptr [rbx + 0x120], ymm0
      e4:      	vmovaps	ymmword ptr [rbx + 0x140], ymm1
      ec:      	vmovaps	ymm0, ymmword ptr [r14 + 2*r13]
      f2:      	vmovaps	ymm1, ymmword ptr [r14 + 2*r13 + 0x20]
      f9:      	vmovaps	ymmword ptr [rbx + 0xe0], ymm0
     101:      	vmovaps	ymmword ptr [rbx + 0x100], ymm1
     109:      	lea	rcx, [rbx + 0x160]
     110:      	lea	rdx, [rbx + 0xe0]
     117:      	lea	r8, [rbx + 0x120]
     11e:      	vzeroupper
     121:      	call	0x126 <dex_pow_vector_vec2d8_independent+0x126>
		0000000000000122:  IMAGE_REL_AMD64_REL32	??$pow@VVec8d@@@@YA?AVVec8d@@V0@0@Z
     126:      	lea	rcx, [rbx + 0xa0]
     12d:      	lea	rdx, [rbx + 0x260]
     134:      	lea	r8, [rbx + 0x1e0]
     13b:      	call	0x140 <dex_pow_vector_vec2d8_independent+0x140>
		000000000000013c:  IMAGE_REL_AMD64_REL32	??$pow@VVec8d@@@@YA?AVVec8d@@V0@0@Z
     140:      	vmovaps	ymm0, ymmword ptr [rbx + 0x160]
     148:      	vmovaps	ymm1, ymmword ptr [rbx + 0x180]
     150:      	vmovaps	ymmword ptr [rbx + 0x40], ymm1
     155:      	vmovaps	ymmword ptr [rbx + 0x20], ymm0
     15a:      	vmovaps	ymm0, ymmword ptr [rbx + 0xa0]
     162:      	vmovaps	ymm1, ymmword ptr [rbx + 0xc0]
     16a:      	vmovaps	ymmword ptr [r12 + 0x20], ymm1
     171:      	vmovaps	ymmword ptr [r12], ymm0
     177:      	vmovaps	ymm0, ymmword ptr [rbx + 0x20]
     17c:      	vmovaps	ymm1, ymmword ptr [rbx + 0x40]
     181:      	vmovaps	ymm2, ymmword ptr [rbx + 0x60]
     186:      	vmovaps	ymm3, ymmword ptr [rbx + 0x80]
     18e:      	vmovaps	ymmword ptr [rbx + 0x1a0], ymm0
     196:      	vmovaps	ymmword ptr [rbx + 0x1c0], ymm1
     19e:      	vmovaps	ymmword ptr [rbx + 0x1e0], ymm2
     1a6:      	vmovaps	ymmword ptr [rbx + 0x200], ymm3
     1ae:      	vmovaps	ymmword ptr [rdi + r13 + 0x60], ymm3
     1b5:      	vmovaps	ymmword ptr [rdi + r13 + 0x40], ymm2
     1bc:      	vmovaps	ymmword ptr [rdi + r13 + 0x20], ymm1
     1c3:      	vmovaps	ymmword ptr [rdi + r13], ymm0
     1c9:      	sub	r13, -0x80
     1cd:      	dec	rsi
     1d0:      	jne	0x60 <dex_pow_vector_vec2d8_independent+0x60>
     1d6:      	lea	rsp, [rbp + 0x238]
     1dd:      	pop	rbx
     1de:      	pop	rdi
     1df:      	pop	rsi
     1e0:      	pop	r12
     1e2:      	pop	r13
     1e4:      	pop	r14
     1e6:      	pop	r15
     1e8:      	pop	rbp
     1e9:      	vzeroupper
     1ec:      	ret
     1ed:      	nop	dword ptr [rax]
0000000000000000 <dex_pow_vector_vec2d_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x68
       d:      	vmovapd	xmmword ptr [rsp + 0x50], xmm9
      13:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      19:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      1f:      	vmovapd	xmmword ptr [rsp + 0x20], xmm6
      25:      	mov	rsi, rdx
      28:      	test	r8, r8
      2b:      	je	0x4c <dex_pow_vector_vec2d_dependent+0x4c>
      2d:      	cmp	r8, 0x1
      31:      	jne	0x59 <dex_pow_vector_vec2d_dependent+0x59>
      33:      	vmovsd	xmm2, qword ptr [rip]   # 0x3b <dex_pow_vector_vec2d_dependent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      3b:      	xor	edi, edi
      3d:      	test	r8b, 0x1
      41:      	jne	0x10c <dex_pow_vector_vec2d_dependent+0x10c>
      47:      	jmp	0x13d <dex_pow_vector_vec2d_dependent+0x13d>
      4c:      	vxorps	xmm0, xmm0, xmm0
      50:      	vxorpd	xmm6, xmm6, xmm6
      54:      	jmp	0x13d <dex_pow_vector_vec2d_dependent+0x13d>
      59:      	mov	rbx, r8
      5c:      	mov	r15, r8
      5f:      	and	r15, -0x2
      63:      	mov	r14, rcx
      66:      	lea	r12, [rcx + 0x38]
      6a:      	vmovsd	xmm6, qword ptr [rip]   # 0x72 <dex_pow_vector_vec2d_dependent+0x72>
		000000000000006e:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      72:      	xor	edi, edi
      74:      	vmovsd	xmm9, qword ptr [rip]   # 0x7c <dex_pow_vector_vec2d_dependent+0x7c>
		0000000000000078:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      7c:      	nop	dword ptr [rax]
      80:      	vmovsd	xmm1, qword ptr [r12 - 0x38]
      87:      	vmovsd	xmm7, qword ptr [r12 - 0x30]
      8e:      	vmovsd	xmm8, qword ptr [r12 - 0x20]
      95:      	vmulsd	xmm0, xmm9, xmm6
      99:      	vaddsd	xmm0, xmm0, qword ptr [r12 - 0x28]
      a0:      	call	0xa5 <dex_pow_vector_vec2d_dependent+0xa5>
		00000000000000a1:  IMAGE_REL_AMD64_REL32	pow
      a5:      	vmovapd	xmm6, xmm0
      a9:      	vmovaps	xmm0, xmm8
      ad:      	vmovaps	xmm1, xmm7
      b1:      	call	0xb6 <dex_pow_vector_vec2d_dependent+0xb6>
		00000000000000b2:  IMAGE_REL_AMD64_REL32	pow
      b6:      	vmovsd	xmm1, qword ptr [r12 - 0x18]
      bd:      	vmovsd	xmm7, qword ptr [r12 - 0x10]
      c4:      	vmovsd	xmm8, qword ptr [r12]
      ca:      	vmulsd	xmm0, xmm9, xmm6
      ce:      	vaddsd	xmm0, xmm0, qword ptr [r12 - 0x8]
      d5:      	call	0xda <dex_pow_vector_vec2d_dependent+0xda>
		00000000000000d6:  IMAGE_REL_AMD64_REL32	pow
      da:      	vmovapd	xmm6, xmm0
      de:      	vmovaps	xmm0, xmm8
      e2:      	vmovaps	xmm1, xmm7
      e6:      	call	0xeb <dex_pow_vector_vec2d_dependent+0xeb>
		00000000000000e7:  IMAGE_REL_AMD64_REL32	pow
      eb:      	add	rdi, 0x2
      ef:      	add	r12, 0x40
      f3:      	cmp	r15, rdi
      f6:      	jne	0x80 <dex_pow_vector_vec2d_dependent+0x80>
      f8:      	vmulsd	xmm2, xmm6, qword ptr [rip] # 0x100 <dex_pow_vector_vec2d_dependent+0x100>
		00000000000000fc:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
     100:      	mov	rcx, r14
     103:      	mov	r8, rbx
     106:      	test	r8b, 0x1
     10a:      	je	0x13d <dex_pow_vector_vec2d_dependent+0x13d>
     10c:      	shl	rdi, 0x5
     110:      	vmovsd	xmm1, qword ptr [rcx + rdi]
     115:      	vmovsd	xmm7, qword ptr [rcx + rdi + 0x8]
     11b:      	vmovsd	xmm8, qword ptr [rcx + rdi + 0x18]
     121:      	vaddsd	xmm0, xmm2, qword ptr [rcx + rdi + 0x10]
     127:      	call	0x12c <dex_pow_vector_vec2d_dependent+0x12c>
		0000000000000128:  IMAGE_REL_AMD64_REL32	pow
     12c:      	vmovapd	xmm6, xmm0
     130:      	vmovaps	xmm0, xmm8
     134:      	vmovaps	xmm1, xmm7
     138:      	call	0x13d <dex_pow_vector_vec2d_dependent+0x13d>
		0000000000000139:  IMAGE_REL_AMD64_REL32	pow
     13d:      	vmovsd	qword ptr [rsi], xmm6
     141:      	vmovsd	qword ptr [rsi + 0x8], xmm0
     146:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     14c:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     152:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     158:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     15e:      	add	rsp, 0x68
     162:      	pop	rbx
     163:      	pop	rdi
     164:      	pop	rsi
     165:      	pop	r12
     167:      	pop	r14
     169:      	pop	r15
     16b:      	ret
0000000000000000 <dex_pow_vector_vec2d_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x58
       d:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      13:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      19:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      1f:      	test	r8, r8
      22:      	je	0x129 <dex_pow_vector_vec2d_independent+0x129>
      28:      	mov	rbx, r8
      2b:      	mov	rsi, rdx
      2e:      	mov	rdi, rcx
      31:      	cmp	r8, 0x1
      35:      	jne	0x3f <dex_pow_vector_vec2d_independent+0x3f>
      37:      	xor	r14d, r14d
      3a:      	jmp	0xdf <dex_pow_vector_vec2d_independent+0xdf>
      3f:      	mov	r15, rbx
      42:      	and	r15, -0x2
      46:      	mov	r12d, 0x18
      4c:      	xor	r14d, r14d
      4f:      	nop
      50:      	vmovsd	xmm1, qword ptr [rdi + 2*r12 - 0x30]
      57:      	vmovsd	xmm6, qword ptr [rdi + 2*r12 - 0x28]
      5e:      	vmovsd	xmm0, qword ptr [rdi + 2*r12 - 0x20]
      65:      	vmovsd	xmm7, qword ptr [rdi + 2*r12 - 0x18]
      6c:      	call	0x71 <dex_pow_vector_vec2d_independent+0x71>
		000000000000006d:  IMAGE_REL_AMD64_REL32	pow
      71:      	vmovaps	xmm8, xmm0
      75:      	vmovaps	xmm0, xmm7
      79:      	vmovaps	xmm1, xmm6
      7d:      	call	0x82 <dex_pow_vector_vec2d_independent+0x82>
		000000000000007e:  IMAGE_REL_AMD64_REL32	pow
      82:      	vmovsd	qword ptr [rsi + r12 - 0x18], xmm8
      89:      	vmovsd	qword ptr [rsi + r12 - 0x10], xmm0
      90:      	vmovsd	xmm1, qword ptr [rdi + 2*r12 - 0x10]
      97:      	vmovsd	xmm6, qword ptr [rdi + 2*r12 - 0x8]
      9e:      	vmovsd	xmm0, qword ptr [rdi + 2*r12]
      a4:      	vmovsd	xmm7, qword ptr [rdi + 2*r12 + 0x8]
      ab:      	call	0xb0 <dex_pow_vector_vec2d_independent+0xb0>
		00000000000000ac:  IMAGE_REL_AMD64_REL32	pow
      b0:      	vmovaps	xmm8, xmm0
      b4:      	vmovaps	xmm0, xmm7
      b8:      	vmovaps	xmm1, xmm6
      bc:      	call	0xc1 <dex_pow_vector_vec2d_independent+0xc1>
		00000000000000bd:  IMAGE_REL_AMD64_REL32	pow
      c1:      	vmovsd	qword ptr [rsi + r12 - 0x8], xmm8
      c8:      	vmovsd	qword ptr [rsi + r12], xmm0
      ce:      	add	r14, 0x2
      d2:      	add	r12, 0x20
      d6:      	cmp	r15, r14
      d9:      	jne	0x50 <dex_pow_vector_vec2d_independent+0x50>
      df:      	test	bl, 0x1
      e2:      	je	0x129 <dex_pow_vector_vec2d_independent+0x129>
      e4:      	mov	rax, r14
      e7:      	shl	rax, 0x5
      eb:      	vmovsd	xmm1, qword ptr [rdi + rax]
      f0:      	vmovsd	xmm6, qword ptr [rdi + rax + 0x8]
      f6:      	vmovsd	xmm0, qword ptr [rdi + rax + 0x10]
      fc:      	vmovsd	xmm7, qword ptr [rdi + rax + 0x18]
     102:      	call	0x107 <dex_pow_vector_vec2d_independent+0x107>
		0000000000000103:  IMAGE_REL_AMD64_REL32	pow
     107:      	vmovaps	xmm8, xmm0
     10b:      	vmovaps	xmm0, xmm7
     10f:      	vmovaps	xmm1, xmm6
     113:      	call	0x118 <dex_pow_vector_vec2d_independent+0x118>
		0000000000000114:  IMAGE_REL_AMD64_REL32	pow
     118:      	shl	r14, 0x4
     11c:      	vmovsd	qword ptr [rsi + r14], xmm8
     122:      	vmovsd	qword ptr [rsi + r14 + 0x8], xmm0
     129:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     12f:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     135:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     13b:      	add	rsp, 0x58
     13f:      	pop	rbx
     140:      	pop	rdi
     141:      	pop	rsi
     142:      	pop	r12
     144:      	pop	r14
     146:      	pop	r15
     148:      	ret
0000000000000000 <dex_pow_vector_vec2f4_independent>:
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
      26:      	je	0xd6 <dex_pow_vector_vec2f4_independent+0xd6>
      2c:      	mov	rsi, r8
      2f:      	mov	rdi, rdx
      32:      	mov	rbx, rcx
      35:      	add	rbx, 0x20
      39:      	xor	r12d, r12d
      3c:      	lea	r13, [rbp + 0x20]
      40:      	lea	r14, [rbp + 0x10]
      44:      	lea	r15, [rbp + 0x30]
      48:      	nop	dword ptr [rax + rax]
      50:      	vmovups	ymm0, ymmword ptr [rbx + 2*r12 - 0x20]
      57:      	vmovups	ymmword ptr [rbp - 0x60], ymm0
      5c:      	vmovups	ymm0, ymmword ptr [rbx + 2*r12]
      62:      	lea	rax, [rbp - 0x40]
      66:      	vmovups	ymmword ptr [rax], ymm0
      6a:      	vmovaps	xmm0, xmmword ptr [rbx + 2*r12 - 0x20]
      71:      	vmovaps	xmmword ptr [rbp + 0x10], xmm0
      76:      	vmovaps	xmm0, xmmword ptr [rbx + 2*r12]
      7c:      	vmovaps	xmmword ptr [rbp + 0x20], xmm0
      81:      	mov	rcx, rbp
      84:      	mov	rdx, r13
      87:      	mov	r8, r14
      8a:      	vzeroupper
      8d:      	call	0x92 <dex_pow_vector_vec2f4_independent+0x92>
		000000000000008e:  IMAGE_REL_AMD64_REL32	??$pow@VVec4f@@@@YA?AVVec4f@@V0@0@Z
      92:      	mov	rcx, r15
      95:      	lea	rdx, [rbp - 0x30]
      99:      	lea	r8, [rbp - 0x50]
      9d:      	call	0xa2 <dex_pow_vector_vec2f4_independent+0xa2>
		000000000000009e:  IMAGE_REL_AMD64_REL32	??$pow@VVec4f@@@@YA?AVVec4f@@V0@0@Z
      a2:      	vmovaps	xmm0, xmmword ptr [rbp]
      a7:      	vmovaps	xmmword ptr [rbp - 0x20], xmm0
      ac:      	vmovaps	xmm0, xmmword ptr [rbp + 0x30]
      b1:      	lea	rax, [rbp - 0x10]
      b5:      	vmovaps	xmmword ptr [rax], xmm0
      b9:      	vmovups	ymm0, ymmword ptr [rbp - 0x20]
      be:      	vmovups	ymmword ptr [rbp - 0x60], ymm0
      c3:      	vmovups	ymmword ptr [rdi + r12], ymm0
      c9:      	add	r12, 0x20
      cd:      	dec	rsi
      d0:      	jne	0x50 <dex_pow_vector_vec2f4_independent+0x50>
      d6:      	add	rsp, 0xc8
      dd:      	pop	rbx
      de:      	pop	rdi
      df:      	pop	rsi
      e0:      	pop	r12
      e2:      	pop	r13
      e4:      	pop	r14
      e6:      	pop	r15
      e8:      	pop	rbp
      e9:      	vzeroupper
      ec:      	ret
      ed:      	nop	dword ptr [rax]
0000000000000000 <dex_pow_vector_vec2f8_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	r13
       7:      	push	r12
       9:      	push	rsi
       a:      	push	rdi
       b:      	push	rbx
       c:      	sub	rsp, 0x178
      13:      	lea	rbp, [rsp + 0x80]
      1b:      	and	rsp, -0x20
      1f:      	mov	rbx, rsp
      22:      	mov	qword ptr [rbx + 0x168], rbp
      29:      	mov	qword ptr [rbp + 0xf0], -0x2
      34:      	test	r8, r8
      37:      	je	0x134 <dex_pow_vector_vec2f8_independent+0x134>
      3d:      	mov	rsi, r8
      40:      	mov	rdi, rdx
      43:      	mov	r14, rcx
      46:      	lea	r15, [rbx + 0x120]
      4d:      	add	r14, 0x40
      51:      	xor	r12d, r12d
      54:      	lea	r13, [rbx + 0x60]
      58:      	nop	dword ptr [rax + rax]
      60:      	vmovaps	ymm0, ymmword ptr [r14 + 2*r12 - 0x40]
      67:      	vmovaps	ymm1, ymmword ptr [r14 + 2*r12 - 0x20]
      6e:      	vmovaps	ymmword ptr [rbx + 0x100], ymm1
      76:      	vmovaps	ymmword ptr [rbx + 0xe0], ymm0
      7e:      	vmovaps	ymm0, ymmword ptr [r14 + 2*r12]
      84:      	vmovaps	ymm1, ymmword ptr [r14 + 2*r12 + 0x20]
      8b:      	vmovaps	ymmword ptr [r15 + 0x20], ymm1
      91:      	vmovaps	ymmword ptr [r15], ymm0
      96:      	vmovaps	ymm0, ymmword ptr [r14 + 2*r12 - 0x40]
      9d:      	vmovaps	ymmword ptr [rbx + 0xa0], ymm0
      a5:      	vmovaps	ymm0, ymmword ptr [r14 + 2*r12]
      ab:      	vmovaps	ymmword ptr [rbx + 0x80], ymm0
      b3:      	lea	rcx, [rbx + 0xc0]
      ba:      	lea	rdx, [rbx + 0x80]
      c1:      	lea	r8, [rbx + 0xa0]
      c8:      	vzeroupper
      cb:      	call	0xd0 <dex_pow_vector_vec2f8_independent+0xd0>
		00000000000000cc:  IMAGE_REL_AMD64_REL32	??$pow@VVec8f@@@@YA?AVVec8f@@V0@0@Z
      d0:      	mov	rcx, r13
      d3:      	lea	rdx, [rbx + 0x140]
      da:      	lea	r8, [rbx + 0x100]
      e1:      	call	0xe6 <dex_pow_vector_vec2f8_independent+0xe6>
		00000000000000e2:  IMAGE_REL_AMD64_REL32	??$pow@VVec8f@@@@YA?AVVec8f@@V0@0@Z
      e6:      	vmovaps	ymm0, ymmword ptr [rbx + 0xc0]
      ee:      	vmovaps	ymmword ptr [rbx + 0x20], ymm0
      f3:      	vmovaps	ymm0, ymmword ptr [rbx + 0x60]
      f8:      	lea	rax, [rbx + 0x40]
      fc:      	vmovaps	ymmword ptr [rax], ymm0
     100:      	vmovaps	ymm0, ymmword ptr [rbx + 0x20]
     105:      	vmovaps	ymm1, ymmword ptr [rbx + 0x40]
     10a:      	vmovaps	ymmword ptr [rbx + 0xe0], ymm0
     112:      	vmovaps	ymmword ptr [rbx + 0x100], ymm1
     11a:      	vmovaps	ymmword ptr [rdi + r12 + 0x20], ymm1
     121:      	vmovaps	ymmword ptr [rdi + r12], ymm0
     127:      	add	r12, 0x40
     12b:      	dec	rsi
     12e:      	jne	0x60 <dex_pow_vector_vec2f8_independent+0x60>
     134:      	lea	rsp, [rbp + 0xf8]
     13b:      	pop	rbx
     13c:      	pop	rdi
     13d:      	pop	rsi
     13e:      	pop	r12
     140:      	pop	r13
     142:      	pop	r14
     144:      	pop	r15
     146:      	pop	rbp
     147:      	vzeroupper
     14a:      	ret
     14b:      	nop	dword ptr [rax + rax]
0000000000000000 <dex_pow_vector_vec2f_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbx
       b:      	sub	rsp, 0x60
       f:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      15:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      1b:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      21:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      27:      	mov	rsi, rdx
      2a:      	test	r8, r8
      2d:      	je	0x4e <dex_pow_vector_vec2f_dependent+0x4e>
      2f:      	cmp	r8, 0x1
      33:      	jne	0x5b <dex_pow_vector_vec2f_dependent+0x5b>
      35:      	vmovss	xmm2, dword ptr [rip]   # 0x3d <dex_pow_vector_vec2f_dependent+0x3d>
		0000000000000039:  IMAGE_REL_AMD64_REL32	__real@3b800000
      3d:      	xor	edi, edi
      3f:      	test	r8b, 0x1
      43:      	jne	0x114 <dex_pow_vector_vec2f_dependent+0x114>
      49:      	jmp	0x146 <dex_pow_vector_vec2f_dependent+0x146>
      4e:      	vxorps	xmm6, xmm6, xmm6
      52:      	vxorps	xmm0, xmm0, xmm0
      56:      	jmp	0x146 <dex_pow_vector_vec2f_dependent+0x146>
      5b:      	mov	rbx, r8
      5e:      	mov	r15, r8
      61:      	and	r15, -0x2
      65:      	mov	r14, rcx
      68:      	lea	r12, [rcx + 0x1c]
      6c:      	vmovss	xmm6, dword ptr [rip]   # 0x74 <dex_pow_vector_vec2f_dependent+0x74>
		0000000000000070:  IMAGE_REL_AMD64_REL32	__real@3e800000
      74:      	xor	edi, edi
      76:      	vmovss	xmm9, dword ptr [rip]   # 0x7e <dex_pow_vector_vec2f_dependent+0x7e>
		000000000000007a:  IMAGE_REL_AMD64_REL32	__real@3c800000
      7e:      	mov	r13, qword ptr [rip]    # 0x85 <dex_pow_vector_vec2f_dependent+0x85>
		0000000000000081:  IMAGE_REL_AMD64_REL32	__imp_powf
      85:      	nop	word ptr cs:[rax + rax]
      90:      	vmovss	xmm1, dword ptr [r12 - 0x1c]
      97:      	vmovss	xmm7, dword ptr [r12 - 0x18]
      9e:      	vmovss	xmm8, dword ptr [r12 - 0x10]
      a5:      	vmulss	xmm0, xmm9, xmm6
      a9:      	vaddss	xmm0, xmm0, dword ptr [r12 - 0x14]
      b0:      	call	r13
      b3:      	vmovaps	xmm6, xmm0
      b7:      	vmovaps	xmm0, xmm8
      bb:      	vmovaps	xmm1, xmm7
      bf:      	call	r13
      c2:      	vmovss	xmm1, dword ptr [r12 - 0xc]
      c9:      	vmovss	xmm7, dword ptr [r12 - 0x8]
      d0:      	vmovss	xmm8, dword ptr [r12]
      d6:      	vmulss	xmm0, xmm9, xmm6
      da:      	vaddss	xmm0, xmm0, dword ptr [r12 - 0x4]
      e1:      	call	r13
      e4:      	vmovaps	xmm6, xmm0
      e8:      	vmovaps	xmm0, xmm8
      ec:      	vmovaps	xmm1, xmm7
      f0:      	call	r13
      f3:      	add	rdi, 0x2
      f7:      	add	r12, 0x20
      fb:      	cmp	r15, rdi
      fe:      	jne	0x90 <dex_pow_vector_vec2f_dependent+0x90>
     100:      	vmulss	xmm2, xmm6, dword ptr [rip] # 0x108 <dex_pow_vector_vec2f_dependent+0x108>
		0000000000000104:  IMAGE_REL_AMD64_REL32	__real@3c800000
     108:      	mov	rcx, r14
     10b:      	mov	r8, rbx
     10e:      	test	r8b, 0x1
     112:      	je	0x146 <dex_pow_vector_vec2f_dependent+0x146>
     114:      	shl	rdi, 0x4
     118:      	vmovss	xmm1, dword ptr [rcx + rdi]
     11d:      	vmovss	xmm7, dword ptr [rcx + rdi + 0x4]
     123:      	vmovss	xmm8, dword ptr [rcx + rdi + 0xc]
     129:      	vaddss	xmm0, xmm2, dword ptr [rcx + rdi + 0x8]
     12f:      	mov	rdi, qword ptr [rip]    # 0x136 <dex_pow_vector_vec2f_dependent+0x136>
		0000000000000132:  IMAGE_REL_AMD64_REL32	__imp_powf
     136:      	call	rdi
     138:      	vmovaps	xmm6, xmm0
     13c:      	vmovaps	xmm0, xmm8
     140:      	vmovaps	xmm1, xmm7
     144:      	call	rdi
     146:      	vmovss	dword ptr [rsi], xmm6
     14a:      	vmovss	dword ptr [rsi + 0x4], xmm0
     14f:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     155:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     15b:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     161:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     167:      	add	rsp, 0x60
     16b:      	pop	rbx
     16c:      	pop	rdi
     16d:      	pop	rsi
     16e:      	pop	r12
     170:      	pop	r13
     172:      	pop	r14
     174:      	pop	r15
     176:      	ret
0000000000000000 <dex_pow_vector_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbx
       b:      	sub	rsp, 0x50
       f:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      15:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      1b:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      21:      	test	r8, r8
      24:      	je	0x12e <dex_pow_vector_vec2f_independent+0x12e>
      2a:      	mov	rbx, r8
      2d:      	mov	rsi, rdx
      30:      	mov	rdi, rcx
      33:      	cmp	r8, 0x1
      37:      	jne	0x41 <dex_pow_vector_vec2f_independent+0x41>
      39:      	xor	r14d, r14d
      3c:      	jmp	0xe7 <dex_pow_vector_vec2f_independent+0xe7>
      41:      	mov	r15, rbx
      44:      	and	r15, -0x2
      48:      	lea	r12, [rdi + 0x1c]
      4c:      	xor	r14d, r14d
      4f:      	mov	r13, qword ptr [rip]    # 0x56 <dex_pow_vector_vec2f_independent+0x56>
		0000000000000052:  IMAGE_REL_AMD64_REL32	__imp_powf
      56:      	nop	word ptr cs:[rax + rax]
      60:      	vmovss	xmm1, dword ptr [r12 - 0x1c]
      67:      	vmovss	xmm6, dword ptr [r12 - 0x18]
      6e:      	vmovss	xmm0, dword ptr [r12 - 0x14]
      75:      	vmovss	xmm7, dword ptr [r12 - 0x10]
      7c:      	call	r13
      7f:      	vmovaps	xmm8, xmm0
      83:      	vmovaps	xmm0, xmm7
      87:      	vmovaps	xmm1, xmm6
      8b:      	call	r13
      8e:      	vmovss	dword ptr [rsi + 8*r14], xmm8
      94:      	vmovss	dword ptr [rsi + 8*r14 + 0x4], xmm0
      9b:      	vmovss	xmm1, dword ptr [r12 - 0xc]
      a2:      	vmovss	xmm6, dword ptr [r12 - 0x8]
      a9:      	vmovss	xmm0, dword ptr [r12 - 0x4]
      b0:      	vmovss	xmm7, dword ptr [r12]
      b6:      	call	r13
      b9:      	vmovaps	xmm8, xmm0
      bd:      	vmovaps	xmm0, xmm7
      c1:      	vmovaps	xmm1, xmm6
      c5:      	call	r13
      c8:      	vmovss	dword ptr [rsi + 8*r14 + 0x8], xmm8
      cf:      	vmovss	dword ptr [rsi + 8*r14 + 0xc], xmm0
      d6:      	add	r14, 0x2
      da:      	add	r12, 0x20
      de:      	cmp	r15, r14
      e1:      	jne	0x60 <dex_pow_vector_vec2f_independent+0x60>
      e7:      	test	bl, 0x1
      ea:      	je	0x12e <dex_pow_vector_vec2f_independent+0x12e>
      ec:      	mov	rax, r14
      ef:      	shl	rax, 0x4
      f3:      	vmovss	xmm1, dword ptr [rdi + rax]
      f8:      	vmovss	xmm6, dword ptr [rdi + rax + 0x4]
      fe:      	vmovss	xmm0, dword ptr [rdi + rax + 0x8]
     104:      	vmovss	xmm7, dword ptr [rdi + rax + 0xc]
     10a:      	mov	rdi, qword ptr [rip]    # 0x111 <dex_pow_vector_vec2f_independent+0x111>
		000000000000010d:  IMAGE_REL_AMD64_REL32	__imp_powf
     111:      	call	rdi
     113:      	vmovaps	xmm8, xmm0
     117:      	vmovaps	xmm0, xmm7
     11b:      	vmovaps	xmm1, xmm6
     11f:      	call	rdi
     121:      	vmovss	dword ptr [rsi + 8*r14], xmm8
     127:      	vmovss	dword ptr [rsi + 8*r14 + 0x4], xmm0
     12e:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     134:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     13a:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     140:      	add	rsp, 0x50
     144:      	pop	rbx
     145:      	pop	rdi
     146:      	pop	rsi
     147:      	pop	r12
     149:      	pop	r13
     14b:      	pop	r14
     14d:      	pop	r15
     14f:      	ret
0000000000000000 <dex_select_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0xde <dex_select_vec2d2_independent+0xde>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_select_vec2d2_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x9d <dex_select_vec2d2_independent+0x9d>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	lea	r10, [rcx + 0x90]
      24:      	lea	r11, [rdx + 0x30]
      28:      	xor	eax, eax
      2a:      	nop	word ptr [rax + rax]
      30:      	vmovapd	xmm0, xmmword ptr [r10 - 0x90]
      39:      	vmovapd	xmm1, xmmword ptr [r10 - 0x80]
      3f:      	vblendvpd	xmm1, xmm1, xmmword ptr [r10 - 0x60], xmm0
      46:      	vmovapd	xmm2, xmmword ptr [r10 - 0x70]
      4c:      	vblendvpd	xmm0, xmm2, xmmword ptr [r10 - 0x50], xmm0
      53:      	vmovapd	xmmword ptr [r11 - 0x30], xmm1
      59:      	vmovapd	xmmword ptr [r11 - 0x20], xmm0
      5f:      	vmovapd	xmm0, xmmword ptr [r10 - 0x40]
      65:      	vmovapd	xmm1, xmmword ptr [r10 - 0x30]
      6b:      	vblendvpd	xmm1, xmm1, xmmword ptr [r10 - 0x10], xmm0
      72:      	vmovapd	xmm2, xmmword ptr [r10 - 0x20]
      78:      	vblendvpd	xmm0, xmm2, xmmword ptr [r10], xmm0
      7e:      	vmovapd	xmmword ptr [r11 - 0x10], xmm1
      84:      	vmovapd	xmmword ptr [r11], xmm0
      89:      	add	rax, 0x2
      8d:      	add	r10, 0xa0
      94:      	add	r11, 0x40
      98:      	cmp	r9, rax
      9b:      	jne	0x30 <dex_select_vec2d2_independent+0x30>
      9d:      	test	r8b, 0x1
      a1:      	je	0xde <dex_select_vec2d2_independent+0xde>
      a3:      	lea	r8, [rax + 4*rax]
      a7:      	shl	r8, 0x4
      ab:      	vmovapd	xmm0, xmmword ptr [rcx + r8]
      b1:      	vmovapd	xmm1, xmmword ptr [rcx + r8 + 0x10]
      b8:      	vblendvpd	xmm1, xmm1, xmmword ptr [rcx + r8 + 0x30], xmm0
      c0:      	vmovapd	xmm2, xmmword ptr [rcx + r8 + 0x20]
      c7:      	vblendvpd	xmm0, xmm2, xmmword ptr [rcx + r8 + 0x40], xmm0
      cf:      	shl	rax, 0x5
      d3:      	vmovapd	xmmword ptr [rdx + rax], xmm1
      d8:      	vmovapd	xmmword ptr [rdx + rax + 0x10], xmm0
      de:      	ret
0000000000000000 <dex_select_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0xed <dex_select_vec2d4_independent+0xed>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_select_vec2d4_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0xa9 <dex_select_vec2d4_independent+0xa9>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	lea	r10, [rcx + 0x120]
      24:      	lea	r11, [rdx + 0x60]
      28:      	xor	eax, eax
      2a:      	nop	word ptr [rax + rax]
      30:      	vmovapd	ymm0, ymmword ptr [r10 - 0x120]
      39:      	vmovapd	ymm1, ymmword ptr [r10 - 0x100]
      42:      	vblendvpd	ymm1, ymm1, ymmword ptr [r10 - 0xc0], ymm0
      4c:      	vmovapd	ymm2, ymmword ptr [r10 - 0xe0]
      55:      	vblendvpd	ymm0, ymm2, ymmword ptr [r10 - 0xa0], ymm0
      5f:      	vmovapd	ymmword ptr [r11 - 0x60], ymm1
      65:      	vmovapd	ymmword ptr [r11 - 0x40], ymm0
      6b:      	vmovapd	ymm0, ymmword ptr [r10 - 0x80]
      71:      	vmovapd	ymm1, ymmword ptr [r10 - 0x60]
      77:      	vblendvpd	ymm1, ymm1, ymmword ptr [r10 - 0x20], ymm0
      7e:      	vmovapd	ymm2, ymmword ptr [r10 - 0x40]
      84:      	vblendvpd	ymm0, ymm2, ymmword ptr [r10], ymm0
      8a:      	vmovapd	ymmword ptr [r11 - 0x20], ymm1
      90:      	vmovapd	ymmword ptr [r11], ymm0
      95:      	add	rax, 0x2
      99:      	add	r10, 0x140
      a0:      	sub	r11, -0x80
      a4:      	cmp	r9, rax
      a7:      	jne	0x30 <dex_select_vec2d4_independent+0x30>
      a9:      	test	r8b, 0x1
      ad:      	je	0xed <dex_select_vec2d4_independent+0xed>
      af:      	lea	r8, [rax + 4*rax]
      b3:      	shl	r8, 0x5
      b7:      	vmovapd	ymm0, ymmword ptr [rcx + r8]
      bd:      	vmovapd	ymm1, ymmword ptr [rcx + r8 + 0x20]
      c4:      	vblendvpd	ymm1, ymm1, ymmword ptr [rcx + r8 + 0x60], ymm0
      cc:      	vmovapd	ymm2, ymmword ptr [rcx + r8 + 0x40]
      d3:      	vblendvpd	ymm0, ymm2, ymmword ptr [rcx + r8 + 0x80], ymm0
      de:      	shl	rax, 0x6
      e2:      	vmovapd	ymmword ptr [rdx + rax], ymm1
      e7:      	vmovapd	ymmword ptr [rdx + rax + 0x20], ymm0
      ed:      	vzeroupper
      f0:      	ret
0000000000000000 <dex_select_vec2d8_independent>:
       0:      	test	r8, r8
       3:      	je	0x7b <dex_select_vec2d8_independent+0x7b>
       5:      	add	rcx, 0x120
       c:      	add	rdx, 0x60
      10:      	vmovapd	ymm0, ymmword ptr [rcx - 0x120]
      18:      	vmovapd	ymm1, ymmword ptr [rcx - 0x100]
      20:      	vmovapd	ymm2, ymmword ptr [rcx - 0xc0]
      28:      	vblendvpd	ymm2, ymm2, ymmword ptr [rcx - 0x40], ymm1
      2f:      	vmovapd	ymm3, ymmword ptr [rcx - 0xe0]
      37:      	vblendvpd	ymm3, ymm3, ymmword ptr [rcx - 0x60], ymm0
      3e:      	vmovapd	ymm4, ymmword ptr [rcx - 0x80]
      43:      	vblendvpd	ymm1, ymm4, ymmword ptr [rcx], ymm1
      49:      	vmovapd	ymm4, ymmword ptr [rcx - 0xa0]
      51:      	vblendvpd	ymm0, ymm4, ymmword ptr [rcx - 0x20], ymm0
      58:      	vmovapd	ymmword ptr [rdx - 0x60], ymm3
      5d:      	vmovapd	ymmword ptr [rdx - 0x40], ymm2
      62:      	vmovapd	ymmword ptr [rdx - 0x20], ymm0
      67:      	vmovapd	ymmword ptr [rdx], ymm1
      6b:      	add	rcx, 0x140
      72:      	sub	rdx, -0x80
      76:      	dec	r8
      79:      	jne	0x10 <dex_select_vec2d8_independent+0x10>
      7b:      	vzeroupper
      7e:      	ret
0000000000000000 <dex_select_vec2d_independent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	test	r8, r8
       5:      	je	0x224 <dex_select_vec2d_independent+0x224>
       b:      	cmp	r8, 0x9
       f:      	jb	0x35 <dex_select_vec2d_independent+0x35>
      11:      	mov	rax, r8
      14:      	shl	rax, 0x4
      18:      	add	rax, rdx
      1b:      	lea	r9, [r8 + 4*r8]
      1f:      	lea	r9, [rcx + 8*r9]
      23:      	cmp	rdx, r9
      26:      	setb	r9b
      2a:      	cmp	rcx, rax
      2d:      	setb	al
      30:      	test	r9b, al
      33:      	je	0x3c <dex_select_vec2d_independent+0x3c>
      35:      	xor	eax, eax
      37:      	jmp	0x163 <dex_select_vec2d_independent+0x163>
      3c:      	mov	eax, r8d
      3f:      	and	eax, 0x3
      42:      	mov	r9d, 0x4
      48:      	cmovne	r9, rax
      4c:      	mov	rax, r8
      4f:      	sub	rax, r9
      52:      	lea	r9, [rcx + 0x98]
      59:      	mov	r10, rax
      5c:      	mov	r11, rdx
      5f:      	nop
      60:      	movzx	esi, byte ptr [r9 - 0x70]
      65:      	movzx	edi, byte ptr [r9 - 0x98]
      6d:      	vmovd	xmm0, edi
      71:      	vpinsrd	xmm0, xmm0, esi, 0x1
      77:      	movzx	esi, byte ptr [r9 - 0x48]
      7c:      	vpinsrd	xmm0, xmm0, esi, 0x2
      82:      	movzx	esi, byte ptr [r9 - 0x20]
      87:      	vpinsrd	xmm0, xmm0, esi, 0x3
      8d:      	vpslld	xmm0, xmm0, 0x1f
      92:      	vpmovsxdq	ymm0, xmm0
      97:      	vmovsd	xmm1, qword ptr [r9 - 0x40]
      9d:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0x18] # xmm1 = xmm1[0],mem[0]
      a3:      	vmovsd	xmm2, qword ptr [r9 - 0x90]
      ac:      	vmovsd	xmm3, qword ptr [r9 - 0x88]
      b5:      	vmovsd	xmm4, qword ptr [r9 - 0x80]
      bb:      	vmovhpd	xmm2, xmm2, qword ptr [r9 - 0x68] # xmm2 = xmm2[0],mem[0]
      c1:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
      c7:      	vmovsd	xmm2, qword ptr [r9 - 0x38]
      cd:      	vmovhpd	xmm2, xmm2, qword ptr [r9 - 0x10] # xmm2 = xmm2[0],mem[0]
      d3:      	vmovhpd	xmm3, xmm3, qword ptr [r9 - 0x60] # xmm3 = xmm3[0],mem[0]
      d9:      	vinsertf128	ymm2, ymm3, xmm2, 0x1
      df:      	vmovsd	xmm3, qword ptr [r9 - 0x30]
      e5:      	vmovhpd	xmm3, xmm3, qword ptr [r9 - 0x8] # xmm3 = xmm3[0],mem[0]
      eb:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x58] # xmm4 = xmm4[0],mem[0]
      f1:      	vinsertf128	ymm3, ymm4, xmm3, 0x1
      f7:      	vmovsd	xmm4, qword ptr [r9 - 0x28]
      fd:      	vmovhpd	xmm4, xmm4, qword ptr [r9] # xmm4 = xmm4[0],mem[0]
     102:      	vmovsd	xmm5, qword ptr [r9 - 0x78]
     108:      	vmovhpd	xmm5, xmm5, qword ptr [r9 - 0x50] # xmm5 = xmm5[0],mem[0]
     10e:      	vinsertf128	ymm4, ymm5, xmm4, 0x1
     114:      	vblendvpd	ymm1, ymm1, ymm3, ymm0
     11a:      	vblendvpd	ymm0, ymm2, ymm4, ymm0
     120:      	vpermpd	ymm2, ymm0, 0x60        # ymm2 = ymm0[0,0,2,1]
     126:      	vpermpd	ymm3, ymm1, 0xd4        # ymm3 = ymm1[0,1,1,3]
     12c:      	vblendpd	ymm2, ymm3, ymm2, 0xa   # ymm2 = ymm3[0],ymm2[1],ymm3[2],ymm2[3]
     132:      	vpermpd	ymm0, ymm0, 0xe6        # ymm0 = ymm0[2,1,2,3]
     138:      	vpermpd	ymm1, ymm1, 0xe6        # ymm1 = ymm1[2,1,2,3]
     13e:      	vshufpd	ymm0, ymm1, ymm0, 0xc   # ymm0 = ymm1[0],ymm0[0],ymm1[3],ymm0[3]
     143:      	vmovupd	ymmword ptr [r11 + 0x20], ymm0
     149:      	vmovupd	ymmword ptr [r11], ymm2
     14e:      	add	r9, 0xa0
     155:      	add	r11, 0x40
     159:      	add	r10, -0x4
     15d:      	jne	0x60 <dex_select_vec2d_independent+0x60>
     163:      	mov	r10d, r8d
     166:      	sub	r10d, eax
     169:      	lea	r9, [rax + 0x1]
     16d:      	test	r10b, 0x1
     171:      	je	0x1a6 <dex_select_vec2d_independent+0x1a6>
     173:      	lea	r10, [rax + 4*rax]
     177:      	vmovupd	xmm0, xmmword ptr [rcx + 8*r10 + 0x8]
     17e:      	movzx	r11d, byte ptr [rcx + 8*r10]
     183:      	vmovq	xmm1, r11
     188:      	vpbroadcastq	xmm1, xmm1
     18d:      	vpsllq	xmm1, xmm1, 0x3f
     192:      	vblendvpd	xmm0, xmm0, xmmword ptr [rcx + 8*r10 + 0x18], xmm1
     19a:      	shl	rax, 0x4
     19e:      	vmovupd	xmmword ptr [rdx + rax], xmm0
     1a3:      	mov	rax, r9
     1a6:      	cmp	r8, r9
     1a9:      	je	0x224 <dex_select_vec2d_independent+0x224>
     1ab:      	sub	r8, rax
     1ae:      	lea	r9, [rax + 4*rax]
     1b2:      	lea	rcx, [rcx + 8*r9]
     1b6:      	add	rcx, 0x40
     1ba:      	shl	rax, 0x4
     1be:      	add	rax, rdx
     1c1:      	add	rax, 0x10
     1c5:      	nop	word ptr cs:[rax + rax]
     1d0:      	vmovupd	xmm0, xmmword ptr [rcx - 0x38]
     1d5:      	movzx	edx, byte ptr [rcx - 0x40]
     1d9:      	vmovq	xmm1, rdx
     1de:      	vpbroadcastq	xmm1, xmm1
     1e3:      	vpsllq	xmm1, xmm1, 0x3f
     1e8:      	vblendvpd	xmm0, xmm0, xmmword ptr [rcx - 0x28], xmm1
     1ef:      	vmovupd	xmmword ptr [rax - 0x10], xmm0
     1f4:      	vmovupd	xmm0, xmmword ptr [rcx - 0x10]
     1f9:      	movzx	edx, byte ptr [rcx - 0x18]
     1fd:      	vmovq	xmm1, rdx
     202:      	vpbroadcastq	xmm1, xmm1
     207:      	vpsllq	xmm1, xmm1, 0x3f
     20c:      	vblendvpd	xmm0, xmm0, xmmword ptr [rcx], xmm1
     212:      	vmovupd	xmmword ptr [rax], xmm0
     216:      	add	rcx, 0x50
     21a:      	add	rax, 0x20
     21e:      	add	r8, -0x2
     222:      	jne	0x1d0 <dex_select_vec2d_independent+0x1d0>
     224:      	pop	rdi
     225:      	pop	rsi
     226:      	vzeroupper
     229:      	ret
0000000000000000 <dex_select_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0xde <dex_select_vec2f4_independent+0xde>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_select_vec2f4_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x9d <dex_select_vec2f4_independent+0x9d>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	lea	r10, [rcx + 0x90]
      24:      	lea	r11, [rdx + 0x30]
      28:      	xor	eax, eax
      2a:      	nop	word ptr [rax + rax]
      30:      	vmovaps	xmm0, xmmword ptr [r10 - 0x90]
      39:      	vmovaps	xmm1, xmmword ptr [r10 - 0x80]
      3f:      	vblendvps	xmm1, xmm1, xmmword ptr [r10 - 0x60], xmm0
      46:      	vmovaps	xmm2, xmmword ptr [r10 - 0x70]
      4c:      	vblendvps	xmm0, xmm2, xmmword ptr [r10 - 0x50], xmm0
      53:      	vmovaps	xmmword ptr [r11 - 0x30], xmm1
      59:      	vmovaps	xmmword ptr [r11 - 0x20], xmm0
      5f:      	vmovaps	xmm0, xmmword ptr [r10 - 0x40]
      65:      	vmovaps	xmm1, xmmword ptr [r10 - 0x30]
      6b:      	vblendvps	xmm1, xmm1, xmmword ptr [r10 - 0x10], xmm0
      72:      	vmovaps	xmm2, xmmword ptr [r10 - 0x20]
      78:      	vblendvps	xmm0, xmm2, xmmword ptr [r10], xmm0
      7e:      	vmovaps	xmmword ptr [r11 - 0x10], xmm1
      84:      	vmovaps	xmmword ptr [r11], xmm0
      89:      	add	rax, 0x2
      8d:      	add	r10, 0xa0
      94:      	add	r11, 0x40
      98:      	cmp	r9, rax
      9b:      	jne	0x30 <dex_select_vec2f4_independent+0x30>
      9d:      	test	r8b, 0x1
      a1:      	je	0xde <dex_select_vec2f4_independent+0xde>
      a3:      	lea	r8, [rax + 4*rax]
      a7:      	shl	r8, 0x4
      ab:      	vmovaps	xmm0, xmmword ptr [rcx + r8]
      b1:      	vmovaps	xmm1, xmmword ptr [rcx + r8 + 0x10]
      b8:      	vblendvps	xmm1, xmm1, xmmword ptr [rcx + r8 + 0x30], xmm0
      c0:      	vmovaps	xmm2, xmmword ptr [rcx + r8 + 0x20]
      c7:      	vblendvps	xmm0, xmm2, xmmword ptr [rcx + r8 + 0x40], xmm0
      cf:      	shl	rax, 0x5
      d3:      	vmovaps	xmmword ptr [rdx + rax], xmm1
      d8:      	vmovaps	xmmword ptr [rdx + rax + 0x10], xmm0
      de:      	ret
0000000000000000 <dex_select_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0xed <dex_select_vec2f8_independent+0xed>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_select_vec2f8_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0xa9 <dex_select_vec2f8_independent+0xa9>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	lea	r10, [rcx + 0x120]
      24:      	lea	r11, [rdx + 0x60]
      28:      	xor	eax, eax
      2a:      	nop	word ptr [rax + rax]
      30:      	vmovaps	ymm0, ymmword ptr [r10 - 0x120]
      39:      	vmovaps	ymm1, ymmword ptr [r10 - 0x100]
      42:      	vblendvps	ymm1, ymm1, ymmword ptr [r10 - 0xc0], ymm0
      4c:      	vmovaps	ymm2, ymmword ptr [r10 - 0xe0]
      55:      	vblendvps	ymm0, ymm2, ymmword ptr [r10 - 0xa0], ymm0
      5f:      	vmovaps	ymmword ptr [r11 - 0x60], ymm1
      65:      	vmovaps	ymmword ptr [r11 - 0x40], ymm0
      6b:      	vmovaps	ymm0, ymmword ptr [r10 - 0x80]
      71:      	vmovaps	ymm1, ymmword ptr [r10 - 0x60]
      77:      	vblendvps	ymm1, ymm1, ymmword ptr [r10 - 0x20], ymm0
      7e:      	vmovaps	ymm2, ymmword ptr [r10 - 0x40]
      84:      	vblendvps	ymm0, ymm2, ymmword ptr [r10], ymm0
      8a:      	vmovaps	ymmword ptr [r11 - 0x20], ymm1
      90:      	vmovaps	ymmword ptr [r11], ymm0
      95:      	add	rax, 0x2
      99:      	add	r10, 0x140
      a0:      	sub	r11, -0x80
      a4:      	cmp	r9, rax
      a7:      	jne	0x30 <dex_select_vec2f8_independent+0x30>
      a9:      	test	r8b, 0x1
      ad:      	je	0xed <dex_select_vec2f8_independent+0xed>
      af:      	lea	r8, [rax + 4*rax]
      b3:      	shl	r8, 0x5
      b7:      	vmovaps	ymm0, ymmword ptr [rcx + r8]
      bd:      	vmovaps	ymm1, ymmword ptr [rcx + r8 + 0x20]
      c4:      	vblendvps	ymm1, ymm1, ymmword ptr [rcx + r8 + 0x60], ymm0
      cc:      	vmovaps	ymm2, ymmword ptr [rcx + r8 + 0x40]
      d3:      	vblendvps	ymm0, ymm2, ymmword ptr [rcx + r8 + 0x80], ymm0
      de:      	shl	rax, 0x6
      e2:      	vmovaps	ymmword ptr [rdx + rax], ymm1
      e7:      	vmovaps	ymmword ptr [rdx + rax + 0x20], ymm0
      ed:      	vzeroupper
      f0:      	ret
0000000000000000 <dex_select_vec2f_independent>:
       0:      	push	rsi
       1:      	test	r8, r8
       4:      	je	0x2bf <dex_select_vec2f_independent+0x2bf>
       a:      	cmp	r8, 0x9
       e:      	jb	0x2e <dex_select_vec2f_independent+0x2e>
      10:      	lea	rax, [rdx + 8*r8]
      14:      	lea	r9, [r8 + 4*r8]
      18:      	lea	r9, [rcx + 4*r9]
      1c:      	cmp	rdx, r9
      1f:      	setb	r9b
      23:      	cmp	rcx, rax
      26:      	setb	al
      29:      	test	r9b, al
      2c:      	je	0x35 <dex_select_vec2f_independent+0x35>
      2e:      	xor	eax, eax
      30:      	jmp	0x205 <dex_select_vec2f_independent+0x205>
      35:      	mov	eax, r8d
      38:      	and	eax, 0x7
      3b:      	mov	r9d, 0x8
      41:      	cmovne	r9, rax
      45:      	mov	rax, r8
      48:      	sub	rax, r9
      4b:      	lea	r9, [rcx + 0x9c]
      52:      	xor	r10d, r10d
      55:      	nop	word ptr cs:[rax + rax]
      60:      	movzx	r11d, byte ptr [r9 - 0x88]
      68:      	movzx	esi, byte ptr [r9 - 0x9c]
      70:      	vmovd	xmm0, esi
      74:      	vpinsrw	xmm0, xmm0, r11d, 0x1
      7a:      	movzx	r11d, byte ptr [r9 - 0x74]
      7f:      	vpinsrw	xmm0, xmm0, r11d, 0x2
      85:      	movzx	r11d, byte ptr [r9 - 0x60]
      8a:      	vpinsrw	xmm0, xmm0, r11d, 0x3
      90:      	movzx	r11d, byte ptr [r9 - 0x4c]
      95:      	vpinsrw	xmm0, xmm0, r11d, 0x4
      9b:      	movzx	r11d, byte ptr [r9 - 0x38]
      a0:      	vpinsrw	xmm0, xmm0, r11d, 0x5
      a6:      	movzx	r11d, byte ptr [r9 - 0x24]
      ab:      	vpinsrw	xmm0, xmm0, r11d, 0x6
      b1:      	movzx	r11d, byte ptr [r9 - 0x10]
      b6:      	vpinsrw	xmm0, xmm0, r11d, 0x7
      bc:      	vpmovzxwd	ymm0, xmm0      # ymm0 = xmm0[0],zero,xmm0[1],zero,xmm0[2],zero,xmm0[3],zero,xmm0[4],zero,xmm0[5],zero,xmm0[6],zero,xmm0[7],zero
      c1:      	vpslld	ymm0, ymm0, 0x1f
      c6:      	vmovss	xmm1, dword ptr [r9 - 0x48]
      cc:      	vinsertps	xmm1, xmm1, dword ptr [r9 - 0x34], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
      d3:      	vinsertps	xmm1, xmm1, dword ptr [r9 - 0x20], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
      da:      	vinsertps	xmm1, xmm1, dword ptr [r9 - 0xc], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
      e1:      	vmovss	xmm2, dword ptr [r9 - 0x98]
      ea:      	vmovss	xmm3, dword ptr [r9 - 0x94]
      f3:      	vmovss	xmm4, dword ptr [r9 - 0x90]
      fc:      	vmovss	xmm5, dword ptr [r9 - 0x8c]
     105:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x84], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     10f:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x70], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     116:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x5c], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     11d:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     123:      	vmovss	xmm2, dword ptr [r9 - 0x44]
     129:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x30], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     130:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x1c], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     137:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x8], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     13e:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0x80], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     145:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0x6c], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     14c:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0x58], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     153:      	vinsertf128	ymm2, ymm3, xmm2, 0x1
     159:      	vmovss	xmm3, dword ptr [r9 - 0x40]
     15f:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0x2c], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     166:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0x18], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     16d:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0x4], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     174:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x7c], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     17b:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x68], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     182:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x54], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     189:      	vinsertf128	ymm3, ymm4, xmm3, 0x1
     18f:      	vmovss	xmm4, dword ptr [r9 - 0x3c]
     195:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x28], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     19c:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x14], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     1a3:      	vinsertps	xmm4, xmm4, dword ptr [r9], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     1a9:      	vinsertps	xmm5, xmm5, dword ptr [r9 - 0x78], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     1b0:      	vinsertps	xmm5, xmm5, dword ptr [r9 - 0x64], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     1b7:      	vinsertps	xmm5, xmm5, dword ptr [r9 - 0x50], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     1be:      	vblendvps	ymm1, ymm1, ymm3, ymm0
     1c4:      	vinsertf128	ymm3, ymm5, xmm4, 0x1
     1ca:      	vblendvps	ymm0, ymm2, ymm3, ymm0
     1d0:      	vunpckhps	ymm2, ymm1, ymm0 # ymm2 = ymm1[2],ymm0[2],ymm1[3],ymm0[3],ymm1[6],ymm0[6],ymm1[7],ymm0[7]
     1d4:      	vunpcklps	ymm0, ymm1, ymm0 # ymm0 = ymm1[0],ymm0[0],ymm1[1],ymm0[1],ymm1[4],ymm0[4],ymm1[5],ymm0[5]
     1d8:      	vperm2f128	ymm1, ymm0, ymm2, 0x20 # ymm1 = ymm0[0,1],ymm2[0,1]
     1de:      	vperm2f128	ymm0, ymm0, ymm2, 0x31 # ymm0 = ymm0[2,3],ymm2[2,3]
     1e4:      	vmovups	ymmword ptr [rdx + 8*r10 + 0x20], ymm0
     1eb:      	vmovups	ymmword ptr [rdx + 8*r10], ymm1
     1f1:      	add	r10, 0x8
     1f5:      	add	r9, 0xa0
     1fc:      	cmp	rax, r10
     1ff:      	jne	0x60 <dex_select_vec2f_independent+0x60>
     205:      	mov	r10d, r8d
     208:      	sub	r10d, eax
     20b:      	lea	r9, [rax + 0x1]
     20f:      	test	r10b, 0x1
     213:      	je	0x249 <dex_select_vec2f_independent+0x249>
     215:      	lea	r10, [rax + 4*rax]
     219:      	vmovsd	xmm0, qword ptr [rcx + 4*r10 + 0x4]
     220:      	vmovsd	xmm1, qword ptr [rcx + 4*r10 + 0xc]
     227:      	movzx	r10d, byte ptr [rcx + 4*r10]
     22c:      	vmovd	xmm2, r10d
     231:      	vpbroadcastd	xmm2, xmm2
     236:      	vpslld	xmm2, xmm2, 0x1f
     23b:      	vblendvps	xmm0, xmm0, xmm1, xmm2
     241:      	vmovlps	qword ptr [rdx + 8*rax], xmm0
     246:      	mov	rax, r9
     249:      	cmp	r8, r9
     24c:      	je	0x2bf <dex_select_vec2f_independent+0x2bf>
     24e:      	lea	r9, [rax + 4*rax]
     252:      	lea	rcx, [rcx + 4*r9]
     256:      	add	rcx, 0x20
     25a:      	nop	word ptr [rax + rax]
     260:      	vmovsd	xmm0, qword ptr [rcx - 0x1c]
     265:      	vmovsd	xmm1, qword ptr [rcx - 0x14]
     26a:      	movzx	r9d, byte ptr [rcx - 0x20]
     26f:      	vmovd	xmm2, r9d
     274:      	vpbroadcastd	xmm2, xmm2
     279:      	vpslld	xmm2, xmm2, 0x1f
     27e:      	vblendvps	xmm0, xmm0, xmm1, xmm2
     284:      	vmovlps	qword ptr [rdx + 8*rax], xmm0
     289:      	vmovsd	xmm0, qword ptr [rcx - 0x8]
     28e:      	vmovsd	xmm1, qword ptr [rcx]
     292:      	movzx	r9d, byte ptr [rcx - 0xc]
     297:      	vmovd	xmm2, r9d
     29c:      	vpbroadcastd	xmm2, xmm2
     2a1:      	vpslld	xmm2, xmm2, 0x1f
     2a6:      	vblendvps	xmm0, xmm0, xmm1, xmm2
     2ac:      	vmovlps	qword ptr [rdx + 8*rax + 0x8], xmm0
     2b2:      	add	rax, 0x2
     2b6:      	add	rcx, 0x28
     2ba:      	cmp	r8, rax
     2bd:      	jne	0x260 <dex_select_vec2f_independent+0x260>
     2bf:      	pop	rsi
     2c0:      	vzeroupper
     2c3:      	ret
0000000000000000 <dex_step_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x55 <dex_step_vec2d2_independent+0x55>
       5:      	mov	eax, 0x10
       a:      	vmovddup	xmm0, qword ptr [rip]   # xmm0 = mem[0,0]
                                                # 0x12 <dex_step_vec2d2_independent+0x12>
		000000000000000e:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      12:      	nop	word ptr cs:[rax + rax]
      20:      	vmovapd	xmm1, xmmword ptr [rcx + 2*rax - 0x20]
      26:      	vmovapd	xmm2, xmmword ptr [rcx + 2*rax - 0x10]
      2c:      	vcmpnltpd	xmm1, xmm1, xmmword ptr [rcx + 2*rax]
      32:      	vandpd	xmm1, xmm1, xmm0
      36:      	vcmpnltpd	xmm2, xmm2, xmmword ptr [rcx + 2*rax + 0x10]
      3d:      	vandpd	xmm2, xmm2, xmm0
      41:      	vmovapd	xmmword ptr [rdx + rax - 0x10], xmm1
      47:      	vmovapd	xmmword ptr [rdx + rax], xmm2
      4c:      	add	rax, 0x20
      50:      	dec	r8
      53:      	jne	0x20 <dex_step_vec2d2_independent+0x20>
      55:      	ret
0000000000000000 <dex_step_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x55 <dex_step_vec2d4_independent+0x55>
       5:      	mov	eax, 0x20
       a:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x13 <dex_step_vec2d4_independent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      13:      	nop	word ptr cs:[rax + rax]
      20:      	vmovapd	ymm1, ymmword ptr [rcx + 2*rax - 0x40]
      26:      	vmovapd	ymm2, ymmword ptr [rcx + 2*rax - 0x20]
      2c:      	vcmpnltpd	ymm1, ymm1, ymmword ptr [rcx + 2*rax]
      32:      	vandpd	ymm1, ymm1, ymm0
      36:      	vcmpnltpd	ymm2, ymm2, ymmword ptr [rcx + 2*rax + 0x20]
      3d:      	vandpd	ymm2, ymm2, ymm0
      41:      	vmovapd	ymmword ptr [rdx + rax - 0x20], ymm1
      47:      	vmovapd	ymmword ptr [rdx + rax], ymm2
      4c:      	add	rax, 0x40
      50:      	dec	r8
      53:      	jne	0x20 <dex_step_vec2d4_independent+0x20>
      55:      	vzeroupper
      58:      	ret
0000000000000000 <dex_step_vec2d8_independent>:
       0:      	test	r8, r8
       3:      	je	0x89 <dex_step_vec2d8_independent+0x89>
       9:      	mov	eax, 0x60
       e:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x17 <dex_step_vec2d8_independent+0x17>
		0000000000000013:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      17:      	nop	word ptr [rax + rax]
      20:      	vmovapd	ymm1, ymmword ptr [rcx + 2*rax - 0xc0]
      29:      	vmovapd	ymm2, ymmword ptr [rcx + 2*rax - 0xa0]
      32:      	vmovapd	ymm3, ymmword ptr [rcx + 2*rax - 0x80]
      38:      	vmovapd	ymm4, ymmword ptr [rcx + 2*rax - 0x60]
      3e:      	vcmpnltpd	ymm2, ymm2, ymmword ptr [rcx + 2*rax - 0x20]
      45:      	vandpd	ymm2, ymm2, ymm0
      49:      	vcmpnltpd	ymm1, ymm1, ymmword ptr [rcx + 2*rax - 0x40]
      50:      	vandpd	ymm1, ymm1, ymm0
      54:      	vcmpnltpd	ymm4, ymm4, ymmword ptr [rcx + 2*rax + 0x20]
      5b:      	vcmpnltpd	ymm3, ymm3, ymmword ptr [rcx + 2*rax]
      61:      	vandpd	ymm4, ymm4, ymm0
      65:      	vandpd	ymm3, ymm3, ymm0
      69:      	vmovapd	ymmword ptr [rdx + rax - 0x60], ymm1
      6f:      	vmovapd	ymmword ptr [rdx + rax - 0x40], ymm2
      75:      	vmovapd	ymmword ptr [rdx + rax - 0x20], ymm3
      7b:      	vmovapd	ymmword ptr [rdx + rax], ymm4
      80:      	sub	rax, -0x80
      84:      	dec	r8
      87:      	jne	0x20 <dex_step_vec2d8_independent+0x20>
      89:      	vzeroupper
      8c:      	ret
0000000000000000 <dex_step_vec2d_independent>:
       0:      	sub	rsp, 0x18
       4:      	vmovapd	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0x1da <dex_step_vec2d_independent+0x1da>
      12:      	cmp	r8, 0x8
      16:      	jb	0x42 <dex_step_vec2d_independent+0x42>
      18:      	mov	rax, r8
      1b:      	shl	rax, 0x4
      1f:      	add	rax, rdx
      22:      	mov	r9, r8
      25:      	shl	r9, 0x5
      29:      	add	r9, rcx
      2c:      	cmp	rdx, r9
      2f:      	setb	r9b
      33:      	cmp	rcx, rax
      36:      	setb	al
      39:      	test	r9b, al
      3c:      	je	0x10d <dex_step_vec2d_independent+0x10d>
      42:      	xor	eax, eax
      44:      	mov	r9, rax
      47:      	or	r9, 0x1
      4b:      	test	r8b, 0x1
      4f:      	je	0x88 <dex_step_vec2d_independent+0x88>
      51:      	mov	r10, rax
      54:      	shl	r10, 0x5
      58:      	shl	rax, 0x4
      5c:      	vmovupd	xmm0, xmmword ptr [rcx + r10 + 0x10]
      63:      	vcmplepd	xmm0, xmm0, xmmword ptr [rcx + r10]
      6a:      	vshufps	xmm0, xmm0, xmm0, 0xe8  # xmm0 = xmm0[0,2,2,3]
      6f:      	vbroadcastss	xmm1, dword ptr [rip] # 0x78 <dex_step_vec2d_independent+0x78>
		0000000000000074:  IMAGE_REL_AMD64_REL32	__real@00000001
      78:      	vandpd	xmm0, xmm0, xmm1
      7c:      	vcvtdq2pd	xmm0, xmm0
      80:      	vmovdqu	xmmword ptr [rdx + rax], xmm0
      85:      	mov	rax, r9
      88:      	cmp	r8, r9
      8b:      	je	0x1da <dex_step_vec2d_independent+0x1da>
      91:      	sub	r8, rax
      94:      	mov	r9, rax
      97:      	shl	r9, 0x5
      9b:      	add	rcx, r9
      9e:      	shl	rax, 0x4
      a2:      	add	rdx, rax
      a5:      	mov	eax, 0x10
      aa:      	vbroadcastss	xmm0, dword ptr [rip] # 0xb3 <dex_step_vec2d_independent+0xb3>
		00000000000000af:  IMAGE_REL_AMD64_REL32	__real@00000001
      b3:      	nop	word ptr cs:[rax + rax]
      c0:      	vmovupd	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      c6:      	vcmplepd	xmm1, xmm1, xmmword ptr [rcx + 2*rax - 0x20]
      cd:      	vshufps	xmm1, xmm1, xmm1, 0xe8  # xmm1 = xmm1[0,2,2,3]
      d2:      	vandpd	xmm1, xmm1, xmm0
      d6:      	vcvtdq2pd	xmm1, xmm1
      da:      	vmovups	xmmword ptr [rdx + rax - 0x10], xmm1
      e0:      	vmovupd	xmm1, xmmword ptr [rcx + 2*rax + 0x10]
      e6:      	vcmplepd	xmm1, xmm1, xmmword ptr [rcx + 2*rax]
      ec:      	vshufps	xmm1, xmm1, xmm1, 0xe8  # xmm1 = xmm1[0,2,2,3]
      f1:      	vandpd	xmm1, xmm1, xmm0
      f5:      	vcvtdq2pd	xmm1, xmm1
      f9:      	vmovupd	xmmword ptr [rdx + rax], xmm1
      fe:      	add	rax, 0x20
     102:      	add	r8, -0x2
     106:      	jne	0xc0 <dex_step_vec2d_independent+0xc0>
     108:      	jmp	0x1da <dex_step_vec2d_independent+0x1da>
     10d:      	mov	rax, r8
     110:      	and	rax, -0x4
     114:      	xor	r9d, r9d
     117:      	vpbroadcastd	ymm0, dword ptr [rip] # 0x120 <dex_step_vec2d_independent+0x120>
		000000000000011c:  IMAGE_REL_AMD64_REL32	__real@00000001
     120:      	mov	r10, rax
     123:      	nop	word ptr cs:[rax + rax]
     130:      	vmovupd	ymm1, ymmword ptr [rcx + 2*r9]
     136:      	vmovupd	ymm2, ymmword ptr [rcx + 2*r9 + 0x20]
     13d:      	vmovupd	ymm3, ymmword ptr [rcx + 2*r9 + 0x40]
     144:      	vmovupd	ymm4, ymmword ptr [rcx + 2*r9 + 0x60]
     14b:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
     151:      	vperm2f128	ymm6, ymm2, ymm4, 0x20 # ymm6 = ymm2[0,1],ymm4[0,1]
     157:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
     15d:      	vperm2f128	ymm2, ymm2, ymm4, 0x31 # ymm2 = ymm2[2,3],ymm4[2,3]
     163:      	vunpcklpd	ymm3, ymm5, ymm6 # ymm3 = ymm5[0],ymm6[0],ymm5[2],ymm6[2]
     167:      	vunpcklpd	ymm4, ymm1, ymm2 # ymm4 = ymm1[0],ymm2[0],ymm1[2],ymm2[2]
     16b:      	vcmplepd	ymm3, ymm4, ymm3
     170:      	vunpckhpd	ymm4, ymm5, ymm6 # ymm4 = ymm5[1],ymm6[1],ymm5[3],ymm6[3]
     174:      	vunpckhpd	ymm1, ymm1, ymm2 # ymm1 = ymm1[1],ymm2[1],ymm1[3],ymm2[3]
     178:      	vcmplepd	ymm1, ymm1, ymm4
     17d:      	vextractf128	xmm2, ymm3, 0x1
     183:      	vshufps	xmm2, xmm3, xmm2, 0x88  # xmm2 = xmm3[0,2],xmm2[0,2]
     188:      	vpackssdw	xmm2, xmm2, xmm2
     18c:      	vextractf128	xmm3, ymm1, 0x1
     192:      	vshufps	xmm1, xmm1, xmm3, 0x88  # xmm1 = xmm1[0,2],xmm3[0,2]
     197:      	vpackssdw	xmm1, xmm1, xmm1
     19b:      	vpunpcklwd	xmm1, xmm2, xmm1 # xmm1 = xmm2[0],xmm1[0],xmm2[1],xmm1[1],xmm2[2],xmm1[2],xmm2[3],xmm1[3]
     19f:      	vpmovzxwd	ymm1, xmm1      # ymm1 = xmm1[0],zero,xmm1[1],zero,xmm1[2],zero,xmm1[3],zero,xmm1[4],zero,xmm1[5],zero,xmm1[6],zero,xmm1[7],zero
     1a4:      	vpand	ymm1, ymm1, ymm0
     1a8:      	vcvtdq2pd	ymm2, xmm1
     1ac:      	vextracti128	xmm1, ymm1, 0x1
     1b2:      	vcvtdq2pd	ymm1, xmm1
     1b6:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm1
     1bd:      	vmovups	ymmword ptr [rdx + r9], ymm2
     1c3:      	add	r9, 0x40
     1c7:      	add	r10, -0x4
     1cb:      	jne	0x130 <dex_step_vec2d_independent+0x130>
     1d1:      	cmp	r8, rax
     1d4:      	jne	0x44 <dex_step_vec2d_independent+0x44>
     1da:      	vmovaps	xmm6, xmmword ptr [rsp]
     1df:      	add	rsp, 0x18
     1e3:      	vzeroupper
     1e6:      	ret
0000000000000000 <dex_step_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x55 <dex_step_vec2f4_independent+0x55>
       5:      	mov	eax, 0x10
       a:      	vbroadcastss	xmm0, dword ptr [rip] # 0x13 <dex_step_vec2f4_independent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f800000
      13:      	nop	word ptr cs:[rax + rax]
      20:      	vmovaps	xmm1, xmmword ptr [rcx + 2*rax - 0x20]
      26:      	vmovaps	xmm2, xmmword ptr [rcx + 2*rax - 0x10]
      2c:      	vcmpnltps	xmm1, xmm1, xmmword ptr [rcx + 2*rax]
      32:      	vandps	xmm1, xmm1, xmm0
      36:      	vcmpnltps	xmm2, xmm2, xmmword ptr [rcx + 2*rax + 0x10]
      3d:      	vandps	xmm2, xmm2, xmm0
      41:      	vmovaps	xmmword ptr [rdx + rax - 0x10], xmm1
      47:      	vmovaps	xmmword ptr [rdx + rax], xmm2
      4c:      	add	rax, 0x20
      50:      	dec	r8
      53:      	jne	0x20 <dex_step_vec2f4_independent+0x20>
      55:      	ret
0000000000000000 <dex_step_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x55 <dex_step_vec2f8_independent+0x55>
       5:      	mov	eax, 0x20
       a:      	vbroadcastss	ymm0, dword ptr [rip] # 0x13 <dex_step_vec2f8_independent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f800000
      13:      	nop	word ptr cs:[rax + rax]
      20:      	vmovaps	ymm1, ymmword ptr [rcx + 2*rax - 0x40]
      26:      	vmovaps	ymm2, ymmword ptr [rcx + 2*rax - 0x20]
      2c:      	vcmpnltps	ymm1, ymm1, ymmword ptr [rcx + 2*rax]
      32:      	vandps	ymm1, ymm1, ymm0
      36:      	vcmpnltps	ymm2, ymm2, ymmword ptr [rcx + 2*rax + 0x20]
      3d:      	vandps	ymm2, ymm2, ymm0
      41:      	vmovaps	ymmword ptr [rdx + rax - 0x20], ymm1
      47:      	vmovaps	ymmword ptr [rdx + rax], ymm2
      4c:      	add	rax, 0x40
      50:      	dec	r8
      53:      	jne	0x20 <dex_step_vec2f8_independent+0x20>
      55:      	vzeroupper
      58:      	ret
0000000000000000 <dex_step_vec2f_independent>:
       0:      	sub	rsp, 0xa8
       7:      	vmovaps	xmmword ptr [rsp + 0x90], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0x80], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0x70], xmm13
      1f:      	vmovaps	xmmword ptr [rsp + 0x60], xmm12
      25:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
      2b:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      31:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      37:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      3d:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      43:      	vmovaps	xmmword ptr [rsp], xmm6
      48:      	test	r8, r8
      4b:      	je	0x253 <dex_step_vec2f_independent+0x253>
      51:      	cmp	r8, 0x8
      55:      	jb	0x77 <dex_step_vec2f_independent+0x77>
      57:      	lea	rax, [rdx + 8*r8]
      5b:      	mov	r9, r8
      5e:      	shl	r9, 0x4
      62:      	add	r9, rcx
      65:      	cmp	rdx, r9
      68:      	setb	r9b
      6c:      	cmp	rcx, rax
      6f:      	setb	al
      72:      	test	r9b, al
      75:      	je	0xcf <dex_step_vec2f_independent+0xcf>
      77:      	xor	eax, eax
      79:      	mov	r9, rax
      7c:      	or	r9, 0x1
      80:      	test	r8b, 0x1
      84:      	je	0x24e <dex_step_vec2f_independent+0x24e>
      8a:      	mov	r10, rax
      8d:      	shl	r10, 0x4
      91:      	vmovsd	xmm0, qword ptr [rcx + r10]
      97:      	vmovsd	xmm1, qword ptr [rcx + r10 + 0x8]
      9e:      	vcmpleps	xmm0, xmm1, xmm0
      a3:      	vshufps	xmm0, xmm0, xmm0, 0x50  # xmm0 = xmm0[0,0,1,1]
      a8:      	vmovmskpd	r10d, xmm0
      ac:      	mov	r11d, r10d
      af:      	and	r11d, 0x1
      b3:      	vxorps	xmm2, xmm2, xmm2
      b7:      	vcvtsi2ss	xmm0, xmm2, r11d
      bc:      	test	r10b, 0x2
      c0:      	jne	0x238 <dex_step_vec2f_independent+0x238>
      c6:      	vxorps	xmm1, xmm1, xmm1
      ca:      	jmp	0x240 <dex_step_vec2f_independent+0x240>
      cf:      	mov	rax, r8
      d2:      	and	rax, -0x8
      d6:      	xor	r9d, r9d
      d9:      	vbroadcastsd	ymm0, qword ptr [rip] # 0xe2 <dex_step_vec2f_independent+0xe2>
		00000000000000de:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
      e2:      	vbroadcastsd	ymm1, qword ptr [rip] # 0xeb <dex_step_vec2f_independent+0xeb>
		00000000000000e7:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
      eb:      	vbroadcastsd	ymm2, qword ptr [rip] # 0xf4 <dex_step_vec2f_independent+0xf4>
		00000000000000f0:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
      f4:      	vbroadcastsd	ymm3, qword ptr [rip] # 0xfd <dex_step_vec2f_independent+0xfd>
		00000000000000f9:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
      fd:      	mov	r10, rcx
     100:      	vmovups	ymm5, ymmword ptr [r10]
     105:      	vmovups	ymm8, ymmword ptr [r10 + 0x20]
     10b:      	vmovups	ymm6, ymmword ptr [r10 + 0x40]
     111:      	vmovups	ymm7, ymmword ptr [r10 + 0x60]
     117:      	vpermps	ymm9, ymm0, ymm7
     11c:      	vpermps	ymm10, ymm0, ymm6
     121:      	vblendps	ymm9, ymm10, ymm9, 0xc0 # ymm9 = ymm10[0,1,2,3,4,5],ymm9[6,7]
     127:      	vpermps	ymm10, ymm0, ymm8
     12c:      	vmovups	xmm11, xmmword ptr [r10]
     131:      	vmovups	xmm12, xmmword ptr [r10 + 0x10]
     137:      	vmovups	xmm13, xmmword ptr [r10 + 0x20]
     13d:      	vunpcklps	xmm14, xmm11, xmm12 # xmm14 = xmm11[0],xmm12[0],xmm11[1],xmm12[1]
     142:      	vblendps	xmm10, xmm10, xmm14, 0x3 # xmm10 = xmm14[0,1],xmm10[2,3]
     148:      	vblendps	ymm9, ymm10, ymm9, 0xf0 # ymm9 = ymm10[0,1,2,3],ymm9[4,5,6,7]
     14e:      	vpermps	ymm10, ymm1, ymm7
     153:      	vpermps	ymm14, ymm1, ymm6
     158:      	vblendps	ymm10, ymm14, ymm10, 0xc0 # ymm10 = ymm14[0,1,2,3,4,5],ymm10[6,7]
     15e:      	vmovups	xmm14, xmmword ptr [r10 + 0x30]
     164:      	vunpcklps	xmm15, xmm13, xmm14 # xmm15 = xmm13[0],xmm14[0],xmm13[1],xmm14[1]
     169:      	vpermps	ymm4, ymm1, ymm5
     16e:      	vblendps	xmm4, xmm15, xmm4, 0x3  # xmm4 = xmm4[0,1],xmm15[2,3]
     174:      	vblendps	ymm4, ymm4, ymm10, 0xf0 # ymm4 = ymm4[0,1,2,3],ymm10[4,5,6,7]
     17a:      	vpermps	ymm10, ymm2, ymm7
     17f:      	vpermps	ymm15, ymm2, ymm6
     184:      	vblendps	ymm10, ymm15, ymm10, 0xc0 # ymm10 = ymm15[0,1,2,3,4,5],ymm10[6,7]
     18a:      	vunpckhps	xmm11, xmm11, xmm12 # xmm11 = xmm11[2],xmm12[2],xmm11[3],xmm12[3]
     18f:      	vpermps	ymm8, ymm2, ymm8
     194:      	vblendps	xmm8, xmm8, xmm11, 0x3  # xmm8 = xmm11[0,1],xmm8[2,3]
     19a:      	vblendps	ymm8, ymm8, ymm10, 0xf0 # ymm8 = ymm8[0,1,2,3],ymm10[4,5,6,7]
     1a0:      	vcmpleps	ymm8, ymm8, ymm9
     1a6:      	vpermps	ymm7, ymm3, ymm7
     1ab:      	vpermps	ymm6, ymm3, ymm6
     1b0:      	vblendps	ymm6, ymm6, ymm7, 0xc0  # ymm6 = ymm6[0,1,2,3,4,5],ymm7[6,7]
     1b6:      	vunpckhps	xmm7, xmm13, xmm14 # xmm7 = xmm13[2],xmm14[2],xmm13[3],xmm14[3]
     1bb:      	vpermps	ymm5, ymm3, ymm5
     1c0:      	vblendps	xmm5, xmm7, xmm5, 0x3   # xmm5 = xmm5[0,1],xmm7[2,3]
     1c6:      	vblendps	ymm5, ymm5, ymm6, 0xf0  # ymm5 = ymm5[0,1,2,3],ymm6[4,5,6,7]
     1cc:      	vcmpleps	ymm4, ymm5, ymm4
     1d1:      	vextractf128	xmm5, ymm8, 0x1
     1d7:      	vpackssdw	xmm5, xmm8, xmm5
     1db:      	vextractf128	xmm6, ymm4, 0x1
     1e1:      	vpackssdw	xmm4, xmm4, xmm6
     1e5:      	vpacksswb	xmm5, xmm5, xmm5
     1e9:      	vpacksswb	xmm4, xmm4, xmm4
     1ed:      	vpunpcklbw	xmm4, xmm5, xmm4 # xmm4 = xmm5[0],xmm4[0],xmm5[1],xmm4[1],xmm5[2],xmm4[2],xmm5[3],xmm4[3],xmm5[4],xmm4[4],xmm5[5],xmm4[5],xmm5[6],xmm4[6],xmm5[7],xmm4[7]
     1f1:      	vpand	xmm4, xmm4, xmmword ptr [rip] # 0x1f9 <dex_step_vec2f_independent+0x1f9>
		00000000000001f5:  IMAGE_REL_AMD64_REL32	__xmm@01010101010101010101010101010101
     1f9:      	vpmovzxbd	ymm5, xmm4      # ymm5 = xmm4[0],zero,zero,zero,xmm4[1],zero,zero,zero,xmm4[2],zero,zero,zero,xmm4[3],zero,zero,zero,xmm4[4],zero,zero,zero,xmm4[5],zero,zero,zero,xmm4[6],zero,zero,zero,xmm4[7],zero,zero,zero
     1fe:      	vcvtdq2ps	ymm5, ymm5
     202:      	vmovups	ymmword ptr [rdx + 8*r9], ymm5
     208:      	vpshufd	xmm4, xmm4, 0xee        # xmm4 = xmm4[2,3,2,3]
     20d:      	vpmovzxbd	ymm4, xmm4      # ymm4 = xmm4[0],zero,zero,zero,xmm4[1],zero,zero,zero,xmm4[2],zero,zero,zero,xmm4[3],zero,zero,zero,xmm4[4],zero,zero,zero,xmm4[5],zero,zero,zero,xmm4[6],zero,zero,zero,xmm4[7],zero,zero,zero
     212:      	vcvtdq2ps	ymm4, ymm4
     216:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x20], ymm4
     21d:      	add	r9, 0x8
     221:      	sub	r10, -0x80
     225:      	cmp	rax, r9
     228:      	jne	0x100 <dex_step_vec2f_independent+0x100>
     22e:      	cmp	r8, rax
     231:      	je	0x253 <dex_step_vec2f_independent+0x253>
     233:      	jmp	0x79 <dex_step_vec2f_independent+0x79>
     238:      	vmovss	xmm1, dword ptr [rip]   # 0x240 <dex_step_vec2f_independent+0x240>
		000000000000023c:  IMAGE_REL_AMD64_REL32	__real@3f800000
     240:      	vmovss	dword ptr [rdx + 8*rax], xmm0
     245:      	vmovss	dword ptr [rdx + 8*rax + 0x4], xmm1
     24b:      	mov	rax, r9
     24e:      	cmp	r8, r9
     251:      	jne	0x29f <dex_step_vec2f_independent+0x29f>
     253:      	vmovaps	xmm6, xmmword ptr [rsp]
     258:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     25e:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     264:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     26a:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     270:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     276:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     27c:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     282:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     28b:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     294:      	add	rsp, 0xa8
     29b:      	vzeroupper
     29e:      	ret
     29f:      	mov	r9, rax
     2a2:      	shl	r9, 0x4
     2a6:      	add	rcx, r9
     2a9:      	add	rcx, 0x18
     2ad:      	vmovss	xmm0, dword ptr [rip]   # 0x2b5 <dex_step_vec2f_independent+0x2b5>
		00000000000002b1:  IMAGE_REL_AMD64_REL32	__real@3f800000
     2b5:      	jmp	0x2ea <dex_step_vec2f_independent+0x2ea>
     2b7:      	nop	word ptr [rax + rax]
     2c0:      	and	r9d, 0x1
     2c4:      	vxorps	xmm3, xmm3, xmm3
     2c8:      	vcvtsi2ss	xmm2, xmm3, r9d
     2cd:      	vmovss	dword ptr [rdx + 8*rax + 0x8], xmm2
     2d3:      	vmovss	dword ptr [rdx + 8*rax + 0xc], xmm1
     2d9:      	add	rax, 0x2
     2dd:      	add	rcx, 0x20
     2e1:      	cmp	r8, rax
     2e4:      	je	0x253 <dex_step_vec2f_independent+0x253>
     2ea:      	vmovsd	xmm1, qword ptr [rcx - 0x18]
     2ef:      	vmovsd	xmm2, qword ptr [rcx - 0x10]
     2f4:      	vcmpleps	xmm1, xmm2, xmm1
     2f9:      	vshufps	xmm1, xmm1, xmm1, 0x50  # xmm1 = xmm1[0,0,1,1]
     2fe:      	vmovmskpd	r9d, xmm1
     302:      	vmovaps	xmm1, xmm0
     306:      	test	r9b, 0x2
     30a:      	jne	0x310 <dex_step_vec2f_independent+0x310>
     30c:      	vxorps	xmm1, xmm1, xmm1
     310:      	and	r9d, 0x1
     314:      	vxorps	xmm3, xmm3, xmm3
     318:      	vcvtsi2ss	xmm2, xmm3, r9d
     31d:      	vmovss	dword ptr [rdx + 8*rax], xmm2
     322:      	vmovss	dword ptr [rdx + 8*rax + 0x4], xmm1
     328:      	vmovsd	xmm1, qword ptr [rcx - 0x8]
     32d:      	vmovsd	xmm2, qword ptr [rcx]
     331:      	vcmpleps	xmm1, xmm2, xmm1
     336:      	vshufps	xmm1, xmm1, xmm1, 0x50  # xmm1 = xmm1[0,0,1,1]
     33b:      	vmovmskpd	r9d, xmm1
     33f:      	vmovaps	xmm1, xmm0
     343:      	test	r9b, 0x2
     347:      	jne	0x2c0 <dex_step_vec2f_independent+0x2c0>
     34d:      	vxorps	xmm1, xmm1, xmm1
     351:      	jmp	0x2c0 <dex_step_vec2f_independent+0x2c0>
0000000000000000 <dex_swizzle_yx_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x83 <dex_swizzle_yx_vec2d2_independent+0x83>
       5:      	cmp	r8, 0x1
       9:      	jne	0xf <dex_swizzle_yx_vec2d2_independent+0xf>
       b:      	xor	eax, eax
       d:      	jmp	0x63 <dex_swizzle_yx_vec2d2_independent+0x63>
       f:      	mov	r9, r8
      12:      	and	r9, -0x2
      16:      	mov	r10d, 0x30
      1c:      	xor	eax, eax
      1e:      	nop
      20:      	vmovaps	xmm0, xmmword ptr [rcx + r10 - 0x30]
      27:      	vmovaps	xmm1, xmmword ptr [rcx + r10 - 0x20]
      2e:      	vmovaps	xmmword ptr [rdx + r10 - 0x30], xmm1
      35:      	vmovaps	xmmword ptr [rdx + r10 - 0x20], xmm0
      3c:      	vmovaps	xmm0, xmmword ptr [rcx + r10 - 0x10]
      43:      	vmovaps	xmm1, xmmword ptr [rcx + r10]
      49:      	vmovaps	xmmword ptr [rdx + r10 - 0x10], xmm1
      50:      	vmovaps	xmmword ptr [rdx + r10], xmm0
      56:      	add	rax, 0x2
      5a:      	add	r10, 0x40
      5e:      	cmp	r9, rax
      61:      	jne	0x20 <dex_swizzle_yx_vec2d2_independent+0x20>
      63:      	test	r8b, 0x1
      67:      	je	0x83 <dex_swizzle_yx_vec2d2_independent+0x83>
      69:      	shl	rax, 0x5
      6d:      	vmovaps	xmm0, xmmword ptr [rcx + rax]
      72:      	vmovaps	xmm1, xmmword ptr [rcx + rax + 0x10]
      78:      	vmovaps	xmmword ptr [rdx + rax], xmm1
      7d:      	vmovaps	xmmword ptr [rdx + rax + 0x10], xmm0
      83:      	ret
0000000000000000 <dex_swizzle_yx_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x83 <dex_swizzle_yx_vec2d4_independent+0x83>
       5:      	cmp	r8, 0x1
       9:      	jne	0xf <dex_swizzle_yx_vec2d4_independent+0xf>
       b:      	xor	eax, eax
       d:      	jmp	0x63 <dex_swizzle_yx_vec2d4_independent+0x63>
       f:      	mov	r9, r8
      12:      	and	r9, -0x2
      16:      	mov	r10d, 0x60
      1c:      	xor	eax, eax
      1e:      	nop
      20:      	vmovaps	ymm0, ymmword ptr [rcx + r10 - 0x60]
      27:      	vmovaps	ymm1, ymmword ptr [rcx + r10 - 0x40]
      2e:      	vmovaps	ymmword ptr [rdx + r10 - 0x60], ymm1
      35:      	vmovaps	ymmword ptr [rdx + r10 - 0x40], ymm0
      3c:      	vmovaps	ymm0, ymmword ptr [rcx + r10 - 0x20]
      43:      	vmovaps	ymm1, ymmword ptr [rcx + r10]
      49:      	vmovaps	ymmword ptr [rdx + r10 - 0x20], ymm1
      50:      	vmovaps	ymmword ptr [rdx + r10], ymm0
      56:      	add	rax, 0x2
      5a:      	sub	r10, -0x80
      5e:      	cmp	r9, rax
      61:      	jne	0x20 <dex_swizzle_yx_vec2d4_independent+0x20>
      63:      	test	r8b, 0x1
      67:      	je	0x83 <dex_swizzle_yx_vec2d4_independent+0x83>
      69:      	shl	rax, 0x6
      6d:      	vmovaps	ymm0, ymmword ptr [rcx + rax]
      72:      	vmovaps	ymm1, ymmword ptr [rcx + rax + 0x20]
      78:      	vmovaps	ymmword ptr [rdx + rax], ymm1
      7d:      	vmovaps	ymmword ptr [rdx + rax + 0x20], ymm0
      83:      	vzeroupper
      86:      	ret
0000000000000000 <dex_swizzle_yx_vec2d8_independent>:
       0:      	push	rbp
       1:      	sub	rsp, 0x110
       8:      	lea	rbp, [rsp + 0x80]
      10:      	and	rsp, -0x20
      14:      	test	r8, r8
      17:      	je	0xc2 <dex_swizzle_yx_vec2d8_independent+0xc2>
      1d:      	lea	rax, [rsp + 0x40]
      22:      	add	rcx, 0x40
      26:      	xor	r9d, r9d
      29:      	nop	dword ptr [rax]
      30:      	vmovaps	ymm0, ymmword ptr [rcx + r9]
      36:      	vmovaps	ymm1, ymmword ptr [rcx + r9 + 0x20]
      3d:      	vmovaps	ymmword ptr [rsp + 0x20], ymm1
      43:      	vmovaps	ymmword ptr [rsp], ymm0
      48:      	vmovaps	ymm0, ymmword ptr [rcx + r9 - 0x40]
      4f:      	vmovaps	ymm1, ymmword ptr [rcx + r9 - 0x20]
      56:      	vmovaps	ymmword ptr [rax + 0x20], ymm1
      5b:      	vmovaps	ymmword ptr [rax], ymm0
      5f:      	vmovaps	ymm0, ymmword ptr [rsp]
      64:      	vmovaps	ymm1, ymmword ptr [rsp + 0x20]
      6a:      	vmovaps	ymm2, ymmword ptr [rsp + 0x40]
      70:      	vmovaps	ymm3, ymmword ptr [rsp + 0x60]
      76:      	vmovaps	ymmword ptr [rsp + 0xe0], ymm3
      7f:      	vmovaps	ymmword ptr [rsp + 0xc0], ymm2
      88:      	vmovaps	ymmword ptr [rsp + 0xa0], ymm1
      91:      	vmovaps	ymmword ptr [rsp + 0x80], ymm0
      9a:      	vmovaps	ymmword ptr [rdx + r9 + 0x60], ymm3
      a1:      	vmovaps	ymmword ptr [rdx + r9 + 0x40], ymm2
      a8:      	vmovaps	ymmword ptr [rdx + r9 + 0x20], ymm1
      af:      	vmovaps	ymmword ptr [rdx + r9], ymm0
      b5:      	sub	r9, -0x80
      b9:      	dec	r8
      bc:      	jne	0x30 <dex_swizzle_yx_vec2d8_independent+0x30>
      c2:      	lea	rsp, [rbp + 0x90]
      c9:      	pop	rbp
      ca:      	vzeroupper
      cd:      	ret
0000000000000000 <dex_swizzle_yx_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0xfd <dex_swizzle_yx_vec2d_independent+0xfd>
       9:      	cmp	r8, 0x8
       d:      	jb	0x2f <dex_swizzle_yx_vec2d_independent+0x2f>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x4
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0x96 <dex_swizzle_yx_vec2d_independent+0x96>
      2f:      	xor	eax, eax
      31:      	mov	r9, rax
      34:      	or	r9, 0x1
      38:      	test	r8b, 0x1
      3c:      	je	0x51 <dex_swizzle_yx_vec2d_independent+0x51>
      3e:      	shl	rax, 0x4
      42:      	vpermilpd	xmm0, xmmword ptr [rcx + rax], 0x1 # xmm0 = mem[1,0]
      49:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      4e:      	mov	rax, r9
      51:      	cmp	r8, r9
      54:      	je	0xfd <dex_swizzle_yx_vec2d_independent+0xfd>
      5a:      	sub	r8, rax
      5d:      	shl	rax, 0x4
      61:      	add	rax, 0x10
      65:      	nop	word ptr cs:[rax + rax]
      70:      	vpermilpd	xmm0, xmmword ptr [rcx + rax - 0x10], 0x1 # xmm0 = mem[1,0]
      78:      	vmovupd	xmmword ptr [rdx + rax - 0x10], xmm0
      7e:      	vpermilpd	xmm0, xmmword ptr [rcx + rax], 0x1 # xmm0 = mem[1,0]
      85:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      8a:      	add	rax, 0x20
      8e:      	add	r8, -0x2
      92:      	jne	0x70 <dex_swizzle_yx_vec2d_independent+0x70>
      94:      	jmp	0xfd <dex_swizzle_yx_vec2d_independent+0xfd>
      96:      	mov	rax, r8
      99:      	and	rax, -0x8
      9d:      	mov	r9d, 0x40
      a3:      	mov	r10, rax
      a6:      	nop	word ptr cs:[rax + rax]
      b0:      	vpermilpd	ymm0, ymmword ptr [rcx + r9 - 0x20], 0x5 # ymm0 = mem[1,0,3,2]
      b8:      	vpermilpd	ymm1, ymmword ptr [rcx + r9 - 0x40], 0x5 # ymm1 = mem[1,0,3,2]
      c0:      	vpermilpd	ymm2, ymmword ptr [rcx + r9 + 0x20], 0x5 # ymm2 = mem[1,0,3,2]
      c8:      	vpermilpd	ymm3, ymmword ptr [rcx + r9], 0x5 # ymm3 = mem[1,0,3,2]
      cf:      	vmovupd	ymmword ptr [rdx + r9 - 0x40], ymm1
      d6:      	vmovupd	ymmword ptr [rdx + r9 - 0x20], ymm0
      dd:      	vmovupd	ymmword ptr [rdx + r9], ymm3
      e3:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm2
      ea:      	sub	r9, -0x80
      ee:      	add	r10, -0x8
      f2:      	jne	0xb0 <dex_swizzle_yx_vec2d_independent+0xb0>
      f4:      	cmp	r8, rax
      f7:      	jne	0x31 <dex_swizzle_yx_vec2d_independent+0x31>
      fd:      	vzeroupper
     100:      	ret
0000000000000000 <dex_swizzle_yx_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x83 <dex_swizzle_yx_vec2f4_independent+0x83>
       5:      	cmp	r8, 0x1
       9:      	jne	0xf <dex_swizzle_yx_vec2f4_independent+0xf>
       b:      	xor	eax, eax
       d:      	jmp	0x63 <dex_swizzle_yx_vec2f4_independent+0x63>
       f:      	mov	r9, r8
      12:      	and	r9, -0x2
      16:      	mov	r10d, 0x30
      1c:      	xor	eax, eax
      1e:      	nop
      20:      	vmovaps	xmm0, xmmword ptr [rcx + r10 - 0x30]
      27:      	vmovaps	xmm1, xmmword ptr [rcx + r10 - 0x20]
      2e:      	vmovaps	xmmword ptr [rdx + r10 - 0x30], xmm1
      35:      	vmovaps	xmmword ptr [rdx + r10 - 0x20], xmm0
      3c:      	vmovaps	xmm0, xmmword ptr [rcx + r10 - 0x10]
      43:      	vmovaps	xmm1, xmmword ptr [rcx + r10]
      49:      	vmovaps	xmmword ptr [rdx + r10 - 0x10], xmm1
      50:      	vmovaps	xmmword ptr [rdx + r10], xmm0
      56:      	add	rax, 0x2
      5a:      	add	r10, 0x40
      5e:      	cmp	r9, rax
      61:      	jne	0x20 <dex_swizzle_yx_vec2f4_independent+0x20>
      63:      	test	r8b, 0x1
      67:      	je	0x83 <dex_swizzle_yx_vec2f4_independent+0x83>
      69:      	shl	rax, 0x5
      6d:      	vmovaps	xmm0, xmmword ptr [rcx + rax]
      72:      	vmovaps	xmm1, xmmword ptr [rcx + rax + 0x10]
      78:      	vmovaps	xmmword ptr [rdx + rax], xmm1
      7d:      	vmovaps	xmmword ptr [rdx + rax + 0x10], xmm0
      83:      	ret
0000000000000000 <dex_swizzle_yx_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x83 <dex_swizzle_yx_vec2f8_independent+0x83>
       5:      	cmp	r8, 0x1
       9:      	jne	0xf <dex_swizzle_yx_vec2f8_independent+0xf>
       b:      	xor	eax, eax
       d:      	jmp	0x63 <dex_swizzle_yx_vec2f8_independent+0x63>
       f:      	mov	r9, r8
      12:      	and	r9, -0x2
      16:      	mov	r10d, 0x60
      1c:      	xor	eax, eax
      1e:      	nop
      20:      	vmovaps	ymm0, ymmword ptr [rcx + r10 - 0x60]
      27:      	vmovaps	ymm1, ymmword ptr [rcx + r10 - 0x40]
      2e:      	vmovaps	ymmword ptr [rdx + r10 - 0x60], ymm1
      35:      	vmovaps	ymmword ptr [rdx + r10 - 0x40], ymm0
      3c:      	vmovaps	ymm0, ymmword ptr [rcx + r10 - 0x20]
      43:      	vmovaps	ymm1, ymmword ptr [rcx + r10]
      49:      	vmovaps	ymmword ptr [rdx + r10 - 0x20], ymm1
      50:      	vmovaps	ymmword ptr [rdx + r10], ymm0
      56:      	add	rax, 0x2
      5a:      	sub	r10, -0x80
      5e:      	cmp	r9, rax
      61:      	jne	0x20 <dex_swizzle_yx_vec2f8_independent+0x20>
      63:      	test	r8b, 0x1
      67:      	je	0x83 <dex_swizzle_yx_vec2f8_independent+0x83>
      69:      	shl	rax, 0x6
      6d:      	vmovaps	ymm0, ymmword ptr [rcx + rax]
      72:      	vmovaps	ymm1, ymmword ptr [rcx + rax + 0x20]
      78:      	vmovaps	ymmword ptr [rdx + rax], ymm1
      7d:      	vmovaps	ymmword ptr [rdx + rax + 0x20], ymm0
      83:      	vzeroupper
      86:      	ret
0000000000000000 <dex_swizzle_yx_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0xc3 <dex_swizzle_yx_vec2f_independent+0xc3>
       9:      	cmp	r8, 0x4
       d:      	jb	0x2d <dex_swizzle_yx_vec2f_independent+0x2d>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	lea	r9, [rcx + 8*r8]
      17:      	cmp	rdx, r9
      1a:      	setb	r9b
      1e:      	cmp	rcx, rax
      21:      	setb	al
      24:      	test	r9b, al
      27:      	je	0xc7 <dex_swizzle_yx_vec2f_independent+0xc7>
      2d:      	xor	eax, eax
      2f:      	mov	r10, r8
      32:      	mov	r9, rax
      35:      	and	r10, 0x3
      39:      	je	0x59 <dex_swizzle_yx_vec2f_independent+0x59>
      3b:      	mov	r9, rax
      3e:      	nop
      40:      	vmovsd	xmm0, qword ptr [rcx + 8*r9]
      46:      	vshufps	xmm0, xmm0, xmm0, 0xe1  # xmm0 = xmm0[1,0,2,3]
      4b:      	vmovlps	qword ptr [rdx + 8*r9], xmm0
      51:      	inc	r9
      54:      	dec	r10
      57:      	jne	0x40 <dex_swizzle_yx_vec2f_independent+0x40>
      59:      	sub	rax, r8
      5c:      	cmp	rax, -0x4
      60:      	ja	0xc3 <dex_swizzle_yx_vec2f_independent+0xc3>
      62:      	nop	word ptr cs:[rax + rax]
      70:      	vmovsd	xmm0, qword ptr [rcx + 8*r9]
      76:      	vshufps	xmm0, xmm0, xmm0, 0xe1  # xmm0 = xmm0[1,0,2,3]
      7b:      	vmovlps	qword ptr [rdx + 8*r9], xmm0
      81:      	vmovsd	xmm0, qword ptr [rcx + 8*r9 + 0x8]
      88:      	vshufps	xmm0, xmm0, xmm0, 0xe1  # xmm0 = xmm0[1,0,2,3]
      8d:      	vmovlps	qword ptr [rdx + 8*r9 + 0x8], xmm0
      94:      	vmovsd	xmm0, qword ptr [rcx + 8*r9 + 0x10]
      9b:      	vshufps	xmm0, xmm0, xmm0, 0xe1  # xmm0 = xmm0[1,0,2,3]
      a0:      	vmovlps	qword ptr [rdx + 8*r9 + 0x10], xmm0
      a7:      	vmovsd	xmm0, qword ptr [rcx + 8*r9 + 0x18]
      ae:      	vshufps	xmm0, xmm0, xmm0, 0xe1  # xmm0 = xmm0[1,0,2,3]
      b3:      	vmovlps	qword ptr [rdx + 8*r9 + 0x18], xmm0
      ba:      	add	r9, 0x4
      be:      	cmp	r8, r9
      c1:      	jne	0x70 <dex_swizzle_yx_vec2f_independent+0x70>
      c3:      	vzeroupper
      c6:      	ret
      c7:      	cmp	r8, 0x10
      cb:      	jae	0xd1 <dex_swizzle_yx_vec2f_independent+0xd1>
      cd:      	xor	eax, eax
      cf:      	jmp	0x132 <dex_swizzle_yx_vec2f_independent+0x132>
      d1:      	mov	rax, r8
      d4:      	and	rax, -0x10
      d8:      	xor	r9d, r9d
      db:      	nop	dword ptr [rax + rax]
      e0:      	vpermilps	ymm0, ymmword ptr [rcx + 8*r9 + 0x20], 0xb1 # ymm0 = mem[1,0,3,2,5,4,7,6]
      e8:      	vpermilps	ymm1, ymmword ptr [rcx + 8*r9], 0xb1 # ymm1 = mem[1,0,3,2,5,4,7,6]
      ef:      	vpermilps	ymm2, ymmword ptr [rcx + 8*r9 + 0x60], 0xb1 # ymm2 = mem[1,0,3,2,5,4,7,6]
      f7:      	vpermilps	ymm3, ymmword ptr [rcx + 8*r9 + 0x40], 0xb1 # ymm3 = mem[1,0,3,2,5,4,7,6]
      ff:      	vmovups	ymmword ptr [rdx + 8*r9], ymm1
     105:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x20], ymm0
     10c:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x40], ymm3
     113:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x60], ymm2
     11a:      	add	r9, 0x10
     11e:      	cmp	rax, r9
     121:      	jne	0xe0 <dex_swizzle_yx_vec2f_independent+0xe0>
     123:      	cmp	r8, rax
     126:      	je	0xc3 <dex_swizzle_yx_vec2f_independent+0xc3>
     128:      	test	r8b, 0xc
     12c:      	je	0x2f <dex_swizzle_yx_vec2f_independent+0x2f>
     132:      	mov	r9, rax
     135:      	mov	rax, r8
     138:      	and	rax, -0x4
     13c:      	nop	dword ptr [rax]
     140:      	vpermilps	ymm0, ymmword ptr [rcx + 8*r9], 0xb1 # ymm0 = mem[1,0,3,2,5,4,7,6]
     147:      	vmovups	ymmword ptr [rdx + 8*r9], ymm0
     14d:      	add	r9, 0x4
     151:      	cmp	rax, r9
     154:      	jne	0x140 <dex_swizzle_yx_vec2f_independent+0x140>
     156:      	cmp	r8, rax
     159:      	je	0xc3 <dex_swizzle_yx_vec2f_independent+0xc3>
     15f:      	jmp	0x2f <dex_swizzle_yx_vec2f_independent+0x2f>
0000000000000000 <mag_add_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x78 <mag_add_vec2d2_independent+0x78>
       5:      	cmp	r8, 0x1
       9:      	jne	0xf <mag_add_vec2d2_independent+0xf>
       b:      	xor	eax, eax
       d:      	jmp	0x55 <mag_add_vec2d2_independent+0x55>
       f:      	mov	r9, r8
      12:      	and	r9, -0x2
      16:      	mov	r10d, 0x20
      1c:      	xor	eax, eax
      1e:      	nop
      20:      	vmovupd	ymm0, ymmword ptr [rcx + 2*r10 - 0x40]
      27:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx + 2*r10 - 0x20]
      2e:      	vmovupd	ymmword ptr [rdx + r10 - 0x20], ymm0
      35:      	vmovupd	ymm0, ymmword ptr [rcx + 2*r10]
      3b:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx + 2*r10 + 0x20]
      42:      	vmovupd	ymmword ptr [rdx + r10], ymm0
      48:      	add	rax, 0x2
      4c:      	add	r10, 0x40
      50:      	cmp	r9, rax
      53:      	jne	0x20 <mag_add_vec2d2_independent+0x20>
      55:      	test	r8b, 0x1
      59:      	je	0x78 <mag_add_vec2d2_independent+0x78>
      5b:      	mov	r8, rax
      5e:      	shl	r8, 0x6
      62:      	shl	rax, 0x5
      66:      	vmovupd	ymm0, ymmword ptr [rcx + r8]
      6c:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx + r8 + 0x20]
      73:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      78:      	vzeroupper
      7b:      	ret
0000000000000000 <mag_add_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0xcc <mag_add_vec2d4_independent+0xcc>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <mag_add_vec2d4_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x95 <mag_add_vec2d4_independent+0x95>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0x60
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	vmovupd	ymm0, ymmword ptr [rcx + 2*r10 - 0xc0]
      3a:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx + 2*r10 - 0x80]
      41:      	vmovupd	ymm1, ymmword ptr [rcx + 2*r10 - 0xa0]
      4b:      	vaddpd	ymm1, ymm1, ymmword ptr [rcx + 2*r10 - 0x60]
      52:      	vmovupd	ymmword ptr [rdx + r10 - 0x60], ymm0
      59:      	vmovupd	ymmword ptr [rdx + r10 - 0x40], ymm1
      60:      	vmovupd	ymm0, ymmword ptr [rcx + 2*r10 - 0x40]
      67:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx + 2*r10]
      6d:      	vmovupd	ymm1, ymmword ptr [rcx + 2*r10 - 0x20]
      74:      	vaddpd	ymm1, ymm1, ymmword ptr [rcx + 2*r10 + 0x20]
      7b:      	vmovupd	ymmword ptr [rdx + r10 - 0x20], ymm0
      82:      	vmovupd	ymmword ptr [rdx + r10], ymm1
      88:      	add	rax, 0x2
      8c:      	sub	r10, -0x80
      90:      	cmp	r9, rax
      93:      	jne	0x30 <mag_add_vec2d4_independent+0x30>
      95:      	test	r8b, 0x1
      99:      	je	0xcc <mag_add_vec2d4_independent+0xcc>
      9b:      	mov	r8, rax
      9e:      	shl	r8, 0x7
      a2:      	shl	rax, 0x6
      a6:      	vmovupd	ymm0, ymmword ptr [rcx + r8]
      ac:      	vmovupd	ymm1, ymmword ptr [rcx + r8 + 0x20]
      b3:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx + r8 + 0x40]
      ba:      	vaddpd	ymm1, ymm1, ymmword ptr [rcx + r8 + 0x60]
      c1:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      c6:      	vmovupd	ymmword ptr [rdx + rax + 0x20], ymm1
      cc:      	vzeroupper
      cf:      	ret
0000000000000000 <mag_add_vec2d8_independent>:
       0:      	test	r8, r8
       3:      	je	0x65 <mag_add_vec2d8_independent+0x65>
       5:      	mov	eax, 0x60
       a:      	nop	word ptr [rax + rax]
      10:      	vmovupd	ymm0, ymmword ptr [rcx + 2*rax - 0xc0]
      19:      	vmovupd	ymm1, ymmword ptr [rcx + 2*rax - 0xa0]
      22:      	vmovupd	ymm2, ymmword ptr [rcx + 2*rax - 0x80]
      28:      	vmovupd	ymm3, ymmword ptr [rcx + 2*rax - 0x60]
      2e:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx + 2*rax - 0x40]
      34:      	vaddpd	ymm1, ymm1, ymmword ptr [rcx + 2*rax - 0x20]
      3a:      	vaddpd	ymm2, ymm2, ymmword ptr [rcx + 2*rax]
      3f:      	vaddpd	ymm3, ymm3, ymmword ptr [rcx + 2*rax + 0x20]
      45:      	vmovupd	ymmword ptr [rdx + rax - 0x60], ymm0
      4b:      	vmovupd	ymmword ptr [rdx + rax - 0x40], ymm1
      51:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm2
      57:      	vmovupd	ymmword ptr [rdx + rax], ymm3
      5c:      	sub	rax, -0x80
      60:      	dec	r8
      63:      	jne	0x10 <mag_add_vec2d8_independent+0x10>
      65:      	vzeroupper
      68:      	ret
0000000000000000 <mag_add_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x27 <mag_add_vec2d_dependent+0x27>
       5:      	cmp	r8, 0x1
       9:      	jne	0x39 <mag_add_vec2d_dependent+0x39>
       b:      	vmovsd	xmm1, qword ptr [rip]   # 0x13 <mag_add_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x5
      1c:      	test	r8b, 0x1
      20:      	jne	0xa1 <mag_add_vec2d_dependent+0xa1>
      22:      	jmp	0xb0 <mag_add_vec2d_dependent+0xb0>
      27:      	vxorps	xmm0, xmm0, xmm0
      2b:      	vxorps	xmm1, xmm1, xmm1
      2f:      	vmovsd	qword ptr [rdx], xmm0
      33:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      38:      	ret
      39:      	mov	r9, r8
      3c:      	and	r9, -0x2
      40:      	lea	r10, [rcx + 0x30]
      44:      	vmovsd	xmm0, qword ptr [rip]   # 0x4c <mag_add_vec2d_dependent+0x4c>
		0000000000000048:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      4c:      	xor	eax, eax
      4e:      	vmovsd	xmm1, qword ptr [rip]   # 0x56 <mag_add_vec2d_dependent+0x56>
		0000000000000052:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      56:      	nop	word ptr cs:[rax + rax]
      60:      	vmulsd	xmm0, xmm0, xmm1
      64:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x20]
      6a:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x30]
      70:      	vmulsd	xmm0, xmm0, xmm1
      74:      	vaddsd	xmm0, xmm0, qword ptr [r10]
      79:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x10]
      7f:      	add	rax, 0x2
      83:      	add	r10, 0x40
      87:      	cmp	r9, rax
      8a:      	jne	0x60 <mag_add_vec2d_dependent+0x60>
      8c:      	vmulsd	xmm1, xmm0, qword ptr [rip] # 0x94 <mag_add_vec2d_dependent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      94:      	mov	r9, r8
      97:      	shl	r9, 0x5
      9b:      	test	r8b, 0x1
      9f:      	je	0xb0 <mag_add_vec2d_dependent+0xb0>
      a1:      	shl	rax, 0x5
      a5:      	vaddsd	xmm0, xmm1, qword ptr [rcx + rax + 0x10]
      ab:      	vaddsd	xmm0, xmm0, qword ptr [rcx + rax]
      b0:      	vmovsd	xmm1, qword ptr [rcx + r9 - 0x18]
      b7:      	vaddsd	xmm1, xmm1, qword ptr [rcx + r9 - 0x8]
      be:      	vmovsd	qword ptr [rdx], xmm0
      c2:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      c7:      	ret
0000000000000000 <mag_add_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x162 <mag_add_vec2d_independent+0x162>
       9:      	cmp	r8, 0x8
       d:      	jb	0x39 <mag_add_vec2d_independent+0x39>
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
      33:      	je	0xc1 <mag_add_vec2d_independent+0xc1>
      39:      	xor	eax, eax
      3b:      	mov	r9, rax
      3e:      	or	r9, 0x1
      42:      	test	r8b, 0x1
      46:      	je	0x68 <mag_add_vec2d_independent+0x68>
      48:      	mov	r10, rax
      4b:      	shl	r10, 0x5
      4f:      	shl	rax, 0x4
      53:      	vmovupd	xmm0, xmmword ptr [rcx + r10]
      59:      	vaddpd	xmm0, xmm0, xmmword ptr [rcx + r10 + 0x10]
      60:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      65:      	mov	rax, r9
      68:      	cmp	r8, r9
      6b:      	je	0x162 <mag_add_vec2d_independent+0x162>
      71:      	sub	r8, rax
      74:      	mov	r9, rax
      77:      	shl	r9, 0x5
      7b:      	add	rcx, r9
      7e:      	shl	rax, 0x4
      82:      	add	rdx, rax
      85:      	mov	eax, 0x10
      8a:      	nop	word ptr [rax + rax]
      90:      	vmovupd	xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      96:      	vaddpd	xmm0, xmm0, xmmword ptr [rcx + 2*rax - 0x10]
      9c:      	vmovupd	xmmword ptr [rdx + rax - 0x10], xmm0
      a2:      	vmovupd	xmm0, xmmword ptr [rcx + 2*rax]
      a7:      	vaddpd	xmm0, xmm0, xmmword ptr [rcx + 2*rax + 0x10]
      ad:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      b2:      	add	rax, 0x20
      b6:      	add	r8, -0x2
      ba:      	jne	0x90 <mag_add_vec2d_independent+0x90>
      bc:      	jmp	0x162 <mag_add_vec2d_independent+0x162>
      c1:      	mov	rax, r8
      c4:      	and	rax, -0x4
      c8:      	xor	r9d, r9d
      cb:      	mov	r10, rax
      ce:      	nop
      d0:      	vmovupd	ymm0, ymmword ptr [rcx + 2*r9]
      d6:      	vmovupd	ymm1, ymmword ptr [rcx + 2*r9 + 0x20]
      dd:      	vmovupd	ymm2, ymmword ptr [rcx + 2*r9 + 0x40]
      e4:      	vmovupd	ymm3, ymmword ptr [rcx + 2*r9 + 0x60]
      eb:      	vperm2f128	ymm4, ymm0, ymm2, 0x20 # ymm4 = ymm0[0,1],ymm2[0,1]
      f1:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
      f7:      	vperm2f128	ymm0, ymm0, ymm2, 0x31 # ymm0 = ymm0[2,3],ymm2[2,3]
      fd:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
     103:      	vunpcklpd	ymm2, ymm4, ymm5 # ymm2 = ymm4[0],ymm5[0],ymm4[2],ymm5[2]
     107:      	vunpcklpd	ymm3, ymm0, ymm1 # ymm3 = ymm0[0],ymm1[0],ymm0[2],ymm1[2]
     10b:      	vaddpd	ymm2, ymm2, ymm3
     10f:      	vunpckhpd	ymm3, ymm4, ymm5 # ymm3 = ymm4[1],ymm5[1],ymm4[3],ymm5[3]
     113:      	vunpckhpd	ymm0, ymm0, ymm1 # ymm0 = ymm0[1],ymm1[1],ymm0[3],ymm1[3]
     117:      	vaddpd	ymm0, ymm3, ymm0
     11b:      	vpermpd	ymm1, ymm0, 0x60        # ymm1 = ymm0[0,0,2,1]
     121:      	vpermpd	ymm3, ymm2, 0xd4        # ymm3 = ymm2[0,1,1,3]
     127:      	vblendpd	ymm1, ymm3, ymm1, 0xa   # ymm1 = ymm3[0],ymm1[1],ymm3[2],ymm1[3]
     12d:      	vpermpd	ymm0, ymm0, 0xe6        # ymm0 = ymm0[2,1,2,3]
     133:      	vpermpd	ymm2, ymm2, 0xe6        # ymm2 = ymm2[2,1,2,3]
     139:      	vshufpd	ymm0, ymm2, ymm0, 0xc   # ymm0 = ymm2[0],ymm0[0],ymm2[3],ymm0[3]
     13e:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm0
     145:      	vmovupd	ymmword ptr [rdx + r9], ymm1
     14b:      	add	r9, 0x40
     14f:      	add	r10, -0x4
     153:      	jne	0xd0 <mag_add_vec2d_independent+0xd0>
     159:      	cmp	r8, rax
     15c:      	jne	0x3b <mag_add_vec2d_independent+0x3b>
     162:      	vzeroupper
     165:      	ret
0000000000000000 <mag_add_vec2f4_independent>:
       0:      	sub	rsp, 0x138
       7:      	vmovaps	xmmword ptr [rsp + 0x120], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0x110], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0x100], xmm13
      22:      	vmovaps	xmmword ptr [rsp + 0xf0], xmm12
      2b:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm11
      34:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm10
      3d:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm9
      46:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm8
      4f:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm7
      58:      	vmovaps	xmmword ptr [rsp + 0x90], xmm6
      61:      	test	r8, r8
      64:      	je	0x146 <mag_add_vec2f4_independent+0x146>
      6a:      	cmp	r8, 0x4
      6e:      	jb	0x9a <mag_add_vec2f4_independent+0x9a>
      70:      	mov	rax, r8
      73:      	shl	rax, 0x5
      77:      	add	rax, rdx
      7a:      	mov	r9, r8
      7d:      	shl	r9, 0x6
      81:      	add	r9, rcx
      84:      	cmp	rdx, r9
      87:      	setb	r9b
      8b:      	cmp	rcx, rax
      8e:      	setb	al
      91:      	test	r9b, al
      94:      	je	0x1ab <mag_add_vec2f4_independent+0x1ab>
      9a:      	xor	eax, eax
      9c:      	sub	r8, rax
      9f:      	shl	rax, 0x5
      a3:      	nop	word ptr cs:[rax + rax]
      b0:      	vmovdqu	ymm0, ymmword ptr [rcx + 2*rax]
      b5:      	vmovdqu	ymm1, ymmword ptr [rcx + 2*rax + 0x20]
      bb:      	vpmovzxdq	ymm2, xmmword ptr [rcx + 2*rax + 0x20]
      c2:      	vpsrlq	ymm3, ymm1, 0x20
      c7:      	vpermq	ymm4, ymm1, 0xd4        # ymm4 = ymm1[0,1,1,3]
      cd:      	vpblendd	ymm2, ymm4, ymm2, 0xcc  # ymm2 = ymm4[0,1],ymm2[2,3],ymm4[4,5],ymm2[6,7]
      d3:      	vpermq	ymm1, ymm1, 0xf6        # ymm1 = ymm1[2,1,3,3]
      d9:      	vpermq	ymm3, ymm3, 0xe8        # ymm3 = ymm3[0,2,2,3]
      df:      	vpblendd	ymm1, ymm1, ymm3, 0xcc  # ymm1 = ymm1[0,1],ymm3[2,3],ymm1[4,5],ymm3[6,7]
      e5:      	vperm2i128	ymm3, ymm2, ymm1, 0x31 # ymm3 = ymm2[2,3],ymm1[2,3]
      eb:      	vinserti128	ymm1, ymm2, xmm1, 0x1
      f1:      	vshufps	ymm1, ymm1, ymm3, 0x88  # ymm1 = ymm1[0,2],ymm3[0,2],ymm1[4,6],ymm3[4,6]
      f6:      	vpsrlq	ymm2, ymm0, 0x20
      fb:      	vpmovzxdq	ymm3, xmmword ptr [rcx + 2*rax]
     101:      	vpermq	ymm4, ymm0, 0xd4        # ymm4 = ymm0[0,1,1,3]
     107:      	vpblendd	ymm3, ymm4, ymm3, 0xcc  # ymm3 = ymm4[0,1],ymm3[2,3],ymm4[4,5],ymm3[6,7]
     10d:      	vpermq	ymm0, ymm0, 0xf6        # ymm0 = ymm0[2,1,3,3]
     113:      	vpermq	ymm2, ymm2, 0xe8        # ymm2 = ymm2[0,2,2,3]
     119:      	vpblendd	ymm0, ymm0, ymm2, 0xcc  # ymm0 = ymm0[0,1],ymm2[2,3],ymm0[4,5],ymm2[6,7]
     11f:      	vperm2i128	ymm2, ymm3, ymm0, 0x31 # ymm2 = ymm3[2,3],ymm0[2,3]
     125:      	vinserti128	ymm0, ymm3, xmm0, 0x1
     12b:      	vshufps	ymm0, ymm0, ymm2, 0x88  # ymm0 = ymm0[0,2],ymm2[0,2],ymm0[4,6],ymm2[4,6]
     130:      	vaddps	ymm0, ymm0, ymm1
     134:      	vmovups	ymmword ptr [rdx + rax], ymm0
     139:      	add	rax, 0x20
     13d:      	dec	r8
     140:      	jne	0xb0 <mag_add_vec2f4_independent+0xb0>
     146:      	vmovaps	xmm6, xmmword ptr [rsp + 0x90]
     14f:      	vmovaps	xmm7, xmmword ptr [rsp + 0xa0]
     158:      	vmovaps	xmm8, xmmword ptr [rsp + 0xb0]
     161:      	vmovaps	xmm9, xmmword ptr [rsp + 0xc0]
     16a:      	vmovaps	xmm10, xmmword ptr [rsp + 0xd0]
     173:      	vmovaps	xmm11, xmmword ptr [rsp + 0xe0]
     17c:      	vmovaps	xmm12, xmmword ptr [rsp + 0xf0]
     185:      	vmovaps	xmm13, xmmword ptr [rsp + 0x100]
     18e:      	vmovaps	xmm14, xmmword ptr [rsp + 0x110]
     197:      	vmovaps	xmm15, xmmword ptr [rsp + 0x120]
     1a0:      	add	rsp, 0x138
     1a7:      	vzeroupper
     1aa:      	ret
     1ab:      	mov	rax, r8
     1ae:      	and	rax, -0x4
     1b2:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x1bb <mag_add_vec2f4_independent+0x1bb>
		00000000000001b7:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     1bb:      	vmovups	ymmword ptr [rsp + 0x70], ymm0
     1c1:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x1ca <mag_add_vec2f4_independent+0x1ca>
		00000000000001c6:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     1ca:      	vmovups	ymmword ptr [rsp + 0x50], ymm0
     1d0:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x1d9 <mag_add_vec2f4_independent+0x1d9>
		00000000000001d5:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     1d9:      	vmovups	ymmword ptr [rsp + 0x30], ymm0
     1df:      	xor	r9d, r9d
     1e2:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x1eb <mag_add_vec2f4_independent+0x1eb>
		00000000000001e7:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     1eb:      	vmovups	ymmword ptr [rsp + 0x10], ymm0
     1f1:      	mov	r10, rax
     1f4:      	nop	word ptr cs:[rax + rax]
     200:      	vmovsd	xmm4, qword ptr [rcx + 2*r9 + 0xc0]
     20a:      	vmovsd	xmm5, qword ptr [rcx + 2*r9 + 0x80]
     214:      	vmovlhps	xmm5, xmm5, xmm4        # xmm5 = xmm5[0],xmm4[0]
     218:      	vmovsd	xmm4, qword ptr [rcx + 2*r9 + 0x40]
     21f:      	vmovsd	xmm6, qword ptr [rcx + 2*r9]
     225:      	vmovlhps	xmm10, xmm6, xmm4       # xmm10 = xmm6[0],xmm4[0]
     229:      	vmovsd	xmm4, qword ptr [rcx + 2*r9 + 0xe0]
     233:      	vmovsd	xmm6, qword ptr [rcx + 2*r9 + 0xa0]
     23d:      	vmovlhps	xmm0, xmm6, xmm4        # xmm0 = xmm6[0],xmm4[0]
     241:      	vmovaps	xmmword ptr [rsp], xmm0
     246:      	vmovsd	xmm6, qword ptr [rcx + 2*r9 + 0x60]
     24d:      	vmovsd	xmm7, qword ptr [rcx + 2*r9 + 0x20]
     254:      	vmovlhps	xmm7, xmm7, xmm6        # xmm7 = xmm7[0],xmm6[0]
     258:      	vmovsd	xmm6, qword ptr [rcx + 2*r9 + 0xc8]
     262:      	vmovsd	xmm8, qword ptr [rcx + 2*r9 + 0x88]
     26c:      	vmovlhps	xmm13, xmm8, xmm6       # xmm13 = xmm8[0],xmm6[0]
     270:      	vmovsd	xmm6, qword ptr [rcx + 2*r9 + 0x48]
     277:      	vmovsd	xmm8, qword ptr [rcx + 2*r9 + 0x8]
     27e:      	vmovlhps	xmm15, xmm8, xmm6       # xmm15 = xmm8[0],xmm6[0]
     282:      	vmovsd	xmm6, qword ptr [rcx + 2*r9 + 0xe8]
     28c:      	vmovsd	xmm8, qword ptr [rcx + 2*r9 + 0xa8]
     296:      	vmovlhps	xmm11, xmm8, xmm6       # xmm11 = xmm8[0],xmm6[0]
     29a:      	vmovsd	xmm6, qword ptr [rcx + 2*r9 + 0x68]
     2a1:      	vmovsd	xmm8, qword ptr [rcx + 2*r9 + 0x28]
     2a8:      	vmovlhps	xmm14, xmm8, xmm6       # xmm14 = xmm8[0],xmm6[0]
     2ac:      	vmovsd	xmm6, qword ptr [rcx + 2*r9 + 0xd0]
     2b6:      	vmovsd	xmm8, qword ptr [rcx + 2*r9 + 0x90]
     2c0:      	vmovlhps	xmm8, xmm8, xmm6        # xmm8 = xmm8[0],xmm6[0]
     2c4:      	vmovsd	xmm6, qword ptr [rcx + 2*r9 + 0x50]
     2cb:      	vmovsd	xmm9, qword ptr [rcx + 2*r9 + 0x10]
     2d2:      	vmovlhps	xmm12, xmm9, xmm6       # xmm12 = xmm9[0],xmm6[0]
     2d6:      	vmovsd	xmm6, qword ptr [rcx + 2*r9 + 0xf0]
     2e0:      	vmovsd	xmm9, qword ptr [rcx + 2*r9 + 0xb0]
     2ea:      	vmovlhps	xmm6, xmm9, xmm6        # xmm6 = xmm9[0],xmm6[0]
     2ee:      	vmovsd	xmm9, qword ptr [rcx + 2*r9 + 0x70]
     2f5:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x30]
     2fc:      	vmovlhps	xmm9, xmm0, xmm9        # xmm9 = xmm0[0],xmm9[0]
     301:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xd8]
     30b:      	vmovsd	xmm1, qword ptr [rcx + 2*r9 + 0x98]
     315:      	vmovlhps	xmm0, xmm1, xmm0        # xmm0 = xmm1[0],xmm0[0]
     319:      	vmovsd	xmm1, qword ptr [rcx + 2*r9 + 0x58]
     320:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x18]
     327:      	vmovlhps	xmm1, xmm2, xmm1        # xmm1 = xmm2[0],xmm1[0]
     32b:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0xf8]
     335:      	vmovsd	xmm3, qword ptr [rcx + 2*r9 + 0xb8]
     33f:      	vmovlhps	xmm2, xmm3, xmm2        # xmm2 = xmm3[0],xmm2[0]
     343:      	vmovsd	xmm3, qword ptr [rcx + 2*r9 + 0x78]
     34a:      	vmovsd	xmm4, qword ptr [rcx + 2*r9 + 0x38]
     351:      	vmovlhps	xmm3, xmm4, xmm3        # xmm3 = xmm4[0],xmm3[0]
     355:      	vshufps	xmm4, xmm10, xmm5, 0xdd # xmm4 = xmm10[1,3],xmm5[1,3]
     35a:      	vshufps	xmm5, xmm10, xmm5, 0x88 # xmm5 = xmm10[0,2],xmm5[0,2]
     35f:      	vinsertf128	ymm4, ymm5, xmm4, 0x1
     365:      	vshufps	xmm5, xmm15, xmm13, 0xdd # xmm5 = xmm15[1,3],xmm13[1,3]
     36b:      	vshufps	xmm10, xmm15, xmm13, 0x88 # xmm10 = xmm15[0,2],xmm13[0,2]
     371:      	vinsertf128	ymm5, ymm10, xmm5, 0x1
     377:      	vmovaps	xmm13, xmmword ptr [rsp]
     37c:      	vshufps	xmm10, xmm7, xmm13, 0xdd # xmm10 = xmm7[1,3],xmm13[1,3]
     382:      	vshufps	xmm7, xmm7, xmm13, 0x88 # xmm7 = xmm7[0,2],xmm13[0,2]
     388:      	vinsertf128	ymm7, ymm7, xmm10, 0x1
     38e:      	vaddps	ymm4, ymm4, ymm7
     392:      	vshufps	xmm7, xmm14, xmm11, 0xdd # xmm7 = xmm14[1,3],xmm11[1,3]
     398:      	vshufps	xmm10, xmm14, xmm11, 0x88 # xmm10 = xmm14[0,2],xmm11[0,2]
     39e:      	vinsertf128	ymm7, ymm10, xmm7, 0x1
     3a4:      	vaddps	ymm5, ymm5, ymm7
     3a8:      	vshufps	xmm7, xmm1, xmm0, 0xdd  # xmm7 = xmm1[1,3],xmm0[1,3]
     3ad:      	vshufps	xmm0, xmm1, xmm0, 0x88  # xmm0 = xmm1[0,2],xmm0[0,2]
     3b2:      	vinsertf128	ymm0, ymm0, xmm7, 0x1
     3b8:      	vshufps	xmm1, xmm12, xmm8, 0xdd # xmm1 = xmm12[1,3],xmm8[1,3]
     3be:      	vshufps	xmm7, xmm12, xmm8, 0x88 # xmm7 = xmm12[0,2],xmm8[0,2]
     3c4:      	vinsertf128	ymm1, ymm7, xmm1, 0x1
     3ca:      	vshufps	xmm7, xmm3, xmm2, 0xdd  # xmm7 = xmm3[1,3],xmm2[1,3]
     3cf:      	vshufps	xmm2, xmm3, xmm2, 0x88  # xmm2 = xmm3[0,2],xmm2[0,2]
     3d4:      	vinsertf128	ymm2, ymm2, xmm7, 0x1
     3da:      	vaddps	ymm7, ymm0, ymm2
     3de:      	vshufps	xmm0, xmm9, xmm6, 0xdd  # xmm0 = xmm9[1,3],xmm6[1,3]
     3e3:      	vshufps	xmm2, xmm9, xmm6, 0x88  # xmm2 = xmm9[0,2],xmm6[0,2]
     3e8:      	vinsertf128	ymm0, ymm2, xmm0, 0x1
     3ee:      	vaddps	ymm6, ymm1, ymm0
     3f2:      	vmovups	ymm3, ymmword ptr [rsp + 0x70]
     3f8:      	vpermps	ymm0, ymm3, ymm7
     3fd:      	vpermps	ymm1, ymm3, ymm6
     402:      	vblendps	ymm0, ymm1, ymm0, 0xc0  # ymm0 = ymm1[0,1,2,3,4,5],ymm0[6,7]
     408:      	vextractf128	xmm1, ymm4, 0x1
     40e:      	vunpcklps	xmm2, xmm4, xmm1 # xmm2 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
     412:      	vpermps	ymm3, ymm3, ymm5
     417:      	vblendps	xmm2, xmm3, xmm2, 0x3   # xmm2 = xmm2[0,1],xmm3[2,3]
     41d:      	vblendps	ymm8, ymm2, ymm0, 0xf0  # ymm8 = ymm2[0,1,2,3],ymm0[4,5,6,7]
     423:      	vmovups	ymm9, ymmword ptr [rsp + 0x50]
     429:      	vpermps	ymm0, ymm9, ymm7
     42e:      	vpermps	ymm2, ymm9, ymm6
     433:      	vblendps	ymm0, ymm2, ymm0, 0xc0  # ymm0 = ymm2[0,1,2,3,4,5],ymm0[6,7]
     439:      	vextractf128	xmm2, ymm5, 0x1
     43f:      	vunpcklps	xmm3, xmm5, xmm2 # xmm3 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     443:      	vpermps	ymm9, ymm9, ymm4
     448:      	vblendps	xmm3, xmm3, xmm9, 0x3   # xmm3 = xmm9[0,1],xmm3[2,3]
     44e:      	vblendps	ymm0, ymm3, ymm0, 0xf0  # ymm0 = ymm3[0,1,2,3],ymm0[4,5,6,7]
     454:      	vmovups	ymm10, ymmword ptr [rsp + 0x30]
     45a:      	vpermps	ymm3, ymm10, ymm7
     45f:      	vpermps	ymm9, ymm10, ymm6
     464:      	vblendps	ymm3, ymm9, ymm3, 0xc0  # ymm3 = ymm9[0,1,2,3,4,5],ymm3[6,7]
     46a:      	vunpckhps	xmm1, xmm4, xmm1 # xmm1 = xmm4[2],xmm1[2],xmm4[3],xmm1[3]
     46e:      	vpermps	ymm9, ymm10, ymm5
     473:      	vblendps	xmm1, xmm9, xmm1, 0x3   # xmm1 = xmm1[0,1],xmm9[2,3]
     479:      	vblendps	ymm1, ymm1, ymm3, 0xf0  # ymm1 = ymm1[0,1,2,3],ymm3[4,5,6,7]
     47f:      	vmovups	ymm9, ymmword ptr [rsp + 0x10]
     485:      	vpermps	ymm3, ymm9, ymm7
     48a:      	vpermps	ymm6, ymm9, ymm6
     48f:      	vblendps	ymm3, ymm6, ymm3, 0xc0  # ymm3 = ymm6[0,1,2,3,4,5],ymm3[6,7]
     495:      	vunpckhps	xmm2, xmm5, xmm2 # xmm2 = xmm5[2],xmm2[2],xmm5[3],xmm2[3]
     499:      	vpermps	ymm4, ymm9, ymm4
     49e:      	vblendps	xmm2, xmm2, xmm4, 0x3   # xmm2 = xmm4[0,1],xmm2[2,3]
     4a4:      	vblendps	ymm2, ymm2, ymm3, 0xf0  # ymm2 = ymm2[0,1,2,3],ymm3[4,5,6,7]
     4aa:      	vmovups	ymmword ptr [rdx + r9 + 0x60], ymm2
     4b1:      	vmovups	ymmword ptr [rdx + r9 + 0x40], ymm1
     4b8:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm0
     4bf:      	vmovups	ymmword ptr [rdx + r9], ymm8
     4c5:      	sub	r9, -0x80
     4c9:      	add	r10, -0x4
     4cd:      	jne	0x200 <mag_add_vec2f4_independent+0x200>
     4d3:      	cmp	r8, rax
     4d6:      	je	0x146 <mag_add_vec2f4_independent+0x146>
     4dc:      	jmp	0x9c <mag_add_vec2f4_independent+0x9c>
0000000000000000 <mag_add_vec2f8_independent>:
       0:      	sub	rsp, 0x18
       4:      	vmovdqa	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0x142 <mag_add_vec2f8_independent+0x142>
      12:      	mov	eax, 0x20
      17:      	nop	word ptr [rax + rax]
      20:      	vmovdqu	ymm1, ymmword ptr [rcx + 2*rax - 0x40]
      26:      	vmovdqu	ymm0, ymmword ptr [rcx + 2*rax - 0x20]
      2c:      	vmovdqu	ymm2, ymmword ptr [rcx + 2*rax]
      31:      	vmovdqu	ymm3, ymmword ptr [rcx + 2*rax + 0x20]
      37:      	vpmovzxdq	ymm4, xmmword ptr [rcx + 2*rax]
      3d:      	vpsrlq	ymm5, ymm2, 0x20
      42:      	vpermq	ymm6, ymm2, 0xd4        # ymm6 = ymm2[0,1,1,3]
      48:      	vpblendd	ymm4, ymm6, ymm4, 0xcc  # ymm4 = ymm6[0,1],ymm4[2,3],ymm6[4,5],ymm4[6,7]
      4e:      	vpermq	ymm2, ymm2, 0xf6        # ymm2 = ymm2[2,1,3,3]
      54:      	vpermq	ymm5, ymm5, 0xe8        # ymm5 = ymm5[0,2,2,3]
      5a:      	vpblendd	ymm2, ymm2, ymm5, 0xcc  # ymm2 = ymm2[0,1],ymm5[2,3],ymm2[4,5],ymm5[6,7]
      60:      	vperm2i128	ymm5, ymm4, ymm2, 0x31 # ymm5 = ymm4[2,3],ymm2[2,3]
      66:      	vinserti128	ymm2, ymm4, xmm2, 0x1
      6c:      	vshufps	ymm2, ymm2, ymm5, 0x88  # ymm2 = ymm2[0,2],ymm5[0,2],ymm2[4,6],ymm5[4,6]
      71:      	vpsrlq	ymm4, ymm1, 0x20
      76:      	vpmovzxdq	ymm5, xmmword ptr [rcx + 2*rax - 0x40]
      7d:      	vpermq	ymm6, ymm1, 0xd4        # ymm6 = ymm1[0,1,1,3]
      83:      	vpblendd	ymm5, ymm6, ymm5, 0xcc  # ymm5 = ymm6[0,1],ymm5[2,3],ymm6[4,5],ymm5[6,7]
      89:      	vpermq	ymm1, ymm1, 0xf6        # ymm1 = ymm1[2,1,3,3]
      8f:      	vpermq	ymm4, ymm4, 0xe8        # ymm4 = ymm4[0,2,2,3]
      95:      	vpblendd	ymm1, ymm1, ymm4, 0xcc  # ymm1 = ymm1[0,1],ymm4[2,3],ymm1[4,5],ymm4[6,7]
      9b:      	vperm2i128	ymm4, ymm5, ymm1, 0x31 # ymm4 = ymm5[2,3],ymm1[2,3]
      a1:      	vinserti128	ymm1, ymm5, xmm1, 0x1
      a7:      	vshufps	ymm1, ymm1, ymm4, 0x88  # ymm1 = ymm1[0,2],ymm4[0,2],ymm1[4,6],ymm4[4,6]
      ac:      	vaddps	ymm1, ymm1, ymm2
      b0:      	vpsrlq	ymm2, ymm3, 0x20
      b5:      	vpmovzxdq	ymm4, xmmword ptr [rcx + 2*rax + 0x20]
      bc:      	vpermq	ymm5, ymm3, 0xd4        # ymm5 = ymm3[0,1,1,3]
      c2:      	vpblendd	ymm4, ymm5, ymm4, 0xcc  # ymm4 = ymm5[0,1],ymm4[2,3],ymm5[4,5],ymm4[6,7]
      c8:      	vpermq	ymm3, ymm3, 0xf6        # ymm3 = ymm3[2,1,3,3]
      ce:      	vpermq	ymm2, ymm2, 0xe8        # ymm2 = ymm2[0,2,2,3]
      d4:      	vpblendd	ymm2, ymm3, ymm2, 0xcc  # ymm2 = ymm3[0,1],ymm2[2,3],ymm3[4,5],ymm2[6,7]
      da:      	vperm2i128	ymm3, ymm4, ymm2, 0x31 # ymm3 = ymm4[2,3],ymm2[2,3]
      e0:      	vinserti128	ymm2, ymm4, xmm2, 0x1
      e6:      	vshufps	ymm2, ymm2, ymm3, 0x88  # ymm2 = ymm2[0,2],ymm3[0,2],ymm2[4,6],ymm3[4,6]
      eb:      	vpsrlq	ymm3, ymm0, 0x20
      f0:      	vpmovzxdq	ymm4, xmmword ptr [rcx + 2*rax - 0x20]
      f7:      	vpermq	ymm5, ymm0, 0xd4        # ymm5 = ymm0[0,1,1,3]
      fd:      	vpblendd	ymm4, ymm5, ymm4, 0xcc  # ymm4 = ymm5[0,1],ymm4[2,3],ymm5[4,5],ymm4[6,7]
     103:      	vpermq	ymm0, ymm0, 0xf6        # ymm0 = ymm0[2,1,3,3]
     109:      	vpermq	ymm3, ymm3, 0xe8        # ymm3 = ymm3[0,2,2,3]
     10f:      	vpblendd	ymm0, ymm0, ymm3, 0xcc  # ymm0 = ymm0[0,1],ymm3[2,3],ymm0[4,5],ymm3[6,7]
     115:      	vperm2i128	ymm3, ymm4, ymm0, 0x31 # ymm3 = ymm4[2,3],ymm0[2,3]
     11b:      	vinserti128	ymm0, ymm4, xmm0, 0x1
     121:      	vshufps	ymm0, ymm0, ymm3, 0x88  # ymm0 = ymm0[0,2],ymm3[0,2],ymm0[4,6],ymm3[4,6]
     126:      	vaddps	ymm0, ymm0, ymm2
     12a:      	vmovups	ymmword ptr [rdx + rax - 0x20], ymm1
     130:      	vmovups	ymmword ptr [rdx + rax], ymm0
     135:      	add	rax, 0x40
     139:      	dec	r8
     13c:      	jne	0x20 <mag_add_vec2f8_independent+0x20>
     142:      	vmovaps	xmm6, xmmword ptr [rsp]
     147:      	add	rsp, 0x18
     14b:      	vzeroupper
     14e:      	ret
0000000000000000 <mag_add_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x21 <mag_add_vec2f_dependent+0x21>
       5:      	cmp	r8, 0x1
       9:      	jne	0x2a <mag_add_vec2f_dependent+0x2a>
       b:      	vmovss	xmm1, dword ptr [rip]   # 0x13 <mag_add_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3b800000
      13:      	xor	r9d, r9d
      16:      	test	r8b, 0x1
      1a:      	jne	0x8f <mag_add_vec2f_dependent+0x8f>
      1c:      	jmp	0xab <mag_add_vec2f_dependent+0xab>
      21:      	vxorps	xmm0, xmm0, xmm0
      25:      	vmovlps	qword ptr [rdx], xmm0
      29:      	ret
      2a:      	mov	r11, r8
      2d:      	and	r11, -0x2
      31:      	lea	rax, [rcx - 0x10]
      35:      	vmovss	xmm0, dword ptr [rip]   # 0x3d <mag_add_vec2f_dependent+0x3d>
		0000000000000039:  IMAGE_REL_AMD64_REL32	__real@3e800000
      3d:      	xor	r9d, r9d
      40:      	vmovss	xmm1, dword ptr [rip]   # 0x48 <mag_add_vec2f_dependent+0x48>
		0000000000000044:  IMAGE_REL_AMD64_REL32	__real@3c800000
      48:      	nop	dword ptr [rax + rax]
      50:      	vmulss	xmm0, xmm0, xmm1
      54:      	vaddss	xmm0, xmm0, dword ptr [rax + 0x18]
      59:      	vaddss	xmm0, xmm0, dword ptr [rax + 0x10]
      5e:      	mov	r10, qword ptr [rax + 0x20]
      62:      	vmulss	xmm0, xmm0, xmm1
      66:      	vaddss	xmm0, xmm0, dword ptr [rax + 0x28]
      6b:      	add	rax, 0x20
      6f:      	vmovd	xmm2, r10d
      74:      	vaddss	xmm0, xmm0, xmm2
      78:      	add	r9, 0x2
      7c:      	cmp	r11, r9
      7f:      	jne	0x50 <mag_add_vec2f_dependent+0x50>
      81:      	vmulss	xmm1, xmm0, dword ptr [rip] # 0x89 <mag_add_vec2f_dependent+0x89>
		0000000000000085:  IMAGE_REL_AMD64_REL32	__real@3c800000
      89:      	test	r8b, 0x1
      8d:      	je	0xab <mag_add_vec2f_dependent+0xab>
      8f:      	shl	r9, 0x4
      93:      	lea	rax, [rcx + r9]
      97:      	mov	r10, qword ptr [rcx + r9]
      9b:      	vaddss	xmm0, xmm1, dword ptr [rcx + r9 + 0x8]
      a2:      	vmovd	xmm1, r10d
      a7:      	vaddss	xmm0, xmm0, xmm1
      ab:      	shr	r10, 0x20
      af:      	vmovd	xmm1, r10d
      b4:      	vaddss	xmm1, xmm1, dword ptr [rax + 0xc]
      b9:      	vinsertps	xmm0, xmm0, xmm1, 0x10 # xmm0 = xmm0[0],xmm1[0],xmm0[2,3]
      bf:      	vmovlps	qword ptr [rdx], xmm0
      c3:      	ret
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
      29:      	je	0x78 <mag_add_vec2f_independent+0x78>
      2b:      	xor	eax, eax
      2d:      	mov	r9, rax
      30:      	shl	r9, 0x4
      34:      	add	rcx, r9
      37:      	add	rcx, 0x8
      3b:      	nop	dword ptr [rax + rax]
      40:      	vmovss	xmm0, dword ptr [rcx - 0x8]
      45:      	vmovss	xmm1, dword ptr [rcx - 0x4]
      4a:      	vaddss	xmm0, xmm0, dword ptr [rcx]
      4e:      	vaddss	xmm1, xmm1, dword ptr [rcx + 0x4]
      53:      	vmovd	r9d, xmm0
      58:      	vmovd	r10d, xmm1
      5d:      	shl	r10, 0x20
      61:      	or	r9, r10
      64:      	mov	qword ptr [rdx + 8*rax], r9
      68:      	inc	rax
      6b:      	add	rcx, 0x10
      6f:      	cmp	r8, rax
      72:      	jne	0x40 <mag_add_vec2f_independent+0x40>
      74:      	vzeroupper
      77:      	ret
      78:      	mov	rax, r8
      7b:      	and	rax, -0x4
      7f:      	xor	r9d, r9d
      82:      	mov	r10, rcx
      85:      	nop	word ptr cs:[rax + rax]
      90:      	vmovups	ymm0, ymmword ptr [r10]
      95:      	vmovups	ymm1, ymmword ptr [r10 + 0x20]
      9b:      	vunpcklpd	ymm2, ymm0, ymm1 # ymm2 = ymm0[0],ymm1[0],ymm0[2],ymm1[2]
      9f:      	vpermpd	ymm2, ymm2, 0xd8        # ymm2 = ymm2[0,2,1,3]
      a5:      	vunpckhpd	ymm0, ymm0, ymm1 # ymm0 = ymm0[1],ymm1[1],ymm0[3],ymm1[3]
      a9:      	vpermpd	ymm0, ymm0, 0xd8        # ymm0 = ymm0[0,2,1,3]
      af:      	vextractf128	xmm1, ymm0, 0x1
      b5:      	vshufps	xmm3, xmm0, xmm1, 0x88  # xmm3 = xmm0[0,2],xmm1[0,2]
      ba:      	vshufps	xmm0, xmm0, xmm1, 0xdd  # xmm0 = xmm0[1,3],xmm1[1,3]
      bf:      	vextractf128	xmm1, ymm2, 0x1
      c5:      	vshufps	xmm4, xmm2, xmm1, 0x88  # xmm4 = xmm2[0,2],xmm1[0,2]
      ca:      	vaddps	xmm3, xmm4, xmm3
      ce:      	vshufps	xmm1, xmm2, xmm1, 0xdd  # xmm1 = xmm2[1,3],xmm1[1,3]
      d3:      	vaddps	xmm0, xmm1, xmm0
      d7:      	vpmovzxdq	ymm0, xmm0      # ymm0 = xmm0[0],zero,xmm0[1],zero,xmm0[2],zero,xmm0[3],zero
      dc:      	vpsllq	ymm0, ymm0, 0x20
      e1:      	vpmovzxdq	ymm1, xmm3      # ymm1 = xmm3[0],zero,xmm3[1],zero,xmm3[2],zero,xmm3[3],zero
      e6:      	vpblendd	ymm0, ymm1, ymm0, 0xaa  # ymm0 = ymm1[0],ymm0[1],ymm1[2],ymm0[3],ymm1[4],ymm0[5],ymm1[6],ymm0[7]
      ec:      	vmovdqu	ymmword ptr [rdx + 8*r9], ymm0
      f2:      	add	r9, 0x4
      f6:      	add	r10, 0x40
      fa:      	cmp	rax, r9
      fd:      	jne	0x90 <mag_add_vec2f_independent+0x90>
      ff:      	cmp	r8, rax
     102:      	je	0x74 <mag_add_vec2f_independent+0x74>
     108:      	jmp	0x2d <mag_add_vec2f_independent+0x2d>
0000000000000000 <mag_div_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0x197 <mag_div_vec2d2_independent+0x197>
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
      33:      	je	0xc1 <mag_div_vec2d2_independent+0xc1>
      39:      	xor	eax, eax
      3b:      	mov	r9, rax
      3e:      	or	r9, 0x1
      42:      	test	r8b, 0x1
      46:      	je	0x68 <mag_div_vec2d2_independent+0x68>
      48:      	mov	r10, rax
      4b:      	shl	r10, 0x6
      4f:      	vmovupd	ymm0, ymmword ptr [rcx + r10 + 0x20]
      56:      	vdivpd	ymm0, ymm0, ymmword ptr [rcx + r10]
      5c:      	shl	rax, 0x5
      60:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      65:      	mov	rax, r9
      68:      	cmp	r8, r9
      6b:      	je	0x197 <mag_div_vec2d2_independent+0x197>
      71:      	sub	r8, rax
      74:      	mov	r9, rax
      77:      	shl	r9, 0x6
      7b:      	add	rcx, r9
      7e:      	shl	rax, 0x5
      82:      	add	rdx, rax
      85:      	mov	eax, 0x20
      8a:      	nop	word ptr [rax + rax]
      90:      	vmovupd	ymm0, ymmword ptr [rcx + 2*rax - 0x20]
      96:      	vdivpd	ymm0, ymm0, ymmword ptr [rcx + 2*rax - 0x40]
      9c:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm0
      a2:      	vmovupd	ymm0, ymmword ptr [rcx + 2*rax + 0x20]
      a8:      	vdivpd	ymm0, ymm0, ymmword ptr [rcx + 2*rax]
      ad:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      b2:      	add	rax, 0x40
      b6:      	add	r8, -0x2
      ba:      	jne	0x90 <mag_div_vec2d2_independent+0x90>
      bc:      	jmp	0x197 <mag_div_vec2d2_independent+0x197>
      c1:      	mov	rax, r8
      c4:      	and	rax, -0x2
      c8:      	xor	r9d, r9d
      cb:      	mov	r10, rax
      ce:      	nop
      d0:      	vmovsd	xmm0, qword ptr [rcx + 2*r9]
      d6:      	vmovsd	xmm1, qword ptr [rcx + 2*r9 + 0x8]
      dd:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x10]
      e4:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + 2*r9 + 0x48] # xmm1 = xmm1[0],mem[0]
      eb:      	vmovhpd	xmm0, xmm0, qword ptr [rcx + 2*r9 + 0x40] # xmm0 = xmm0[0],mem[0]
      f2:      	vmovsd	xmm3, qword ptr [rcx + 2*r9 + 0x18]
      f9:      	vmovsd	xmm4, qword ptr [rcx + 2*r9 + 0x28]
     100:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + 2*r9 + 0x68] # xmm4 = xmm4[0],mem[0]
     107:      	vinsertf128	ymm0, ymm0, xmm1, 0x1
     10d:      	vmovsd	xmm1, qword ptr [rcx + 2*r9 + 0x20]
     114:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + 2*r9 + 0x60] # xmm1 = xmm1[0],mem[0]
     11b:      	vinsertf128	ymm1, ymm1, xmm4, 0x1
     121:      	vdivpd	ymm0, ymm1, ymm0
     125:      	vmovhpd	xmm1, xmm3, qword ptr [rcx + 2*r9 + 0x58] # xmm1 = xmm3[0],mem[0]
     12c:      	vmovhpd	xmm2, xmm2, qword ptr [rcx + 2*r9 + 0x50] # xmm2 = xmm2[0],mem[0]
     133:      	vmovsd	xmm3, qword ptr [rcx + 2*r9 + 0x38]
     13a:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + 2*r9 + 0x78] # xmm3 = xmm3[0],mem[0]
     141:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     147:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x30]
     14e:      	vmovhpd	xmm2, xmm2, qword ptr [rcx + 2*r9 + 0x70] # xmm2 = xmm2[0],mem[0]
     155:      	vinsertf128	ymm2, ymm2, xmm3, 0x1
     15b:      	vdivpd	ymm1, ymm2, ymm1
     15f:      	vperm2f128	ymm2, ymm0, ymm1, 0x31 # ymm2 = ymm0[2,3],ymm1[2,3]
     165:      	vinsertf128	ymm0, ymm0, xmm1, 0x1
     16b:      	vunpcklpd	ymm1, ymm0, ymm2 # ymm1 = ymm0[0],ymm2[0],ymm0[2],ymm2[2]
     16f:      	vunpckhpd	ymm0, ymm0, ymm2 # ymm0 = ymm0[1],ymm2[1],ymm0[3],ymm2[3]
     173:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm0
     17a:      	vmovupd	ymmword ptr [rdx + r9], ymm1
     180:      	add	r9, 0x40
     184:      	add	r10, -0x2
     188:      	jne	0xd0 <mag_div_vec2d2_independent+0xd0>
     18e:      	cmp	r8, rax
     191:      	jne	0x3b <mag_div_vec2d2_independent+0x3b>
     197:      	vzeroupper
     19a:      	ret
0000000000000000 <mag_div_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x2b9 <mag_div_vec2d4_independent+0x2b9>
       9:      	cmp	r8, 0x1
       d:      	je	0x39 <mag_div_vec2d4_independent+0x39>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x6
      16:      	add	rax, rdx
      19:      	mov	r9, r8
      1c:      	shl	r9, 0x7
      20:      	add	r9, rcx
      23:      	cmp	rdx, r9
      26:      	setb	r9b
      2a:      	cmp	rcx, rax
      2d:      	setb	al
      30:      	test	r9b, al
      33:      	je	0xfb <mag_div_vec2d4_independent+0xfb>
      39:      	xor	eax, eax
      3b:      	mov	r9, rax
      3e:      	or	r9, 0x1
      42:      	test	r8b, 0x1
      46:      	je	0x7c <mag_div_vec2d4_independent+0x7c>
      48:      	mov	r10, rax
      4b:      	shl	r10, 0x7
      4f:      	vmovupd	ymm0, ymmword ptr [rcx + r10 + 0x40]
      56:      	vmovupd	ymm1, ymmword ptr [rcx + r10 + 0x60]
      5d:      	vdivpd	ymm0, ymm0, ymmword ptr [rcx + r10]
      63:      	vdivpd	ymm1, ymm1, ymmword ptr [rcx + r10 + 0x20]
      6a:      	shl	rax, 0x6
      6e:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      73:      	vmovupd	ymmword ptr [rdx + rax + 0x20], ymm1
      79:      	mov	rax, r9
      7c:      	cmp	r8, r9
      7f:      	je	0x2b9 <mag_div_vec2d4_independent+0x2b9>
      85:      	sub	r8, rax
      88:      	mov	r9, rax
      8b:      	shl	r9, 0x7
      8f:      	add	rcx, r9
      92:      	shl	rax, 0x6
      96:      	add	rdx, rax
      99:      	mov	eax, 0x60
      9e:      	nop
      a0:      	vmovupd	ymm0, ymmword ptr [rcx + 2*rax - 0x80]
      a6:      	vmovupd	ymm1, ymmword ptr [rcx + 2*rax - 0x60]
      ac:      	vdivpd	ymm0, ymm0, ymmword ptr [rcx + 2*rax - 0xc0]
      b5:      	vdivpd	ymm1, ymm1, ymmword ptr [rcx + 2*rax - 0xa0]
      be:      	vmovupd	ymmword ptr [rdx + rax - 0x60], ymm0
      c4:      	vmovupd	ymmword ptr [rdx + rax - 0x40], ymm1
      ca:      	vmovupd	ymm0, ymmword ptr [rcx + 2*rax]
      cf:      	vmovupd	ymm1, ymmword ptr [rcx + 2*rax + 0x20]
      d5:      	vdivpd	ymm0, ymm0, ymmword ptr [rcx + 2*rax - 0x40]
      db:      	vdivpd	ymm1, ymm1, ymmword ptr [rcx + 2*rax - 0x20]
      e1:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm0
      e7:      	vmovupd	ymmword ptr [rdx + rax], ymm1
      ec:      	sub	rax, -0x80
      f0:      	add	r8, -0x2
      f4:      	jne	0xa0 <mag_div_vec2d4_independent+0xa0>
      f6:      	jmp	0x2b9 <mag_div_vec2d4_independent+0x2b9>
      fb:      	mov	rax, r8
      fe:      	and	rax, -0x2
     102:      	xor	r9d, r9d
     105:      	mov	r10, rax
     108:      	nop	dword ptr [rax + rax]
     110:      	vmovsd	xmm0, qword ptr [rcx + 2*r9]
     116:      	vmovsd	xmm1, qword ptr [rcx + 2*r9 + 0x8]
     11d:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x10]
     124:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + 2*r9 + 0x88] # xmm1 = xmm1[0],mem[0]
     12e:      	vmovhpd	xmm0, xmm0, qword ptr [rcx + 2*r9 + 0x80] # xmm0 = xmm0[0],mem[0]
     138:      	vmovsd	xmm3, qword ptr [rcx + 2*r9 + 0x18]
     13f:      	vmovsd	xmm4, qword ptr [rcx + 2*r9 + 0x48]
     146:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + 2*r9 + 0xc8] # xmm4 = xmm4[0],mem[0]
     150:      	vinsertf128	ymm0, ymm0, xmm1, 0x1
     156:      	vmovsd	xmm1, qword ptr [rcx + 2*r9 + 0x40]
     15d:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + 2*r9 + 0xc0] # xmm1 = xmm1[0],mem[0]
     167:      	vinsertf128	ymm1, ymm1, xmm4, 0x1
     16d:      	vdivpd	ymm0, ymm1, ymm0
     171:      	vmovhpd	xmm1, xmm3, qword ptr [rcx + 2*r9 + 0x98] # xmm1 = xmm3[0],mem[0]
     17b:      	vmovhpd	xmm2, xmm2, qword ptr [rcx + 2*r9 + 0x90] # xmm2 = xmm2[0],mem[0]
     185:      	vmovsd	xmm3, qword ptr [rcx + 2*r9 + 0x58]
     18c:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + 2*r9 + 0xd8] # xmm3 = xmm3[0],mem[0]
     196:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     19c:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x50]
     1a3:      	vmovhpd	xmm2, xmm2, qword ptr [rcx + 2*r9 + 0xd0] # xmm2 = xmm2[0],mem[0]
     1ad:      	vinsertf128	ymm2, ymm2, xmm3, 0x1
     1b3:      	vdivpd	ymm1, ymm2, ymm1
     1b7:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x28]
     1be:      	vmovhpd	xmm2, xmm2, qword ptr [rcx + 2*r9 + 0xa8] # xmm2 = xmm2[0],mem[0]
     1c8:      	vmovsd	xmm3, qword ptr [rcx + 2*r9 + 0x20]
     1cf:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + 2*r9 + 0xa0] # xmm3 = xmm3[0],mem[0]
     1d9:      	vmovsd	xmm4, qword ptr [rcx + 2*r9 + 0x68]
     1e0:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + 2*r9 + 0xe8] # xmm4 = xmm4[0],mem[0]
     1ea:      	vinsertf128	ymm2, ymm3, xmm2, 0x1
     1f0:      	vmovsd	xmm3, qword ptr [rcx + 2*r9 + 0x60]
     1f7:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + 2*r9 + 0xe0] # xmm3 = xmm3[0],mem[0]
     201:      	vinsertf128	ymm3, ymm3, xmm4, 0x1
     207:      	vdivpd	ymm2, ymm3, ymm2
     20b:      	vmovsd	xmm3, qword ptr [rcx + 2*r9 + 0x38]
     212:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + 2*r9 + 0xb8] # xmm3 = xmm3[0],mem[0]
     21c:      	vmovsd	xmm4, qword ptr [rcx + 2*r9 + 0x30]
     223:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + 2*r9 + 0xb0] # xmm4 = xmm4[0],mem[0]
     22d:      	vmovsd	xmm5, qword ptr [rcx + 2*r9 + 0x78]
     234:      	vmovhpd	xmm5, xmm5, qword ptr [rcx + 2*r9 + 0xf8] # xmm5 = xmm5[0],mem[0]
     23e:      	vinsertf128	ymm3, ymm4, xmm3, 0x1
     244:      	vmovsd	xmm4, qword ptr [rcx + 2*r9 + 0x70]
     24b:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + 2*r9 + 0xf0] # xmm4 = xmm4[0],mem[0]
     255:      	vinsertf128	ymm4, ymm4, xmm5, 0x1
     25b:      	vdivpd	ymm3, ymm4, ymm3
     25f:      	vperm2f128	ymm4, ymm0, ymm1, 0x31 # ymm4 = ymm0[2,3],ymm1[2,3]
     265:      	vinsertf128	ymm0, ymm0, xmm1, 0x1
     26b:      	vunpcklpd	ymm1, ymm0, ymm4 # ymm1 = ymm0[0],ymm4[0],ymm0[2],ymm4[2]
     26f:      	vperm2f128	ymm5, ymm2, ymm3, 0x31 # ymm5 = ymm2[2,3],ymm3[2,3]
     275:      	vinsertf128	ymm2, ymm2, xmm3, 0x1
     27b:      	vunpcklpd	ymm3, ymm2, ymm5 # ymm3 = ymm2[0],ymm5[0],ymm2[2],ymm5[2]
     27f:      	vunpckhpd	ymm0, ymm0, ymm4 # ymm0 = ymm0[1],ymm4[1],ymm0[3],ymm4[3]
     283:      	vunpckhpd	ymm2, ymm2, ymm5 # ymm2 = ymm2[1],ymm5[1],ymm2[3],ymm5[3]
     287:      	vmovupd	ymmword ptr [rdx + r9 + 0x60], ymm2
     28e:      	vmovupd	ymmword ptr [rdx + r9 + 0x40], ymm0
     295:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm3
     29c:      	vmovupd	ymmword ptr [rdx + r9], ymm1
     2a2:      	sub	r9, -0x80
     2a6:      	add	r10, -0x2
     2aa:      	jne	0x110 <mag_div_vec2d4_independent+0x110>
     2b0:      	cmp	r8, rax
     2b3:      	jne	0x3b <mag_div_vec2d4_independent+0x3b>
     2b9:      	vzeroupper
     2bc:      	ret
0000000000000000 <mag_div_vec2d8_independent>:
       0:      	sub	rsp, 0x128
       7:      	vmovapd	xmmword ptr [rsp + 0x110], xmm15
      10:      	vmovapd	xmmword ptr [rsp + 0x100], xmm14
      19:      	vmovapd	xmmword ptr [rsp + 0xf0], xmm13
      22:      	vmovapd	xmmword ptr [rsp + 0xe0], xmm12
      2b:      	vmovapd	xmmword ptr [rsp + 0xd0], xmm11
      34:      	vmovapd	xmmword ptr [rsp + 0xc0], xmm10
      3d:      	vmovapd	xmmword ptr [rsp + 0xb0], xmm9
      46:      	vmovapd	xmmword ptr [rsp + 0xa0], xmm8
      4f:      	vmovapd	xmmword ptr [rsp + 0x90], xmm7
      58:      	vmovapd	xmmword ptr [rsp + 0x80], xmm6
      61:      	test	r8, r8
      64:      	je	0x115 <mag_div_vec2d8_independent+0x115>
      6a:      	cmp	r8, 0x1
      6e:      	je	0x9a <mag_div_vec2d8_independent+0x9a>
      70:      	mov	rax, r8
      73:      	shl	rax, 0x7
      77:      	add	rax, rdx
      7a:      	mov	r9, r8
      7d:      	shl	r9, 0x8
      81:      	add	r9, rcx
      84:      	cmp	rdx, r9
      87:      	setb	r9b
      8b:      	cmp	rcx, rax
      8e:      	setb	al
      91:      	test	r9b, al
      94:      	je	0x17a <mag_div_vec2d8_independent+0x17a>
      9a:      	xor	eax, eax
      9c:      	mov	r9, rax
      9f:      	shl	r9, 0x8
      a3:      	add	rcx, r9
      a6:      	sub	r8, rax
      a9:      	shl	rax, 0x7
      ad:      	add	rdx, rax
      b0:      	mov	eax, 0x60
      b5:      	nop	word ptr cs:[rax + rax]
      c0:      	vmovupd	ymm0, ymmword ptr [rcx + 2*rax - 0x40]
      c6:      	vmovupd	ymm1, ymmword ptr [rcx + 2*rax - 0x20]
      cc:      	vmovupd	ymm2, ymmword ptr [rcx + 2*rax]
      d1:      	vmovupd	ymm3, ymmword ptr [rcx + 2*rax + 0x20]
      d7:      	vdivpd	ymm0, ymm0, ymmword ptr [rcx + 2*rax - 0xc0]
      e0:      	vdivpd	ymm1, ymm1, ymmword ptr [rcx + 2*rax - 0xa0]
      e9:      	vdivpd	ymm2, ymm2, ymmword ptr [rcx + 2*rax - 0x80]
      ef:      	vdivpd	ymm3, ymm3, ymmword ptr [rcx + 2*rax - 0x60]
      f5:      	vmovupd	ymmword ptr [rdx + rax - 0x60], ymm0
      fb:      	vmovupd	ymmword ptr [rdx + rax - 0x40], ymm1
     101:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm2
     107:      	vmovupd	ymmword ptr [rdx + rax], ymm3
     10c:      	sub	rax, -0x80
     110:      	dec	r8
     113:      	jne	0xc0 <mag_div_vec2d8_independent+0xc0>
     115:      	vmovaps	xmm6, xmmword ptr [rsp + 0x80]
     11e:      	vmovaps	xmm7, xmmword ptr [rsp + 0x90]
     127:      	vmovaps	xmm8, xmmword ptr [rsp + 0xa0]
     130:      	vmovaps	xmm9, xmmword ptr [rsp + 0xb0]
     139:      	vmovaps	xmm10, xmmword ptr [rsp + 0xc0]
     142:      	vmovaps	xmm11, xmmword ptr [rsp + 0xd0]
     14b:      	vmovaps	xmm12, xmmword ptr [rsp + 0xe0]
     154:      	vmovaps	xmm13, xmmword ptr [rsp + 0xf0]
     15d:      	vmovaps	xmm14, xmmword ptr [rsp + 0x100]
     166:      	vmovaps	xmm15, xmmword ptr [rsp + 0x110]
     16f:      	add	rsp, 0x128
     176:      	vzeroupper
     179:      	ret
     17a:      	mov	rax, r8
     17d:      	and	rax, -0x2
     181:      	lea	r9, [rcx + 0x1f8]
     188:      	xor	r10d, r10d
     18b:      	mov	r11, rax
     18e:      	nop
     190:      	vmovsd	xmm0, qword ptr [r9 + 2*r10 - 0x1f8]
     19a:      	vmovsd	xmm1, qword ptr [r9 + 2*r10 - 0x1f0]
     1a4:      	vmovhpd	xmm0, xmm0, qword ptr [r9 + 2*r10 - 0xf8] # xmm0 = xmm0[0],mem[0]
     1ae:      	vmovhpd	xmm7, xmm1, qword ptr [r9 + 2*r10 - 0xf0] # xmm7 = xmm1[0],mem[0]
     1b8:      	vmovsd	xmm2, qword ptr [r9 + 2*r10 - 0x1e8]
     1c2:      	vmovsd	xmm3, qword ptr [r9 + 2*r10 - 0x178]
     1cc:      	vmovhpd	xmm8, xmm3, qword ptr [r9 + 2*r10 - 0x78] # xmm8 = xmm3[0],mem[0]
     1d3:      	vmovsd	xmm3, qword ptr [r9 + 2*r10 - 0x1e0]
     1dd:      	vmovsd	xmm5, qword ptr [r9 + 2*r10 - 0x170]
     1e7:      	vmovhpd	xmm5, xmm5, qword ptr [r9 + 2*r10 - 0x70] # xmm5 = xmm5[0],mem[0]
     1ee:      	vmovhpd	xmm11, xmm2, qword ptr [r9 + 2*r10 - 0xe8] # xmm11 = xmm2[0],mem[0]
     1f8:      	vmovhps	xmm1, xmm3, qword ptr [r9 + 2*r10 - 0xe0] # xmm1 = xmm3[0,1],mem[0,1]
     202:      	vmovaps	xmmword ptr [rsp], xmm1
     207:      	vmovsd	xmm6, qword ptr [r9 + 2*r10 - 0x168]
     211:      	vmovhpd	xmm2, xmm6, qword ptr [r9 + 2*r10 - 0x68] # xmm2 = xmm6[0],mem[0]
     218:      	vmovsd	xmm6, qword ptr [r9 + 2*r10 - 0x160]
     222:      	vmovhpd	xmm3, xmm6, qword ptr [r9 + 2*r10 - 0x60] # xmm3 = xmm6[0],mem[0]
     229:      	vmovsd	xmm6, qword ptr [r9 + 2*r10 - 0x1d8]
     233:      	vmovhps	xmm1, xmm6, qword ptr [r9 + 2*r10 - 0xd8] # xmm1 = xmm6[0,1],mem[0,1]
     23d:      	vmovaps	xmmword ptr [rsp + 0x40], xmm1
     243:      	vmovsd	xmm6, qword ptr [r9 + 2*r10 - 0x1d0]
     24d:      	vmovhps	xmm1, xmm6, qword ptr [r9 + 2*r10 - 0xd0] # xmm1 = xmm6[0,1],mem[0,1]
     257:      	vmovaps	xmmword ptr [rsp + 0x50], xmm1
     25d:      	vmovsd	xmm10, qword ptr [r9 + 2*r10 - 0x158]
     267:      	vmovhpd	xmm12, xmm10, qword ptr [r9 + 2*r10 - 0x58] # xmm12 = xmm10[0],mem[0]
     26e:      	vmovsd	xmm10, qword ptr [r9 + 2*r10 - 0x150]
     278:      	vmovhpd	xmm4, xmm10, qword ptr [r9 + 2*r10 - 0x50] # xmm4 = xmm10[0],mem[0]
     27f:      	vmovsd	xmm10, qword ptr [r9 + 2*r10 - 0x1c8]
     289:      	vmovhpd	xmm6, xmm10, qword ptr [r9 + 2*r10 - 0xc8] # xmm6 = xmm10[0],mem[0]
     293:      	vmovsd	xmm10, qword ptr [r9 + 2*r10 - 0x1c0]
     29d:      	vmovhps	xmm1, xmm10, qword ptr [r9 + 2*r10 - 0xc0] # xmm1 = xmm10[0,1],mem[0,1]
     2a7:      	vmovaps	xmmword ptr [rsp + 0x30], xmm1
     2ad:      	vmovsd	xmm14, qword ptr [r9 + 2*r10 - 0x148]
     2b7:      	vmovhpd	xmm14, xmm14, qword ptr [r9 + 2*r10 - 0x48] # xmm14 = xmm14[0],mem[0]
     2be:      	vmovsd	xmm15, qword ptr [r9 + 2*r10 - 0x140]
     2c8:      	vmovhpd	xmm15, xmm15, qword ptr [r9 + 2*r10 - 0x40] # xmm15 = xmm15[0],mem[0]
     2cf:      	vmovsd	xmm1, qword ptr [r9 + 2*r10 - 0x1b8]
     2d9:      	vmovhpd	xmm10, xmm1, qword ptr [r9 + 2*r10 - 0xb8] # xmm10 = xmm1[0],mem[0]
     2e3:      	vmovsd	xmm1, qword ptr [r9 + 2*r10 - 0x1b0]
     2ed:      	vmovhps	xmm1, xmm1, qword ptr [r9 + 2*r10 - 0xb0] # xmm1 = xmm1[0,1],mem[0,1]
     2f7:      	vmovaps	xmmword ptr [rsp + 0x20], xmm1
     2fd:      	vdivpd	xmm0, xmm8, xmm0
     301:      	vmovapd	xmmword ptr [rsp + 0x70], xmm0
     307:      	vmovsd	xmm1, qword ptr [r9 + 2*r10 - 0x138]
     311:      	vmovhpd	xmm9, xmm1, qword ptr [r9 + 2*r10 - 0x38] # xmm9 = xmm1[0],mem[0]
     318:      	vdivpd	xmm0, xmm5, xmm7
     31c:      	vmovapd	xmmword ptr [rsp + 0x60], xmm0
     322:      	vmovsd	xmm5, qword ptr [r9 + 2*r10 - 0x130]
     32c:      	vmovhpd	xmm8, xmm5, qword ptr [r9 + 2*r10 - 0x30] # xmm8 = xmm5[0],mem[0]
     333:      	vdivpd	xmm13, xmm2, xmm11
     338:      	vmovsd	xmm5, qword ptr [r9 + 2*r10 - 0x1a8]
     342:      	vmovhpd	xmm11, xmm5, qword ptr [r9 + 2*r10 - 0xa8] # xmm11 = xmm5[0],mem[0]
     34c:      	vdivpd	xmm3, xmm3, xmmword ptr [rsp]
     351:      	vmovsd	xmm5, qword ptr [r9 + 2*r10 - 0x1a0]
     35b:      	vmovhps	xmm0, xmm5, qword ptr [r9 + 2*r10 - 0xa0] # xmm0 = xmm5[0,1],mem[0,1]
     365:      	vmovaps	xmmword ptr [rsp + 0x10], xmm0
     36b:      	vdivpd	xmm5, xmm12, xmmword ptr [rsp + 0x40]
     371:      	vmovsd	xmm12, qword ptr [r9 + 2*r10 - 0x128]
     37b:      	vmovhpd	xmm12, xmm12, qword ptr [r9 + 2*r10 - 0x28] # xmm12 = xmm12[0],mem[0]
     382:      	vdivpd	xmm0, xmm4, xmmword ptr [rsp + 0x50]
     388:      	vmovapd	xmmword ptr [rsp], xmm0
     38d:      	vmovsd	xmm7, qword ptr [r9 + 2*r10 - 0x120]
     397:      	vmovhpd	xmm2, xmm7, qword ptr [r9 + 2*r10 - 0x20] # xmm2 = xmm7[0],mem[0]
     39e:      	vdivpd	xmm6, xmm14, xmm6
     3a2:      	vmovsd	xmm7, qword ptr [r9 + 2*r10 - 0x198]
     3ac:      	vmovhpd	xmm14, xmm7, qword ptr [r9 + 2*r10 - 0x98] # xmm14 = xmm7[0],mem[0]
     3b6:      	vdivpd	xmm7, xmm15, xmmword ptr [rsp + 0x30]
     3bc:      	vmovsd	xmm15, qword ptr [r9 + 2*r10 - 0x190]
     3c6:      	vmovhpd	xmm15, xmm15, qword ptr [r9 + 2*r10 - 0x90] # xmm15 = xmm15[0],mem[0]
     3d0:      	vdivpd	xmm9, xmm9, xmm10
     3d5:      	vmovsd	xmm10, qword ptr [r9 + 2*r10 - 0x118]
     3df:      	vmovhpd	xmm1, xmm10, qword ptr [r9 + 2*r10 - 0x18] # xmm1 = xmm10[0],mem[0]
     3e6:      	vdivpd	xmm8, xmm8, xmmword ptr [rsp + 0x20]
     3ec:      	vmovsd	xmm10, qword ptr [r9 + 2*r10 - 0x110]
     3f6:      	vmovhpd	xmm0, xmm10, qword ptr [r9 + 2*r10 - 0x10] # xmm0 = xmm10[0],mem[0]
     3fd:      	vdivpd	xmm10, xmm12, xmm11
     402:      	vmovsd	xmm11, qword ptr [r9 + 2*r10 - 0x188]
     40c:      	vmovhpd	xmm11, xmm11, qword ptr [r9 + 2*r10 - 0x88] # xmm11 = xmm11[0],mem[0]
     416:      	vdivpd	xmm4, xmm2, xmmword ptr [rsp + 0x10]
     41c:      	vmovsd	xmm12, qword ptr [r9 + 2*r10 - 0x180]
     426:      	vmovhpd	xmm12, xmm12, qword ptr [r9 + 2*r10 - 0x80] # xmm12 = xmm12[0],mem[0]
     42d:      	vdivpd	xmm1, xmm1, xmm14
     432:      	vmovsd	xmm14, qword ptr [r9 + 2*r10 - 0x108]
     43c:      	vmovhpd	xmm14, xmm14, qword ptr [r9 + 2*r10 - 0x8] # xmm14 = xmm14[0],mem[0]
     443:      	vdivpd	xmm2, xmm0, xmm15
     448:      	vmovsd	xmm15, qword ptr [r9 + 2*r10 - 0x100]
     452:      	vmovhpd	xmm15, xmm15, qword ptr [r9 + 2*r10] # xmm15 = xmm15[0],mem[0]
     458:      	vdivpd	xmm11, xmm14, xmm11
     45d:      	vdivpd	xmm12, xmm15, xmm12
     462:      	vmovapd	xmm15, xmmword ptr [rsp + 0x70]
     468:      	vmovapd	xmm0, xmmword ptr [rsp + 0x60]
     46e:      	vunpcklpd	xmm14, xmm15, xmm0 # xmm14 = xmm15[0],xmm0[0]
     472:      	vmovupd	xmmword ptr [rdx + r10], xmm14
     478:      	vmovlpd	qword ptr [rdx + r10 + 0x10], xmm13
     47f:      	vunpckhpd	xmm13, xmm0, xmm13 # xmm13 = xmm0[1],xmm13[1]
     484:      	vmovupd	xmmword ptr [rdx + r10 + 0x88], xmm13
     48e:      	vunpcklpd	xmm13, xmm3, xmm5 # xmm13 = xmm3[0],xmm5[0]
     492:      	vmovupd	xmmword ptr [rdx + r10 + 0x18], xmm13
     499:      	vunpckhpd	xmm3, xmm3, xmm5 # xmm3 = xmm3[1],xmm5[1]
     49d:      	vmovupd	xmmword ptr [rdx + r10 + 0x98], xmm3
     4a7:      	vmovapd	xmm0, xmmword ptr [rsp]
     4ac:      	vunpcklpd	xmm3, xmm0, xmm6 # xmm3 = xmm0[0],xmm6[0]
     4b0:      	vmovupd	xmmword ptr [rdx + r10 + 0x28], xmm3
     4b7:      	vunpckhpd	xmm3, xmm0, xmm6 # xmm3 = xmm0[1],xmm6[1]
     4bb:      	vmovupd	xmmword ptr [rdx + r10 + 0xa8], xmm3
     4c5:      	vunpcklpd	xmm3, xmm7, xmm9 # xmm3 = xmm7[0],xmm9[0]
     4ca:      	vmovupd	xmmword ptr [rdx + r10 + 0x38], xmm3
     4d1:      	vunpckhpd	xmm3, xmm7, xmm9 # xmm3 = xmm7[1],xmm9[1]
     4d6:      	vmovupd	xmmword ptr [rdx + r10 + 0xb8], xmm3
     4e0:      	vunpcklpd	xmm3, xmm8, xmm10 # xmm3 = xmm8[0],xmm10[0]
     4e5:      	vmovupd	xmmword ptr [rdx + r10 + 0x48], xmm3
     4ec:      	vunpckhpd	xmm3, xmm8, xmm10 # xmm3 = xmm8[1],xmm10[1]
     4f1:      	vmovupd	xmmword ptr [rdx + r10 + 0xc8], xmm3
     4fb:      	vunpcklpd	xmm3, xmm4, xmm1 # xmm3 = xmm4[0],xmm1[0]
     4ff:      	vmovupd	xmmword ptr [rdx + r10 + 0x58], xmm3
     506:      	vunpckhpd	xmm1, xmm4, xmm1 # xmm1 = xmm4[1],xmm1[1]
     50a:      	vmovupd	xmmword ptr [rdx + r10 + 0xd8], xmm1
     514:      	vunpcklpd	xmm1, xmm2, xmm11 # xmm1 = xmm2[0],xmm11[0]
     519:      	vmovupd	xmmword ptr [rdx + r10 + 0x68], xmm1
     520:      	vunpckhpd	xmm0, xmm2, xmm11 # xmm0 = xmm2[1],xmm11[1]
     525:      	vmovupd	xmmword ptr [rdx + r10 + 0xe8], xmm0
     52f:      	vblendpd	xmm0, xmm15, xmm12, 0x1 # xmm0 = xmm12[0],xmm15[1]
     535:      	vmovupd	xmmword ptr [rdx + r10 + 0x78], xmm0
     53c:      	vmovhpd	qword ptr [rdx + r10 + 0xf8], xmm12
     546:      	add	r10, 0x100
     54d:      	add	r11, -0x2
     551:      	jne	0x190 <mag_div_vec2d8_independent+0x190>
     557:      	cmp	r8, rax
     55a:      	je	0x115 <mag_div_vec2d8_independent+0x115>
     560:      	jmp	0x9c <mag_div_vec2d8_independent+0x9c>
0000000000000000 <mag_div_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x27 <mag_div_vec2d_dependent+0x27>
       5:      	cmp	r8, 0x1
       9:      	jne	0x39 <mag_div_vec2d_dependent+0x39>
       b:      	vmovsd	xmm1, qword ptr [rip]   # 0x13 <mag_div_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      13:      	xor	eax, eax
      15:      	mov	r9, r8
      18:      	shl	r9, 0x5
      1c:      	test	r8b, 0x1
      20:      	jne	0xa1 <mag_div_vec2d_dependent+0xa1>
      22:      	jmp	0xb0 <mag_div_vec2d_dependent+0xb0>
      27:      	vxorps	xmm0, xmm0, xmm0
      2b:      	vxorps	xmm1, xmm1, xmm1
      2f:      	vmovsd	qword ptr [rdx], xmm0
      33:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      38:      	ret
      39:      	mov	r9, r8
      3c:      	and	r9, -0x2
      40:      	lea	r10, [rcx + 0x30]
      44:      	vmovsd	xmm0, qword ptr [rip]   # 0x4c <mag_div_vec2d_dependent+0x4c>
		0000000000000048:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      4c:      	xor	eax, eax
      4e:      	vmovsd	xmm1, qword ptr [rip]   # 0x56 <mag_div_vec2d_dependent+0x56>
		0000000000000052:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      56:      	nop	word ptr cs:[rax + rax]
      60:      	vmulsd	xmm0, xmm0, xmm1
      64:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x20]
      6a:      	vdivsd	xmm0, xmm0, qword ptr [r10 - 0x30]
      70:      	vmulsd	xmm0, xmm0, xmm1
      74:      	vaddsd	xmm0, xmm0, qword ptr [r10]
      79:      	vdivsd	xmm0, xmm0, qword ptr [r10 - 0x10]
      7f:      	add	rax, 0x2
      83:      	add	r10, 0x40
      87:      	cmp	r9, rax
      8a:      	jne	0x60 <mag_div_vec2d_dependent+0x60>
      8c:      	vmulsd	xmm1, xmm0, qword ptr [rip] # 0x94 <mag_div_vec2d_dependent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      94:      	mov	r9, r8
      97:      	shl	r9, 0x5
      9b:      	test	r8b, 0x1
      9f:      	je	0xb0 <mag_div_vec2d_dependent+0xb0>
      a1:      	shl	rax, 0x5
      a5:      	vaddsd	xmm0, xmm1, qword ptr [rcx + rax + 0x10]
      ab:      	vdivsd	xmm0, xmm0, qword ptr [rcx + rax]
      b0:      	vmovsd	xmm1, qword ptr [rcx + r9 - 0x8]
      b7:      	vdivsd	xmm1, xmm1, qword ptr [rcx + r9 - 0x18]
      be:      	vmovsd	qword ptr [rdx], xmm0
      c2:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      c7:      	ret
0000000000000000 <mag_div_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x162 <mag_div_vec2d_independent+0x162>
       9:      	cmp	r8, 0x4
       d:      	jb	0x39 <mag_div_vec2d_independent+0x39>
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
      33:      	je	0xc1 <mag_div_vec2d_independent+0xc1>
      39:      	xor	eax, eax
      3b:      	mov	r9, rax
      3e:      	or	r9, 0x1
      42:      	test	r8b, 0x1
      46:      	je	0x68 <mag_div_vec2d_independent+0x68>
      48:      	mov	r10, rax
      4b:      	shl	r10, 0x5
      4f:      	shl	rax, 0x4
      53:      	vmovupd	xmm0, xmmword ptr [rcx + r10 + 0x10]
      5a:      	vdivpd	xmm0, xmm0, xmmword ptr [rcx + r10]
      60:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      65:      	mov	rax, r9
      68:      	cmp	r8, r9
      6b:      	je	0x162 <mag_div_vec2d_independent+0x162>
      71:      	sub	r8, rax
      74:      	mov	r9, rax
      77:      	shl	r9, 0x5
      7b:      	add	rcx, r9
      7e:      	shl	rax, 0x4
      82:      	add	rdx, rax
      85:      	mov	eax, 0x10
      8a:      	nop	word ptr [rax + rax]
      90:      	vmovupd	xmm0, xmmword ptr [rcx + 2*rax - 0x10]
      96:      	vdivpd	xmm0, xmm0, xmmword ptr [rcx + 2*rax - 0x20]
      9c:      	vmovupd	xmmword ptr [rdx + rax - 0x10], xmm0
      a2:      	vmovupd	xmm0, xmmword ptr [rcx + 2*rax + 0x10]
      a8:      	vdivpd	xmm0, xmm0, xmmword ptr [rcx + 2*rax]
      ad:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      b2:      	add	rax, 0x20
      b6:      	add	r8, -0x2
      ba:      	jne	0x90 <mag_div_vec2d_independent+0x90>
      bc:      	jmp	0x162 <mag_div_vec2d_independent+0x162>
      c1:      	mov	rax, r8
      c4:      	and	rax, -0x4
      c8:      	xor	r9d, r9d
      cb:      	mov	r10, rax
      ce:      	nop
      d0:      	vmovupd	ymm0, ymmword ptr [rcx + 2*r9]
      d6:      	vmovupd	ymm1, ymmword ptr [rcx + 2*r9 + 0x20]
      dd:      	vmovupd	ymm2, ymmword ptr [rcx + 2*r9 + 0x40]
      e4:      	vmovupd	ymm3, ymmword ptr [rcx + 2*r9 + 0x60]
      eb:      	vperm2f128	ymm4, ymm0, ymm2, 0x20 # ymm4 = ymm0[0,1],ymm2[0,1]
      f1:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
      f7:      	vperm2f128	ymm0, ymm0, ymm2, 0x31 # ymm0 = ymm0[2,3],ymm2[2,3]
      fd:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
     103:      	vunpcklpd	ymm2, ymm4, ymm5 # ymm2 = ymm4[0],ymm5[0],ymm4[2],ymm5[2]
     107:      	vunpcklpd	ymm3, ymm0, ymm1 # ymm3 = ymm0[0],ymm1[0],ymm0[2],ymm1[2]
     10b:      	vdivpd	ymm2, ymm3, ymm2
     10f:      	vunpckhpd	ymm3, ymm4, ymm5 # ymm3 = ymm4[1],ymm5[1],ymm4[3],ymm5[3]
     113:      	vunpckhpd	ymm0, ymm0, ymm1 # ymm0 = ymm0[1],ymm1[1],ymm0[3],ymm1[3]
     117:      	vdivpd	ymm0, ymm0, ymm3
     11b:      	vpermpd	ymm1, ymm0, 0x60        # ymm1 = ymm0[0,0,2,1]
     121:      	vpermpd	ymm3, ymm2, 0xd4        # ymm3 = ymm2[0,1,1,3]
     127:      	vblendpd	ymm1, ymm3, ymm1, 0xa   # ymm1 = ymm3[0],ymm1[1],ymm3[2],ymm1[3]
     12d:      	vpermpd	ymm0, ymm0, 0xe6        # ymm0 = ymm0[2,1,2,3]
     133:      	vpermpd	ymm2, ymm2, 0xe6        # ymm2 = ymm2[2,1,2,3]
     139:      	vshufpd	ymm0, ymm2, ymm0, 0xc   # ymm0 = ymm2[0],ymm0[0],ymm2[3],ymm0[3]
     13e:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm0
     145:      	vmovupd	ymmword ptr [rdx + r9], ymm1
     14b:      	add	r9, 0x40
     14f:      	add	r10, -0x4
     153:      	jne	0xd0 <mag_div_vec2d_independent+0xd0>
     159:      	cmp	r8, rax
     15c:      	jne	0x3b <mag_div_vec2d_independent+0x3b>
     162:      	vzeroupper
     165:      	ret
0000000000000000 <mag_div_vec2f4_independent>:
       0:      	sub	rsp, 0x128
       7:      	vmovaps	xmmword ptr [rsp + 0x110], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0x100], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0xf0], xmm13
      22:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm12
      2b:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm11
      34:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm10
      3d:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm9
      46:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm8
      4f:      	vmovaps	xmmword ptr [rsp + 0x90], xmm7
      58:      	vmovaps	xmmword ptr [rsp + 0x80], xmm6
      61:      	test	r8, r8
      64:      	je	0x146 <mag_div_vec2f4_independent+0x146>
      6a:      	cmp	r8, 0x4
      6e:      	jb	0x9a <mag_div_vec2f4_independent+0x9a>
      70:      	mov	rax, r8
      73:      	shl	rax, 0x5
      77:      	add	rax, rdx
      7a:      	mov	r9, r8
      7d:      	shl	r9, 0x6
      81:      	add	r9, rcx
      84:      	cmp	rdx, r9
      87:      	setb	r9b
      8b:      	cmp	rcx, rax
      8e:      	setb	al
      91:      	test	r9b, al
      94:      	je	0x1ab <mag_div_vec2f4_independent+0x1ab>
      9a:      	xor	eax, eax
      9c:      	sub	r8, rax
      9f:      	shl	rax, 0x5
      a3:      	nop	word ptr cs:[rax + rax]
      b0:      	vmovdqu	ymm0, ymmword ptr [rcx + 2*rax]
      b5:      	vmovdqu	ymm1, ymmword ptr [rcx + 2*rax + 0x20]
      bb:      	vpsrlq	ymm2, ymm1, 0x20
      c0:      	vpmovzxdq	ymm3, xmmword ptr [rcx + 2*rax + 0x20]
      c7:      	vpermq	ymm4, ymm1, 0xd4        # ymm4 = ymm1[0,1,1,3]
      cd:      	vpblendd	ymm3, ymm4, ymm3, 0xcc  # ymm3 = ymm4[0,1],ymm3[2,3],ymm4[4,5],ymm3[6,7]
      d3:      	vpermq	ymm1, ymm1, 0xf6        # ymm1 = ymm1[2,1,3,3]
      d9:      	vpermq	ymm2, ymm2, 0xe8        # ymm2 = ymm2[0,2,2,3]
      df:      	vpblendd	ymm1, ymm1, ymm2, 0xcc  # ymm1 = ymm1[0,1],ymm2[2,3],ymm1[4,5],ymm2[6,7]
      e5:      	vperm2i128	ymm2, ymm3, ymm1, 0x31 # ymm2 = ymm3[2,3],ymm1[2,3]
      eb:      	vinserti128	ymm1, ymm3, xmm1, 0x1
      f1:      	vshufps	ymm1, ymm1, ymm2, 0x88  # ymm1 = ymm1[0,2],ymm2[0,2],ymm1[4,6],ymm2[4,6]
      f6:      	vpmovzxdq	ymm2, xmmword ptr [rcx + 2*rax]
      fc:      	vpsrlq	ymm3, ymm0, 0x20
     101:      	vpermq	ymm4, ymm0, 0xd4        # ymm4 = ymm0[0,1,1,3]
     107:      	vpblendd	ymm2, ymm4, ymm2, 0xcc  # ymm2 = ymm4[0,1],ymm2[2,3],ymm4[4,5],ymm2[6,7]
     10d:      	vpermq	ymm0, ymm0, 0xf6        # ymm0 = ymm0[2,1,3,3]
     113:      	vpermq	ymm3, ymm3, 0xe8        # ymm3 = ymm3[0,2,2,3]
     119:      	vpblendd	ymm0, ymm0, ymm3, 0xcc  # ymm0 = ymm0[0,1],ymm3[2,3],ymm0[4,5],ymm3[6,7]
     11f:      	vperm2i128	ymm3, ymm2, ymm0, 0x31 # ymm3 = ymm2[2,3],ymm0[2,3]
     125:      	vinserti128	ymm0, ymm2, xmm0, 0x1
     12b:      	vshufps	ymm0, ymm0, ymm3, 0x88  # ymm0 = ymm0[0,2],ymm3[0,2],ymm0[4,6],ymm3[4,6]
     130:      	vdivps	ymm0, ymm1, ymm0
     134:      	vmovups	ymmword ptr [rdx + rax], ymm0
     139:      	add	rax, 0x20
     13d:      	dec	r8
     140:      	jne	0xb0 <mag_div_vec2f4_independent+0xb0>
     146:      	vmovaps	xmm6, xmmword ptr [rsp + 0x80]
     14f:      	vmovaps	xmm7, xmmword ptr [rsp + 0x90]
     158:      	vmovaps	xmm8, xmmword ptr [rsp + 0xa0]
     161:      	vmovaps	xmm9, xmmword ptr [rsp + 0xb0]
     16a:      	vmovaps	xmm10, xmmword ptr [rsp + 0xc0]
     173:      	vmovaps	xmm11, xmmword ptr [rsp + 0xd0]
     17c:      	vmovaps	xmm12, xmmword ptr [rsp + 0xe0]
     185:      	vmovaps	xmm13, xmmword ptr [rsp + 0xf0]
     18e:      	vmovaps	xmm14, xmmword ptr [rsp + 0x100]
     197:      	vmovaps	xmm15, xmmword ptr [rsp + 0x110]
     1a0:      	add	rsp, 0x128
     1a7:      	vzeroupper
     1aa:      	ret
     1ab:      	mov	rax, r8
     1ae:      	and	rax, -0x4
     1b2:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x1bb <mag_div_vec2f4_independent+0x1bb>
		00000000000001b7:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     1bb:      	vmovups	ymmword ptr [rsp + 0x60], ymm0
     1c1:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x1ca <mag_div_vec2f4_independent+0x1ca>
		00000000000001c6:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     1ca:      	vmovups	ymmword ptr [rsp + 0x40], ymm0
     1d0:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x1d9 <mag_div_vec2f4_independent+0x1d9>
		00000000000001d5:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     1d9:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     1df:      	xor	r9d, r9d
     1e2:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x1eb <mag_div_vec2f4_independent+0x1eb>
		00000000000001e7:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     1eb:      	vmovups	ymmword ptr [rsp], ymm0
     1f0:      	mov	r10, rax
     1f3:      	nop	word ptr cs:[rax + rax]
     200:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xc0]
     20a:      	vmovsd	xmm4, qword ptr [rcx + 2*r9 + 0x80]
     214:      	vmovlhps	xmm4, xmm4, xmm0        # xmm4 = xmm4[0],xmm0[0]
     218:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x40]
     21f:      	vmovsd	xmm5, qword ptr [rcx + 2*r9]
     225:      	vmovlhps	xmm7, xmm5, xmm0        # xmm7 = xmm5[0],xmm0[0]
     229:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xe0]
     233:      	vmovsd	xmm5, qword ptr [rcx + 2*r9 + 0xa0]
     23d:      	vmovlhps	xmm12, xmm5, xmm0       # xmm12 = xmm5[0],xmm0[0]
     241:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x60]
     248:      	vmovsd	xmm5, qword ptr [rcx + 2*r9 + 0x20]
     24f:      	vmovlhps	xmm14, xmm5, xmm0       # xmm14 = xmm5[0],xmm0[0]
     253:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xc8]
     25d:      	vmovsd	xmm5, qword ptr [rcx + 2*r9 + 0x88]
     267:      	vmovlhps	xmm9, xmm5, xmm0        # xmm9 = xmm5[0],xmm0[0]
     26b:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x48]
     272:      	vmovsd	xmm5, qword ptr [rcx + 2*r9 + 0x8]
     279:      	vmovlhps	xmm11, xmm5, xmm0       # xmm11 = xmm5[0],xmm0[0]
     27d:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xe8]
     287:      	vmovsd	xmm5, qword ptr [rcx + 2*r9 + 0xa8]
     291:      	vmovlhps	xmm0, xmm5, xmm0        # xmm0 = xmm5[0],xmm0[0]
     295:      	vmovsd	xmm5, qword ptr [rcx + 2*r9 + 0x68]
     29c:      	vmovsd	xmm6, qword ptr [rcx + 2*r9 + 0x28]
     2a3:      	vmovlhps	xmm1, xmm6, xmm5        # xmm1 = xmm6[0],xmm5[0]
     2a7:      	vmovsd	xmm5, qword ptr [rcx + 2*r9 + 0xd0]
     2b1:      	vmovsd	xmm6, qword ptr [rcx + 2*r9 + 0x90]
     2bb:      	vmovlhps	xmm5, xmm6, xmm5        # xmm5 = xmm6[0],xmm5[0]
     2bf:      	vmovsd	xmm6, qword ptr [rcx + 2*r9 + 0x50]
     2c6:      	vmovsd	xmm8, qword ptr [rcx + 2*r9 + 0x10]
     2cd:      	vmovlhps	xmm6, xmm8, xmm6        # xmm6 = xmm8[0],xmm6[0]
     2d1:      	vmovsd	xmm8, qword ptr [rcx + 2*r9 + 0xf0]
     2db:      	vmovsd	xmm10, qword ptr [rcx + 2*r9 + 0xb0]
     2e5:      	vmovlhps	xmm8, xmm10, xmm8       # xmm8 = xmm10[0],xmm8[0]
     2ea:      	vmovsd	xmm10, qword ptr [rcx + 2*r9 + 0x70]
     2f1:      	vmovsd	xmm13, qword ptr [rcx + 2*r9 + 0x30]
     2f8:      	vmovlhps	xmm10, xmm13, xmm10     # xmm10 = xmm13[0],xmm10[0]
     2fd:      	vmovsd	xmm13, qword ptr [rcx + 2*r9 + 0xd8]
     307:      	vmovsd	xmm15, qword ptr [rcx + 2*r9 + 0x98]
     311:      	vmovlhps	xmm13, xmm15, xmm13     # xmm13 = xmm15[0],xmm13[0]
     316:      	vmovsd	xmm15, qword ptr [rcx + 2*r9 + 0x58]
     31d:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x18]
     324:      	vmovlhps	xmm15, xmm2, xmm15      # xmm15 = xmm2[0],xmm15[0]
     329:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0xf8]
     333:      	vmovsd	xmm3, qword ptr [rcx + 2*r9 + 0xb8]
     33d:      	vmovlhps	xmm2, xmm3, xmm2        # xmm2 = xmm3[0],xmm2[0]
     341:      	vshufps	xmm3, xmm14, xmm12, 0xdd # xmm3 = xmm14[1,3],xmm12[1,3]
     347:      	vshufps	xmm12, xmm14, xmm12, 0x88 # xmm12 = xmm14[0,2],xmm12[0,2]
     34d:      	vinsertf128	ymm3, ymm12, xmm3, 0x1
     353:      	vshufps	xmm12, xmm1, xmm0, 0xdd # xmm12 = xmm1[1,3],xmm0[1,3]
     358:      	vshufps	xmm0, xmm1, xmm0, 0x88  # xmm0 = xmm1[0,2],xmm0[0,2]
     35d:      	vshufps	xmm1, xmm7, xmm4, 0xdd  # xmm1 = xmm7[1,3],xmm4[1,3]
     362:      	vshufps	xmm4, xmm7, xmm4, 0x88  # xmm4 = xmm7[0,2],xmm4[0,2]
     367:      	vinsertf128	ymm1, ymm4, xmm1, 0x1
     36d:      	vdivps	ymm4, ymm3, ymm1
     371:      	vinsertf128	ymm0, ymm0, xmm12, 0x1
     377:      	vshufps	xmm1, xmm11, xmm9, 0xdd # xmm1 = xmm11[1,3],xmm9[1,3]
     37d:      	vshufps	xmm3, xmm11, xmm9, 0x88 # xmm3 = xmm11[0,2],xmm9[0,2]
     383:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
     389:      	vmovsd	xmm3, qword ptr [rcx + 2*r9 + 0x78]
     390:      	vdivps	ymm7, ymm0, ymm1
     394:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x38]
     39b:      	vmovlhps	xmm0, xmm0, xmm3        # xmm0 = xmm0[0],xmm3[0]
     39f:      	vshufps	xmm1, xmm0, xmm2, 0xdd  # xmm1 = xmm0[1,3],xmm2[1,3]
     3a4:      	vshufps	xmm0, xmm0, xmm2, 0x88  # xmm0 = xmm0[0,2],xmm2[0,2]
     3a9:      	vinsertf128	ymm0, ymm0, xmm1, 0x1
     3af:      	vshufps	xmm1, xmm15, xmm13, 0xdd # xmm1 = xmm15[1,3],xmm13[1,3]
     3b5:      	vshufps	xmm2, xmm15, xmm13, 0x88 # xmm2 = xmm15[0,2],xmm13[0,2]
     3bb:      	vshufps	xmm3, xmm10, xmm8, 0xdd # xmm3 = xmm10[1,3],xmm8[1,3]
     3c1:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     3c7:      	vdivps	ymm9, ymm0, ymm1
     3cb:      	vshufps	xmm0, xmm10, xmm8, 0x88 # xmm0 = xmm10[0,2],xmm8[0,2]
     3d1:      	vinsertf128	ymm0, ymm0, xmm3, 0x1
     3d7:      	vshufps	xmm1, xmm6, xmm5, 0xdd  # xmm1 = xmm6[1,3],xmm5[1,3]
     3dc:      	vshufps	xmm2, xmm6, xmm5, 0x88  # xmm2 = xmm6[0,2],xmm5[0,2]
     3e1:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     3e7:      	vdivps	ymm0, ymm0, ymm1
     3eb:      	vmovups	ymm5, ymmword ptr [rsp + 0x60]
     3f1:      	vpermps	ymm1, ymm5, ymm9
     3f6:      	vpermps	ymm2, ymm5, ymm0
     3fb:      	vblendps	ymm1, ymm2, ymm1, 0xc0  # ymm1 = ymm2[0,1,2,3,4,5],ymm1[6,7]
     401:      	vextractf128	xmm2, ymm4, 0x1
     407:      	vunpcklps	xmm3, xmm4, xmm2 # xmm3 = xmm4[0],xmm2[0],xmm4[1],xmm2[1]
     40b:      	vpermps	ymm5, ymm5, ymm7
     410:      	vblendps	xmm3, xmm5, xmm3, 0x3   # xmm3 = xmm3[0,1],xmm5[2,3]
     416:      	vblendps	ymm5, ymm3, ymm1, 0xf0  # ymm5 = ymm3[0,1,2,3],ymm1[4,5,6,7]
     41c:      	vmovups	ymm8, ymmword ptr [rsp + 0x40]
     422:      	vpermps	ymm1, ymm8, ymm9
     427:      	vpermps	ymm3, ymm8, ymm0
     42c:      	vblendps	ymm1, ymm3, ymm1, 0xc0  # ymm1 = ymm3[0,1,2,3,4,5],ymm1[6,7]
     432:      	vextractf128	xmm3, ymm7, 0x1
     438:      	vunpcklps	xmm6, xmm7, xmm3 # xmm6 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     43c:      	vpermps	ymm8, ymm8, ymm4
     441:      	vblendps	xmm6, xmm6, xmm8, 0x3   # xmm6 = xmm8[0,1],xmm6[2,3]
     447:      	vblendps	ymm1, ymm6, ymm1, 0xf0  # ymm1 = ymm6[0,1,2,3],ymm1[4,5,6,7]
     44d:      	vmovups	ymm10, ymmword ptr [rsp + 0x20]
     453:      	vpermps	ymm6, ymm10, ymm9
     458:      	vpermps	ymm8, ymm10, ymm0
     45d:      	vblendps	ymm6, ymm8, ymm6, 0xc0  # ymm6 = ymm8[0,1,2,3,4,5],ymm6[6,7]
     463:      	vunpckhps	xmm2, xmm4, xmm2 # xmm2 = xmm4[2],xmm2[2],xmm4[3],xmm2[3]
     467:      	vpermps	ymm8, ymm10, ymm7
     46c:      	vblendps	xmm2, xmm8, xmm2, 0x3   # xmm2 = xmm2[0,1],xmm8[2,3]
     472:      	vblendps	ymm2, ymm2, ymm6, 0xf0  # ymm2 = ymm2[0,1,2,3],ymm6[4,5,6,7]
     478:      	vmovups	ymm8, ymmword ptr [rsp]
     47d:      	vpermps	ymm6, ymm8, ymm9
     482:      	vpermps	ymm0, ymm8, ymm0
     487:      	vblendps	ymm0, ymm0, ymm6, 0xc0  # ymm0 = ymm0[0,1,2,3,4,5],ymm6[6,7]
     48d:      	vunpckhps	xmm3, xmm7, xmm3 # xmm3 = xmm7[2],xmm3[2],xmm7[3],xmm3[3]
     491:      	vpermps	ymm4, ymm8, ymm4
     496:      	vblendps	xmm3, xmm3, xmm4, 0x3   # xmm3 = xmm4[0,1],xmm3[2,3]
     49c:      	vblendps	ymm0, ymm3, ymm0, 0xf0  # ymm0 = ymm3[0,1,2,3],ymm0[4,5,6,7]
     4a2:      	vmovups	ymmword ptr [rdx + r9 + 0x60], ymm0
     4a9:      	vmovups	ymmword ptr [rdx + r9 + 0x40], ymm2
     4b0:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm1
     4b7:      	vmovups	ymmword ptr [rdx + r9], ymm5
     4bd:      	sub	r9, -0x80
     4c1:      	add	r10, -0x4
     4c5:      	jne	0x200 <mag_div_vec2f4_independent+0x200>
     4cb:      	cmp	r8, rax
     4ce:      	je	0x146 <mag_div_vec2f4_independent+0x146>
     4d4:      	jmp	0x9c <mag_div_vec2f4_independent+0x9c>
0000000000000000 <mag_div_vec2f8_independent>:
       0:      	sub	rsp, 0xf8
       7:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm13
      22:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm12
      2b:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm11
      34:      	vmovaps	xmmword ptr [rsp + 0x90], xmm10
      3d:      	vmovaps	xmmword ptr [rsp + 0x80], xmm9
      46:      	vmovaps	xmmword ptr [rsp + 0x70], xmm8
      4c:      	vmovaps	xmmword ptr [rsp + 0x60], xmm7
      52:      	vmovaps	xmmword ptr [rsp + 0x50], xmm6
      58:      	test	r8, r8
      5b:      	je	0x1d2 <mag_div_vec2f8_independent+0x1d2>
      61:      	cmp	r8, 0x4
      65:      	jb	0x91 <mag_div_vec2f8_independent+0x91>
      67:      	mov	rax, r8
      6a:      	shl	rax, 0x6
      6e:      	add	rax, rdx
      71:      	mov	r9, r8
      74:      	shl	r9, 0x7
      78:      	add	r9, rcx
      7b:      	cmp	rdx, r9
      7e:      	setb	r9b
      82:      	cmp	rcx, rax
      85:      	setb	al
      88:      	test	r9b, al
      8b:      	je	0x22e <mag_div_vec2f8_independent+0x22e>
      91:      	xor	eax, eax
      93:      	mov	r9, rax
      96:      	shl	r9, 0x7
      9a:      	add	rcx, r9
      9d:      	sub	r8, rax
      a0:      	shl	rax, 0x6
      a4:      	add	rdx, rax
      a7:      	mov	eax, 0x20
      ac:      	nop	dword ptr [rax]
      b0:      	vmovdqu	ymm1, ymmword ptr [rcx + 2*rax - 0x40]
      b6:      	vmovdqu	ymm0, ymmword ptr [rcx + 2*rax - 0x20]
      bc:      	vmovdqu	ymm2, ymmword ptr [rcx + 2*rax]
      c1:      	vmovdqu	ymm3, ymmword ptr [rcx + 2*rax + 0x20]
      c7:      	vpmovzxdq	ymm4, xmmword ptr [rcx + 2*rax]
      cd:      	vpsrlq	ymm5, ymm2, 0x20
      d2:      	vpermq	ymm6, ymm2, 0xd4        # ymm6 = ymm2[0,1,1,3]
      d8:      	vpblendd	ymm4, ymm6, ymm4, 0xcc  # ymm4 = ymm6[0,1],ymm4[2,3],ymm6[4,5],ymm4[6,7]
      de:      	vpermq	ymm2, ymm2, 0xf6        # ymm2 = ymm2[2,1,3,3]
      e4:      	vpermq	ymm5, ymm5, 0xe8        # ymm5 = ymm5[0,2,2,3]
      ea:      	vpblendd	ymm2, ymm2, ymm5, 0xcc  # ymm2 = ymm2[0,1],ymm5[2,3],ymm2[4,5],ymm5[6,7]
      f0:      	vperm2i128	ymm5, ymm4, ymm2, 0x31 # ymm5 = ymm4[2,3],ymm2[2,3]
      f6:      	vinserti128	ymm2, ymm4, xmm2, 0x1
      fc:      	vshufps	ymm2, ymm2, ymm5, 0x88  # ymm2 = ymm2[0,2],ymm5[0,2],ymm2[4,6],ymm5[4,6]
     101:      	vpsrlq	ymm4, ymm1, 0x20
     106:      	vpmovzxdq	ymm5, xmmword ptr [rcx + 2*rax - 0x40]
     10d:      	vpermq	ymm6, ymm1, 0xd4        # ymm6 = ymm1[0,1,1,3]
     113:      	vpblendd	ymm5, ymm6, ymm5, 0xcc  # ymm5 = ymm6[0,1],ymm5[2,3],ymm6[4,5],ymm5[6,7]
     119:      	vpermq	ymm1, ymm1, 0xf6        # ymm1 = ymm1[2,1,3,3]
     11f:      	vpermq	ymm4, ymm4, 0xe8        # ymm4 = ymm4[0,2,2,3]
     125:      	vpblendd	ymm1, ymm1, ymm4, 0xcc  # ymm1 = ymm1[0,1],ymm4[2,3],ymm1[4,5],ymm4[6,7]
     12b:      	vperm2i128	ymm4, ymm5, ymm1, 0x31 # ymm4 = ymm5[2,3],ymm1[2,3]
     131:      	vinserti128	ymm1, ymm5, xmm1, 0x1
     137:      	vshufps	ymm1, ymm1, ymm4, 0x88  # ymm1 = ymm1[0,2],ymm4[0,2],ymm1[4,6],ymm4[4,6]
     13c:      	vdivps	ymm1, ymm2, ymm1
     140:      	vpsrlq	ymm2, ymm3, 0x20
     145:      	vpmovzxdq	ymm4, xmmword ptr [rcx + 2*rax + 0x20]
     14c:      	vpermq	ymm5, ymm3, 0xd4        # ymm5 = ymm3[0,1,1,3]
     152:      	vpblendd	ymm4, ymm5, ymm4, 0xcc  # ymm4 = ymm5[0,1],ymm4[2,3],ymm5[4,5],ymm4[6,7]
     158:      	vpermq	ymm3, ymm3, 0xf6        # ymm3 = ymm3[2,1,3,3]
     15e:      	vpermq	ymm2, ymm2, 0xe8        # ymm2 = ymm2[0,2,2,3]
     164:      	vpblendd	ymm2, ymm3, ymm2, 0xcc  # ymm2 = ymm3[0,1],ymm2[2,3],ymm3[4,5],ymm2[6,7]
     16a:      	vperm2i128	ymm3, ymm4, ymm2, 0x31 # ymm3 = ymm4[2,3],ymm2[2,3]
     170:      	vinserti128	ymm2, ymm4, xmm2, 0x1
     176:      	vshufps	ymm2, ymm2, ymm3, 0x88  # ymm2 = ymm2[0,2],ymm3[0,2],ymm2[4,6],ymm3[4,6]
     17b:      	vpmovzxdq	ymm3, xmmword ptr [rcx + 2*rax - 0x20]
     182:      	vpsrlq	ymm4, ymm0, 0x20
     187:      	vpermq	ymm5, ymm0, 0xd4        # ymm5 = ymm0[0,1,1,3]
     18d:      	vpblendd	ymm3, ymm5, ymm3, 0xcc  # ymm3 = ymm5[0,1],ymm3[2,3],ymm5[4,5],ymm3[6,7]
     193:      	vpermq	ymm0, ymm0, 0xf6        # ymm0 = ymm0[2,1,3,3]
     199:      	vpermq	ymm4, ymm4, 0xe8        # ymm4 = ymm4[0,2,2,3]
     19f:      	vpblendd	ymm0, ymm0, ymm4, 0xcc  # ymm0 = ymm0[0,1],ymm4[2,3],ymm0[4,5],ymm4[6,7]
     1a5:      	vperm2i128	ymm4, ymm3, ymm0, 0x31 # ymm4 = ymm3[2,3],ymm0[2,3]
     1ab:      	vinserti128	ymm0, ymm3, xmm0, 0x1
     1b1:      	vshufps	ymm0, ymm0, ymm4, 0x88  # ymm0 = ymm0[0,2],ymm4[0,2],ymm0[4,6],ymm4[4,6]
     1b6:      	vdivps	ymm0, ymm2, ymm0
     1ba:      	vmovups	ymmword ptr [rdx + rax - 0x20], ymm1
     1c0:      	vmovups	ymmword ptr [rdx + rax], ymm0
     1c5:      	add	rax, 0x40
     1c9:      	dec	r8
     1cc:      	jne	0xb0 <mag_div_vec2f8_independent+0xb0>
     1d2:      	vmovaps	xmm6, xmmword ptr [rsp + 0x50]
     1d8:      	vmovaps	xmm7, xmmword ptr [rsp + 0x60]
     1de:      	vmovaps	xmm8, xmmword ptr [rsp + 0x70]
     1e4:      	vmovaps	xmm9, xmmword ptr [rsp + 0x80]
     1ed:      	vmovaps	xmm10, xmmword ptr [rsp + 0x90]
     1f6:      	vmovaps	xmm11, xmmword ptr [rsp + 0xa0]
     1ff:      	vmovaps	xmm12, xmmword ptr [rsp + 0xb0]
     208:      	vmovaps	xmm13, xmmword ptr [rsp + 0xc0]
     211:      	vmovaps	xmm14, xmmword ptr [rsp + 0xd0]
     21a:      	vmovaps	xmm15, xmmword ptr [rsp + 0xe0]
     223:      	add	rsp, 0xf8
     22a:      	vzeroupper
     22d:      	ret
     22e:      	mov	rax, r8
     231:      	and	rax, -0x4
     235:      	lea	r9, [rcx + 0x1f8]
     23c:      	xor	r10d, r10d
     23f:      	mov	r11, rax
     242:      	nop	word ptr cs:[rax + rax]
     250:      	vmovsd	xmm0, qword ptr [r9 + 2*r10 - 0x78]
     257:      	vmovsd	xmm1, qword ptr [r9 + 2*r10 - 0xf8]
     261:      	vmovlhps	xmm1, xmm1, xmm0        # xmm1 = xmm1[0],xmm0[0]
     265:      	vmovsd	xmm0, qword ptr [r9 + 2*r10 - 0x178]
     26f:      	vmovsd	xmm2, qword ptr [r9 + 2*r10 - 0x1f8]
     279:      	vmovlhps	xmm2, xmm2, xmm0        # xmm2 = xmm2[0],xmm0[0]
     27d:      	vmovsd	xmm0, qword ptr [r9 + 2*r10 - 0x38]
     284:      	vmovsd	xmm3, qword ptr [r9 + 2*r10 - 0xb8]
     28e:      	vmovlhps	xmm0, xmm3, xmm0        # xmm0 = xmm3[0],xmm0[0]
     292:      	vmovsd	xmm3, qword ptr [r9 + 2*r10 - 0x138]
     29c:      	vmovsd	xmm4, qword ptr [r9 + 2*r10 - 0x1b8]
     2a6:      	vmovlhps	xmm3, xmm4, xmm3        # xmm3 = xmm4[0],xmm3[0]
     2aa:      	vshufps	xmm4, xmm3, xmm0, 0x88  # xmm4 = xmm3[0,2],xmm0[0,2]
     2af:      	vshufps	xmm3, xmm3, xmm0, 0xdd  # xmm3 = xmm3[1,3],xmm0[1,3]
     2b4:      	vshufps	xmm0, xmm2, xmm1, 0x88  # xmm0 = xmm2[0,2],xmm1[0,2]
     2b9:      	vdivps	xmm0, xmm4, xmm0
     2bd:      	vmovaps	xmmword ptr [rsp + 0x40], xmm0
     2c3:      	vshufps	xmm1, xmm2, xmm1, 0xdd  # xmm1 = xmm2[1,3],xmm1[1,3]
     2c8:      	vdivps	xmm0, xmm3, xmm1
     2cc:      	vmovaps	xmmword ptr [rsp + 0x30], xmm0
     2d2:      	vmovsd	xmm2, qword ptr [r9 + 2*r10 - 0x70]
     2d9:      	vmovsd	xmm3, qword ptr [r9 + 2*r10 - 0xf0]
     2e3:      	vmovlhps	xmm3, xmm3, xmm2        # xmm3 = xmm3[0],xmm2[0]
     2e7:      	vmovsd	xmm2, qword ptr [r9 + 2*r10 - 0x170]
     2f1:      	vmovsd	xmm4, qword ptr [r9 + 2*r10 - 0x1f0]
     2fb:      	vmovlhps	xmm4, xmm4, xmm2        # xmm4 = xmm4[0],xmm2[0]
     2ff:      	vmovsd	xmm2, qword ptr [r9 + 2*r10 - 0x30]
     306:      	vmovsd	xmm5, qword ptr [r9 + 2*r10 - 0xb0]
     310:      	vmovlhps	xmm2, xmm5, xmm2        # xmm2 = xmm5[0],xmm2[0]
     314:      	vmovsd	xmm5, qword ptr [r9 + 2*r10 - 0x130]
     31e:      	vmovsd	xmm6, qword ptr [r9 + 2*r10 - 0x1b0]
     328:      	vmovlhps	xmm5, xmm6, xmm5        # xmm5 = xmm6[0],xmm5[0]
     32c:      	vshufps	xmm6, xmm5, xmm2, 0x88  # xmm6 = xmm5[0,2],xmm2[0,2]
     331:      	vshufps	xmm5, xmm5, xmm2, 0xdd  # xmm5 = xmm5[1,3],xmm2[1,3]
     336:      	vshufps	xmm2, xmm4, xmm3, 0x88  # xmm2 = xmm4[0,2],xmm3[0,2]
     33b:      	vdivps	xmm0, xmm6, xmm2
     33f:      	vmovaps	xmmword ptr [rsp], xmm0
     344:      	vshufps	xmm3, xmm4, xmm3, 0xdd  # xmm3 = xmm4[1,3],xmm3[1,3]
     349:      	vdivps	xmm0, xmm5, xmm3
     34d:      	vmovaps	xmmword ptr [rsp + 0x20], xmm0
     353:      	vmovsd	xmm4, qword ptr [r9 + 2*r10 - 0x68]
     35a:      	vmovsd	xmm5, qword ptr [r9 + 2*r10 - 0xe8]
     364:      	vmovlhps	xmm5, xmm5, xmm4        # xmm5 = xmm5[0],xmm4[0]
     368:      	vmovsd	xmm4, qword ptr [r9 + 2*r10 - 0x168]
     372:      	vmovsd	xmm6, qword ptr [r9 + 2*r10 - 0x1e8]
     37c:      	vmovlhps	xmm6, xmm6, xmm4        # xmm6 = xmm6[0],xmm4[0]
     380:      	vmovsd	xmm4, qword ptr [r9 + 2*r10 - 0x28]
     387:      	vmovsd	xmm7, qword ptr [r9 + 2*r10 - 0xa8]
     391:      	vmovlhps	xmm4, xmm7, xmm4        # xmm4 = xmm7[0],xmm4[0]
     395:      	vmovsd	xmm7, qword ptr [r9 + 2*r10 - 0x128]
     39f:      	vmovsd	xmm8, qword ptr [r9 + 2*r10 - 0x1a8]
     3a9:      	vmovlhps	xmm7, xmm8, xmm7        # xmm7 = xmm8[0],xmm7[0]
     3ad:      	vshufps	xmm8, xmm7, xmm4, 0x88  # xmm8 = xmm7[0,2],xmm4[0,2]
     3b2:      	vshufps	xmm7, xmm7, xmm4, 0xdd  # xmm7 = xmm7[1,3],xmm4[1,3]
     3b7:      	vshufps	xmm4, xmm6, xmm5, 0x88  # xmm4 = xmm6[0,2],xmm5[0,2]
     3bc:      	vdivps	xmm4, xmm8, xmm4
     3c0:      	vshufps	xmm5, xmm6, xmm5, 0xdd  # xmm5 = xmm6[1,3],xmm5[1,3]
     3c5:      	vdivps	xmm3, xmm7, xmm5
     3c9:      	vmovsd	xmm6, qword ptr [r9 + 2*r10 - 0x60]
     3d0:      	vmovsd	xmm7, qword ptr [r9 + 2*r10 - 0xe0]
     3da:      	vmovlhps	xmm6, xmm7, xmm6        # xmm6 = xmm7[0],xmm6[0]
     3de:      	vmovsd	xmm7, qword ptr [r9 + 2*r10 - 0x160]
     3e8:      	vmovsd	xmm8, qword ptr [r9 + 2*r10 - 0x1e0]
     3f2:      	vmovlhps	xmm8, xmm8, xmm7        # xmm8 = xmm8[0],xmm7[0]
     3f6:      	vmovsd	xmm7, qword ptr [r9 + 2*r10 - 0x20]
     3fd:      	vmovsd	xmm9, qword ptr [r9 + 2*r10 - 0xa0]
     407:      	vmovlhps	xmm7, xmm9, xmm7        # xmm7 = xmm9[0],xmm7[0]
     40b:      	vmovsd	xmm9, qword ptr [r9 + 2*r10 - 0x120]
     415:      	vmovsd	xmm10, qword ptr [r9 + 2*r10 - 0x1a0]
     41f:      	vmovlhps	xmm9, xmm10, xmm9       # xmm9 = xmm10[0],xmm9[0]
     424:      	vshufps	xmm10, xmm9, xmm7, 0x88 # xmm10 = xmm9[0,2],xmm7[0,2]
     429:      	vshufps	xmm9, xmm9, xmm7, 0xdd  # xmm9 = xmm9[1,3],xmm7[1,3]
     42e:      	vshufps	xmm7, xmm8, xmm6, 0x88  # xmm7 = xmm8[0,2],xmm6[0,2]
     433:      	vdivps	xmm7, xmm10, xmm7
     437:      	vshufps	xmm6, xmm8, xmm6, 0xdd  # xmm6 = xmm8[1,3],xmm6[1,3]
     43c:      	vdivps	xmm0, xmm9, xmm6
     440:      	vmovaps	xmmword ptr [rsp + 0x10], xmm0
     446:      	vmovsd	xmm8, qword ptr [r9 + 2*r10 - 0x58]
     44d:      	vmovsd	xmm9, qword ptr [r9 + 2*r10 - 0xd8]
     457:      	vmovlhps	xmm9, xmm9, xmm8        # xmm9 = xmm9[0],xmm8[0]
     45c:      	vmovsd	xmm8, qword ptr [r9 + 2*r10 - 0x158]
     466:      	vmovsd	xmm10, qword ptr [r9 + 2*r10 - 0x1d8]
     470:      	vmovlhps	xmm10, xmm10, xmm8      # xmm10 = xmm10[0],xmm8[0]
     475:      	vmovsd	xmm8, qword ptr [r9 + 2*r10 - 0x18]
     47c:      	vmovsd	xmm11, qword ptr [r9 + 2*r10 - 0x98]
     486:      	vmovlhps	xmm8, xmm11, xmm8       # xmm8 = xmm11[0],xmm8[0]
     48b:      	vmovsd	xmm11, qword ptr [r9 + 2*r10 - 0x118]
     495:      	vmovsd	xmm12, qword ptr [r9 + 2*r10 - 0x198]
     49f:      	vmovlhps	xmm11, xmm12, xmm11     # xmm11 = xmm12[0],xmm11[0]
     4a4:      	vshufps	xmm12, xmm11, xmm8, 0x88 # xmm12 = xmm11[0,2],xmm8[0,2]
     4aa:      	vshufps	xmm11, xmm11, xmm8, 0xdd # xmm11 = xmm11[1,3],xmm8[1,3]
     4b0:      	vshufps	xmm8, xmm10, xmm9, 0x88 # xmm8 = xmm10[0,2],xmm9[0,2]
     4b6:      	vdivps	xmm8, xmm12, xmm8
     4bb:      	vshufps	xmm9, xmm10, xmm9, 0xdd # xmm9 = xmm10[1,3],xmm9[1,3]
     4c1:      	vdivps	xmm9, xmm11, xmm9
     4c6:      	vmovsd	xmm10, qword ptr [r9 + 2*r10 - 0x50]
     4cd:      	vmovsd	xmm11, qword ptr [r9 + 2*r10 - 0xd0]
     4d7:      	vmovlhps	xmm10, xmm11, xmm10     # xmm10 = xmm11[0],xmm10[0]
     4dc:      	vmovsd	xmm11, qword ptr [r9 + 2*r10 - 0x150]
     4e6:      	vmovsd	xmm12, qword ptr [r9 + 2*r10 - 0x1d0]
     4f0:      	vmovlhps	xmm12, xmm12, xmm11     # xmm12 = xmm12[0],xmm11[0]
     4f5:      	vmovsd	xmm11, qword ptr [r9 + 2*r10 - 0x10]
     4fc:      	vmovsd	xmm13, qword ptr [r9 + 2*r10 - 0x90]
     506:      	vmovlhps	xmm11, xmm13, xmm11     # xmm11 = xmm13[0],xmm11[0]
     50b:      	vmovsd	xmm13, qword ptr [r9 + 2*r10 - 0x110]
     515:      	vmovsd	xmm14, qword ptr [r9 + 2*r10 - 0x190]
     51f:      	vmovlhps	xmm13, xmm14, xmm13     # xmm13 = xmm14[0],xmm13[0]
     524:      	vshufps	xmm14, xmm13, xmm11, 0x88 # xmm14 = xmm13[0,2],xmm11[0,2]
     52a:      	vshufps	xmm13, xmm13, xmm11, 0xdd # xmm13 = xmm13[1,3],xmm11[1,3]
     530:      	vshufps	xmm11, xmm12, xmm10, 0x88 # xmm11 = xmm12[0,2],xmm10[0,2]
     536:      	vdivps	xmm11, xmm14, xmm11
     53b:      	vshufps	xmm10, xmm12, xmm10, 0xdd # xmm10 = xmm12[1,3],xmm10[1,3]
     541:      	vdivps	xmm10, xmm13, xmm10
     546:      	vmovsd	xmm12, qword ptr [r9 + 2*r10 - 0x48]
     54d:      	vmovsd	xmm13, qword ptr [r9 + 2*r10 - 0xc8]
     557:      	vmovlhps	xmm13, xmm13, xmm12     # xmm13 = xmm13[0],xmm12[0]
     55c:      	vmovsd	xmm12, qword ptr [r9 + 2*r10 - 0x148]
     566:      	vmovsd	xmm14, qword ptr [r9 + 2*r10 - 0x1c8]
     570:      	vmovlhps	xmm14, xmm14, xmm12     # xmm14 = xmm14[0],xmm12[0]
     575:      	vmovsd	xmm12, qword ptr [r9 + 2*r10 - 0x8]
     57c:      	vmovsd	xmm15, qword ptr [r9 + 2*r10 - 0x88]
     586:      	vmovlhps	xmm12, xmm15, xmm12     # xmm12 = xmm15[0],xmm12[0]
     58b:      	vmovsd	xmm15, qword ptr [r9 + 2*r10 - 0x108]
     595:      	vmovsd	xmm0, qword ptr [r9 + 2*r10 - 0x188]
     59f:      	vmovlhps	xmm0, xmm0, xmm15       # xmm0 = xmm0[0],xmm15[0]
     5a4:      	vshufps	xmm15, xmm0, xmm12, 0x88 # xmm15 = xmm0[0,2],xmm12[0,2]
     5aa:      	vshufps	xmm0, xmm0, xmm12, 0xdd # xmm0 = xmm0[1,3],xmm12[1,3]
     5b0:      	vshufps	xmm12, xmm14, xmm13, 0x88 # xmm12 = xmm14[0,2],xmm13[0,2]
     5b6:      	vdivps	xmm12, xmm15, xmm12
     5bb:      	vshufps	xmm13, xmm14, xmm13, 0xdd # xmm13 = xmm14[1,3],xmm13[1,3]
     5c1:      	vdivps	xmm13, xmm0, xmm13
     5c6:      	vmovsd	xmm0, qword ptr [r9 + 2*r10 - 0x40]
     5cd:      	vmovsd	xmm14, qword ptr [r9 + 2*r10 - 0xc0]
     5d7:      	vmovlhps	xmm0, xmm14, xmm0       # xmm0 = xmm14[0],xmm0[0]
     5db:      	vmovsd	xmm14, qword ptr [r9 + 2*r10 - 0x140]
     5e5:      	vmovsd	xmm15, qword ptr [r9 + 2*r10 - 0x1c0]
     5ef:      	vmovlhps	xmm14, xmm15, xmm14     # xmm14 = xmm15[0],xmm14[0]
     5f4:      	vmovsd	xmm15, qword ptr [r9 + 2*r10]
     5fa:      	vmovsd	xmm1, qword ptr [r9 + 2*r10 - 0x80]
     601:      	vmovlhps	xmm1, xmm1, xmm15       # xmm1 = xmm1[0],xmm15[0]
     606:      	vmovsd	xmm15, qword ptr [r9 + 2*r10 - 0x100]
     610:      	vmovsd	xmm2, qword ptr [r9 + 2*r10 - 0x180]
     61a:      	vmovlhps	xmm2, xmm2, xmm15       # xmm2 = xmm2[0],xmm15[0]
     61f:      	vshufps	xmm15, xmm2, xmm1, 0x88 # xmm15 = xmm2[0,2],xmm1[0,2]
     624:      	vshufps	xmm1, xmm2, xmm1, 0xdd  # xmm1 = xmm2[1,3],xmm1[1,3]
     629:      	vshufps	xmm2, xmm14, xmm0, 0x88 # xmm2 = xmm14[0,2],xmm0[0,2]
     62e:      	vdivps	xmm15, xmm15, xmm2
     632:      	vshufps	xmm0, xmm14, xmm0, 0xdd # xmm0 = xmm14[1,3],xmm0[1,3]
     637:      	vdivps	xmm14, xmm1, xmm0
     63b:      	vmovaps	xmm2, xmmword ptr [rsp + 0x20]
     641:      	vunpcklpd	xmm0, xmm2, xmmword ptr [rsp] # xmm0 = xmm2[0],mem[0]
     646:      	vmovaps	xmm5, xmmword ptr [rsp + 0x40]
     64c:      	vmovaps	xmm6, xmmword ptr [rsp + 0x30]
     652:      	vunpcklps	xmm1, xmm5, xmm6 # xmm1 = xmm5[0],xmm6[0],xmm5[1],xmm6[1]
     656:      	vshufps	xmm0, xmm1, xmm0, 0x24  # xmm0 = xmm1[0,1],xmm0[2,0]
     65b:      	vmovups	xmmword ptr [rdx + r10], xmm0
     661:      	vmovss	dword ptr [rdx + r10 + 0x10], xmm4
     668:      	vmovss	dword ptr [rdx + r10 + 0x14], xmm3
     66f:      	vmovss	dword ptr [rdx + r10 + 0x18], xmm7
     676:      	vinsertps	xmm0, xmm4, xmm2, 0x4c # xmm0 = xmm2[1],xmm4[1],zero,zero
     67c:      	vshufps	xmm0, xmm0, xmm3, 0xd4  # xmm0 = xmm0[0,1],xmm3[1,3]
     681:      	vinsertps	xmm0, xmm0, xmm7, 0x70 # xmm0 = xmm0[0,1,2],xmm7[1]
     687:      	vmovups	xmmword ptr [rdx + r10 + 0x4c], xmm0
     68e:      	vunpckhps	xmm0, xmm2, xmm4 # xmm0 = xmm2[2],xmm4[2],xmm2[3],xmm4[3]
     692:      	vblendps	xmm0, xmm3, xmm0, 0x3   # xmm0 = xmm0[0,1],xmm3[2,3]
     698:      	vinsertps	xmm0, xmm0, xmm7, 0xb0 # xmm0 = xmm0[0,1,2],xmm7[2]
     69e:      	vmovups	xmmword ptr [rdx + r10 + 0x8c], xmm0
     6a8:      	vshufps	xmm0, xmm4, xmm2, 0x33  # xmm0 = xmm4[3,0],xmm2[3,0]
     6ad:      	vshufps	xmm0, xmm0, xmm3, 0xf2  # xmm0 = xmm0[2,0],xmm3[3,3]
     6b2:      	vblendps	xmm0, xmm0, xmm7, 0x8   # xmm0 = xmm0[0,1,2],xmm7[3]
     6b8:      	vmovups	xmmword ptr [rdx + r10 + 0xcc], xmm0
     6c2:      	vmovlhps	xmm0, xmm11, xmm9       # xmm0 = xmm11[0],xmm9[0]
     6c7:      	vmovaps	xmm2, xmmword ptr [rsp + 0x10]
     6cd:      	vunpcklps	xmm1, xmm2, xmm8 # xmm1 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     6d2:      	vshufps	xmm0, xmm1, xmm0, 0x24  # xmm0 = xmm1[0,1],xmm0[2,0]
     6d7:      	vmovups	xmmword ptr [rdx + r10 + 0x1c], xmm0
     6de:      	vinsertps	xmm0, xmm8, xmm2, 0x4c # xmm0 = xmm2[1],xmm8[1],zero,zero
     6e4:      	vshufps	xmm0, xmm0, xmm9, 0xd4  # xmm0 = xmm0[0,1],xmm9[1,3]
     6ea:      	vinsertps	xmm0, xmm0, xmm11, 0x70 # xmm0 = xmm0[0,1,2],xmm11[1]
     6f0:      	vmovups	xmmword ptr [rdx + r10 + 0x5c], xmm0
     6f7:      	vunpckhps	xmm0, xmm2, xmm8 # xmm0 = xmm2[2],xmm8[2],xmm2[3],xmm8[3]
     6fc:      	vblendps	xmm0, xmm9, xmm0, 0x3   # xmm0 = xmm0[0,1],xmm9[2,3]
     702:      	vinsertps	xmm0, xmm0, xmm11, 0xb0 # xmm0 = xmm0[0,1,2],xmm11[2]
     708:      	vmovups	xmmword ptr [rdx + r10 + 0x9c], xmm0
     712:      	vshufps	xmm0, xmm8, xmm2, 0x33  # xmm0 = xmm8[3,0],xmm2[3,0]
     717:      	vshufps	xmm0, xmm0, xmm9, 0xf2  # xmm0 = xmm0[2,0],xmm9[3,3]
     71d:      	vblendps	xmm0, xmm0, xmm11, 0x8  # xmm0 = xmm0[0,1,2],xmm11[3]
     723:      	vmovups	xmmword ptr [rdx + r10 + 0xdc], xmm0
     72d:      	vmovlhps	xmm0, xmm15, xmm13      # xmm0 = xmm15[0],xmm13[0]
     732:      	vunpcklps	xmm1, xmm10, xmm12 # xmm1 = xmm10[0],xmm12[0],xmm10[1],xmm12[1]
     737:      	vshufps	xmm0, xmm1, xmm0, 0x24  # xmm0 = xmm1[0,1],xmm0[2,0]
     73c:      	vmovups	xmmword ptr [rdx + r10 + 0x2c], xmm0
     743:      	vinsertps	xmm0, xmm12, xmm10, 0x4c # xmm0 = xmm10[1],xmm12[1],zero,zero
     749:      	vshufps	xmm0, xmm0, xmm13, 0xd4 # xmm0 = xmm0[0,1],xmm13[1,3]
     74f:      	vinsertps	xmm0, xmm0, xmm15, 0x70 # xmm0 = xmm0[0,1,2],xmm15[1]
     755:      	vmovups	xmmword ptr [rdx + r10 + 0x6c], xmm0
     75c:      	vunpckhps	xmm0, xmm10, xmm12 # xmm0 = xmm10[2],xmm12[2],xmm10[3],xmm12[3]
     761:      	vblendps	xmm0, xmm13, xmm0, 0x3  # xmm0 = xmm0[0,1],xmm13[2,3]
     767:      	vinsertps	xmm0, xmm0, xmm15, 0xb0 # xmm0 = xmm0[0,1,2],xmm15[2]
     76d:      	vmovups	xmmword ptr [rdx + r10 + 0xac], xmm0
     777:      	vshufps	xmm0, xmm12, xmm10, 0x33 # xmm0 = xmm12[3,0],xmm10[3,0]
     77d:      	vshufps	xmm0, xmm0, xmm13, 0xf2 # xmm0 = xmm0[2,0],xmm13[3,3]
     783:      	vblendps	xmm0, xmm0, xmm15, 0x8  # xmm0 = xmm0[0,1,2],xmm15[3]
     789:      	vmovups	xmmword ptr [rdx + r10 + 0xec], xmm0
     793:      	vblendps	xmm0, xmm14, xmm5, 0x2  # xmm0 = xmm14[0],xmm5[1],xmm14[2,3]
     799:      	vshufps	xmm0, xmm0, xmm6, 0xd4  # xmm0 = xmm0[0,1],xmm6[1,3]
     79e:      	vmovaps	xmm3, xmmword ptr [rsp]
     7a3:      	vinsertps	xmm0, xmm0, xmm3, 0x70 # xmm0 = xmm0[0,1,2],xmm3[1]
     7a9:      	vmovups	xmmword ptr [rdx + r10 + 0x3c], xmm0
     7b0:      	vblendps	xmm0, xmm5, xmm14, 0x3  # xmm0 = xmm14[0,1],xmm5[2,3]
     7b6:      	vshufps	xmm0, xmm0, xmm6, 0xe9  # xmm0 = xmm0[1,2],xmm6[2,3]
     7bb:      	vinsertps	xmm0, xmm0, xmm3, 0xb0 # xmm0 = xmm0[0,1,2],xmm3[2]
     7c1:      	vmovups	xmmword ptr [rdx + r10 + 0x7c], xmm0
     7c8:      	vblendps	xmm0, xmm14, xmm5, 0x8  # xmm0 = xmm14[0,1,2],xmm5[3]
     7ce:      	vshufps	xmm0, xmm0, xmm6, 0xfe  # xmm0 = xmm0[2,3],xmm6[3,3]
     7d3:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     7d9:      	vmovups	xmmword ptr [rdx + r10 + 0xbc], xmm0
     7e3:      	vextractps	dword ptr [rdx + r10 + 0xfc], xmm14, 0x3
     7ee:      	add	r10, 0x100
     7f5:      	add	r11, -0x4
     7f9:      	jne	0x250 <mag_div_vec2f8_independent+0x250>
     7ff:      	cmp	r8, rax
     802:      	je	0x1d2 <mag_div_vec2f8_independent+0x1d2>
     808:      	jmp	0x93 <mag_div_vec2f8_independent+0x93>
0000000000000000 <mag_div_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x20 <mag_div_vec2f_dependent+0x20>
       5:      	cmp	r8, 0x1
       9:      	jne	0x29 <mag_div_vec2f_dependent+0x29>
       b:      	vmovss	xmm1, dword ptr [rip]   # 0x13 <mag_div_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3b800000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0x92 <mag_div_vec2f_dependent+0x92>
      1b:      	jmp	0xad <mag_div_vec2f_dependent+0xad>
      20:      	vxorps	xmm0, xmm0, xmm0
      24:      	vmovlps	qword ptr [rdx], xmm0
      28:      	ret
      29:      	mov	r11, r8
      2c:      	and	r11, -0x2
      30:      	lea	r9, [rcx - 0x10]
      34:      	vmovss	xmm0, dword ptr [rip]   # 0x3c <mag_div_vec2f_dependent+0x3c>
		0000000000000038:  IMAGE_REL_AMD64_REL32	__real@3e800000
      3c:      	xor	eax, eax
      3e:      	vmovss	xmm1, dword ptr [rip]   # 0x46 <mag_div_vec2f_dependent+0x46>
		0000000000000042:  IMAGE_REL_AMD64_REL32	__real@3c800000
      46:      	nop	word ptr cs:[rax + rax]
      50:      	vmulss	xmm0, xmm0, xmm1
      54:      	vaddss	xmm0, xmm0, dword ptr [r9 + 0x18]
      5a:      	vdivss	xmm0, xmm0, dword ptr [r9 + 0x10]
      60:      	mov	r10, qword ptr [r9 + 0x20]
      64:      	vmulss	xmm0, xmm0, xmm1
      68:      	vaddss	xmm0, xmm0, dword ptr [r9 + 0x28]
      6e:      	add	r9, 0x20
      72:      	vmovd	xmm2, r10d
      77:      	vdivss	xmm0, xmm0, xmm2
      7b:      	add	rax, 0x2
      7f:      	cmp	r11, rax
      82:      	jne	0x50 <mag_div_vec2f_dependent+0x50>
      84:      	vmulss	xmm1, xmm0, dword ptr [rip] # 0x8c <mag_div_vec2f_dependent+0x8c>
		0000000000000088:  IMAGE_REL_AMD64_REL32	__real@3c800000
      8c:      	test	r8b, 0x1
      90:      	je	0xad <mag_div_vec2f_dependent+0xad>
      92:      	shl	rax, 0x4
      96:      	lea	r9, [rcx + rax]
      9a:      	mov	r10, qword ptr [rcx + rax]
      9e:      	vaddss	xmm0, xmm1, dword ptr [rcx + rax + 0x8]
      a4:      	vmovd	xmm1, r10d
      a9:      	vdivss	xmm0, xmm0, xmm1
      ad:      	vmovss	xmm1, dword ptr [r9 + 0xc]
      b3:      	shr	r10, 0x20
      b7:      	vmovd	xmm2, r10d
      bc:      	vdivss	xmm1, xmm1, xmm2
      c0:      	vinsertps	xmm0, xmm0, xmm1, 0x10 # xmm0 = xmm0[0],xmm1[0],xmm0[2,3]
      c6:      	vmovlps	qword ptr [rdx], xmm0
      ca:      	ret
0000000000000000 <mag_div_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x74 <mag_div_vec2f_independent+0x74>
       5:      	cmp	r8, 0x4
       9:      	jb	0x2b <mag_div_vec2f_independent+0x2b>
       b:      	lea	rax, [rdx + 8*r8]
       f:      	mov	r9, r8
      12:      	shl	r9, 0x4
      16:      	add	r9, rcx
      19:      	cmp	rdx, r9
      1c:      	setb	r9b
      20:      	cmp	rcx, rax
      23:      	setb	al
      26:      	test	r9b, al
      29:      	je	0x78 <mag_div_vec2f_independent+0x78>
      2b:      	xor	eax, eax
      2d:      	mov	r9, rax
      30:      	shl	r9, 0x4
      34:      	add	rcx, r9
      37:      	add	rcx, 0x8
      3b:      	nop	dword ptr [rax + rax]
      40:      	vmovss	xmm0, dword ptr [rcx]
      44:      	vmovss	xmm1, dword ptr [rcx + 0x4]
      49:      	vdivss	xmm0, xmm0, dword ptr [rcx - 0x8]
      4e:      	vdivss	xmm1, xmm1, dword ptr [rcx - 0x4]
      53:      	vmovd	r9d, xmm0
      58:      	vmovd	r10d, xmm1
      5d:      	shl	r10, 0x20
      61:      	or	r9, r10
      64:      	mov	qword ptr [rdx + 8*rax], r9
      68:      	inc	rax
      6b:      	add	rcx, 0x10
      6f:      	cmp	r8, rax
      72:      	jne	0x40 <mag_div_vec2f_independent+0x40>
      74:      	vzeroupper
      77:      	ret
      78:      	mov	rax, r8
      7b:      	and	rax, -0x4
      7f:      	xor	r9d, r9d
      82:      	mov	r10, rcx
      85:      	nop	word ptr cs:[rax + rax]
      90:      	vmovups	ymm0, ymmword ptr [r10]
      95:      	vmovups	ymm1, ymmword ptr [r10 + 0x20]
      9b:      	vunpcklpd	ymm2, ymm0, ymm1 # ymm2 = ymm0[0],ymm1[0],ymm0[2],ymm1[2]
      9f:      	vpermpd	ymm2, ymm2, 0xd8        # ymm2 = ymm2[0,2,1,3]
      a5:      	vunpckhpd	ymm0, ymm0, ymm1 # ymm0 = ymm0[1],ymm1[1],ymm0[3],ymm1[3]
      a9:      	vpermpd	ymm0, ymm0, 0xd8        # ymm0 = ymm0[0,2,1,3]
      af:      	vextractf128	xmm1, ymm0, 0x1
      b5:      	vshufps	xmm3, xmm0, xmm1, 0x88  # xmm3 = xmm0[0,2],xmm1[0,2]
      ba:      	vshufps	xmm0, xmm0, xmm1, 0xdd  # xmm0 = xmm0[1,3],xmm1[1,3]
      bf:      	vextractf128	xmm1, ymm2, 0x1
      c5:      	vshufps	xmm4, xmm2, xmm1, 0x88  # xmm4 = xmm2[0,2],xmm1[0,2]
      ca:      	vdivps	xmm3, xmm3, xmm4
      ce:      	vshufps	xmm1, xmm2, xmm1, 0xdd  # xmm1 = xmm2[1,3],xmm1[1,3]
      d3:      	vdivps	xmm0, xmm0, xmm1
      d7:      	vpmovzxdq	ymm0, xmm0      # ymm0 = xmm0[0],zero,xmm0[1],zero,xmm0[2],zero,xmm0[3],zero
      dc:      	vpsllq	ymm0, ymm0, 0x20
      e1:      	vpmovzxdq	ymm1, xmm3      # ymm1 = xmm3[0],zero,xmm3[1],zero,xmm3[2],zero,xmm3[3],zero
      e6:      	vpblendd	ymm0, ymm1, ymm0, 0xaa  # ymm0 = ymm1[0],ymm0[1],ymm1[2],ymm0[3],ymm1[4],ymm0[5],ymm1[6],ymm0[7]
      ec:      	vmovdqu	ymmword ptr [rdx + 8*r9], ymm0
      f2:      	add	r9, 0x4
      f6:      	add	r10, 0x40
      fa:      	cmp	rax, r9
      fd:      	jne	0x90 <mag_div_vec2f_independent+0x90>
      ff:      	cmp	r8, rax
     102:      	je	0x74 <mag_div_vec2f_independent+0x74>
     108:      	jmp	0x2d <mag_div_vec2f_independent+0x2d>
0000000000000000 <mag_dot_vec2d2_independent>:
       0:      	sub	rsp, 0x18
       4:      	vmovapd	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0x316 <mag_dot_vec2d2_independent+0x316>
      12:      	cmp	r8, 0x4
      16:      	jb	0x42 <mag_dot_vec2d2_independent+0x42>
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
      3c:      	je	0x15d <mag_dot_vec2d2_independent+0x15d>
      42:      	xor	eax, eax
      44:      	mov	r9, rax
      47:      	or	r9, 0x1
      4b:      	test	r8b, 0x1
      4f:      	je	0xa3 <mag_dot_vec2d2_independent+0xa3>
      51:      	mov	r10, rax
      54:      	shl	r10, 0x6
      58:      	shl	rax, 0x4
      5c:      	vmovupd	xmm0, xmmword ptr [rcx + r10]
      62:      	vmovupd	xmm1, xmmword ptr [rcx + r10 + 0x10]
      69:      	vmovupd	xmm2, xmmword ptr [rcx + r10 + 0x20]
      70:      	vmovupd	xmm3, xmmword ptr [rcx + r10 + 0x30]
      77:      	vunpcklpd	xmm4, xmm0, xmm1 # xmm4 = xmm0[0],xmm1[0]
      7b:      	vunpcklpd	xmm5, xmm2, xmm3 # xmm5 = xmm2[0],xmm3[0]
      7f:      	vmulpd	xmm4, xmm4, xmm5
      83:      	vxorpd	xmm5, xmm5, xmm5
      87:      	vaddpd	xmm4, xmm4, xmm5
      8b:      	vunpckhpd	xmm0, xmm0, xmm1 # xmm0 = xmm0[1],xmm1[1]
      8f:      	vunpckhpd	xmm1, xmm2, xmm3 # xmm1 = xmm2[1],xmm3[1]
      93:      	vmulpd	xmm0, xmm0, xmm1
      97:      	vaddpd	xmm0, xmm4, xmm0
      9b:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      a0:      	mov	rax, r9
      a3:      	cmp	r8, r9
      a6:      	je	0x316 <mag_dot_vec2d2_independent+0x316>
      ac:      	sub	r8, rax
      af:      	mov	r9, rax
      b2:      	shl	r9, 0x6
      b6:      	add	rcx, r9
      b9:      	shl	rax, 0x4
      bd:      	add	rdx, rax
      c0:      	mov	eax, 0x10
      c5:      	vxorpd	xmm0, xmm0, xmm0
      c9:      	nop	dword ptr [rax]
      d0:      	vmovupd	xmm1, xmmword ptr [rcx + 4*rax - 0x40]
      d6:      	vmovupd	xmm2, xmmword ptr [rcx + 4*rax - 0x30]
      dc:      	vmovupd	xmm3, xmmword ptr [rcx + 4*rax - 0x20]
      e2:      	vmovupd	xmm4, xmmword ptr [rcx + 4*rax - 0x10]
      e8:      	vunpcklpd	xmm5, xmm1, xmm2 # xmm5 = xmm1[0],xmm2[0]
      ec:      	vunpcklpd	xmm6, xmm3, xmm4 # xmm6 = xmm3[0],xmm4[0]
      f0:      	vmulpd	xmm5, xmm5, xmm6
      f4:      	vaddpd	xmm5, xmm5, xmm0
      f8:      	vunpckhpd	xmm1, xmm1, xmm2 # xmm1 = xmm1[1],xmm2[1]
      fc:      	vunpckhpd	xmm2, xmm3, xmm4 # xmm2 = xmm3[1],xmm4[1]
     100:      	vmulpd	xmm1, xmm1, xmm2
     104:      	vaddpd	xmm1, xmm5, xmm1
     108:      	vmovupd	xmmword ptr [rdx + rax - 0x10], xmm1
     10e:      	vmovupd	xmm1, xmmword ptr [rcx + 4*rax]
     113:      	vmovupd	xmm2, xmmword ptr [rcx + 4*rax + 0x10]
     119:      	vmovupd	xmm3, xmmword ptr [rcx + 4*rax + 0x20]
     11f:      	vmovupd	xmm4, xmmword ptr [rcx + 4*rax + 0x30]
     125:      	vunpcklpd	xmm5, xmm1, xmm2 # xmm5 = xmm1[0],xmm2[0]
     129:      	vunpcklpd	xmm6, xmm3, xmm4 # xmm6 = xmm3[0],xmm4[0]
     12d:      	vmulpd	xmm5, xmm5, xmm6
     131:      	vaddpd	xmm5, xmm5, xmm0
     135:      	vunpckhpd	xmm1, xmm1, xmm2 # xmm1 = xmm1[1],xmm2[1]
     139:      	vunpckhpd	xmm2, xmm3, xmm4 # xmm2 = xmm3[1],xmm4[1]
     13d:      	vmulpd	xmm1, xmm1, xmm2
     141:      	vaddpd	xmm1, xmm5, xmm1
     145:      	vmovupd	xmmword ptr [rdx + rax], xmm1
     14a:      	add	rax, 0x20
     14e:      	add	r8, -0x2
     152:      	jne	0xd0 <mag_dot_vec2d2_independent+0xd0>
     158:      	jmp	0x316 <mag_dot_vec2d2_independent+0x316>
     15d:      	mov	rax, r8
     160:      	and	rax, -0x4
     164:      	xor	r9d, r9d
     167:      	vxorpd	xmm0, xmm0, xmm0
     16b:      	mov	r10, rax
     16e:      	nop
     170:      	vmovsd	xmm1, qword ptr [rcx + 4*r9 + 0x80]
     17a:      	vmovhpd	xmm2, xmm1, qword ptr [rcx + 4*r9 + 0xc0] # xmm2 = xmm1[0],mem[0]
     184:      	vmovsd	xmm3, qword ptr [rcx + 4*r9]
     18a:      	vmovsd	xmm4, qword ptr [rcx + 4*r9 + 0x8]
     191:      	vmovsd	xmm5, qword ptr [rcx + 4*r9 + 0x10]
     198:      	vmovsd	xmm1, qword ptr [rcx + 4*r9 + 0x18]
     19f:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + 4*r9 + 0x40] # xmm3 = xmm3[0],mem[0]
     1a6:      	vmovsd	xmm6, qword ptr [rcx + 4*r9 + 0x88]
     1b0:      	vmovhpd	xmm6, xmm6, qword ptr [rcx + 4*r9 + 0xc8] # xmm6 = xmm6[0],mem[0]
     1ba:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + 4*r9 + 0x48] # xmm4 = xmm4[0],mem[0]
     1c1:      	vinsertf128	ymm2, ymm3, xmm2, 0x1
     1c7:      	vmovsd	xmm3, qword ptr [rcx + 4*r9 + 0xa0]
     1d1:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + 4*r9 + 0xe0] # xmm3 = xmm3[0],mem[0]
     1db:      	vinsertf128	ymm4, ymm4, xmm6, 0x1
     1e1:      	vmovsd	xmm6, qword ptr [rcx + 4*r9 + 0x20]
     1e8:      	vmovhpd	xmm6, xmm6, qword ptr [rcx + 4*r9 + 0x60] # xmm6 = xmm6[0],mem[0]
     1ef:      	vinsertf128	ymm3, ymm6, xmm3, 0x1
     1f5:      	vmovsd	xmm6, qword ptr [rcx + 4*r9 + 0xa8]
     1ff:      	vmovhpd	xmm6, xmm6, qword ptr [rcx + 4*r9 + 0xe8] # xmm6 = xmm6[0],mem[0]
     209:      	vmulpd	ymm2, ymm2, ymm3
     20d:      	vmovsd	xmm3, qword ptr [rcx + 4*r9 + 0x28]
     214:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + 4*r9 + 0x68] # xmm3 = xmm3[0],mem[0]
     21b:      	vinsertf128	ymm3, ymm3, xmm6, 0x1
     221:      	vmulpd	ymm3, ymm4, ymm3
     225:      	vaddpd	ymm2, ymm2, ymm0
     229:      	vmovsd	xmm4, qword ptr [rcx + 4*r9 + 0x90]
     233:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + 4*r9 + 0xd0] # xmm4 = xmm4[0],mem[0]
     23d:      	vmovhpd	xmm5, xmm5, qword ptr [rcx + 4*r9 + 0x50] # xmm5 = xmm5[0],mem[0]
     244:      	vaddpd	ymm2, ymm2, ymm3
     248:      	vmovsd	xmm3, qword ptr [rcx + 4*r9 + 0x98]
     252:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + 4*r9 + 0xd8] # xmm3 = xmm3[0],mem[0]
     25c:      	vinsertf128	ymm4, ymm5, xmm4, 0x1
     262:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + 4*r9 + 0x58] # xmm1 = xmm1[0],mem[0]
     269:      	vinsertf128	ymm1, ymm1, xmm3, 0x1
     26f:      	vmovsd	xmm3, qword ptr [rcx + 4*r9 + 0xb0]
     279:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + 4*r9 + 0xf0] # xmm3 = xmm3[0],mem[0]
     283:      	vmovsd	xmm5, qword ptr [rcx + 4*r9 + 0x30]
     28a:      	vmovhpd	xmm5, xmm5, qword ptr [rcx + 4*r9 + 0x70] # xmm5 = xmm5[0],mem[0]
     291:      	vinsertf128	ymm3, ymm5, xmm3, 0x1
     297:      	vmulpd	ymm3, ymm4, ymm3
     29b:      	vmovsd	xmm4, qword ptr [rcx + 4*r9 + 0xb8]
     2a5:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + 4*r9 + 0xf8] # xmm4 = xmm4[0],mem[0]
     2af:      	vmovsd	xmm5, qword ptr [rcx + 4*r9 + 0x38]
     2b6:      	vmovhpd	xmm5, xmm5, qword ptr [rcx + 4*r9 + 0x78] # xmm5 = xmm5[0],mem[0]
     2bd:      	vinsertf128	ymm4, ymm5, xmm4, 0x1
     2c3:      	vmulpd	ymm1, ymm1, ymm4
     2c7:      	vaddpd	ymm3, ymm3, ymm0
     2cb:      	vaddpd	ymm1, ymm3, ymm1
     2cf:      	vpermpd	ymm3, ymm1, 0x60        # ymm3 = ymm1[0,0,2,1]
     2d5:      	vpermpd	ymm4, ymm2, 0xd4        # ymm4 = ymm2[0,1,1,3]
     2db:      	vblendpd	ymm3, ymm4, ymm3, 0xa   # ymm3 = ymm4[0],ymm3[1],ymm4[2],ymm3[3]
     2e1:      	vpermpd	ymm1, ymm1, 0xe6        # ymm1 = ymm1[2,1,2,3]
     2e7:      	vpermpd	ymm2, ymm2, 0xe6        # ymm2 = ymm2[2,1,2,3]
     2ed:      	vshufpd	ymm1, ymm2, ymm1, 0xc   # ymm1 = ymm2[0],ymm1[0],ymm2[3],ymm1[3]
     2f2:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm1
     2f9:      	vmovupd	ymmword ptr [rdx + r9], ymm3
     2ff:      	add	r9, 0x40
     303:      	add	r10, -0x4
     307:      	jne	0x170 <mag_dot_vec2d2_independent+0x170>
     30d:      	cmp	r8, rax
     310:      	jne	0x44 <mag_dot_vec2d2_independent+0x44>
     316:      	vmovaps	xmm6, xmmword ptr [rsp]
     31b:      	add	rsp, 0x18
     31f:      	vzeroupper
     322:      	ret
0000000000000000 <mag_dot_vec2d4_independent>:
       0:      	sub	rsp, 0x68
       4:      	vmovapd	xmmword ptr [rsp + 0x50], xmm11
       a:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
      10:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      16:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      1c:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      22:      	vmovapd	xmmword ptr [rsp], xmm6
      27:      	test	r8, r8
      2a:      	je	0xcd <mag_dot_vec2d4_independent+0xcd>
      30:      	cmp	r8, 0x4
      34:      	jb	0x60 <mag_dot_vec2d4_independent+0x60>
      36:      	mov	rax, r8
      39:      	shl	rax, 0x5
      3d:      	add	rax, rdx
      40:      	mov	r9, r8
      43:      	shl	r9, 0x7
      47:      	add	r9, rcx
      4a:      	cmp	rdx, r9
      4d:      	setb	r9b
      51:      	cmp	rcx, rax
      54:      	setb	al
      57:      	test	r9b, al
      5a:      	je	0xf8 <mag_dot_vec2d4_independent+0xf8>
      60:      	xor	eax, eax
      62:      	sub	r8, rax
      65:      	shl	rax, 0x5
      69:      	vxorpd	xmm0, xmm0, xmm0
      6d:      	nop	dword ptr [rax]
      70:      	vmovupd	ymm1, ymmword ptr [rcx + 4*rax]
      75:      	vmovupd	ymm2, ymmword ptr [rcx + 4*rax + 0x20]
      7b:      	vmovupd	ymm3, ymmword ptr [rcx + 4*rax + 0x40]
      81:      	vmovupd	ymm4, ymmword ptr [rcx + 4*rax + 0x60]
      87:      	vperm2f128	ymm5, ymm1, ymm2, 0x31 # ymm5 = ymm1[2,3],ymm2[2,3]
      8d:      	vperm2f128	ymm1, ymm1, ymm2, 0x20 # ymm1 = ymm1[0,1],ymm2[0,1]
      93:      	vunpcklpd	ymm2, ymm1, ymm5 # ymm2 = ymm1[0],ymm5[0],ymm1[2],ymm5[2]
      97:      	vperm2f128	ymm6, ymm3, ymm4, 0x31 # ymm6 = ymm3[2,3],ymm4[2,3]
      9d:      	vperm2f128	ymm3, ymm3, ymm4, 0x20 # ymm3 = ymm3[0,1],ymm4[0,1]
      a3:      	vunpcklpd	ymm4, ymm3, ymm6 # ymm4 = ymm3[0],ymm6[0],ymm3[2],ymm6[2]
      a7:      	vmulpd	ymm2, ymm2, ymm4
      ab:      	vaddpd	ymm2, ymm2, ymm0
      af:      	vunpckhpd	ymm1, ymm1, ymm5 # ymm1 = ymm1[1],ymm5[1],ymm1[3],ymm5[3]
      b3:      	vunpckhpd	ymm3, ymm3, ymm6 # ymm3 = ymm3[1],ymm6[1],ymm3[3],ymm6[3]
      b7:      	vmulpd	ymm1, ymm1, ymm3
      bb:      	vaddpd	ymm1, ymm2, ymm1
      bf:      	vmovupd	ymmword ptr [rdx + rax], ymm1
      c4:      	add	rax, 0x20
      c8:      	dec	r8
      cb:      	jne	0x70 <mag_dot_vec2d4_independent+0x70>
      cd:      	vmovaps	xmm6, xmmword ptr [rsp]
      d2:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      d8:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      de:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      e4:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      ea:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
      f0:      	add	rsp, 0x68
      f4:      	vzeroupper
      f7:      	ret
      f8:      	mov	rax, r8
      fb:      	and	rax, -0x4
      ff:      	lea	r9, [rcx + 0x1f8]
     106:      	xor	r10d, r10d
     109:      	vxorpd	xmm0, xmm0, xmm0
     10d:      	mov	r11, rax
     110:      	vmovsd	xmm1, qword ptr [r9 + 4*r10 - 0xf8]
     11a:      	vmovhpd	xmm1, xmm1, qword ptr [r9 + 4*r10 - 0x78] # xmm1 = xmm1[0],mem[0]
     121:      	vmovsd	xmm2, qword ptr [r9 + 4*r10 - 0x1f8]
     12b:      	vmovsd	xmm3, qword ptr [r9 + 4*r10 - 0x1f0]
     135:      	vmovhpd	xmm2, xmm2, qword ptr [r9 + 4*r10 - 0x178] # xmm2 = xmm2[0],mem[0]
     13f:      	vmovsd	xmm4, qword ptr [r9 + 4*r10 - 0xf0]
     149:      	vmovhpd	xmm4, xmm4, qword ptr [r9 + 4*r10 - 0x70] # xmm4 = xmm4[0],mem[0]
     150:      	vmovhpd	xmm3, xmm3, qword ptr [r9 + 4*r10 - 0x170] # xmm3 = xmm3[0],mem[0]
     15a:      	vmovsd	xmm5, qword ptr [r9 + 4*r10 - 0xb8]
     164:      	vmovhpd	xmm5, xmm5, qword ptr [r9 + 4*r10 - 0x38] # xmm5 = xmm5[0],mem[0]
     16b:      	vmovsd	xmm6, qword ptr [r9 + 4*r10 - 0x1b8]
     175:      	vmovhpd	xmm6, xmm6, qword ptr [r9 + 4*r10 - 0x138] # xmm6 = xmm6[0],mem[0]
     17f:      	vmovsd	xmm7, qword ptr [r9 + 4*r10 - 0x1e8]
     189:      	vmovsd	xmm8, qword ptr [r9 + 4*r10 - 0xb0]
     193:      	vmovhpd	xmm8, xmm8, qword ptr [r9 + 4*r10 - 0x30] # xmm8 = xmm8[0],mem[0]
     19a:      	vmovsd	xmm9, qword ptr [r9 + 4*r10 - 0x1e0]
     1a4:      	vmovsd	xmm10, qword ptr [r9 + 4*r10 - 0x1b0]
     1ae:      	vmovhpd	xmm10, xmm10, qword ptr [r9 + 4*r10 - 0x130] # xmm10 = xmm10[0],mem[0]
     1b8:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     1be:      	vmovsd	xmm2, qword ptr [r9 + 4*r10 - 0xe8]
     1c8:      	vmovhpd	xmm11, xmm2, qword ptr [r9 + 4*r10 - 0x68] # xmm11 = xmm2[0],mem[0]
     1cf:      	vinsertf128	ymm2, ymm3, xmm4, 0x1
     1d5:      	vmovhpd	xmm3, xmm7, qword ptr [r9 + 4*r10 - 0x168] # xmm3 = xmm7[0],mem[0]
     1df:      	vmovsd	xmm4, qword ptr [r9 + 4*r10 - 0xe0]
     1e9:      	vmovhpd	xmm4, xmm4, qword ptr [r9 + 4*r10 - 0x60] # xmm4 = xmm4[0],mem[0]
     1f0:      	vmovhpd	xmm7, xmm9, qword ptr [r9 + 4*r10 - 0x160] # xmm7 = xmm9[0],mem[0]
     1fa:      	vinsertf128	ymm5, ymm6, xmm5, 0x1
     200:      	vmovsd	xmm6, qword ptr [r9 + 4*r10 - 0xa8]
     20a:      	vmovhpd	xmm6, xmm6, qword ptr [r9 + 4*r10 - 0x28] # xmm6 = xmm6[0],mem[0]
     211:      	vmulpd	ymm1, ymm1, ymm5
     215:      	vmovsd	xmm5, qword ptr [r9 + 4*r10 - 0x1a8]
     21f:      	vmovhpd	xmm5, xmm5, qword ptr [r9 + 4*r10 - 0x128] # xmm5 = xmm5[0],mem[0]
     229:      	vinsertf128	ymm8, ymm10, xmm8, 0x1
     22f:      	vmovsd	xmm9, qword ptr [r9 + 4*r10 - 0xa0]
     239:      	vmovhpd	xmm9, xmm9, qword ptr [r9 + 4*r10 - 0x20] # xmm9 = xmm9[0],mem[0]
     240:      	vmulpd	ymm2, ymm8, ymm2
     244:      	vmovsd	xmm8, qword ptr [r9 + 4*r10 - 0x1a0]
     24e:      	vmovhpd	xmm8, xmm8, qword ptr [r9 + 4*r10 - 0x120] # xmm8 = xmm8[0],mem[0]
     258:      	vinsertf128	ymm3, ymm3, xmm11, 0x1
     25e:      	vmovsd	xmm10, qword ptr [r9 + 4*r10 - 0xd8]
     268:      	vmovhpd	xmm10, xmm10, qword ptr [r9 + 4*r10 - 0x58] # xmm10 = xmm10[0],mem[0]
     26f:      	vinsertf128	ymm4, ymm7, xmm4, 0x1
     275:      	vmovsd	xmm7, qword ptr [r9 + 4*r10 - 0x1d8]
     27f:      	vmovhpd	xmm7, xmm7, qword ptr [r9 + 4*r10 - 0x158] # xmm7 = xmm7[0],mem[0]
     289:      	vinsertf128	ymm5, ymm5, xmm6, 0x1
     28f:      	vmovsd	xmm6, qword ptr [r9 + 4*r10 - 0xd0]
     299:      	vmovhpd	xmm6, xmm6, qword ptr [r9 + 4*r10 - 0x50] # xmm6 = xmm6[0],mem[0]
     2a0:      	vmulpd	ymm3, ymm3, ymm5
     2a4:      	vmovsd	xmm5, qword ptr [r9 + 4*r10 - 0x1d0]
     2ae:      	vmovhpd	xmm5, xmm5, qword ptr [r9 + 4*r10 - 0x150] # xmm5 = xmm5[0],mem[0]
     2b8:      	vinsertf128	ymm8, ymm8, xmm9, 0x1
     2be:      	vmovsd	xmm9, qword ptr [r9 + 4*r10 - 0x98]
     2c8:      	vmovhpd	xmm9, xmm9, qword ptr [r9 + 4*r10 - 0x18] # xmm9 = xmm9[0],mem[0]
     2cf:      	vmulpd	ymm4, ymm8, ymm4
     2d3:      	vmovsd	xmm8, qword ptr [r9 + 4*r10 - 0x198]
     2dd:      	vmovhpd	xmm8, xmm8, qword ptr [r9 + 4*r10 - 0x118] # xmm8 = xmm8[0],mem[0]
     2e7:      	vinsertf128	ymm7, ymm7, xmm10, 0x1
     2ed:      	vmovsd	xmm10, qword ptr [r9 + 4*r10 - 0x90]
     2f7:      	vmovhpd	xmm10, xmm10, qword ptr [r9 + 4*r10 - 0x10] # xmm10 = xmm10[0],mem[0]
     2fe:      	vinsertf128	ymm6, ymm5, xmm6, 0x1
     304:      	vmovsd	xmm5, qword ptr [r9 + 4*r10 - 0x190]
     30e:      	vmovhpd	xmm11, xmm5, qword ptr [r9 + 4*r10 - 0x110] # xmm11 = xmm5[0],mem[0]
     318:      	vinsertf128	ymm5, ymm8, xmm9, 0x1
     31e:      	vmovsd	xmm8, qword ptr [r9 + 4*r10 - 0xc8]
     328:      	vmovhpd	xmm8, xmm8, qword ptr [r9 + 4*r10 - 0x48] # xmm8 = xmm8[0],mem[0]
     32f:      	vmulpd	ymm5, ymm7, ymm5
     333:      	vmovsd	xmm7, qword ptr [r9 + 4*r10 - 0x1c8]
     33d:      	vmovhpd	xmm7, xmm7, qword ptr [r9 + 4*r10 - 0x148] # xmm7 = xmm7[0],mem[0]
     347:      	vinsertf128	ymm9, ymm11, xmm10, 0x1
     34d:      	vmovsd	xmm10, qword ptr [r9 + 4*r10 - 0xc0]
     357:      	vmovhpd	xmm10, xmm10, qword ptr [r9 + 4*r10 - 0x40] # xmm10 = xmm10[0],mem[0]
     35e:      	vmulpd	ymm6, ymm9, ymm6
     362:      	vmovsd	xmm9, qword ptr [r9 + 4*r10 - 0x1c0]
     36c:      	vmovhpd	xmm9, xmm9, qword ptr [r9 + 4*r10 - 0x140] # xmm9 = xmm9[0],mem[0]
     376:      	vinsertf128	ymm7, ymm7, xmm8, 0x1
     37c:      	vmovsd	xmm8, qword ptr [r9 + 4*r10 - 0x88]
     386:      	vmovhpd	xmm8, xmm8, qword ptr [r9 + 4*r10 - 0x8] # xmm8 = xmm8[0],mem[0]
     38d:      	vinsertf128	ymm9, ymm9, xmm10, 0x1
     393:      	vmovsd	xmm10, qword ptr [r9 + 4*r10 - 0x188]
     39d:      	vmovhpd	xmm10, xmm10, qword ptr [r9 + 4*r10 - 0x108] # xmm10 = xmm10[0],mem[0]
     3a7:      	vinsertf128	ymm8, ymm10, xmm8, 0x1
     3ad:      	vmovsd	xmm10, qword ptr [r9 + 4*r10 - 0x80]
     3b4:      	vmovhpd	xmm10, xmm10, qword ptr [r9 + 4*r10] # xmm10 = xmm10[0],mem[0]
     3ba:      	vmulpd	ymm7, ymm8, ymm7
     3be:      	vmovsd	xmm8, qword ptr [r9 + 4*r10 - 0x180]
     3c8:      	vmovhpd	xmm8, xmm8, qword ptr [r9 + 4*r10 - 0x100] # xmm8 = xmm8[0],mem[0]
     3d2:      	vinsertf128	ymm8, ymm8, xmm10, 0x1
     3d8:      	vmulpd	ymm8, ymm9, ymm8
     3dd:      	vaddpd	ymm1, ymm1, ymm0
     3e1:      	vaddpd	ymm1, ymm1, ymm2
     3e5:      	vaddpd	ymm2, ymm3, ymm0
     3e9:      	vaddpd	ymm2, ymm2, ymm4
     3ed:      	vaddpd	ymm3, ymm5, ymm0
     3f1:      	vaddpd	ymm3, ymm3, ymm6
     3f5:      	vaddpd	ymm4, ymm7, ymm0
     3f9:      	vaddpd	ymm4, ymm8, ymm4
     3fd:      	vinsertf128	ymm5, ymm1, xmm3, 0x1
     403:      	vinsertf128	ymm6, ymm2, xmm4, 0x1
     409:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
     40f:      	vperm2f128	ymm2, ymm2, ymm4, 0x31 # ymm2 = ymm2[2,3],ymm4[2,3]
     415:      	vunpcklpd	ymm3, ymm5, ymm6 # ymm3 = ymm5[0],ymm6[0],ymm5[2],ymm6[2]
     419:      	vunpcklpd	ymm4, ymm1, ymm2 # ymm4 = ymm1[0],ymm2[0],ymm1[2],ymm2[2]
     41d:      	vunpckhpd	ymm5, ymm5, ymm6 # ymm5 = ymm5[1],ymm6[1],ymm5[3],ymm6[3]
     421:      	vunpckhpd	ymm1, ymm1, ymm2 # ymm1 = ymm1[1],ymm2[1],ymm1[3],ymm2[3]
     425:      	vmovupd	ymmword ptr [rdx + r10 + 0x60], ymm1
     42c:      	vmovupd	ymmword ptr [rdx + r10 + 0x40], ymm4
     433:      	vmovupd	ymmword ptr [rdx + r10 + 0x20], ymm5
     43a:      	vmovupd	ymmword ptr [rdx + r10], ymm3
     440:      	sub	r10, -0x80
     444:      	add	r11, -0x4
     448:      	jne	0x110 <mag_dot_vec2d4_independent+0x110>
     44e:      	cmp	r8, rax
     451:      	je	0xcd <mag_dot_vec2d4_independent+0xcd>
     457:      	jmp	0x62 <mag_dot_vec2d4_independent+0x62>
0000000000000000 <mag_dot_vec2d8_independent>:
       0:      	sub	rsp, 0x38
       4:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
       a:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      10:      	vmovapd	xmmword ptr [rsp], xmm6
      15:      	test	r8, r8
      18:      	je	0xe9 <mag_dot_vec2d8_independent+0xe9>
      1e:      	mov	eax, 0x20
      23:      	vxorpd	xmm0, xmm0, xmm0
      27:      	nop	word ptr [rax + rax]
      30:      	vmovupd	ymm1, ymmword ptr [rcx + 4*rax + 0x20]
      36:      	vmovupd	ymm2, ymmword ptr [rcx + 4*rax]
      3b:      	vmovupd	ymm3, ymmword ptr [rcx + 4*rax - 0x80]
      41:      	vmovupd	ymm4, ymmword ptr [rcx + 4*rax - 0x60]
      47:      	vmovupd	ymm5, ymmword ptr [rcx + 4*rax - 0x40]
      4d:      	vmovupd	ymm6, ymmword ptr [rcx + 4*rax - 0x20]
      53:      	vperm2f128	ymm7, ymm3, ymm4, 0x31 # ymm7 = ymm3[2,3],ymm4[2,3]
      59:      	vperm2f128	ymm3, ymm3, ymm4, 0x20 # ymm3 = ymm3[0,1],ymm4[0,1]
      5f:      	vunpcklpd	ymm4, ymm3, ymm7 # ymm4 = ymm3[0],ymm7[0],ymm3[2],ymm7[2]
      63:      	vperm2f128	ymm8, ymm2, ymm1, 0x31 # ymm8 = ymm2[2,3],ymm1[2,3]
      69:      	vperm2f128	ymm1, ymm2, ymm1, 0x20 # ymm1 = ymm2[0,1],ymm1[0,1]
      6f:      	vunpcklpd	ymm2, ymm1, ymm8 # ymm2 = ymm1[0],ymm8[0],ymm1[2],ymm8[2]
      74:      	vmulpd	ymm2, ymm4, ymm2
      78:      	vaddpd	ymm2, ymm2, ymm0
      7c:      	vunpckhpd	ymm3, ymm3, ymm7 # ymm3 = ymm3[1],ymm7[1],ymm3[3],ymm7[3]
      80:      	vunpckhpd	ymm1, ymm1, ymm8 # ymm1 = ymm1[1],ymm8[1],ymm1[3],ymm8[3]
      85:      	vmulpd	ymm1, ymm3, ymm1
      89:      	vaddpd	ymm1, ymm2, ymm1
      8d:      	vmovupd	ymm2, ymmword ptr [rcx + 4*rax + 0x60]
      93:      	vmovupd	ymm3, ymmword ptr [rcx + 4*rax + 0x40]
      99:      	vperm2f128	ymm4, ymm5, ymm6, 0x31 # ymm4 = ymm5[2,3],ymm6[2,3]
      9f:      	vperm2f128	ymm5, ymm5, ymm6, 0x20 # ymm5 = ymm5[0,1],ymm6[0,1]
      a5:      	vunpcklpd	ymm6, ymm5, ymm4 # ymm6 = ymm5[0],ymm4[0],ymm5[2],ymm4[2]
      a9:      	vperm2f128	ymm7, ymm3, ymm2, 0x31 # ymm7 = ymm3[2,3],ymm2[2,3]
      af:      	vperm2f128	ymm2, ymm3, ymm2, 0x20 # ymm2 = ymm3[0,1],ymm2[0,1]
      b5:      	vunpcklpd	ymm3, ymm2, ymm7 # ymm3 = ymm2[0],ymm7[0],ymm2[2],ymm7[2]
      b9:      	vmulpd	ymm3, ymm6, ymm3
      bd:      	vaddpd	ymm3, ymm3, ymm0
      c1:      	vunpckhpd	ymm4, ymm5, ymm4 # ymm4 = ymm5[1],ymm4[1],ymm5[3],ymm4[3]
      c5:      	vunpckhpd	ymm2, ymm2, ymm7 # ymm2 = ymm2[1],ymm7[1],ymm2[3],ymm7[3]
      c9:      	vmulpd	ymm2, ymm4, ymm2
      cd:      	vaddpd	ymm2, ymm3, ymm2
      d1:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm1
      d7:      	vmovupd	ymmword ptr [rdx + rax], ymm2
      dc:      	add	rax, 0x40
      e0:      	dec	r8
      e3:      	jne	0x30 <mag_dot_vec2d8_independent+0x30>
      e9:      	vmovaps	xmm6, xmmword ptr [rsp]
      ee:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      f4:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      fa:      	add	rsp, 0x38
      fe:      	vzeroupper
     101:      	ret
0000000000000000 <mag_dot_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <mag_dot_vec2d_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x2d <mag_dot_vec2d_dependent+0x2d>
       b:      	vmovsd	xmm1, qword ptr [rip]   # 0x13 <mag_dot_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xb2 <mag_dot_vec2d_dependent+0xb2>
      1f:      	jmp	0xd9 <mag_dot_vec2d_dependent+0xd9>
      24:      	vxorps	xmm0, xmm0, xmm0
      28:      	vmovsd	qword ptr [rdx], xmm0
      2c:      	ret
      2d:      	mov	r9, r8
      30:      	and	r9, -0x2
      34:      	lea	r10, [rcx + 0x38]
      38:      	vmovsd	xmm0, qword ptr [rip]   # 0x40 <mag_dot_vec2d_dependent+0x40>
		000000000000003c:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      40:      	xor	eax, eax
      42:      	vmovsd	xmm1, qword ptr [rip]   # 0x4a <mag_dot_vec2d_dependent+0x4a>
		0000000000000046:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      4a:      	vxorpd	xmm2, xmm2, xmm2
      4e:      	nop
      50:      	vmulsd	xmm0, xmm0, xmm1
      54:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x28]
      5a:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x38]
      60:      	vaddsd	xmm0, xmm0, xmm2
      64:      	vmovsd	xmm3, qword ptr [r10 - 0x30]
      6a:      	vmulsd	xmm3, xmm3, qword ptr [r10 - 0x20]
      70:      	vaddsd	xmm0, xmm3, xmm0
      74:      	vmulsd	xmm0, xmm0, xmm1
      78:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x8]
      7e:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x18]
      84:      	vmovsd	xmm3, qword ptr [r10 - 0x10]
      8a:      	vaddsd	xmm0, xmm0, xmm2
      8e:      	vmulsd	xmm3, xmm3, qword ptr [r10]
      93:      	vaddsd	xmm0, xmm3, xmm0
      97:      	add	rax, 0x2
      9b:      	add	r10, 0x40
      9f:      	cmp	r9, rax
      a2:      	jne	0x50 <mag_dot_vec2d_dependent+0x50>
      a4:      	vmulsd	xmm1, xmm0, qword ptr [rip] # 0xac <mag_dot_vec2d_dependent+0xac>
		00000000000000a8:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      ac:      	test	r8b, 0x1
      b0:      	je	0xd9 <mag_dot_vec2d_dependent+0xd9>
      b2:      	shl	rax, 0x5
      b6:      	vaddsd	xmm0, xmm1, qword ptr [rcx + rax + 0x10]
      bc:      	vmovsd	xmm1, qword ptr [rcx + rax + 0x8]
      c2:      	vmulsd	xmm0, xmm0, qword ptr [rcx + rax]
      c7:      	vxorpd	xmm2, xmm2, xmm2
      cb:      	vaddsd	xmm0, xmm0, xmm2
      cf:      	vmulsd	xmm1, xmm1, qword ptr [rcx + rax + 0x18]
      d5:      	vaddsd	xmm0, xmm1, xmm0
      d9:      	vmovsd	qword ptr [rdx], xmm0
      dd:      	ret
0000000000000000 <mag_dot_vec2d_independent>:
       0:      	sub	rsp, 0x78
       4:      	vmovapd	xmmword ptr [rsp + 0x60], xmm12
       a:      	vmovapd	xmmword ptr [rsp + 0x50], xmm11
      10:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
      16:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      1c:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      22:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      28:      	vmovapd	xmmword ptr [rsp], xmm6
      2d:      	test	r8, r8
      30:      	je	0x105 <mag_dot_vec2d_independent+0x105>
      36:      	cmp	r8, 0x4
      3a:      	jb	0x60 <mag_dot_vec2d_independent+0x60>
      3c:      	lea	rax, [rdx + 8*r8]
      40:      	mov	r9, r8
      43:      	shl	r9, 0x5
      47:      	add	r9, rcx
      4a:      	cmp	rdx, r9
      4d:      	setb	r9b
      51:      	cmp	rcx, rax
      54:      	setb	al
      57:      	test	r9b, al
      5a:      	je	0x136 <mag_dot_vec2d_independent+0x136>
      60:      	xor	eax, eax
      62:      	mov	r9, rax
      65:      	or	r9, 0x1
      69:      	test	r8b, 0x1
      6d:      	je	0x9c <mag_dot_vec2d_independent+0x9c>
      6f:      	mov	r10, rax
      72:      	shl	r10, 0x5
      76:      	vmovupd	xmm0, xmmword ptr [rcx + r10]
      7c:      	vmulpd	xmm0, xmm0, xmmword ptr [rcx + r10 + 0x10]
      83:      	vxorpd	xmm1, xmm1, xmm1
      87:      	vaddsd	xmm1, xmm0, xmm1
      8b:      	vshufpd	xmm0, xmm0, xmm0, 0x1   # xmm0 = xmm0[1,0]
      90:      	vaddsd	xmm0, xmm1, xmm0
      94:      	vmovsd	qword ptr [rdx + 8*rax], xmm0
      99:      	mov	rax, r9
      9c:      	cmp	r8, r9
      9f:      	je	0x105 <mag_dot_vec2d_independent+0x105>
      a1:      	mov	r9, rax
      a4:      	shl	r9, 0x5
      a8:      	add	rcx, r9
      ab:      	add	rcx, 0x30
      af:      	vxorpd	xmm0, xmm0, xmm0
      b3:      	nop	word ptr cs:[rax + rax]
      c0:      	vmovupd	xmm1, xmmword ptr [rcx - 0x30]
      c5:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx - 0x20]
      ca:      	vaddsd	xmm2, xmm1, xmm0
      ce:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
      d3:      	vaddsd	xmm1, xmm2, xmm1
      d7:      	vmovsd	qword ptr [rdx + 8*rax], xmm1
      dc:      	vmovupd	xmm1, xmmword ptr [rcx - 0x10]
      e1:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx]
      e5:      	vaddsd	xmm2, xmm1, xmm0
      e9:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
      ee:      	vaddsd	xmm1, xmm2, xmm1
      f2:      	vmovsd	qword ptr [rdx + 8*rax + 0x8], xmm1
      f8:      	add	rax, 0x2
      fc:      	add	rcx, 0x40
     100:      	cmp	r8, rax
     103:      	jne	0xc0 <mag_dot_vec2d_independent+0xc0>
     105:      	vmovaps	xmm6, xmmword ptr [rsp]
     10a:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     110:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     116:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     11c:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     122:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     128:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     12e:      	add	rsp, 0x78
     132:      	vzeroupper
     135:      	ret
     136:      	cmp	r8, 0x10
     13a:      	jae	0x143 <mag_dot_vec2d_independent+0x143>
     13c:      	xor	eax, eax
     13e:      	jmp	0x302 <mag_dot_vec2d_independent+0x302>
     143:      	mov	rax, r8
     146:      	and	rax, -0x10
     14a:      	lea	r9, [rcx + 0x180]
     151:      	xor	r10d, r10d
     154:      	vxorpd	xmm0, xmm0, xmm0
     158:      	nop	dword ptr [rax + rax]
     160:      	vmovupd	ymm1, ymmword ptr [r9 - 0x180]
     169:      	vmovupd	ymm2, ymmword ptr [r9 - 0x160]
     172:      	vmovupd	ymm3, ymmword ptr [r9 - 0x140]
     17b:      	vmovupd	ymm4, ymmword ptr [r9 - 0x120]
     184:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
     18a:      	vperm2f128	ymm6, ymm2, ymm4, 0x20 # ymm6 = ymm2[0,1],ymm4[0,1]
     190:      	vperm2f128	ymm3, ymm1, ymm3, 0x31 # ymm3 = ymm1[2,3],ymm3[2,3]
     196:      	vperm2f128	ymm2, ymm2, ymm4, 0x31 # ymm2 = ymm2[2,3],ymm4[2,3]
     19c:      	vunpcklpd	ymm1, ymm5, ymm6 # ymm1 = ymm5[0],ymm6[0],ymm5[2],ymm6[2]
     1a0:      	vunpcklpd	ymm4, ymm3, ymm2 # ymm4 = ymm3[0],ymm2[0],ymm3[2],ymm2[2]
     1a4:      	vmulpd	ymm1, ymm1, ymm4
     1a8:      	vunpckhpd	ymm4, ymm5, ymm6 # ymm4 = ymm5[1],ymm6[1],ymm5[3],ymm6[3]
     1ac:      	vunpckhpd	ymm2, ymm3, ymm2 # ymm2 = ymm3[1],ymm2[1],ymm3[3],ymm2[3]
     1b0:      	vmulpd	ymm2, ymm4, ymm2
     1b4:      	vmovupd	ymm3, ymmword ptr [r9 - 0x100]
     1bd:      	vmovupd	ymm4, ymmword ptr [r9 - 0xe0]
     1c6:      	vmovupd	ymm5, ymmword ptr [r9 - 0xc0]
     1cf:      	vmovupd	ymm6, ymmword ptr [r9 - 0xa0]
     1d8:      	vperm2f128	ymm7, ymm3, ymm5, 0x20 # ymm7 = ymm3[0,1],ymm5[0,1]
     1de:      	vperm2f128	ymm8, ymm4, ymm6, 0x20 # ymm8 = ymm4[0,1],ymm6[0,1]
     1e4:      	vperm2f128	ymm5, ymm3, ymm5, 0x31 # ymm5 = ymm3[2,3],ymm5[2,3]
     1ea:      	vperm2f128	ymm4, ymm4, ymm6, 0x31 # ymm4 = ymm4[2,3],ymm6[2,3]
     1f0:      	vunpcklpd	ymm3, ymm7, ymm8 # ymm3 = ymm7[0],ymm8[0],ymm7[2],ymm8[2]
     1f5:      	vunpcklpd	ymm6, ymm5, ymm4 # ymm6 = ymm5[0],ymm4[0],ymm5[2],ymm4[2]
     1f9:      	vmulpd	ymm3, ymm3, ymm6
     1fd:      	vunpckhpd	ymm6, ymm7, ymm8 # ymm6 = ymm7[1],ymm8[1],ymm7[3],ymm8[3]
     202:      	vunpckhpd	ymm4, ymm5, ymm4 # ymm4 = ymm5[1],ymm4[1],ymm5[3],ymm4[3]
     206:      	vmulpd	ymm4, ymm6, ymm4
     20a:      	vmovupd	ymm5, ymmword ptr [r9 - 0x80]
     210:      	vmovupd	ymm6, ymmword ptr [r9 - 0x60]
     216:      	vmovupd	ymm7, ymmword ptr [r9 - 0x40]
     21c:      	vmovupd	ymm8, ymmword ptr [r9 - 0x20]
     222:      	vperm2f128	ymm9, ymm5, ymm7, 0x20 # ymm9 = ymm5[0,1],ymm7[0,1]
     228:      	vperm2f128	ymm10, ymm6, ymm8, 0x20 # ymm10 = ymm6[0,1],ymm8[0,1]
     22e:      	vperm2f128	ymm5, ymm5, ymm7, 0x31 # ymm5 = ymm5[2,3],ymm7[2,3]
     234:      	vperm2f128	ymm6, ymm6, ymm8, 0x31 # ymm6 = ymm6[2,3],ymm8[2,3]
     23a:      	vunpcklpd	ymm7, ymm9, ymm10 # ymm7 = ymm9[0],ymm10[0],ymm9[2],ymm10[2]
     23f:      	vunpcklpd	ymm8, ymm5, ymm6 # ymm8 = ymm5[0],ymm6[0],ymm5[2],ymm6[2]
     243:      	vmulpd	ymm7, ymm8, ymm7
     247:      	vunpckhpd	ymm8, ymm9, ymm10 # ymm8 = ymm9[1],ymm10[1],ymm9[3],ymm10[3]
     24c:      	vunpckhpd	ymm5, ymm5, ymm6 # ymm5 = ymm5[1],ymm6[1],ymm5[3],ymm6[3]
     250:      	vmulpd	ymm5, ymm8, ymm5
     254:      	vmovupd	ymm6, ymmword ptr [r9]
     259:      	vmovupd	ymm8, ymmword ptr [r9 + 0x20]
     25f:      	vmovupd	ymm9, ymmword ptr [r9 + 0x40]
     265:      	vmovupd	ymm10, ymmword ptr [r9 + 0x60]
     26b:      	vperm2f128	ymm11, ymm6, ymm9, 0x20 # ymm11 = ymm6[0,1],ymm9[0,1]
     271:      	vperm2f128	ymm12, ymm8, ymm10, 0x20 # ymm12 = ymm8[0,1],ymm10[0,1]
     277:      	vperm2f128	ymm6, ymm6, ymm9, 0x31 # ymm6 = ymm6[2,3],ymm9[2,3]
     27d:      	vperm2f128	ymm8, ymm8, ymm10, 0x31 # ymm8 = ymm8[2,3],ymm10[2,3]
     283:      	vunpcklpd	ymm9, ymm11, ymm12 # ymm9 = ymm11[0],ymm12[0],ymm11[2],ymm12[2]
     288:      	vunpcklpd	ymm10, ymm6, ymm8 # ymm10 = ymm6[0],ymm8[0],ymm6[2],ymm8[2]
     28d:      	vmulpd	ymm9, ymm9, ymm10
     292:      	vunpckhpd	ymm10, ymm11, ymm12 # ymm10 = ymm11[1],ymm12[1],ymm11[3],ymm12[3]
     297:      	vunpckhpd	ymm6, ymm6, ymm8 # ymm6 = ymm6[1],ymm8[1],ymm6[3],ymm8[3]
     29c:      	vmulpd	ymm6, ymm10, ymm6
     2a0:      	vaddpd	ymm1, ymm1, ymm0
     2a4:      	vaddpd	ymm1, ymm1, ymm2
     2a8:      	vaddpd	ymm2, ymm3, ymm0
     2ac:      	vaddpd	ymm2, ymm2, ymm4
     2b0:      	vaddpd	ymm3, ymm7, ymm0
     2b4:      	vaddpd	ymm3, ymm3, ymm5
     2b8:      	vaddpd	ymm4, ymm9, ymm0
     2bc:      	vaddpd	ymm4, ymm4, ymm6
     2c0:      	vmovupd	ymmword ptr [rdx + 8*r10], ymm1
     2c6:      	vmovupd	ymmword ptr [rdx + 8*r10 + 0x20], ymm2
     2cd:      	vmovupd	ymmword ptr [rdx + 8*r10 + 0x40], ymm3
     2d4:      	vmovupd	ymmword ptr [rdx + 8*r10 + 0x60], ymm4
     2db:      	add	r10, 0x10
     2df:      	add	r9, 0x200
     2e6:      	cmp	rax, r10
     2e9:      	jne	0x160 <mag_dot_vec2d_independent+0x160>
     2ef:      	cmp	r8, rax
     2f2:      	je	0x105 <mag_dot_vec2d_independent+0x105>
     2f8:      	test	r8b, 0xc
     2fc:      	je	0x62 <mag_dot_vec2d_independent+0x62>
     302:      	mov	r9, rax
     305:      	mov	rax, r8
     308:      	and	rax, -0x4
     30c:      	mov	r10, r9
     30f:      	shl	r10, 0x5
     313:      	add	r10, rcx
     316:      	vxorpd	xmm0, xmm0, xmm0
     31a:      	nop	word ptr [rax + rax]
     320:      	vmovupd	ymm1, ymmword ptr [r10]
     325:      	vmovupd	ymm2, ymmword ptr [r10 + 0x20]
     32b:      	vmovupd	ymm3, ymmword ptr [r10 + 0x40]
     331:      	vmovupd	ymm4, ymmword ptr [r10 + 0x60]
     337:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
     33d:      	vperm2f128	ymm6, ymm2, ymm4, 0x20 # ymm6 = ymm2[0,1],ymm4[0,1]
     343:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
     349:      	vperm2f128	ymm2, ymm2, ymm4, 0x31 # ymm2 = ymm2[2,3],ymm4[2,3]
     34f:      	vunpcklpd	ymm3, ymm5, ymm6 # ymm3 = ymm5[0],ymm6[0],ymm5[2],ymm6[2]
     353:      	vunpcklpd	ymm4, ymm1, ymm2 # ymm4 = ymm1[0],ymm2[0],ymm1[2],ymm2[2]
     357:      	vmulpd	ymm3, ymm3, ymm4
     35b:      	vaddpd	ymm3, ymm3, ymm0
     35f:      	vunpckhpd	ymm4, ymm5, ymm6 # ymm4 = ymm5[1],ymm6[1],ymm5[3],ymm6[3]
     363:      	vunpckhpd	ymm1, ymm1, ymm2 # ymm1 = ymm1[1],ymm2[1],ymm1[3],ymm2[3]
     367:      	vmulpd	ymm1, ymm4, ymm1
     36b:      	vaddpd	ymm1, ymm3, ymm1
     36f:      	vmovupd	ymmword ptr [rdx + 8*r9], ymm1
     375:      	add	r9, 0x4
     379:      	sub	r10, -0x80
     37d:      	cmp	rax, r9
     380:      	jne	0x320 <mag_dot_vec2d_independent+0x320>
     382:      	cmp	r8, rax
     385:      	je	0x105 <mag_dot_vec2d_independent+0x105>
     38b:      	jmp	0x62 <mag_dot_vec2d_independent+0x62>
0000000000000000 <mag_dot_vec2f4_independent>:
       0:      	sub	rsp, 0x88
       7:      	vmovaps	xmmword ptr [rsp + 0x70], xmm13
       d:      	vmovaps	xmmword ptr [rsp + 0x60], xmm12
      13:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
      19:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      1f:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      25:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      2b:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      31:      	vmovaps	xmmword ptr [rsp], xmm6
      36:      	test	r8, r8
      39:      	je	0xc9 <mag_dot_vec2f4_independent+0xc9>
      3f:      	cmp	r8, 0x4
      43:      	jb	0x6f <mag_dot_vec2f4_independent+0x6f>
      45:      	mov	rax, r8
      48:      	shl	rax, 0x4
      4c:      	add	rax, rdx
      4f:      	mov	r9, r8
      52:      	shl	r9, 0x6
      56:      	add	r9, rcx
      59:      	cmp	rdx, r9
      5c:      	setb	r9b
      60:      	cmp	rcx, rax
      63:      	setb	al
      66:      	test	r9b, al
      69:      	je	0x103 <mag_dot_vec2f4_independent+0x103>
      6f:      	xor	eax, eax
      71:      	sub	r8, rax
      74:      	shl	rax, 0x4
      78:      	vxorps	xmm0, xmm0, xmm0
      7c:      	nop	dword ptr [rax]
      80:      	vmovups	xmm1, xmmword ptr [rcx + 4*rax]
      85:      	vmovups	xmm2, xmmword ptr [rcx + 4*rax + 0x10]
      8b:      	vmovups	xmm3, xmmword ptr [rcx + 4*rax + 0x20]
      91:      	vmovups	xmm4, xmmword ptr [rcx + 4*rax + 0x30]
      97:      	vshufps	xmm5, xmm3, xmm4, 0x88  # xmm5 = xmm3[0,2],xmm4[0,2]
      9c:      	vshufps	xmm3, xmm3, xmm4, 0xdd  # xmm3 = xmm3[1,3],xmm4[1,3]
      a1:      	vshufps	xmm4, xmm1, xmm2, 0x88  # xmm4 = xmm1[0,2],xmm2[0,2]
      a6:      	vmulps	xmm4, xmm4, xmm5
      aa:      	vaddps	xmm4, xmm4, xmm0
      ae:      	vshufps	xmm1, xmm1, xmm2, 0xdd  # xmm1 = xmm1[1,3],xmm2[1,3]
      b3:      	vmulps	xmm1, xmm1, xmm3
      b7:      	vaddps	xmm1, xmm4, xmm1
      bb:      	vmovups	xmmword ptr [rdx + rax], xmm1
      c0:      	add	rax, 0x10
      c4:      	dec	r8
      c7:      	jne	0x80 <mag_dot_vec2f4_independent+0x80>
      c9:      	vmovaps	xmm6, xmmword ptr [rsp]
      ce:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      d4:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      da:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      e0:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      e6:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
      ec:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
      f2:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
      f8:      	add	rsp, 0x88
      ff:      	vzeroupper
     102:      	ret
     103:      	mov	rax, r8
     106:      	and	rax, -0x4
     10a:      	xor	r9d, r9d
     10d:      	vxorps	xmm0, xmm0, xmm0
     111:      	vmovaps	ymm1, ymmword ptr [rip] # 0x119 <mag_dot_vec2f4_independent+0x119>
		0000000000000115:  IMAGE_REL_AMD64_REL32	__ymm@0000000500000001000000000000000000000004000000000000000000000000
     119:      	vmovaps	ymm2, ymmword ptr [rip] # 0x121 <mag_dot_vec2f4_independent+0x121>
		000000000000011d:  IMAGE_REL_AMD64_REL32	__ymm@0000000000000000000000050000000100000000000000000000000400000000
     121:      	vmovaps	ymm3, ymmword ptr [rip] # 0x129 <mag_dot_vec2f4_independent+0x129>
		0000000000000125:  IMAGE_REL_AMD64_REL32	__ymm@0000000700000003000000000000000000000006000000020000000000000000
     129:      	vmovaps	ymm4, ymmword ptr [rip] # 0x131 <mag_dot_vec2f4_independent+0x131>
		000000000000012d:  IMAGE_REL_AMD64_REL32	__ymm@0000000000000000000000070000000300000000000000000000000600000002
     131:      	mov	r10, rax
     134:      	nop	word ptr cs:[rax + rax]
     140:      	vmovsd	xmm5, qword ptr [rcx + 4*r9 + 0x48]
     147:      	vmovsd	xmm6, qword ptr [rcx + 4*r9 + 0x8]
     14e:      	vmovlhps	xmm5, xmm6, xmm5        # xmm5 = xmm6[0],xmm5[0]
     152:      	vmovsd	xmm6, qword ptr [rcx + 4*r9 + 0x40]
     159:      	vmovsd	xmm7, qword ptr [rcx + 4*r9]
     15f:      	vmovlhps	xmm6, xmm7, xmm6        # xmm6 = xmm7[0],xmm6[0]
     163:      	vmovsd	xmm7, qword ptr [rcx + 4*r9 + 0xc8]
     16d:      	vmovsd	xmm8, qword ptr [rcx + 4*r9 + 0x88]
     177:      	vmovlhps	xmm7, xmm8, xmm7        # xmm7 = xmm8[0],xmm7[0]
     17b:      	vmovsd	xmm8, qword ptr [rcx + 4*r9 + 0xc0]
     185:      	vmovsd	xmm9, qword ptr [rcx + 4*r9 + 0x80]
     18f:      	vmovlhps	xmm8, xmm9, xmm8        # xmm8 = xmm9[0],xmm8[0]
     194:      	vinsertf128	ymm7, ymm8, xmm7, 0x1
     19a:      	vinsertf128	ymm5, ymm6, xmm5, 0x1
     1a0:      	vshufps	ymm6, ymm5, ymm7, 0x88  # ymm6 = ymm5[0,2],ymm7[0,2],ymm5[4,6],ymm7[4,6]
     1a5:      	vmovsd	xmm8, qword ptr [rcx + 4*r9 + 0x68]
     1ac:      	vmovsd	xmm9, qword ptr [rcx + 4*r9 + 0x28]
     1b3:      	vmovlhps	xmm8, xmm9, xmm8        # xmm8 = xmm9[0],xmm8[0]
     1b8:      	vmovsd	xmm9, qword ptr [rcx + 4*r9 + 0x60]
     1bf:      	vmovsd	xmm10, qword ptr [rcx + 4*r9 + 0x20]
     1c6:      	vmovlhps	xmm9, xmm10, xmm9       # xmm9 = xmm10[0],xmm9[0]
     1cb:      	vmovsd	xmm10, qword ptr [rcx + 4*r9 + 0xe8]
     1d5:      	vmovsd	xmm11, qword ptr [rcx + 4*r9 + 0xa8]
     1df:      	vmovlhps	xmm10, xmm11, xmm10     # xmm10 = xmm11[0],xmm10[0]
     1e4:      	vmovsd	xmm11, qword ptr [rcx + 4*r9 + 0xe0]
     1ee:      	vmovsd	xmm12, qword ptr [rcx + 4*r9 + 0xa0]
     1f8:      	vmovlhps	xmm11, xmm12, xmm11     # xmm11 = xmm12[0],xmm11[0]
     1fd:      	vinsertf128	ymm10, ymm11, xmm10, 0x1
     203:      	vinsertf128	ymm8, ymm9, xmm8, 0x1
     209:      	vshufps	ymm9, ymm8, ymm10, 0x88 # ymm9 = ymm8[0,2],ymm10[0,2],ymm8[4,6],ymm10[4,6]
     20f:      	vmulps	ymm6, ymm9, ymm6
     213:      	vaddps	ymm6, ymm6, ymm0
     217:      	vshufps	ymm5, ymm5, ymm7, 0xdd  # ymm5 = ymm5[1,3],ymm7[1,3],ymm5[5,7],ymm7[5,7]
     21c:      	vshufps	ymm7, ymm8, ymm10, 0xdd # ymm7 = ymm8[1,3],ymm10[1,3],ymm8[5,7],ymm10[5,7]
     222:      	vmulps	ymm5, ymm5, ymm7
     226:      	vaddps	ymm5, ymm6, ymm5
     22a:      	vmovsd	xmm6, qword ptr [rcx + 4*r9 + 0x58]
     231:      	vmovsd	xmm7, qword ptr [rcx + 4*r9 + 0x18]
     238:      	vmovlhps	xmm6, xmm7, xmm6        # xmm6 = xmm7[0],xmm6[0]
     23c:      	vmovsd	xmm7, qword ptr [rcx + 4*r9 + 0x50]
     243:      	vmovsd	xmm8, qword ptr [rcx + 4*r9 + 0x10]
     24a:      	vmovlhps	xmm7, xmm8, xmm7        # xmm7 = xmm8[0],xmm7[0]
     24e:      	vmovsd	xmm8, qword ptr [rcx + 4*r9 + 0xd8]
     258:      	vmovsd	xmm9, qword ptr [rcx + 4*r9 + 0x98]
     262:      	vmovlhps	xmm8, xmm9, xmm8        # xmm8 = xmm9[0],xmm8[0]
     267:      	vmovsd	xmm9, qword ptr [rcx + 4*r9 + 0xd0]
     271:      	vmovsd	xmm10, qword ptr [rcx + 4*r9 + 0x90]
     27b:      	vmovlhps	xmm9, xmm10, xmm9       # xmm9 = xmm10[0],xmm9[0]
     280:      	vinsertf128	ymm8, ymm9, xmm8, 0x1
     286:      	vinsertf128	ymm6, ymm7, xmm6, 0x1
     28c:      	vshufps	ymm7, ymm6, ymm8, 0x88  # ymm7 = ymm6[0,2],ymm8[0,2],ymm6[4,6],ymm8[4,6]
     292:      	vmovsd	xmm9, qword ptr [rcx + 4*r9 + 0x78]
     299:      	vmovsd	xmm10, qword ptr [rcx + 4*r9 + 0x38]
     2a0:      	vmovlhps	xmm9, xmm10, xmm9       # xmm9 = xmm10[0],xmm9[0]
     2a5:      	vmovsd	xmm10, qword ptr [rcx + 4*r9 + 0x70]
     2ac:      	vmovsd	xmm11, qword ptr [rcx + 4*r9 + 0x30]
     2b3:      	vmovlhps	xmm10, xmm11, xmm10     # xmm10 = xmm11[0],xmm10[0]
     2b8:      	vmovsd	xmm11, qword ptr [rcx + 4*r9 + 0xf8]
     2c2:      	vmovsd	xmm12, qword ptr [rcx + 4*r9 + 0xb8]
     2cc:      	vmovlhps	xmm11, xmm12, xmm11     # xmm11 = xmm12[0],xmm11[0]
     2d1:      	vmovsd	xmm12, qword ptr [rcx + 4*r9 + 0xf0]
     2db:      	vmovsd	xmm13, qword ptr [rcx + 4*r9 + 0xb0]
     2e5:      	vmovlhps	xmm12, xmm13, xmm12     # xmm12 = xmm13[0],xmm12[0]
     2ea:      	vinsertf128	ymm11, ymm12, xmm11, 0x1
     2f0:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
     2f6:      	vshufps	ymm10, ymm9, ymm11, 0x88 # ymm10 = ymm9[0,2],ymm11[0,2],ymm9[4,6],ymm11[4,6]
     2fc:      	vmulps	ymm7, ymm10, ymm7
     300:      	vaddps	ymm7, ymm7, ymm0
     304:      	vshufps	ymm6, ymm6, ymm8, 0xdd  # ymm6 = ymm6[1,3],ymm8[1,3],ymm6[5,7],ymm8[5,7]
     30a:      	vshufps	ymm8, ymm9, ymm11, 0xdd # ymm8 = ymm9[1,3],ymm11[1,3],ymm9[5,7],ymm11[5,7]
     310:      	vmulps	ymm6, ymm8, ymm6
     314:      	vaddps	ymm6, ymm7, ymm6
     318:      	vpermps	ymm7, ymm1, ymm6
     31d:      	vpermps	ymm8, ymm2, ymm5
     322:      	vblendps	ymm7, ymm8, ymm7, 0xcc  # ymm7 = ymm8[0,1],ymm7[2,3],ymm8[4,5],ymm7[6,7]
     328:      	vpermps	ymm6, ymm3, ymm6
     32d:      	vpermps	ymm5, ymm4, ymm5
     332:      	vblendps	ymm5, ymm5, ymm6, 0xcc  # ymm5 = ymm5[0,1],ymm6[2,3],ymm5[4,5],ymm6[6,7]
     338:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm5
     33f:      	vmovups	ymmword ptr [rdx + r9], ymm7
     345:      	add	r9, 0x40
     349:      	add	r10, -0x4
     34d:      	jne	0x140 <mag_dot_vec2f4_independent+0x140>
     353:      	cmp	r8, rax
     356:      	je	0xc9 <mag_dot_vec2f4_independent+0xc9>
     35c:      	jmp	0x71 <mag_dot_vec2f4_independent+0x71>
0000000000000000 <mag_dot_vec2f8_independent>:
       0:      	sub	rsp, 0x128
       7:      	vmovaps	xmmword ptr [rsp + 0x110], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0x100], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0xf0], xmm13
      22:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm12
      2b:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm11
      34:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm10
      3d:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm9
      46:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm8
      4f:      	vmovaps	xmmword ptr [rsp + 0x90], xmm7
      58:      	vmovaps	xmmword ptr [rsp + 0x80], xmm6
      61:      	test	r8, r8
      64:      	je	0x119 <mag_dot_vec2f8_independent+0x119>
      6a:      	cmp	r8, 0x4
      6e:      	jb	0x9a <mag_dot_vec2f8_independent+0x9a>
      70:      	mov	rax, r8
      73:      	shl	rax, 0x5
      77:      	add	rax, rdx
      7a:      	mov	r9, r8
      7d:      	shl	r9, 0x7
      81:      	add	r9, rcx
      84:      	cmp	rdx, r9
      87:      	setb	r9b
      8b:      	cmp	rcx, rax
      8e:      	setb	al
      91:      	test	r9b, al
      94:      	je	0x17e <mag_dot_vec2f8_independent+0x17e>
      9a:      	xor	eax, eax
      9c:      	sub	r8, rax
      9f:      	shl	rax, 0x5
      a3:      	vxorps	xmm0, xmm0, xmm0
      a7:      	nop	word ptr [rax + rax]
      b0:      	vmovups	xmm1, xmmword ptr [rcx + 4*rax]
      b5:      	vmovups	xmm2, xmmword ptr [rcx + 4*rax + 0x40]
      bb:      	vmovups	xmm3, xmmword ptr [rcx + 4*rax + 0x50]
      c1:      	vinsertf128	ymm3, ymm3, xmmword ptr [rcx + 4*rax + 0x70], 0x1
      c9:      	vinsertf128	ymm2, ymm2, xmmword ptr [rcx + 4*rax + 0x60], 0x1
      d1:      	vmovups	xmm4, xmmword ptr [rcx + 4*rax + 0x10]
      d7:      	vshufps	ymm5, ymm2, ymm3, 0x88  # ymm5 = ymm2[0,2],ymm3[0,2],ymm2[4,6],ymm3[4,6]
      dc:      	vinsertf128	ymm4, ymm4, xmmword ptr [rcx + 4*rax + 0x30], 0x1
      e4:      	vshufps	ymm2, ymm2, ymm3, 0xdd  # ymm2 = ymm2[1,3],ymm3[1,3],ymm2[5,7],ymm3[5,7]
      e9:      	vinsertf128	ymm1, ymm1, xmmword ptr [rcx + 4*rax + 0x20], 0x1
      f1:      	vshufps	ymm3, ymm1, ymm4, 0x88  # ymm3 = ymm1[0,2],ymm4[0,2],ymm1[4,6],ymm4[4,6]
      f6:      	vmulps	ymm3, ymm3, ymm5
      fa:      	vaddps	ymm3, ymm3, ymm0
      fe:      	vshufps	ymm1, ymm1, ymm4, 0xdd  # ymm1 = ymm1[1,3],ymm4[1,3],ymm1[5,7],ymm4[5,7]
     103:      	vmulps	ymm1, ymm1, ymm2
     107:      	vaddps	ymm1, ymm3, ymm1
     10b:      	vmovups	ymmword ptr [rdx + rax], ymm1
     110:      	add	rax, 0x20
     114:      	dec	r8
     117:      	jne	0xb0 <mag_dot_vec2f8_independent+0xb0>
     119:      	vmovaps	xmm6, xmmword ptr [rsp + 0x80]
     122:      	vmovaps	xmm7, xmmword ptr [rsp + 0x90]
     12b:      	vmovaps	xmm8, xmmword ptr [rsp + 0xa0]
     134:      	vmovaps	xmm9, xmmword ptr [rsp + 0xb0]
     13d:      	vmovaps	xmm10, xmmword ptr [rsp + 0xc0]
     146:      	vmovaps	xmm11, xmmword ptr [rsp + 0xd0]
     14f:      	vmovaps	xmm12, xmmword ptr [rsp + 0xe0]
     158:      	vmovaps	xmm13, xmmword ptr [rsp + 0xf0]
     161:      	vmovaps	xmm14, xmmword ptr [rsp + 0x100]
     16a:      	vmovaps	xmm15, xmmword ptr [rsp + 0x110]
     173:      	add	rsp, 0x128
     17a:      	vzeroupper
     17d:      	ret
     17e:      	mov	rax, r8
     181:      	and	rax, -0x4
     185:      	lea	r9, [rcx + 0x1f8]
     18c:      	xor	r10d, r10d
     18f:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x198 <mag_dot_vec2f8_independent+0x198>
		0000000000000194:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     198:      	vmovups	ymmword ptr [rsp + 0x60], ymm0
     19e:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x1a7 <mag_dot_vec2f8_independent+0x1a7>
		00000000000001a3:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     1a7:      	vmovups	ymmword ptr [rsp + 0x40], ymm0
     1ad:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x1b6 <mag_dot_vec2f8_independent+0x1b6>
		00000000000001b2:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     1b6:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     1bc:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x1c5 <mag_dot_vec2f8_independent+0x1c5>
		00000000000001c1:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     1c5:      	vmovups	ymmword ptr [rsp], ymm0
     1ca:      	mov	r11, rax
     1cd:      	nop	dword ptr [rax]
     1d0:      	vmovsd	xmm5, qword ptr [r9 + 4*r10 - 0x160]
     1da:      	vmovsd	xmm6, qword ptr [r9 + 4*r10 - 0x1e0]
     1e4:      	vmovlhps	xmm8, xmm6, xmm5        # xmm8 = xmm6[0],xmm5[0]
     1e8:      	vmovsd	xmm5, qword ptr [r9 + 4*r10 - 0x168]
     1f2:      	vmovsd	xmm6, qword ptr [r9 + 4*r10 - 0x1e8]
     1fc:      	vmovlhps	xmm9, xmm6, xmm5        # xmm9 = xmm6[0],xmm5[0]
     200:      	vmovsd	xmm5, qword ptr [r9 + 4*r10 - 0x60]
     207:      	vmovsd	xmm6, qword ptr [r9 + 4*r10 - 0xe0]
     211:      	vmovlhps	xmm7, xmm6, xmm5        # xmm7 = xmm6[0],xmm5[0]
     215:      	vmovsd	xmm5, qword ptr [r9 + 4*r10 - 0x68]
     21c:      	vmovsd	xmm6, qword ptr [r9 + 4*r10 - 0xe8]
     226:      	vmovlhps	xmm11, xmm6, xmm5       # xmm11 = xmm6[0],xmm5[0]
     22a:      	vmovsd	xmm5, qword ptr [r9 + 4*r10 - 0x170]
     234:      	vmovsd	xmm6, qword ptr [r9 + 4*r10 - 0x1f0]
     23e:      	vmovlhps	xmm6, xmm6, xmm5        # xmm6 = xmm6[0],xmm5[0]
     242:      	vmovsd	xmm5, qword ptr [r9 + 4*r10 - 0x178]
     24c:      	vmovsd	xmm10, qword ptr [r9 + 4*r10 - 0x1f8]
     256:      	vmovlhps	xmm10, xmm10, xmm5      # xmm10 = xmm10[0],xmm5[0]
     25a:      	vmovsd	xmm5, qword ptr [r9 + 4*r10 - 0x70]
     261:      	vmovsd	xmm12, qword ptr [r9 + 4*r10 - 0xf0]
     26b:      	vmovlhps	xmm5, xmm12, xmm5       # xmm5 = xmm12[0],xmm5[0]
     26f:      	vmovsd	xmm12, qword ptr [r9 + 4*r10 - 0x78]
     276:      	vmovsd	xmm13, qword ptr [r9 + 4*r10 - 0xf8]
     280:      	vmovlhps	xmm12, xmm13, xmm12     # xmm12 = xmm13[0],xmm12[0]
     285:      	vinsertf128	ymm5, ymm12, xmm5, 0x1
     28b:      	vinsertf128	ymm6, ymm10, xmm6, 0x1
     291:      	vshufps	ymm10, ymm6, ymm5, 0x88 # ymm10 = ymm6[0,2],ymm5[0,2],ymm6[4,6],ymm5[4,6]
     296:      	vinsertf128	ymm7, ymm11, xmm7, 0x1
     29c:      	vinsertf128	ymm8, ymm9, xmm8, 0x1
     2a2:      	vshufps	ymm9, ymm8, ymm7, 0x88  # ymm9 = ymm8[0,2],ymm7[0,2],ymm8[4,6],ymm7[4,6]
     2a7:      	vmovsd	xmm11, qword ptr [r9 + 4*r10 - 0x120]
     2b1:      	vmovsd	xmm12, qword ptr [r9 + 4*r10 - 0x1a0]
     2bb:      	vmovlhps	xmm11, xmm12, xmm11     # xmm11 = xmm12[0],xmm11[0]
     2c0:      	vmovsd	xmm12, qword ptr [r9 + 4*r10 - 0x128]
     2ca:      	vmovsd	xmm13, qword ptr [r9 + 4*r10 - 0x1a8]
     2d4:      	vmovlhps	xmm12, xmm13, xmm12     # xmm12 = xmm13[0],xmm12[0]
     2d9:      	vmovsd	xmm13, qword ptr [r9 + 4*r10 - 0x20]
     2e0:      	vmovsd	xmm14, qword ptr [r9 + 4*r10 - 0xa0]
     2ea:      	vmovlhps	xmm13, xmm14, xmm13     # xmm13 = xmm14[0],xmm13[0]
     2ef:      	vmovsd	xmm14, qword ptr [r9 + 4*r10 - 0x28]
     2f6:      	vmovsd	xmm15, qword ptr [r9 + 4*r10 - 0xa8]
     300:      	vmovlhps	xmm14, xmm15, xmm14     # xmm14 = xmm15[0],xmm14[0]
     305:      	vmovsd	xmm15, qword ptr [r9 + 4*r10 - 0x130]
     30f:      	vmovsd	xmm3, qword ptr [r9 + 4*r10 - 0x1b0]
     319:      	vmovlhps	xmm3, xmm3, xmm15       # xmm3 = xmm3[0],xmm15[0]
     31e:      	vmovsd	xmm15, qword ptr [r9 + 4*r10 - 0x138]
     328:      	vmovsd	xmm0, qword ptr [r9 + 4*r10 - 0x1b8]
     332:      	vmovlhps	xmm0, xmm0, xmm15       # xmm0 = xmm0[0],xmm15[0]
     337:      	vmovsd	xmm15, qword ptr [r9 + 4*r10 - 0x30]
     33e:      	vmovsd	xmm1, qword ptr [r9 + 4*r10 - 0xb0]
     348:      	vmovlhps	xmm1, xmm1, xmm15       # xmm1 = xmm1[0],xmm15[0]
     34d:      	vmovsd	xmm15, qword ptr [r9 + 4*r10 - 0x38]
     354:      	vmovsd	xmm2, qword ptr [r9 + 4*r10 - 0xb8]
     35e:      	vmovlhps	xmm2, xmm2, xmm15       # xmm2 = xmm2[0],xmm15[0]
     363:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     369:      	vinsertf128	ymm0, ymm0, xmm3, 0x1
     36f:      	vshufps	ymm2, ymm0, ymm1, 0x88  # ymm2 = ymm0[0,2],ymm1[0,2],ymm0[4,6],ymm1[4,6]
     374:      	vmulps	ymm2, ymm10, ymm2
     378:      	vinsertf128	ymm3, ymm14, xmm13, 0x1
     37e:      	vinsertf128	ymm10, ymm12, xmm11, 0x1
     384:      	vshufps	ymm11, ymm10, ymm3, 0x88 # ymm11 = ymm10[0,2],ymm3[0,2],ymm10[4,6],ymm3[4,6]
     389:      	vmulps	ymm9, ymm9, ymm11
     38e:      	vxorps	xmm4, xmm4, xmm4
     392:      	vaddps	ymm2, ymm2, ymm4
     396:      	vaddps	ymm9, ymm9, ymm4
     39a:      	vshufps	ymm7, ymm8, ymm7, 0xdd  # ymm7 = ymm8[1,3],ymm7[1,3],ymm8[5,7],ymm7[5,7]
     39f:      	vshufps	ymm6, ymm6, ymm5, 0xdd  # ymm6 = ymm6[1,3],ymm5[1,3],ymm6[5,7],ymm5[5,7]
     3a4:      	vshufps	ymm3, ymm10, ymm3, 0xdd # ymm3 = ymm10[1,3],ymm3[1,3],ymm10[5,7],ymm3[5,7]
     3a9:      	vmulps	ymm3, ymm7, ymm3
     3ad:      	vaddps	ymm5, ymm9, ymm3
     3b1:      	vshufps	ymm0, ymm0, ymm1, 0xdd  # ymm0 = ymm0[1,3],ymm1[1,3],ymm0[5,7],ymm1[5,7]
     3b6:      	vmulps	ymm0, ymm6, ymm0
     3ba:      	vaddps	ymm6, ymm2, ymm0
     3be:      	vmovsd	xmm0, qword ptr [r9 + 4*r10 - 0x150]
     3c8:      	vmovsd	xmm1, qword ptr [r9 + 4*r10 - 0x1d0]
     3d2:      	vmovlhps	xmm0, xmm1, xmm0        # xmm0 = xmm1[0],xmm0[0]
     3d6:      	vmovsd	xmm1, qword ptr [r9 + 4*r10 - 0x158]
     3e0:      	vmovsd	xmm2, qword ptr [r9 + 4*r10 - 0x1d8]
     3ea:      	vmovlhps	xmm1, xmm2, xmm1        # xmm1 = xmm2[0],xmm1[0]
     3ee:      	vmovsd	xmm2, qword ptr [r9 + 4*r10 - 0x50]
     3f5:      	vmovsd	xmm3, qword ptr [r9 + 4*r10 - 0xd0]
     3ff:      	vmovlhps	xmm2, xmm3, xmm2        # xmm2 = xmm3[0],xmm2[0]
     403:      	vmovsd	xmm3, qword ptr [r9 + 4*r10 - 0x58]
     40a:      	vmovsd	xmm7, qword ptr [r9 + 4*r10 - 0xd8]
     414:      	vmovlhps	xmm3, xmm7, xmm3        # xmm3 = xmm7[0],xmm3[0]
     418:      	vmovsd	xmm7, qword ptr [r9 + 4*r10 - 0x140]
     422:      	vmovsd	xmm8, qword ptr [r9 + 4*r10 - 0x1c0]
     42c:      	vmovlhps	xmm8, xmm8, xmm7        # xmm8 = xmm8[0],xmm7[0]
     430:      	vmovsd	xmm7, qword ptr [r9 + 4*r10 - 0x148]
     43a:      	vmovsd	xmm9, qword ptr [r9 + 4*r10 - 0x1c8]
     444:      	vmovlhps	xmm9, xmm9, xmm7        # xmm9 = xmm9[0],xmm7[0]
     448:      	vmovsd	xmm7, qword ptr [r9 + 4*r10 - 0x40]
     44f:      	vmovsd	xmm10, qword ptr [r9 + 4*r10 - 0xc0]
     459:      	vmovlhps	xmm7, xmm10, xmm7       # xmm7 = xmm10[0],xmm7[0]
     45d:      	vmovsd	xmm10, qword ptr [r9 + 4*r10 - 0x48]
     464:      	vmovsd	xmm11, qword ptr [r9 + 4*r10 - 0xc8]
     46e:      	vmovlhps	xmm10, xmm11, xmm10     # xmm10 = xmm11[0],xmm10[0]
     473:      	vinsertf128	ymm7, ymm10, xmm7, 0x1
     479:      	vinsertf128	ymm8, ymm9, xmm8, 0x1
     47f:      	vinsertf128	ymm9, ymm3, xmm2, 0x1
     485:      	vinsertf128	ymm10, ymm1, xmm0, 0x1
     48b:      	vmovsd	xmm0, qword ptr [r9 + 4*r10 - 0x110]
     495:      	vmovsd	xmm1, qword ptr [r9 + 4*r10 - 0x190]
     49f:      	vmovlhps	xmm11, xmm1, xmm0       # xmm11 = xmm1[0],xmm0[0]
     4a3:      	vmovsd	xmm0, qword ptr [r9 + 4*r10 - 0x118]
     4ad:      	vmovsd	xmm1, qword ptr [r9 + 4*r10 - 0x198]
     4b7:      	vmovlhps	xmm0, xmm1, xmm0        # xmm0 = xmm1[0],xmm0[0]
     4bb:      	vmovsd	xmm1, qword ptr [r9 + 4*r10 - 0x10]
     4c2:      	vmovsd	xmm2, qword ptr [r9 + 4*r10 - 0x90]
     4cc:      	vmovlhps	xmm1, xmm2, xmm1        # xmm1 = xmm2[0],xmm1[0]
     4d0:      	vmovsd	xmm2, qword ptr [r9 + 4*r10 - 0x18]
     4d7:      	vmovsd	xmm3, qword ptr [r9 + 4*r10 - 0x98]
     4e1:      	vmovlhps	xmm2, xmm3, xmm2        # xmm2 = xmm3[0],xmm2[0]
     4e5:      	vmovsd	xmm3, qword ptr [r9 + 4*r10 - 0x100]
     4ef:      	vmovsd	xmm12, qword ptr [r9 + 4*r10 - 0x180]
     4f9:      	vmovlhps	xmm3, xmm12, xmm3       # xmm3 = xmm12[0],xmm3[0]
     4fd:      	vmovsd	xmm12, qword ptr [r9 + 4*r10 - 0x108]
     507:      	vmovsd	xmm13, qword ptr [r9 + 4*r10 - 0x188]
     511:      	vmovlhps	xmm12, xmm13, xmm12     # xmm12 = xmm13[0],xmm12[0]
     516:      	vmovsd	xmm13, qword ptr [r9 + 4*r10]
     51c:      	vmovsd	xmm14, qword ptr [r9 + 4*r10 - 0x80]
     523:      	vmovlhps	xmm13, xmm14, xmm13     # xmm13 = xmm14[0],xmm13[0]
     528:      	vmovsd	xmm14, qword ptr [r9 + 4*r10 - 0x8]
     52f:      	vmovsd	xmm15, qword ptr [r9 + 4*r10 - 0x88]
     539:      	vmovlhps	xmm14, xmm15, xmm14     # xmm14 = xmm15[0],xmm14[0]
     53e:      	vinsertf128	ymm13, ymm14, xmm13, 0x1
     544:      	vshufps	ymm14, ymm8, ymm7, 0x88 # ymm14 = ymm8[0,2],ymm7[0,2],ymm8[4,6],ymm7[4,6]
     549:      	vinsertf128	ymm3, ymm12, xmm3, 0x1
     54f:      	vshufps	ymm12, ymm3, ymm13, 0x88 # ymm12 = ymm3[0,2],ymm13[0,2],ymm3[4,6],ymm13[4,6]
     555:      	vmulps	ymm12, ymm14, ymm12
     55a:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     560:      	vshufps	ymm2, ymm10, ymm9, 0x88 # ymm2 = ymm10[0,2],ymm9[0,2],ymm10[4,6],ymm9[4,6]
     566:      	vinsertf128	ymm0, ymm0, xmm11, 0x1
     56c:      	vshufps	ymm11, ymm0, ymm1, 0x88 # ymm11 = ymm0[0,2],ymm1[0,2],ymm0[4,6],ymm1[4,6]
     571:      	vmulps	ymm2, ymm11, ymm2
     575:      	vshufps	ymm9, ymm10, ymm9, 0xdd # ymm9 = ymm10[1,3],ymm9[1,3],ymm10[5,7],ymm9[5,7]
     57b:      	vshufps	ymm8, ymm8, ymm7, 0xdd  # ymm8 = ymm8[1,3],ymm7[1,3],ymm8[5,7],ymm7[5,7]
     580:      	vaddps	ymm10, ymm12, ymm4
     584:      	vaddps	ymm2, ymm2, ymm4
     588:      	vshufps	ymm0, ymm0, ymm1, 0xdd  # ymm0 = ymm0[1,3],ymm1[1,3],ymm0[5,7],ymm1[5,7]
     58d:      	vmulps	ymm0, ymm9, ymm0
     591:      	vaddps	ymm7, ymm2, ymm0
     595:      	vshufps	ymm0, ymm3, ymm13, 0xdd # ymm0 = ymm3[1,3],ymm13[1,3],ymm3[5,7],ymm13[5,7]
     59b:      	vmulps	ymm0, ymm8, ymm0
     59f:      	vaddps	ymm0, ymm10, ymm0
     5a3:      	vmovups	ymm8, ymmword ptr [rsp + 0x60]
     5a9:      	vpermps	ymm1, ymm8, ymm0
     5ae:      	vpermps	ymm2, ymm8, ymm7
     5b3:      	vblendps	ymm1, ymm2, ymm1, 0xc0  # ymm1 = ymm2[0,1,2,3,4,5],ymm1[6,7]
     5b9:      	vextractf128	xmm2, ymm6, 0x1
     5bf:      	vunpcklps	xmm3, xmm6, xmm2 # xmm3 = xmm6[0],xmm2[0],xmm6[1],xmm2[1]
     5c3:      	vpermps	ymm8, ymm8, ymm5
     5c8:      	vblendps	xmm3, xmm8, xmm3, 0x3   # xmm3 = xmm3[0,1],xmm8[2,3]
     5ce:      	vblendps	ymm8, ymm3, ymm1, 0xf0  # ymm8 = ymm3[0,1,2,3],ymm1[4,5,6,7]
     5d4:      	vmovups	ymm10, ymmword ptr [rsp + 0x40]
     5da:      	vpermps	ymm1, ymm10, ymm0
     5df:      	vpermps	ymm3, ymm10, ymm7
     5e4:      	vblendps	ymm1, ymm3, ymm1, 0xc0  # ymm1 = ymm3[0,1,2,3,4,5],ymm1[6,7]
     5ea:      	vextractf128	xmm3, ymm5, 0x1
     5f0:      	vunpcklps	xmm9, xmm5, xmm3 # xmm9 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     5f4:      	vpermps	ymm10, ymm10, ymm6
     5f9:      	vblendps	xmm9, xmm9, xmm10, 0x3  # xmm9 = xmm10[0,1],xmm9[2,3]
     5ff:      	vblendps	ymm1, ymm9, ymm1, 0xf0  # ymm1 = ymm9[0,1,2,3],ymm1[4,5,6,7]
     605:      	vmovups	ymm11, ymmword ptr [rsp + 0x20]
     60b:      	vpermps	ymm9, ymm11, ymm0
     610:      	vpermps	ymm10, ymm11, ymm7
     615:      	vblendps	ymm9, ymm10, ymm9, 0xc0 # ymm9 = ymm10[0,1,2,3,4,5],ymm9[6,7]
     61b:      	vunpckhps	xmm2, xmm6, xmm2 # xmm2 = xmm6[2],xmm2[2],xmm6[3],xmm2[3]
     61f:      	vpermps	ymm10, ymm11, ymm5
     624:      	vblendps	xmm2, xmm10, xmm2, 0x3  # xmm2 = xmm2[0,1],xmm10[2,3]
     62a:      	vblendps	ymm2, ymm2, ymm9, 0xf0  # ymm2 = ymm2[0,1,2,3],ymm9[4,5,6,7]
     630:      	vmovups	ymm4, ymmword ptr [rsp]
     635:      	vpermps	ymm0, ymm4, ymm0
     63a:      	vpermps	ymm7, ymm4, ymm7
     63f:      	vblendps	ymm0, ymm7, ymm0, 0xc0  # ymm0 = ymm7[0,1,2,3,4,5],ymm0[6,7]
     645:      	vunpckhps	xmm3, xmm5, xmm3 # xmm3 = xmm5[2],xmm3[2],xmm5[3],xmm3[3]
     649:      	vpermps	ymm5, ymm4, ymm6
     64e:      	vblendps	xmm3, xmm3, xmm5, 0x3   # xmm3 = xmm5[0,1],xmm3[2,3]
     654:      	vblendps	ymm0, ymm3, ymm0, 0xf0  # ymm0 = ymm3[0,1,2,3],ymm0[4,5,6,7]
     65a:      	vmovups	ymmword ptr [rdx + r10 + 0x60], ymm0
     661:      	vmovups	ymmword ptr [rdx + r10 + 0x40], ymm2
     668:      	vmovups	ymmword ptr [rdx + r10 + 0x20], ymm1
     66f:      	vmovups	ymmword ptr [rdx + r10], ymm8
     675:      	sub	r10, -0x80
     679:      	add	r11, -0x4
     67d:      	jne	0x1d0 <mag_dot_vec2f8_independent+0x1d0>
     683:      	cmp	r8, rax
     686:      	je	0x119 <mag_dot_vec2f8_independent+0x119>
     68c:      	jmp	0x9c <mag_dot_vec2f8_independent+0x9c>
0000000000000000 <mag_dot_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x4d <mag_dot_vec2f_dependent+0x4d>
       5:      	add	rcx, 0xc
       9:      	vmovss	xmm1, dword ptr [rip]   # 0x11 <mag_dot_vec2f_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	vmovss	xmm0, dword ptr [rip]   # 0x19 <mag_dot_vec2f_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e000000
      19:      	vxorps	xmm2, xmm2, xmm2
      1d:      	nop	dword ptr [rax]
      20:      	vmovss	xmm3, dword ptr [rcx]
      24:      	vmulss	xmm1, xmm1, xmm0
      28:      	vaddss	xmm1, xmm1, dword ptr [rcx - 0x4]
      2d:      	vmulss	xmm1, xmm1, dword ptr [rcx - 0xc]
      32:      	vmulss	xmm3, xmm3, dword ptr [rcx - 0x8]
      37:      	vaddss	xmm1, xmm1, xmm2
      3b:      	vaddss	xmm1, xmm1, xmm3
      3f:      	add	rcx, 0x10
      43:      	dec	r8
      46:      	jne	0x20 <mag_dot_vec2f_dependent+0x20>
      48:      	vmovss	dword ptr [rdx], xmm1
      4c:      	ret
      4d:      	vxorps	xmm1, xmm1, xmm1
      51:      	vmovss	dword ptr [rdx], xmm1
      55:      	ret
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
      29:      	je	0x70 <mag_dot_vec2f_independent+0x70>
      2b:      	xor	eax, eax
      2d:      	mov	r9, rax
      30:      	shl	r9, 0x4
      34:      	add	rcx, r9
      37:      	add	rcx, 0x8
      3b:      	vxorps	xmm0, xmm0, xmm0
      3f:      	nop
      40:      	vmovss	xmm1, dword ptr [rcx - 0x8]
      45:      	vmovss	xmm2, dword ptr [rcx - 0x4]
      4a:      	vmulss	xmm1, xmm1, dword ptr [rcx]
      4e:      	vaddss	xmm1, xmm1, xmm0
      52:      	vmulss	xmm2, xmm2, dword ptr [rcx + 0x4]
      57:      	vaddss	xmm1, xmm1, xmm2
      5b:      	vmovss	dword ptr [rdx + 4*rax], xmm1
      60:      	inc	rax
      63:      	add	rcx, 0x10
      67:      	cmp	r8, rax
      6a:      	jne	0x40 <mag_dot_vec2f_independent+0x40>
      6c:      	vzeroupper
      6f:      	ret
      70:      	mov	rax, r8
      73:      	and	rax, -0x4
      77:      	xor	r9d, r9d
      7a:      	vxorps	xmm0, xmm0, xmm0
      7e:      	mov	r10, rcx
      81:      	nop	word ptr cs:[rax + rax]
      90:      	vmovups	ymm1, ymmword ptr [r10]
      95:      	vmovups	ymm2, ymmword ptr [r10 + 0x20]
      9b:      	vunpcklpd	ymm3, ymm1, ymm2 # ymm3 = ymm1[0],ymm2[0],ymm1[2],ymm2[2]
      9f:      	vpermpd	ymm3, ymm3, 0xd8        # ymm3 = ymm3[0,2,1,3]
      a5:      	vunpckhpd	ymm1, ymm1, ymm2 # ymm1 = ymm1[1],ymm2[1],ymm1[3],ymm2[3]
      a9:      	vpermpd	ymm1, ymm1, 0xd8        # ymm1 = ymm1[0,2,1,3]
      af:      	vextractf128	xmm2, ymm1, 0x1
      b5:      	vshufps	xmm4, xmm1, xmm2, 0x88  # xmm4 = xmm1[0,2],xmm2[0,2]
      ba:      	vshufps	xmm1, xmm1, xmm2, 0xdd  # xmm1 = xmm1[1,3],xmm2[1,3]
      bf:      	vextractf128	xmm2, ymm3, 0x1
      c5:      	vshufps	xmm5, xmm3, xmm2, 0x88  # xmm5 = xmm3[0,2],xmm2[0,2]
      ca:      	vmulps	xmm4, xmm5, xmm4
      ce:      	vaddps	xmm4, xmm4, xmm0
      d2:      	vshufps	xmm2, xmm3, xmm2, 0xdd  # xmm2 = xmm3[1,3],xmm2[1,3]
      d7:      	vmulps	xmm1, xmm2, xmm1
      db:      	vaddps	xmm1, xmm4, xmm1
      df:      	vmovups	xmmword ptr [rdx + 4*r9], xmm1
      e5:      	add	r9, 0x4
      e9:      	add	r10, 0x40
      ed:      	cmp	rax, r9
      f0:      	jne	0x90 <mag_dot_vec2f_independent+0x90>
      f2:      	cmp	r8, rax
      f5:      	je	0x6c <mag_dot_vec2f_independent+0x6c>
      fb:      	jmp	0x2d <mag_dot_vec2f_independent+0x2d>
0000000000000000 <mag_exp_vec2d2_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x68
       9:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
       f:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      15:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      1b:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      21:      	test	r8, r8
      24:      	je	0xa7 <mag_exp_vec2d2_independent+0xa7>
      2a:      	mov	rsi, r8
      2d:      	mov	rdi, rdx
      30:      	mov	rbx, rcx
      33:      	mov	r14d, 0x18
      39:      	nop	dword ptr [rax]
      40:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x18]
      47:      	vmovsd	xmm6, qword ptr [rbx + r14 - 0x10]
      4e:      	call	0x53 <mag_exp_vec2d2_independent+0x53>
		000000000000004f:  IMAGE_REL_AMD64_REL32	exp
      53:      	vmovaps	xmm7, xmm0
      57:      	vmovaps	xmm0, xmm6
      5b:      	call	0x60 <mag_exp_vec2d2_independent+0x60>
		000000000000005c:  IMAGE_REL_AMD64_REL32	exp
      60:      	vmovaps	xmm6, xmm0
      64:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x8]
      6b:      	vmovsd	xmm8, qword ptr [rbx + r14]
      71:      	call	0x76 <mag_exp_vec2d2_independent+0x76>
		0000000000000072:  IMAGE_REL_AMD64_REL32	exp
      76:      	vmovaps	xmm9, xmm0
      7a:      	vmovaps	xmm0, xmm8
      7e:      	call	0x83 <mag_exp_vec2d2_independent+0x83>
		000000000000007f:  IMAGE_REL_AMD64_REL32	exp
      83:      	vmovsd	qword ptr [rdi + r14 - 0x18], xmm7
      8a:      	vmovsd	qword ptr [rdi + r14 - 0x10], xmm6
      91:      	vmovsd	qword ptr [rdi + r14 - 0x8], xmm9
      98:      	vmovsd	qword ptr [rdi + r14], xmm0
      9e:      	add	r14, 0x20
      a2:      	dec	rsi
      a5:      	jne	0x40 <mag_exp_vec2d2_independent+0x40>
      a7:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      ad:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      b3:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
      b9:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
      bf:      	add	rsp, 0x68
      c3:      	pop	rbx
      c4:      	pop	rdi
      c5:      	pop	rsi
      c6:      	pop	r14
      c8:      	ret
0000000000000000 <mag_exp_vec2d4_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0xa8
       c:      	vmovaps	xmmword ptr [rsp + 0x90], xmm13
      15:      	vmovaps	xmmword ptr [rsp + 0x80], xmm12
      1e:      	vmovaps	xmmword ptr [rsp + 0x70], xmm11
      24:      	vmovaps	xmmword ptr [rsp + 0x60], xmm10
      2a:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      30:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      36:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      3c:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      42:      	test	r8, r8
      45:      	je	0x12f <mag_exp_vec2d4_independent+0x12f>
      4b:      	mov	rsi, r8
      4e:      	mov	rdi, rdx
      51:      	mov	rbx, rcx
      54:      	mov	r14d, 0x38
      5a:      	nop	word ptr [rax + rax]
      60:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x38]
      67:      	vmovsd	xmm7, qword ptr [rbx + r14 - 0x30]
      6e:      	call	0x73 <mag_exp_vec2d4_independent+0x73>
		000000000000006f:  IMAGE_REL_AMD64_REL32	exp
      73:      	vmovaps	xmm6, xmm0
      77:      	vmovaps	xmm0, xmm7
      7b:      	call	0x80 <mag_exp_vec2d4_independent+0x80>
		000000000000007c:  IMAGE_REL_AMD64_REL32	exp
      80:      	vmovaps	xmm7, xmm0
      84:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x28]
      8b:      	vmovsd	xmm8, qword ptr [rbx + r14 - 0x20]
      92:      	call	0x97 <mag_exp_vec2d4_independent+0x97>
		0000000000000093:  IMAGE_REL_AMD64_REL32	exp
      97:      	vmovaps	xmm9, xmm0
      9b:      	vmovaps	xmm0, xmm8
      9f:      	call	0xa4 <mag_exp_vec2d4_independent+0xa4>
		00000000000000a0:  IMAGE_REL_AMD64_REL32	exp
      a4:      	vmovaps	xmm8, xmm0
      a8:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x18]
      af:      	vmovsd	xmm10, qword ptr [rbx + r14 - 0x10]
      b6:      	call	0xbb <mag_exp_vec2d4_independent+0xbb>
		00000000000000b7:  IMAGE_REL_AMD64_REL32	exp
      bb:      	vmovaps	xmm11, xmm0
      bf:      	vmovaps	xmm0, xmm10
      c3:      	call	0xc8 <mag_exp_vec2d4_independent+0xc8>
		00000000000000c4:  IMAGE_REL_AMD64_REL32	exp
      c8:      	vmovaps	xmm10, xmm0
      cc:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x8]
      d3:      	vmovsd	xmm12, qword ptr [rbx + r14]
      d9:      	call	0xde <mag_exp_vec2d4_independent+0xde>
		00000000000000da:  IMAGE_REL_AMD64_REL32	exp
      de:      	vmovaps	xmm13, xmm0
      e2:      	vmovaps	xmm0, xmm12
      e6:      	call	0xeb <mag_exp_vec2d4_independent+0xeb>
		00000000000000e7:  IMAGE_REL_AMD64_REL32	exp
      eb:      	vmovsd	qword ptr [rdi + r14 - 0x38], xmm6
      f2:      	vmovsd	qword ptr [rdi + r14 - 0x30], xmm7
      f9:      	vmovsd	qword ptr [rdi + r14 - 0x28], xmm9
     100:      	vmovsd	qword ptr [rdi + r14 - 0x20], xmm8
     107:      	vmovsd	qword ptr [rdi + r14 - 0x18], xmm11
     10e:      	vmovsd	qword ptr [rdi + r14 - 0x10], xmm10
     115:      	vmovsd	qword ptr [rdi + r14 - 0x8], xmm13
     11c:      	vmovsd	qword ptr [rdi + r14], xmm0
     122:      	add	r14, 0x40
     126:      	dec	rsi
     129:      	jne	0x60 <mag_exp_vec2d4_independent+0x60>
     12f:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     135:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     13b:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     141:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     147:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     14d:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     153:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     15c:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     165:      	add	rsp, 0xa8
     16c:      	pop	rbx
     16d:      	pop	rdi
     16e:      	pop	rsi
     16f:      	pop	r14
     171:      	ret
0000000000000000 <mag_exp_vec2d8_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0xf8
       c:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm15
      15:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm14
      1e:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm13
      27:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm12
      30:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm11
      39:      	vmovaps	xmmword ptr [rsp + 0x90], xmm10
      42:      	vmovaps	xmmword ptr [rsp + 0x80], xmm9
      4b:      	vmovaps	xmmword ptr [rsp + 0x70], xmm8
      51:      	vmovaps	xmmword ptr [rsp + 0x60], xmm7
      57:      	vmovaps	xmmword ptr [rsp + 0x50], xmm6
      5d:      	test	r8, r8
      60:      	je	0x247 <mag_exp_vec2d8_independent+0x247>
      66:      	mov	rsi, r8
      69:      	mov	rdi, rdx
      6c:      	mov	rbx, rcx
      6f:      	mov	r14d, 0x78
      75:      	nop	word ptr cs:[rax + rax]
      80:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x78]
      87:      	vmovsd	xmm6, qword ptr [rbx + r14 - 0x70]
      8e:      	call	0x93 <mag_exp_vec2d8_independent+0x93>
		000000000000008f:  IMAGE_REL_AMD64_REL32	exp
      93:      	vmovsd	qword ptr [rsp + 0x48], xmm0
      99:      	vmovaps	xmm0, xmm6
      9d:      	call	0xa2 <mag_exp_vec2d8_independent+0xa2>
		000000000000009e:  IMAGE_REL_AMD64_REL32	exp
      a2:      	vmovsd	qword ptr [rsp + 0x40], xmm0
      a8:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x68]
      af:      	vmovsd	xmm6, qword ptr [rbx + r14 - 0x60]
      b6:      	call	0xbb <mag_exp_vec2d8_independent+0xbb>
		00000000000000b7:  IMAGE_REL_AMD64_REL32	exp
      bb:      	vmovsd	qword ptr [rsp + 0x38], xmm0
      c1:      	vmovaps	xmm0, xmm6
      c5:      	call	0xca <mag_exp_vec2d8_independent+0xca>
		00000000000000c6:  IMAGE_REL_AMD64_REL32	exp
      ca:      	vmovsd	qword ptr [rsp + 0x30], xmm0
      d0:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x58]
      d7:      	vmovsd	xmm6, qword ptr [rbx + r14 - 0x50]
      de:      	call	0xe3 <mag_exp_vec2d8_independent+0xe3>
		00000000000000df:  IMAGE_REL_AMD64_REL32	exp
      e3:      	vmovsd	qword ptr [rsp + 0x28], xmm0
      e9:      	vmovaps	xmm0, xmm6
      ed:      	call	0xf2 <mag_exp_vec2d8_independent+0xf2>
		00000000000000ee:  IMAGE_REL_AMD64_REL32	exp
      f2:      	vmovsd	qword ptr [rsp + 0x20], xmm0
      f8:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x48]
      ff:      	vmovsd	xmm6, qword ptr [rbx + r14 - 0x40]
     106:      	call	0x10b <mag_exp_vec2d8_independent+0x10b>
		0000000000000107:  IMAGE_REL_AMD64_REL32	exp
     10b:      	vmovaps	xmm12, xmm0
     10f:      	vmovaps	xmm0, xmm6
     113:      	call	0x118 <mag_exp_vec2d8_independent+0x118>
		0000000000000114:  IMAGE_REL_AMD64_REL32	exp
     118:      	vmovaps	xmm13, xmm0
     11c:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x38]
     123:      	vmovsd	xmm6, qword ptr [rbx + r14 - 0x30]
     12a:      	call	0x12f <mag_exp_vec2d8_independent+0x12f>
		000000000000012b:  IMAGE_REL_AMD64_REL32	exp
     12f:      	vmovaps	xmm14, xmm0
     133:      	vmovaps	xmm0, xmm6
     137:      	call	0x13c <mag_exp_vec2d8_independent+0x13c>
		0000000000000138:  IMAGE_REL_AMD64_REL32	exp
     13c:      	vmovaps	xmm15, xmm0
     140:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x28]
     147:      	vmovsd	xmm7, qword ptr [rbx + r14 - 0x20]
     14e:      	call	0x153 <mag_exp_vec2d8_independent+0x153>
		000000000000014f:  IMAGE_REL_AMD64_REL32	exp
     153:      	vmovaps	xmm6, xmm0
     157:      	vmovaps	xmm0, xmm7
     15b:      	call	0x160 <mag_exp_vec2d8_independent+0x160>
		000000000000015c:  IMAGE_REL_AMD64_REL32	exp
     160:      	vmovaps	xmm7, xmm0
     164:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x18]
     16b:      	vmovsd	xmm8, qword ptr [rbx + r14 - 0x10]
     172:      	call	0x177 <mag_exp_vec2d8_independent+0x177>
		0000000000000173:  IMAGE_REL_AMD64_REL32	exp
     177:      	vmovaps	xmm9, xmm0
     17b:      	vmovaps	xmm0, xmm8
     17f:      	call	0x184 <mag_exp_vec2d8_independent+0x184>
		0000000000000180:  IMAGE_REL_AMD64_REL32	exp
     184:      	vmovaps	xmm8, xmm0
     188:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x8]
     18f:      	vmovsd	xmm10, qword ptr [rbx + r14]
     195:      	call	0x19a <mag_exp_vec2d8_independent+0x19a>
		0000000000000196:  IMAGE_REL_AMD64_REL32	exp
     19a:      	vmovaps	xmm11, xmm0
     19e:      	vmovaps	xmm0, xmm10
     1a2:      	call	0x1a7 <mag_exp_vec2d8_independent+0x1a7>
		00000000000001a3:  IMAGE_REL_AMD64_REL32	exp
     1a7:      	vmovsd	xmm1, qword ptr [rsp + 0x48]
     1ad:      	vmovsd	qword ptr [rdi + r14 - 0x78], xmm1
     1b4:      	vmovsd	xmm1, qword ptr [rsp + 0x40]
     1ba:      	vmovsd	qword ptr [rdi + r14 - 0x70], xmm1
     1c1:      	vmovsd	xmm1, qword ptr [rsp + 0x38]
     1c7:      	vmovsd	qword ptr [rdi + r14 - 0x68], xmm1
     1ce:      	vmovsd	xmm1, qword ptr [rsp + 0x30]
     1d4:      	vmovsd	qword ptr [rdi + r14 - 0x60], xmm1
     1db:      	vmovsd	xmm1, qword ptr [rsp + 0x28]
     1e1:      	vmovsd	qword ptr [rdi + r14 - 0x58], xmm1
     1e8:      	vmovsd	xmm1, qword ptr [rsp + 0x20]
     1ee:      	vmovsd	qword ptr [rdi + r14 - 0x50], xmm1
     1f5:      	vmovsd	qword ptr [rdi + r14 - 0x48], xmm12
     1fc:      	vmovsd	qword ptr [rdi + r14 - 0x40], xmm13
     203:      	vmovsd	qword ptr [rdi + r14 - 0x38], xmm14
     20a:      	vmovsd	qword ptr [rdi + r14 - 0x30], xmm15
     211:      	vmovsd	qword ptr [rdi + r14 - 0x28], xmm6
     218:      	vmovsd	qword ptr [rdi + r14 - 0x20], xmm7
     21f:      	vmovsd	qword ptr [rdi + r14 - 0x18], xmm9
     226:      	vmovsd	qword ptr [rdi + r14 - 0x10], xmm8
     22d:      	vmovsd	qword ptr [rdi + r14 - 0x8], xmm11
     234:      	vmovsd	qword ptr [rdi + r14], xmm0
     23a:      	sub	r14, -0x80
     23e:      	dec	rsi
     241:      	jne	0x80 <mag_exp_vec2d8_independent+0x80>
     247:      	vmovaps	xmm6, xmmword ptr [rsp + 0x50]
     24d:      	vmovaps	xmm7, xmmword ptr [rsp + 0x60]
     253:      	vmovaps	xmm8, xmmword ptr [rsp + 0x70]
     259:      	vmovaps	xmm9, xmmword ptr [rsp + 0x80]
     262:      	vmovaps	xmm10, xmmword ptr [rsp + 0x90]
     26b:      	vmovaps	xmm11, xmmword ptr [rsp + 0xa0]
     274:      	vmovaps	xmm12, xmmword ptr [rsp + 0xb0]
     27d:      	vmovaps	xmm13, xmmword ptr [rsp + 0xc0]
     286:      	vmovaps	xmm14, xmmword ptr [rsp + 0xd0]
     28f:      	vmovaps	xmm15, xmmword ptr [rsp + 0xe0]
     298:      	add	rsp, 0xf8
     29f:      	pop	rbx
     2a0:      	pop	rdi
     2a1:      	pop	rsi
     2a2:      	pop	r14
     2a4:      	ret
0000000000000000 <mag_exp_vec2d_dependent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0x50
       7:      	vmovapd	xmmword ptr [rsp + 0x40], xmm8
       d:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      13:      	vmovapd	xmmword ptr [rsp + 0x20], xmm6
      19:      	mov	rsi, rdx
      1c:      	test	r8, r8
      1f:      	je	0x6a <mag_exp_vec2d_dependent+0x6a>
      21:      	mov	rdi, r8
      24:      	mov	rbx, rcx
      27:      	add	rbx, 0x8
      2b:      	vmovsd	xmm6, qword ptr [rip]   # 0x33 <mag_exp_vec2d_dependent+0x33>
		000000000000002f:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      33:      	vmovsd	xmm8, qword ptr [rip]   # 0x3b <mag_exp_vec2d_dependent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      3b:      	nop	dword ptr [rax + rax]
      40:      	vmovsd	xmm7, qword ptr [rbx]
      44:      	vmulsd	xmm0, xmm8, xmm6
      48:      	vaddsd	xmm0, xmm0, qword ptr [rbx - 0x8]
      4d:      	call	0x52 <mag_exp_vec2d_dependent+0x52>
		000000000000004e:  IMAGE_REL_AMD64_REL32	exp
      52:      	vmovapd	xmm6, xmm0
      56:      	vmovaps	xmm0, xmm7
      5a:      	call	0x5f <mag_exp_vec2d_dependent+0x5f>
		000000000000005b:  IMAGE_REL_AMD64_REL32	exp
      5f:      	add	rbx, 0x10
      63:      	dec	rdi
      66:      	jne	0x40 <mag_exp_vec2d_dependent+0x40>
      68:      	jmp	0x72 <mag_exp_vec2d_dependent+0x72>
      6a:      	vxorpd	xmm6, xmm6, xmm6
      6e:      	vxorps	xmm0, xmm0, xmm0
      72:      	vmovsd	qword ptr [rsi], xmm6
      76:      	vmovsd	qword ptr [rsi + 0x8], xmm0
      7b:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      81:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      87:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
      8d:      	add	rsp, 0x50
      91:      	pop	rbx
      92:      	pop	rdi
      93:      	pop	rsi
      94:      	ret
0000000000000000 <mag_exp_vec2d_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x48
       9:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
       f:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      15:      	test	r8, r8
      18:      	je	0x65 <mag_exp_vec2d_independent+0x65>
      1a:      	mov	rsi, r8
      1d:      	mov	rdi, rdx
      20:      	mov	rbx, rcx
      23:      	mov	r14d, 0x8
      29:      	nop	dword ptr [rax]
      30:      	vmovsd	xmm0, qword ptr [rbx + r14 - 0x8]
      37:      	vmovsd	xmm6, qword ptr [rbx + r14]
      3d:      	call	0x42 <mag_exp_vec2d_independent+0x42>
		000000000000003e:  IMAGE_REL_AMD64_REL32	exp
      42:      	vmovaps	xmm7, xmm0
      46:      	vmovaps	xmm0, xmm6
      4a:      	call	0x4f <mag_exp_vec2d_independent+0x4f>
		000000000000004b:  IMAGE_REL_AMD64_REL32	exp
      4f:      	vmovsd	qword ptr [rdi + r14 - 0x8], xmm7
      56:      	vmovsd	qword ptr [rdi + r14], xmm0
      5c:      	add	r14, 0x10
      60:      	dec	rsi
      63:      	jne	0x30 <mag_exp_vec2d_independent+0x30>
      65:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      6b:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      71:      	add	rsp, 0x48
      75:      	pop	rbx
      76:      	pop	rdi
      77:      	pop	rsi
      78:      	pop	r14
      7a:      	ret
0000000000000000 <mag_exp_vec2f4_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xa0
       e:      	vmovaps	xmmword ptr [rsp + 0x90], xmm13
      17:      	vmovaps	xmmword ptr [rsp + 0x80], xmm12
      20:      	vmovaps	xmmword ptr [rsp + 0x70], xmm11
      26:      	vmovaps	xmmword ptr [rsp + 0x60], xmm10
      2c:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      32:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      38:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      3e:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      44:      	test	r8, r8
      47:      	je	0x12f <mag_exp_vec2f4_independent+0x12f>
      4d:      	mov	rsi, r8
      50:      	mov	rdi, rdx
      53:      	mov	rbx, rcx
      56:      	mov	r14d, 0x18
      5c:      	mov	r15, qword ptr [rip]    # 0x63 <mag_exp_vec2f4_independent+0x63>
		000000000000005f:  IMAGE_REL_AMD64_REL32	__imp_expf
      63:      	nop	word ptr cs:[rax + rax]
      70:      	vmovss	xmm0, dword ptr [rbx + r14 - 0x18]
      77:      	vmovss	xmm7, dword ptr [rbx + r14 - 0x14]
      7e:      	call	r15
      81:      	vmovaps	xmm6, xmm0
      85:      	vmovaps	xmm0, xmm7
      89:      	call	r15
      8c:      	vmovaps	xmm7, xmm0
      90:      	vmovss	xmm0, dword ptr [rbx + r14 - 0x10]
      97:      	vmovss	xmm8, dword ptr [rbx + r14 - 0xc]
      9e:      	call	r15
      a1:      	vmovaps	xmm9, xmm0
      a5:      	vmovaps	xmm0, xmm8
      a9:      	call	r15
      ac:      	vmovaps	xmm8, xmm0
      b0:      	vmovss	xmm0, dword ptr [rbx + r14 - 0x8]
      b7:      	vmovss	xmm10, dword ptr [rbx + r14 - 0x4]
      be:      	call	r15
      c1:      	vmovaps	xmm11, xmm0
      c5:      	vmovaps	xmm0, xmm10
      c9:      	call	r15
      cc:      	vmovaps	xmm10, xmm0
      d0:      	vmovss	xmm0, dword ptr [rbx + r14]
      d6:      	vmovss	xmm12, dword ptr [rbx + r14 + 0x4]
      dd:      	call	r15
      e0:      	vmovaps	xmm13, xmm0
      e4:      	vmovaps	xmm0, xmm12
      e8:      	call	r15
      eb:      	vmovss	dword ptr [rdi + r14 - 0x18], xmm6
      f2:      	vmovss	dword ptr [rdi + r14 - 0x14], xmm7
      f9:      	vmovss	dword ptr [rdi + r14 - 0x10], xmm9
     100:      	vmovss	dword ptr [rdi + r14 - 0xc], xmm8
     107:      	vmovss	dword ptr [rdi + r14 - 0x8], xmm11
     10e:      	vmovss	dword ptr [rdi + r14 - 0x4], xmm10
     115:      	vmovss	dword ptr [rdi + r14], xmm13
     11b:      	vmovss	dword ptr [rdi + r14 + 0x4], xmm0
     122:      	add	r14, 0x20
     126:      	dec	rsi
     129:      	jne	0x70 <mag_exp_vec2f4_independent+0x70>
     12f:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     135:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     13b:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     141:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     147:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     14d:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     153:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     15c:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     165:      	add	rsp, 0xa0
     16c:      	pop	rbx
     16d:      	pop	rdi
     16e:      	pop	rsi
     16f:      	pop	r14
     171:      	pop	r15
     173:      	ret
0000000000000000 <mag_exp_vec2f8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xe0
       e:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm15
      17:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm14
      20:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm13
      29:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm12
      32:      	vmovaps	xmmword ptr [rsp + 0x90], xmm11
      3b:      	vmovaps	xmmword ptr [rsp + 0x80], xmm10
      44:      	vmovaps	xmmword ptr [rsp + 0x70], xmm9
      4a:      	vmovaps	xmmword ptr [rsp + 0x60], xmm8
      50:      	vmovaps	xmmword ptr [rsp + 0x50], xmm7
      56:      	vmovaps	xmmword ptr [rsp + 0x40], xmm6
      5c:      	test	r8, r8
      5f:      	je	0x227 <mag_exp_vec2f8_independent+0x227>
      65:      	mov	rsi, r8
      68:      	mov	rdi, rdx
      6b:      	mov	rbx, rcx
      6e:      	mov	r14d, 0x38
      74:      	mov	r15, qword ptr [rip]    # 0x7b <mag_exp_vec2f8_independent+0x7b>
		0000000000000077:  IMAGE_REL_AMD64_REL32	__imp_expf
      7b:      	nop	dword ptr [rax + rax]
      80:      	vmovss	xmm0, dword ptr [rbx + r14 - 0x38]
      87:      	vmovss	xmm6, dword ptr [rbx + r14 - 0x34]
      8e:      	call	r15
      91:      	vmovss	dword ptr [rsp + 0x3c], xmm0
      97:      	vmovaps	xmm0, xmm6
      9b:      	call	r15
      9e:      	vmovss	dword ptr [rsp + 0x38], xmm0
      a4:      	vmovss	xmm0, dword ptr [rbx + r14 - 0x30]
      ab:      	vmovss	xmm6, dword ptr [rbx + r14 - 0x2c]
      b2:      	call	r15
      b5:      	vmovss	dword ptr [rsp + 0x34], xmm0
      bb:      	vmovaps	xmm0, xmm6
      bf:      	call	r15
      c2:      	vmovss	dword ptr [rsp + 0x30], xmm0
      c8:      	vmovss	xmm0, dword ptr [rbx + r14 - 0x28]
      cf:      	vmovss	xmm6, dword ptr [rbx + r14 - 0x24]
      d6:      	call	r15
      d9:      	vmovss	dword ptr [rsp + 0x2c], xmm0
      df:      	vmovaps	xmm0, xmm6
      e3:      	call	r15
      e6:      	vmovss	dword ptr [rsp + 0x28], xmm0
      ec:      	vmovss	xmm0, dword ptr [rbx + r14 - 0x20]
      f3:      	vmovss	xmm6, dword ptr [rbx + r14 - 0x1c]
      fa:      	call	r15
      fd:      	vmovaps	xmm12, xmm0
     101:      	vmovaps	xmm0, xmm6
     105:      	call	r15
     108:      	vmovaps	xmm13, xmm0
     10c:      	vmovss	xmm0, dword ptr [rbx + r14 - 0x18]
     113:      	vmovss	xmm6, dword ptr [rbx + r14 - 0x14]
     11a:      	call	r15
     11d:      	vmovaps	xmm14, xmm0
     121:      	vmovaps	xmm0, xmm6
     125:      	call	r15
     128:      	vmovaps	xmm15, xmm0
     12c:      	vmovss	xmm0, dword ptr [rbx + r14 - 0x10]
     133:      	vmovss	xmm7, dword ptr [rbx + r14 - 0xc]
     13a:      	call	r15
     13d:      	vmovaps	xmm6, xmm0
     141:      	vmovaps	xmm0, xmm7
     145:      	call	r15
     148:      	vmovaps	xmm7, xmm0
     14c:      	vmovss	xmm0, dword ptr [rbx + r14 - 0x8]
     153:      	vmovss	xmm8, dword ptr [rbx + r14 - 0x4]
     15a:      	call	r15
     15d:      	vmovaps	xmm9, xmm0
     161:      	vmovaps	xmm0, xmm8
     165:      	call	r15
     168:      	vmovaps	xmm8, xmm0
     16c:      	vmovss	xmm0, dword ptr [rbx + r14]
     172:      	vmovss	xmm10, dword ptr [rbx + r14 + 0x4]
     179:      	call	r15
     17c:      	vmovaps	xmm11, xmm0
     180:      	vmovaps	xmm0, xmm10
     184:      	call	r15
     187:      	vmovss	xmm1, dword ptr [rsp + 0x3c]
     18d:      	vmovss	dword ptr [rdi + r14 - 0x38], xmm1
     194:      	vmovss	xmm1, dword ptr [rsp + 0x38]
     19a:      	vmovss	dword ptr [rdi + r14 - 0x34], xmm1
     1a1:      	vmovss	xmm1, dword ptr [rsp + 0x34]
     1a7:      	vmovss	dword ptr [rdi + r14 - 0x30], xmm1
     1ae:      	vmovss	xmm1, dword ptr [rsp + 0x30]
     1b4:      	vmovss	dword ptr [rdi + r14 - 0x2c], xmm1
     1bb:      	vmovss	xmm1, dword ptr [rsp + 0x2c]
     1c1:      	vmovss	dword ptr [rdi + r14 - 0x28], xmm1
     1c8:      	vmovss	xmm1, dword ptr [rsp + 0x28]
     1ce:      	vmovss	dword ptr [rdi + r14 - 0x24], xmm1
     1d5:      	vmovss	dword ptr [rdi + r14 - 0x20], xmm12
     1dc:      	vmovss	dword ptr [rdi + r14 - 0x1c], xmm13
     1e3:      	vmovss	dword ptr [rdi + r14 - 0x18], xmm14
     1ea:      	vmovss	dword ptr [rdi + r14 - 0x14], xmm15
     1f1:      	vmovss	dword ptr [rdi + r14 - 0x10], xmm6
     1f8:      	vmovss	dword ptr [rdi + r14 - 0xc], xmm7
     1ff:      	vmovss	dword ptr [rdi + r14 - 0x8], xmm9
     206:      	vmovss	dword ptr [rdi + r14 - 0x4], xmm8
     20d:      	vmovss	dword ptr [rdi + r14], xmm11
     213:      	vmovss	dword ptr [rdi + r14 + 0x4], xmm0
     21a:      	add	r14, 0x40
     21e:      	dec	rsi
     221:      	jne	0x80 <mag_exp_vec2f8_independent+0x80>
     227:      	vmovaps	xmm6, xmmword ptr [rsp + 0x40]
     22d:      	vmovaps	xmm7, xmmword ptr [rsp + 0x50]
     233:      	vmovaps	xmm8, xmmword ptr [rsp + 0x60]
     239:      	vmovaps	xmm9, xmmword ptr [rsp + 0x70]
     23f:      	vmovaps	xmm10, xmmword ptr [rsp + 0x80]
     248:      	vmovaps	xmm11, xmmword ptr [rsp + 0x90]
     251:      	vmovaps	xmm12, xmmword ptr [rsp + 0xa0]
     25a:      	vmovaps	xmm13, xmmword ptr [rsp + 0xb0]
     263:      	vmovaps	xmm14, xmmword ptr [rsp + 0xc0]
     26c:      	vmovaps	xmm15, xmmword ptr [rsp + 0xd0]
     275:      	add	rsp, 0xe0
     27c:      	pop	rbx
     27d:      	pop	rdi
     27e:      	pop	rsi
     27f:      	pop	r14
     281:      	pop	r15
     283:      	ret
0000000000000000 <mag_exp_vec2f_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x50
       b:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      11:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      17:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      1d:      	mov	rsi, rdx
      20:      	test	r8, r8
      23:      	je	0x7f <mag_exp_vec2f_dependent+0x7f>
      25:      	mov	rdi, r8
      28:      	mov	rbx, rcx
      2b:      	vmovss	xmm6, dword ptr [rip]   # 0x33 <mag_exp_vec2f_dependent+0x33>
		000000000000002f:  IMAGE_REL_AMD64_REL32	__real@3e800000
      33:      	xor	r14d, r14d
      36:      	vmovss	xmm8, dword ptr [rip]   # 0x3e <mag_exp_vec2f_dependent+0x3e>
		000000000000003a:  IMAGE_REL_AMD64_REL32	__real@3c800000
      3e:      	mov	r15, qword ptr [rip]    # 0x45 <mag_exp_vec2f_dependent+0x45>
		0000000000000041:  IMAGE_REL_AMD64_REL32	__imp_expf
      45:      	nop	word ptr cs:[rax + rax]
      50:      	vmovss	xmm7, dword ptr [rbx + 8*r14 + 0x4]
      57:      	vmulss	xmm0, xmm8, xmm6
      5b:      	vaddss	xmm0, xmm0, dword ptr [rbx + 8*r14]
      61:      	call	r15
      64:      	vmovaps	xmm6, xmm0
      68:      	vmovaps	xmm0, xmm7
      6c:      	call	r15
      6f:      	inc	r14
      72:      	cmp	rdi, r14
      75:      	jne	0x50 <mag_exp_vec2f_dependent+0x50>
      77:      	vinsertps	xmm0, xmm6, xmm0, 0x10 # xmm0 = xmm6[0],xmm0[0],xmm6[2,3]
      7d:      	jmp	0x83 <mag_exp_vec2f_dependent+0x83>
      7f:      	vxorps	xmm0, xmm0, xmm0
      83:      	vmovlps	qword ptr [rsi], xmm0
      87:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      8d:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      93:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
      99:      	add	rsp, 0x50
      9d:      	pop	rbx
      9e:      	pop	rdi
      9f:      	pop	rsi
      a0:      	pop	r14
      a2:      	pop	r15
      a4:      	ret
0000000000000000 <mag_exp_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x40
       b:      	vmovdqa	xmmword ptr [rsp + 0x30], xmm7
      11:      	vmovdqa	xmmword ptr [rsp + 0x20], xmm6
      17:      	test	r8, r8
      1a:      	je	0x66 <mag_exp_vec2f_independent+0x66>
      1c:      	mov	rsi, r8
      1f:      	mov	rdi, rdx
      22:      	mov	rbx, rcx
      25:      	xor	r14d, r14d
      28:      	mov	r15, qword ptr [rip]    # 0x2f <mag_exp_vec2f_independent+0x2f>
		000000000000002b:  IMAGE_REL_AMD64_REL32	__imp_expf
      2f:      	nop
      30:      	vmovd	xmm0, dword ptr [rbx + 8*r14]
      36:      	vmovd	xmm6, dword ptr [rbx + 8*r14 + 0x4]
      3d:      	call	r15
      40:      	vmovdqa	xmm7, xmm0
      44:      	vmovdqa	xmm0, xmm6
      48:      	call	r15
      4b:      	vmovd	eax, xmm7
      4f:      	vmovd	ecx, xmm0
      53:      	shl	rcx, 0x20
      57:      	or	rax, rcx
      5a:      	mov	qword ptr [rdi + 8*r14], rax
      5e:      	inc	r14
      61:      	cmp	rsi, r14
      64:      	jne	0x30 <mag_exp_vec2f_independent+0x30>
      66:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      6c:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      72:      	add	rsp, 0x40
      76:      	pop	rbx
      77:      	pop	rdi
      78:      	pop	rsi
      79:      	pop	r14
      7b:      	pop	r15
      7d:      	ret
0000000000000000 <mag_floor_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0xfd <mag_floor_vec2d2_independent+0xfd>
       9:      	cmp	r8, 0x4
       d:      	jb	0x2f <mag_floor_vec2d2_independent+0x2f>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x5
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0x96 <mag_floor_vec2d2_independent+0x96>
      2f:      	xor	eax, eax
      31:      	mov	r9, rax
      34:      	or	r9, 0x1
      38:      	test	r8b, 0x1
      3c:      	je	0x51 <mag_floor_vec2d2_independent+0x51>
      3e:      	shl	rax, 0x5
      42:      	vroundpd	ymm0, ymmword ptr [rcx + rax], 0x9
      49:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      4e:      	mov	rax, r9
      51:      	cmp	r8, r9
      54:      	je	0xfd <mag_floor_vec2d2_independent+0xfd>
      5a:      	sub	r8, rax
      5d:      	shl	rax, 0x5
      61:      	add	rax, 0x20
      65:      	nop	word ptr cs:[rax + rax]
      70:      	vroundpd	ymm0, ymmword ptr [rcx + rax - 0x20], 0x9
      78:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm0
      7e:      	vroundpd	ymm0, ymmword ptr [rcx + rax], 0x9
      85:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      8a:      	add	rax, 0x40
      8e:      	add	r8, -0x2
      92:      	jne	0x70 <mag_floor_vec2d2_independent+0x70>
      94:      	jmp	0xfd <mag_floor_vec2d2_independent+0xfd>
      96:      	mov	rax, r8
      99:      	and	rax, -0x4
      9d:      	xor	r9d, r9d
      a0:      	mov	r10, rax
      a3:      	nop	word ptr cs:[rax + rax]
      b0:      	vroundpd	ymm0, ymmword ptr [rcx + r9 + 0x20], 0x9
      b8:      	vroundpd	ymm1, ymmword ptr [rcx + r9], 0x9
      bf:      	vroundpd	ymm2, ymmword ptr [rcx + r9 + 0x60], 0x9
      c7:      	vroundpd	ymm3, ymmword ptr [rcx + r9 + 0x40], 0x9
      cf:      	vmovupd	ymmword ptr [rdx + r9 + 0x40], ymm3
      d6:      	vmovupd	ymmword ptr [rdx + r9 + 0x60], ymm2
      dd:      	vmovupd	ymmword ptr [rdx + r9], ymm1
      e3:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm0
      ea:      	sub	r9, -0x80
      ee:      	add	r10, -0x4
      f2:      	jne	0xb0 <mag_floor_vec2d2_independent+0xb0>
      f4:      	cmp	r8, rax
      f7:      	jne	0x31 <mag_floor_vec2d2_independent+0x31>
      fd:      	vzeroupper
     100:      	ret
0000000000000000 <mag_floor_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x9b <mag_floor_vec2d4_independent+0x9b>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <mag_floor_vec2d4_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x77 <mag_floor_vec2d4_independent+0x77>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x60
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	vroundpd	ymm0, ymmword ptr [rcx + r10 - 0x60], 0x9
      38:      	vroundpd	ymm1, ymmword ptr [rcx + r10 - 0x40], 0x9
      40:      	vmovupd	ymmword ptr [rdx + r10 - 0x60], ymm0
      47:      	vmovupd	ymmword ptr [rdx + r10 - 0x40], ymm1
      4e:      	vroundpd	ymm0, ymmword ptr [rcx + r10 - 0x20], 0x9
      56:      	vroundpd	ymm1, ymmword ptr [rcx + r10], 0x9
      5d:      	vmovupd	ymmword ptr [rdx + r10 - 0x20], ymm0
      64:      	vmovupd	ymmword ptr [rdx + r10], ymm1
      6a:      	add	rax, 0x2
      6e:      	sub	r10, -0x80
      72:      	cmp	r9, rax
      75:      	jne	0x30 <mag_floor_vec2d4_independent+0x30>
      77:      	test	r8b, 0x1
      7b:      	je	0x9b <mag_floor_vec2d4_independent+0x9b>
      7d:      	shl	rax, 0x6
      81:      	vroundpd	ymm0, ymmword ptr [rcx + rax], 0x9
      88:      	vroundpd	ymm1, ymmword ptr [rcx + rax + 0x20], 0x9
      90:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      95:      	vmovupd	ymmword ptr [rdx + rax + 0x20], ymm1
      9b:      	vzeroupper
      9e:      	ret
0000000000000000 <mag_floor_vec2d8_independent>:
       0:      	test	r8, r8
       3:      	je	0x4f <mag_floor_vec2d8_independent+0x4f>
       5:      	mov	eax, 0x60
       a:      	nop	word ptr [rax + rax]
      10:      	vroundpd	ymm0, ymmword ptr [rcx + rax - 0x60], 0x9
      18:      	vroundpd	ymm1, ymmword ptr [rcx + rax - 0x40], 0x9
      20:      	vroundpd	ymm2, ymmword ptr [rcx + rax - 0x20], 0x9
      28:      	vroundpd	ymm3, ymmword ptr [rcx + rax], 0x9
      2f:      	vmovupd	ymmword ptr [rdx + rax - 0x60], ymm0
      35:      	vmovupd	ymmword ptr [rdx + rax - 0x40], ymm1
      3b:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm2
      41:      	vmovupd	ymmword ptr [rdx + rax], ymm3
      46:      	sub	rax, -0x80
      4a:      	dec	r8
      4d:      	jne	0x10 <mag_floor_vec2d8_independent+0x10>
      4f:      	vzeroupper
      52:      	ret
0000000000000000 <mag_floor_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x1e <mag_floor_vec2d_dependent+0x1e>
       5:      	mov	eax, r8d
       8:      	and	eax, 0x3
       b:      	cmp	r8, 0x4
       f:      	jae	0x30 <mag_floor_vec2d_dependent+0x30>
      11:      	vmovsd	xmm0, qword ptr [rip]   # 0x19 <mag_floor_vec2d_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      19:      	xor	r9d, r9d
      1c:      	jmp	0x9c <mag_floor_vec2d_dependent+0x9c>
      1e:      	vxorps	xmm0, xmm0, xmm0
      22:      	vxorps	xmm1, xmm1, xmm1
      26:      	vmovsd	qword ptr [rdx], xmm0
      2a:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      2f:      	ret
      30:      	mov	r10, r8
      33:      	and	r10, -0x4
      37:      	lea	r11, [rcx + 0x30]
      3b:      	vmovsd	xmm0, qword ptr [rip]   # 0x43 <mag_floor_vec2d_dependent+0x43>
		000000000000003f:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      43:      	xor	r9d, r9d
      46:      	vmovsd	xmm1, qword ptr [rip]   # 0x4e <mag_floor_vec2d_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      4e:      	nop
      50:      	vmulsd	xmm0, xmm0, xmm1
      54:      	vaddsd	xmm0, xmm0, qword ptr [r11 - 0x30]
      5a:      	vroundsd	xmm0, xmm0, xmm0, 0x9
      60:      	vmulsd	xmm0, xmm0, xmm1
      64:      	vaddsd	xmm0, xmm0, qword ptr [r11 - 0x20]
      6a:      	vroundsd	xmm0, xmm0, xmm0, 0x9
      70:      	vmulsd	xmm0, xmm0, xmm1
      74:      	vaddsd	xmm0, xmm0, qword ptr [r11 - 0x10]
      7a:      	vroundsd	xmm0, xmm0, xmm0, 0x9
      80:      	vmulsd	xmm0, xmm0, xmm1
      84:      	vaddsd	xmm0, xmm0, qword ptr [r11]
      89:      	vroundsd	xmm0, xmm0, xmm0, 0x9
      8f:      	add	r9, 0x4
      93:      	add	r11, 0x40
      97:      	cmp	r10, r9
      9a:      	jne	0x50 <mag_floor_vec2d_dependent+0x50>
      9c:      	shl	r8, 0x4
      a0:      	test	rax, rax
      a3:      	je	0xd9 <mag_floor_vec2d_dependent+0xd9>
      a5:      	shl	r9, 0x4
      a9:      	add	r9, rcx
      ac:      	shl	eax, 0x4
      af:      	xor	r10d, r10d
      b2:      	vmovsd	xmm1, qword ptr [rip]   # 0xba <mag_floor_vec2d_dependent+0xba>
		00000000000000b6:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      ba:      	nop	word ptr [rax + rax]
      c0:      	vmulsd	xmm0, xmm0, xmm1
      c4:      	vaddsd	xmm0, xmm0, qword ptr [r9 + r10]
      ca:      	vroundsd	xmm0, xmm0, xmm0, 0x9
      d0:      	add	r10, 0x10
      d4:      	cmp	rax, r10
      d7:      	jne	0xc0 <mag_floor_vec2d_dependent+0xc0>
      d9:      	vmovsd	xmm1, qword ptr [rcx + r8 - 0x8]
      e0:      	vroundsd	xmm1, xmm1, xmm1, 0x9
      e6:      	vmovsd	qword ptr [rdx], xmm0
      ea:      	vmovsd	qword ptr [rdx + 0x8], xmm1
      ef:      	ret
0000000000000000 <mag_floor_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0xfd <mag_floor_vec2d_independent+0xfd>
       9:      	cmp	r8, 0x8
       d:      	jb	0x2f <mag_floor_vec2d_independent+0x2f>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x4
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0x96 <mag_floor_vec2d_independent+0x96>
      2f:      	xor	eax, eax
      31:      	mov	r9, rax
      34:      	or	r9, 0x1
      38:      	test	r8b, 0x1
      3c:      	je	0x51 <mag_floor_vec2d_independent+0x51>
      3e:      	shl	rax, 0x4
      42:      	vroundpd	xmm0, xmmword ptr [rcx + rax], 0x9
      49:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      4e:      	mov	rax, r9
      51:      	cmp	r8, r9
      54:      	je	0xfd <mag_floor_vec2d_independent+0xfd>
      5a:      	sub	r8, rax
      5d:      	shl	rax, 0x4
      61:      	add	rax, 0x10
      65:      	nop	word ptr cs:[rax + rax]
      70:      	vroundpd	xmm0, xmmword ptr [rcx + rax - 0x10], 0x9
      78:      	vmovupd	xmmword ptr [rdx + rax - 0x10], xmm0
      7e:      	vroundpd	xmm0, xmmword ptr [rcx + rax], 0x9
      85:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      8a:      	add	rax, 0x20
      8e:      	add	r8, -0x2
      92:      	jne	0x70 <mag_floor_vec2d_independent+0x70>
      94:      	jmp	0xfd <mag_floor_vec2d_independent+0xfd>
      96:      	mov	rax, r8
      99:      	and	rax, -0x8
      9d:      	mov	r9d, 0x40
      a3:      	mov	r10, rax
      a6:      	nop	word ptr cs:[rax + rax]
      b0:      	vroundpd	ymm0, ymmword ptr [rcx + r9 - 0x20], 0x9
      b8:      	vroundpd	ymm1, ymmword ptr [rcx + r9 - 0x40], 0x9
      c0:      	vroundpd	ymm2, ymmword ptr [rcx + r9 + 0x20], 0x9
      c8:      	vroundpd	ymm3, ymmword ptr [rcx + r9], 0x9
      cf:      	vmovupd	ymmword ptr [rdx + r9 - 0x40], ymm1
      d6:      	vmovupd	ymmword ptr [rdx + r9 - 0x20], ymm0
      dd:      	vmovupd	ymmword ptr [rdx + r9], ymm3
      e3:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm2
      ea:      	sub	r9, -0x80
      ee:      	add	r10, -0x8
      f2:      	jne	0xb0 <mag_floor_vec2d_independent+0xb0>
      f4:      	cmp	r8, rax
      f7:      	jne	0x31 <mag_floor_vec2d_independent+0x31>
      fd:      	vzeroupper
     100:      	ret
0000000000000000 <mag_floor_vec2f4_independent>:
       0:      	sub	rsp, 0x88
       7:      	vmovaps	xmmword ptr [rsp + 0x70], xmm13
       d:      	vmovaps	xmmword ptr [rsp + 0x60], xmm12
      13:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
      19:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      1f:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      25:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      2b:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      31:      	vmovaps	xmmword ptr [rsp], xmm6
      36:      	test	r8, r8
      39:      	je	0xd3 <mag_floor_vec2f4_independent+0xd3>
      3f:      	cmp	r8, 0x4
      43:      	jb	0x69 <mag_floor_vec2f4_independent+0x69>
      45:      	mov	rax, r8
      48:      	shl	rax, 0x5
      4c:      	lea	r9, [rdx + rax]
      50:      	add	rax, rcx
      53:      	cmp	rdx, rax
      56:      	setb	al
      59:      	cmp	rcx, r9
      5c:      	setb	r9b
      60:      	test	al, r9b
      63:      	je	0x10d <mag_floor_vec2f4_independent+0x10d>
      69:      	xor	eax, eax
      6b:      	sub	r8, rax
      6e:      	shl	rax, 0x5
      72:      	nop	word ptr cs:[rax + rax]
      80:      	vmovdqu	ymm0, ymmword ptr [rcx + rax]
      85:      	vpsrlq	ymm1, ymm0, 0x20
      8a:      	vpmovzxdq	ymm2, xmmword ptr [rcx + rax]
      90:      	vpermq	ymm3, ymm0, 0xd4        # ymm3 = ymm0[0,1,1,3]
      96:      	vpblendd	ymm2, ymm3, ymm2, 0xcc  # ymm2 = ymm3[0,1],ymm2[2,3],ymm3[4,5],ymm2[6,7]
      9c:      	vpermq	ymm0, ymm0, 0xf6        # ymm0 = ymm0[2,1,3,3]
      a2:      	vpermq	ymm1, ymm1, 0xe8        # ymm1 = ymm1[0,2,2,3]
      a8:      	vpblendd	ymm0, ymm0, ymm1, 0xcc  # ymm0 = ymm0[0,1],ymm1[2,3],ymm0[4,5],ymm1[6,7]
      ae:      	vperm2i128	ymm1, ymm2, ymm0, 0x31 # ymm1 = ymm2[2,3],ymm0[2,3]
      b4:      	vinserti128	ymm0, ymm2, xmm0, 0x1
      ba:      	vshufps	ymm0, ymm0, ymm1, 0x88  # ymm0 = ymm0[0,2],ymm1[0,2],ymm0[4,6],ymm1[4,6]
      bf:      	vroundps	ymm0, ymm0, 0x9
      c5:      	vmovups	ymmword ptr [rdx + rax], ymm0
      ca:      	add	rax, 0x20
      ce:      	dec	r8
      d1:      	jne	0x80 <mag_floor_vec2f4_independent+0x80>
      d3:      	vmovaps	xmm6, xmmword ptr [rsp]
      d8:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      de:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      e4:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      ea:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      f0:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
      f6:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
      fc:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     102:      	add	rsp, 0x88
     109:      	vzeroupper
     10c:      	ret
     10d:      	mov	rax, r8
     110:      	and	rax, -0x4
     114:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x11d <mag_floor_vec2f4_independent+0x11d>
		0000000000000119:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     11d:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x126 <mag_floor_vec2f4_independent+0x126>
		0000000000000122:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     126:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x12f <mag_floor_vec2f4_independent+0x12f>
		000000000000012b:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     12f:      	xor	r9d, r9d
     132:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x13b <mag_floor_vec2f4_independent+0x13b>
		0000000000000137:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     13b:      	mov	r10, rax
     13e:      	nop
     140:      	vmovups	ymm4, ymmword ptr [rcx + r9]
     146:      	vmovups	ymm5, ymmword ptr [rcx + r9 + 0x20]
     14d:      	vmovups	ymm6, ymmword ptr [rcx + r9 + 0x40]
     154:      	vmovups	ymm7, ymmword ptr [rcx + r9 + 0x60]
     15b:      	vperm2f128	ymm8, ymm4, ymm6, 0x20 # ymm8 = ymm4[0,1],ymm6[0,1]
     161:      	vperm2f128	ymm9, ymm5, ymm7, 0x20 # ymm9 = ymm5[0,1],ymm7[0,1]
     167:      	vperm2f128	ymm4, ymm4, ymm6, 0x31 # ymm4 = ymm4[2,3],ymm6[2,3]
     16d:      	vperm2f128	ymm5, ymm5, ymm7, 0x31 # ymm5 = ymm5[2,3],ymm7[2,3]
     173:      	vunpcklpd	ymm6, ymm8, ymm9 # ymm6 = ymm8[0],ymm9[0],ymm8[2],ymm9[2]
     178:      	vunpcklpd	ymm7, ymm4, ymm5 # ymm7 = ymm4[0],ymm5[0],ymm4[2],ymm5[2]
     17c:      	vunpckhpd	ymm8, ymm8, ymm9 # ymm8 = ymm8[1],ymm9[1],ymm8[3],ymm9[3]
     181:      	vunpckhpd	ymm9, ymm4, ymm5 # ymm9 = ymm4[1],ymm5[1],ymm4[3],ymm5[3]
     185:      	vextractf128	xmm4, ymm6, 0x1
     18b:      	vshufps	xmm5, xmm6, xmm4, 0xdd  # xmm5 = xmm6[1,3],xmm4[1,3]
     190:      	vshufps	xmm4, xmm6, xmm4, 0x88  # xmm4 = xmm6[0,2],xmm4[0,2]
     195:      	vinsertf128	ymm4, ymm4, xmm5, 0x1
     19b:      	vroundps	ymm4, ymm4, 0x9
     1a1:      	vextractf128	xmm5, ymm8, 0x1
     1a7:      	vshufps	xmm6, xmm8, xmm5, 0xdd  # xmm6 = xmm8[1,3],xmm5[1,3]
     1ac:      	vshufps	xmm5, xmm8, xmm5, 0x88  # xmm5 = xmm8[0,2],xmm5[0,2]
     1b1:      	vinsertf128	ymm5, ymm5, xmm6, 0x1
     1b7:      	vroundps	ymm5, ymm5, 0x9
     1bd:      	vextractf128	xmm6, ymm7, 0x1
     1c3:      	vshufps	xmm8, xmm7, xmm6, 0xdd  # xmm8 = xmm7[1,3],xmm6[1,3]
     1c8:      	vshufps	xmm6, xmm7, xmm6, 0x88  # xmm6 = xmm7[0,2],xmm6[0,2]
     1cd:      	vinsertf128	ymm6, ymm6, xmm8, 0x1
     1d3:      	vroundps	ymm6, ymm6, 0x9
     1d9:      	vextractf128	xmm7, ymm9, 0x1
     1df:      	vshufps	xmm8, xmm9, xmm7, 0xdd  # xmm8 = xmm9[1,3],xmm7[1,3]
     1e4:      	vshufps	xmm7, xmm9, xmm7, 0x88  # xmm7 = xmm9[0,2],xmm7[0,2]
     1e9:      	vinsertf128	ymm7, ymm7, xmm8, 0x1
     1ef:      	vroundps	ymm8, ymm7, 0x9
     1f5:      	vpermps	ymm7, ymm0, ymm8
     1fa:      	vpermps	ymm9, ymm0, ymm6
     1ff:      	vblendps	ymm7, ymm9, ymm7, 0xc0  # ymm7 = ymm9[0,1,2,3,4,5],ymm7[6,7]
     205:      	vextractf128	xmm9, ymm4, 0x1
     20b:      	vunpcklps	xmm10, xmm4, xmm9 # xmm10 = xmm4[0],xmm9[0],xmm4[1],xmm9[1]
     210:      	vpermps	ymm11, ymm0, ymm5
     215:      	vblendps	xmm10, xmm11, xmm10, 0x3 # xmm10 = xmm10[0,1],xmm11[2,3]
     21b:      	vblendps	ymm7, ymm10, ymm7, 0xf0 # ymm7 = ymm10[0,1,2,3],ymm7[4,5,6,7]
     221:      	vpermps	ymm10, ymm1, ymm8
     226:      	vpermps	ymm11, ymm1, ymm6
     22b:      	vblendps	ymm10, ymm11, ymm10, 0xc0 # ymm10 = ymm11[0,1,2,3,4,5],ymm10[6,7]
     231:      	vextractf128	xmm11, ymm5, 0x1
     237:      	vunpcklps	xmm12, xmm5, xmm11 # xmm12 = xmm5[0],xmm11[0],xmm5[1],xmm11[1]
     23c:      	vpermps	ymm13, ymm1, ymm4
     241:      	vblendps	xmm12, xmm12, xmm13, 0x3 # xmm12 = xmm13[0,1],xmm12[2,3]
     247:      	vblendps	ymm10, ymm12, ymm10, 0xf0 # ymm10 = ymm12[0,1,2,3],ymm10[4,5,6,7]
     24d:      	vpermps	ymm12, ymm2, ymm8
     252:      	vpermps	ymm13, ymm2, ymm6
     257:      	vblendps	ymm12, ymm13, ymm12, 0xc0 # ymm12 = ymm13[0,1,2,3,4,5],ymm12[6,7]
     25d:      	vunpckhps	xmm9, xmm4, xmm9 # xmm9 = xmm4[2],xmm9[2],xmm4[3],xmm9[3]
     262:      	vpermps	ymm13, ymm2, ymm5
     267:      	vblendps	xmm9, xmm13, xmm9, 0x3  # xmm9 = xmm9[0,1],xmm13[2,3]
     26d:      	vblendps	ymm9, ymm9, ymm12, 0xf0 # ymm9 = ymm9[0,1,2,3],ymm12[4,5,6,7]
     273:      	vpermps	ymm8, ymm3, ymm8
     278:      	vpermps	ymm6, ymm3, ymm6
     27d:      	vblendps	ymm6, ymm6, ymm8, 0xc0  # ymm6 = ymm6[0,1,2,3,4,5],ymm8[6,7]
     283:      	vunpckhps	xmm5, xmm5, xmm11 # xmm5 = xmm5[2],xmm11[2],xmm5[3],xmm11[3]
     288:      	vpermps	ymm4, ymm3, ymm4
     28d:      	vblendps	xmm4, xmm5, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm5[2,3]
     293:      	vblendps	ymm4, ymm4, ymm6, 0xf0  # ymm4 = ymm4[0,1,2,3],ymm6[4,5,6,7]
     299:      	vmovups	ymmword ptr [rdx + r9 + 0x60], ymm4
     2a0:      	vmovups	ymmword ptr [rdx + r9 + 0x40], ymm9
     2a7:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm10
     2ae:      	vmovups	ymmword ptr [rdx + r9], ymm7
     2b4:      	sub	r9, -0x80
     2b8:      	add	r10, -0x4
     2bc:      	jne	0x140 <mag_floor_vec2f4_independent+0x140>
     2c2:      	cmp	r8, rax
     2c5:      	je	0xd3 <mag_floor_vec2f4_independent+0xd3>
     2cb:      	jmp	0x6b <mag_floor_vec2f4_independent+0x6b>
0000000000000000 <mag_floor_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0xb4 <mag_floor_vec2f8_independent+0xb4>
       9:      	mov	eax, 0x20
       e:      	nop
      10:      	vmovdqu	ymm0, ymmword ptr [rcx + rax - 0x20]
      16:      	vmovdqu	ymm1, ymmword ptr [rcx + rax]
      1b:      	vpsrlq	ymm2, ymm0, 0x20
      20:      	vpmovzxdq	ymm3, xmmword ptr [rcx + rax - 0x20]
      27:      	vpermq	ymm4, ymm0, 0xd4        # ymm4 = ymm0[0,1,1,3]
      2d:      	vpblendd	ymm3, ymm4, ymm3, 0xcc  # ymm3 = ymm4[0,1],ymm3[2,3],ymm4[4,5],ymm3[6,7]
      33:      	vpermq	ymm0, ymm0, 0xf6        # ymm0 = ymm0[2,1,3,3]
      39:      	vpermq	ymm2, ymm2, 0xe8        # ymm2 = ymm2[0,2,2,3]
      3f:      	vpblendd	ymm0, ymm0, ymm2, 0xcc  # ymm0 = ymm0[0,1],ymm2[2,3],ymm0[4,5],ymm2[6,7]
      45:      	vperm2i128	ymm2, ymm3, ymm0, 0x31 # ymm2 = ymm3[2,3],ymm0[2,3]
      4b:      	vinserti128	ymm0, ymm3, xmm0, 0x1
      51:      	vshufps	ymm0, ymm0, ymm2, 0x88  # ymm0 = ymm0[0,2],ymm2[0,2],ymm0[4,6],ymm2[4,6]
      56:      	vroundps	ymm0, ymm0, 0x9
      5c:      	vpsrlq	ymm2, ymm1, 0x20
      61:      	vpmovzxdq	ymm3, xmmword ptr [rcx + rax]
      67:      	vpermq	ymm4, ymm1, 0xd4        # ymm4 = ymm1[0,1,1,3]
      6d:      	vpblendd	ymm3, ymm4, ymm3, 0xcc  # ymm3 = ymm4[0,1],ymm3[2,3],ymm4[4,5],ymm3[6,7]
      73:      	vpermq	ymm1, ymm1, 0xf6        # ymm1 = ymm1[2,1,3,3]
      79:      	vpermq	ymm2, ymm2, 0xe8        # ymm2 = ymm2[0,2,2,3]
      7f:      	vpblendd	ymm1, ymm1, ymm2, 0xcc  # ymm1 = ymm1[0,1],ymm2[2,3],ymm1[4,5],ymm2[6,7]
      85:      	vperm2i128	ymm2, ymm3, ymm1, 0x31 # ymm2 = ymm3[2,3],ymm1[2,3]
      8b:      	vinserti128	ymm1, ymm3, xmm1, 0x1
      91:      	vshufps	ymm1, ymm1, ymm2, 0x88  # ymm1 = ymm1[0,2],ymm2[0,2],ymm1[4,6],ymm2[4,6]
      96:      	vroundps	ymm1, ymm1, 0x9
      9c:      	vmovups	ymmword ptr [rdx + rax - 0x20], ymm0
      a2:      	vmovups	ymmword ptr [rdx + rax], ymm1
      a7:      	add	rax, 0x40
      ab:      	dec	r8
      ae:      	jne	0x10 <mag_floor_vec2f8_independent+0x10>
      b4:      	vzeroupper
      b7:      	ret
0000000000000000 <mag_floor_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x2a <mag_floor_vec2f_dependent+0x2a>
       5:      	mov	eax, r8d
       8:      	and	eax, 0x3
       b:      	cmp	r8, 0x4
       f:      	jae	0x33 <mag_floor_vec2f_dependent+0x33>
      11:      	vmovss	xmm0, dword ptr [rip]   # 0x19 <mag_floor_vec2f_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e800000
      19:      	xor	r9d, r9d
      1c:      	test	rax, rax
      1f:      	jne	0xa5 <mag_floor_vec2f_dependent+0xa5>
      25:      	jmp	0xd9 <mag_floor_vec2f_dependent+0xd9>
      2a:      	vxorps	xmm0, xmm0, xmm0
      2e:      	vmovlps	qword ptr [rdx], xmm0
      32:      	ret
      33:      	and	r8, -0x4
      37:      	vmovss	xmm0, dword ptr [rip]   # 0x3f <mag_floor_vec2f_dependent+0x3f>
		000000000000003b:  IMAGE_REL_AMD64_REL32	__real@3e800000
      3f:      	xor	r9d, r9d
      42:      	vmovss	xmm1, dword ptr [rip]   # 0x4a <mag_floor_vec2f_dependent+0x4a>
		0000000000000046:  IMAGE_REL_AMD64_REL32	__real@3c800000
      4a:      	nop	word ptr [rax + rax]
      50:      	vmulss	xmm0, xmm0, xmm1
      54:      	vaddss	xmm0, xmm0, dword ptr [rcx + 8*r9]
      5a:      	vroundss	xmm0, xmm0, xmm0, 0x9
      60:      	vmulss	xmm0, xmm0, xmm1
      64:      	vaddss	xmm0, xmm0, dword ptr [rcx + 8*r9 + 0x8]
      6b:      	vroundss	xmm0, xmm0, xmm0, 0x9
      71:      	vmulss	xmm0, xmm0, xmm1
      75:      	vaddss	xmm0, xmm0, dword ptr [rcx + 8*r9 + 0x10]
      7c:      	vroundss	xmm0, xmm0, xmm0, 0x9
      82:      	vmulss	xmm0, xmm0, xmm1
      86:      	vaddss	xmm0, xmm0, dword ptr [rcx + 8*r9 + 0x18]
      8d:      	vroundss	xmm0, xmm0, xmm0, 0x9
      93:      	add	r9, 0x4
      97:      	cmp	r8, r9
      9a:      	jne	0x50 <mag_floor_vec2f_dependent+0x50>
      9c:      	lea	r8, [r9 - 0x1]
      a0:      	test	rax, rax
      a3:      	je	0xd9 <mag_floor_vec2f_dependent+0xd9>
      a5:      	dec	r9
      a8:      	vmovss	xmm1, dword ptr [rip]   # 0xb0 <mag_floor_vec2f_dependent+0xb0>
		00000000000000ac:  IMAGE_REL_AMD64_REL32	__real@3c800000
      b0:      	mov	r8, r9
      b3:      	nop	word ptr cs:[rax + rax]
      c0:      	vmulss	xmm0, xmm0, xmm1
      c4:      	vaddss	xmm0, xmm0, dword ptr [rcx + 8*r8 + 0x8]
      cb:      	vroundss	xmm0, xmm0, xmm0, 0x9
      d1:      	inc	r8
      d4:      	dec	rax
      d7:      	jne	0xc0 <mag_floor_vec2f_dependent+0xc0>
      d9:      	vmovss	xmm1, dword ptr [rcx + 8*r8 + 0x4]
      e0:      	vroundss	xmm1, xmm1, xmm1, 0x9
      e6:      	vinsertps	xmm0, xmm0, xmm1, 0x10 # xmm0 = xmm0[0],xmm1[0],xmm0[2,3]
      ec:      	vmovlps	qword ptr [rdx], xmm0
      f0:      	ret
0000000000000000 <mag_floor_vec2f_independent>:
       0:      	sub	rsp, 0x68
       4:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
       a:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      10:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      16:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      1c:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      22:      	vmovaps	xmmword ptr [rsp], xmm6
      27:      	test	r8, r8
      2a:      	je	0x2a3 <mag_floor_vec2f_independent+0x2a3>
      30:      	cmp	r8, 0x4
      34:      	setb	al
      37:      	mov	r9, rdx
      3a:      	sub	r9, rcx
      3d:      	cmp	r9, 0x80
      44:      	setb	r9b
      48:      	or	r9b, al
      4b:      	je	0x54 <mag_floor_vec2f_independent+0x54>
      4d:      	xor	eax, eax
      4f:      	jmp	0x1f0 <mag_floor_vec2f_independent+0x1f0>
      54:      	cmp	r8, 0x10
      58:      	jae	0x61 <mag_floor_vec2f_independent+0x61>
      5a:      	xor	eax, eax
      5c:      	jmp	0x18c <mag_floor_vec2f_independent+0x18c>
      61:      	mov	rax, r8
      64:      	and	rax, -0x10
      68:      	xor	r9d, r9d
      6b:      	nop	dword ptr [rax + rax]
      70:      	vmovups	xmm0, xmmword ptr [rcx + 8*r9]
      76:      	vmovups	xmm1, xmmword ptr [rcx + 8*r9 + 0x10]
      7d:      	vmovups	xmm2, xmmword ptr [rcx + 8*r9 + 0x20]
      84:      	vmovups	xmm3, xmmword ptr [rcx + 8*r9 + 0x30]
      8b:      	vshufps	xmm4, xmm0, xmm1, 0x88  # xmm4 = xmm0[0,2],xmm1[0,2]
      90:      	vshufps	xmm5, xmm2, xmm3, 0x88  # xmm5 = xmm2[0,2],xmm3[0,2]
      95:      	vmovups	xmm6, xmmword ptr [rcx + 8*r9 + 0x50]
      9c:      	vmovups	xmm7, xmmword ptr [rcx + 8*r9 + 0x40]
      a3:      	vshufps	xmm8, xmm7, xmm6, 0x88  # xmm8 = xmm7[0,2],xmm6[0,2]
      a8:      	vmovups	xmm9, xmmword ptr [rcx + 8*r9 + 0x70]
      af:      	vmovups	xmm10, xmmword ptr [rcx + 8*r9 + 0x60]
      b6:      	vshufps	xmm11, xmm10, xmm9, 0x88 # xmm11 = xmm10[0,2],xmm9[0,2]
      bc:      	vshufps	xmm0, xmm0, xmm1, 0xdd  # xmm0 = xmm0[1,3],xmm1[1,3]
      c1:      	vshufps	xmm1, xmm2, xmm3, 0xdd  # xmm1 = xmm2[1,3],xmm3[1,3]
      c6:      	vshufps	xmm2, xmm7, xmm6, 0xdd  # xmm2 = xmm7[1,3],xmm6[1,3]
      cb:      	vshufps	xmm3, xmm10, xmm9, 0xdd # xmm3 = xmm10[1,3],xmm9[1,3]
      d1:      	vroundps	xmm4, xmm4, 0x9
      d7:      	vroundps	xmm5, xmm5, 0x9
      dd:      	vroundps	xmm6, xmm8, 0x9
      e3:      	vroundps	xmm7, xmm11, 0x9
      e9:      	vroundps	xmm0, xmm0, 0x9
      ef:      	vroundps	xmm1, xmm1, 0x9
      f5:      	vroundps	xmm2, xmm2, 0x9
      fb:      	vroundps	xmm3, xmm3, 0x9
     101:      	vpmovzxdq	ymm0, xmm0      # ymm0 = xmm0[0],zero,xmm0[1],zero,xmm0[2],zero,xmm0[3],zero
     106:      	vpmovzxdq	ymm1, xmm1      # ymm1 = xmm1[0],zero,xmm1[1],zero,xmm1[2],zero,xmm1[3],zero
     10b:      	vpmovzxdq	ymm2, xmm2      # ymm2 = xmm2[0],zero,xmm2[1],zero,xmm2[2],zero,xmm2[3],zero
     110:      	vpmovzxdq	ymm3, xmm3      # ymm3 = xmm3[0],zero,xmm3[1],zero,xmm3[2],zero,xmm3[3],zero
     115:      	vpsllq	ymm0, ymm0, 0x20
     11a:      	vpsllq	ymm1, ymm1, 0x20
     11f:      	vpsllq	ymm2, ymm2, 0x20
     124:      	vpsllq	ymm3, ymm3, 0x20
     129:      	vpmovzxdq	ymm4, xmm4      # ymm4 = xmm4[0],zero,xmm4[1],zero,xmm4[2],zero,xmm4[3],zero
     12e:      	vpblendd	ymm0, ymm4, ymm0, 0xaa  # ymm0 = ymm4[0],ymm0[1],ymm4[2],ymm0[3],ymm4[4],ymm0[5],ymm4[6],ymm0[7]
     134:      	vpmovzxdq	ymm4, xmm5      # ymm4 = xmm5[0],zero,xmm5[1],zero,xmm5[2],zero,xmm5[3],zero
     139:      	vpblendd	ymm1, ymm4, ymm1, 0xaa  # ymm1 = ymm4[0],ymm1[1],ymm4[2],ymm1[3],ymm4[4],ymm1[5],ymm4[6],ymm1[7]
     13f:      	vpmovzxdq	ymm4, xmm6      # ymm4 = xmm6[0],zero,xmm6[1],zero,xmm6[2],zero,xmm6[3],zero
     144:      	vpblendd	ymm2, ymm4, ymm2, 0xaa  # ymm2 = ymm4[0],ymm2[1],ymm4[2],ymm2[3],ymm4[4],ymm2[5],ymm4[6],ymm2[7]
     14a:      	vpmovzxdq	ymm4, xmm7      # ymm4 = xmm7[0],zero,xmm7[1],zero,xmm7[2],zero,xmm7[3],zero
     14f:      	vpblendd	ymm3, ymm4, ymm3, 0xaa  # ymm3 = ymm4[0],ymm3[1],ymm4[2],ymm3[3],ymm4[4],ymm3[5],ymm4[6],ymm3[7]
     155:      	vmovdqu	ymmword ptr [rdx + 8*r9], ymm0
     15b:      	vmovdqu	ymmword ptr [rdx + 8*r9 + 0x20], ymm1
     162:      	vmovdqu	ymmword ptr [rdx + 8*r9 + 0x40], ymm2
     169:      	vmovdqu	ymmword ptr [rdx + 8*r9 + 0x60], ymm3
     170:      	add	r9, 0x10
     174:      	cmp	rax, r9
     177:      	jne	0x70 <mag_floor_vec2f_independent+0x70>
     17d:      	cmp	r8, rax
     180:      	je	0x2a3 <mag_floor_vec2f_independent+0x2a3>
     186:      	test	r8b, 0xc
     18a:      	je	0x1f0 <mag_floor_vec2f_independent+0x1f0>
     18c:      	mov	r9, rax
     18f:      	mov	rax, r8
     192:      	and	rax, -0x4
     196:      	nop	word ptr cs:[rax + rax]
     1a0:      	vmovups	xmm0, xmmword ptr [rcx + 8*r9]
     1a6:      	vmovups	xmm1, xmmword ptr [rcx + 8*r9 + 0x10]
     1ad:      	vshufps	xmm2, xmm0, xmm1, 0x88  # xmm2 = xmm0[0,2],xmm1[0,2]
     1b2:      	vshufps	xmm0, xmm0, xmm1, 0xdd  # xmm0 = xmm0[1,3],xmm1[1,3]
     1b7:      	vroundps	xmm1, xmm2, 0x9
     1bd:      	vroundps	xmm0, xmm0, 0x9
     1c3:      	vpmovzxdq	ymm0, xmm0      # ymm0 = xmm0[0],zero,xmm0[1],zero,xmm0[2],zero,xmm0[3],zero
     1c8:      	vpsllq	ymm0, ymm0, 0x20
     1cd:      	vpmovzxdq	ymm1, xmm1      # ymm1 = xmm1[0],zero,xmm1[1],zero,xmm1[2],zero,xmm1[3],zero
     1d2:      	vpblendd	ymm0, ymm1, ymm0, 0xaa  # ymm0 = ymm1[0],ymm0[1],ymm1[2],ymm0[3],ymm1[4],ymm0[5],ymm1[6],ymm0[7]
     1d8:      	vmovdqu	ymmword ptr [rdx + 8*r9], ymm0
     1de:      	add	r9, 0x4
     1e2:      	cmp	rax, r9
     1e5:      	jne	0x1a0 <mag_floor_vec2f_independent+0x1a0>
     1e7:      	cmp	r8, rax
     1ea:      	je	0x2a3 <mag_floor_vec2f_independent+0x2a3>
     1f0:      	mov	r9, rax
     1f3:      	or	r9, 0x1
     1f7:      	test	r8b, 0x1
     1fb:      	je	0x22c <mag_floor_vec2f_independent+0x22c>
     1fd:      	vmovss	xmm0, dword ptr [rcx + 8*rax]
     202:      	vmovss	xmm1, dword ptr [rcx + 8*rax + 0x4]
     208:      	vroundss	xmm0, xmm0, xmm0, 0x9
     20e:      	vroundss	xmm1, xmm1, xmm1, 0x9
     214:      	vmovd	r10d, xmm0
     219:      	vmovd	r11d, xmm1
     21e:      	shl	r11, 0x20
     222:      	or	r10, r11
     225:      	mov	qword ptr [rdx + 8*rax], r10
     229:      	mov	rax, r9
     22c:      	cmp	r8, r9
     22f:      	je	0x2a3 <mag_floor_vec2f_independent+0x2a3>
     231:      	nop	word ptr cs:[rax + rax]
     240:      	vmovss	xmm0, dword ptr [rcx + 8*rax]
     245:      	vroundss	xmm0, xmm0, xmm0, 0x9
     24b:      	vmovss	xmm1, dword ptr [rcx + 8*rax + 0x4]
     251:      	vroundss	xmm1, xmm1, xmm1, 0x9
     257:      	vmovd	r9d, xmm0
     25c:      	vmovd	r10d, xmm1
     261:      	shl	r10, 0x20
     265:      	or	r9, r10
     268:      	mov	qword ptr [rdx + 8*rax], r9
     26c:      	vmovss	xmm0, dword ptr [rcx + 8*rax + 0x8]
     272:      	vroundss	xmm0, xmm0, xmm0, 0x9
     278:      	vmovss	xmm1, dword ptr [rcx + 8*rax + 0xc]
     27e:      	vroundss	xmm1, xmm1, xmm1, 0x9
     284:      	vmovd	r9d, xmm0
     289:      	vmovd	r10d, xmm1
     28e:      	shl	r10, 0x20
     292:      	or	r9, r10
     295:      	mov	qword ptr [rdx + 8*rax + 0x8], r9
     29a:      	add	rax, 0x2
     29e:      	cmp	r8, rax
     2a1:      	jne	0x240 <mag_floor_vec2f_independent+0x240>
     2a3:      	vmovaps	xmm6, xmmword ptr [rsp]
     2a8:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     2ae:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     2b4:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     2ba:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     2c0:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     2c6:      	add	rsp, 0x68
     2ca:      	vzeroupper
     2cd:      	ret
0000000000000000 <mag_mod_vec2d2_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x78
       9:      	vmovaps	xmmword ptr [rsp + 0x60], xmm10
       f:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      15:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      1b:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      21:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      27:      	test	r8, r8
      2a:      	je	0xcf <mag_mod_vec2d2_independent+0xcf>
      30:      	mov	rsi, r8
      33:      	mov	rdi, rdx
      36:      	mov	rbx, rcx
      39:      	mov	r14d, 0x18
      3f:      	nop
      40:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x30]
      47:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0x28]
      4e:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x10]
      55:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x8]
      5c:      	call	0x61 <mag_mod_vec2d2_independent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	fmod
      61:      	vmovaps	xmm8, xmm0
      65:      	vmovaps	xmm0, xmm7
      69:      	vmovaps	xmm1, xmm6
      6d:      	call	0x72 <mag_mod_vec2d2_independent+0x72>
		000000000000006e:  IMAGE_REL_AMD64_REL32	fmod
      72:      	vmovaps	xmm6, xmm0
      76:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x20]
      7d:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x18]
      84:      	vmovsd	xmm0, qword ptr [rbx + 2*r14]
      8a:      	vmovsd	xmm9, qword ptr [rbx + 2*r14 + 0x8]
      91:      	call	0x96 <mag_mod_vec2d2_independent+0x96>
		0000000000000092:  IMAGE_REL_AMD64_REL32	fmod
      96:      	vmovaps	xmm10, xmm0
      9a:      	vmovaps	xmm0, xmm9
      9e:      	vmovaps	xmm1, xmm7
      a2:      	call	0xa7 <mag_mod_vec2d2_independent+0xa7>
		00000000000000a3:  IMAGE_REL_AMD64_REL32	fmod
      a7:      	vmovsd	qword ptr [rdi + r14 - 0x18], xmm8
      ae:      	vmovsd	qword ptr [rdi + r14 - 0x10], xmm6
      b5:      	vmovsd	qword ptr [rdi + r14 - 0x8], xmm10
      bc:      	vmovsd	qword ptr [rdi + r14], xmm0
      c2:      	add	r14, 0x20
      c6:      	dec	rsi
      c9:      	jne	0x40 <mag_mod_vec2d2_independent+0x40>
      cf:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      d5:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      db:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
      e1:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
      e7:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
      ed:      	add	rsp, 0x78
      f1:      	pop	rbx
      f2:      	pop	rdi
      f3:      	pop	rsi
      f4:      	pop	r14
      f6:      	ret
0000000000000000 <mag_mod_vec2d4_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0xb8
       c:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm14
      15:      	vmovaps	xmmword ptr [rsp + 0x90], xmm13
      1e:      	vmovaps	xmmword ptr [rsp + 0x80], xmm12
      27:      	vmovaps	xmmword ptr [rsp + 0x70], xmm11
      2d:      	vmovaps	xmmword ptr [rsp + 0x60], xmm10
      33:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      39:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      3f:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      45:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      4b:      	test	r8, r8
      4e:      	je	0x187 <mag_mod_vec2d4_independent+0x187>
      54:      	mov	rsi, r8
      57:      	mov	rdi, rdx
      5a:      	mov	rbx, rcx
      5d:      	mov	r14d, 0x38
      63:      	nop	word ptr cs:[rax + rax]
      70:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x70]
      77:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x68]
      7e:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x30]
      85:      	vmovsd	xmm8, qword ptr [rbx + 2*r14 - 0x28]
      8c:      	call	0x91 <mag_mod_vec2d4_independent+0x91>
		000000000000008d:  IMAGE_REL_AMD64_REL32	fmod
      91:      	vmovaps	xmm6, xmm0
      95:      	vmovaps	xmm0, xmm8
      99:      	vmovaps	xmm1, xmm7
      9d:      	call	0xa2 <mag_mod_vec2d4_independent+0xa2>
		000000000000009e:  IMAGE_REL_AMD64_REL32	fmod
      a2:      	vmovaps	xmm7, xmm0
      a6:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x60]
      ad:      	vmovsd	xmm9, qword ptr [rbx + 2*r14 - 0x58]
      b4:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x20]
      bb:      	vmovsd	xmm10, qword ptr [rbx + 2*r14 - 0x18]
      c2:      	call	0xc7 <mag_mod_vec2d4_independent+0xc7>
		00000000000000c3:  IMAGE_REL_AMD64_REL32	fmod
      c7:      	vmovaps	xmm8, xmm0
      cb:      	vmovaps	xmm0, xmm10
      cf:      	vmovaps	xmm1, xmm9
      d3:      	call	0xd8 <mag_mod_vec2d4_independent+0xd8>
		00000000000000d4:  IMAGE_REL_AMD64_REL32	fmod
      d8:      	vmovaps	xmm9, xmm0
      dc:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x50]
      e3:      	vmovsd	xmm10, qword ptr [rbx + 2*r14 - 0x48]
      ea:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x10]
      f1:      	vmovsd	xmm11, qword ptr [rbx + 2*r14 - 0x8]
      f8:      	call	0xfd <mag_mod_vec2d4_independent+0xfd>
		00000000000000f9:  IMAGE_REL_AMD64_REL32	fmod
      fd:      	vmovaps	xmm12, xmm0
     101:      	vmovaps	xmm0, xmm11
     105:      	vmovaps	xmm1, xmm10
     109:      	call	0x10e <mag_mod_vec2d4_independent+0x10e>
		000000000000010a:  IMAGE_REL_AMD64_REL32	fmod
     10e:      	vmovaps	xmm10, xmm0
     112:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x40]
     119:      	vmovsd	xmm11, qword ptr [rbx + 2*r14 - 0x38]
     120:      	vmovsd	xmm0, qword ptr [rbx + 2*r14]
     126:      	vmovsd	xmm13, qword ptr [rbx + 2*r14 + 0x8]
     12d:      	call	0x132 <mag_mod_vec2d4_independent+0x132>
		000000000000012e:  IMAGE_REL_AMD64_REL32	fmod
     132:      	vmovaps	xmm14, xmm0
     136:      	vmovaps	xmm0, xmm13
     13a:      	vmovaps	xmm1, xmm11
     13e:      	call	0x143 <mag_mod_vec2d4_independent+0x143>
		000000000000013f:  IMAGE_REL_AMD64_REL32	fmod
     143:      	vmovsd	qword ptr [rdi + r14 - 0x38], xmm6
     14a:      	vmovsd	qword ptr [rdi + r14 - 0x30], xmm7
     151:      	vmovsd	qword ptr [rdi + r14 - 0x28], xmm8
     158:      	vmovsd	qword ptr [rdi + r14 - 0x20], xmm9
     15f:      	vmovsd	qword ptr [rdi + r14 - 0x18], xmm12
     166:      	vmovsd	qword ptr [rdi + r14 - 0x10], xmm10
     16d:      	vmovsd	qword ptr [rdi + r14 - 0x8], xmm14
     174:      	vmovsd	qword ptr [rdi + r14], xmm0
     17a:      	add	r14, 0x40
     17e:      	dec	rsi
     181:      	jne	0x70 <mag_mod_vec2d4_independent+0x70>
     187:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     18d:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     193:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     199:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     19f:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     1a5:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     1ab:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     1b4:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     1bd:      	vmovaps	xmm14, xmmword ptr [rsp + 0xa0]
     1c6:      	add	rsp, 0xb8
     1cd:      	pop	rbx
     1ce:      	pop	rdi
     1cf:      	pop	rsi
     1d0:      	pop	r14
     1d2:      	ret
0000000000000000 <mag_mod_vec2d8_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x108
       c:      	vmovaps	xmmword ptr [rsp + 0xf0], xmm15
      15:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm14
      1e:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm13
      27:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm12
      30:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm11
      39:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm10
      42:      	vmovaps	xmmword ptr [rsp + 0x90], xmm9
      4b:      	vmovaps	xmmword ptr [rsp + 0x80], xmm8
      54:      	vmovaps	xmmword ptr [rsp + 0x70], xmm7
      5a:      	vmovaps	xmmword ptr [rsp + 0x60], xmm6
      60:      	test	r8, r8
      63:      	je	0x309 <mag_mod_vec2d8_independent+0x309>
      69:      	mov	rsi, r8
      6c:      	mov	rdi, rdx
      6f:      	mov	rbx, rcx
      72:      	mov	r14d, 0x78
      78:      	nop	dword ptr [rax + rax]
      80:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0xf0]
      8a:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0xe8]
      94:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x70]
      9b:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x68]
      a2:      	call	0xa7 <mag_mod_vec2d8_independent+0xa7>
		00000000000000a3:  IMAGE_REL_AMD64_REL32	fmod
      a7:      	vmovsd	qword ptr [rsp + 0x58], xmm0
      ad:      	vmovaps	xmm0, xmm7
      b1:      	vmovaps	xmm1, xmm6
      b5:      	call	0xba <mag_mod_vec2d8_independent+0xba>
		00000000000000b6:  IMAGE_REL_AMD64_REL32	fmod
      ba:      	vmovsd	qword ptr [rsp + 0x50], xmm0
      c0:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0xe0]
      ca:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0xd8]
      d4:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x60]
      db:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x58]
      e2:      	call	0xe7 <mag_mod_vec2d8_independent+0xe7>
		00000000000000e3:  IMAGE_REL_AMD64_REL32	fmod
      e7:      	vmovsd	qword ptr [rsp + 0x48], xmm0
      ed:      	vmovaps	xmm0, xmm7
      f1:      	vmovaps	xmm1, xmm6
      f5:      	call	0xfa <mag_mod_vec2d8_independent+0xfa>
		00000000000000f6:  IMAGE_REL_AMD64_REL32	fmod
      fa:      	vmovsd	qword ptr [rsp + 0x40], xmm0
     100:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0xd0]
     10a:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0xc8]
     114:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x50]
     11b:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x48]
     122:      	call	0x127 <mag_mod_vec2d8_independent+0x127>
		0000000000000123:  IMAGE_REL_AMD64_REL32	fmod
     127:      	vmovsd	qword ptr [rsp + 0x38], xmm0
     12d:      	vmovaps	xmm0, xmm7
     131:      	vmovaps	xmm1, xmm6
     135:      	call	0x13a <mag_mod_vec2d8_independent+0x13a>
		0000000000000136:  IMAGE_REL_AMD64_REL32	fmod
     13a:      	vmovsd	qword ptr [rsp + 0x30], xmm0
     140:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0xc0]
     14a:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0xb8]
     154:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x40]
     15b:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x38]
     162:      	call	0x167 <mag_mod_vec2d8_independent+0x167>
		0000000000000163:  IMAGE_REL_AMD64_REL32	fmod
     167:      	vmovsd	qword ptr [rsp + 0x28], xmm0
     16d:      	vmovaps	xmm0, xmm7
     171:      	vmovaps	xmm1, xmm6
     175:      	call	0x17a <mag_mod_vec2d8_independent+0x17a>
		0000000000000176:  IMAGE_REL_AMD64_REL32	fmod
     17a:      	vmovaps	xmm13, xmm0
     17e:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0xb0]
     188:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0xa8]
     192:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x30]
     199:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x28]
     1a0:      	call	0x1a5 <mag_mod_vec2d8_independent+0x1a5>
		00000000000001a1:  IMAGE_REL_AMD64_REL32	fmod
     1a5:      	vmovaps	xmm14, xmm0
     1a9:      	vmovaps	xmm0, xmm7
     1ad:      	vmovaps	xmm1, xmm6
     1b1:      	call	0x1b6 <mag_mod_vec2d8_independent+0x1b6>
		00000000000001b2:  IMAGE_REL_AMD64_REL32	fmod
     1b6:      	vmovaps	xmm15, xmm0
     1ba:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0xa0]
     1c4:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x98]
     1ce:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x20]
     1d5:      	vmovsd	xmm8, qword ptr [rbx + 2*r14 - 0x18]
     1dc:      	call	0x1e1 <mag_mod_vec2d8_independent+0x1e1>
		00000000000001dd:  IMAGE_REL_AMD64_REL32	fmod
     1e1:      	vmovaps	xmm6, xmm0
     1e5:      	vmovaps	xmm0, xmm8
     1e9:      	vmovaps	xmm1, xmm7
     1ed:      	call	0x1f2 <mag_mod_vec2d8_independent+0x1f2>
		00000000000001ee:  IMAGE_REL_AMD64_REL32	fmod
     1f2:      	vmovaps	xmm7, xmm0
     1f6:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x90]
     200:      	vmovsd	xmm9, qword ptr [rbx + 2*r14 - 0x88]
     20a:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x10]
     211:      	vmovsd	xmm10, qword ptr [rbx + 2*r14 - 0x8]
     218:      	call	0x21d <mag_mod_vec2d8_independent+0x21d>
		0000000000000219:  IMAGE_REL_AMD64_REL32	fmod
     21d:      	vmovaps	xmm8, xmm0
     221:      	vmovaps	xmm0, xmm10
     225:      	vmovaps	xmm1, xmm9
     229:      	call	0x22e <mag_mod_vec2d8_independent+0x22e>
		000000000000022a:  IMAGE_REL_AMD64_REL32	fmod
     22e:      	vmovaps	xmm9, xmm0
     232:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x80]
     239:      	vmovsd	xmm10, qword ptr [rbx + 2*r14 - 0x78]
     240:      	vmovsd	xmm0, qword ptr [rbx + 2*r14]
     246:      	vmovsd	xmm11, qword ptr [rbx + 2*r14 + 0x8]
     24d:      	call	0x252 <mag_mod_vec2d8_independent+0x252>
		000000000000024e:  IMAGE_REL_AMD64_REL32	fmod
     252:      	vmovaps	xmm12, xmm0
     256:      	vmovaps	xmm0, xmm11
     25a:      	vmovaps	xmm1, xmm10
     25e:      	call	0x263 <mag_mod_vec2d8_independent+0x263>
		000000000000025f:  IMAGE_REL_AMD64_REL32	fmod
     263:      	vmovsd	xmm1, qword ptr [rsp + 0x58]
     269:      	vmovsd	qword ptr [rdi + r14 - 0x78], xmm1
     270:      	vmovsd	xmm1, qword ptr [rsp + 0x50]
     276:      	vmovsd	qword ptr [rdi + r14 - 0x70], xmm1
     27d:      	vmovsd	xmm1, qword ptr [rsp + 0x48]
     283:      	vmovsd	qword ptr [rdi + r14 - 0x68], xmm1
     28a:      	vmovsd	xmm1, qword ptr [rsp + 0x40]
     290:      	vmovsd	qword ptr [rdi + r14 - 0x60], xmm1
     297:      	vmovsd	xmm1, qword ptr [rsp + 0x38]
     29d:      	vmovsd	qword ptr [rdi + r14 - 0x58], xmm1
     2a4:      	vmovsd	xmm1, qword ptr [rsp + 0x30]
     2aa:      	vmovsd	qword ptr [rdi + r14 - 0x50], xmm1
     2b1:      	vmovsd	xmm1, qword ptr [rsp + 0x28]
     2b7:      	vmovsd	qword ptr [rdi + r14 - 0x48], xmm1
     2be:      	vmovsd	qword ptr [rdi + r14 - 0x40], xmm13
     2c5:      	vmovsd	qword ptr [rdi + r14 - 0x38], xmm14
     2cc:      	vmovsd	qword ptr [rdi + r14 - 0x30], xmm15
     2d3:      	vmovsd	qword ptr [rdi + r14 - 0x28], xmm6
     2da:      	vmovsd	qword ptr [rdi + r14 - 0x20], xmm7
     2e1:      	vmovsd	qword ptr [rdi + r14 - 0x18], xmm8
     2e8:      	vmovsd	qword ptr [rdi + r14 - 0x10], xmm9
     2ef:      	vmovsd	qword ptr [rdi + r14 - 0x8], xmm12
     2f6:      	vmovsd	qword ptr [rdi + r14], xmm0
     2fc:      	sub	r14, -0x80
     300:      	dec	rsi
     303:      	jne	0x80 <mag_mod_vec2d8_independent+0x80>
     309:      	vmovaps	xmm6, xmmword ptr [rsp + 0x60]
     30f:      	vmovaps	xmm7, xmmword ptr [rsp + 0x70]
     315:      	vmovaps	xmm8, xmmword ptr [rsp + 0x80]
     31e:      	vmovaps	xmm9, xmmword ptr [rsp + 0x90]
     327:      	vmovaps	xmm10, xmmword ptr [rsp + 0xa0]
     330:      	vmovaps	xmm11, xmmword ptr [rsp + 0xb0]
     339:      	vmovaps	xmm12, xmmword ptr [rsp + 0xc0]
     342:      	vmovaps	xmm13, xmmword ptr [rsp + 0xd0]
     34b:      	vmovaps	xmm14, xmmword ptr [rsp + 0xe0]
     354:      	vmovaps	xmm15, xmmword ptr [rsp + 0xf0]
     35d:      	add	rsp, 0x108
     364:      	pop	rbx
     365:      	pop	rdi
     366:      	pop	rsi
     367:      	pop	r14
     369:      	ret
0000000000000000 <mag_mod_vec2d_dependent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0x60
       7:      	vmovapd	xmmword ptr [rsp + 0x50], xmm9
       d:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      13:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      19:      	vmovapd	xmmword ptr [rsp + 0x20], xmm6
      1f:      	mov	rsi, rdx
      22:      	test	r8, r8
      25:      	je	0x88 <mag_mod_vec2d_dependent+0x88>
      27:      	mov	rdi, r8
      2a:      	mov	rbx, rcx
      2d:      	add	rbx, 0x18
      31:      	vmovsd	xmm6, qword ptr [rip]   # 0x39 <mag_mod_vec2d_dependent+0x39>
		0000000000000035:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      39:      	vmovsd	xmm9, qword ptr [rip]   # 0x41 <mag_mod_vec2d_dependent+0x41>
		000000000000003d:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      41:      	nop	word ptr cs:[rax + rax]
      50:      	vmovsd	xmm1, qword ptr [rbx - 0x18]
      55:      	vmovsd	xmm7, qword ptr [rbx - 0x10]
      5a:      	vmovsd	xmm8, qword ptr [rbx]
      5e:      	vmulsd	xmm0, xmm9, xmm6
      62:      	vaddsd	xmm0, xmm0, qword ptr [rbx - 0x8]
      67:      	call	0x6c <mag_mod_vec2d_dependent+0x6c>
		0000000000000068:  IMAGE_REL_AMD64_REL32	fmod
      6c:      	vmovapd	xmm6, xmm0
      70:      	vmovaps	xmm0, xmm8
      74:      	vmovaps	xmm1, xmm7
      78:      	call	0x7d <mag_mod_vec2d_dependent+0x7d>
		0000000000000079:  IMAGE_REL_AMD64_REL32	fmod
      7d:      	add	rbx, 0x20
      81:      	dec	rdi
      84:      	jne	0x50 <mag_mod_vec2d_dependent+0x50>
      86:      	jmp	0x90 <mag_mod_vec2d_dependent+0x90>
      88:      	vxorpd	xmm6, xmm6, xmm6
      8c:      	vxorps	xmm0, xmm0, xmm0
      90:      	vmovsd	qword ptr [rsi], xmm6
      94:      	vmovsd	qword ptr [rsi + 0x8], xmm0
      99:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      9f:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      a5:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
      ab:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
      b1:      	add	rsp, 0x60
      b5:      	pop	rbx
      b6:      	pop	rdi
      b7:      	pop	rsi
      b8:      	ret
0000000000000000 <mag_mod_vec2d_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x58
       9:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
       f:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      15:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      1b:      	test	r8, r8
      1e:      	je	0x77 <mag_mod_vec2d_independent+0x77>
      20:      	mov	rsi, r8
      23:      	mov	rdi, rdx
      26:      	mov	rbx, rcx
      29:      	mov	r14d, 0x8
      2f:      	nop
      30:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x10]
      37:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0x8]
      3e:      	vmovsd	xmm0, qword ptr [rbx + 2*r14]
      44:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 + 0x8]
      4b:      	call	0x50 <mag_mod_vec2d_independent+0x50>
		000000000000004c:  IMAGE_REL_AMD64_REL32	fmod
      50:      	vmovaps	xmm8, xmm0
      54:      	vmovaps	xmm0, xmm7
      58:      	vmovaps	xmm1, xmm6
      5c:      	call	0x61 <mag_mod_vec2d_independent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	fmod
      61:      	vmovsd	qword ptr [rdi + r14 - 0x8], xmm8
      68:      	vmovsd	qword ptr [rdi + r14], xmm0
      6e:      	add	r14, 0x10
      72:      	dec	rsi
      75:      	jne	0x30 <mag_mod_vec2d_independent+0x30>
      77:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      7d:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      83:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
      89:      	add	rsp, 0x58
      8d:      	pop	rbx
      8e:      	pop	rdi
      8f:      	pop	rsi
      90:      	pop	r14
      92:      	ret
0000000000000000 <mag_mod_vec2f4_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xb0
       e:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm14
      17:      	vmovaps	xmmword ptr [rsp + 0x90], xmm13
      20:      	vmovaps	xmmword ptr [rsp + 0x80], xmm12
      29:      	vmovaps	xmmword ptr [rsp + 0x70], xmm11
      2f:      	vmovaps	xmmword ptr [rsp + 0x60], xmm10
      35:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      3b:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      41:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      47:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      4d:      	test	r8, r8
      50:      	je	0x177 <mag_mod_vec2f4_independent+0x177>
      56:      	mov	rsi, r8
      59:      	mov	rdi, rdx
      5c:      	mov	rbx, rcx
      5f:      	mov	r14d, 0x1c
      65:      	mov	r15, qword ptr [rip]    # 0x6c <mag_mod_vec2f4_independent+0x6c>
		0000000000000068:  IMAGE_REL_AMD64_REL32	__imp_fmodf
      6c:      	nop	dword ptr [rax]
      70:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x38]
      77:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x34]
      7e:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x18]
      85:      	vmovss	xmm8, dword ptr [rbx + 2*r14 - 0x14]
      8c:      	call	r15
      8f:      	vmovaps	xmm6, xmm0
      93:      	vmovaps	xmm0, xmm8
      97:      	vmovaps	xmm1, xmm7
      9b:      	call	r15
      9e:      	vmovaps	xmm7, xmm0
      a2:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x30]
      a9:      	vmovss	xmm9, dword ptr [rbx + 2*r14 - 0x2c]
      b0:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x10]
      b7:      	vmovss	xmm10, dword ptr [rbx + 2*r14 - 0xc]
      be:      	call	r15
      c1:      	vmovaps	xmm8, xmm0
      c5:      	vmovaps	xmm0, xmm10
      c9:      	vmovaps	xmm1, xmm9
      cd:      	call	r15
      d0:      	vmovaps	xmm9, xmm0
      d4:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x28]
      db:      	vmovss	xmm10, dword ptr [rbx + 2*r14 - 0x24]
      e2:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x8]
      e9:      	vmovss	xmm11, dword ptr [rbx + 2*r14 - 0x4]
      f0:      	call	r15
      f3:      	vmovaps	xmm12, xmm0
      f7:      	vmovaps	xmm0, xmm11
      fb:      	vmovaps	xmm1, xmm10
      ff:      	call	r15
     102:      	vmovaps	xmm10, xmm0
     106:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x20]
     10d:      	vmovss	xmm11, dword ptr [rbx + 2*r14 - 0x1c]
     114:      	vmovss	xmm0, dword ptr [rbx + 2*r14]
     11a:      	vmovss	xmm13, dword ptr [rbx + 2*r14 + 0x4]
     121:      	call	r15
     124:      	vmovaps	xmm14, xmm0
     128:      	vmovaps	xmm0, xmm13
     12c:      	vmovaps	xmm1, xmm11
     130:      	call	r15
     133:      	vmovss	dword ptr [rdi + r14 - 0x1c], xmm6
     13a:      	vmovss	dword ptr [rdi + r14 - 0x18], xmm7
     141:      	vmovss	dword ptr [rdi + r14 - 0x14], xmm8
     148:      	vmovss	dword ptr [rdi + r14 - 0x10], xmm9
     14f:      	vmovss	dword ptr [rdi + r14 - 0xc], xmm12
     156:      	vmovss	dword ptr [rdi + r14 - 0x8], xmm10
     15d:      	vmovss	dword ptr [rdi + r14 - 0x4], xmm14
     164:      	vmovss	dword ptr [rdi + r14], xmm0
     16a:      	add	r14, 0x20
     16e:      	dec	rsi
     171:      	jne	0x70 <mag_mod_vec2f4_independent+0x70>
     177:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     17d:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     183:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     189:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     18f:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     195:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     19b:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     1a4:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     1ad:      	vmovaps	xmm14, xmmword ptr [rsp + 0xa0]
     1b6:      	add	rsp, 0xb0
     1bd:      	pop	rbx
     1be:      	pop	rdi
     1bf:      	pop	rsi
     1c0:      	pop	r14
     1c2:      	pop	r15
     1c4:      	ret
0000000000000000 <mag_mod_vec2f8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xe0
       e:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm15
      17:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm14
      20:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm13
      29:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm12
      32:      	vmovaps	xmmword ptr [rsp + 0x90], xmm11
      3b:      	vmovaps	xmmword ptr [rsp + 0x80], xmm10
      44:      	vmovaps	xmmword ptr [rsp + 0x70], xmm9
      4a:      	vmovaps	xmmword ptr [rsp + 0x60], xmm8
      50:      	vmovaps	xmmword ptr [rsp + 0x50], xmm7
      56:      	vmovaps	xmmword ptr [rsp + 0x40], xmm6
      5c:      	test	r8, r8
      5f:      	je	0x2bf <mag_mod_vec2f8_independent+0x2bf>
      65:      	mov	rsi, r8
      68:      	mov	rdi, rdx
      6b:      	mov	rbx, rcx
      6e:      	mov	r14d, 0x3c
      74:      	mov	r15, qword ptr [rip]    # 0x7b <mag_mod_vec2f8_independent+0x7b>
		0000000000000077:  IMAGE_REL_AMD64_REL32	__imp_fmodf
      7b:      	nop	dword ptr [rax + rax]
      80:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x78]
      87:      	vmovss	xmm6, dword ptr [rbx + 2*r14 - 0x74]
      8e:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x38]
      95:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x34]
      9c:      	call	r15
      9f:      	vmovss	dword ptr [rsp + 0x3c], xmm0
      a5:      	vmovaps	xmm0, xmm7
      a9:      	vmovaps	xmm1, xmm6
      ad:      	call	r15
      b0:      	vmovss	dword ptr [rsp + 0x38], xmm0
      b6:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x70]
      bd:      	vmovss	xmm6, dword ptr [rbx + 2*r14 - 0x6c]
      c4:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x30]
      cb:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x2c]
      d2:      	call	r15
      d5:      	vmovss	dword ptr [rsp + 0x34], xmm0
      db:      	vmovaps	xmm0, xmm7
      df:      	vmovaps	xmm1, xmm6
      e3:      	call	r15
      e6:      	vmovss	dword ptr [rsp + 0x30], xmm0
      ec:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x68]
      f3:      	vmovss	xmm6, dword ptr [rbx + 2*r14 - 0x64]
      fa:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x28]
     101:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x24]
     108:      	call	r15
     10b:      	vmovss	dword ptr [rsp + 0x2c], xmm0
     111:      	vmovaps	xmm0, xmm7
     115:      	vmovaps	xmm1, xmm6
     119:      	call	r15
     11c:      	vmovss	dword ptr [rsp + 0x28], xmm0
     122:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x60]
     129:      	vmovss	xmm6, dword ptr [rbx + 2*r14 - 0x5c]
     130:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x20]
     137:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x1c]
     13e:      	call	r15
     141:      	vmovss	dword ptr [rsp + 0x24], xmm0
     147:      	vmovaps	xmm0, xmm7
     14b:      	vmovaps	xmm1, xmm6
     14f:      	call	r15
     152:      	vmovaps	xmm13, xmm0
     156:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x58]
     15d:      	vmovss	xmm6, dword ptr [rbx + 2*r14 - 0x54]
     164:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x18]
     16b:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x14]
     172:      	call	r15
     175:      	vmovaps	xmm14, xmm0
     179:      	vmovaps	xmm0, xmm7
     17d:      	vmovaps	xmm1, xmm6
     181:      	call	r15
     184:      	vmovaps	xmm15, xmm0
     188:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x50]
     18f:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x4c]
     196:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x10]
     19d:      	vmovss	xmm8, dword ptr [rbx + 2*r14 - 0xc]
     1a4:      	call	r15
     1a7:      	vmovaps	xmm6, xmm0
     1ab:      	vmovaps	xmm0, xmm8
     1af:      	vmovaps	xmm1, xmm7
     1b3:      	call	r15
     1b6:      	vmovaps	xmm7, xmm0
     1ba:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x48]
     1c1:      	vmovss	xmm9, dword ptr [rbx + 2*r14 - 0x44]
     1c8:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x8]
     1cf:      	vmovss	xmm10, dword ptr [rbx + 2*r14 - 0x4]
     1d6:      	call	r15
     1d9:      	vmovaps	xmm8, xmm0
     1dd:      	vmovaps	xmm0, xmm10
     1e1:      	vmovaps	xmm1, xmm9
     1e5:      	call	r15
     1e8:      	vmovaps	xmm9, xmm0
     1ec:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x40]
     1f3:      	vmovss	xmm10, dword ptr [rbx + 2*r14 - 0x3c]
     1fa:      	vmovss	xmm0, dword ptr [rbx + 2*r14]
     200:      	vmovss	xmm11, dword ptr [rbx + 2*r14 + 0x4]
     207:      	call	r15
     20a:      	vmovaps	xmm12, xmm0
     20e:      	vmovaps	xmm0, xmm11
     212:      	vmovaps	xmm1, xmm10
     216:      	call	r15
     219:      	vmovss	xmm1, dword ptr [rsp + 0x3c]
     21f:      	vmovss	dword ptr [rdi + r14 - 0x3c], xmm1
     226:      	vmovss	xmm1, dword ptr [rsp + 0x38]
     22c:      	vmovss	dword ptr [rdi + r14 - 0x38], xmm1
     233:      	vmovss	xmm1, dword ptr [rsp + 0x34]
     239:      	vmovss	dword ptr [rdi + r14 - 0x34], xmm1
     240:      	vmovss	xmm1, dword ptr [rsp + 0x30]
     246:      	vmovss	dword ptr [rdi + r14 - 0x30], xmm1
     24d:      	vmovss	xmm1, dword ptr [rsp + 0x2c]
     253:      	vmovss	dword ptr [rdi + r14 - 0x2c], xmm1
     25a:      	vmovss	xmm1, dword ptr [rsp + 0x28]
     260:      	vmovss	dword ptr [rdi + r14 - 0x28], xmm1
     267:      	vmovss	xmm1, dword ptr [rsp + 0x24]
     26d:      	vmovss	dword ptr [rdi + r14 - 0x24], xmm1
     274:      	vmovss	dword ptr [rdi + r14 - 0x20], xmm13
     27b:      	vmovss	dword ptr [rdi + r14 - 0x1c], xmm14
     282:      	vmovss	dword ptr [rdi + r14 - 0x18], xmm15
     289:      	vmovss	dword ptr [rdi + r14 - 0x14], xmm6
     290:      	vmovss	dword ptr [rdi + r14 - 0x10], xmm7
     297:      	vmovss	dword ptr [rdi + r14 - 0xc], xmm8
     29e:      	vmovss	dword ptr [rdi + r14 - 0x8], xmm9
     2a5:      	vmovss	dword ptr [rdi + r14 - 0x4], xmm12
     2ac:      	vmovss	dword ptr [rdi + r14], xmm0
     2b2:      	add	r14, 0x40
     2b6:      	dec	rsi
     2b9:      	jne	0x80 <mag_mod_vec2f8_independent+0x80>
     2bf:      	vmovaps	xmm6, xmmword ptr [rsp + 0x40]
     2c5:      	vmovaps	xmm7, xmmword ptr [rsp + 0x50]
     2cb:      	vmovaps	xmm8, xmmword ptr [rsp + 0x60]
     2d1:      	vmovaps	xmm9, xmmword ptr [rsp + 0x70]
     2d7:      	vmovaps	xmm10, xmmword ptr [rsp + 0x80]
     2e0:      	vmovaps	xmm11, xmmword ptr [rsp + 0x90]
     2e9:      	vmovaps	xmm12, xmmword ptr [rsp + 0xa0]
     2f2:      	vmovaps	xmm13, xmmword ptr [rsp + 0xb0]
     2fb:      	vmovaps	xmm14, xmmword ptr [rsp + 0xc0]
     304:      	vmovaps	xmm15, xmmword ptr [rsp + 0xd0]
     30d:      	add	rsp, 0xe0
     314:      	pop	rbx
     315:      	pop	rdi
     316:      	pop	rsi
     317:      	pop	r14
     319:      	pop	r15
     31b:      	ret
0000000000000000 <mag_mod_vec2f_dependent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x68
       9:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
       f:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      15:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      1b:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      21:      	mov	rsi, rdx
      24:      	test	r8, r8
      27:      	je	0x8a <mag_mod_vec2f_dependent+0x8a>
      29:      	mov	rdi, r8
      2c:      	mov	rbx, rcx
      2f:      	add	rbx, 0xc
      33:      	vmovss	xmm6, dword ptr [rip]   # 0x3b <mag_mod_vec2f_dependent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3e800000
      3b:      	vmovss	xmm9, dword ptr [rip]   # 0x43 <mag_mod_vec2f_dependent+0x43>
		000000000000003f:  IMAGE_REL_AMD64_REL32	__real@3c800000
      43:      	mov	r14, qword ptr [rip]    # 0x4a <mag_mod_vec2f_dependent+0x4a>
		0000000000000046:  IMAGE_REL_AMD64_REL32	__imp_fmodf
      4a:      	nop	word ptr [rax + rax]
      50:      	vmovss	xmm7, dword ptr [rbx]
      54:      	vmulss	xmm0, xmm9, xmm6
      58:      	vaddss	xmm0, xmm0, dword ptr [rbx - 0x4]
      5d:      	vmovss	xmm1, dword ptr [rbx - 0xc]
      62:      	vmovss	xmm8, dword ptr [rbx - 0x8]
      67:      	call	r14
      6a:      	vmovaps	xmm6, xmm0
      6e:      	vmovaps	xmm0, xmm7
      72:      	vmovaps	xmm1, xmm8
      76:      	call	r14
      79:      	add	rbx, 0x10
      7d:      	dec	rdi
      80:      	jne	0x50 <mag_mod_vec2f_dependent+0x50>
      82:      	vinsertps	xmm0, xmm6, xmm0, 0x10 # xmm0 = xmm6[0],xmm0[0],xmm6[2,3]
      88:      	jmp	0x8e <mag_mod_vec2f_dependent+0x8e>
      8a:      	vxorps	xmm0, xmm0, xmm0
      8e:      	vmovlps	qword ptr [rsi], xmm0
      92:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      98:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      9e:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
      a4:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
      aa:      	add	rsp, 0x68
      ae:      	pop	rbx
      af:      	pop	rdi
      b0:      	pop	rsi
      b1:      	pop	r14
      b3:      	ret
0000000000000000 <mag_mod_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x50
       b:      	vmovdqa	xmmword ptr [rsp + 0x40], xmm8
      11:      	vmovdqa	xmmword ptr [rsp + 0x30], xmm7
      17:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      1d:      	test	r8, r8
      20:      	je	0x84 <mag_mod_vec2f_independent+0x84>
      22:      	mov	rsi, r8
      25:      	mov	rdi, rdx
      28:      	mov	rbx, rcx
      2b:      	add	rbx, 0x8
      2f:      	xor	r14d, r14d
      32:      	mov	r15, qword ptr [rip]    # 0x39 <mag_mod_vec2f_independent+0x39>
		0000000000000035:  IMAGE_REL_AMD64_REL32	__imp_fmodf
      39:      	nop	dword ptr [rax]
      40:      	vmovss	xmm1, dword ptr [rbx - 0x8]
      45:      	vmovss	xmm6, dword ptr [rbx - 0x4]
      4a:      	vmovd	xmm0, dword ptr [rbx]
      4e:      	vmovd	xmm7, dword ptr [rbx + 0x4]
      53:      	call	r15
      56:      	vmovdqa	xmm8, xmm0
      5a:      	vmovdqa	xmm0, xmm7
      5e:      	vmovaps	xmm1, xmm6
      62:      	call	r15
      65:      	vmovd	eax, xmm8
      69:      	vmovd	ecx, xmm0
      6d:      	shl	rcx, 0x20
      71:      	or	rax, rcx
      74:      	mov	qword ptr [rdi + 8*r14], rax
      78:      	inc	r14
      7b:      	add	rbx, 0x10
      7f:      	cmp	rsi, r14
      82:      	jne	0x40 <mag_mod_vec2f_independent+0x40>
      84:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      8a:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      90:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
      96:      	add	rsp, 0x50
      9a:      	pop	rbx
      9b:      	pop	rdi
      9c:      	pop	rsi
      9d:      	pop	r14
      9f:      	pop	r15
      a1:      	ret
0000000000000000 <mag_normalized_vec2d2_independent>:
       0:      	sub	rsp, 0x28
       4:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
       a:      	vmovapd	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0x83 <mag_normalized_vec2d2_independent+0x83>
      14:      	cmp	r8, 0x4
      18:      	jb	0x3a <mag_normalized_vec2d2_independent+0x3a>
      1a:      	mov	rax, r8
      1d:      	shl	rax, 0x5
      21:      	lea	r9, [rdx + rax]
      25:      	add	rax, rcx
      28:      	cmp	rdx, rax
      2b:      	setb	al
      2e:      	cmp	rcx, r9
      31:      	setb	r9b
      35:      	test	al, r9b
      38:      	je	0x96 <mag_normalized_vec2d2_independent+0x96>
      3a:      	xor	eax, eax
      3c:      	sub	r8, rax
      3f:      	shl	rax, 0x5
      43:      	vmovddup	xmm0, qword ptr [rip]   # xmm0 = mem[0,0]
                                                # 0x4b <mag_normalized_vec2d2_independent+0x4b>
		0000000000000047:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      4b:      	nop	dword ptr [rax + rax]
      50:      	vmovupd	ymm1, ymmword ptr [rcx + rax]
      55:      	vmulpd	ymm2, ymm1, ymm1
      59:      	vextractf128	xmm3, ymm2, 0x1
      5f:      	vhaddpd	xmm2, xmm2, xmm3
      63:      	vsqrtpd	xmm2, xmm2
      67:      	vdivpd	xmm2, xmm0, xmm2
      6b:      	vpermpd	ymm2, ymm2, 0x50        # ymm2 = ymm2[0,0,1,1]
      71:      	vmulpd	ymm1, ymm1, ymm2
      75:      	vmovupd	ymmword ptr [rdx + rax], ymm1
      7a:      	add	rax, 0x20
      7e:      	dec	r8
      81:      	jne	0x50 <mag_normalized_vec2d2_independent+0x50>
      83:      	vmovaps	xmm6, xmmword ptr [rsp]
      88:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      8e:      	add	rsp, 0x28
      92:      	vzeroupper
      95:      	ret
      96:      	mov	rax, r8
      99:      	and	rax, -0x4
      9d:      	xor	r9d, r9d
      a0:      	vbroadcastsd	ymm0, qword ptr [rip] # 0xa9 <mag_normalized_vec2d2_independent+0xa9>
		00000000000000a5:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      a9:      	mov	r10, rax
      ac:      	nop	dword ptr [rax]
      b0:      	vmovupd	ymm1, ymmword ptr [rcx + r9]
      b6:      	vmovupd	ymm2, ymmword ptr [rcx + r9 + 0x20]
      bd:      	vmovupd	ymm3, ymmword ptr [rcx + r9 + 0x40]
      c4:      	vmovupd	ymm4, ymmword ptr [rcx + r9 + 0x60]
      cb:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
      d1:      	vperm2f128	ymm6, ymm2, ymm4, 0x20 # ymm6 = ymm2[0,1],ymm4[0,1]
      d7:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
      dd:      	vperm2f128	ymm2, ymm2, ymm4, 0x31 # ymm2 = ymm2[2,3],ymm4[2,3]
      e3:      	vunpcklpd	ymm3, ymm5, ymm6 # ymm3 = ymm5[0],ymm6[0],ymm5[2],ymm6[2]
      e7:      	vunpckhpd	ymm4, ymm5, ymm6 # ymm4 = ymm5[1],ymm6[1],ymm5[3],ymm6[3]
      eb:      	vmulpd	ymm5, ymm3, ymm3
      ef:      	vmulpd	ymm6, ymm4, ymm4
      f3:      	vaddpd	ymm5, ymm5, ymm6
      f7:      	vsqrtpd	ymm5, ymm5
      fb:      	vunpcklpd	ymm6, ymm1, ymm2 # ymm6 = ymm1[0],ymm2[0],ymm1[2],ymm2[2]
      ff:      	vunpckhpd	ymm1, ymm1, ymm2 # ymm1 = ymm1[1],ymm2[1],ymm1[3],ymm2[3]
     103:      	vmulpd	ymm2, ymm6, ymm6
     107:      	vmulpd	ymm7, ymm1, ymm1
     10b:      	vaddpd	ymm2, ymm2, ymm7
     10f:      	vdivpd	ymm5, ymm0, ymm5
     113:      	vmulpd	ymm3, ymm3, ymm5
     117:      	vsqrtpd	ymm2, ymm2
     11b:      	vmulpd	ymm4, ymm4, ymm5
     11f:      	vdivpd	ymm2, ymm0, ymm2
     123:      	vmulpd	ymm5, ymm6, ymm2
     127:      	vmulpd	ymm1, ymm1, ymm2
     12b:      	vinsertf128	ymm2, ymm3, xmm5, 0x1
     131:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
     137:      	vperm2f128	ymm3, ymm3, ymm5, 0x31 # ymm3 = ymm3[2,3],ymm5[2,3]
     13d:      	vperm2f128	ymm1, ymm4, ymm1, 0x31 # ymm1 = ymm4[2,3],ymm1[2,3]
     143:      	vunpcklpd	ymm4, ymm2, ymm6 # ymm4 = ymm2[0],ymm6[0],ymm2[2],ymm6[2]
     147:      	vunpcklpd	ymm5, ymm3, ymm1 # ymm5 = ymm3[0],ymm1[0],ymm3[2],ymm1[2]
     14b:      	vunpckhpd	ymm2, ymm2, ymm6 # ymm2 = ymm2[1],ymm6[1],ymm2[3],ymm6[3]
     14f:      	vunpckhpd	ymm1, ymm3, ymm1 # ymm1 = ymm3[1],ymm1[1],ymm3[3],ymm1[3]
     153:      	vmovupd	ymmword ptr [rdx + r9 + 0x60], ymm1
     15a:      	vmovupd	ymmword ptr [rdx + r9 + 0x40], ymm5
     161:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm2
     168:      	vmovupd	ymmword ptr [rdx + r9], ymm4
     16e:      	sub	r9, -0x80
     172:      	add	r10, -0x4
     176:      	jne	0xb0 <mag_normalized_vec2d2_independent+0xb0>
     17c:      	cmp	r8, rax
     17f:      	je	0x83 <mag_normalized_vec2d2_independent+0x83>
     185:      	jmp	0x3c <mag_normalized_vec2d2_independent+0x3c>
0000000000000000 <mag_normalized_vec2d4_independent>:
       0:      	sub	rsp, 0xa8
       7:      	vmovapd	xmmword ptr [rsp + 0x90], xmm15
      10:      	vmovapd	xmmword ptr [rsp + 0x80], xmm14
      19:      	vmovapd	xmmword ptr [rsp + 0x70], xmm13
      1f:      	vmovapd	xmmword ptr [rsp + 0x60], xmm12
      25:      	vmovapd	xmmword ptr [rsp + 0x50], xmm11
      2b:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
      31:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      37:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      3d:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      43:      	vmovapd	xmmword ptr [rsp], xmm6
      48:      	test	r8, r8
      4b:      	je	0xef <mag_normalized_vec2d4_independent+0xef>
      51:      	cmp	r8, 0x4
      55:      	jb	0x7b <mag_normalized_vec2d4_independent+0x7b>
      57:      	mov	rax, r8
      5a:      	shl	rax, 0x6
      5e:      	lea	r9, [rdx + rax]
      62:      	add	rax, rcx
      65:      	cmp	rdx, rax
      68:      	setb	al
      6b:      	cmp	rcx, r9
      6e:      	setb	r9b
      72:      	test	al, r9b
      75:      	je	0x13b <mag_normalized_vec2d4_independent+0x13b>
      7b:      	xor	eax, eax
      7d:      	sub	r8, rax
      80:      	shl	rax, 0x6
      84:      	or	rax, 0x20
      88:      	vmovddup	xmm0, qword ptr [rip]   # xmm0 = mem[0,0]
                                                # 0x90 <mag_normalized_vec2d4_independent+0x90>
		000000000000008c:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      90:      	vmovupd	ymm1, ymmword ptr [rcx + rax - 0x20]
      96:      	vmovupd	ymm2, ymmword ptr [rcx + rax]
      9b:      	vmulpd	ymm3, ymm1, ymm1
      9f:      	vextractf128	xmm4, ymm3, 0x1
      a5:      	vhaddpd	xmm3, xmm3, xmm4
      a9:      	vsqrtpd	xmm3, xmm3
      ad:      	vdivpd	xmm3, xmm0, xmm3
      b1:      	vpermpd	ymm3, ymm3, 0x50        # ymm3 = ymm3[0,0,1,1]
      b7:      	vmulpd	ymm1, ymm1, ymm3
      bb:      	vmulpd	ymm3, ymm2, ymm2
      bf:      	vextractf128	xmm4, ymm3, 0x1
      c5:      	vhaddpd	xmm3, xmm3, xmm4
      c9:      	vsqrtpd	xmm3, xmm3
      cd:      	vdivpd	xmm3, xmm0, xmm3
      d1:      	vpermpd	ymm3, ymm3, 0x50        # ymm3 = ymm3[0,0,1,1]
      d7:      	vmulpd	ymm2, ymm2, ymm3
      db:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm1
      e1:      	vmovupd	ymmword ptr [rdx + rax], ymm2
      e6:      	add	rax, 0x40
      ea:      	dec	r8
      ed:      	jne	0x90 <mag_normalized_vec2d4_independent+0x90>
      ef:      	vmovaps	xmm6, xmmword ptr [rsp]
      f4:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      fa:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     100:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     106:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     10c:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     112:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     118:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     11e:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     127:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     130:      	add	rsp, 0xa8
     137:      	vzeroupper
     13a:      	ret
     13b:      	mov	rax, r8
     13e:      	and	rax, -0x4
     142:      	xor	r9d, r9d
     145:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x14e <mag_normalized_vec2d4_independent+0x14e>
		000000000000014a:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     14e:      	mov	r10, rax
     151:      	nop	word ptr cs:[rax + rax]
     160:      	vmovsd	xmm1, qword ptr [rcx + r9 + 0x80]
     16a:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + r9 + 0xc0] # xmm1 = xmm1[0],mem[0]
     174:      	vmovsd	xmm2, qword ptr [rcx + r9]
     17a:      	vmovsd	xmm3, qword ptr [rcx + r9 + 0x8]
     181:      	vmovhpd	xmm2, xmm2, qword ptr [rcx + r9 + 0x40] # xmm2 = xmm2[0],mem[0]
     188:      	vmovsd	xmm4, qword ptr [rcx + r9 + 0x88]
     192:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + r9 + 0xc8] # xmm4 = xmm4[0],mem[0]
     19c:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + r9 + 0x48] # xmm3 = xmm3[0],mem[0]
     1a3:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     1a9:      	vinsertf128	ymm2, ymm3, xmm4, 0x1
     1af:      	vmulpd	ymm3, ymm1, ymm1
     1b3:      	vmulpd	ymm4, ymm2, ymm2
     1b7:      	vaddpd	ymm3, ymm3, ymm4
     1bb:      	vsqrtpd	ymm3, ymm3
     1bf:      	vdivpd	ymm3, ymm0, ymm3
     1c3:      	vmovsd	xmm4, qword ptr [rcx + r9 + 0x10]
     1ca:      	vmovsd	xmm5, qword ptr [rcx + r9 + 0x90]
     1d4:      	vmovhpd	xmm5, xmm5, qword ptr [rcx + r9 + 0xd0] # xmm5 = xmm5[0],mem[0]
     1de:      	vmovsd	xmm6, qword ptr [rcx + r9 + 0x18]
     1e5:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + r9 + 0x50] # xmm4 = xmm4[0],mem[0]
     1ec:      	vmovsd	xmm7, qword ptr [rcx + r9 + 0x98]
     1f6:      	vmovhpd	xmm7, xmm7, qword ptr [rcx + r9 + 0xd8] # xmm7 = xmm7[0],mem[0]
     200:      	vmovhpd	xmm6, xmm6, qword ptr [rcx + r9 + 0x58] # xmm6 = xmm6[0],mem[0]
     207:      	vinsertf128	ymm4, ymm4, xmm5, 0x1
     20d:      	vinsertf128	ymm5, ymm6, xmm7, 0x1
     213:      	vmulpd	ymm6, ymm4, ymm4
     217:      	vmulpd	ymm7, ymm5, ymm5
     21b:      	vaddpd	ymm6, ymm6, ymm7
     21f:      	vsqrtpd	ymm6, ymm6
     223:      	vdivpd	ymm6, ymm0, ymm6
     227:      	vmovsd	xmm7, qword ptr [rcx + r9 + 0xa0]
     231:      	vmovhpd	xmm7, xmm7, qword ptr [rcx + r9 + 0xe0] # xmm7 = xmm7[0],mem[0]
     23b:      	vmovsd	xmm8, qword ptr [rcx + r9 + 0x20]
     242:      	vmovhpd	xmm8, xmm8, qword ptr [rcx + r9 + 0x60] # xmm8 = xmm8[0],mem[0]
     249:      	vmovsd	xmm9, qword ptr [rcx + r9 + 0xa8]
     253:      	vmovhpd	xmm9, xmm9, qword ptr [rcx + r9 + 0xe8] # xmm9 = xmm9[0],mem[0]
     25d:      	vmovsd	xmm10, qword ptr [rcx + r9 + 0x28]
     264:      	vmovhpd	xmm10, xmm10, qword ptr [rcx + r9 + 0x68] # xmm10 = xmm10[0],mem[0]
     26b:      	vinsertf128	ymm7, ymm8, xmm7, 0x1
     271:      	vinsertf128	ymm8, ymm10, xmm9, 0x1
     277:      	vmulpd	ymm9, ymm7, ymm7
     27b:      	vmulpd	ymm10, ymm8, ymm8
     280:      	vaddpd	ymm9, ymm9, ymm10
     285:      	vsqrtpd	ymm9, ymm9
     28a:      	vdivpd	ymm9, ymm0, ymm9
     28f:      	vmovsd	xmm10, qword ptr [rcx + r9 + 0xb0]
     299:      	vmovhpd	xmm10, xmm10, qword ptr [rcx + r9 + 0xf0] # xmm10 = xmm10[0],mem[0]
     2a3:      	vmovsd	xmm11, qword ptr [rcx + r9 + 0x30]
     2aa:      	vmovhpd	xmm11, xmm11, qword ptr [rcx + r9 + 0x70] # xmm11 = xmm11[0],mem[0]
     2b1:      	vmovsd	xmm12, qword ptr [rcx + r9 + 0xb8]
     2bb:      	vmovhpd	xmm12, xmm12, qword ptr [rcx + r9 + 0xf8] # xmm12 = xmm12[0],mem[0]
     2c5:      	vmovsd	xmm13, qword ptr [rcx + r9 + 0x38]
     2cc:      	vmovhpd	xmm13, xmm13, qword ptr [rcx + r9 + 0x78] # xmm13 = xmm13[0],mem[0]
     2d3:      	vinsertf128	ymm10, ymm11, xmm10, 0x1
     2d9:      	vinsertf128	ymm11, ymm13, xmm12, 0x1
     2df:      	vmulpd	ymm12, ymm10, ymm10
     2e4:      	vmulpd	ymm13, ymm11, ymm11
     2e9:      	vaddpd	ymm12, ymm12, ymm13
     2ee:      	vsqrtpd	ymm12, ymm12
     2f3:      	vdivpd	ymm12, ymm0, ymm12
     2f8:      	vmulpd	ymm13, ymm1, ymm3
     2fc:      	vmulpd	ymm2, ymm2, ymm3
     300:      	vmulpd	ymm3, ymm5, ymm6
     304:      	vmulpd	ymm4, ymm4, ymm6
     308:      	vmulpd	ymm5, ymm9, ymm7
     30c:      	vmulpd	ymm6, ymm8, ymm9
     311:      	vmulpd	ymm7, ymm11, ymm12
     316:      	vmulpd	ymm8, ymm10, ymm12
     31b:      	vunpcklpd	ymm1, ymm4, ymm3 # ymm1 = ymm4[0],ymm3[0],ymm4[2],ymm3[2]
     31f:      	vextractf128	xmm9, ymm2, 0x1
     325:      	vextractf128	xmm10, ymm13, 0x1
     32b:      	vunpcklpd	xmm11, xmm10, xmm9 # xmm11 = xmm10[0],xmm9[0]
     330:      	vblendpd	ymm1, ymm11, ymm1, 0xc  # ymm1 = ymm11[0,1],ymm1[2,3]
     336:      	vunpcklpd	ymm11, ymm8, ymm7 # ymm11 = ymm8[0],ymm7[0],ymm8[2],ymm7[2]
     33a:      	vextractf128	xmm12, ymm6, 0x1
     340:      	vextractf128	xmm14, ymm5, 0x1
     346:      	vunpcklpd	xmm15, xmm14, xmm12 # xmm15 = xmm14[0],xmm12[0]
     34b:      	vblendpd	ymm11, ymm15, ymm11, 0xc # ymm11 = ymm15[0,1],ymm11[2,3]
     351:      	vunpckhpd	ymm15, ymm4, ymm3 # ymm15 = ymm4[1],ymm3[1],ymm4[3],ymm3[3]
     355:      	vunpckhpd	xmm9, xmm10, xmm9 # xmm9 = xmm10[1],xmm9[1]
     35a:      	vblendpd	ymm9, ymm9, ymm15, 0xc  # ymm9 = ymm9[0,1],ymm15[2,3]
     360:      	vunpckhpd	ymm10, ymm8, ymm7 # ymm10 = ymm8[1],ymm7[1],ymm8[3],ymm7[3]
     364:      	vunpckhpd	xmm12, xmm14, xmm12 # xmm12 = xmm14[1],xmm12[1]
     369:      	vblendpd	ymm10, ymm12, ymm10, 0xc # ymm10 = ymm12[0,1],ymm10[2,3]
     36f:      	vinsertf128	ymm2, ymm2, xmm3, 0x1
     375:      	vinsertf128	ymm3, ymm13, xmm4, 0x1
     37b:      	vunpcklpd	ymm4, ymm3, ymm2 # ymm4 = ymm3[0],ymm2[0],ymm3[2],ymm2[2]
     37f:      	vinsertf128	ymm6, ymm6, xmm7, 0x1
     385:      	vinsertf128	ymm5, ymm5, xmm8, 0x1
     38b:      	vunpcklpd	ymm7, ymm5, ymm6 # ymm7 = ymm5[0],ymm6[0],ymm5[2],ymm6[2]
     38f:      	vunpckhpd	ymm2, ymm3, ymm2 # ymm2 = ymm3[1],ymm2[1],ymm3[3],ymm2[3]
     393:      	vunpckhpd	ymm3, ymm5, ymm6 # ymm3 = ymm5[1],ymm6[1],ymm5[3],ymm6[3]
     397:      	vmovupd	ymmword ptr [rdx + r9 + 0x60], ymm3
     39e:      	vmovupd	ymmword ptr [rdx + r9 + 0x40], ymm2
     3a5:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm7
     3ac:      	vmovupd	ymmword ptr [rdx + r9], ymm4
     3b2:      	vmovupd	ymmword ptr [rdx + r9 + 0xe0], ymm10
     3bc:      	vmovupd	ymmword ptr [rdx + r9 + 0xc0], ymm9
     3c6:      	vmovupd	ymmword ptr [rdx + r9 + 0xa0], ymm11
     3d0:      	vmovupd	ymmword ptr [rdx + r9 + 0x80], ymm1
     3da:      	add	r9, 0x100
     3e1:      	add	r10, -0x4
     3e5:      	jne	0x160 <mag_normalized_vec2d4_independent+0x160>
     3eb:      	cmp	r8, rax
     3ee:      	je	0xef <mag_normalized_vec2d4_independent+0xef>
     3f4:      	jmp	0x7d <mag_normalized_vec2d4_independent+0x7d>
0000000000000000 <mag_normalized_vec2d8_independent>:
       0:      	sub	rsp, 0xd8
       7:      	vmovapd	xmmword ptr [rsp + 0xc0], xmm15
      10:      	vmovapd	xmmword ptr [rsp + 0xb0], xmm14
      19:      	vmovapd	xmmword ptr [rsp + 0xa0], xmm13
      22:      	vmovapd	xmmword ptr [rsp + 0x90], xmm12
      2b:      	vmovapd	xmmword ptr [rsp + 0x80], xmm11
      34:      	vmovapd	xmmword ptr [rsp + 0x70], xmm10
      3a:      	vmovapd	xmmword ptr [rsp + 0x60], xmm9
      40:      	vmovapd	xmmword ptr [rsp + 0x50], xmm8
      46:      	vmovapd	xmmword ptr [rsp + 0x40], xmm7
      4c:      	vmovapd	xmmword ptr [rsp + 0x30], xmm6
      52:      	test	r8, r8
      55:      	je	0x15e <mag_normalized_vec2d8_independent+0x15e>
      5b:      	cmp	r8, 0x1
      5f:      	je	0x85 <mag_normalized_vec2d8_independent+0x85>
      61:      	mov	rax, r8
      64:      	shl	rax, 0x7
      68:      	lea	r9, [rdx + rax]
      6c:      	add	rax, rcx
      6f:      	cmp	rdx, rax
      72:      	setb	al
      75:      	cmp	rcx, r9
      78:      	setb	r9b
      7c:      	test	al, r9b
      7f:      	je	0x1b4 <mag_normalized_vec2d8_independent+0x1b4>
      85:      	xor	eax, eax
      87:      	sub	r8, rax
      8a:      	shl	rax, 0x7
      8e:      	or	rax, 0x60
      92:      	vmovddup	xmm0, qword ptr [rip]   # xmm0 = mem[0,0]
                                                # 0x9a <mag_normalized_vec2d8_independent+0x9a>
		0000000000000096:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      9a:      	nop	word ptr [rax + rax]
      a0:      	vmovupd	ymm2, ymmword ptr [rcx + rax - 0x60]
      a6:      	vmovupd	ymm1, ymmword ptr [rcx + rax - 0x40]
      ac:      	vmulpd	ymm3, ymm2, ymm2
      b0:      	vextractf128	xmm4, ymm3, 0x1
      b6:      	vhaddpd	xmm4, xmm3, xmm4
      ba:      	vmulpd	ymm3, ymm1, ymm1
      be:      	vextractf128	xmm5, ymm3, 0x1
      c4:      	vhaddpd	xmm5, xmm3, xmm5
      c8:      	vmovupd	ymm6, ymmword ptr [rcx + rax - 0x20]
      ce:      	vmovupd	ymm3, ymmword ptr [rcx + rax]
      d3:      	vmulpd	ymm7, ymm6, ymm6
      d7:      	vextractf128	xmm8, ymm7, 0x1
      dd:      	vhaddpd	xmm7, xmm7, xmm8
      e2:      	vmulpd	ymm8, ymm3, ymm3
      e6:      	vextractf128	xmm9, ymm8, 0x1
      ec:      	vhaddpd	xmm8, xmm8, xmm9
      f1:      	vsqrtpd	xmm4, xmm4
      f5:      	vdivpd	xmm4, xmm0, xmm4
      f9:      	vpermpd	ymm4, ymm4, 0x50        # ymm4 = ymm4[0,0,1,1]
      ff:      	vmulpd	ymm2, ymm2, ymm4
     103:      	vsqrtpd	xmm4, xmm5
     107:      	vdivpd	xmm4, xmm0, xmm4
     10b:      	vpermpd	ymm4, ymm4, 0x50        # ymm4 = ymm4[0,0,1,1]
     111:      	vmulpd	ymm1, ymm1, ymm4
     115:      	vsqrtpd	xmm4, xmm7
     119:      	vdivpd	xmm4, xmm0, xmm4
     11d:      	vpermpd	ymm4, ymm4, 0x50        # ymm4 = ymm4[0,0,1,1]
     123:      	vmulpd	ymm4, ymm6, ymm4
     127:      	vsqrtpd	xmm5, xmm8
     12c:      	vdivpd	xmm5, xmm0, xmm5
     130:      	vpermpd	ymm5, ymm5, 0x50        # ymm5 = ymm5[0,0,1,1]
     136:      	vmulpd	ymm3, ymm3, ymm5
     13a:      	vmovupd	ymmword ptr [rdx + rax - 0x60], ymm2
     140:      	vmovupd	ymmword ptr [rdx + rax - 0x40], ymm1
     146:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm4
     14c:      	vmovupd	ymmword ptr [rdx + rax], ymm3
     151:      	sub	rax, -0x80
     155:      	dec	r8
     158:      	jne	0xa0 <mag_normalized_vec2d8_independent+0xa0>
     15e:      	vmovaps	xmm6, xmmword ptr [rsp + 0x30]
     164:      	vmovaps	xmm7, xmmword ptr [rsp + 0x40]
     16a:      	vmovaps	xmm8, xmmword ptr [rsp + 0x50]
     170:      	vmovaps	xmm9, xmmword ptr [rsp + 0x60]
     176:      	vmovaps	xmm10, xmmword ptr [rsp + 0x70]
     17c:      	vmovaps	xmm11, xmmword ptr [rsp + 0x80]
     185:      	vmovaps	xmm12, xmmword ptr [rsp + 0x90]
     18e:      	vmovaps	xmm13, xmmword ptr [rsp + 0xa0]
     197:      	vmovaps	xmm14, xmmword ptr [rsp + 0xb0]
     1a0:      	vmovaps	xmm15, xmmword ptr [rsp + 0xc0]
     1a9:      	add	rsp, 0xd8
     1b0:      	vzeroupper
     1b3:      	ret
     1b4:      	mov	rax, r8
     1b7:      	and	rax, -0x2
     1bb:      	xor	r9d, r9d
     1be:      	mov	r10, rax
     1c1:      	nop	word ptr cs:[rax + rax]
     1d0:      	vmovsd	xmm1, qword ptr [rcx + r9]
     1d6:      	vmovsd	xmm2, qword ptr [rcx + r9 + 0x8]
     1dd:      	vmovsd	xmm3, qword ptr [rcx + r9 + 0x10]
     1e4:      	vmovsd	xmm4, qword ptr [rcx + r9 + 0x18]
     1eb:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + r9 + 0x80] # xmm1 = xmm1[0],mem[0]
     1f5:      	vmovhpd	xmm2, xmm2, qword ptr [rcx + r9 + 0x88] # xmm2 = xmm2[0],mem[0]
     1ff:      	vmulpd	xmm5, xmm1, xmm1
     203:      	vmulpd	xmm6, xmm2, xmm2
     207:      	vaddpd	xmm5, xmm5, xmm6
     20b:      	vsqrtpd	xmm5, xmm5
     20f:      	vmovddup	xmm7, qword ptr [rip]   # xmm7 = mem[0,0]
                                                # 0x217 <mag_normalized_vec2d8_independent+0x217>
		0000000000000213:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     217:      	vdivpd	xmm5, xmm7, xmm5
     21b:      	vmulpd	xmm0, xmm1, xmm5
     21f:      	vmovapd	xmmword ptr [rsp + 0x20], xmm0
     225:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + r9 + 0x90] # xmm3 = xmm3[0],mem[0]
     22f:      	vmovhpd	xmm6, xmm4, qword ptr [rcx + r9 + 0x98] # xmm6 = xmm4[0],mem[0]
     239:      	vmulpd	xmm0, xmm2, xmm5
     23d:      	vmovapd	xmmword ptr [rsp + 0x10], xmm0
     243:      	vmulpd	xmm4, xmm3, xmm3
     247:      	vmulpd	xmm5, xmm6, xmm6
     24b:      	vaddpd	xmm4, xmm4, xmm5
     24f:      	vsqrtpd	xmm4, xmm4
     253:      	vmovapd	xmm0, xmm7
     257:      	vdivpd	xmm5, xmm7, xmm4
     25b:      	vmulpd	xmm4, xmm3, xmm5
     25f:      	vmulpd	xmm1, xmm6, xmm5
     263:      	vmovapd	xmmword ptr [rsp], xmm1
     268:      	vmovsd	xmm5, qword ptr [rcx + r9 + 0x20]
     26f:      	vmovhpd	xmm5, xmm5, qword ptr [rcx + r9 + 0xa0] # xmm5 = xmm5[0],mem[0]
     279:      	vmovsd	xmm6, qword ptr [rcx + r9 + 0x28]
     280:      	vmovhpd	xmm7, xmm6, qword ptr [rcx + r9 + 0xa8] # xmm7 = xmm6[0],mem[0]
     28a:      	vmulpd	xmm6, xmm5, xmm5
     28e:      	vmulpd	xmm8, xmm7, xmm7
     292:      	vaddpd	xmm6, xmm8, xmm6
     296:      	vsqrtpd	xmm6, xmm6
     29a:      	vdivpd	xmm8, xmm0, xmm6
     29e:      	vmovapd	xmm3, xmm0
     2a2:      	vmulpd	xmm6, xmm8, xmm5
     2a6:      	vmulpd	xmm5, xmm8, xmm7
     2aa:      	vmovsd	xmm7, qword ptr [rcx + r9 + 0x30]
     2b1:      	vmovhpd	xmm7, xmm7, qword ptr [rcx + r9 + 0xb0] # xmm7 = xmm7[0],mem[0]
     2bb:      	vmovsd	xmm8, qword ptr [rcx + r9 + 0x38]
     2c2:      	vmovhpd	xmm8, xmm8, qword ptr [rcx + r9 + 0xb8] # xmm8 = xmm8[0],mem[0]
     2cc:      	vmulpd	xmm9, xmm7, xmm7
     2d0:      	vmulpd	xmm10, xmm8, xmm8
     2d5:      	vaddpd	xmm9, xmm9, xmm10
     2da:      	vsqrtpd	xmm9, xmm9
     2df:      	vdivpd	xmm9, xmm0, xmm9
     2e4:      	vmulpd	xmm7, xmm9, xmm7
     2e8:      	vmovsd	xmm10, qword ptr [rcx + r9 + 0x40]
     2ef:      	vmovhpd	xmm10, xmm10, qword ptr [rcx + r9 + 0xc0] # xmm10 = xmm10[0],mem[0]
     2f9:      	vmulpd	xmm8, xmm8, xmm9
     2fe:      	vmovsd	xmm9, qword ptr [rcx + r9 + 0x48]
     305:      	vmovhpd	xmm9, xmm9, qword ptr [rcx + r9 + 0xc8] # xmm9 = xmm9[0],mem[0]
     30f:      	vmulpd	xmm11, xmm10, xmm10
     314:      	vmulpd	xmm12, xmm9, xmm9
     319:      	vaddpd	xmm11, xmm11, xmm12
     31e:      	vsqrtpd	xmm11, xmm11
     323:      	vdivpd	xmm11, xmm0, xmm11
     328:      	vmovsd	xmm12, qword ptr [rcx + r9 + 0x50]
     32f:      	vmovhpd	xmm12, xmm12, qword ptr [rcx + r9 + 0xd0] # xmm12 = xmm12[0],mem[0]
     339:      	vmulpd	xmm10, xmm10, xmm11
     33e:      	vmovsd	xmm13, qword ptr [rcx + r9 + 0x58]
     345:      	vmovhpd	xmm13, xmm13, qword ptr [rcx + r9 + 0xd8] # xmm13 = xmm13[0],mem[0]
     34f:      	vmulpd	xmm9, xmm9, xmm11
     354:      	vmulpd	xmm11, xmm12, xmm12
     359:      	vmulpd	xmm14, xmm13, xmm13
     35e:      	vaddpd	xmm11, xmm11, xmm14
     363:      	vsqrtpd	xmm11, xmm11
     368:      	vdivpd	xmm11, xmm0, xmm11
     36d:      	vmulpd	xmm12, xmm12, xmm11
     372:      	vmulpd	xmm11, xmm13, xmm11
     377:      	vmovsd	xmm13, qword ptr [rcx + r9 + 0x60]
     37e:      	vmovhpd	xmm13, xmm13, qword ptr [rcx + r9 + 0xe0] # xmm13 = xmm13[0],mem[0]
     388:      	vmovsd	xmm14, qword ptr [rcx + r9 + 0x68]
     38f:      	vmovhpd	xmm15, xmm14, qword ptr [rcx + r9 + 0xe8] # xmm15 = xmm14[0],mem[0]
     399:      	vmulpd	xmm14, xmm13, xmm13
     39e:      	vmulpd	xmm1, xmm15, xmm15
     3a3:      	vaddpd	xmm1, xmm14, xmm1
     3a7:      	vsqrtpd	xmm1, xmm1
     3ab:      	vdivpd	xmm1, xmm0, xmm1
     3af:      	vmulpd	xmm14, xmm13, xmm1
     3b3:      	vmulpd	xmm13, xmm15, xmm1
     3b7:      	vmovsd	xmm1, qword ptr [rcx + r9 + 0x70]
     3be:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + r9 + 0xf0] # xmm1 = xmm1[0],mem[0]
     3c8:      	vmovsd	xmm15, qword ptr [rcx + r9 + 0x78]
     3cf:      	vmovhpd	xmm15, xmm15, qword ptr [rcx + r9 + 0xf8] # xmm15 = xmm15[0],mem[0]
     3d9:      	vmulpd	xmm0, xmm1, xmm1
     3dd:      	vmulpd	xmm2, xmm15, xmm15
     3e2:      	vaddpd	xmm0, xmm0, xmm2
     3e6:      	vsqrtpd	xmm0, xmm0
     3ea:      	vdivpd	xmm0, xmm3, xmm0
     3ee:      	vmulpd	xmm1, xmm1, xmm0
     3f2:      	vmulpd	xmm3, xmm15, xmm0
     3f6:      	vmovapd	xmm15, xmmword ptr [rsp + 0x20]
     3fc:      	vmovapd	xmm0, xmmword ptr [rsp + 0x10]
     402:      	vunpcklpd	xmm2, xmm15, xmm0 # xmm2 = xmm15[0],xmm0[0]
     406:      	vmovupd	xmmword ptr [rdx + r9], xmm2
     40c:      	vmovlpd	qword ptr [rdx + r9 + 0x10], xmm4
     413:      	vunpckhpd	xmm2, xmm0, xmm4 # xmm2 = xmm0[1],xmm4[1]
     417:      	vmovupd	xmmword ptr [rdx + r9 + 0x88], xmm2
     421:      	vmovapd	xmm0, xmmword ptr [rsp]
     426:      	vunpcklpd	xmm2, xmm0, xmm6 # xmm2 = xmm0[0],xmm6[0]
     42a:      	vmovupd	xmmword ptr [rdx + r9 + 0x18], xmm2
     431:      	vunpckhpd	xmm2, xmm0, xmm6 # xmm2 = xmm0[1],xmm6[1]
     435:      	vmovupd	xmmword ptr [rdx + r9 + 0x98], xmm2
     43f:      	vunpcklpd	xmm2, xmm5, xmm7 # xmm2 = xmm5[0],xmm7[0]
     443:      	vmovupd	xmmword ptr [rdx + r9 + 0x28], xmm2
     44a:      	vunpckhpd	xmm2, xmm5, xmm7 # xmm2 = xmm5[1],xmm7[1]
     44e:      	vmovupd	xmmword ptr [rdx + r9 + 0xa8], xmm2
     458:      	vunpcklpd	xmm2, xmm8, xmm10 # xmm2 = xmm8[0],xmm10[0]
     45d:      	vmovupd	xmmword ptr [rdx + r9 + 0x38], xmm2
     464:      	vunpckhpd	xmm2, xmm8, xmm10 # xmm2 = xmm8[1],xmm10[1]
     469:      	vmovupd	xmmword ptr [rdx + r9 + 0xb8], xmm2
     473:      	vunpcklpd	xmm2, xmm9, xmm12 # xmm2 = xmm9[0],xmm12[0]
     478:      	vmovupd	xmmword ptr [rdx + r9 + 0x48], xmm2
     47f:      	vunpckhpd	xmm2, xmm9, xmm12 # xmm2 = xmm9[1],xmm12[1]
     484:      	vmovupd	xmmword ptr [rdx + r9 + 0xc8], xmm2
     48e:      	vunpcklpd	xmm2, xmm11, xmm14 # xmm2 = xmm11[0],xmm14[0]
     493:      	vmovupd	xmmword ptr [rdx + r9 + 0x58], xmm2
     49a:      	vunpckhpd	xmm2, xmm11, xmm14 # xmm2 = xmm11[1],xmm14[1]
     49f:      	vmovupd	xmmword ptr [rdx + r9 + 0xd8], xmm2
     4a9:      	vunpcklpd	xmm2, xmm13, xmm1 # xmm2 = xmm13[0],xmm1[0]
     4ad:      	vmovupd	xmmword ptr [rdx + r9 + 0x68], xmm2
     4b4:      	vunpckhpd	xmm1, xmm13, xmm1 # xmm1 = xmm13[1],xmm1[1]
     4b8:      	vmovupd	xmmword ptr [rdx + r9 + 0xe8], xmm1
     4c2:      	vblendpd	xmm1, xmm15, xmm3, 0x1  # xmm1 = xmm3[0],xmm15[1]
     4c8:      	vmovupd	xmmword ptr [rdx + r9 + 0x78], xmm1
     4cf:      	vmovhpd	qword ptr [rdx + r9 + 0xf8], xmm3
     4d9:      	add	r9, 0x100
     4e0:      	add	r10, -0x2
     4e4:      	jne	0x1d0 <mag_normalized_vec2d8_independent+0x1d0>
     4ea:      	cmp	r8, rax
     4ed:      	je	0x15e <mag_normalized_vec2d8_independent+0x15e>
     4f3:      	jmp	0x87 <mag_normalized_vec2d8_independent+0x87>
0000000000000000 <mag_normalized_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <mag_normalized_vec2d_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x36 <mag_normalized_vec2d_dependent+0x36>
       b:      	vmovsd	xmm3, qword ptr [rip]   # 0x13 <mag_normalized_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xca <mag_normalized_vec2d_dependent+0xca>
      1f:      	jmp	0xf9 <mag_normalized_vec2d_dependent+0xf9>
      24:      	vxorps	xmm1, xmm1, xmm1
      28:      	vxorps	xmm0, xmm0, xmm0
      2c:      	vmovsd	qword ptr [rdx], xmm1
      30:      	vmovsd	qword ptr [rdx + 0x8], xmm0
      35:      	ret
      36:      	mov	r9, r8
      39:      	and	r9, -0x2
      3d:      	lea	r10, [rcx + 0x18]
      41:      	vmovsd	xmm1, qword ptr [rip]   # 0x49 <mag_normalized_vec2d_dependent+0x49>
		0000000000000045:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      49:      	xor	eax, eax
      4b:      	vmovsd	xmm3, qword ptr [rip]   # 0x53 <mag_normalized_vec2d_dependent+0x53>
		000000000000004f:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      53:      	vmovsd	xmm4, qword ptr [rip]   # 0x5b <mag_normalized_vec2d_dependent+0x5b>
		0000000000000057:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      5b:      	nop	dword ptr [rax + rax]
      60:      	vmulsd	xmm0, xmm1, xmm3
      64:      	vaddsd	xmm1, xmm0, qword ptr [r10 - 0x18]
      6a:      	vmulsd	xmm2, xmm1, xmm1
      6e:      	vmovsd	xmm5, qword ptr [r10 - 0x10]
      74:      	vmovsd	xmm0, qword ptr [r10]
      79:      	vmulsd	xmm5, xmm5, xmm5
      7d:      	vaddsd	xmm2, xmm2, xmm5
      81:      	vsqrtsd	xmm2, xmm2, xmm2
      85:      	vdivsd	xmm2, xmm4, xmm2
      89:      	vmulsd	xmm1, xmm1, xmm2
      8d:      	vmulsd	xmm1, xmm1, xmm3
      91:      	vaddsd	xmm1, xmm1, qword ptr [r10 - 0x8]
      97:      	vmulsd	xmm2, xmm1, xmm1
      9b:      	vmulsd	xmm5, xmm0, xmm0
      9f:      	vaddsd	xmm2, xmm2, xmm5
      a3:      	vsqrtsd	xmm2, xmm2, xmm2
      a7:      	vdivsd	xmm2, xmm4, xmm2
      ab:      	vmulsd	xmm1, xmm1, xmm2
      af:      	add	rax, 0x2
      b3:      	add	r10, 0x20
      b7:      	cmp	r9, rax
      ba:      	jne	0x60 <mag_normalized_vec2d_dependent+0x60>
      bc:      	vmulsd	xmm3, xmm1, qword ptr [rip] # 0xc4 <mag_normalized_vec2d_dependent+0xc4>
		00000000000000c0:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      c4:      	test	r8b, 0x1
      c8:      	je	0xf9 <mag_normalized_vec2d_dependent+0xf9>
      ca:      	shl	rax, 0x4
      ce:      	vaddsd	xmm1, xmm3, qword ptr [rcx + rax]
      d3:      	vmovsd	xmm0, qword ptr [rcx + rax + 0x8]
      d9:      	vmulsd	xmm2, xmm1, xmm1
      dd:      	vmulsd	xmm3, xmm0, xmm0
      e1:      	vaddsd	xmm2, xmm2, xmm3
      e5:      	vsqrtsd	xmm2, xmm2, xmm2
      e9:      	vmovsd	xmm3, qword ptr [rip]   # 0xf1 <mag_normalized_vec2d_dependent+0xf1>
		00000000000000ed:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      f1:      	vdivsd	xmm2, xmm3, xmm2
      f5:      	vmulsd	xmm1, xmm1, xmm2
      f9:      	vmulsd	xmm0, xmm0, xmm2
      fd:      	vmovsd	qword ptr [rdx], xmm1
     101:      	vmovsd	qword ptr [rdx + 0x8], xmm0
     106:      	ret
0000000000000000 <mag_normalized_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0x1a0 <mag_normalized_vec2d_independent+0x1a0>
       9:      	cmp	r8, 0x4
       d:      	jb	0x33 <mag_normalized_vec2d_independent+0x33>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x4
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0xff <mag_normalized_vec2d_independent+0xff>
      33:      	xor	eax, eax
      35:      	mov	r9, rax
      38:      	or	r9, 0x1
      3c:      	test	r8b, 0x1
      40:      	je	0x78 <mag_normalized_vec2d_independent+0x78>
      42:      	shl	rax, 0x4
      46:      	vmovupd	xmm0, xmmword ptr [rcx + rax]
      4b:      	vmulpd	xmm1, xmm0, xmm0
      4f:      	vshufpd	xmm2, xmm1, xmm1, 0x1   # xmm2 = xmm1[1,0]
      54:      	vaddsd	xmm1, xmm1, xmm2
      58:      	vsqrtsd	xmm1, xmm1, xmm1
      5c:      	vmovsd	xmm2, qword ptr [rip]   # 0x64 <mag_normalized_vec2d_independent+0x64>
		0000000000000060:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      64:      	vdivsd	xmm1, xmm2, xmm1
      68:      	vmovddup	xmm1, xmm1              # xmm1 = xmm1[0,0]
      6c:      	vmulpd	xmm0, xmm0, xmm1
      70:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      75:      	mov	rax, r9
      78:      	cmp	r8, r9
      7b:      	je	0x1a0 <mag_normalized_vec2d_independent+0x1a0>
      81:      	sub	r8, rax
      84:      	shl	rax, 0x4
      88:      	add	rax, 0x10
      8c:      	vmovsd	xmm0, qword ptr [rip]   # 0x94 <mag_normalized_vec2d_independent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      94:      	nop	word ptr cs:[rax + rax]
      a0:      	vmovupd	xmm1, xmmword ptr [rcx + rax - 0x10]
      a6:      	vmulpd	xmm2, xmm1, xmm1
      aa:      	vshufpd	xmm3, xmm2, xmm2, 0x1   # xmm3 = xmm2[1,0]
      af:      	vaddsd	xmm2, xmm2, xmm3
      b3:      	vsqrtsd	xmm2, xmm2, xmm2
      b7:      	vdivsd	xmm2, xmm0, xmm2
      bb:      	vmovddup	xmm2, xmm2              # xmm2 = xmm2[0,0]
      bf:      	vmulpd	xmm1, xmm1, xmm2
      c3:      	vmovupd	xmmword ptr [rdx + rax - 0x10], xmm1
      c9:      	vmovupd	xmm1, xmmword ptr [rcx + rax]
      ce:      	vmulpd	xmm2, xmm1, xmm1
      d2:      	vshufpd	xmm3, xmm2, xmm2, 0x1   # xmm3 = xmm2[1,0]
      d7:      	vaddsd	xmm2, xmm2, xmm3
      db:      	vsqrtsd	xmm2, xmm2, xmm2
      df:      	vdivsd	xmm2, xmm0, xmm2
      e3:      	vmovddup	xmm2, xmm2              # xmm2 = xmm2[0,0]
      e7:      	vmulpd	xmm1, xmm1, xmm2
      eb:      	vmovupd	xmmword ptr [rdx + rax], xmm1
      f0:      	add	rax, 0x20
      f4:      	add	r8, -0x2
      f8:      	jne	0xa0 <mag_normalized_vec2d_independent+0xa0>
      fa:      	jmp	0x1a0 <mag_normalized_vec2d_independent+0x1a0>
      ff:      	mov	rax, r8
     102:      	and	rax, -0x4
     106:      	xor	r9d, r9d
     109:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x112 <mag_normalized_vec2d_independent+0x112>
		000000000000010e:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     112:      	mov	r10, rax
     115:      	nop	word ptr cs:[rax + rax]
     120:      	vmovupd	ymm1, ymmword ptr [rcx + r9]
     126:      	vmovupd	ymm2, ymmword ptr [rcx + r9 + 0x20]
     12d:      	vperm2f128	ymm3, ymm1, ymm2, 0x31 # ymm3 = ymm1[2,3],ymm2[2,3]
     133:      	vperm2f128	ymm1, ymm1, ymm2, 0x20 # ymm1 = ymm1[0,1],ymm2[0,1]
     139:      	vunpcklpd	ymm2, ymm1, ymm3 # ymm2 = ymm1[0],ymm3[0],ymm1[2],ymm3[2]
     13d:      	vunpckhpd	ymm1, ymm1, ymm3 # ymm1 = ymm1[1],ymm3[1],ymm1[3],ymm3[3]
     141:      	vmulpd	ymm3, ymm2, ymm2
     145:      	vmulpd	ymm4, ymm1, ymm1
     149:      	vaddpd	ymm3, ymm3, ymm4
     14d:      	vsqrtpd	ymm3, ymm3
     151:      	vdivpd	ymm3, ymm0, ymm3
     155:      	vmulpd	ymm2, ymm2, ymm3
     159:      	vmulpd	ymm1, ymm1, ymm3
     15d:      	vpermpd	ymm3, ymm1, 0x60        # ymm3 = ymm1[0,0,2,1]
     163:      	vpermpd	ymm4, ymm2, 0xd4        # ymm4 = ymm2[0,1,1,3]
     169:      	vblendpd	ymm3, ymm4, ymm3, 0xa   # ymm3 = ymm4[0],ymm3[1],ymm4[2],ymm3[3]
     16f:      	vpermpd	ymm1, ymm1, 0xe6        # ymm1 = ymm1[2,1,2,3]
     175:      	vpermpd	ymm2, ymm2, 0xe6        # ymm2 = ymm2[2,1,2,3]
     17b:      	vshufpd	ymm1, ymm2, ymm1, 0xc   # ymm1 = ymm2[0],ymm1[0],ymm2[3],ymm1[3]
     180:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm1
     187:      	vmovupd	ymmword ptr [rdx + r9], ymm3
     18d:      	add	r9, 0x40
     191:      	add	r10, -0x4
     195:      	jne	0x120 <mag_normalized_vec2d_independent+0x120>
     197:      	cmp	r8, rax
     19a:      	jne	0x35 <mag_normalized_vec2d_independent+0x35>
     1a0:      	vzeroupper
     1a3:      	ret
0000000000000000 <mag_normalized_vec2f4_independent>:
       0:      	sub	rsp, 0xa8
       7:      	vmovaps	xmmword ptr [rsp + 0x90], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0x80], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0x70], xmm13
      1f:      	vmovaps	xmmword ptr [rsp + 0x60], xmm12
      25:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
      2b:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      31:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      37:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      3d:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      43:      	vmovaps	xmmword ptr [rsp], xmm6
      48:      	test	r8, r8
      4b:      	je	0xe1 <mag_normalized_vec2f4_independent+0xe1>
      51:      	cmp	r8, 0x4
      55:      	jb	0x7b <mag_normalized_vec2f4_independent+0x7b>
      57:      	mov	rax, r8
      5a:      	shl	rax, 0x5
      5e:      	lea	r9, [rdx + rax]
      62:      	add	rax, rcx
      65:      	cmp	rdx, rax
      68:      	setb	al
      6b:      	cmp	rcx, r9
      6e:      	setb	r9b
      72:      	test	al, r9b
      75:      	je	0x12d <mag_normalized_vec2f4_independent+0x12d>
      7b:      	xor	eax, eax
      7d:      	sub	r8, rax
      80:      	shl	rax, 0x5
      84:      	vbroadcastss	xmm0, dword ptr [rip] # 0x8d <mag_normalized_vec2f4_independent+0x8d>
		0000000000000089:  IMAGE_REL_AMD64_REL32	__real@3f800000
      8d:      	vmovaps	ymm1, ymmword ptr [rip] # 0x95 <mag_normalized_vec2f4_independent+0x95>
		0000000000000091:  IMAGE_REL_AMD64_REL32	__ymm@0000000300000003000000020000000200000001000000010000000000000000
      95:      	nop	word ptr cs:[rax + rax]
      a0:      	vmovups	xmm2, xmmword ptr [rcx + rax]
      a5:      	vmovups	xmm3, xmmword ptr [rcx + rax + 0x10]
      ab:      	vshufps	xmm4, xmm2, xmm3, 0x88  # xmm4 = xmm2[0,2],xmm3[0,2]
      b0:      	vshufps	xmm2, xmm2, xmm3, 0xdd  # xmm2 = xmm2[1,3],xmm3[1,3]
      b5:      	vmulps	xmm3, xmm4, xmm4
      b9:      	vmulps	xmm2, xmm2, xmm2
      bd:      	vaddps	xmm2, xmm3, xmm2
      c1:      	vsqrtps	xmm2, xmm2
      c5:      	vdivps	xmm2, xmm0, xmm2
      c9:      	vpermps	ymm2, ymm1, ymm2
      ce:      	vmulps	ymm2, ymm2, ymmword ptr [rcx + rax]
      d3:      	vmovups	ymmword ptr [rdx + rax], ymm2
      d8:      	add	rax, 0x20
      dc:      	dec	r8
      df:      	jne	0xa0 <mag_normalized_vec2f4_independent+0xa0>
      e1:      	vmovaps	xmm6, xmmword ptr [rsp]
      e6:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      ec:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      f2:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      f8:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      fe:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     104:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     10a:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     110:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     119:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     122:      	add	rsp, 0xa8
     129:      	vzeroupper
     12c:      	ret
     12d:      	mov	rax, r8
     130:      	and	rax, -0x4
     134:      	xor	r9d, r9d
     137:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x140 <mag_normalized_vec2f4_independent+0x140>
		000000000000013c:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     140:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x149 <mag_normalized_vec2f4_independent+0x149>
		0000000000000145:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     149:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x152 <mag_normalized_vec2f4_independent+0x152>
		000000000000014e:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     152:      	vbroadcastsd	ymm4, qword ptr [rip] # 0x15b <mag_normalized_vec2f4_independent+0x15b>
		0000000000000157:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     15b:      	mov	r10, rax
     15e:      	nop
     160:      	vmovups	ymm5, ymmword ptr [rcx + r9]
     166:      	vmovups	ymm6, ymmword ptr [rcx + r9 + 0x20]
     16d:      	vmovups	ymm7, ymmword ptr [rcx + r9 + 0x40]
     174:      	vmovups	ymm8, ymmword ptr [rcx + r9 + 0x60]
     17b:      	vperm2f128	ymm9, ymm5, ymm7, 0x20 # ymm9 = ymm5[0,1],ymm7[0,1]
     181:      	vperm2f128	ymm10, ymm6, ymm8, 0x20 # ymm10 = ymm6[0,1],ymm8[0,1]
     187:      	vperm2f128	ymm5, ymm5, ymm7, 0x31 # ymm5 = ymm5[2,3],ymm7[2,3]
     18d:      	vperm2f128	ymm6, ymm6, ymm8, 0x31 # ymm6 = ymm6[2,3],ymm8[2,3]
     193:      	vunpcklpd	ymm7, ymm9, ymm10 # ymm7 = ymm9[0],ymm10[0],ymm9[2],ymm10[2]
     198:      	vunpcklpd	ymm11, ymm5, ymm6 # ymm11 = ymm5[0],ymm6[0],ymm5[2],ymm6[2]
     19c:      	vunpckhpd	ymm8, ymm9, ymm10 # ymm8 = ymm9[1],ymm10[1],ymm9[3],ymm10[3]
     1a1:      	vunpckhpd	ymm9, ymm5, ymm6 # ymm9 = ymm5[1],ymm6[1],ymm5[3],ymm6[3]
     1a5:      	vextractf128	xmm5, ymm7, 0x1
     1ab:      	vshufps	xmm6, xmm7, xmm5, 0x88  # xmm6 = xmm7[0,2],xmm5[0,2]
     1b0:      	vshufps	xmm7, xmm7, xmm5, 0xdd  # xmm7 = xmm7[1,3],xmm5[1,3]
     1b5:      	vmulps	xmm5, xmm6, xmm6
     1b9:      	vmulps	xmm10, xmm7, xmm7
     1bd:      	vaddps	xmm5, xmm10, xmm5
     1c1:      	vsqrtps	xmm5, xmm5
     1c5:      	vbroadcastss	xmm3, dword ptr [rip] # 0x1ce <mag_normalized_vec2f4_independent+0x1ce>
		00000000000001ca:  IMAGE_REL_AMD64_REL32	__real@3f800000
     1ce:      	vdivps	xmm10, xmm3, xmm5
     1d2:      	vmulps	xmm5, xmm10, xmm6
     1d6:      	vmulps	xmm6, xmm10, xmm7
     1da:      	vextractf128	xmm7, ymm8, 0x1
     1e0:      	vshufps	xmm10, xmm8, xmm7, 0x88 # xmm10 = xmm8[0,2],xmm7[0,2]
     1e5:      	vshufps	xmm8, xmm8, xmm7, 0xdd  # xmm8 = xmm8[1,3],xmm7[1,3]
     1ea:      	vmulps	xmm7, xmm10, xmm10
     1ef:      	vmulps	xmm12, xmm8, xmm8
     1f4:      	vaddps	xmm7, xmm12, xmm7
     1f8:      	vsqrtps	xmm7, xmm7
     1fc:      	vdivps	xmm12, xmm3, xmm7
     200:      	vmulps	xmm7, xmm12, xmm10
     205:      	vmulps	xmm8, xmm12, xmm8
     20a:      	vextractf128	xmm10, ymm11, 0x1
     210:      	vshufps	xmm12, xmm11, xmm10, 0x88 # xmm12 = xmm11[0,2],xmm10[0,2]
     216:      	vshufps	xmm10, xmm11, xmm10, 0xdd # xmm10 = xmm11[1,3],xmm10[1,3]
     21c:      	vmulps	xmm11, xmm12, xmm12
     221:      	vmulps	xmm13, xmm10, xmm10
     226:      	vaddps	xmm11, xmm11, xmm13
     22b:      	vsqrtps	xmm11, xmm11
     230:      	vdivps	xmm11, xmm3, xmm11
     235:      	vmulps	xmm12, xmm11, xmm12
     23a:      	vmulps	xmm10, xmm11, xmm10
     23f:      	vextractf128	xmm11, ymm9, 0x1
     245:      	vshufps	xmm13, xmm9, xmm11, 0x88 # xmm13 = xmm9[0,2],xmm11[0,2]
     24b:      	vshufps	xmm9, xmm9, xmm11, 0xdd # xmm9 = xmm9[1,3],xmm11[1,3]
     251:      	vmulps	xmm11, xmm13, xmm13
     256:      	vmulps	xmm14, xmm9, xmm9
     25b:      	vaddps	xmm11, xmm11, xmm14
     260:      	vsqrtps	xmm11, xmm11
     265:      	vdivps	xmm11, xmm3, xmm11
     26a:      	vmulps	xmm13, xmm11, xmm13
     26f:      	vmulps	xmm11, xmm11, xmm9
     274:      	vinsertf128	ymm9, ymm5, xmm6, 0x1
     27a:      	vinsertf128	ymm14, ymm7, xmm8, 0x1
     280:      	vinsertf128	ymm10, ymm12, xmm10, 0x1
     286:      	vinsertf128	ymm11, ymm13, xmm11, 0x1
     28c:      	vpermps	ymm12, ymm0, ymm11
     291:      	vpermps	ymm13, ymm0, ymm10
     296:      	vblendps	ymm12, ymm13, ymm12, 0xc0 # ymm12 = ymm13[0,1,2,3,4,5],ymm12[6,7]
     29c:      	vunpcklps	xmm13, xmm5, xmm6 # xmm13 = xmm5[0],xmm6[0],xmm5[1],xmm6[1]
     2a0:      	vpermps	ymm15, ymm0, ymm14
     2a5:      	vblendps	xmm13, xmm15, xmm13, 0x3 # xmm13 = xmm13[0,1],xmm15[2,3]
     2ab:      	vblendps	ymm12, ymm13, ymm12, 0xf0 # ymm12 = ymm13[0,1,2,3],ymm12[4,5,6,7]
     2b1:      	vpermps	ymm13, ymm1, ymm11
     2b6:      	vpermps	ymm15, ymm1, ymm10
     2bb:      	vblendps	ymm13, ymm15, ymm13, 0xc0 # ymm13 = ymm15[0,1,2,3,4,5],ymm13[6,7]
     2c1:      	vunpcklps	xmm15, xmm7, xmm8 # xmm15 = xmm7[0],xmm8[0],xmm7[1],xmm8[1]
     2c6:      	vpermps	ymm3, ymm1, ymm9
     2cb:      	vblendps	xmm3, xmm15, xmm3, 0x3  # xmm3 = xmm3[0,1],xmm15[2,3]
     2d1:      	vblendps	ymm3, ymm3, ymm13, 0xf0 # ymm3 = ymm3[0,1,2,3],ymm13[4,5,6,7]
     2d7:      	vpermps	ymm13, ymm2, ymm11
     2dc:      	vpermps	ymm15, ymm2, ymm10
     2e1:      	vblendps	ymm13, ymm15, ymm13, 0xc0 # ymm13 = ymm15[0,1,2,3,4,5],ymm13[6,7]
     2e7:      	vunpckhps	xmm5, xmm5, xmm6 # xmm5 = xmm5[2],xmm6[2],xmm5[3],xmm6[3]
     2eb:      	vpermps	ymm6, ymm2, ymm14
     2f0:      	vblendps	xmm5, xmm6, xmm5, 0x3   # xmm5 = xmm5[0,1],xmm6[2,3]
     2f6:      	vblendps	ymm5, ymm5, ymm13, 0xf0 # ymm5 = ymm5[0,1,2,3],ymm13[4,5,6,7]
     2fc:      	vpermps	ymm6, ymm4, ymm11
     301:      	vpermps	ymm10, ymm4, ymm10
     306:      	vblendps	ymm6, ymm10, ymm6, 0xc0 # ymm6 = ymm10[0,1,2,3,4,5],ymm6[6,7]
     30c:      	vunpckhps	xmm7, xmm7, xmm8 # xmm7 = xmm7[2],xmm8[2],xmm7[3],xmm8[3]
     311:      	vpermps	ymm8, ymm4, ymm9
     316:      	vblendps	xmm7, xmm7, xmm8, 0x3   # xmm7 = xmm8[0,1],xmm7[2,3]
     31c:      	vblendps	ymm6, ymm7, ymm6, 0xf0  # ymm6 = ymm7[0,1,2,3],ymm6[4,5,6,7]
     322:      	vmovups	ymmword ptr [rdx + r9 + 0x60], ymm6
     329:      	vmovups	ymmword ptr [rdx + r9 + 0x40], ymm5
     330:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm3
     337:      	vmovups	ymmword ptr [rdx + r9], ymm12
     33d:      	sub	r9, -0x80
     341:      	add	r10, -0x4
     345:      	jne	0x160 <mag_normalized_vec2f4_independent+0x160>
     34b:      	cmp	r8, rax
     34e:      	je	0xe1 <mag_normalized_vec2f4_independent+0xe1>
     354:      	jmp	0x7d <mag_normalized_vec2f4_independent+0x7d>
0000000000000000 <mag_normalized_vec2f8_independent>:
       0:      	sub	rsp, 0xd8
       7:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm13
      22:      	vmovaps	xmmword ptr [rsp + 0x90], xmm12
      2b:      	vmovaps	xmmword ptr [rsp + 0x80], xmm11
      34:      	vmovaps	xmmword ptr [rsp + 0x70], xmm10
      3a:      	vmovaps	xmmword ptr [rsp + 0x60], xmm9
      40:      	vmovaps	xmmword ptr [rsp + 0x50], xmm8
      46:      	vmovaps	xmmword ptr [rsp + 0x40], xmm7
      4c:      	vmovaps	xmmword ptr [rsp + 0x30], xmm6
      52:      	test	r8, r8
      55:      	je	0x12c <mag_normalized_vec2f8_independent+0x12c>
      5b:      	cmp	r8, 0x4
      5f:      	jb	0x85 <mag_normalized_vec2f8_independent+0x85>
      61:      	mov	rax, r8
      64:      	shl	rax, 0x6
      68:      	lea	r9, [rdx + rax]
      6c:      	add	rax, rcx
      6f:      	cmp	rdx, rax
      72:      	setb	al
      75:      	cmp	rcx, r9
      78:      	setb	r9b
      7c:      	test	al, r9b
      7f:      	je	0x182 <mag_normalized_vec2f8_independent+0x182>
      85:      	xor	eax, eax
      87:      	sub	r8, rax
      8a:      	shl	rax, 0x6
      8e:      	or	rax, 0x20
      92:      	vbroadcastss	xmm0, dword ptr [rip] # 0x9b <mag_normalized_vec2f8_independent+0x9b>
		0000000000000097:  IMAGE_REL_AMD64_REL32	__real@3f800000
      9b:      	vmovaps	ymm1, ymmword ptr [rip] # 0xa3 <mag_normalized_vec2f8_independent+0xa3>
		000000000000009f:  IMAGE_REL_AMD64_REL32	__ymm@0000000300000003000000020000000200000001000000010000000000000000
      a3:      	nop	word ptr cs:[rax + rax]
      b0:      	vmovups	xmm2, xmmword ptr [rcx + rax - 0x20]
      b6:      	vmovups	xmm3, xmmword ptr [rcx + rax - 0x10]
      bc:      	vmovups	xmm4, xmmword ptr [rcx + rax]
      c1:      	vmovups	xmm5, xmmword ptr [rcx + rax + 0x10]
      c7:      	vshufps	xmm6, xmm2, xmm3, 0x88  # xmm6 = xmm2[0,2],xmm3[0,2]
      cc:      	vshufps	xmm2, xmm2, xmm3, 0xdd  # xmm2 = xmm2[1,3],xmm3[1,3]
      d1:      	vmulps	xmm3, xmm6, xmm6
      d5:      	vmulps	xmm2, xmm2, xmm2
      d9:      	vaddps	xmm2, xmm3, xmm2
      dd:      	vsqrtps	xmm2, xmm2
      e1:      	vdivps	xmm2, xmm0, xmm2
      e5:      	vpermps	ymm2, ymm1, ymm2
      ea:      	vmulps	ymm2, ymm2, ymmword ptr [rcx + rax - 0x20]
      f0:      	vshufps	xmm3, xmm4, xmm5, 0x88  # xmm3 = xmm4[0,2],xmm5[0,2]
      f5:      	vshufps	xmm4, xmm4, xmm5, 0xdd  # xmm4 = xmm4[1,3],xmm5[1,3]
      fa:      	vmulps	xmm3, xmm3, xmm3
      fe:      	vmulps	xmm4, xmm4, xmm4
     102:      	vaddps	xmm3, xmm3, xmm4
     106:      	vsqrtps	xmm3, xmm3
     10a:      	vdivps	xmm3, xmm0, xmm3
     10e:      	vpermps	ymm3, ymm1, ymm3
     113:      	vmulps	ymm3, ymm3, ymmword ptr [rcx + rax]
     118:      	vmovups	ymmword ptr [rdx + rax - 0x20], ymm2
     11e:      	vmovups	ymmword ptr [rdx + rax], ymm3
     123:      	add	rax, 0x40
     127:      	dec	r8
     12a:      	jne	0xb0 <mag_normalized_vec2f8_independent+0xb0>
     12c:      	vmovaps	xmm6, xmmword ptr [rsp + 0x30]
     132:      	vmovaps	xmm7, xmmword ptr [rsp + 0x40]
     138:      	vmovaps	xmm8, xmmword ptr [rsp + 0x50]
     13e:      	vmovaps	xmm9, xmmword ptr [rsp + 0x60]
     144:      	vmovaps	xmm10, xmmword ptr [rsp + 0x70]
     14a:      	vmovaps	xmm11, xmmword ptr [rsp + 0x80]
     153:      	vmovaps	xmm12, xmmword ptr [rsp + 0x90]
     15c:      	vmovaps	xmm13, xmmword ptr [rsp + 0xa0]
     165:      	vmovaps	xmm14, xmmword ptr [rsp + 0xb0]
     16e:      	vmovaps	xmm15, xmmword ptr [rsp + 0xc0]
     177:      	add	rsp, 0xd8
     17e:      	vzeroupper
     181:      	ret
     182:      	mov	rax, r8
     185:      	and	rax, -0x4
     189:      	xor	r9d, r9d
     18c:      	mov	r10, rax
     18f:      	nop
     190:      	vmovsd	xmm0, qword ptr [rcx + r9 + 0xc0]
     19a:      	vmovsd	xmm1, qword ptr [rcx + r9 + 0x80]
     1a4:      	vmovlhps	xmm0, xmm1, xmm0        # xmm0 = xmm1[0],xmm0[0]
     1a8:      	vmovsd	xmm1, qword ptr [rcx + r9 + 0x40]
     1af:      	vmovsd	xmm2, qword ptr [rcx + r9]
     1b5:      	vmovlhps	xmm1, xmm2, xmm1        # xmm1 = xmm2[0],xmm1[0]
     1b9:      	vshufps	xmm2, xmm1, xmm0, 0x88  # xmm2 = xmm1[0,2],xmm0[0,2]
     1be:      	vshufps	xmm0, xmm1, xmm0, 0xdd  # xmm0 = xmm1[1,3],xmm0[1,3]
     1c3:      	vmulps	xmm1, xmm2, xmm2
     1c7:      	vmulps	xmm3, xmm0, xmm0
     1cb:      	vaddps	xmm1, xmm1, xmm3
     1cf:      	vsqrtps	xmm1, xmm1
     1d3:      	vbroadcastss	xmm6, dword ptr [rip] # 0x1dc <mag_normalized_vec2f8_independent+0x1dc>
		00000000000001d8:  IMAGE_REL_AMD64_REL32	__real@3f800000
     1dc:      	vdivps	xmm3, xmm6, xmm1
     1e0:      	vmulps	xmm1, xmm3, xmm2
     1e4:      	vmovaps	xmmword ptr [rsp + 0x20], xmm1
     1ea:      	vmulps	xmm0, xmm3, xmm0
     1ee:      	vmovaps	xmmword ptr [rsp + 0x10], xmm0
     1f4:      	vmovsd	xmm0, qword ptr [rcx + r9 + 0xc8]
     1fe:      	vmovsd	xmm3, qword ptr [rcx + r9 + 0x88]
     208:      	vmovlhps	xmm0, xmm3, xmm0        # xmm0 = xmm3[0],xmm0[0]
     20c:      	vmovsd	xmm3, qword ptr [rcx + r9 + 0x48]
     213:      	vmovsd	xmm4, qword ptr [rcx + r9 + 0x8]
     21a:      	vmovlhps	xmm3, xmm4, xmm3        # xmm3 = xmm4[0],xmm3[0]
     21e:      	vshufps	xmm4, xmm3, xmm0, 0x88  # xmm4 = xmm3[0,2],xmm0[0,2]
     223:      	vshufps	xmm0, xmm3, xmm0, 0xdd  # xmm0 = xmm3[1,3],xmm0[1,3]
     228:      	vmulps	xmm3, xmm4, xmm4
     22c:      	vmulps	xmm5, xmm0, xmm0
     230:      	vaddps	xmm3, xmm3, xmm5
     234:      	vsqrtps	xmm3, xmm3
     238:      	vmovaps	xmm2, xmm6
     23c:      	vdivps	xmm5, xmm6, xmm3
     240:      	vmulps	xmm1, xmm5, xmm4
     244:      	vmovaps	xmmword ptr [rsp], xmm1
     249:      	vmulps	xmm4, xmm5, xmm0
     24d:      	vmovsd	xmm0, qword ptr [rcx + r9 + 0xd0]
     257:      	vmovsd	xmm5, qword ptr [rcx + r9 + 0x90]
     261:      	vmovlhps	xmm0, xmm5, xmm0        # xmm0 = xmm5[0],xmm0[0]
     265:      	vmovsd	xmm5, qword ptr [rcx + r9 + 0x50]
     26c:      	vmovsd	xmm6, qword ptr [rcx + r9 + 0x10]
     273:      	vmovlhps	xmm5, xmm6, xmm5        # xmm5 = xmm6[0],xmm5[0]
     277:      	vshufps	xmm6, xmm5, xmm0, 0x88  # xmm6 = xmm5[0,2],xmm0[0,2]
     27c:      	vshufps	xmm0, xmm5, xmm0, 0xdd  # xmm0 = xmm5[1,3],xmm0[1,3]
     281:      	vmulps	xmm5, xmm6, xmm6
     285:      	vmulps	xmm7, xmm0, xmm0
     289:      	vaddps	xmm5, xmm5, xmm7
     28d:      	vsqrtps	xmm5, xmm5
     291:      	vdivps	xmm5, xmm2, xmm5
     295:      	vmovaps	xmm3, xmm2
     299:      	vmulps	xmm6, xmm5, xmm6
     29d:      	vmulps	xmm7, xmm5, xmm0
     2a1:      	vmovsd	xmm0, qword ptr [rcx + r9 + 0xd8]
     2ab:      	vmovsd	xmm5, qword ptr [rcx + r9 + 0x98]
     2b5:      	vmovlhps	xmm0, xmm5, xmm0        # xmm0 = xmm5[0],xmm0[0]
     2b9:      	vmovsd	xmm5, qword ptr [rcx + r9 + 0x58]
     2c0:      	vmovsd	xmm8, qword ptr [rcx + r9 + 0x18]
     2c7:      	vmovlhps	xmm5, xmm8, xmm5        # xmm5 = xmm8[0],xmm5[0]
     2cb:      	vshufps	xmm8, xmm5, xmm0, 0x88  # xmm8 = xmm5[0,2],xmm0[0,2]
     2d0:      	vshufps	xmm0, xmm5, xmm0, 0xdd  # xmm0 = xmm5[1,3],xmm0[1,3]
     2d5:      	vmulps	xmm5, xmm8, xmm8
     2da:      	vmulps	xmm9, xmm0, xmm0
     2de:      	vaddps	xmm5, xmm9, xmm5
     2e2:      	vsqrtps	xmm5, xmm5
     2e6:      	vdivps	xmm5, xmm2, xmm5
     2ea:      	vmulps	xmm8, xmm8, xmm5
     2ee:      	vmulps	xmm5, xmm5, xmm0
     2f2:      	vmovsd	xmm0, qword ptr [rcx + r9 + 0xe0]
     2fc:      	vmovsd	xmm9, qword ptr [rcx + r9 + 0xa0]
     306:      	vmovlhps	xmm0, xmm9, xmm0        # xmm0 = xmm9[0],xmm0[0]
     30a:      	vmovsd	xmm9, qword ptr [rcx + r9 + 0x60]
     311:      	vmovsd	xmm10, qword ptr [rcx + r9 + 0x20]
     318:      	vmovlhps	xmm9, xmm10, xmm9       # xmm9 = xmm10[0],xmm9[0]
     31d:      	vshufps	xmm10, xmm9, xmm0, 0x88 # xmm10 = xmm9[0,2],xmm0[0,2]
     322:      	vshufps	xmm0, xmm9, xmm0, 0xdd  # xmm0 = xmm9[1,3],xmm0[1,3]
     327:      	vmulps	xmm9, xmm10, xmm10
     32c:      	vmulps	xmm11, xmm0, xmm0
     330:      	vaddps	xmm9, xmm9, xmm11
     335:      	vsqrtps	xmm9, xmm9
     33a:      	vdivps	xmm11, xmm2, xmm9
     33f:      	vmulps	xmm9, xmm11, xmm10
     344:      	vmulps	xmm10, xmm11, xmm0
     348:      	vmovsd	xmm0, qword ptr [rcx + r9 + 0xe8]
     352:      	vmovsd	xmm11, qword ptr [rcx + r9 + 0xa8]
     35c:      	vmovlhps	xmm0, xmm11, xmm0       # xmm0 = xmm11[0],xmm0[0]
     360:      	vmovsd	xmm11, qword ptr [rcx + r9 + 0x68]
     367:      	vmovsd	xmm12, qword ptr [rcx + r9 + 0x28]
     36e:      	vmovlhps	xmm11, xmm12, xmm11     # xmm11 = xmm12[0],xmm11[0]
     373:      	vshufps	xmm12, xmm11, xmm0, 0x88 # xmm12 = xmm11[0,2],xmm0[0,2]
     378:      	vshufps	xmm0, xmm11, xmm0, 0xdd # xmm0 = xmm11[1,3],xmm0[1,3]
     37d:      	vmulps	xmm11, xmm12, xmm12
     382:      	vmulps	xmm13, xmm0, xmm0
     386:      	vaddps	xmm11, xmm11, xmm13
     38b:      	vsqrtps	xmm11, xmm11
     390:      	vdivps	xmm11, xmm2, xmm11
     395:      	vmulps	xmm12, xmm11, xmm12
     39a:      	vmulps	xmm11, xmm11, xmm0
     39e:      	vmovsd	xmm0, qword ptr [rcx + r9 + 0xf0]
     3a8:      	vmovsd	xmm13, qword ptr [rcx + r9 + 0xb0]
     3b2:      	vmovlhps	xmm0, xmm13, xmm0       # xmm0 = xmm13[0],xmm0[0]
     3b6:      	vmovsd	xmm13, qword ptr [rcx + r9 + 0x70]
     3bd:      	vmovsd	xmm14, qword ptr [rcx + r9 + 0x30]
     3c4:      	vmovlhps	xmm13, xmm14, xmm13     # xmm13 = xmm14[0],xmm13[0]
     3c9:      	vshufps	xmm14, xmm13, xmm0, 0x88 # xmm14 = xmm13[0,2],xmm0[0,2]
     3ce:      	vshufps	xmm0, xmm13, xmm0, 0xdd # xmm0 = xmm13[1,3],xmm0[1,3]
     3d3:      	vmulps	xmm13, xmm14, xmm14
     3d8:      	vmulps	xmm15, xmm0, xmm0
     3dc:      	vaddps	xmm13, xmm13, xmm15
     3e1:      	vsqrtps	xmm13, xmm13
     3e6:      	vdivps	xmm15, xmm2, xmm13
     3eb:      	vmulps	xmm13, xmm15, xmm14
     3f0:      	vmulps	xmm14, xmm15, xmm0
     3f4:      	vmovsd	xmm0, qword ptr [rcx + r9 + 0xf8]
     3fe:      	vmovsd	xmm15, qword ptr [rcx + r9 + 0xb8]
     408:      	vmovlhps	xmm0, xmm15, xmm0       # xmm0 = xmm15[0],xmm0[0]
     40c:      	vmovsd	xmm15, qword ptr [rcx + r9 + 0x78]
     413:      	vmovsd	xmm1, qword ptr [rcx + r9 + 0x38]
     41a:      	vmovlhps	xmm1, xmm1, xmm15       # xmm1 = xmm1[0],xmm15[0]
     41f:      	vshufps	xmm15, xmm1, xmm0, 0x88 # xmm15 = xmm1[0,2],xmm0[0,2]
     424:      	vshufps	xmm1, xmm1, xmm0, 0xdd  # xmm1 = xmm1[1,3],xmm0[1,3]
     429:      	vmulps	xmm0, xmm15, xmm15
     42e:      	vmulps	xmm2, xmm1, xmm1
     432:      	vaddps	xmm0, xmm0, xmm2
     436:      	vsqrtps	xmm0, xmm0
     43a:      	vdivps	xmm2, xmm3, xmm0
     43e:      	vmulps	xmm0, xmm15, xmm2
     442:      	vmulps	xmm15, xmm2, xmm1
     446:      	vunpcklpd	xmm1, xmm4, xmmword ptr [rsp] # xmm1 = xmm4[0],mem[0]
     44b:      	vmovaps	xmm3, xmmword ptr [rsp + 0x20]
     451:      	vunpcklps	xmm2, xmm3, xmmword ptr [rsp + 0x10] # xmm2 = xmm3[0],mem[0],xmm3[1],mem[1]
     457:      	vshufps	xmm1, xmm2, xmm1, 0x24  # xmm1 = xmm2[0,1],xmm1[2,0]
     45c:      	vmovups	xmmword ptr [rdx + r9], xmm1
     462:      	vmovss	dword ptr [rdx + r9 + 0x10], xmm6
     469:      	vmovss	dword ptr [rdx + r9 + 0x14], xmm7
     470:      	vmovss	dword ptr [rdx + r9 + 0x18], xmm8
     477:      	vinsertps	xmm1, xmm6, xmm4, 0x4c # xmm1 = xmm4[1],xmm6[1],zero,zero
     47d:      	vshufps	xmm1, xmm1, xmm7, 0xd4  # xmm1 = xmm1[0,1],xmm7[1,3]
     482:      	vinsertps	xmm1, xmm1, xmm8, 0x70 # xmm1 = xmm1[0,1,2],xmm8[1]
     488:      	vmovups	xmmword ptr [rdx + r9 + 0x4c], xmm1
     48f:      	vunpckhps	xmm1, xmm4, xmm6 # xmm1 = xmm4[2],xmm6[2],xmm4[3],xmm6[3]
     493:      	vblendps	xmm1, xmm7, xmm1, 0x3   # xmm1 = xmm1[0,1],xmm7[2,3]
     499:      	vinsertps	xmm1, xmm1, xmm8, 0xb0 # xmm1 = xmm1[0,1,2],xmm8[2]
     49f:      	vmovups	xmmword ptr [rdx + r9 + 0x8c], xmm1
     4a9:      	vshufps	xmm1, xmm6, xmm4, 0x33  # xmm1 = xmm6[3,0],xmm4[3,0]
     4ae:      	vshufps	xmm1, xmm1, xmm7, 0xf2  # xmm1 = xmm1[2,0],xmm7[3,3]
     4b3:      	vblendps	xmm1, xmm1, xmm8, 0x8   # xmm1 = xmm1[0,1,2],xmm8[3]
     4b9:      	vmovups	xmmword ptr [rdx + r9 + 0xcc], xmm1
     4c3:      	vmovlhps	xmm1, xmm12, xmm10      # xmm1 = xmm12[0],xmm10[0]
     4c8:      	vunpcklps	xmm2, xmm5, xmm9 # xmm2 = xmm5[0],xmm9[0],xmm5[1],xmm9[1]
     4cd:      	vshufps	xmm1, xmm2, xmm1, 0x24  # xmm1 = xmm2[0,1],xmm1[2,0]
     4d2:      	vmovups	xmmword ptr [rdx + r9 + 0x1c], xmm1
     4d9:      	vinsertps	xmm1, xmm9, xmm5, 0x4c # xmm1 = xmm5[1],xmm9[1],zero,zero
     4df:      	vshufps	xmm1, xmm1, xmm10, 0xd4 # xmm1 = xmm1[0,1],xmm10[1,3]
     4e5:      	vinsertps	xmm1, xmm1, xmm12, 0x70 # xmm1 = xmm1[0,1,2],xmm12[1]
     4eb:      	vmovups	xmmword ptr [rdx + r9 + 0x5c], xmm1
     4f2:      	vunpckhps	xmm1, xmm5, xmm9 # xmm1 = xmm5[2],xmm9[2],xmm5[3],xmm9[3]
     4f7:      	vblendps	xmm1, xmm10, xmm1, 0x3  # xmm1 = xmm1[0,1],xmm10[2,3]
     4fd:      	vinsertps	xmm1, xmm1, xmm12, 0xb0 # xmm1 = xmm1[0,1,2],xmm12[2]
     503:      	vmovups	xmmword ptr [rdx + r9 + 0x9c], xmm1
     50d:      	vshufps	xmm1, xmm9, xmm5, 0x33  # xmm1 = xmm9[3,0],xmm5[3,0]
     512:      	vshufps	xmm1, xmm1, xmm10, 0xf2 # xmm1 = xmm1[2,0],xmm10[3,3]
     518:      	vblendps	xmm1, xmm1, xmm12, 0x8  # xmm1 = xmm1[0,1,2],xmm12[3]
     51e:      	vmovups	xmmword ptr [rdx + r9 + 0xdc], xmm1
     528:      	vmovlhps	xmm1, xmm0, xmm14       # xmm1 = xmm0[0],xmm14[0]
     52d:      	vunpcklps	xmm2, xmm11, xmm13 # xmm2 = xmm11[0],xmm13[0],xmm11[1],xmm13[1]
     532:      	vshufps	xmm1, xmm2, xmm1, 0x24  # xmm1 = xmm2[0,1],xmm1[2,0]
     537:      	vmovups	xmmword ptr [rdx + r9 + 0x2c], xmm1
     53e:      	vinsertps	xmm1, xmm13, xmm11, 0x4c # xmm1 = xmm11[1],xmm13[1],zero,zero
     544:      	vshufps	xmm1, xmm1, xmm14, 0xd4 # xmm1 = xmm1[0,1],xmm14[1,3]
     54a:      	vinsertps	xmm1, xmm1, xmm0, 0x70 # xmm1 = xmm1[0,1,2],xmm0[1]
     550:      	vmovups	xmmword ptr [rdx + r9 + 0x6c], xmm1
     557:      	vunpckhps	xmm1, xmm11, xmm13 # xmm1 = xmm11[2],xmm13[2],xmm11[3],xmm13[3]
     55c:      	vblendps	xmm1, xmm14, xmm1, 0x3  # xmm1 = xmm1[0,1],xmm14[2,3]
     562:      	vinsertps	xmm1, xmm1, xmm0, 0xb0 # xmm1 = xmm1[0,1,2],xmm0[2]
     568:      	vmovups	xmmword ptr [rdx + r9 + 0xac], xmm1
     572:      	vshufps	xmm1, xmm13, xmm11, 0x33 # xmm1 = xmm13[3,0],xmm11[3,0]
     578:      	vshufps	xmm1, xmm1, xmm14, 0xf2 # xmm1 = xmm1[2,0],xmm14[3,3]
     57e:      	vblendps	xmm0, xmm1, xmm0, 0x8   # xmm0 = xmm1[0,1,2],xmm0[3]
     584:      	vmovups	xmmword ptr [rdx + r9 + 0xec], xmm0
     58e:      	vmovaps	xmm1, xmm3
     592:      	vblendps	xmm0, xmm15, xmm3, 0x2  # xmm0 = xmm15[0],xmm3[1],xmm15[2,3]
     598:      	vmovaps	xmm2, xmmword ptr [rsp + 0x10]
     59e:      	vshufps	xmm0, xmm0, xmm2, 0xd4  # xmm0 = xmm0[0,1],xmm2[1,3]
     5a3:      	vmovaps	xmm3, xmmword ptr [rsp]
     5a8:      	vinsertps	xmm0, xmm0, xmm3, 0x70 # xmm0 = xmm0[0,1,2],xmm3[1]
     5ae:      	vmovups	xmmword ptr [rdx + r9 + 0x3c], xmm0
     5b5:      	vblendps	xmm0, xmm1, xmm15, 0x3  # xmm0 = xmm15[0,1],xmm1[2,3]
     5bb:      	vshufps	xmm0, xmm0, xmm2, 0xe9  # xmm0 = xmm0[1,2],xmm2[2,3]
     5c0:      	vinsertps	xmm0, xmm0, xmm3, 0xb0 # xmm0 = xmm0[0,1,2],xmm3[2]
     5c6:      	vmovups	xmmword ptr [rdx + r9 + 0x7c], xmm0
     5cd:      	vblendps	xmm0, xmm15, xmm1, 0x8  # xmm0 = xmm15[0,1,2],xmm1[3]
     5d3:      	vshufps	xmm0, xmm0, xmm2, 0xfe  # xmm0 = xmm0[2,3],xmm2[3,3]
     5d8:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     5de:      	vmovups	xmmword ptr [rdx + r9 + 0xbc], xmm0
     5e8:      	vextractps	dword ptr [rdx + r9 + 0xfc], xmm15, 0x3
     5f3:      	add	r9, 0x100
     5fa:      	add	r10, -0x4
     5fe:      	jne	0x190 <mag_normalized_vec2f8_independent+0x190>
     604:      	cmp	r8, rax
     607:      	je	0x12c <mag_normalized_vec2f8_independent+0x12c>
     60d:      	jmp	0x87 <mag_normalized_vec2f8_independent+0x87>
0000000000000000 <mag_normalized_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <mag_normalized_vec2f_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x2d <mag_normalized_vec2f_dependent+0x2d>
       b:      	vmovss	xmm3, dword ptr [rip]   # 0x13 <mag_normalized_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3b800000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xb6 <mag_normalized_vec2f_dependent+0xb6>
      1f:      	jmp	0xe1 <mag_normalized_vec2f_dependent+0xe1>
      24:      	vxorps	xmm0, xmm0, xmm0
      28:      	vmovlps	qword ptr [rdx], xmm0
      2c:      	ret
      2d:      	mov	r9, r8
      30:      	and	r9, -0x2
      34:      	vmovss	xmm1, dword ptr [rip]   # 0x3c <mag_normalized_vec2f_dependent+0x3c>
		0000000000000038:  IMAGE_REL_AMD64_REL32	__real@3e800000
      3c:      	xor	eax, eax
      3e:      	vmovss	xmm3, dword ptr [rip]   # 0x46 <mag_normalized_vec2f_dependent+0x46>
		0000000000000042:  IMAGE_REL_AMD64_REL32	__real@3c800000
      46:      	vmovss	xmm4, dword ptr [rip]   # 0x4e <mag_normalized_vec2f_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3f800000
      4e:      	nop
      50:      	vmulss	xmm0, xmm1, xmm3
      54:      	vaddss	xmm1, xmm0, dword ptr [rcx + 8*rax]
      59:      	vmulss	xmm2, xmm1, xmm1
      5d:      	vmovss	xmm5, dword ptr [rcx + 8*rax + 0x4]
      63:      	vmovss	xmm0, dword ptr [rcx + 8*rax + 0xc]
      69:      	vmulss	xmm5, xmm5, xmm5
      6d:      	vaddss	xmm2, xmm2, xmm5
      71:      	vsqrtss	xmm2, xmm2, xmm2
      75:      	vdivss	xmm2, xmm4, xmm2
      79:      	vmulss	xmm1, xmm1, xmm2
      7d:      	vmulss	xmm1, xmm1, xmm3
      81:      	vaddss	xmm1, xmm1, dword ptr [rcx + 8*rax + 0x8]
      87:      	vmulss	xmm2, xmm1, xmm1
      8b:      	vmulss	xmm5, xmm0, xmm0
      8f:      	vaddss	xmm2, xmm2, xmm5
      93:      	vsqrtss	xmm2, xmm2, xmm2
      97:      	vdivss	xmm2, xmm4, xmm2
      9b:      	vmulss	xmm1, xmm1, xmm2
      9f:      	add	rax, 0x2
      a3:      	cmp	r9, rax
      a6:      	jne	0x50 <mag_normalized_vec2f_dependent+0x50>
      a8:      	vmulss	xmm3, xmm1, dword ptr [rip] # 0xb0 <mag_normalized_vec2f_dependent+0xb0>
		00000000000000ac:  IMAGE_REL_AMD64_REL32	__real@3c800000
      b0:      	test	r8b, 0x1
      b4:      	je	0xe1 <mag_normalized_vec2f_dependent+0xe1>
      b6:      	vaddss	xmm1, xmm3, dword ptr [rcx + 8*rax]
      bb:      	vmovss	xmm0, dword ptr [rcx + 8*rax + 0x4]
      c1:      	vmulss	xmm2, xmm1, xmm1
      c5:      	vmulss	xmm3, xmm0, xmm0
      c9:      	vaddss	xmm2, xmm2, xmm3
      cd:      	vsqrtss	xmm2, xmm2, xmm2
      d1:      	vmovss	xmm3, dword ptr [rip]   # 0xd9 <mag_normalized_vec2f_dependent+0xd9>
		00000000000000d5:  IMAGE_REL_AMD64_REL32	__real@3f800000
      d9:      	vdivss	xmm2, xmm3, xmm2
      dd:      	vmulss	xmm1, xmm1, xmm2
      e1:      	vmulss	xmm0, xmm0, xmm2
      e5:      	vinsertps	xmm0, xmm1, xmm0, 0x10 # xmm0 = xmm1[0],xmm0[0],xmm1[2,3]
      eb:      	vmovlps	qword ptr [rdx], xmm0
      ef:      	ret
0000000000000000 <mag_normalized_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0xf4 <mag_normalized_vec2f_independent+0xf4>
       9:      	cmp	r8, 0x4
       d:      	setb	al
      10:      	mov	r9, rdx
      13:      	sub	r9, rcx
      16:      	cmp	r9, 0x20
      1a:      	setb	r9b
      1e:      	or	r9b, al
      21:      	je	0x27 <mag_normalized_vec2f_independent+0x27>
      23:      	xor	eax, eax
      25:      	jmp	0x9c <mag_normalized_vec2f_independent+0x9c>
      27:      	mov	rax, r8
      2a:      	and	rax, -0x4
      2e:      	xor	r9d, r9d
      31:      	vbroadcastss	xmm0, dword ptr [rip] # 0x3a <mag_normalized_vec2f_independent+0x3a>
		0000000000000036:  IMAGE_REL_AMD64_REL32	__real@3f800000
      3a:      	nop	word ptr [rax + rax]
      40:      	vmovups	xmm1, xmmword ptr [rcx + 8*r9]
      46:      	vmovups	xmm2, xmmword ptr [rcx + 8*r9 + 0x10]
      4d:      	vshufps	xmm3, xmm1, xmm2, 0x88  # xmm3 = xmm1[0,2],xmm2[0,2]
      52:      	vshufps	xmm1, xmm1, xmm2, 0xdd  # xmm1 = xmm1[1,3],xmm2[1,3]
      57:      	vmulps	xmm2, xmm3, xmm3
      5b:      	vmulps	xmm4, xmm1, xmm1
      5f:      	vaddps	xmm2, xmm2, xmm4
      63:      	vsqrtps	xmm2, xmm2
      67:      	vdivps	xmm2, xmm0, xmm2
      6b:      	vmulps	xmm3, xmm2, xmm3
      6f:      	vmulps	xmm1, xmm2, xmm1
      73:      	vpmovzxdq	ymm1, xmm1      # ymm1 = xmm1[0],zero,xmm1[1],zero,xmm1[2],zero,xmm1[3],zero
      78:      	vpsllq	ymm1, ymm1, 0x20
      7d:      	vpmovzxdq	ymm2, xmm3      # ymm2 = xmm3[0],zero,xmm3[1],zero,xmm3[2],zero,xmm3[3],zero
      82:      	vpblendd	ymm1, ymm2, ymm1, 0xaa  # ymm1 = ymm2[0],ymm1[1],ymm2[2],ymm1[3],ymm2[4],ymm1[5],ymm2[6],ymm1[7]
      88:      	vmovdqu	ymmword ptr [rdx + 8*r9], ymm1
      8e:      	add	r9, 0x4
      92:      	cmp	rax, r9
      95:      	jne	0x40 <mag_normalized_vec2f_independent+0x40>
      97:      	cmp	r8, rax
      9a:      	je	0xf4 <mag_normalized_vec2f_independent+0xf4>
      9c:      	vmovss	xmm0, dword ptr [rip]   # 0xa4 <mag_normalized_vec2f_independent+0xa4>
		00000000000000a0:  IMAGE_REL_AMD64_REL32	__real@3f800000
      a4:      	nop	word ptr cs:[rax + rax]
      b0:      	vmovss	xmm1, dword ptr [rcx + 8*rax]
      b5:      	vmovss	xmm2, dword ptr [rcx + 8*rax + 0x4]
      bb:      	vmulss	xmm3, xmm1, xmm1
      bf:      	vmulss	xmm4, xmm2, xmm2
      c3:      	vaddss	xmm3, xmm3, xmm4
      c7:      	vsqrtss	xmm3, xmm3, xmm3
      cb:      	vdivss	xmm3, xmm0, xmm3
      cf:      	vmulss	xmm1, xmm3, xmm1
      d3:      	vmulss	xmm2, xmm3, xmm2
      d7:      	vmovd	r9d, xmm1
      dc:      	vmovd	r10d, xmm2
      e1:      	shl	r10, 0x20
      e5:      	or	r9, r10
      e8:      	mov	qword ptr [rdx + 8*rax], r9
      ec:      	inc	rax
      ef:      	cmp	r8, rax
      f2:      	jne	0xb0 <mag_normalized_vec2f_independent+0xb0>
      f4:      	vzeroupper
      f7:      	ret
0000000000000000 <mag_pow_vector_vec2d2_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x78
       9:      	vmovaps	xmmword ptr [rsp + 0x60], xmm10
       f:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      15:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      1b:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      21:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      27:      	test	r8, r8
      2a:      	je	0xcf <mag_pow_vector_vec2d2_independent+0xcf>
      30:      	mov	rsi, r8
      33:      	mov	rdi, rdx
      36:      	mov	rbx, rcx
      39:      	mov	r14d, 0x18
      3f:      	nop
      40:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x30]
      47:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0x28]
      4e:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x10]
      55:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x8]
      5c:      	call	0x61 <mag_pow_vector_vec2d2_independent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	pow
      61:      	vmovaps	xmm8, xmm0
      65:      	vmovaps	xmm0, xmm7
      69:      	vmovaps	xmm1, xmm6
      6d:      	call	0x72 <mag_pow_vector_vec2d2_independent+0x72>
		000000000000006e:  IMAGE_REL_AMD64_REL32	pow
      72:      	vmovaps	xmm6, xmm0
      76:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x20]
      7d:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x18]
      84:      	vmovsd	xmm0, qword ptr [rbx + 2*r14]
      8a:      	vmovsd	xmm9, qword ptr [rbx + 2*r14 + 0x8]
      91:      	call	0x96 <mag_pow_vector_vec2d2_independent+0x96>
		0000000000000092:  IMAGE_REL_AMD64_REL32	pow
      96:      	vmovaps	xmm10, xmm0
      9a:      	vmovaps	xmm0, xmm9
      9e:      	vmovaps	xmm1, xmm7
      a2:      	call	0xa7 <mag_pow_vector_vec2d2_independent+0xa7>
		00000000000000a3:  IMAGE_REL_AMD64_REL32	pow
      a7:      	vmovsd	qword ptr [rdi + r14 - 0x18], xmm8
      ae:      	vmovsd	qword ptr [rdi + r14 - 0x10], xmm6
      b5:      	vmovsd	qword ptr [rdi + r14 - 0x8], xmm10
      bc:      	vmovsd	qword ptr [rdi + r14], xmm0
      c2:      	add	r14, 0x20
      c6:      	dec	rsi
      c9:      	jne	0x40 <mag_pow_vector_vec2d2_independent+0x40>
      cf:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      d5:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      db:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
      e1:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
      e7:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
      ed:      	add	rsp, 0x78
      f1:      	pop	rbx
      f2:      	pop	rdi
      f3:      	pop	rsi
      f4:      	pop	r14
      f6:      	ret
0000000000000000 <mag_pow_vector_vec2d4_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0xb8
       c:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm14
      15:      	vmovaps	xmmword ptr [rsp + 0x90], xmm13
      1e:      	vmovaps	xmmword ptr [rsp + 0x80], xmm12
      27:      	vmovaps	xmmword ptr [rsp + 0x70], xmm11
      2d:      	vmovaps	xmmword ptr [rsp + 0x60], xmm10
      33:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      39:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      3f:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      45:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      4b:      	test	r8, r8
      4e:      	je	0x187 <mag_pow_vector_vec2d4_independent+0x187>
      54:      	mov	rsi, r8
      57:      	mov	rdi, rdx
      5a:      	mov	rbx, rcx
      5d:      	mov	r14d, 0x38
      63:      	nop	word ptr cs:[rax + rax]
      70:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x70]
      77:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x68]
      7e:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x30]
      85:      	vmovsd	xmm8, qword ptr [rbx + 2*r14 - 0x28]
      8c:      	call	0x91 <mag_pow_vector_vec2d4_independent+0x91>
		000000000000008d:  IMAGE_REL_AMD64_REL32	pow
      91:      	vmovaps	xmm6, xmm0
      95:      	vmovaps	xmm0, xmm8
      99:      	vmovaps	xmm1, xmm7
      9d:      	call	0xa2 <mag_pow_vector_vec2d4_independent+0xa2>
		000000000000009e:  IMAGE_REL_AMD64_REL32	pow
      a2:      	vmovaps	xmm7, xmm0
      a6:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x60]
      ad:      	vmovsd	xmm9, qword ptr [rbx + 2*r14 - 0x58]
      b4:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x20]
      bb:      	vmovsd	xmm10, qword ptr [rbx + 2*r14 - 0x18]
      c2:      	call	0xc7 <mag_pow_vector_vec2d4_independent+0xc7>
		00000000000000c3:  IMAGE_REL_AMD64_REL32	pow
      c7:      	vmovaps	xmm8, xmm0
      cb:      	vmovaps	xmm0, xmm10
      cf:      	vmovaps	xmm1, xmm9
      d3:      	call	0xd8 <mag_pow_vector_vec2d4_independent+0xd8>
		00000000000000d4:  IMAGE_REL_AMD64_REL32	pow
      d8:      	vmovaps	xmm9, xmm0
      dc:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x50]
      e3:      	vmovsd	xmm10, qword ptr [rbx + 2*r14 - 0x48]
      ea:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x10]
      f1:      	vmovsd	xmm11, qword ptr [rbx + 2*r14 - 0x8]
      f8:      	call	0xfd <mag_pow_vector_vec2d4_independent+0xfd>
		00000000000000f9:  IMAGE_REL_AMD64_REL32	pow
      fd:      	vmovaps	xmm12, xmm0
     101:      	vmovaps	xmm0, xmm11
     105:      	vmovaps	xmm1, xmm10
     109:      	call	0x10e <mag_pow_vector_vec2d4_independent+0x10e>
		000000000000010a:  IMAGE_REL_AMD64_REL32	pow
     10e:      	vmovaps	xmm10, xmm0
     112:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x40]
     119:      	vmovsd	xmm11, qword ptr [rbx + 2*r14 - 0x38]
     120:      	vmovsd	xmm0, qword ptr [rbx + 2*r14]
     126:      	vmovsd	xmm13, qword ptr [rbx + 2*r14 + 0x8]
     12d:      	call	0x132 <mag_pow_vector_vec2d4_independent+0x132>
		000000000000012e:  IMAGE_REL_AMD64_REL32	pow
     132:      	vmovaps	xmm14, xmm0
     136:      	vmovaps	xmm0, xmm13
     13a:      	vmovaps	xmm1, xmm11
     13e:      	call	0x143 <mag_pow_vector_vec2d4_independent+0x143>
		000000000000013f:  IMAGE_REL_AMD64_REL32	pow
     143:      	vmovsd	qword ptr [rdi + r14 - 0x38], xmm6
     14a:      	vmovsd	qword ptr [rdi + r14 - 0x30], xmm7
     151:      	vmovsd	qword ptr [rdi + r14 - 0x28], xmm8
     158:      	vmovsd	qword ptr [rdi + r14 - 0x20], xmm9
     15f:      	vmovsd	qword ptr [rdi + r14 - 0x18], xmm12
     166:      	vmovsd	qword ptr [rdi + r14 - 0x10], xmm10
     16d:      	vmovsd	qword ptr [rdi + r14 - 0x8], xmm14
     174:      	vmovsd	qword ptr [rdi + r14], xmm0
     17a:      	add	r14, 0x40
     17e:      	dec	rsi
     181:      	jne	0x70 <mag_pow_vector_vec2d4_independent+0x70>
     187:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     18d:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     193:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     199:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     19f:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     1a5:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     1ab:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     1b4:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     1bd:      	vmovaps	xmm14, xmmword ptr [rsp + 0xa0]
     1c6:      	add	rsp, 0xb8
     1cd:      	pop	rbx
     1ce:      	pop	rdi
     1cf:      	pop	rsi
     1d0:      	pop	r14
     1d2:      	ret
0000000000000000 <mag_pow_vector_vec2d8_independent>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x108
       c:      	vmovaps	xmmword ptr [rsp + 0xf0], xmm15
      15:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm14
      1e:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm13
      27:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm12
      30:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm11
      39:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm10
      42:      	vmovaps	xmmword ptr [rsp + 0x90], xmm9
      4b:      	vmovaps	xmmword ptr [rsp + 0x80], xmm8
      54:      	vmovaps	xmmword ptr [rsp + 0x70], xmm7
      5a:      	vmovaps	xmmword ptr [rsp + 0x60], xmm6
      60:      	test	r8, r8
      63:      	je	0x309 <mag_pow_vector_vec2d8_independent+0x309>
      69:      	mov	rsi, r8
      6c:      	mov	rdi, rdx
      6f:      	mov	rbx, rcx
      72:      	mov	r14d, 0x78
      78:      	nop	dword ptr [rax + rax]
      80:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0xf0]
      8a:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0xe8]
      94:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x70]
      9b:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x68]
      a2:      	call	0xa7 <mag_pow_vector_vec2d8_independent+0xa7>
		00000000000000a3:  IMAGE_REL_AMD64_REL32	pow
      a7:      	vmovsd	qword ptr [rsp + 0x58], xmm0
      ad:      	vmovaps	xmm0, xmm7
      b1:      	vmovaps	xmm1, xmm6
      b5:      	call	0xba <mag_pow_vector_vec2d8_independent+0xba>
		00000000000000b6:  IMAGE_REL_AMD64_REL32	pow
      ba:      	vmovsd	qword ptr [rsp + 0x50], xmm0
      c0:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0xe0]
      ca:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0xd8]
      d4:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x60]
      db:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x58]
      e2:      	call	0xe7 <mag_pow_vector_vec2d8_independent+0xe7>
		00000000000000e3:  IMAGE_REL_AMD64_REL32	pow
      e7:      	vmovsd	qword ptr [rsp + 0x48], xmm0
      ed:      	vmovaps	xmm0, xmm7
      f1:      	vmovaps	xmm1, xmm6
      f5:      	call	0xfa <mag_pow_vector_vec2d8_independent+0xfa>
		00000000000000f6:  IMAGE_REL_AMD64_REL32	pow
      fa:      	vmovsd	qword ptr [rsp + 0x40], xmm0
     100:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0xd0]
     10a:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0xc8]
     114:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x50]
     11b:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x48]
     122:      	call	0x127 <mag_pow_vector_vec2d8_independent+0x127>
		0000000000000123:  IMAGE_REL_AMD64_REL32	pow
     127:      	vmovsd	qword ptr [rsp + 0x38], xmm0
     12d:      	vmovaps	xmm0, xmm7
     131:      	vmovaps	xmm1, xmm6
     135:      	call	0x13a <mag_pow_vector_vec2d8_independent+0x13a>
		0000000000000136:  IMAGE_REL_AMD64_REL32	pow
     13a:      	vmovsd	qword ptr [rsp + 0x30], xmm0
     140:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0xc0]
     14a:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0xb8]
     154:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x40]
     15b:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x38]
     162:      	call	0x167 <mag_pow_vector_vec2d8_independent+0x167>
		0000000000000163:  IMAGE_REL_AMD64_REL32	pow
     167:      	vmovsd	qword ptr [rsp + 0x28], xmm0
     16d:      	vmovaps	xmm0, xmm7
     171:      	vmovaps	xmm1, xmm6
     175:      	call	0x17a <mag_pow_vector_vec2d8_independent+0x17a>
		0000000000000176:  IMAGE_REL_AMD64_REL32	pow
     17a:      	vmovaps	xmm13, xmm0
     17e:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0xb0]
     188:      	vmovsd	xmm6, qword ptr [rbx + 2*r14 - 0xa8]
     192:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x30]
     199:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x28]
     1a0:      	call	0x1a5 <mag_pow_vector_vec2d8_independent+0x1a5>
		00000000000001a1:  IMAGE_REL_AMD64_REL32	pow
     1a5:      	vmovaps	xmm14, xmm0
     1a9:      	vmovaps	xmm0, xmm7
     1ad:      	vmovaps	xmm1, xmm6
     1b1:      	call	0x1b6 <mag_pow_vector_vec2d8_independent+0x1b6>
		00000000000001b2:  IMAGE_REL_AMD64_REL32	pow
     1b6:      	vmovaps	xmm15, xmm0
     1ba:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0xa0]
     1c4:      	vmovsd	xmm7, qword ptr [rbx + 2*r14 - 0x98]
     1ce:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x20]
     1d5:      	vmovsd	xmm8, qword ptr [rbx + 2*r14 - 0x18]
     1dc:      	call	0x1e1 <mag_pow_vector_vec2d8_independent+0x1e1>
		00000000000001dd:  IMAGE_REL_AMD64_REL32	pow
     1e1:      	vmovaps	xmm6, xmm0
     1e5:      	vmovaps	xmm0, xmm8
     1e9:      	vmovaps	xmm1, xmm7
     1ed:      	call	0x1f2 <mag_pow_vector_vec2d8_independent+0x1f2>
		00000000000001ee:  IMAGE_REL_AMD64_REL32	pow
     1f2:      	vmovaps	xmm7, xmm0
     1f6:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x90]
     200:      	vmovsd	xmm9, qword ptr [rbx + 2*r14 - 0x88]
     20a:      	vmovsd	xmm0, qword ptr [rbx + 2*r14 - 0x10]
     211:      	vmovsd	xmm10, qword ptr [rbx + 2*r14 - 0x8]
     218:      	call	0x21d <mag_pow_vector_vec2d8_independent+0x21d>
		0000000000000219:  IMAGE_REL_AMD64_REL32	pow
     21d:      	vmovaps	xmm8, xmm0
     221:      	vmovaps	xmm0, xmm10
     225:      	vmovaps	xmm1, xmm9
     229:      	call	0x22e <mag_pow_vector_vec2d8_independent+0x22e>
		000000000000022a:  IMAGE_REL_AMD64_REL32	pow
     22e:      	vmovaps	xmm9, xmm0
     232:      	vmovsd	xmm1, qword ptr [rbx + 2*r14 - 0x80]
     239:      	vmovsd	xmm10, qword ptr [rbx + 2*r14 - 0x78]
     240:      	vmovsd	xmm0, qword ptr [rbx + 2*r14]
     246:      	vmovsd	xmm11, qword ptr [rbx + 2*r14 + 0x8]
     24d:      	call	0x252 <mag_pow_vector_vec2d8_independent+0x252>
		000000000000024e:  IMAGE_REL_AMD64_REL32	pow
     252:      	vmovaps	xmm12, xmm0
     256:      	vmovaps	xmm0, xmm11
     25a:      	vmovaps	xmm1, xmm10
     25e:      	call	0x263 <mag_pow_vector_vec2d8_independent+0x263>
		000000000000025f:  IMAGE_REL_AMD64_REL32	pow
     263:      	vmovsd	xmm1, qword ptr [rsp + 0x58]
     269:      	vmovsd	qword ptr [rdi + r14 - 0x78], xmm1
     270:      	vmovsd	xmm1, qword ptr [rsp + 0x50]
     276:      	vmovsd	qword ptr [rdi + r14 - 0x70], xmm1
     27d:      	vmovsd	xmm1, qword ptr [rsp + 0x48]
     283:      	vmovsd	qword ptr [rdi + r14 - 0x68], xmm1
     28a:      	vmovsd	xmm1, qword ptr [rsp + 0x40]
     290:      	vmovsd	qword ptr [rdi + r14 - 0x60], xmm1
     297:      	vmovsd	xmm1, qword ptr [rsp + 0x38]
     29d:      	vmovsd	qword ptr [rdi + r14 - 0x58], xmm1
     2a4:      	vmovsd	xmm1, qword ptr [rsp + 0x30]
     2aa:      	vmovsd	qword ptr [rdi + r14 - 0x50], xmm1
     2b1:      	vmovsd	xmm1, qword ptr [rsp + 0x28]
     2b7:      	vmovsd	qword ptr [rdi + r14 - 0x48], xmm1
     2be:      	vmovsd	qword ptr [rdi + r14 - 0x40], xmm13
     2c5:      	vmovsd	qword ptr [rdi + r14 - 0x38], xmm14
     2cc:      	vmovsd	qword ptr [rdi + r14 - 0x30], xmm15
     2d3:      	vmovsd	qword ptr [rdi + r14 - 0x28], xmm6
     2da:      	vmovsd	qword ptr [rdi + r14 - 0x20], xmm7
     2e1:      	vmovsd	qword ptr [rdi + r14 - 0x18], xmm8
     2e8:      	vmovsd	qword ptr [rdi + r14 - 0x10], xmm9
     2ef:      	vmovsd	qword ptr [rdi + r14 - 0x8], xmm12
     2f6:      	vmovsd	qword ptr [rdi + r14], xmm0
     2fc:      	sub	r14, -0x80
     300:      	dec	rsi
     303:      	jne	0x80 <mag_pow_vector_vec2d8_independent+0x80>
     309:      	vmovaps	xmm6, xmmword ptr [rsp + 0x60]
     30f:      	vmovaps	xmm7, xmmword ptr [rsp + 0x70]
     315:      	vmovaps	xmm8, xmmword ptr [rsp + 0x80]
     31e:      	vmovaps	xmm9, xmmword ptr [rsp + 0x90]
     327:      	vmovaps	xmm10, xmmword ptr [rsp + 0xa0]
     330:      	vmovaps	xmm11, xmmword ptr [rsp + 0xb0]
     339:      	vmovaps	xmm12, xmmword ptr [rsp + 0xc0]
     342:      	vmovaps	xmm13, xmmword ptr [rsp + 0xd0]
     34b:      	vmovaps	xmm14, xmmword ptr [rsp + 0xe0]
     354:      	vmovaps	xmm15, xmmword ptr [rsp + 0xf0]
     35d:      	add	rsp, 0x108
     364:      	pop	rbx
     365:      	pop	rdi
     366:      	pop	rsi
     367:      	pop	r14
     369:      	ret
0000000000000000 <mag_pow_vector_vec2d_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x68
       d:      	vmovapd	xmmword ptr [rsp + 0x50], xmm9
      13:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      19:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      1f:      	vmovapd	xmmword ptr [rsp + 0x20], xmm6
      25:      	mov	rsi, rdx
      28:      	test	r8, r8
      2b:      	je	0x4c <mag_pow_vector_vec2d_dependent+0x4c>
      2d:      	cmp	r8, 0x1
      31:      	jne	0x59 <mag_pow_vector_vec2d_dependent+0x59>
      33:      	vmovsd	xmm2, qword ptr [rip]   # 0x3b <mag_pow_vector_vec2d_dependent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3f70000000000000
      3b:      	xor	edi, edi
      3d:      	test	r8b, 0x1
      41:      	jne	0x10c <mag_pow_vector_vec2d_dependent+0x10c>
      47:      	jmp	0x13d <mag_pow_vector_vec2d_dependent+0x13d>
      4c:      	vxorpd	xmm6, xmm6, xmm6
      50:      	vxorps	xmm0, xmm0, xmm0
      54:      	jmp	0x13d <mag_pow_vector_vec2d_dependent+0x13d>
      59:      	mov	rbx, r8
      5c:      	mov	r15, r8
      5f:      	and	r15, -0x2
      63:      	mov	r14, rcx
      66:      	lea	r12, [rcx + 0x38]
      6a:      	vmovsd	xmm6, qword ptr [rip]   # 0x72 <mag_pow_vector_vec2d_dependent+0x72>
		000000000000006e:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      72:      	xor	edi, edi
      74:      	vmovsd	xmm9, qword ptr [rip]   # 0x7c <mag_pow_vector_vec2d_dependent+0x7c>
		0000000000000078:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      7c:      	nop	dword ptr [rax]
      80:      	vmovsd	xmm1, qword ptr [r12 - 0x38]
      87:      	vmovsd	xmm7, qword ptr [r12 - 0x30]
      8e:      	vmovsd	xmm8, qword ptr [r12 - 0x20]
      95:      	vmulsd	xmm0, xmm9, xmm6
      99:      	vaddsd	xmm0, xmm0, qword ptr [r12 - 0x28]
      a0:      	call	0xa5 <mag_pow_vector_vec2d_dependent+0xa5>
		00000000000000a1:  IMAGE_REL_AMD64_REL32	pow
      a5:      	vmovapd	xmm6, xmm0
      a9:      	vmovaps	xmm0, xmm8
      ad:      	vmovaps	xmm1, xmm7
      b1:      	call	0xb6 <mag_pow_vector_vec2d_dependent+0xb6>
		00000000000000b2:  IMAGE_REL_AMD64_REL32	pow
      b6:      	vmovsd	xmm1, qword ptr [r12 - 0x18]
      bd:      	vmovsd	xmm7, qword ptr [r12 - 0x10]
      c4:      	vmovsd	xmm8, qword ptr [r12]
      ca:      	vmulsd	xmm0, xmm9, xmm6
      ce:      	vaddsd	xmm0, xmm0, qword ptr [r12 - 0x8]
      d5:      	call	0xda <mag_pow_vector_vec2d_dependent+0xda>
		00000000000000d6:  IMAGE_REL_AMD64_REL32	pow
      da:      	vmovapd	xmm6, xmm0
      de:      	vmovaps	xmm0, xmm8
      e2:      	vmovaps	xmm1, xmm7
      e6:      	call	0xeb <mag_pow_vector_vec2d_dependent+0xeb>
		00000000000000e7:  IMAGE_REL_AMD64_REL32	pow
      eb:      	add	rdi, 0x2
      ef:      	add	r12, 0x40
      f3:      	cmp	r15, rdi
      f6:      	jne	0x80 <mag_pow_vector_vec2d_dependent+0x80>
      f8:      	vmulsd	xmm2, xmm6, qword ptr [rip] # 0x100 <mag_pow_vector_vec2d_dependent+0x100>
		00000000000000fc:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
     100:      	mov	rcx, r14
     103:      	mov	r8, rbx
     106:      	test	r8b, 0x1
     10a:      	je	0x13d <mag_pow_vector_vec2d_dependent+0x13d>
     10c:      	shl	rdi, 0x5
     110:      	vmovsd	xmm1, qword ptr [rcx + rdi]
     115:      	vmovsd	xmm7, qword ptr [rcx + rdi + 0x8]
     11b:      	vmovsd	xmm8, qword ptr [rcx + rdi + 0x18]
     121:      	vaddsd	xmm0, xmm2, qword ptr [rcx + rdi + 0x10]
     127:      	call	0x12c <mag_pow_vector_vec2d_dependent+0x12c>
		0000000000000128:  IMAGE_REL_AMD64_REL32	pow
     12c:      	vmovapd	xmm6, xmm0
     130:      	vmovaps	xmm0, xmm8
     134:      	vmovaps	xmm1, xmm7
     138:      	call	0x13d <mag_pow_vector_vec2d_dependent+0x13d>
		0000000000000139:  IMAGE_REL_AMD64_REL32	pow
     13d:      	vmovsd	qword ptr [rsi], xmm6
     141:      	vmovsd	qword ptr [rsi + 0x8], xmm0
     146:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     14c:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     152:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     158:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     15e:      	add	rsp, 0x68
     162:      	pop	rbx
     163:      	pop	rdi
     164:      	pop	rsi
     165:      	pop	r12
     167:      	pop	r14
     169:      	pop	r15
     16b:      	ret
0000000000000000 <mag_pow_vector_vec2d_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x58
       d:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      13:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      19:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      1f:      	test	r8, r8
      22:      	je	0x129 <mag_pow_vector_vec2d_independent+0x129>
      28:      	mov	rbx, r8
      2b:      	mov	rsi, rdx
      2e:      	mov	rdi, rcx
      31:      	cmp	r8, 0x1
      35:      	jne	0x3f <mag_pow_vector_vec2d_independent+0x3f>
      37:      	xor	r14d, r14d
      3a:      	jmp	0xdf <mag_pow_vector_vec2d_independent+0xdf>
      3f:      	mov	r15, rbx
      42:      	and	r15, -0x2
      46:      	mov	r12d, 0x18
      4c:      	xor	r14d, r14d
      4f:      	nop
      50:      	vmovsd	xmm1, qword ptr [rdi + 2*r12 - 0x30]
      57:      	vmovsd	xmm6, qword ptr [rdi + 2*r12 - 0x28]
      5e:      	vmovsd	xmm0, qword ptr [rdi + 2*r12 - 0x20]
      65:      	vmovsd	xmm7, qword ptr [rdi + 2*r12 - 0x18]
      6c:      	call	0x71 <mag_pow_vector_vec2d_independent+0x71>
		000000000000006d:  IMAGE_REL_AMD64_REL32	pow
      71:      	vmovaps	xmm8, xmm0
      75:      	vmovaps	xmm0, xmm7
      79:      	vmovaps	xmm1, xmm6
      7d:      	call	0x82 <mag_pow_vector_vec2d_independent+0x82>
		000000000000007e:  IMAGE_REL_AMD64_REL32	pow
      82:      	vmovsd	qword ptr [rsi + r12 - 0x18], xmm8
      89:      	vmovsd	qword ptr [rsi + r12 - 0x10], xmm0
      90:      	vmovsd	xmm1, qword ptr [rdi + 2*r12 - 0x10]
      97:      	vmovsd	xmm6, qword ptr [rdi + 2*r12 - 0x8]
      9e:      	vmovsd	xmm0, qword ptr [rdi + 2*r12]
      a4:      	vmovsd	xmm7, qword ptr [rdi + 2*r12 + 0x8]
      ab:      	call	0xb0 <mag_pow_vector_vec2d_independent+0xb0>
		00000000000000ac:  IMAGE_REL_AMD64_REL32	pow
      b0:      	vmovaps	xmm8, xmm0
      b4:      	vmovaps	xmm0, xmm7
      b8:      	vmovaps	xmm1, xmm6
      bc:      	call	0xc1 <mag_pow_vector_vec2d_independent+0xc1>
		00000000000000bd:  IMAGE_REL_AMD64_REL32	pow
      c1:      	vmovsd	qword ptr [rsi + r12 - 0x8], xmm8
      c8:      	vmovsd	qword ptr [rsi + r12], xmm0
      ce:      	add	r14, 0x2
      d2:      	add	r12, 0x20
      d6:      	cmp	r15, r14
      d9:      	jne	0x50 <mag_pow_vector_vec2d_independent+0x50>
      df:      	test	bl, 0x1
      e2:      	je	0x129 <mag_pow_vector_vec2d_independent+0x129>
      e4:      	mov	rax, r14
      e7:      	shl	rax, 0x5
      eb:      	vmovsd	xmm1, qword ptr [rdi + rax]
      f0:      	vmovsd	xmm6, qword ptr [rdi + rax + 0x8]
      f6:      	vmovsd	xmm0, qword ptr [rdi + rax + 0x10]
      fc:      	vmovsd	xmm7, qword ptr [rdi + rax + 0x18]
     102:      	call	0x107 <mag_pow_vector_vec2d_independent+0x107>
		0000000000000103:  IMAGE_REL_AMD64_REL32	pow
     107:      	vmovaps	xmm8, xmm0
     10b:      	vmovaps	xmm0, xmm7
     10f:      	vmovaps	xmm1, xmm6
     113:      	call	0x118 <mag_pow_vector_vec2d_independent+0x118>
		0000000000000114:  IMAGE_REL_AMD64_REL32	pow
     118:      	shl	r14, 0x4
     11c:      	vmovsd	qword ptr [rsi + r14], xmm8
     122:      	vmovsd	qword ptr [rsi + r14 + 0x8], xmm0
     129:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     12f:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     135:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     13b:      	add	rsp, 0x58
     13f:      	pop	rbx
     140:      	pop	rdi
     141:      	pop	rsi
     142:      	pop	r12
     144:      	pop	r14
     146:      	pop	r15
     148:      	ret
0000000000000000 <mag_pow_vector_vec2f4_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xb0
       e:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm14
      17:      	vmovaps	xmmword ptr [rsp + 0x90], xmm13
      20:      	vmovaps	xmmword ptr [rsp + 0x80], xmm12
      29:      	vmovaps	xmmword ptr [rsp + 0x70], xmm11
      2f:      	vmovaps	xmmword ptr [rsp + 0x60], xmm10
      35:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      3b:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      41:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      47:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      4d:      	test	r8, r8
      50:      	je	0x177 <mag_pow_vector_vec2f4_independent+0x177>
      56:      	mov	rsi, r8
      59:      	mov	rdi, rdx
      5c:      	mov	rbx, rcx
      5f:      	mov	r14d, 0x1c
      65:      	mov	r15, qword ptr [rip]    # 0x6c <mag_pow_vector_vec2f4_independent+0x6c>
		0000000000000068:  IMAGE_REL_AMD64_REL32	__imp_powf
      6c:      	nop	dword ptr [rax]
      70:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x38]
      77:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x34]
      7e:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x18]
      85:      	vmovss	xmm8, dword ptr [rbx + 2*r14 - 0x14]
      8c:      	call	r15
      8f:      	vmovaps	xmm6, xmm0
      93:      	vmovaps	xmm0, xmm8
      97:      	vmovaps	xmm1, xmm7
      9b:      	call	r15
      9e:      	vmovaps	xmm7, xmm0
      a2:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x30]
      a9:      	vmovss	xmm9, dword ptr [rbx + 2*r14 - 0x2c]
      b0:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x10]
      b7:      	vmovss	xmm10, dword ptr [rbx + 2*r14 - 0xc]
      be:      	call	r15
      c1:      	vmovaps	xmm8, xmm0
      c5:      	vmovaps	xmm0, xmm10
      c9:      	vmovaps	xmm1, xmm9
      cd:      	call	r15
      d0:      	vmovaps	xmm9, xmm0
      d4:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x28]
      db:      	vmovss	xmm10, dword ptr [rbx + 2*r14 - 0x24]
      e2:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x8]
      e9:      	vmovss	xmm11, dword ptr [rbx + 2*r14 - 0x4]
      f0:      	call	r15
      f3:      	vmovaps	xmm12, xmm0
      f7:      	vmovaps	xmm0, xmm11
      fb:      	vmovaps	xmm1, xmm10
      ff:      	call	r15
     102:      	vmovaps	xmm10, xmm0
     106:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x20]
     10d:      	vmovss	xmm11, dword ptr [rbx + 2*r14 - 0x1c]
     114:      	vmovss	xmm0, dword ptr [rbx + 2*r14]
     11a:      	vmovss	xmm13, dword ptr [rbx + 2*r14 + 0x4]
     121:      	call	r15
     124:      	vmovaps	xmm14, xmm0
     128:      	vmovaps	xmm0, xmm13
     12c:      	vmovaps	xmm1, xmm11
     130:      	call	r15
     133:      	vmovss	dword ptr [rdi + r14 - 0x1c], xmm6
     13a:      	vmovss	dword ptr [rdi + r14 - 0x18], xmm7
     141:      	vmovss	dword ptr [rdi + r14 - 0x14], xmm8
     148:      	vmovss	dword ptr [rdi + r14 - 0x10], xmm9
     14f:      	vmovss	dword ptr [rdi + r14 - 0xc], xmm12
     156:      	vmovss	dword ptr [rdi + r14 - 0x8], xmm10
     15d:      	vmovss	dword ptr [rdi + r14 - 0x4], xmm14
     164:      	vmovss	dword ptr [rdi + r14], xmm0
     16a:      	add	r14, 0x20
     16e:      	dec	rsi
     171:      	jne	0x70 <mag_pow_vector_vec2f4_independent+0x70>
     177:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     17d:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     183:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     189:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     18f:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     195:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     19b:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     1a4:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     1ad:      	vmovaps	xmm14, xmmword ptr [rsp + 0xa0]
     1b6:      	add	rsp, 0xb0
     1bd:      	pop	rbx
     1be:      	pop	rdi
     1bf:      	pop	rsi
     1c0:      	pop	r14
     1c2:      	pop	r15
     1c4:      	ret
0000000000000000 <mag_pow_vector_vec2f8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xe0
       e:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm15
      17:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm14
      20:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm13
      29:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm12
      32:      	vmovaps	xmmword ptr [rsp + 0x90], xmm11
      3b:      	vmovaps	xmmword ptr [rsp + 0x80], xmm10
      44:      	vmovaps	xmmword ptr [rsp + 0x70], xmm9
      4a:      	vmovaps	xmmword ptr [rsp + 0x60], xmm8
      50:      	vmovaps	xmmword ptr [rsp + 0x50], xmm7
      56:      	vmovaps	xmmword ptr [rsp + 0x40], xmm6
      5c:      	test	r8, r8
      5f:      	je	0x2bf <mag_pow_vector_vec2f8_independent+0x2bf>
      65:      	mov	rsi, r8
      68:      	mov	rdi, rdx
      6b:      	mov	rbx, rcx
      6e:      	mov	r14d, 0x3c
      74:      	mov	r15, qword ptr [rip]    # 0x7b <mag_pow_vector_vec2f8_independent+0x7b>
		0000000000000077:  IMAGE_REL_AMD64_REL32	__imp_powf
      7b:      	nop	dword ptr [rax + rax]
      80:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x78]
      87:      	vmovss	xmm6, dword ptr [rbx + 2*r14 - 0x74]
      8e:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x38]
      95:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x34]
      9c:      	call	r15
      9f:      	vmovss	dword ptr [rsp + 0x3c], xmm0
      a5:      	vmovaps	xmm0, xmm7
      a9:      	vmovaps	xmm1, xmm6
      ad:      	call	r15
      b0:      	vmovss	dword ptr [rsp + 0x38], xmm0
      b6:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x70]
      bd:      	vmovss	xmm6, dword ptr [rbx + 2*r14 - 0x6c]
      c4:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x30]
      cb:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x2c]
      d2:      	call	r15
      d5:      	vmovss	dword ptr [rsp + 0x34], xmm0
      db:      	vmovaps	xmm0, xmm7
      df:      	vmovaps	xmm1, xmm6
      e3:      	call	r15
      e6:      	vmovss	dword ptr [rsp + 0x30], xmm0
      ec:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x68]
      f3:      	vmovss	xmm6, dword ptr [rbx + 2*r14 - 0x64]
      fa:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x28]
     101:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x24]
     108:      	call	r15
     10b:      	vmovss	dword ptr [rsp + 0x2c], xmm0
     111:      	vmovaps	xmm0, xmm7
     115:      	vmovaps	xmm1, xmm6
     119:      	call	r15
     11c:      	vmovss	dword ptr [rsp + 0x28], xmm0
     122:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x60]
     129:      	vmovss	xmm6, dword ptr [rbx + 2*r14 - 0x5c]
     130:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x20]
     137:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x1c]
     13e:      	call	r15
     141:      	vmovss	dword ptr [rsp + 0x24], xmm0
     147:      	vmovaps	xmm0, xmm7
     14b:      	vmovaps	xmm1, xmm6
     14f:      	call	r15
     152:      	vmovaps	xmm13, xmm0
     156:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x58]
     15d:      	vmovss	xmm6, dword ptr [rbx + 2*r14 - 0x54]
     164:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x18]
     16b:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x14]
     172:      	call	r15
     175:      	vmovaps	xmm14, xmm0
     179:      	vmovaps	xmm0, xmm7
     17d:      	vmovaps	xmm1, xmm6
     181:      	call	r15
     184:      	vmovaps	xmm15, xmm0
     188:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x50]
     18f:      	vmovss	xmm7, dword ptr [rbx + 2*r14 - 0x4c]
     196:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x10]
     19d:      	vmovss	xmm8, dword ptr [rbx + 2*r14 - 0xc]
     1a4:      	call	r15
     1a7:      	vmovaps	xmm6, xmm0
     1ab:      	vmovaps	xmm0, xmm8
     1af:      	vmovaps	xmm1, xmm7
     1b3:      	call	r15
     1b6:      	vmovaps	xmm7, xmm0
     1ba:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x48]
     1c1:      	vmovss	xmm9, dword ptr [rbx + 2*r14 - 0x44]
     1c8:      	vmovss	xmm0, dword ptr [rbx + 2*r14 - 0x8]
     1cf:      	vmovss	xmm10, dword ptr [rbx + 2*r14 - 0x4]
     1d6:      	call	r15
     1d9:      	vmovaps	xmm8, xmm0
     1dd:      	vmovaps	xmm0, xmm10
     1e1:      	vmovaps	xmm1, xmm9
     1e5:      	call	r15
     1e8:      	vmovaps	xmm9, xmm0
     1ec:      	vmovss	xmm1, dword ptr [rbx + 2*r14 - 0x40]
     1f3:      	vmovss	xmm10, dword ptr [rbx + 2*r14 - 0x3c]
     1fa:      	vmovss	xmm0, dword ptr [rbx + 2*r14]
     200:      	vmovss	xmm11, dword ptr [rbx + 2*r14 + 0x4]
     207:      	call	r15
     20a:      	vmovaps	xmm12, xmm0
     20e:      	vmovaps	xmm0, xmm11
     212:      	vmovaps	xmm1, xmm10
     216:      	call	r15
     219:      	vmovss	xmm1, dword ptr [rsp + 0x3c]
     21f:      	vmovss	dword ptr [rdi + r14 - 0x3c], xmm1
     226:      	vmovss	xmm1, dword ptr [rsp + 0x38]
     22c:      	vmovss	dword ptr [rdi + r14 - 0x38], xmm1
     233:      	vmovss	xmm1, dword ptr [rsp + 0x34]
     239:      	vmovss	dword ptr [rdi + r14 - 0x34], xmm1
     240:      	vmovss	xmm1, dword ptr [rsp + 0x30]
     246:      	vmovss	dword ptr [rdi + r14 - 0x30], xmm1
     24d:      	vmovss	xmm1, dword ptr [rsp + 0x2c]
     253:      	vmovss	dword ptr [rdi + r14 - 0x2c], xmm1
     25a:      	vmovss	xmm1, dword ptr [rsp + 0x28]
     260:      	vmovss	dword ptr [rdi + r14 - 0x28], xmm1
     267:      	vmovss	xmm1, dword ptr [rsp + 0x24]
     26d:      	vmovss	dword ptr [rdi + r14 - 0x24], xmm1
     274:      	vmovss	dword ptr [rdi + r14 - 0x20], xmm13
     27b:      	vmovss	dword ptr [rdi + r14 - 0x1c], xmm14
     282:      	vmovss	dword ptr [rdi + r14 - 0x18], xmm15
     289:      	vmovss	dword ptr [rdi + r14 - 0x14], xmm6
     290:      	vmovss	dword ptr [rdi + r14 - 0x10], xmm7
     297:      	vmovss	dword ptr [rdi + r14 - 0xc], xmm8
     29e:      	vmovss	dword ptr [rdi + r14 - 0x8], xmm9
     2a5:      	vmovss	dword ptr [rdi + r14 - 0x4], xmm12
     2ac:      	vmovss	dword ptr [rdi + r14], xmm0
     2b2:      	add	r14, 0x40
     2b6:      	dec	rsi
     2b9:      	jne	0x80 <mag_pow_vector_vec2f8_independent+0x80>
     2bf:      	vmovaps	xmm6, xmmword ptr [rsp + 0x40]
     2c5:      	vmovaps	xmm7, xmmword ptr [rsp + 0x50]
     2cb:      	vmovaps	xmm8, xmmword ptr [rsp + 0x60]
     2d1:      	vmovaps	xmm9, xmmword ptr [rsp + 0x70]
     2d7:      	vmovaps	xmm10, xmmword ptr [rsp + 0x80]
     2e0:      	vmovaps	xmm11, xmmword ptr [rsp + 0x90]
     2e9:      	vmovaps	xmm12, xmmword ptr [rsp + 0xa0]
     2f2:      	vmovaps	xmm13, xmmword ptr [rsp + 0xb0]
     2fb:      	vmovaps	xmm14, xmmword ptr [rsp + 0xc0]
     304:      	vmovaps	xmm15, xmmword ptr [rsp + 0xd0]
     30d:      	add	rsp, 0xe0
     314:      	pop	rbx
     315:      	pop	rdi
     316:      	pop	rsi
     317:      	pop	r14
     319:      	pop	r15
     31b:      	ret
0000000000000000 <mag_pow_vector_vec2f_dependent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbx
       b:      	sub	rsp, 0x60
       f:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      15:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      1b:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      21:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      27:      	mov	rsi, rdx
      2a:      	test	r8, r8
      2d:      	je	0x4e <mag_pow_vector_vec2f_dependent+0x4e>
      2f:      	cmp	r8, 0x1
      33:      	jne	0x57 <mag_pow_vector_vec2f_dependent+0x57>
      35:      	vmovss	xmm1, dword ptr [rip]   # 0x3d <mag_pow_vector_vec2f_dependent+0x3d>
		0000000000000039:  IMAGE_REL_AMD64_REL32	__real@3b800000
      3d:      	xor	edi, edi
      3f:      	test	r8b, 0x1
      43:      	jne	0x115 <mag_pow_vector_vec2f_dependent+0x115>
      49:      	jmp	0x147 <mag_pow_vector_vec2f_dependent+0x147>
      4e:      	vxorps	xmm0, xmm0, xmm0
      52:      	jmp	0x14d <mag_pow_vector_vec2f_dependent+0x14d>
      57:      	mov	rbx, r8
      5a:      	mov	r15, r8
      5d:      	and	r15, -0x2
      61:      	mov	r14, rcx
      64:      	lea	r12, [rcx + 0x1c]
      68:      	vmovss	xmm6, dword ptr [rip]   # 0x70 <mag_pow_vector_vec2f_dependent+0x70>
		000000000000006c:  IMAGE_REL_AMD64_REL32	__real@3e800000
      70:      	xor	edi, edi
      72:      	vmovss	xmm9, dword ptr [rip]   # 0x7a <mag_pow_vector_vec2f_dependent+0x7a>
		0000000000000076:  IMAGE_REL_AMD64_REL32	__real@3c800000
      7a:      	mov	r13, qword ptr [rip]    # 0x81 <mag_pow_vector_vec2f_dependent+0x81>
		000000000000007d:  IMAGE_REL_AMD64_REL32	__imp_powf
      81:      	nop	word ptr cs:[rax + rax]
      90:      	vmovss	xmm7, dword ptr [r12 - 0x10]
      97:      	vmulss	xmm0, xmm9, xmm6
      9b:      	vaddss	xmm0, xmm0, dword ptr [r12 - 0x14]
      a2:      	vmovss	xmm1, dword ptr [r12 - 0x1c]
      a9:      	vmovss	xmm6, dword ptr [r12 - 0x18]
      b0:      	call	r13
      b3:      	vmovaps	xmm8, xmm0
      b7:      	vmovaps	xmm0, xmm7
      bb:      	vmovaps	xmm1, xmm6
      bf:      	call	r13
      c2:      	vmovss	xmm7, dword ptr [r12]
      c8:      	vmulss	xmm0, xmm8, xmm9
      cd:      	vaddss	xmm0, xmm0, dword ptr [r12 - 0x4]
      d4:      	vmovss	xmm1, dword ptr [r12 - 0xc]
      db:      	vmovss	xmm8, dword ptr [r12 - 0x8]
      e2:      	call	r13
      e5:      	vmovaps	xmm6, xmm0
      e9:      	vmovaps	xmm0, xmm7
      ed:      	vmovaps	xmm1, xmm8
      f1:      	call	r13
      f4:      	add	rdi, 0x2
      f8:      	add	r12, 0x20
      fc:      	cmp	r15, rdi
      ff:      	jne	0x90 <mag_pow_vector_vec2f_dependent+0x90>
     101:      	vmulss	xmm1, xmm6, dword ptr [rip] # 0x109 <mag_pow_vector_vec2f_dependent+0x109>
		0000000000000105:  IMAGE_REL_AMD64_REL32	__real@3c800000
     109:      	mov	rcx, r14
     10c:      	mov	r8, rbx
     10f:      	test	r8b, 0x1
     113:      	je	0x147 <mag_pow_vector_vec2f_dependent+0x147>
     115:      	shl	rdi, 0x4
     119:      	vmovss	xmm7, dword ptr [rcx + rdi + 0xc]
     11f:      	vaddss	xmm0, xmm1, dword ptr [rcx + rdi + 0x8]
     125:      	vmovss	xmm1, dword ptr [rcx + rdi]
     12a:      	vmovss	xmm8, dword ptr [rcx + rdi + 0x4]
     130:      	mov	rdi, qword ptr [rip]    # 0x137 <mag_pow_vector_vec2f_dependent+0x137>
		0000000000000133:  IMAGE_REL_AMD64_REL32	__imp_powf
     137:      	call	rdi
     139:      	vmovaps	xmm6, xmm0
     13d:      	vmovaps	xmm0, xmm7
     141:      	vmovaps	xmm1, xmm8
     145:      	call	rdi
     147:      	vinsertps	xmm0, xmm6, xmm0, 0x10 # xmm0 = xmm6[0],xmm0[0],xmm6[2,3]
     14d:      	vmovlps	qword ptr [rsi], xmm0
     151:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     157:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     15d:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     163:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     169:      	add	rsp, 0x60
     16d:      	pop	rbx
     16e:      	pop	rdi
     16f:      	pop	rsi
     170:      	pop	r12
     172:      	pop	r13
     174:      	pop	r14
     176:      	pop	r15
     178:      	ret
0000000000000000 <mag_pow_vector_vec2f_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x50
       b:      	vmovdqa	xmmword ptr [rsp + 0x40], xmm8
      11:      	vmovdqa	xmmword ptr [rsp + 0x30], xmm7
      17:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      1d:      	test	r8, r8
      20:      	je	0x84 <mag_pow_vector_vec2f_independent+0x84>
      22:      	mov	rsi, r8
      25:      	mov	rdi, rdx
      28:      	mov	rbx, rcx
      2b:      	add	rbx, 0x8
      2f:      	xor	r14d, r14d
      32:      	mov	r15, qword ptr [rip]    # 0x39 <mag_pow_vector_vec2f_independent+0x39>
		0000000000000035:  IMAGE_REL_AMD64_REL32	__imp_powf
      39:      	nop	dword ptr [rax]
      40:      	vmovss	xmm1, dword ptr [rbx - 0x8]
      45:      	vmovss	xmm6, dword ptr [rbx - 0x4]
      4a:      	vmovd	xmm0, dword ptr [rbx]
      4e:      	vmovd	xmm7, dword ptr [rbx + 0x4]
      53:      	call	r15
      56:      	vmovdqa	xmm8, xmm0
      5a:      	vmovdqa	xmm0, xmm7
      5e:      	vmovaps	xmm1, xmm6
      62:      	call	r15
      65:      	vmovd	eax, xmm8
      69:      	vmovd	ecx, xmm0
      6d:      	shl	rcx, 0x20
      71:      	or	rax, rcx
      74:      	mov	qword ptr [rdi + 8*r14], rax
      78:      	inc	r14
      7b:      	add	rbx, 0x10
      7f:      	cmp	rsi, r14
      82:      	jne	0x40 <mag_pow_vector_vec2f_independent+0x40>
      84:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
      8a:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
      90:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
      96:      	add	rsp, 0x50
      9a:      	pop	rbx
      9b:      	pop	rdi
      9c:      	pop	rsi
      9d:      	pop	r14
      9f:      	pop	r15
      a1:      	ret
0000000000000000 <mag_select_vec2d2_independent>:
       0:      	sub	rsp, 0x68
       4:      	test	r8, r8
       7:      	je	0x95 <mag_select_vec2d2_independent+0x95>
       d:      	lea	rax, [rsp + 0x28]
      12:      	lea	r9, [rsp + 0x38]
      17:      	lea	r10, [rsp + 0x10]
      1c:      	jmp	0x4c <mag_select_vec2d2_independent+0x4c>
      1e:      	nop
      20:      	vmovups	xmm0, xmmword ptr [r11]
      25:      	vmovaps	xmmword ptr [rsp + 0x50], xmm0
      2b:      	vmovups	xmmword ptr [r10], xmm0
      30:      	vmovups	ymm0, ymmword ptr [rsp]
      35:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
      3b:      	vmovups	ymmword ptr [rdx], ymm0
      3f:      	add	rcx, 0x48
      43:      	add	rdx, 0x20
      47:      	dec	r8
      4a:      	je	0x95 <mag_select_vec2d2_independent+0x95>
      4c:      	cmp	byte ptr [rcx], 0x0
      4f:      	vmovups	xmm0, xmmword ptr [rcx + 0x8]
      54:      	vmovups	xmmword ptr [rax], xmm0
      58:      	vmovups	xmm0, xmmword ptr [rcx + 0x28]
      5d:      	vmovups	xmmword ptr [r9], xmm0
      62:      	mov	r11, r9
      65:      	jne	0x6a <mag_select_vec2d2_independent+0x6a>
      67:      	mov	r11, rax
      6a:      	vmovups	xmm0, xmmword ptr [r11]
      6f:      	vmovaps	xmmword ptr [rsp], xmm0
      74:      	cmp	byte ptr [rcx + 0x1], 0x0
      78:      	vmovups	xmm0, xmmword ptr [rcx + 0x18]
      7d:      	vmovups	xmmword ptr [rax], xmm0
      81:      	vmovups	xmm0, xmmword ptr [rcx + 0x38]
      86:      	vmovups	xmmword ptr [r9], xmm0
      8b:      	mov	r11, r9
      8e:      	jne	0x20 <mag_select_vec2d2_independent+0x20>
      90:      	mov	r11, rax
      93:      	jmp	0x20 <mag_select_vec2d2_independent+0x20>
      95:      	add	rsp, 0x68
      99:      	vzeroupper
      9c:      	ret
0000000000000000 <mag_select_vec2d4_independent>:
       0:      	sub	rsp, 0x98
       7:      	test	r8, r8
       a:      	je	0x123 <mag_select_vec2d4_independent+0x123>
      10:      	lea	rax, [rsp + 0x18]
      15:      	lea	r9, [rsp + 0x28]
      1a:      	lea	r10, [rsp + 0x60]
      1f:      	jmp	0x75 <mag_select_vec2d4_independent+0x75>
      21:      	nop	word ptr cs:[rax + rax]
      30:      	vmovups	xmm0, xmmword ptr [r11]
      35:      	vmovaps	xmmword ptr [rsp], xmm0
      3a:      	vmovups	xmmword ptr [r10 + 0x20], xmm0
      40:      	vmovups	ymm0, ymmword ptr [rsp + 0x50]
      46:      	vmovups	ymm1, ymmword ptr [rsp + 0x70]
      4c:      	vmovups	ymmword ptr [rsp + 0x10], ymm0
      52:      	vmovups	ymmword ptr [rsp + 0x30], ymm1
      58:      	vmovups	ymmword ptr [rdx + 0x20], ymm1
      5d:      	vmovups	ymmword ptr [rdx], ymm0
      61:      	add	rcx, 0x88
      68:      	add	rdx, 0x40
      6c:      	dec	r8
      6f:      	je	0x123 <mag_select_vec2d4_independent+0x123>
      75:      	cmp	byte ptr [rcx], 0x0
      78:      	vmovups	xmm0, xmmword ptr [rcx + 0x8]
      7d:      	vmovups	xmmword ptr [rax], xmm0
      81:      	vmovups	xmm0, xmmword ptr [rcx + 0x48]
      86:      	vmovups	xmmword ptr [r9], xmm0
      8b:      	mov	r11, r9
      8e:      	jne	0x93 <mag_select_vec2d4_independent+0x93>
      90:      	mov	r11, rax
      93:      	vmovups	xmm0, xmmword ptr [r11]
      98:      	vmovaps	xmmword ptr [rsp + 0x50], xmm0
      9e:      	cmp	byte ptr [rcx + 0x1], 0x0
      a2:      	vmovups	xmm0, xmmword ptr [rcx + 0x18]
      a7:      	vmovups	xmmword ptr [rax], xmm0
      ab:      	vmovups	xmm0, xmmword ptr [rcx + 0x58]
      b0:      	vmovups	xmmword ptr [r9], xmm0
      b5:      	mov	r11, r9
      b8:      	jne	0xbd <mag_select_vec2d4_independent+0xbd>
      ba:      	mov	r11, rax
      bd:      	vmovups	xmm0, xmmword ptr [r11]
      c2:      	vmovaps	xmmword ptr [rsp], xmm0
      c7:      	vmovups	xmmword ptr [r10], xmm0
      cc:      	cmp	byte ptr [rcx + 0x2], 0x0
      d0:      	vmovups	xmm0, xmmword ptr [rcx + 0x28]
      d5:      	vmovups	xmmword ptr [rax], xmm0
      d9:      	vmovups	xmm0, xmmword ptr [rcx + 0x68]
      de:      	vmovups	xmmword ptr [r9], xmm0
      e3:      	mov	r11, r9
      e6:      	jne	0xeb <mag_select_vec2d4_independent+0xeb>
      e8:      	mov	r11, rax
      eb:      	vmovups	xmm0, xmmword ptr [r11]
      f0:      	vmovaps	xmmword ptr [rsp], xmm0
      f5:      	vmovups	xmmword ptr [r10 + 0x10], xmm0
      fb:      	cmp	byte ptr [rcx + 0x3], 0x0
      ff:      	vmovups	xmm0, xmmword ptr [rcx + 0x38]
     104:      	vmovups	xmmword ptr [rax], xmm0
     108:      	vmovups	xmm0, xmmword ptr [rcx + 0x78]
     10d:      	vmovups	xmmword ptr [r9], xmm0
     112:      	mov	r11, r9
     115:      	jne	0x30 <mag_select_vec2d4_independent+0x30>
     11b:      	mov	r11, rax
     11e:      	jmp	0x30 <mag_select_vec2d4_independent+0x30>
     123:      	add	rsp, 0x98
     12a:      	vzeroupper
     12d:      	ret
0000000000000000 <mag_select_vec2d8_independent>:
       0:      	sub	rsp, 0x118
       7:      	test	r8, r8
       a:      	je	0x228 <mag_select_vec2d8_independent+0x228>
      10:      	lea	rax, [rsp + 0x18]
      15:      	lea	r9, [rsp + 0x28]
      1a:      	lea	r10, [rsp + 0xa0]
      22:      	jmp	0xa3 <mag_select_vec2d8_independent+0xa3>
      24:      	nop	word ptr cs:[rax + rax]
      30:      	vmovups	xmm0, xmmword ptr [r11]
      35:      	vmovaps	xmmword ptr [rsp], xmm0
      3a:      	vmovups	xmmword ptr [r10 + 0x60], xmm0
      40:      	vmovups	ymm0, ymmword ptr [rsp + 0x90]
      49:      	vmovups	ymm1, ymmword ptr [rsp + 0xb0]
      52:      	vmovups	ymm2, ymmword ptr [rsp + 0xd0]
      5b:      	vmovups	ymm3, ymmword ptr [rsp + 0xf0]
      64:      	vmovups	ymmword ptr [rsp + 0x10], ymm0
      6a:      	vmovups	ymmword ptr [rsp + 0x30], ymm1
      70:      	vmovups	ymmword ptr [rsp + 0x50], ymm2
      76:      	vmovups	ymmword ptr [rsp + 0x70], ymm3
      7c:      	vmovups	ymmword ptr [rdx + 0x60], ymm3
      81:      	vmovups	ymmword ptr [rdx + 0x40], ymm2
      86:      	vmovups	ymmword ptr [rdx + 0x20], ymm1
      8b:      	vmovups	ymmword ptr [rdx], ymm0
      8f:      	add	rcx, 0x108
      96:      	sub	rdx, -0x80
      9a:      	dec	r8
      9d:      	je	0x228 <mag_select_vec2d8_independent+0x228>
      a3:      	cmp	byte ptr [rcx], 0x0
      a6:      	vmovups	xmm0, xmmword ptr [rcx + 0x8]
      ab:      	vmovups	xmmword ptr [rax], xmm0
      af:      	vmovups	xmm0, xmmword ptr [rcx + 0x88]
      b7:      	vmovups	xmmword ptr [r9], xmm0
      bc:      	mov	r11, r9
      bf:      	jne	0xc4 <mag_select_vec2d8_independent+0xc4>
      c1:      	mov	r11, rax
      c4:      	vmovups	xmm0, xmmword ptr [r11]
      c9:      	vmovaps	xmmword ptr [rsp + 0x90], xmm0
      d2:      	cmp	byte ptr [rcx + 0x1], 0x0
      d6:      	vmovups	xmm0, xmmword ptr [rcx + 0x18]
      db:      	vmovups	xmmword ptr [rax], xmm0
      df:      	vmovups	xmm0, xmmword ptr [rcx + 0x98]
      e7:      	vmovups	xmmword ptr [r9], xmm0
      ec:      	mov	r11, r9
      ef:      	jne	0xf4 <mag_select_vec2d8_independent+0xf4>
      f1:      	mov	r11, rax
      f4:      	vmovups	xmm0, xmmword ptr [r11]
      f9:      	vmovaps	xmmword ptr [rsp], xmm0
      fe:      	vmovups	xmmword ptr [r10], xmm0
     103:      	cmp	byte ptr [rcx + 0x2], 0x0
     107:      	vmovups	xmm0, xmmword ptr [rcx + 0x28]
     10c:      	vmovups	xmmword ptr [rax], xmm0
     110:      	vmovups	xmm0, xmmword ptr [rcx + 0xa8]
     118:      	vmovups	xmmword ptr [r9], xmm0
     11d:      	mov	r11, r9
     120:      	jne	0x125 <mag_select_vec2d8_independent+0x125>
     122:      	mov	r11, rax
     125:      	vmovups	xmm0, xmmword ptr [r11]
     12a:      	vmovaps	xmmword ptr [rsp], xmm0
     12f:      	vmovups	xmmword ptr [r10 + 0x10], xmm0
     135:      	cmp	byte ptr [rcx + 0x3], 0x0
     139:      	vmovups	xmm0, xmmword ptr [rcx + 0x38]
     13e:      	vmovups	xmmword ptr [rax], xmm0
     142:      	vmovups	xmm0, xmmword ptr [rcx + 0xb8]
     14a:      	vmovups	xmmword ptr [r9], xmm0
     14f:      	mov	r11, r9
     152:      	jne	0x157 <mag_select_vec2d8_independent+0x157>
     154:      	mov	r11, rax
     157:      	vmovups	xmm0, xmmword ptr [r11]
     15c:      	vmovaps	xmmword ptr [rsp], xmm0
     161:      	vmovups	xmmword ptr [r10 + 0x20], xmm0
     167:      	cmp	byte ptr [rcx + 0x4], 0x0
     16b:      	vmovups	xmm0, xmmword ptr [rcx + 0x48]
     170:      	vmovups	xmmword ptr [rax], xmm0
     174:      	vmovups	xmm0, xmmword ptr [rcx + 0xc8]
     17c:      	vmovups	xmmword ptr [r9], xmm0
     181:      	mov	r11, r9
     184:      	jne	0x189 <mag_select_vec2d8_independent+0x189>
     186:      	mov	r11, rax
     189:      	vmovups	xmm0, xmmword ptr [r11]
     18e:      	vmovaps	xmmword ptr [rsp], xmm0
     193:      	vmovups	xmmword ptr [r10 + 0x30], xmm0
     199:      	cmp	byte ptr [rcx + 0x5], 0x0
     19d:      	vmovups	xmm0, xmmword ptr [rcx + 0x58]
     1a2:      	vmovups	xmmword ptr [rax], xmm0
     1a6:      	vmovups	xmm0, xmmword ptr [rcx + 0xd8]
     1ae:      	vmovups	xmmword ptr [r9], xmm0
     1b3:      	mov	r11, r9
     1b6:      	jne	0x1bb <mag_select_vec2d8_independent+0x1bb>
     1b8:      	mov	r11, rax
     1bb:      	vmovups	xmm0, xmmword ptr [r11]
     1c0:      	vmovaps	xmmword ptr [rsp], xmm0
     1c5:      	vmovups	xmmword ptr [r10 + 0x40], xmm0
     1cb:      	cmp	byte ptr [rcx + 0x6], 0x0
     1cf:      	vmovups	xmm0, xmmword ptr [rcx + 0x68]
     1d4:      	vmovups	xmmword ptr [rax], xmm0
     1d8:      	vmovups	xmm0, xmmword ptr [rcx + 0xe8]
     1e0:      	vmovups	xmmword ptr [r9], xmm0
     1e5:      	mov	r11, r9
     1e8:      	jne	0x1ed <mag_select_vec2d8_independent+0x1ed>
     1ea:      	mov	r11, rax
     1ed:      	vmovups	xmm0, xmmword ptr [r11]
     1f2:      	vmovaps	xmmword ptr [rsp], xmm0
     1f7:      	vmovups	xmmword ptr [r10 + 0x50], xmm0
     1fd:      	cmp	byte ptr [rcx + 0x7], 0x0
     201:      	vmovups	xmm0, xmmword ptr [rcx + 0x78]
     206:      	vmovups	xmmword ptr [rax], xmm0
     20a:      	vmovups	xmm0, xmmword ptr [rcx + 0xf8]
     212:      	vmovups	xmmword ptr [r9], xmm0
     217:      	mov	r11, r9
     21a:      	jne	0x30 <mag_select_vec2d8_independent+0x30>
     220:      	mov	r11, rax
     223:      	jmp	0x30 <mag_select_vec2d8_independent+0x30>
     228:      	add	rsp, 0x118
     22f:      	vzeroupper
     232:      	ret
0000000000000000 <mag_select_vec2d_independent>:
       0:      	sub	rsp, 0x38
       4:      	test	r8, r8
       7:      	je	0x5b <mag_select_vec2d_independent+0x5b>
       9:      	lea	rax, [rsp + 0x18]
       e:      	lea	r9, [rsp + 0x28]
      13:      	jmp	0x3b <mag_select_vec2d_independent+0x3b>
      15:      	nop	word ptr cs:[rax + rax]
      20:      	vmovups	xmm0, xmmword ptr [r10]
      25:      	vmovaps	xmmword ptr [rsp], xmm0
      2a:      	vmovups	xmmword ptr [rdx], xmm0
      2e:      	add	rcx, 0x28
      32:      	add	rdx, 0x10
      36:      	dec	r8
      39:      	je	0x5b <mag_select_vec2d_independent+0x5b>
      3b:      	cmp	byte ptr [rcx], 0x0
      3e:      	vmovups	xmm0, xmmword ptr [rcx + 0x8]
      43:      	vmovups	xmmword ptr [rax], xmm0
      47:      	vmovups	xmm0, xmmword ptr [rcx + 0x18]
      4c:      	vmovups	xmmword ptr [r9], xmm0
      51:      	mov	r10, r9
      54:      	jne	0x20 <mag_select_vec2d_independent+0x20>
      56:      	mov	r10, rax
      59:      	jmp	0x20 <mag_select_vec2d_independent+0x20>
      5b:      	add	rsp, 0x38
      5f:      	ret
0000000000000000 <mag_select_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0xc1 <mag_select_vec2f4_independent+0xc1>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <mag_select_vec2f4_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x88 <mag_select_vec2f4_independent+0x88>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	lea	r10, [rdx + 0x20]
      1e:      	xor	eax, eax
      20:      	mov	r11, rcx
      23:      	nop	word ptr cs:[rax + rax]
      30:      	vpmovzxbd	xmm0, dword ptr [r11]
      35:      	vpslld	xmm0, xmm0, 0x1f
      3a:      	vpmovsxdq	ymm0, xmm0
      3f:      	vmovupd	ymm1, ymmword ptr [r11 + 0x4]
      45:      	vblendvpd	ymm0, ymm1, ymmword ptr [r11 + 0x24], ymm0
      4c:      	vmovupd	ymmword ptr [r10 - 0x20], ymm0
      52:      	vpmovzxbd	xmm0, dword ptr [r11 + 0x44]
      58:      	vpslld	xmm0, xmm0, 0x1f
      5d:      	vpmovsxdq	ymm0, xmm0
      62:      	vmovupd	ymm1, ymmword ptr [r11 + 0x48]
      68:      	vblendvpd	ymm0, ymm1, ymmword ptr [r11 + 0x68], ymm0
      6f:      	vmovupd	ymmword ptr [r10], ymm0
      74:      	add	rax, 0x2
      78:      	add	r11, 0x88
      7f:      	add	r10, 0x40
      83:      	cmp	r9, rax
      86:      	jne	0x30 <mag_select_vec2f4_independent+0x30>
      88:      	test	r8b, 0x1
      8c:      	je	0xc1 <mag_select_vec2f4_independent+0xc1>
      8e:      	mov	r8, rax
      91:      	shl	r8, 0x6
      95:      	lea	r8, [r8 + 4*rax]
      99:      	vpmovzxbd	xmm0, dword ptr [rcx + r8]
      9f:      	shl	rax, 0x5
      a3:      	vpslld	xmm0, xmm0, 0x1f
      a8:      	vpmovsxdq	ymm0, xmm0
      ad:      	vmovupd	ymm1, ymmword ptr [rcx + r8 + 0x4]
      b4:      	vblendvpd	ymm0, ymm1, ymmword ptr [rcx + r8 + 0x24], ymm0
      bc:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      c1:      	vzeroupper
      c4:      	ret
0000000000000000 <mag_select_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0x60 <mag_select_vec2f8_independent+0x60>
       5:      	add	rdx, 0x20
       9:      	nop	dword ptr [rax]
      10:      	vpmovzxbd	xmm0, dword ptr [rcx]
      15:      	vpslld	xmm0, xmm0, 0x1f
      1a:      	vpmovsxdq	ymm0, xmm0
      1f:      	vmovupd	ymm1, ymmword ptr [rcx + 0x8]
      24:      	vmovupd	ymm2, ymmword ptr [rcx + 0x28]
      29:      	vblendvpd	ymm0, ymm1, ymmword ptr [rcx + 0x48], ymm0
      30:      	vpmovzxbd	xmm1, dword ptr [rcx + 0x4]
      36:      	vpslld	xmm1, xmm1, 0x1f
      3b:      	vpmovsxdq	ymm1, xmm1
      40:      	vblendvpd	ymm1, ymm2, ymmword ptr [rcx + 0x68], ymm1
      47:      	vmovupd	ymmword ptr [rdx - 0x20], ymm0
      4c:      	vmovupd	ymmword ptr [rdx], ymm1
      50:      	add	rcx, 0x88
      57:      	add	rdx, 0x40
      5b:      	dec	r8
      5e:      	jne	0x10 <mag_select_vec2f8_independent+0x10>
      60:      	vzeroupper
      63:      	ret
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
       3:      	je	0xcd <mag_step_vec2d2_independent+0xcd>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <mag_step_vec2d2_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x8d <mag_step_vec2d2_independent+0x8d>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x20
      20:      	xor	eax, eax
      22:      	vbroadcastss	xmm0, dword ptr [rip] # 0x2b <mag_step_vec2d2_independent+0x2b>
		0000000000000027:  IMAGE_REL_AMD64_REL32	__real@00000001
      2b:      	nop	dword ptr [rax + rax]
      30:      	vmovupd	ymm1, ymmword ptr [rcx + 2*r10 - 0x20]
      37:      	vcmplepd	ymm1, ymm1, ymmword ptr [rcx + 2*r10 - 0x40]
      3f:      	vextractf128	xmm2, ymm1, 0x1
      45:      	vshufps	xmm1, xmm1, xmm2, 0x88  # xmm1 = xmm1[0,2],xmm2[0,2]
      4a:      	vandps	xmm1, xmm1, xmm0
      4e:      	vcvtdq2pd	ymm1, xmm1
      52:      	vmovups	ymmword ptr [rdx + r10 - 0x20], ymm1
      59:      	vmovupd	ymm1, ymmword ptr [rcx + 2*r10 + 0x20]
      60:      	vcmplepd	ymm1, ymm1, ymmword ptr [rcx + 2*r10]
      67:      	vextractf128	xmm2, ymm1, 0x1
      6d:      	vshufps	xmm1, xmm1, xmm2, 0x88  # xmm1 = xmm1[0,2],xmm2[0,2]
      72:      	vandps	xmm1, xmm1, xmm0
      76:      	vcvtdq2pd	ymm1, xmm1
      7a:      	vmovups	ymmword ptr [rdx + r10], ymm1
      80:      	add	rax, 0x2
      84:      	add	r10, 0x40
      88:      	cmp	r9, rax
      8b:      	jne	0x30 <mag_step_vec2d2_independent+0x30>
      8d:      	test	r8b, 0x1
      91:      	je	0xcd <mag_step_vec2d2_independent+0xcd>
      93:      	mov	r8, rax
      96:      	shl	r8, 0x6
      9a:      	shl	rax, 0x5
      9e:      	vmovupd	ymm0, ymmword ptr [rcx + r8 + 0x20]
      a5:      	vcmplepd	ymm0, ymm0, ymmword ptr [rcx + r8]
      ac:      	vextractf128	xmm1, ymm0, 0x1
      b2:      	vshufps	xmm0, xmm0, xmm1, 0x88  # xmm0 = xmm0[0,2],xmm1[0,2]
      b7:      	vbroadcastss	xmm1, dword ptr [rip] # 0xc0 <mag_step_vec2d2_independent+0xc0>
		00000000000000bc:  IMAGE_REL_AMD64_REL32	__real@00000001
      c0:      	vandps	xmm0, xmm0, xmm1
      c4:      	vcvtdq2pd	ymm0, xmm0
      c8:      	vmovups	ymmword ptr [rdx + rax], ymm0
      cd:      	vzeroupper
      d0:      	ret
0000000000000000 <mag_step_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x73 <mag_step_vec2d4_independent+0x73>
       5:      	mov	eax, 0x20
       a:      	vbroadcastss	xmm0, dword ptr [rip] # 0x13 <mag_step_vec2d4_independent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@00000001
      13:      	nop	word ptr cs:[rax + rax]
      20:      	vmovupd	ymm1, ymmword ptr [rcx + 2*rax]
      25:      	vcmplepd	ymm1, ymm1, ymmword ptr [rcx + 2*rax - 0x40]
      2c:      	vextractf128	xmm2, ymm1, 0x1
      32:      	vshufps	xmm1, xmm1, xmm2, 0x88  # xmm1 = xmm1[0,2],xmm2[0,2]
      37:      	vandps	xmm1, xmm1, xmm0
      3b:      	vcvtdq2pd	ymm1, xmm1
      3f:      	vmovupd	ymm2, ymmword ptr [rcx + 2*rax + 0x20]
      45:      	vcmplepd	ymm2, ymm2, ymmword ptr [rcx + 2*rax - 0x20]
      4c:      	vextractf128	xmm3, ymm2, 0x1
      52:      	vshufps	xmm2, xmm2, xmm3, 0x88  # xmm2 = xmm2[0,2],xmm3[0,2]
      57:      	vandps	xmm2, xmm2, xmm0
      5b:      	vcvtdq2pd	ymm2, xmm2
      5f:      	vmovups	ymmword ptr [rdx + rax - 0x20], ymm1
      65:      	vmovups	ymmword ptr [rdx + rax], ymm2
      6a:      	add	rax, 0x40
      6e:      	dec	r8
      71:      	jne	0x20 <mag_step_vec2d4_independent+0x20>
      73:      	vzeroupper
      76:      	ret
0000000000000000 <mag_step_vec2d8_independent>:
       0:      	test	r8, r8
       3:      	je	0xc9 <mag_step_vec2d8_independent+0xc9>
       9:      	mov	eax, 0x60
       e:      	vbroadcastss	xmm0, dword ptr [rip] # 0x17 <mag_step_vec2d8_independent+0x17>
		0000000000000013:  IMAGE_REL_AMD64_REL32	__real@00000001
      17:      	nop	word ptr [rax + rax]
      20:      	vmovupd	ymm1, ymmword ptr [rcx + 2*rax - 0x40]
      26:      	vcmplepd	ymm1, ymm1, ymmword ptr [rcx + 2*rax - 0xc0]
      30:      	vmovupd	ymm2, ymmword ptr [rcx + 2*rax - 0x20]
      36:      	vextractf128	xmm3, ymm1, 0x1
      3c:      	vshufps	xmm1, xmm1, xmm3, 0x88  # xmm1 = xmm1[0,2],xmm3[0,2]
      41:      	vandps	xmm1, xmm1, xmm0
      45:      	vcvtdq2pd	ymm1, xmm1
      49:      	vcmplepd	ymm2, ymm2, ymmword ptr [rcx + 2*rax - 0xa0]
      53:      	vmovupd	ymm3, ymmword ptr [rcx + 2*rax]
      58:      	vextractf128	xmm4, ymm2, 0x1
      5e:      	vshufps	xmm2, xmm2, xmm4, 0x88  # xmm2 = xmm2[0,2],xmm4[0,2]
      63:      	vandps	xmm2, xmm2, xmm0
      67:      	vcvtdq2pd	ymm2, xmm2
      6b:      	vcmplepd	ymm3, ymm3, ymmword ptr [rcx + 2*rax - 0x80]
      72:      	vmovupd	ymm4, ymmword ptr [rcx + 2*rax + 0x20]
      78:      	vextractf128	xmm5, ymm3, 0x1
      7e:      	vshufps	xmm3, xmm3, xmm5, 0x88  # xmm3 = xmm3[0,2],xmm5[0,2]
      83:      	vandps	xmm3, xmm3, xmm0
      87:      	vcvtdq2pd	ymm3, xmm3
      8b:      	vcmplepd	ymm4, ymm4, ymmword ptr [rcx + 2*rax - 0x60]
      92:      	vextractf128	xmm5, ymm4, 0x1
      98:      	vshufps	xmm4, xmm4, xmm5, 0x88  # xmm4 = xmm4[0,2],xmm5[0,2]
      9d:      	vandps	xmm4, xmm4, xmm0
      a1:      	vcvtdq2pd	ymm4, xmm4
      a5:      	vmovups	ymmword ptr [rdx + rax - 0x60], ymm1
      ab:      	vmovups	ymmword ptr [rdx + rax - 0x40], ymm2
      b1:      	vmovups	ymmword ptr [rdx + rax - 0x20], ymm3
      b7:      	vmovups	ymmword ptr [rdx + rax], ymm4
      bc:      	sub	rax, -0x80
      c0:      	dec	r8
      c3:      	jne	0x20 <mag_step_vec2d8_independent+0x20>
      c9:      	vzeroupper
      cc:      	ret
0000000000000000 <mag_step_vec2d_independent>:
       0:      	sub	rsp, 0x18
       4:      	vmovapd	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0x1da <mag_step_vec2d_independent+0x1da>
      12:      	cmp	r8, 0x8
      16:      	jb	0x42 <mag_step_vec2d_independent+0x42>
      18:      	mov	rax, r8
      1b:      	shl	rax, 0x4
      1f:      	add	rax, rdx
      22:      	mov	r9, r8
      25:      	shl	r9, 0x5
      29:      	add	r9, rcx
      2c:      	cmp	rdx, r9
      2f:      	setb	r9b
      33:      	cmp	rcx, rax
      36:      	setb	al
      39:      	test	r9b, al
      3c:      	je	0x10d <mag_step_vec2d_independent+0x10d>
      42:      	xor	eax, eax
      44:      	mov	r9, rax
      47:      	or	r9, 0x1
      4b:      	test	r8b, 0x1
      4f:      	je	0x88 <mag_step_vec2d_independent+0x88>
      51:      	mov	r10, rax
      54:      	shl	r10, 0x5
      58:      	shl	rax, 0x4
      5c:      	vmovupd	xmm0, xmmword ptr [rcx + r10 + 0x10]
      63:      	vcmplepd	xmm0, xmm0, xmmword ptr [rcx + r10]
      6a:      	vshufps	xmm0, xmm0, xmm0, 0xe8  # xmm0 = xmm0[0,2,2,3]
      6f:      	vbroadcastss	xmm1, dword ptr [rip] # 0x78 <mag_step_vec2d_independent+0x78>
		0000000000000074:  IMAGE_REL_AMD64_REL32	__real@00000001
      78:      	vandpd	xmm0, xmm0, xmm1
      7c:      	vcvtdq2pd	xmm0, xmm0
      80:      	vmovdqu	xmmword ptr [rdx + rax], xmm0
      85:      	mov	rax, r9
      88:      	cmp	r8, r9
      8b:      	je	0x1da <mag_step_vec2d_independent+0x1da>
      91:      	sub	r8, rax
      94:      	mov	r9, rax
      97:      	shl	r9, 0x5
      9b:      	add	rcx, r9
      9e:      	shl	rax, 0x4
      a2:      	add	rdx, rax
      a5:      	mov	eax, 0x10
      aa:      	vbroadcastss	xmm0, dword ptr [rip] # 0xb3 <mag_step_vec2d_independent+0xb3>
		00000000000000af:  IMAGE_REL_AMD64_REL32	__real@00000001
      b3:      	nop	word ptr cs:[rax + rax]
      c0:      	vmovupd	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      c6:      	vcmplepd	xmm1, xmm1, xmmword ptr [rcx + 2*rax - 0x20]
      cd:      	vshufps	xmm1, xmm1, xmm1, 0xe8  # xmm1 = xmm1[0,2,2,3]
      d2:      	vandpd	xmm1, xmm1, xmm0
      d6:      	vcvtdq2pd	xmm1, xmm1
      da:      	vmovups	xmmword ptr [rdx + rax - 0x10], xmm1
      e0:      	vmovupd	xmm1, xmmword ptr [rcx + 2*rax + 0x10]
      e6:      	vcmplepd	xmm1, xmm1, xmmword ptr [rcx + 2*rax]
      ec:      	vshufps	xmm1, xmm1, xmm1, 0xe8  # xmm1 = xmm1[0,2,2,3]
      f1:      	vandpd	xmm1, xmm1, xmm0
      f5:      	vcvtdq2pd	xmm1, xmm1
      f9:      	vmovupd	xmmword ptr [rdx + rax], xmm1
      fe:      	add	rax, 0x20
     102:      	add	r8, -0x2
     106:      	jne	0xc0 <mag_step_vec2d_independent+0xc0>
     108:      	jmp	0x1da <mag_step_vec2d_independent+0x1da>
     10d:      	mov	rax, r8
     110:      	and	rax, -0x4
     114:      	xor	r9d, r9d
     117:      	vpbroadcastd	ymm0, dword ptr [rip] # 0x120 <mag_step_vec2d_independent+0x120>
		000000000000011c:  IMAGE_REL_AMD64_REL32	__real@00000001
     120:      	mov	r10, rax
     123:      	nop	word ptr cs:[rax + rax]
     130:      	vmovupd	ymm1, ymmword ptr [rcx + 2*r9]
     136:      	vmovupd	ymm2, ymmword ptr [rcx + 2*r9 + 0x20]
     13d:      	vmovupd	ymm3, ymmword ptr [rcx + 2*r9 + 0x40]
     144:      	vmovupd	ymm4, ymmword ptr [rcx + 2*r9 + 0x60]
     14b:      	vperm2f128	ymm5, ymm1, ymm3, 0x20 # ymm5 = ymm1[0,1],ymm3[0,1]
     151:      	vperm2f128	ymm6, ymm2, ymm4, 0x20 # ymm6 = ymm2[0,1],ymm4[0,1]
     157:      	vperm2f128	ymm1, ymm1, ymm3, 0x31 # ymm1 = ymm1[2,3],ymm3[2,3]
     15d:      	vperm2f128	ymm2, ymm2, ymm4, 0x31 # ymm2 = ymm2[2,3],ymm4[2,3]
     163:      	vunpcklpd	ymm3, ymm5, ymm6 # ymm3 = ymm5[0],ymm6[0],ymm5[2],ymm6[2]
     167:      	vunpcklpd	ymm4, ymm1, ymm2 # ymm4 = ymm1[0],ymm2[0],ymm1[2],ymm2[2]
     16b:      	vcmplepd	ymm3, ymm4, ymm3
     170:      	vunpckhpd	ymm4, ymm5, ymm6 # ymm4 = ymm5[1],ymm6[1],ymm5[3],ymm6[3]
     174:      	vunpckhpd	ymm1, ymm1, ymm2 # ymm1 = ymm1[1],ymm2[1],ymm1[3],ymm2[3]
     178:      	vcmplepd	ymm1, ymm1, ymm4
     17d:      	vextractf128	xmm2, ymm3, 0x1
     183:      	vshufps	xmm2, xmm3, xmm2, 0x88  # xmm2 = xmm3[0,2],xmm2[0,2]
     188:      	vpackssdw	xmm2, xmm2, xmm2
     18c:      	vextractf128	xmm3, ymm1, 0x1
     192:      	vshufps	xmm1, xmm1, xmm3, 0x88  # xmm1 = xmm1[0,2],xmm3[0,2]
     197:      	vpackssdw	xmm1, xmm1, xmm1
     19b:      	vpunpcklwd	xmm1, xmm2, xmm1 # xmm1 = xmm2[0],xmm1[0],xmm2[1],xmm1[1],xmm2[2],xmm1[2],xmm2[3],xmm1[3]
     19f:      	vpmovzxwd	ymm1, xmm1      # ymm1 = xmm1[0],zero,xmm1[1],zero,xmm1[2],zero,xmm1[3],zero,xmm1[4],zero,xmm1[5],zero,xmm1[6],zero,xmm1[7],zero
     1a4:      	vpand	ymm1, ymm1, ymm0
     1a8:      	vcvtdq2pd	ymm2, xmm1
     1ac:      	vextracti128	xmm1, ymm1, 0x1
     1b2:      	vcvtdq2pd	ymm1, xmm1
     1b6:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm1
     1bd:      	vmovups	ymmword ptr [rdx + r9], ymm2
     1c3:      	add	r9, 0x40
     1c7:      	add	r10, -0x4
     1cb:      	jne	0x130 <mag_step_vec2d_independent+0x130>
     1d1:      	cmp	r8, rax
     1d4:      	jne	0x44 <mag_step_vec2d_independent+0x44>
     1da:      	vmovaps	xmm6, xmmword ptr [rsp]
     1df:      	add	rsp, 0x18
     1e3:      	vzeroupper
     1e6:      	ret
0000000000000000 <mag_step_vec2f4_independent>:
       0:      	sub	rsp, 0xb8
       7:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0x90], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0x80], xmm13
      22:      	vmovaps	xmmword ptr [rsp + 0x70], xmm12
      28:      	vmovaps	xmmword ptr [rsp + 0x60], xmm11
      2e:      	vmovaps	xmmword ptr [rsp + 0x50], xmm10
      34:      	vmovaps	xmmword ptr [rsp + 0x40], xmm9
      3a:      	vmovaps	xmmword ptr [rsp + 0x30], xmm8
      40:      	vmovaps	xmmword ptr [rsp + 0x20], xmm7
      46:      	vmovaps	xmmword ptr [rsp + 0x10], xmm6
      4c:      	test	r8, r8
      4f:      	je	0x13b <mag_step_vec2f4_independent+0x13b>
      55:      	cmp	r8, 0x4
      59:      	jb	0x85 <mag_step_vec2f4_independent+0x85>
      5b:      	mov	rax, r8
      5e:      	shl	rax, 0x5
      62:      	add	rax, rdx
      65:      	mov	r9, r8
      68:      	shl	r9, 0x6
      6c:      	add	r9, rcx
      6f:      	cmp	rdx, r9
      72:      	setb	r9b
      76:      	cmp	rcx, rax
      79:      	setb	al
      7c:      	test	r9b, al
      7f:      	je	0x18b <mag_step_vec2f4_independent+0x18b>
      85:      	xor	eax, eax
      87:      	sub	r8, rax
      8a:      	shl	rax, 0x5
      8e:      	vbroadcastss	ymm0, dword ptr [rip] # 0x97 <mag_step_vec2f4_independent+0x97>
		0000000000000093:  IMAGE_REL_AMD64_REL32	__real@3f800000
      97:      	nop	word ptr [rax + rax]
      a0:      	vmovdqu	ymm1, ymmword ptr [rcx + 2*rax]
      a5:      	vmovdqu	ymm2, ymmword ptr [rcx + 2*rax + 0x20]
      ab:      	vpsrlq	ymm3, ymm2, 0x20
      b0:      	vpmovzxdq	ymm4, xmmword ptr [rcx + 2*rax + 0x20]
      b7:      	vpermq	ymm5, ymm2, 0xd4        # ymm5 = ymm2[0,1,1,3]
      bd:      	vpblendd	ymm4, ymm5, ymm4, 0xcc  # ymm4 = ymm5[0,1],ymm4[2,3],ymm5[4,5],ymm4[6,7]
      c3:      	vpermq	ymm2, ymm2, 0xf6        # ymm2 = ymm2[2,1,3,3]
      c9:      	vpermq	ymm3, ymm3, 0xe8        # ymm3 = ymm3[0,2,2,3]
      cf:      	vpblendd	ymm2, ymm2, ymm3, 0xcc  # ymm2 = ymm2[0,1],ymm3[2,3],ymm2[4,5],ymm3[6,7]
      d5:      	vperm2i128	ymm3, ymm4, ymm2, 0x31 # ymm3 = ymm4[2,3],ymm2[2,3]
      db:      	vinserti128	ymm2, ymm4, xmm2, 0x1
      e1:      	vshufps	ymm2, ymm2, ymm3, 0x88  # ymm2 = ymm2[0,2],ymm3[0,2],ymm2[4,6],ymm3[4,6]
      e6:      	vpsrlq	ymm3, ymm1, 0x20
      eb:      	vpmovzxdq	ymm4, xmmword ptr [rcx + 2*rax]
      f1:      	vpermq	ymm5, ymm1, 0xd4        # ymm5 = ymm1[0,1,1,3]
      f7:      	vpblendd	ymm4, ymm5, ymm4, 0xcc  # ymm4 = ymm5[0,1],ymm4[2,3],ymm5[4,5],ymm4[6,7]
      fd:      	vpermq	ymm1, ymm1, 0xf6        # ymm1 = ymm1[2,1,3,3]
     103:      	vpermq	ymm3, ymm3, 0xe8        # ymm3 = ymm3[0,2,2,3]
     109:      	vpblendd	ymm1, ymm1, ymm3, 0xcc  # ymm1 = ymm1[0,1],ymm3[2,3],ymm1[4,5],ymm3[6,7]
     10f:      	vperm2i128	ymm3, ymm4, ymm1, 0x31 # ymm3 = ymm4[2,3],ymm1[2,3]
     115:      	vinserti128	ymm1, ymm4, xmm1, 0x1
     11b:      	vshufps	ymm1, ymm1, ymm3, 0x88  # ymm1 = ymm1[0,2],ymm3[0,2],ymm1[4,6],ymm3[4,6]
     120:      	vcmpleps	ymm1, ymm2, ymm1
     125:      	vandps	ymm1, ymm1, ymm0
     129:      	vmovups	ymmword ptr [rdx + rax], ymm1
     12e:      	add	rax, 0x20
     132:      	dec	r8
     135:      	jne	0xa0 <mag_step_vec2f4_independent+0xa0>
     13b:      	vmovaps	xmm6, xmmword ptr [rsp + 0x10]
     141:      	vmovaps	xmm7, xmmword ptr [rsp + 0x20]
     147:      	vmovaps	xmm8, xmmword ptr [rsp + 0x30]
     14d:      	vmovaps	xmm9, xmmword ptr [rsp + 0x40]
     153:      	vmovaps	xmm10, xmmword ptr [rsp + 0x50]
     159:      	vmovaps	xmm11, xmmword ptr [rsp + 0x60]
     15f:      	vmovaps	xmm12, xmmword ptr [rsp + 0x70]
     165:      	vmovaps	xmm13, xmmword ptr [rsp + 0x80]
     16e:      	vmovaps	xmm14, xmmword ptr [rsp + 0x90]
     177:      	vmovaps	xmm15, xmmword ptr [rsp + 0xa0]
     180:      	add	rsp, 0xb8
     187:      	vzeroupper
     18a:      	ret
     18b:      	mov	rax, r8
     18e:      	and	rax, -0x4
     192:      	xor	r9d, r9d
     195:      	mov	r10, rax
     198:      	nop	dword ptr [rax + rax]
     1a0:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xc0]
     1aa:      	vmovsd	xmm1, qword ptr [rcx + 2*r9 + 0x80]
     1b4:      	vmovlhps	xmm5, xmm1, xmm0        # xmm5 = xmm1[0],xmm0[0]
     1b8:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x40]
     1bf:      	vmovsd	xmm1, qword ptr [rcx + 2*r9]
     1c5:      	vmovlhps	xmm9, xmm1, xmm0        # xmm9 = xmm1[0],xmm0[0]
     1c9:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xe0]
     1d3:      	vmovsd	xmm1, qword ptr [rcx + 2*r9 + 0xa0]
     1dd:      	vmovlhps	xmm0, xmm1, xmm0        # xmm0 = xmm1[0],xmm0[0]
     1e1:      	vmovaps	xmmword ptr [rsp], xmm0
     1e6:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x60]
     1ed:      	vmovsd	xmm1, qword ptr [rcx + 2*r9 + 0x20]
     1f4:      	vmovlhps	xmm6, xmm1, xmm0        # xmm6 = xmm1[0],xmm0[0]
     1f8:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xc8]
     202:      	vmovsd	xmm1, qword ptr [rcx + 2*r9 + 0x88]
     20c:      	vmovlhps	xmm13, xmm1, xmm0       # xmm13 = xmm1[0],xmm0[0]
     210:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x48]
     217:      	vmovsd	xmm1, qword ptr [rcx + 2*r9 + 0x8]
     21e:      	vmovlhps	xmm1, xmm1, xmm0        # xmm1 = xmm1[0],xmm0[0]
     222:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xe8]
     22c:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0xa8]
     236:      	vmovlhps	xmm11, xmm2, xmm0       # xmm11 = xmm2[0],xmm0[0]
     23a:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x68]
     241:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x28]
     248:      	vmovlhps	xmm14, xmm2, xmm0       # xmm14 = xmm2[0],xmm0[0]
     24c:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xd0]
     256:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x90]
     260:      	vmovlhps	xmm7, xmm2, xmm0        # xmm7 = xmm2[0],xmm0[0]
     264:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x50]
     26b:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x10]
     272:      	vmovlhps	xmm10, xmm2, xmm0       # xmm10 = xmm2[0],xmm0[0]
     276:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xf0]
     280:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0xb0]
     28a:      	vmovlhps	xmm4, xmm2, xmm0        # xmm4 = xmm2[0],xmm0[0]
     28e:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x70]
     295:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x30]
     29c:      	vmovlhps	xmm8, xmm2, xmm0        # xmm8 = xmm2[0],xmm0[0]
     2a0:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xd8]
     2aa:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x98]
     2b4:      	vmovlhps	xmm15, xmm2, xmm0       # xmm15 = xmm2[0],xmm0[0]
     2b8:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x58]
     2bf:      	vmovsd	xmm2, qword ptr [rcx + 2*r9 + 0x18]
     2c6:      	vmovlhps	xmm2, xmm2, xmm0        # xmm2 = xmm2[0],xmm0[0]
     2ca:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0xf8]
     2d4:      	vmovsd	xmm12, qword ptr [rcx + 2*r9 + 0xb8]
     2de:      	vmovlhps	xmm12, xmm12, xmm0      # xmm12 = xmm12[0],xmm0[0]
     2e2:      	vmovsd	xmm0, qword ptr [rcx + 2*r9 + 0x78]
     2e9:      	vmovsd	xmm3, qword ptr [rcx + 2*r9 + 0x38]
     2f0:      	vmovlhps	xmm0, xmm3, xmm0        # xmm0 = xmm3[0],xmm0[0]
     2f4:      	vshufps	xmm3, xmm9, xmm5, 0xdd  # xmm3 = xmm9[1,3],xmm5[1,3]
     2f9:      	vshufps	xmm5, xmm9, xmm5, 0x88  # xmm5 = xmm9[0,2],xmm5[0,2]
     2fe:      	vinsertf128	ymm3, ymm5, xmm3, 0x1
     304:      	vshufps	xmm5, xmm1, xmm13, 0xdd # xmm5 = xmm1[1,3],xmm13[1,3]
     30a:      	vshufps	xmm1, xmm1, xmm13, 0x88 # xmm1 = xmm1[0,2],xmm13[0,2]
     310:      	vinsertf128	ymm1, ymm1, xmm5, 0x1
     316:      	vmovaps	xmm9, xmmword ptr [rsp]
     31b:      	vshufps	xmm5, xmm6, xmm9, 0xdd  # xmm5 = xmm6[1,3],xmm9[1,3]
     321:      	vshufps	xmm6, xmm6, xmm9, 0x88  # xmm6 = xmm6[0,2],xmm9[0,2]
     327:      	vinsertf128	ymm5, ymm6, xmm5, 0x1
     32d:      	vcmpleps	ymm3, ymm5, ymm3
     332:      	vshufps	xmm5, xmm14, xmm11, 0xdd # xmm5 = xmm14[1,3],xmm11[1,3]
     338:      	vshufps	xmm6, xmm14, xmm11, 0x88 # xmm6 = xmm14[0,2],xmm11[0,2]
     33e:      	vinsertf128	ymm5, ymm6, xmm5, 0x1
     344:      	vcmpleps	ymm1, ymm5, ymm1
     349:      	vpackssdw	ymm1, ymm3, ymm1
     34d:      	vextracti128	xmm3, ymm1, 0x1
     353:      	vpacksswb	xmm1, xmm1, xmm3
     357:      	vshufps	xmm3, xmm10, xmm7, 0xdd # xmm3 = xmm10[1,3],xmm7[1,3]
     35c:      	vshufps	xmm5, xmm10, xmm7, 0x88 # xmm5 = xmm10[0,2],xmm7[0,2]
     361:      	vinsertf128	ymm3, ymm5, xmm3, 0x1
     367:      	vshufps	xmm5, xmm2, xmm15, 0xdd # xmm5 = xmm2[1,3],xmm15[1,3]
     36d:      	vshufps	xmm2, xmm2, xmm15, 0x88 # xmm2 = xmm2[0,2],xmm15[0,2]
     373:      	vinsertf128	ymm2, ymm2, xmm5, 0x1
     379:      	vshufps	xmm5, xmm8, xmm4, 0xdd  # xmm5 = xmm8[1,3],xmm4[1,3]
     37e:      	vshufps	xmm4, xmm8, xmm4, 0x88  # xmm4 = xmm8[0,2],xmm4[0,2]
     383:      	vinsertf128	ymm4, ymm4, xmm5, 0x1
     389:      	vcmpleps	ymm3, ymm4, ymm3
     38e:      	vshufps	xmm4, xmm0, xmm12, 0xdd # xmm4 = xmm0[1,3],xmm12[1,3]
     394:      	vshufps	xmm0, xmm0, xmm12, 0x88 # xmm0 = xmm0[0,2],xmm12[0,2]
     39a:      	vinsertf128	ymm0, ymm0, xmm4, 0x1
     3a0:      	vpshufd	xmm1, xmm1, 0xd8        # xmm1 = xmm1[0,2,1,3]
     3a5:      	vcmpleps	ymm0, ymm0, ymm2
     3aa:      	vpackssdw	ymm0, ymm3, ymm0
     3ae:      	vextracti128	xmm2, ymm0, 0x1
     3b4:      	vpacksswb	xmm0, xmm0, xmm2
     3b8:      	vpshufd	xmm0, xmm0, 0xd8        # xmm0 = xmm0[0,2,1,3]
     3bd:      	vmovq	xmm3, qword ptr [rip]   # 0x3c5 <mag_step_vec2f4_independent+0x3c5>
		00000000000003c1:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000d0905010c080400
     3c5:      	vpshufb	xmm2, xmm0, xmm3
     3ca:      	vpshufb	xmm3, xmm1, xmm3
     3cf:      	vpunpckldq	xmm2, xmm3, xmm2 # xmm2 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     3d3:      	vpbroadcastb	xmm3, byte ptr [rip + 0x1] # 0x3dd <mag_step_vec2f4_independent+0x3dd>
		00000000000003d8:  IMAGE_REL_AMD64_REL32	.rdata
     3dc:      	vpand	xmm2, xmm2, xmm3
     3e0:      	vmovq	xmm4, qword ptr [rip]   # 0x3e8 <mag_step_vec2f4_independent+0x3e8>
		00000000000003e4:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000f0b07030e0a0602
     3e8:      	vpshufb	xmm0, xmm0, xmm4
     3ed:      	vpshufb	xmm1, xmm1, xmm4
     3f2:      	vpunpckldq	xmm0, xmm1, xmm0 # xmm0 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     3f6:      	vpand	xmm0, xmm0, xmm3
     3fa:      	vpmovzxbd	ymm1, xmm0      # ymm1 = xmm0[0],zero,zero,zero,xmm0[1],zero,zero,zero,xmm0[2],zero,zero,zero,xmm0[3],zero,zero,zero,xmm0[4],zero,zero,zero,xmm0[5],zero,zero,zero,xmm0[6],zero,zero,zero,xmm0[7],zero,zero,zero
     3ff:      	vcvtdq2ps	ymm1, ymm1
     403:      	vmovups	ymmword ptr [rdx + r9 + 0x40], ymm1
     40a:      	vpmovzxbd	ymm1, xmm2      # ymm1 = xmm2[0],zero,zero,zero,xmm2[1],zero,zero,zero,xmm2[2],zero,zero,zero,xmm2[3],zero,zero,zero,xmm2[4],zero,zero,zero,xmm2[5],zero,zero,zero,xmm2[6],zero,zero,zero,xmm2[7],zero,zero,zero
     40f:      	vcvtdq2ps	ymm1, ymm1
     413:      	vmovups	ymmword ptr [rdx + r9], ymm1
     419:      	vpshufd	xmm0, xmm0, 0xee        # xmm0 = xmm0[2,3,2,3]
     41e:      	vpmovzxbd	ymm0, xmm0      # ymm0 = xmm0[0],zero,zero,zero,xmm0[1],zero,zero,zero,xmm0[2],zero,zero,zero,xmm0[3],zero,zero,zero,xmm0[4],zero,zero,zero,xmm0[5],zero,zero,zero,xmm0[6],zero,zero,zero,xmm0[7],zero,zero,zero
     423:      	vcvtdq2ps	ymm0, ymm0
     427:      	vmovups	ymmword ptr [rdx + r9 + 0x60], ymm0
     42e:      	vpshufd	xmm0, xmm2, 0xee        # xmm0 = xmm2[2,3,2,3]
     433:      	vpmovzxbd	ymm0, xmm0      # ymm0 = xmm0[0],zero,zero,zero,xmm0[1],zero,zero,zero,xmm0[2],zero,zero,zero,xmm0[3],zero,zero,zero,xmm0[4],zero,zero,zero,xmm0[5],zero,zero,zero,xmm0[6],zero,zero,zero,xmm0[7],zero,zero,zero
     438:      	vcvtdq2ps	ymm0, ymm0
     43c:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm0
     443:      	sub	r9, -0x80
     447:      	add	r10, -0x4
     44b:      	jne	0x1a0 <mag_step_vec2f4_independent+0x1a0>
     451:      	cmp	r8, rax
     454:      	je	0x13b <mag_step_vec2f4_independent+0x13b>
     45a:      	jmp	0x87 <mag_step_vec2f4_independent+0x87>
0000000000000000 <mag_step_vec2f8_independent>:
       0:      	sub	rsp, 0x28
       4:      	vmovdqa	xmmword ptr [rsp + 0x10], xmm7
       a:      	vmovdqa	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0x15c <mag_step_vec2f8_independent+0x15c>
      18:      	mov	eax, 0x20
      1d:      	vbroadcastss	ymm0, dword ptr [rip] # 0x26 <mag_step_vec2f8_independent+0x26>
		0000000000000022:  IMAGE_REL_AMD64_REL32	__real@3f800000
      26:      	nop	word ptr cs:[rax + rax]
      30:      	vmovdqu	ymm2, ymmword ptr [rcx + 2*rax - 0x40]
      36:      	vmovdqu	ymm1, ymmword ptr [rcx + 2*rax - 0x20]
      3c:      	vmovdqu	ymm3, ymmword ptr [rcx + 2*rax]
      41:      	vmovdqu	ymm4, ymmword ptr [rcx + 2*rax + 0x20]
      47:      	vpsrlq	ymm5, ymm3, 0x20
      4c:      	vpmovzxdq	ymm6, xmmword ptr [rcx + 2*rax]
      52:      	vpermq	ymm7, ymm3, 0xd4        # ymm7 = ymm3[0,1,1,3]
      58:      	vpblendd	ymm6, ymm7, ymm6, 0xcc  # ymm6 = ymm7[0,1],ymm6[2,3],ymm7[4,5],ymm6[6,7]
      5e:      	vpermq	ymm3, ymm3, 0xf6        # ymm3 = ymm3[2,1,3,3]
      64:      	vpermq	ymm5, ymm5, 0xe8        # ymm5 = ymm5[0,2,2,3]
      6a:      	vpblendd	ymm3, ymm3, ymm5, 0xcc  # ymm3 = ymm3[0,1],ymm5[2,3],ymm3[4,5],ymm5[6,7]
      70:      	vperm2i128	ymm5, ymm6, ymm3, 0x31 # ymm5 = ymm6[2,3],ymm3[2,3]
      76:      	vinserti128	ymm3, ymm6, xmm3, 0x1
      7c:      	vshufps	ymm3, ymm3, ymm5, 0x88  # ymm3 = ymm3[0,2],ymm5[0,2],ymm3[4,6],ymm5[4,6]
      81:      	vpsrlq	ymm5, ymm2, 0x20
      86:      	vpmovzxdq	ymm6, xmmword ptr [rcx + 2*rax - 0x40]
      8d:      	vpermq	ymm7, ymm2, 0xd4        # ymm7 = ymm2[0,1,1,3]
      93:      	vpblendd	ymm6, ymm7, ymm6, 0xcc  # ymm6 = ymm7[0,1],ymm6[2,3],ymm7[4,5],ymm6[6,7]
      99:      	vpermq	ymm2, ymm2, 0xf6        # ymm2 = ymm2[2,1,3,3]
      9f:      	vpermq	ymm5, ymm5, 0xe8        # ymm5 = ymm5[0,2,2,3]
      a5:      	vpblendd	ymm2, ymm2, ymm5, 0xcc  # ymm2 = ymm2[0,1],ymm5[2,3],ymm2[4,5],ymm5[6,7]
      ab:      	vperm2i128	ymm5, ymm6, ymm2, 0x31 # ymm5 = ymm6[2,3],ymm2[2,3]
      b1:      	vinserti128	ymm2, ymm6, xmm2, 0x1
      b7:      	vshufps	ymm2, ymm2, ymm5, 0x88  # ymm2 = ymm2[0,2],ymm5[0,2],ymm2[4,6],ymm5[4,6]
      bc:      	vcmpleps	ymm2, ymm3, ymm2
      c1:      	vandps	ymm2, ymm2, ymm0
      c5:      	vpsrlq	ymm3, ymm4, 0x20
      ca:      	vpmovzxdq	ymm5, xmmword ptr [rcx + 2*rax + 0x20]
      d1:      	vpermq	ymm6, ymm4, 0xd4        # ymm6 = ymm4[0,1,1,3]
      d7:      	vpblendd	ymm5, ymm6, ymm5, 0xcc  # ymm5 = ymm6[0,1],ymm5[2,3],ymm6[4,5],ymm5[6,7]
      dd:      	vpermq	ymm4, ymm4, 0xf6        # ymm4 = ymm4[2,1,3,3]
      e3:      	vpermq	ymm3, ymm3, 0xe8        # ymm3 = ymm3[0,2,2,3]
      e9:      	vpblendd	ymm3, ymm4, ymm3, 0xcc  # ymm3 = ymm4[0,1],ymm3[2,3],ymm4[4,5],ymm3[6,7]
      ef:      	vperm2i128	ymm4, ymm5, ymm3, 0x31 # ymm4 = ymm5[2,3],ymm3[2,3]
      f5:      	vinserti128	ymm3, ymm5, xmm3, 0x1
      fb:      	vshufps	ymm3, ymm3, ymm4, 0x88  # ymm3 = ymm3[0,2],ymm4[0,2],ymm3[4,6],ymm4[4,6]
     100:      	vpsrlq	ymm4, ymm1, 0x20
     105:      	vpmovzxdq	ymm5, xmmword ptr [rcx + 2*rax - 0x20]
     10c:      	vpermq	ymm6, ymm1, 0xd4        # ymm6 = ymm1[0,1,1,3]
     112:      	vpblendd	ymm5, ymm6, ymm5, 0xcc  # ymm5 = ymm6[0,1],ymm5[2,3],ymm6[4,5],ymm5[6,7]
     118:      	vpermq	ymm1, ymm1, 0xf6        # ymm1 = ymm1[2,1,3,3]
     11e:      	vpermq	ymm4, ymm4, 0xe8        # ymm4 = ymm4[0,2,2,3]
     124:      	vpblendd	ymm1, ymm1, ymm4, 0xcc  # ymm1 = ymm1[0,1],ymm4[2,3],ymm1[4,5],ymm4[6,7]
     12a:      	vperm2i128	ymm4, ymm5, ymm1, 0x31 # ymm4 = ymm5[2,3],ymm1[2,3]
     130:      	vinserti128	ymm1, ymm5, xmm1, 0x1
     136:      	vshufps	ymm1, ymm1, ymm4, 0x88  # ymm1 = ymm1[0,2],ymm4[0,2],ymm1[4,6],ymm4[4,6]
     13b:      	vcmpleps	ymm1, ymm3, ymm1
     140:      	vandps	ymm1, ymm1, ymm0
     144:      	vmovups	ymmword ptr [rdx + rax - 0x20], ymm2
     14a:      	vmovups	ymmword ptr [rdx + rax], ymm1
     14f:      	add	rax, 0x40
     153:      	dec	r8
     156:      	jne	0x30 <mag_step_vec2f8_independent+0x30>
     15c:      	vmovaps	xmm6, xmmword ptr [rsp]
     161:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     167:      	add	rsp, 0x28
     16b:      	vzeroupper
     16e:      	ret
0000000000000000 <mag_step_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x8e <mag_step_vec2f_independent+0x8e>
       9:      	cmp	r8, 0x4
       d:      	jb	0x2f <mag_step_vec2f_independent+0x2f>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	mov	r9, r8
      16:      	shl	r9, 0x4
      1a:      	add	r9, rcx
      1d:      	cmp	rdx, r9
      20:      	setb	r9b
      24:      	cmp	rcx, rax
      27:      	setb	al
      2a:      	test	r9b, al
      2d:      	je	0x92 <mag_step_vec2f_independent+0x92>
      2f:      	xor	eax, eax
      31:      	mov	r9, rax
      34:      	shl	r9, 0x4
      38:      	add	rcx, r9
      3b:      	add	rcx, 0x8
      3f:      	vmovss	xmm0, dword ptr [rip]   # 0x47 <mag_step_vec2f_independent+0x47>
		0000000000000043:  IMAGE_REL_AMD64_REL32	__real@3f800000
      47:      	nop	word ptr [rax + rax]
      50:      	vmovss	xmm1, dword ptr [rcx]
      54:      	vmovss	xmm2, dword ptr [rcx + 0x4]
      59:      	vcmpless	xmm1, xmm1, dword ptr [rcx - 0x8]
      5f:      	vandps	xmm1, xmm1, xmm0
      63:      	vcmpless	xmm2, xmm2, dword ptr [rcx - 0x4]
      69:      	vandps	xmm2, xmm2, xmm0
      6d:      	vmovd	r9d, xmm1
      72:      	vmovd	r10d, xmm2
      77:      	shl	r10, 0x20
      7b:      	or	r9, r10
      7e:      	mov	qword ptr [rdx + 8*rax], r9
      82:      	inc	rax
      85:      	add	rcx, 0x10
      89:      	cmp	r8, rax
      8c:      	jne	0x50 <mag_step_vec2f_independent+0x50>
      8e:      	vzeroupper
      91:      	ret
      92:      	mov	rax, r8
      95:      	and	rax, -0x4
      99:      	xor	r9d, r9d
      9c:      	vbroadcastss	xmm0, dword ptr [rip] # 0xa5 <mag_step_vec2f_independent+0xa5>
		00000000000000a1:  IMAGE_REL_AMD64_REL32	__real@3f800000
      a5:      	mov	r10, rcx
      a8:      	nop	dword ptr [rax + rax]
      b0:      	vmovups	ymm1, ymmword ptr [r10]
      b5:      	vmovups	ymm2, ymmword ptr [r10 + 0x20]
      bb:      	vunpcklpd	ymm3, ymm1, ymm2 # ymm3 = ymm1[0],ymm2[0],ymm1[2],ymm2[2]
      bf:      	vpermpd	ymm3, ymm3, 0xd8        # ymm3 = ymm3[0,2,1,3]
      c5:      	vunpckhpd	ymm1, ymm1, ymm2 # ymm1 = ymm1[1],ymm2[1],ymm1[3],ymm2[3]
      c9:      	vpermpd	ymm1, ymm1, 0xd8        # ymm1 = ymm1[0,2,1,3]
      cf:      	vextractf128	xmm2, ymm1, 0x1
      d5:      	vshufps	xmm4, xmm1, xmm2, 0x88  # xmm4 = xmm1[0,2],xmm2[0,2]
      da:      	vshufps	xmm1, xmm1, xmm2, 0xdd  # xmm1 = xmm1[1,3],xmm2[1,3]
      df:      	vextractf128	xmm2, ymm3, 0x1
      e5:      	vshufps	xmm5, xmm3, xmm2, 0x88  # xmm5 = xmm3[0,2],xmm2[0,2]
      ea:      	vcmpleps	xmm4, xmm4, xmm5
      ef:      	vshufps	xmm2, xmm3, xmm2, 0xdd  # xmm2 = xmm3[1,3],xmm2[1,3]
      f4:      	vcmpleps	xmm1, xmm1, xmm2
      f9:      	vandps	xmm2, xmm4, xmm0
      fd:      	vandps	xmm1, xmm1, xmm0
     101:      	vpmovzxdq	ymm1, xmm1      # ymm1 = xmm1[0],zero,xmm1[1],zero,xmm1[2],zero,xmm1[3],zero
     106:      	vpsllq	ymm1, ymm1, 0x20
     10b:      	vpmovzxdq	ymm2, xmm2      # ymm2 = xmm2[0],zero,xmm2[1],zero,xmm2[2],zero,xmm2[3],zero
     110:      	vpblendd	ymm1, ymm2, ymm1, 0xaa  # ymm1 = ymm2[0],ymm1[1],ymm2[2],ymm1[3],ymm2[4],ymm1[5],ymm2[6],ymm1[7]
     116:      	vmovdqu	ymmword ptr [rdx + 8*r9], ymm1
     11c:      	add	r9, 0x4
     120:      	add	r10, 0x40
     124:      	cmp	rax, r9
     127:      	jne	0xb0 <mag_step_vec2f_independent+0xb0>
     129:      	cmp	r8, rax
     12c:      	je	0x8e <mag_step_vec2f_independent+0x8e>
     132:      	jmp	0x31 <mag_step_vec2f_independent+0x31>
0000000000000000 <mag_swizzle_yx_vec2d2_independent>:
       0:      	test	r8, r8
       3:      	je	0xfd <mag_swizzle_yx_vec2d2_independent+0xfd>
       9:      	cmp	r8, 0x4
       d:      	jb	0x2f <mag_swizzle_yx_vec2d2_independent+0x2f>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x5
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0x96 <mag_swizzle_yx_vec2d2_independent+0x96>
      2f:      	xor	eax, eax
      31:      	mov	r9, rax
      34:      	or	r9, 0x1
      38:      	test	r8b, 0x1
      3c:      	je	0x51 <mag_swizzle_yx_vec2d2_independent+0x51>
      3e:      	shl	rax, 0x5
      42:      	vpermilpd	ymm0, ymmword ptr [rcx + rax], 0x5 # ymm0 = mem[1,0,3,2]
      49:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      4e:      	mov	rax, r9
      51:      	cmp	r8, r9
      54:      	je	0xfd <mag_swizzle_yx_vec2d2_independent+0xfd>
      5a:      	sub	r8, rax
      5d:      	shl	rax, 0x5
      61:      	add	rax, 0x20
      65:      	nop	word ptr cs:[rax + rax]
      70:      	vpermilpd	ymm0, ymmword ptr [rcx + rax - 0x20], 0x5 # ymm0 = mem[1,0,3,2]
      78:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm0
      7e:      	vpermilpd	ymm0, ymmword ptr [rcx + rax], 0x5 # ymm0 = mem[1,0,3,2]
      85:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      8a:      	add	rax, 0x40
      8e:      	add	r8, -0x2
      92:      	jne	0x70 <mag_swizzle_yx_vec2d2_independent+0x70>
      94:      	jmp	0xfd <mag_swizzle_yx_vec2d2_independent+0xfd>
      96:      	mov	rax, r8
      99:      	and	rax, -0x4
      9d:      	xor	r9d, r9d
      a0:      	mov	r10, rax
      a3:      	nop	word ptr cs:[rax + rax]
      b0:      	vpermilpd	ymm0, ymmword ptr [rcx + r9 + 0x20], 0x5 # ymm0 = mem[1,0,3,2]
      b8:      	vpermilpd	ymm1, ymmword ptr [rcx + r9], 0x5 # ymm1 = mem[1,0,3,2]
      bf:      	vpermilpd	ymm2, ymmword ptr [rcx + r9 + 0x60], 0x5 # ymm2 = mem[1,0,3,2]
      c7:      	vpermilpd	ymm3, ymmword ptr [rcx + r9 + 0x40], 0x5 # ymm3 = mem[1,0,3,2]
      cf:      	vmovupd	ymmword ptr [rdx + r9 + 0x40], ymm3
      d6:      	vmovupd	ymmword ptr [rdx + r9 + 0x60], ymm2
      dd:      	vmovupd	ymmword ptr [rdx + r9], ymm1
      e3:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm0
      ea:      	sub	r9, -0x80
      ee:      	add	r10, -0x4
      f2:      	jne	0xb0 <mag_swizzle_yx_vec2d2_independent+0xb0>
      f4:      	cmp	r8, rax
      f7:      	jne	0x31 <mag_swizzle_yx_vec2d2_independent+0x31>
      fd:      	vzeroupper
     100:      	ret
0000000000000000 <mag_swizzle_yx_vec2d4_independent>:
       0:      	test	r8, r8
       3:      	je	0x9b <mag_swizzle_yx_vec2d4_independent+0x9b>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <mag_swizzle_yx_vec2d4_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x77 <mag_swizzle_yx_vec2d4_independent+0x77>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	mov	r10d, 0x60
      20:      	xor	eax, eax
      22:      	nop	word ptr cs:[rax + rax]
      30:      	vpermilpd	ymm0, ymmword ptr [rcx + r10 - 0x60], 0x5 # ymm0 = mem[1,0,3,2]
      38:      	vpermilpd	ymm1, ymmword ptr [rcx + r10 - 0x40], 0x5 # ymm1 = mem[1,0,3,2]
      40:      	vmovupd	ymmword ptr [rdx + r10 - 0x60], ymm0
      47:      	vmovupd	ymmword ptr [rdx + r10 - 0x40], ymm1
      4e:      	vpermilpd	ymm0, ymmword ptr [rcx + r10 - 0x20], 0x5 # ymm0 = mem[1,0,3,2]
      56:      	vpermilpd	ymm1, ymmword ptr [rcx + r10], 0x5 # ymm1 = mem[1,0,3,2]
      5d:      	vmovupd	ymmword ptr [rdx + r10 - 0x20], ymm0
      64:      	vmovupd	ymmword ptr [rdx + r10], ymm1
      6a:      	add	rax, 0x2
      6e:      	sub	r10, -0x80
      72:      	cmp	r9, rax
      75:      	jne	0x30 <mag_swizzle_yx_vec2d4_independent+0x30>
      77:      	test	r8b, 0x1
      7b:      	je	0x9b <mag_swizzle_yx_vec2d4_independent+0x9b>
      7d:      	shl	rax, 0x6
      81:      	vpermilpd	ymm0, ymmword ptr [rcx + rax], 0x5 # ymm0 = mem[1,0,3,2]
      88:      	vpermilpd	ymm1, ymmword ptr [rcx + rax + 0x20], 0x5 # ymm1 = mem[1,0,3,2]
      90:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      95:      	vmovupd	ymmword ptr [rdx + rax + 0x20], ymm1
      9b:      	vzeroupper
      9e:      	ret
0000000000000000 <mag_swizzle_yx_vec2d8_independent>:
       0:      	test	r8, r8
       3:      	je	0x4f <mag_swizzle_yx_vec2d8_independent+0x4f>
       5:      	mov	eax, 0x60
       a:      	nop	word ptr [rax + rax]
      10:      	vpermilpd	ymm0, ymmword ptr [rcx + rax - 0x60], 0x5 # ymm0 = mem[1,0,3,2]
      18:      	vpermilpd	ymm1, ymmword ptr [rcx + rax - 0x40], 0x5 # ymm1 = mem[1,0,3,2]
      20:      	vpermilpd	ymm2, ymmword ptr [rcx + rax - 0x20], 0x5 # ymm2 = mem[1,0,3,2]
      28:      	vpermilpd	ymm3, ymmword ptr [rcx + rax], 0x5 # ymm3 = mem[1,0,3,2]
      2f:      	vmovupd	ymmword ptr [rdx + rax - 0x60], ymm0
      35:      	vmovupd	ymmword ptr [rdx + rax - 0x40], ymm1
      3b:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm2
      41:      	vmovupd	ymmword ptr [rdx + rax], ymm3
      46:      	sub	rax, -0x80
      4a:      	dec	r8
      4d:      	jne	0x10 <mag_swizzle_yx_vec2d8_independent+0x10>
      4f:      	vzeroupper
      52:      	ret
0000000000000000 <mag_swizzle_yx_vec2d_independent>:
       0:      	test	r8, r8
       3:      	je	0xfd <mag_swizzle_yx_vec2d_independent+0xfd>
       9:      	cmp	r8, 0x8
       d:      	jb	0x2f <mag_swizzle_yx_vec2d_independent+0x2f>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x4
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0x96 <mag_swizzle_yx_vec2d_independent+0x96>
      2f:      	xor	eax, eax
      31:      	mov	r9, rax
      34:      	or	r9, 0x1
      38:      	test	r8b, 0x1
      3c:      	je	0x51 <mag_swizzle_yx_vec2d_independent+0x51>
      3e:      	shl	rax, 0x4
      42:      	vpermilpd	xmm0, xmmword ptr [rcx + rax], 0x1 # xmm0 = mem[1,0]
      49:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      4e:      	mov	rax, r9
      51:      	cmp	r8, r9
      54:      	je	0xfd <mag_swizzle_yx_vec2d_independent+0xfd>
      5a:      	sub	r8, rax
      5d:      	shl	rax, 0x4
      61:      	add	rax, 0x10
      65:      	nop	word ptr cs:[rax + rax]
      70:      	vpermilpd	xmm0, xmmword ptr [rcx + rax - 0x10], 0x1 # xmm0 = mem[1,0]
      78:      	vmovupd	xmmword ptr [rdx + rax - 0x10], xmm0
      7e:      	vpermilpd	xmm0, xmmword ptr [rcx + rax], 0x1 # xmm0 = mem[1,0]
      85:      	vmovupd	xmmword ptr [rdx + rax], xmm0
      8a:      	add	rax, 0x20
      8e:      	add	r8, -0x2
      92:      	jne	0x70 <mag_swizzle_yx_vec2d_independent+0x70>
      94:      	jmp	0xfd <mag_swizzle_yx_vec2d_independent+0xfd>
      96:      	mov	rax, r8
      99:      	and	rax, -0x8
      9d:      	mov	r9d, 0x40
      a3:      	mov	r10, rax
      a6:      	nop	word ptr cs:[rax + rax]
      b0:      	vpermilpd	ymm0, ymmword ptr [rcx + r9 - 0x20], 0x5 # ymm0 = mem[1,0,3,2]
      b8:      	vpermilpd	ymm1, ymmword ptr [rcx + r9 - 0x40], 0x5 # ymm1 = mem[1,0,3,2]
      c0:      	vpermilpd	ymm2, ymmword ptr [rcx + r9 + 0x20], 0x5 # ymm2 = mem[1,0,3,2]
      c8:      	vpermilpd	ymm3, ymmword ptr [rcx + r9], 0x5 # ymm3 = mem[1,0,3,2]
      cf:      	vmovupd	ymmword ptr [rdx + r9 - 0x40], ymm1
      d6:      	vmovupd	ymmword ptr [rdx + r9 - 0x20], ymm0
      dd:      	vmovupd	ymmword ptr [rdx + r9], ymm3
      e3:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm2
      ea:      	sub	r9, -0x80
      ee:      	add	r10, -0x8
      f2:      	jne	0xb0 <mag_swizzle_yx_vec2d_independent+0xb0>
      f4:      	cmp	r8, rax
      f7:      	jne	0x31 <mag_swizzle_yx_vec2d_independent+0x31>
      fd:      	vzeroupper
     100:      	ret
0000000000000000 <mag_swizzle_yx_vec2f4_independent>:
       0:      	test	r8, r8
       3:      	je	0x68 <mag_swizzle_yx_vec2f4_independent+0x68>
       5:      	xor	eax, eax
       7:      	nop	word ptr [rax + rax]
      10:      	vmovdqu	ymm0, ymmword ptr [rcx + rax]
      15:      	vpsrlq	ymm1, ymm0, 0x20
      1a:      	vpermq	ymm2, ymm0, 0xe8        # ymm2 = ymm0[0,2,2,3]
      20:      	vpermq	ymm3, ymm1, 0xf6        # ymm3 = ymm1[2,1,3,3]
      26:      	vpblendd	ymm2, ymm3, ymm2, 0xcc  # ymm2 = ymm3[0,1],ymm2[2,3],ymm3[4,5],ymm2[6,7]
      2c:      	vpermq	ymm0, ymm0, 0x60        # ymm0 = ymm0[0,0,2,1]
      32:      	vpermq	ymm1, ymm1, 0xd4        # ymm1 = ymm1[0,1,1,3]
      38:      	vpblendd	ymm0, ymm1, ymm0, 0xcc  # ymm0 = ymm1[0,1],ymm0[2,3],ymm1[4,5],ymm0[6,7]
      3e:      	vextracti128	xmm1, ymm0, 0x1
      44:      	vshufps	xmm0, xmm0, xmm1, 0x88  # xmm0 = xmm0[0,2],xmm1[0,2]
      49:      	vextracti128	xmm1, ymm2, 0x1
      4f:      	vshufps	xmm1, xmm2, xmm1, 0x88  # xmm1 = xmm2[0,2],xmm1[0,2]
      54:      	vmovups	xmmword ptr [rdx + rax + 0x10], xmm1
      5a:      	vmovups	xmmword ptr [rdx + rax], xmm0
      5f:      	add	rax, 0x20
      63:      	dec	r8
      66:      	jne	0x10 <mag_swizzle_yx_vec2f4_independent+0x10>
      68:      	vzeroupper
      6b:      	ret
0000000000000000 <mag_swizzle_yx_vec2f8_independent>:
       0:      	test	r8, r8
       3:      	je	0xbd <mag_swizzle_yx_vec2f8_independent+0xbd>
       9:      	mov	eax, 0x20
       e:      	nop
      10:      	vmovdqu	ymm0, ymmword ptr [rcx + rax - 0x20]
      16:      	vmovdqu	ymm1, ymmword ptr [rcx + rax]
      1b:      	vpsrlq	ymm2, ymm0, 0x20
      20:      	vpermq	ymm3, ymm0, 0xe8        # ymm3 = ymm0[0,2,2,3]
      26:      	vpermq	ymm4, ymm2, 0xf6        # ymm4 = ymm2[2,1,3,3]
      2c:      	vpblendd	ymm3, ymm4, ymm3, 0xcc  # ymm3 = ymm4[0,1],ymm3[2,3],ymm4[4,5],ymm3[6,7]
      32:      	vpermq	ymm0, ymm0, 0x60        # ymm0 = ymm0[0,0,2,1]
      38:      	vpermq	ymm2, ymm2, 0xd4        # ymm2 = ymm2[0,1,1,3]
      3e:      	vpblendd	ymm0, ymm2, ymm0, 0xcc  # ymm0 = ymm2[0,1],ymm0[2,3],ymm2[4,5],ymm0[6,7]
      44:      	vextracti128	xmm2, ymm0, 0x1
      4a:      	vshufps	xmm0, xmm0, xmm2, 0x88  # xmm0 = xmm0[0,2],xmm2[0,2]
      4f:      	vextracti128	xmm2, ymm3, 0x1
      55:      	vshufps	xmm2, xmm3, xmm2, 0x88  # xmm2 = xmm3[0,2],xmm2[0,2]
      5a:      	vpsrlq	ymm3, ymm1, 0x20
      5f:      	vpermq	ymm4, ymm1, 0xe8        # ymm4 = ymm1[0,2,2,3]
      65:      	vpermq	ymm5, ymm3, 0xf6        # ymm5 = ymm3[2,1,3,3]
      6b:      	vpblendd	ymm4, ymm5, ymm4, 0xcc  # ymm4 = ymm5[0,1],ymm4[2,3],ymm5[4,5],ymm4[6,7]
      71:      	vpermq	ymm1, ymm1, 0x60        # ymm1 = ymm1[0,0,2,1]
      77:      	vpermq	ymm3, ymm3, 0xd4        # ymm3 = ymm3[0,1,1,3]
      7d:      	vpblendd	ymm1, ymm3, ymm1, 0xcc  # ymm1 = ymm3[0,1],ymm1[2,3],ymm3[4,5],ymm1[6,7]
      83:      	vextracti128	xmm3, ymm1, 0x1
      89:      	vshufps	xmm1, xmm1, xmm3, 0x88  # xmm1 = xmm1[0,2],xmm3[0,2]
      8e:      	vextracti128	xmm3, ymm4, 0x1
      94:      	vshufps	xmm3, xmm4, xmm3, 0x88  # xmm3 = xmm4[0,2],xmm3[0,2]
      99:      	vmovups	xmmword ptr [rdx + rax - 0x10], xmm2
      9f:      	vmovups	xmmword ptr [rdx + rax - 0x20], xmm0
      a5:      	vmovups	xmmword ptr [rdx + rax + 0x10], xmm3
      ab:      	vmovups	xmmword ptr [rdx + rax], xmm1
      b0:      	add	rax, 0x40
      b4:      	dec	r8
      b7:      	jne	0x10 <mag_swizzle_yx_vec2f8_independent+0x10>
      bd:      	vzeroupper
      c0:      	ret
0000000000000000 <mag_swizzle_yx_vec2f_independent>:
       0:      	test	r8, r8
       3:      	je	0x13f <mag_swizzle_yx_vec2f_independent+0x13f>
       9:      	cmp	r8, 0x4
       d:      	setb	al
      10:      	mov	r9, rdx
      13:      	sub	r9, rcx
      16:      	cmp	r9, 0x80
      1d:      	setb	r9b
      21:      	or	r9b, al
      24:      	je	0x2d <mag_swizzle_yx_vec2f_independent+0x2d>
      26:      	xor	eax, eax
      28:      	jmp	0xcb <mag_swizzle_yx_vec2f_independent+0xcb>
      2d:      	cmp	r8, 0x10
      31:      	jae	0x37 <mag_swizzle_yx_vec2f_independent+0x37>
      33:      	xor	eax, eax
      35:      	jmp	0xa2 <mag_swizzle_yx_vec2f_independent+0xa2>
      37:      	mov	rax, r8
      3a:      	and	rax, -0x10
      3e:      	xor	r9d, r9d
      41:      	nop	word ptr cs:[rax + rax]
      50:      	vpermilps	ymm0, ymmword ptr [rcx + 8*r9], 0xb1 # ymm0 = mem[1,0,3,2,5,4,7,6]
      57:      	vpermilps	ymm1, ymmword ptr [rcx + 8*r9 + 0x20], 0xb1 # ymm1 = mem[1,0,3,2,5,4,7,6]
      5f:      	vpermilps	ymm2, ymmword ptr [rcx + 8*r9 + 0x40], 0xb1 # ymm2 = mem[1,0,3,2,5,4,7,6]
      67:      	vpermilps	ymm3, ymmword ptr [rcx + 8*r9 + 0x60], 0xb1 # ymm3 = mem[1,0,3,2,5,4,7,6]
      6f:      	vmovups	ymmword ptr [rdx + 8*r9], ymm0
      75:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x20], ymm1
      7c:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x40], ymm2
      83:      	vmovups	ymmword ptr [rdx + 8*r9 + 0x60], ymm3
      8a:      	add	r9, 0x10
      8e:      	cmp	rax, r9
      91:      	jne	0x50 <mag_swizzle_yx_vec2f_independent+0x50>
      93:      	cmp	r8, rax
      96:      	je	0x13f <mag_swizzle_yx_vec2f_independent+0x13f>
      9c:      	test	r8b, 0xc
      a0:      	je	0xcb <mag_swizzle_yx_vec2f_independent+0xcb>
      a2:      	mov	r9, rax
      a5:      	mov	rax, r8
      a8:      	and	rax, -0x4
      ac:      	nop	dword ptr [rax]
      b0:      	vpermilps	ymm0, ymmword ptr [rcx + 8*r9], 0xb1 # ymm0 = mem[1,0,3,2,5,4,7,6]
      b7:      	vmovups	ymmword ptr [rdx + 8*r9], ymm0
      bd:      	add	r9, 0x4
      c1:      	cmp	rax, r9
      c4:      	jne	0xb0 <mag_swizzle_yx_vec2f_independent+0xb0>
      c6:      	cmp	r8, rax
      c9:      	je	0x13f <mag_swizzle_yx_vec2f_independent+0x13f>
      cb:      	mov	r10, r8
      ce:      	mov	r9, rax
      d1:      	and	r10, 0x3
      d5:      	je	0xf4 <mag_swizzle_yx_vec2f_independent+0xf4>
      d7:      	mov	r9, rax
      da:      	nop	word ptr [rax + rax]
      e0:      	mov	r11, qword ptr [rcx + 8*r9]
      e4:      	rol	r11, 0x20
      e8:      	mov	qword ptr [rdx + 8*r9], r11
      ec:      	inc	r9
      ef:      	dec	r10
      f2:      	jne	0xe0 <mag_swizzle_yx_vec2f_independent+0xe0>
      f4:      	sub	rax, r8
      f7:      	cmp	rax, -0x4
      fb:      	ja	0x13f <mag_swizzle_yx_vec2f_independent+0x13f>
      fd:      	nop	dword ptr [rax]
     100:      	mov	rax, qword ptr [rcx + 8*r9]
     104:      	rol	rax, 0x20
     108:      	mov	qword ptr [rdx + 8*r9], rax
     10c:      	mov	rax, qword ptr [rcx + 8*r9 + 0x8]
     111:      	rol	rax, 0x20
     115:      	mov	qword ptr [rdx + 8*r9 + 0x8], rax
     11a:      	mov	rax, qword ptr [rcx + 8*r9 + 0x10]
     11f:      	rol	rax, 0x20
     123:      	mov	qword ptr [rdx + 8*r9 + 0x10], rax
     128:      	mov	rax, qword ptr [rcx + 8*r9 + 0x18]
     12d:      	rol	rax, 0x20
     131:      	mov	qword ptr [rdx + 8*r9 + 0x18], rax
     136:      	add	r9, 0x4
     13a:      	cmp	r8, r9
     13d:      	jne	0x100 <mag_swizzle_yx_vec2f_independent+0x100>
     13f:      	vzeroupper
     142:      	ret

# Direct control: for (size_t i=0; i<n; ++i) b[i]=a[i].yx();
0000000000000000 <direct_yx>:
       0:      	push	rbp
       1:      	sub	rsp, 0x90
       8:      	lea	rbp, [rsp + 0x80]
      10:      	and	rsp, -0x20
      14:      	test	r8, r8
      17:      	je	0x9a <direct_yx+0x9a>
      1d:      	lea	rax, [rsp + 0x40]
      22:      	add	rcx, 0x40
      26:      	xor	r9d, r9d
      29:      	nop	dword ptr [rax]
      30:      	vmovaps	ymm0, ymmword ptr [rcx + r9]
      36:      	vmovaps	ymm1, ymmword ptr [rcx + r9 + 0x20]
      3d:      	vmovaps	ymmword ptr [rsp + 0x20], ymm1
      43:      	vmovaps	ymmword ptr [rsp], ymm0
      48:      	vmovaps	ymm0, ymmword ptr [rcx + r9 - 0x40]
      4f:      	vmovaps	ymm1, ymmword ptr [rcx + r9 - 0x20]
      56:      	vmovaps	ymmword ptr [rax + 0x20], ymm1
      5b:      	vmovaps	ymmword ptr [rax], ymm0
      5f:      	vmovaps	ymm0, ymmword ptr [rsp]
      64:      	vmovaps	ymm1, ymmword ptr [rsp + 0x20]
      6a:      	vmovaps	ymm2, ymmword ptr [rsp + 0x40]
      70:      	vmovaps	ymm3, ymmword ptr [rsp + 0x60]
      76:      	vmovaps	ymmword ptr [rdx + r9 + 0x60], ymm3
      7d:      	vmovaps	ymmword ptr [rdx + r9 + 0x40], ymm2
      84:      	vmovaps	ymmword ptr [rdx + r9 + 0x20], ymm1
      8b:      	vmovaps	ymmword ptr [rdx + r9], ymm0
      91:      	sub	r9, -0x80
      95:      	dec	r8
      98:      	jne	0x30 <direct_yx+0x30>
      9a:      	lea	rsp, [rbp + 0x10]
      9e:      	pop	rbp
      9f:      	vzeroupper
      a2:      	ret
