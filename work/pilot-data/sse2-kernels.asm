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
      f0:      	movss	xmm0, dword ptr [r9 - 0x4]
      f6:      	movss	xmm2, dword ptr [r9 - 0x14]
      fc:      	unpcklps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0],xmm2[1],xmm0[1]
      ff:      	movss	xmm3, dword ptr [r9 - 0x24]
     105:      	movss	xmm0, dword ptr [r9 - 0x3c]
     10b:      	movss	xmm1, dword ptr [r9 - 0x38]
     111:      	movss	xmm4, dword ptr [r9 - 0x34]
     117:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     11a:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     11d:      	movss	xmm2, dword ptr [r9 - 0x30]
     123:      	movss	xmm3, dword ptr [r9]
     128:      	movss	xmm5, dword ptr [r9 - 0x10]
     12e:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     131:      	movss	xmm3, dword ptr [r9 - 0x20]
     137:      	unpcklps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0],xmm2[1],xmm3[1]
     13a:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     13d:      	movss	xmm3, dword ptr [r9 - 0xc]
     143:      	movss	xmm5, dword ptr [r9 - 0x1c]
     149:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     14c:      	movss	xmm3, dword ptr [r9 - 0x2c]
     152:      	unpcklps	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0],xmm0[1],xmm3[1]
     155:      	movlhps	xmm0, xmm5              # xmm0 = xmm0[0],xmm5[0]
     158:      	mulps	xmm0, xmm4
     15b:      	movss	xmm3, dword ptr [r9 - 0x8]
     161:      	movss	xmm4, dword ptr [r9 - 0x18]
     167:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     16a:      	movss	xmm3, dword ptr [r9 - 0x28]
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
0000000000000000 <mag_dot_vec2f_independent>:
       0:      	sub	rsp, 0x18
       4:      	movaps	xmmword ptr [rsp], xmm6
       8:      	test	r8, r8
       b:      	je	0x1be <mag_dot_vec2f_independent+0x1be>
      11:      	cmp	r8, 0x4
      15:      	jb	0x3b <mag_dot_vec2f_independent+0x3b>
      17:      	lea	rax, [rdx + 4*r8]
      1b:      	mov	r9, r8
      1e:      	shl	r9, 0x4
      22:      	add	r9, rcx
      25:      	cmp	rdx, r9
      28:      	setb	r9b
      2c:      	cmp	rcx, rax
      2f:      	setb	al
      32:      	test	r9b, al
      35:      	je	0xf4 <mag_dot_vec2f_independent+0xf4>
      3b:      	xor	eax, eax
      3d:      	mov	r9, rax
      40:      	or	r9, 0x1
      44:      	test	r8b, 0x1
      48:      	je	0x78 <mag_dot_vec2f_independent+0x78>
      4a:      	mov	r10, rax
      4d:      	shl	r10, 0x4
      51:      	movsd	xmm0, qword ptr [rcx + r10]
      57:      	movsd	xmm1, qword ptr [rcx + r10 + 0x8]
      5e:      	mulps	xmm1, xmm0
      61:      	xorps	xmm0, xmm0
      64:      	addss	xmm0, xmm1
      68:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
      6c:      	addss	xmm1, xmm0
      70:      	movss	dword ptr [rdx + 4*rax], xmm1
      75:      	mov	rax, r9
      78:      	cmp	r8, r9
      7b:      	je	0x1be <mag_dot_vec2f_independent+0x1be>
      81:      	mov	r9, rax
      84:      	shl	r9, 0x4
      88:      	add	rcx, r9
      8b:      	add	rcx, 0x18
      8f:      	xorps	xmm0, xmm0
      92:      	nop	word ptr cs:[rax + rax]
      a0:      	movsd	xmm1, qword ptr [rcx - 0x18]
      a5:      	movsd	xmm2, qword ptr [rcx - 0x10]
      aa:      	mulps	xmm2, xmm1
      ad:      	movaps	xmm1, xmm2
      b0:      	addss	xmm1, xmm0
      b4:      	shufps	xmm2, xmm2, 0x55        # xmm2 = xmm2[1,1,1,1]
      b8:      	addss	xmm2, xmm1
      bc:      	movss	dword ptr [rdx + 4*rax], xmm2
      c1:      	movsd	xmm1, qword ptr [rcx - 0x8]
      c6:      	movsd	xmm2, qword ptr [rcx]
      ca:      	mulps	xmm2, xmm1
      cd:      	movaps	xmm1, xmm2
      d0:      	addss	xmm1, xmm0
      d4:      	shufps	xmm2, xmm2, 0x55        # xmm2 = xmm2[1,1,1,1]
      d8:      	addss	xmm2, xmm1
      dc:      	movss	dword ptr [rdx + 4*rax + 0x4], xmm2
      e2:      	add	rax, 0x2
      e6:      	add	rcx, 0x20
      ea:      	cmp	r8, rax
      ed:      	jne	0xa0 <mag_dot_vec2f_independent+0xa0>
      ef:      	jmp	0x1be <mag_dot_vec2f_independent+0x1be>
      f4:      	mov	rax, r8
      f7:      	and	rax, -0x4
      fb:      	lea	r9, [rcx + 0x3c]
      ff:      	xor	r10d, r10d
     102:      	xorps	xmm0, xmm0
     105:      	nop	word ptr cs:[rax + rax]
     110:      	movss	xmm1, dword ptr [r9 - 0xc]
     116:      	movss	xmm2, dword ptr [r9 - 0x1c]
     11c:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     11f:      	movss	xmm1, dword ptr [r9 - 0x2c]
     125:      	movss	xmm4, dword ptr [r9 - 0x3c]
     12b:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
     12e:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     131:      	movss	xmm3, dword ptr [r9 - 0x38]
     137:      	movss	xmm1, dword ptr [r9 - 0x34]
     13d:      	movss	xmm2, dword ptr [r9 - 0x30]
     143:      	movss	xmm5, dword ptr [r9 - 0x4]
     149:      	movss	xmm6, dword ptr [r9 - 0x14]
     14f:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     152:      	movss	xmm5, dword ptr [r9 - 0x24]
     158:      	unpcklps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0],xmm1[1],xmm5[1]
     15b:      	movlhps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0]
     15e:      	mulps	xmm1, xmm4
     161:      	addps	xmm1, xmm0
     164:      	movss	xmm4, dword ptr [r9 - 0x8]
     16a:      	movss	xmm5, dword ptr [r9 - 0x18]
     170:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     173:      	movss	xmm4, dword ptr [r9 - 0x28]
     179:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     17c:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     17f:      	movss	xmm4, dword ptr [r9]
     184:      	movss	xmm5, dword ptr [r9 - 0x10]
     18a:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     18d:      	movss	xmm4, dword ptr [r9 - 0x20]
     193:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     196:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     199:      	mulps	xmm2, xmm3
     19c:      	addps	xmm2, xmm1
     19f:      	movups	xmmword ptr [rdx + 4*r10], xmm2
     1a4:      	add	r10, 0x4
     1a8:      	add	r9, 0x40
     1ac:      	cmp	rax, r10
     1af:      	jne	0x110 <mag_dot_vec2f_independent+0x110>
     1b5:      	cmp	r8, rax
     1b8:      	jne	0x3d <mag_dot_vec2f_independent+0x3d>
     1be:      	movaps	xmm6, xmmword ptr [rsp]
     1c2:      	add	rsp, 0x18
     1c6:      	ret
0000000000000000 <dex_dot_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec2f_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec2f_dependent+0x31>
       b:      	movss	xmm1, dword ptr [rip]   # 0x13 <dex_dot_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3d000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xbc <dex_dot_vec2f_dependent+0xbc>
      1f:      	jmp	0xe2 <dex_dot_vec2f_dependent+0xe2>
      24:      	movss	xmm0, dword ptr [rip]   # 0x2c <dex_dot_vec2f_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3e800000
      2c:      	movss	dword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x18]
      3c:      	movss	xmm0, dword ptr [rip]   # 0x44 <dex_dot_vec2f_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3e800000
      44:      	xor	eax, eax
      46:      	movss	xmm1, dword ptr [rip]   # 0x4e <dex_dot_vec2f_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3e000000
      4e:      	nop
      50:      	mulss	xmm0, xmm1
      54:      	addss	xmm0, dword ptr [r10 - 0x18]
      5a:      	movsd	xmm2, qword ptr [r10 - 0x10]
      60:      	movss	xmm3, dword ptr [r10 - 0x14]
      66:      	unpcklps	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0],xmm0[1],xmm3[1]
      69:      	mulps	xmm0, xmm2
      6c:      	movaps	xmm2, xmm0
      6f:      	shufps	xmm2, xmm0, 0x55        # xmm2 = xmm2[1,1],xmm0[1,1]
      73:      	addss	xmm2, xmm0
      77:      	mulss	xmm2, xmm1
      7b:      	addss	xmm2, dword ptr [r10 - 0x8]
      81:      	movsd	xmm0, qword ptr [r10]
      86:      	movss	xmm3, dword ptr [r10 - 0x4]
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
      c0:      	addss	xmm1, dword ptr [rcx + rax]
      c5:      	movsd	xmm0, qword ptr [rcx + rax + 0x8]
      cb:      	movss	xmm2, dword ptr [rcx + rax + 0x4]
      d1:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
      d4:      	mulps	xmm1, xmm0
      d7:      	movaps	xmm0, xmm1
      da:      	shufps	xmm0, xmm1, 0x55        # xmm0 = xmm0[1,1],xmm1[1,1]
      de:      	addss	xmm0, xmm1
      e2:      	movss	dword ptr [rdx], xmm0
      e6:      	ret
0000000000000000 <mag_dot_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <mag_dot_vec2f_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <mag_dot_vec2f_dependent+0x31>
       b:      	movss	xmm1, dword ptr [rip]   # 0x13 <mag_dot_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3d000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xd4 <mag_dot_vec2f_dependent+0xd4>
      1f:      	jmp	0x101 <mag_dot_vec2f_dependent+0x101>
      24:      	movss	xmm0, dword ptr [rip]   # 0x2c <mag_dot_vec2f_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3e800000
      2c:      	movss	dword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x18]
      3c:      	movss	xmm0, dword ptr [rip]   # 0x44 <mag_dot_vec2f_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3e800000
      44:      	xor	eax, eax
      46:      	movss	xmm1, dword ptr [rip]   # 0x4e <mag_dot_vec2f_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3e000000
      4e:      	xorps	xmm2, xmm2
      51:      	nop	word ptr cs:[rax + rax]
      60:      	mulss	xmm0, xmm1
      64:      	addss	xmm0, dword ptr [r10 - 0x18]
      6a:      	movsd	xmm3, qword ptr [r10 - 0x10]
      70:      	movss	xmm4, dword ptr [r10 - 0x14]
      76:      	unpcklps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0],xmm0[1],xmm4[1]
      79:      	mulps	xmm0, xmm3
      7c:      	movaps	xmm3, xmm0
      7f:      	addss	xmm3, xmm2
      83:      	shufps	xmm0, xmm0, 0x55        # xmm0 = xmm0[1,1,1,1]
      87:      	addss	xmm0, xmm3
      8b:      	mulss	xmm0, xmm1
      8f:      	addss	xmm0, dword ptr [r10 - 0x8]
      95:      	movsd	xmm3, qword ptr [r10]
      9a:      	movss	xmm4, dword ptr [r10 - 0x4]
      a0:      	unpcklps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0],xmm0[1],xmm4[1]
      a3:      	mulps	xmm0, xmm3
      a6:      	movaps	xmm3, xmm0
      a9:      	addss	xmm3, xmm2
      ad:      	shufps	xmm0, xmm0, 0x55        # xmm0 = xmm0[1,1,1,1]
      b1:      	addss	xmm0, xmm3
      b5:      	add	rax, 0x2
      b9:      	add	r10, 0x20
      bd:      	cmp	r9, rax
      c0:      	jne	0x60 <mag_dot_vec2f_dependent+0x60>
      c2:      	movss	xmm1, dword ptr [rip]   # 0xca <mag_dot_vec2f_dependent+0xca>
		00000000000000c6:  IMAGE_REL_AMD64_REL32	__real@3e000000
      ca:      	mulss	xmm1, xmm0
      ce:      	test	r8b, 0x1
      d2:      	je	0x101 <mag_dot_vec2f_dependent+0x101>
      d4:      	shl	rax, 0x4
      d8:      	addss	xmm1, dword ptr [rcx + rax]
      dd:      	movsd	xmm0, qword ptr [rcx + rax + 0x8]
      e3:      	movss	xmm2, dword ptr [rcx + rax + 0x4]
      e9:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
      ec:      	mulps	xmm1, xmm0
      ef:      	xorps	xmm0, xmm0
      f2:      	addss	xmm0, xmm1
      f6:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
      fa:      	addss	xmm1, xmm0
      fe:      	movaps	xmm0, xmm1
     101:      	movss	dword ptr [rdx], xmm0
     105:      	ret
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
      f6:      	movsd	xmm1, qword ptr [r9 - 0x28]
      fc:      	movsd	xmm2, qword ptr [r9 - 0x20]
     102:      	movhpd	xmm1, qword ptr [r9 - 0x8] # xmm1 = xmm1[0],mem[0]
     108:      	movhpd	xmm2, qword ptr [r9]    # xmm2 = xmm2[0],mem[0]
     10d:      	movsd	xmm3, qword ptr [r9 - 0x30]
     113:      	movhpd	xmm0, qword ptr [r9 - 0x18] # xmm0 = xmm0[0],mem[0]
     119:      	mulpd	xmm0, xmm1
     11d:      	movhpd	xmm3, qword ptr [r9 - 0x10] # xmm3 = xmm3[0],mem[0]
     123:      	mulpd	xmm3, xmm2
     127:      	addpd	xmm3, xmm0
     12b:      	movupd	xmmword ptr [rdx + 8*r10], xmm3
     131:      	add	r10, 0x2
     135:      	add	r9, 0x40
     139:      	cmp	rax, r10
     13c:      	jne	0xf0 <dex_dot_vec2d_independent+0xf0>
     13e:      	cmp	r8, rax
     141:      	jne	0x35 <dex_dot_vec2d_independent+0x35>
     147:      	ret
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
     11e:      	movhpd	xmm3, qword ptr [r9 - 0x8] # xmm3 = xmm3[0],mem[0]
     124:      	mulpd	xmm3, xmm1
     128:      	addpd	xmm3, xmm0
     12c:      	movhpd	xmm2, qword ptr [r9 - 0x10] # xmm2 = xmm2[0],mem[0]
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
0000000000000000 <dex_dot_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec2d_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec2d_dependent+0x31>
       b:      	movsd	xmm1, qword ptr [rip]   # 0x13 <dex_dot_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xba <dex_dot_vec2d_dependent+0xba>
      1f:      	jmp	0xdf <dex_dot_vec2d_dependent+0xdf>
      24:      	movsd	xmm0, qword ptr [rip]   # 0x2c <dex_dot_vec2d_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      2c:      	movsd	qword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x30]
      3c:      	movsd	xmm0, qword ptr [rip]   # 0x44 <dex_dot_vec2d_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      44:      	xor	eax, eax
      46:      	movsd	xmm1, qword ptr [rip]   # 0x4e <dex_dot_vec2d_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      4e:      	nop
      50:      	mulsd	xmm0, xmm1
      54:      	addsd	xmm0, qword ptr [r10 - 0x30]
      5a:      	movhpd	xmm0, qword ptr [r10 - 0x28] # xmm0 = xmm0[0],mem[0]
      60:      	movupd	xmm2, xmmword ptr [r10 - 0x20]
      66:      	mulpd	xmm2, xmm0
      6a:      	movapd	xmm3, xmm2
      6e:      	unpckhpd	xmm3, xmm2              # xmm3 = xmm3[1],xmm2[1]
      72:      	addsd	xmm3, xmm2
      76:      	mulsd	xmm3, xmm1
      7a:      	addsd	xmm3, qword ptr [r10 - 0x10]
      80:      	movhpd	xmm3, qword ptr [r10 - 0x8] # xmm3 = xmm3[0],mem[0]
      86:      	movupd	xmm0, xmmword ptr [r10]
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
      be:      	addsd	xmm1, qword ptr [rcx + rax]
      c3:      	movupd	xmm0, xmmword ptr [rcx + rax + 0x10]
      c9:      	movhpd	xmm1, qword ptr [rcx + rax + 0x8] # xmm1 = xmm1[0],mem[0]
      cf:      	mulpd	xmm1, xmm0
      d3:      	movapd	xmm0, xmm1
      d7:      	unpckhpd	xmm0, xmm1              # xmm0 = xmm0[1],xmm1[1]
      db:      	addsd	xmm0, xmm1
      df:      	movsd	qword ptr [rdx], xmm0
      e3:      	ret
0000000000000000 <mag_dot_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <mag_dot_vec2d_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <mag_dot_vec2d_dependent+0x31>
       b:      	movsd	xmm1, qword ptr [rip]   # 0x13 <mag_dot_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xd6 <mag_dot_vec2d_dependent+0xd6>
      1f:      	jmp	0x103 <mag_dot_vec2d_dependent+0x103>
      24:      	movsd	xmm0, qword ptr [rip]   # 0x2c <mag_dot_vec2d_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      2c:      	movsd	qword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x30]
      3c:      	movsd	xmm0, qword ptr [rip]   # 0x44 <mag_dot_vec2d_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      44:      	xor	eax, eax
      46:      	movsd	xmm1, qword ptr [rip]   # 0x4e <mag_dot_vec2d_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      4e:      	xorpd	xmm2, xmm2
      52:      	nop	word ptr cs:[rax + rax]
      60:      	mulsd	xmm0, xmm1
      64:      	addsd	xmm0, qword ptr [r10 - 0x30]
      6a:      	movhpd	xmm0, qword ptr [r10 - 0x28] # xmm0 = xmm0[0],mem[0]
      70:      	movupd	xmm3, xmmword ptr [r10 - 0x20]
      76:      	mulpd	xmm3, xmm0
      7a:      	movapd	xmm0, xmm3
      7e:      	addsd	xmm0, xmm2
      82:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      86:      	addsd	xmm3, xmm0
      8a:      	mulsd	xmm3, xmm1
      8e:      	addsd	xmm3, qword ptr [r10 - 0x10]
      94:      	movupd	xmm0, xmmword ptr [r10]
      99:      	movhpd	xmm3, qword ptr [r10 - 0x8] # xmm3 = xmm3[0],mem[0]
      9f:      	mulpd	xmm3, xmm0
      a3:      	movapd	xmm4, xmm3
      a7:      	addsd	xmm4, xmm2
      ab:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      af:      	movapd	xmm0, xmm3
      b3:      	addsd	xmm0, xmm4
      b7:      	add	rax, 0x2
      bb:      	add	r10, 0x40
      bf:      	cmp	r9, rax
      c2:      	jne	0x60 <mag_dot_vec2d_dependent+0x60>
      c4:      	movsd	xmm1, qword ptr [rip]   # 0xcc <mag_dot_vec2d_dependent+0xcc>
		00000000000000c8:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      cc:      	mulsd	xmm1, xmm0
      d0:      	test	r8b, 0x1
      d4:      	je	0x103 <mag_dot_vec2d_dependent+0x103>
      d6:      	shl	rax, 0x5
      da:      	addsd	xmm1, qword ptr [rcx + rax]
      df:      	movupd	xmm0, xmmword ptr [rcx + rax + 0x10]
      e5:      	movhpd	xmm1, qword ptr [rcx + rax + 0x8] # xmm1 = xmm1[0],mem[0]
      eb:      	mulpd	xmm1, xmm0
      ef:      	xorpd	xmm0, xmm0
      f3:      	addsd	xmm0, xmm1
      f7:      	unpckhpd	xmm1, xmm1              # xmm1 = xmm1[1,1]
      fb:      	addsd	xmm1, xmm0
      ff:      	movapd	xmm0, xmm1
     103:      	movsd	qword ptr [rdx], xmm0
     107:      	ret
0000000000000000 <dex_dot_vec3f_independent>:
       0:      	test	r8, r8
       3:      	je	0x20d <dex_dot_vec3f_independent+0x20d>
       9:      	cmp	r8, 0x5
       d:      	jb	0x33 <dex_dot_vec3f_independent+0x33>
       f:      	lea	rax, [rdx + 4*r8]
      13:      	mov	r9, r8
      16:      	shl	r9, 0x5
      1a:      	add	r9, rcx
      1d:      	add	r9, -0x4
      21:      	cmp	rdx, r9
      24:      	setb	r9b
      28:      	cmp	rcx, rax
      2b:      	setb	al
      2e:      	test	r9b, al
      31:      	je	0x3a <dex_dot_vec3f_independent+0x3a>
      33:      	xor	eax, eax
      35:      	jmp	0x14a <dex_dot_vec3f_independent+0x14a>
      3a:      	mov	eax, r8d
      3d:      	and	eax, 0x3
      40:      	mov	r9d, 0x4
      46:      	cmovne	r9, rax
      4a:      	mov	rax, r8
      4d:      	sub	rax, r9
      50:      	lea	r9, [rcx + 0x78]
      54:      	xor	r10d, r10d
      57:      	nop	word ptr [rax + rax]
      60:      	movss	xmm0, dword ptr [r9 - 0x18]
      66:      	movss	xmm1, dword ptr [r9 - 0x38]
      6c:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
      6f:      	movss	xmm0, dword ptr [r9 - 0x58]
      75:      	movss	xmm3, dword ptr [r9 - 0x78]
      7b:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
      7e:      	movlhps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0]
      81:      	movss	xmm2, dword ptr [r9 - 0x74]
      87:      	movss	xmm0, dword ptr [r9 - 0x70]
      8d:      	movss	xmm1, dword ptr [r9 - 0x68]
      93:      	movss	xmm4, dword ptr [r9 - 0x8]
      99:      	movss	xmm5, dword ptr [r9 - 0x28]
      9f:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
      a2:      	movss	xmm4, dword ptr [r9 - 0x48]
      a8:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
      ab:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
      ae:      	mulps	xmm1, xmm3
      b1:      	movss	xmm3, dword ptr [r9 - 0x14]
      b7:      	movss	xmm4, dword ptr [r9 - 0x34]
      bd:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
      c0:      	movss	xmm3, dword ptr [r9 - 0x54]
      c6:      	unpcklps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0],xmm2[1],xmm3[1]
      c9:      	movlhps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0]
      cc:      	movss	xmm3, dword ptr [r9 - 0x4]
      d2:      	movss	xmm4, dword ptr [r9 - 0x24]
      d8:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
      db:      	movss	xmm3, dword ptr [r9 - 0x44]
      e1:      	movss	xmm5, dword ptr [r9 - 0x64]
      e7:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
      ea:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
      ed:      	mulps	xmm5, xmm2
      f0:      	addps	xmm5, xmm1
      f3:      	movss	xmm1, dword ptr [r9 - 0x10]
      f9:      	movss	xmm2, dword ptr [r9 - 0x30]
      ff:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     102:      	movss	xmm1, dword ptr [r9 - 0x50]
     108:      	unpcklps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     10b:      	movlhps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0]
     10e:      	movss	xmm1, dword ptr [r9]
     113:      	movss	xmm2, dword ptr [r9 - 0x20]
     119:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     11c:      	movss	xmm1, dword ptr [r9 - 0x40]
     122:      	movss	xmm3, dword ptr [r9 - 0x60]
     128:      	unpcklps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0],xmm3[1],xmm1[1]
     12b:      	movlhps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0]
     12e:      	mulps	xmm3, xmm0
     131:      	addps	xmm3, xmm5
     134:      	movups	xmmword ptr [rdx + 4*r10], xmm3
     139:      	add	r10, 0x4
     13d:      	sub	r9, -0x80
     141:      	cmp	rax, r10
     144:      	jne	0x60 <dex_dot_vec3f_independent+0x60>
     14a:      	mov	r10d, r8d
     14d:      	sub	r10d, eax
     150:      	lea	r9, [rax + 0x1]
     154:      	test	r10b, 0x1
     158:      	je	0x193 <dex_dot_vec3f_independent+0x193>
     15a:      	mov	r10, rax
     15d:      	shl	r10, 0x5
     161:      	movss	xmm0, dword ptr [rcx + r10]
     167:      	mulss	xmm0, dword ptr [rcx + r10 + 0x10]
     16e:      	movsd	xmm1, qword ptr [rcx + r10 + 0x4]
     175:      	movsd	xmm2, qword ptr [rcx + r10 + 0x14]
     17c:      	mulps	xmm2, xmm1
     17f:      	addss	xmm0, xmm2
     183:      	shufps	xmm2, xmm2, 0x55        # xmm2 = xmm2[1,1,1,1]
     187:      	addss	xmm2, xmm0
     18b:      	movss	dword ptr [rdx + 4*rax], xmm2
     190:      	mov	rax, r9
     193:      	cmp	r8, r9
     196:      	je	0x20d <dex_dot_vec3f_independent+0x20d>
     198:      	mov	r9, rax
     19b:      	shl	r9, 0x5
     19f:      	add	rcx, r9
     1a2:      	add	rcx, 0x34
     1a6:      	nop	word ptr cs:[rax + rax]
     1b0:      	movss	xmm0, dword ptr [rcx - 0x34]
     1b5:      	mulss	xmm0, dword ptr [rcx - 0x24]
     1ba:      	movsd	xmm1, qword ptr [rcx - 0x30]
     1bf:      	movsd	xmm2, qword ptr [rcx - 0x20]
     1c4:      	mulps	xmm2, xmm1
     1c7:      	addss	xmm0, xmm2
     1cb:      	shufps	xmm2, xmm2, 0x55        # xmm2 = xmm2[1,1,1,1]
     1cf:      	addss	xmm2, xmm0
     1d3:      	movss	dword ptr [rdx + 4*rax], xmm2
     1d8:      	movss	xmm0, dword ptr [rcx - 0x14]
     1dd:      	mulss	xmm0, dword ptr [rcx - 0x4]
     1e2:      	movsd	xmm1, qword ptr [rcx - 0x10]
     1e7:      	movsd	xmm2, qword ptr [rcx]
     1eb:      	mulps	xmm2, xmm1
     1ee:      	addss	xmm0, xmm2
     1f2:      	shufps	xmm2, xmm2, 0x55        # xmm2 = xmm2[1,1,1,1]
     1f6:      	addss	xmm2, xmm0
     1fa:      	movss	dword ptr [rdx + 4*rax + 0x4], xmm2
     200:      	add	rax, 0x2
     204:      	add	rcx, 0x40
     208:      	cmp	r8, rax
     20b:      	jne	0x1b0 <dex_dot_vec3f_independent+0x1b0>
     20d:      	ret
0000000000000000 <mag_dot_vec3f_independent>:
       0:      	sub	rsp, 0x18
       4:      	movaps	xmmword ptr [rsp], xmm6
       8:      	test	r8, r8
       b:      	je	0x87 <mag_dot_vec3f_independent+0x87>
       d:      	cmp	r8, 0x4
      11:      	jb	0x31 <mag_dot_vec3f_independent+0x31>
      13:      	lea	rax, [rdx + 4*r8]
      17:      	lea	r9, [r8 + 2*r8]
      1b:      	lea	r9, [rcx + 8*r9]
      1f:      	cmp	rdx, r9
      22:      	setb	r9b
      26:      	cmp	rcx, rax
      29:      	setb	al
      2c:      	test	r9b, al
      2f:      	je	0x90 <mag_dot_vec3f_independent+0x90>
      31:      	xor	eax, eax
      33:      	lea	r9, [rax + 2*rax]
      37:      	lea	rcx, [rcx + 8*r9]
      3b:      	add	rcx, 0x10
      3f:      	xorps	xmm0, xmm0
      42:      	nop	word ptr cs:[rax + rax]
      50:      	movss	xmm1, dword ptr [rcx - 0x10]
      55:      	mulss	xmm1, dword ptr [rcx - 0x4]
      5a:      	addss	xmm1, xmm0
      5e:      	movsd	xmm2, qword ptr [rcx - 0xc]
      63:      	movsd	xmm3, qword ptr [rcx]
      67:      	mulps	xmm3, xmm2
      6a:      	addss	xmm1, xmm3
      6e:      	shufps	xmm3, xmm3, 0x55        # xmm3 = xmm3[1,1,1,1]
      72:      	addss	xmm3, xmm1
      76:      	movss	dword ptr [rdx + 4*rax], xmm3
      7b:      	inc	rax
      7e:      	add	rcx, 0x18
      82:      	cmp	r8, rax
      85:      	jne	0x50 <mag_dot_vec3f_independent+0x50>
      87:      	movaps	xmm6, xmmword ptr [rsp]
      8b:      	add	rsp, 0x18
      8f:      	ret
      90:      	mov	rax, r8
      93:      	and	rax, -0x4
      97:      	lea	r9, [rcx + 0x5c]
      9b:      	xor	r10d, r10d
      9e:      	xorps	xmm0, xmm0
      a1:      	nop	word ptr cs:[rax + rax]
      b0:      	movss	xmm1, dword ptr [r9 - 0x14]
      b6:      	movss	xmm2, dword ptr [r9 - 0x2c]
      bc:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
      bf:      	movss	xmm1, dword ptr [r9 - 0x44]
      c5:      	movss	xmm4, dword ptr [r9 - 0x5c]
      cb:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
      ce:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
      d1:      	movss	xmm3, dword ptr [r9 - 0x58]
      d7:      	movss	xmm1, dword ptr [r9 - 0x54]
      dd:      	movss	xmm2, dword ptr [r9 - 0x50]
      e3:      	movss	xmm5, dword ptr [r9 - 0x8]
      e9:      	movss	xmm6, dword ptr [r9 - 0x20]
      ef:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
      f2:      	movss	xmm5, dword ptr [r9 - 0x38]
      f8:      	unpcklps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0],xmm2[1],xmm5[1]
      fb:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
      fe:      	mulps	xmm2, xmm4
     101:      	addps	xmm2, xmm0
     104:      	movss	xmm4, dword ptr [r9 - 0x10]
     10a:      	movss	xmm5, dword ptr [r9 - 0x28]
     110:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     113:      	movss	xmm4, dword ptr [r9 - 0x40]
     119:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     11c:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     11f:      	movss	xmm4, dword ptr [r9 - 0x4]
     125:      	movss	xmm5, dword ptr [r9 - 0x1c]
     12b:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     12e:      	movss	xmm4, dword ptr [r9 - 0x34]
     134:      	movss	xmm6, dword ptr [r9 - 0x4c]
     13a:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
     13d:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     140:      	mulps	xmm6, xmm3
     143:      	addps	xmm6, xmm2
     146:      	movss	xmm2, dword ptr [r9 - 0xc]
     14c:      	movss	xmm3, dword ptr [r9 - 0x24]
     152:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     155:      	movss	xmm2, dword ptr [r9 - 0x3c]
     15b:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
     15e:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
     161:      	movss	xmm2, dword ptr [r9]
     166:      	movss	xmm3, dword ptr [r9 - 0x18]
     16c:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     16f:      	movss	xmm2, dword ptr [r9 - 0x30]
     175:      	movss	xmm4, dword ptr [r9 - 0x48]
     17b:      	unpcklps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0],xmm4[1],xmm2[1]
     17e:      	movlhps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0]
     181:      	mulps	xmm4, xmm1
     184:      	addps	xmm4, xmm6
     187:      	movups	xmmword ptr [rdx + 4*r10], xmm4
     18c:      	add	r10, 0x4
     190:      	add	r9, 0x60
     194:      	cmp	rax, r10
     197:      	jne	0xb0 <mag_dot_vec3f_independent+0xb0>
     19d:      	cmp	r8, rax
     1a0:      	je	0x87 <mag_dot_vec3f_independent+0x87>
     1a6:      	jmp	0x33 <mag_dot_vec3f_independent+0x33>
0000000000000000 <dex_dot_vec3f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec3f_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec3f_dependent+0x31>
       b:      	movss	xmm1, dword ptr [rip]   # 0x13 <dex_dot_vec3f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3d000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xc7 <dex_dot_vec3f_dependent+0xc7>
      1f:      	jmp	0xf1 <dex_dot_vec3f_dependent+0xf1>
      24:      	movss	xmm0, dword ptr [rip]   # 0x2c <dex_dot_vec3f_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3e800000
      2c:      	movss	dword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x34]
      3c:      	movss	xmm0, dword ptr [rip]   # 0x44 <dex_dot_vec3f_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3e800000
      44:      	xor	eax, eax
      46:      	movss	xmm1, dword ptr [rip]   # 0x4e <dex_dot_vec3f_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3e000000
      4e:      	nop
      50:      	mulss	xmm0, xmm1
      54:      	addss	xmm0, dword ptr [r10 - 0x34]
      5a:      	mulss	xmm0, dword ptr [r10 - 0x24]
      60:      	movsd	xmm2, qword ptr [r10 - 0x30]
      66:      	movsd	xmm3, qword ptr [r10 - 0x20]
      6c:      	mulps	xmm3, xmm2
      6f:      	movsd	xmm2, qword ptr [r10 - 0x10]
      75:      	movsd	xmm4, qword ptr [r10]
      7a:      	addss	xmm0, xmm3
      7e:      	shufps	xmm3, xmm3, 0x55        # xmm3 = xmm3[1,1,1,1]
      82:      	addss	xmm3, xmm0
      86:      	mulss	xmm3, xmm1
      8a:      	addss	xmm3, dword ptr [r10 - 0x14]
      90:      	mulss	xmm3, dword ptr [r10 - 0x4]
      96:      	mulps	xmm4, xmm2
      99:      	addss	xmm3, xmm4
      9d:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      a1:      	movaps	xmm0, xmm4
      a4:      	addss	xmm0, xmm3
      a8:      	add	rax, 0x2
      ac:      	add	r10, 0x40
      b0:      	cmp	r9, rax
      b3:      	jne	0x50 <dex_dot_vec3f_dependent+0x50>
      b5:      	movss	xmm1, dword ptr [rip]   # 0xbd <dex_dot_vec3f_dependent+0xbd>
		00000000000000b9:  IMAGE_REL_AMD64_REL32	__real@3e000000
      bd:      	mulss	xmm1, xmm0
      c1:      	test	r8b, 0x1
      c5:      	je	0xf1 <dex_dot_vec3f_dependent+0xf1>
      c7:      	shl	rax, 0x5
      cb:      	addss	xmm1, dword ptr [rcx + rax]
      d0:      	mulss	xmm1, dword ptr [rcx + rax + 0x10]
      d6:      	movsd	xmm2, qword ptr [rcx + rax + 0x4]
      dc:      	movsd	xmm0, qword ptr [rcx + rax + 0x14]
      e2:      	mulps	xmm0, xmm2
      e5:      	addss	xmm1, xmm0
      e9:      	shufps	xmm0, xmm0, 0x55        # xmm0 = xmm0[1,1,1,1]
      ed:      	addss	xmm0, xmm1
      f1:      	movss	dword ptr [rdx], xmm0
      f5:      	ret
0000000000000000 <mag_dot_vec3f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x58 <mag_dot_vec3f_dependent+0x58>
       5:      	add	rcx, 0x10
       9:      	movss	xmm0, dword ptr [rip]   # 0x11 <mag_dot_vec3f_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	movss	xmm1, dword ptr [rip]   # 0x19 <mag_dot_vec3f_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e000000
      19:      	xorps	xmm2, xmm2
      1c:      	nop	dword ptr [rax]
      20:      	mulss	xmm0, xmm1
      24:      	addss	xmm0, dword ptr [rcx - 0x10]
      29:      	mulss	xmm0, dword ptr [rcx - 0x4]
      2e:      	addss	xmm0, xmm2
      32:      	movsd	xmm3, qword ptr [rcx - 0xc]
      37:      	movsd	xmm4, qword ptr [rcx]
      3b:      	mulps	xmm4, xmm3
      3e:      	addss	xmm0, xmm4
      42:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      46:      	addss	xmm0, xmm4
      4a:      	add	rcx, 0x18
      4e:      	dec	r8
      51:      	jne	0x20 <mag_dot_vec3f_dependent+0x20>
      53:      	movss	dword ptr [rdx], xmm0
      57:      	ret
      58:      	movss	xmm0, dword ptr [rip]   # 0x60 <mag_dot_vec3f_dependent+0x60>
		000000000000005c:  IMAGE_REL_AMD64_REL32	__real@3e800000
      60:      	movss	dword ptr [rdx], xmm0
      64:      	ret
0000000000000000 <dex_dot_vec3d_independent>:
       0:      	test	r8, r8
       3:      	je	0x17f <dex_dot_vec3d_independent+0x17f>
       9:      	cmp	r8, 0x5
       d:      	jb	0x33 <dex_dot_vec3d_independent+0x33>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	mov	r9, r8
      16:      	shl	r9, 0x6
      1a:      	add	r9, rcx
      1d:      	add	r9, -0x8
      21:      	cmp	rdx, r9
      24:      	setb	r9b
      28:      	cmp	rcx, rax
      2b:      	setb	al
      2e:      	test	r9b, al
      31:      	je	0x3a <dex_dot_vec3d_independent+0x3a>
      33:      	xor	eax, eax
      35:      	jmp	0xbe <dex_dot_vec3d_independent+0xbe>
      3a:      	mov	rax, r8
      3d:      	or	rax, -0x2
      41:      	add	rax, r8
      44:      	lea	r9, [rcx + 0x70]
      48:      	xor	r10d, r10d
      4b:      	nop	dword ptr [rax + rax]
      50:      	movsd	xmm0, qword ptr [r9 - 0x70]
      56:      	movsd	xmm1, qword ptr [r9 - 0x68]
      5c:      	movsd	xmm2, qword ptr [r9 - 0x50]
      62:      	movhpd	xmm0, qword ptr [r9 - 0x30] # xmm0 = xmm0[0],mem[0]
      68:      	movhpd	xmm2, qword ptr [r9 - 0x10] # xmm2 = xmm2[0],mem[0]
      6e:      	movsd	xmm3, qword ptr [r9 - 0x60]
      74:      	mulpd	xmm2, xmm0
      78:      	movhpd	xmm1, qword ptr [r9 - 0x28] # xmm1 = xmm1[0],mem[0]
      7e:      	movsd	xmm0, qword ptr [r9 - 0x48]
      84:      	movhpd	xmm0, qword ptr [r9 - 0x8] # xmm0 = xmm0[0],mem[0]
      8a:      	mulpd	xmm0, xmm1
      8e:      	addpd	xmm0, xmm2
      92:      	movhpd	xmm3, qword ptr [r9 - 0x20] # xmm3 = xmm3[0],mem[0]
      98:      	movsd	xmm1, qword ptr [r9 - 0x40]
      9e:      	movhpd	xmm1, qword ptr [r9]    # xmm1 = xmm1[0],mem[0]
      a3:      	mulpd	xmm1, xmm3
      a7:      	addpd	xmm1, xmm0
      ab:      	movupd	xmmword ptr [rdx + 8*r10], xmm1
      b1:      	add	r10, 0x2
      b5:      	sub	r9, -0x80
      b9:      	cmp	rax, r10
      bc:      	jne	0x50 <dex_dot_vec3d_independent+0x50>
      be:      	mov	r10d, r8d
      c1:      	sub	r10d, eax
      c4:      	lea	r9, [rax + 0x1]
      c8:      	test	r10b, 0x1
      cc:      	je	0x108 <dex_dot_vec3d_independent+0x108>
      ce:      	mov	r10, rax
      d1:      	shl	r10, 0x6
      d5:      	movsd	xmm0, qword ptr [rcx + r10]
      db:      	mulsd	xmm0, qword ptr [rcx + r10 + 0x20]
      e2:      	movupd	xmm1, xmmword ptr [rcx + r10 + 0x8]
      e9:      	movupd	xmm2, xmmword ptr [rcx + r10 + 0x28]
      f0:      	mulpd	xmm2, xmm1
      f4:      	addsd	xmm0, xmm2
      f8:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
      fc:      	addsd	xmm2, xmm0
     100:      	movsd	qword ptr [rdx + 8*rax], xmm2
     105:      	mov	rax, r9
     108:      	cmp	r8, r9
     10b:      	je	0x17f <dex_dot_vec3d_independent+0x17f>
     10d:      	mov	r9, rax
     110:      	shl	r9, 0x6
     114:      	add	rcx, r9
     117:      	add	rcx, 0x68
     11b:      	nop	dword ptr [rax + rax]
     120:      	movsd	xmm0, qword ptr [rcx - 0x68]
     125:      	mulsd	xmm0, qword ptr [rcx - 0x48]
     12a:      	movupd	xmm1, xmmword ptr [rcx - 0x60]
     12f:      	movupd	xmm2, xmmword ptr [rcx - 0x40]
     134:      	mulpd	xmm2, xmm1
     138:      	addsd	xmm0, xmm2
     13c:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
     140:      	addsd	xmm2, xmm0
     144:      	movsd	qword ptr [rdx + 8*rax], xmm2
     149:      	movsd	xmm0, qword ptr [rcx - 0x28]
     14e:      	mulsd	xmm0, qword ptr [rcx - 0x8]
     153:      	movupd	xmm1, xmmword ptr [rcx - 0x20]
     158:      	movupd	xmm2, xmmword ptr [rcx]
     15c:      	mulpd	xmm2, xmm1
     160:      	addsd	xmm0, xmm2
     164:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
     168:      	addsd	xmm2, xmm0
     16c:      	movsd	qword ptr [rdx + 8*rax + 0x8], xmm2
     172:      	add	rax, 0x2
     176:      	sub	rcx, -0x80
     17a:      	cmp	r8, rax
     17d:      	jne	0x120 <dex_dot_vec3d_independent+0x120>
     17f:      	ret
0000000000000000 <mag_dot_vec3d_independent>:
       0:      	test	r8, r8
       3:      	je	0x88 <mag_dot_vec3d_independent+0x88>
       9:      	cmp	r8, 0x4
       d:      	jb	0x30 <mag_dot_vec3d_independent+0x30>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	lea	r9, [r8 + 2*r8]
      17:      	shl	r9, 0x4
      1b:      	add	r9, rcx
      1e:      	cmp	rdx, r9
      21:      	setb	r9b
      25:      	cmp	rcx, rax
      28:      	setb	al
      2b:      	test	r9b, al
      2e:      	je	0x89 <mag_dot_vec3d_independent+0x89>
      30:      	xor	eax, eax
      32:      	lea	r9, [rax + 2*rax]
      36:      	shl	r9, 0x4
      3a:      	add	rcx, r9
      3d:      	add	rcx, 0x20
      41:      	xorpd	xmm0, xmm0
      45:      	nop	word ptr cs:[rax + rax]
      50:      	movsd	xmm1, qword ptr [rcx - 0x20]
      55:      	mulsd	xmm1, qword ptr [rcx - 0x8]
      5a:      	addsd	xmm1, xmm0
      5e:      	movupd	xmm2, xmmword ptr [rcx - 0x18]
      63:      	movupd	xmm3, xmmword ptr [rcx]
      67:      	mulpd	xmm3, xmm2
      6b:      	addsd	xmm1, xmm3
      6f:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      73:      	addsd	xmm3, xmm1
      77:      	movsd	qword ptr [rdx + 8*rax], xmm3
      7c:      	inc	rax
      7f:      	add	rcx, 0x30
      83:      	cmp	r8, rax
      86:      	jne	0x50 <mag_dot_vec3d_independent+0x50>
      88:      	ret
      89:      	mov	rax, r8
      8c:      	and	rax, -0x2
      90:      	lea	r9, [rcx + 0x58]
      94:      	xor	r10d, r10d
      97:      	xorpd	xmm0, xmm0
      9b:      	nop	dword ptr [rax + rax]
      a0:      	movsd	xmm1, qword ptr [r9 - 0x58]
      a6:      	movsd	xmm2, qword ptr [r9 - 0x50]
      ac:      	movsd	xmm3, qword ptr [r9 - 0x48]
      b2:      	movsd	xmm4, qword ptr [r9 - 0x40]
      b8:      	movhpd	xmm1, qword ptr [r9 - 0x28] # xmm1 = xmm1[0],mem[0]
      be:      	movhpd	xmm4, qword ptr [r9 - 0x10] # xmm4 = xmm4[0],mem[0]
      c4:      	mulpd	xmm4, xmm1
      c8:      	addpd	xmm4, xmm0
      cc:      	movhpd	xmm2, qword ptr [r9 - 0x20] # xmm2 = xmm2[0],mem[0]
      d2:      	movsd	xmm1, qword ptr [r9 - 0x38]
      d8:      	movhpd	xmm1, qword ptr [r9 - 0x8] # xmm1 = xmm1[0],mem[0]
      de:      	mulpd	xmm1, xmm2
      e2:      	addpd	xmm1, xmm4
      e6:      	movhpd	xmm3, qword ptr [r9 - 0x18] # xmm3 = xmm3[0],mem[0]
      ec:      	movsd	xmm2, qword ptr [r9 - 0x30]
      f2:      	movhpd	xmm2, qword ptr [r9]    # xmm2 = xmm2[0],mem[0]
      f7:      	mulpd	xmm2, xmm3
      fb:      	addpd	xmm2, xmm1
      ff:      	movupd	xmmword ptr [rdx + 8*r10], xmm2
     105:      	add	r10, 0x2
     109:      	add	r9, 0x60
     10d:      	cmp	rax, r10
     110:      	jne	0xa0 <mag_dot_vec3d_independent+0xa0>
     112:      	cmp	r8, rax
     115:      	je	0x88 <mag_dot_vec3d_independent+0x88>
     11b:      	jmp	0x32 <mag_dot_vec3d_independent+0x32>
0000000000000000 <dex_dot_vec3d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec3d_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec3d_dependent+0x31>
       b:      	movsd	xmm1, qword ptr [rip]   # 0x13 <dex_dot_vec3d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xca <dex_dot_vec3d_dependent+0xca>
      1f:      	jmp	0xf5 <dex_dot_vec3d_dependent+0xf5>
      24:      	movsd	xmm0, qword ptr [rip]   # 0x2c <dex_dot_vec3d_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      2c:      	movsd	qword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x68]
      3c:      	movsd	xmm0, qword ptr [rip]   # 0x44 <dex_dot_vec3d_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      44:      	xor	eax, eax
      46:      	movsd	xmm1, qword ptr [rip]   # 0x4e <dex_dot_vec3d_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      4e:      	nop
      50:      	mulsd	xmm0, xmm1
      54:      	addsd	xmm0, qword ptr [r10 - 0x68]
      5a:      	mulsd	xmm0, qword ptr [r10 - 0x48]
      60:      	movupd	xmm2, xmmword ptr [r10 - 0x60]
      66:      	movupd	xmm3, xmmword ptr [r10 - 0x40]
      6c:      	mulpd	xmm3, xmm2
      70:      	movupd	xmm2, xmmword ptr [r10 - 0x20]
      76:      	movupd	xmm4, xmmword ptr [r10]
      7b:      	addsd	xmm0, xmm3
      7f:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      83:      	addsd	xmm3, xmm0
      87:      	mulsd	xmm3, xmm1
      8b:      	addsd	xmm3, qword ptr [r10 - 0x28]
      91:      	mulsd	xmm3, qword ptr [r10 - 0x8]
      97:      	mulpd	xmm4, xmm2
      9b:      	addsd	xmm3, xmm4
      9f:      	unpckhpd	xmm4, xmm4              # xmm4 = xmm4[1,1]
      a3:      	movapd	xmm0, xmm4
      a7:      	addsd	xmm0, xmm3
      ab:      	add	rax, 0x2
      af:      	sub	r10, -0x80
      b3:      	cmp	r9, rax
      b6:      	jne	0x50 <dex_dot_vec3d_dependent+0x50>
      b8:      	movsd	xmm1, qword ptr [rip]   # 0xc0 <dex_dot_vec3d_dependent+0xc0>
		00000000000000bc:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      c0:      	mulsd	xmm1, xmm0
      c4:      	test	r8b, 0x1
      c8:      	je	0xf5 <dex_dot_vec3d_dependent+0xf5>
      ca:      	shl	rax, 0x6
      ce:      	addsd	xmm1, qword ptr [rcx + rax]
      d3:      	mulsd	xmm1, qword ptr [rcx + rax + 0x20]
      d9:      	movupd	xmm2, xmmword ptr [rcx + rax + 0x8]
      df:      	movupd	xmm0, xmmword ptr [rcx + rax + 0x28]
      e5:      	mulpd	xmm0, xmm2
      e9:      	addsd	xmm1, xmm0
      ed:      	unpckhpd	xmm0, xmm0              # xmm0 = xmm0[1,1]
      f1:      	addsd	xmm0, xmm1
      f5:      	movsd	qword ptr [rdx], xmm0
      f9:      	ret
0000000000000000 <mag_dot_vec3d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x59 <mag_dot_vec3d_dependent+0x59>
       5:      	add	rcx, 0x20
       9:      	movsd	xmm0, qword ptr [rip]   # 0x11 <mag_dot_vec3d_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      11:      	movsd	xmm1, qword ptr [rip]   # 0x19 <mag_dot_vec3d_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      19:      	xorpd	xmm2, xmm2
      1d:      	nop	dword ptr [rax]
      20:      	mulsd	xmm0, xmm1
      24:      	addsd	xmm0, qword ptr [rcx - 0x20]
      29:      	mulsd	xmm0, qword ptr [rcx - 0x8]
      2e:      	addsd	xmm0, xmm2
      32:      	movupd	xmm3, xmmword ptr [rcx - 0x18]
      37:      	movupd	xmm4, xmmword ptr [rcx]
      3b:      	mulpd	xmm4, xmm3
      3f:      	addsd	xmm0, xmm4
      43:      	unpckhpd	xmm4, xmm4              # xmm4 = xmm4[1,1]
      47:      	addsd	xmm0, xmm4
      4b:      	add	rcx, 0x30
      4f:      	dec	r8
      52:      	jne	0x20 <mag_dot_vec3d_dependent+0x20>
      54:      	movsd	qword ptr [rdx], xmm0
      58:      	ret
      59:      	movsd	xmm0, qword ptr [rip]   # 0x61 <mag_dot_vec3d_dependent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      61:      	movsd	qword ptr [rdx], xmm0
      65:      	ret
0000000000000000 <dex_dot_vec3fpc_independent>:
       0:      	test	r8, r8
       3:      	je	0x1f3 <dex_dot_vec3fpc_independent+0x1f3>
       9:      	cmp	r8, 0x4
       d:      	jb	0x31 <dex_dot_vec3fpc_independent+0x31>
       f:      	lea	rax, [rdx + 4*r8]
      13:      	lea	r9, [r8 + 2*r8]
      17:      	lea	r9, [rcx + 8*r9]
      1b:      	cmp	rdx, r9
      1e:      	setb	r9b
      22:      	cmp	rcx, rax
      25:      	setb	al
      28:      	test	r9b, al
      2b:      	je	0xf2 <dex_dot_vec3fpc_independent+0xf2>
      31:      	xor	eax, eax
      33:      	mov	r9, rax
      36:      	or	r9, 0x1
      3a:      	test	r8b, 0x1
      3e:      	je	0x76 <dex_dot_vec3fpc_independent+0x76>
      40:      	lea	r10, [rax + 2*rax]
      44:      	movss	xmm0, dword ptr [rcx + 8*r10]
      4a:      	mulss	xmm0, dword ptr [rcx + 8*r10 + 0xc]
      51:      	movsd	xmm1, qword ptr [rcx + 8*r10 + 0x4]
      58:      	movsd	xmm2, qword ptr [rcx + 8*r10 + 0x10]
      5f:      	mulps	xmm2, xmm1
      62:      	addss	xmm0, xmm2
      66:      	shufps	xmm2, xmm2, 0x55        # xmm2 = xmm2[1,1,1,1]
      6a:      	addss	xmm2, xmm0
      6e:      	movss	dword ptr [rdx + 4*rax], xmm2
      73:      	mov	rax, r9
      76:      	cmp	r8, r9
      79:      	je	0x1f3 <dex_dot_vec3fpc_independent+0x1f3>
      7f:      	lea	r9, [rax + 2*rax]
      83:      	lea	rcx, [rcx + 8*r9]
      87:      	add	rcx, 0x28
      8b:      	nop	dword ptr [rax + rax]
      90:      	movss	xmm0, dword ptr [rcx - 0x28]
      95:      	mulss	xmm0, dword ptr [rcx - 0x1c]
      9a:      	movsd	xmm1, qword ptr [rcx - 0x24]
      9f:      	movsd	xmm2, qword ptr [rcx - 0x18]
      a4:      	mulps	xmm2, xmm1
      a7:      	addss	xmm0, xmm2
      ab:      	shufps	xmm2, xmm2, 0x55        # xmm2 = xmm2[1,1,1,1]
      af:      	addss	xmm2, xmm0
      b3:      	movss	dword ptr [rdx + 4*rax], xmm2
      b8:      	movss	xmm0, dword ptr [rcx - 0x10]
      bd:      	mulss	xmm0, dword ptr [rcx - 0x4]
      c2:      	movsd	xmm1, qword ptr [rcx - 0xc]
      c7:      	movsd	xmm2, qword ptr [rcx]
      cb:      	mulps	xmm2, xmm1
      ce:      	addss	xmm0, xmm2
      d2:      	shufps	xmm2, xmm2, 0x55        # xmm2 = xmm2[1,1,1,1]
      d6:      	addss	xmm2, xmm0
      da:      	movss	dword ptr [rdx + 4*rax + 0x4], xmm2
      e0:      	add	rax, 0x2
      e4:      	add	rcx, 0x30
      e8:      	cmp	r8, rax
      eb:      	jne	0x90 <dex_dot_vec3fpc_independent+0x90>
      ed:      	jmp	0x1f3 <dex_dot_vec3fpc_independent+0x1f3>
      f2:      	mov	rax, r8
      f5:      	and	rax, -0x4
      f9:      	lea	r9, [rcx + 0x5c]
      fd:      	xor	r10d, r10d
     100:      	movss	xmm0, dword ptr [r9 - 0x14]
     106:      	movss	xmm1, dword ptr [r9 - 0x2c]
     10c:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     10f:      	movss	xmm0, dword ptr [r9 - 0x44]
     115:      	movss	xmm3, dword ptr [r9 - 0x5c]
     11b:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
     11e:      	movlhps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0]
     121:      	movss	xmm2, dword ptr [r9 - 0x58]
     127:      	movss	xmm0, dword ptr [r9 - 0x54]
     12d:      	movss	xmm1, dword ptr [r9 - 0x50]
     133:      	movss	xmm4, dword ptr [r9 - 0x8]
     139:      	movss	xmm5, dword ptr [r9 - 0x20]
     13f:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     142:      	movss	xmm4, dword ptr [r9 - 0x38]
     148:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     14b:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     14e:      	mulps	xmm1, xmm3
     151:      	movss	xmm3, dword ptr [r9 - 0x10]
     157:      	movss	xmm4, dword ptr [r9 - 0x28]
     15d:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     160:      	movss	xmm3, dword ptr [r9 - 0x40]
     166:      	unpcklps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0],xmm2[1],xmm3[1]
     169:      	movlhps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0]
     16c:      	movss	xmm3, dword ptr [r9 - 0x4]
     172:      	movss	xmm4, dword ptr [r9 - 0x1c]
     178:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     17b:      	movss	xmm3, dword ptr [r9 - 0x34]
     181:      	movss	xmm5, dword ptr [r9 - 0x4c]
     187:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     18a:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
     18d:      	mulps	xmm5, xmm2
     190:      	addps	xmm5, xmm1
     193:      	movss	xmm1, dword ptr [r9 - 0xc]
     199:      	movss	xmm2, dword ptr [r9 - 0x24]
     19f:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     1a2:      	movss	xmm1, dword ptr [r9 - 0x3c]
     1a8:      	unpcklps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     1ab:      	movlhps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0]
     1ae:      	movss	xmm1, dword ptr [r9]
     1b3:      	movss	xmm2, dword ptr [r9 - 0x18]
     1b9:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     1bc:      	movss	xmm1, dword ptr [r9 - 0x30]
     1c2:      	movss	xmm3, dword ptr [r9 - 0x48]
     1c8:      	unpcklps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0],xmm3[1],xmm1[1]
     1cb:      	movlhps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0]
     1ce:      	mulps	xmm3, xmm0
     1d1:      	addps	xmm3, xmm5
     1d4:      	movups	xmmword ptr [rdx + 4*r10], xmm3
     1d9:      	add	r10, 0x4
     1dd:      	add	r9, 0x60
     1e1:      	cmp	rax, r10
     1e4:      	jne	0x100 <dex_dot_vec3fpc_independent+0x100>
     1ea:      	cmp	r8, rax
     1ed:      	jne	0x33 <dex_dot_vec3fpc_independent+0x33>
     1f3:      	ret
0000000000000000 <mag_dot_vec3fpc_independent>:
       0:      	sub	rsp, 0x18
       4:      	movaps	xmmword ptr [rsp], xmm6
       8:      	test	r8, r8
       b:      	je	0x87 <mag_dot_vec3fpc_independent+0x87>
       d:      	cmp	r8, 0x4
      11:      	jb	0x31 <mag_dot_vec3fpc_independent+0x31>
      13:      	lea	rax, [rdx + 4*r8]
      17:      	lea	r9, [r8 + 2*r8]
      1b:      	lea	r9, [rcx + 8*r9]
      1f:      	cmp	rdx, r9
      22:      	setb	r9b
      26:      	cmp	rcx, rax
      29:      	setb	al
      2c:      	test	r9b, al
      2f:      	je	0x90 <mag_dot_vec3fpc_independent+0x90>
      31:      	xor	eax, eax
      33:      	lea	r9, [rax + 2*rax]
      37:      	lea	rcx, [rcx + 8*r9]
      3b:      	add	rcx, 0x10
      3f:      	xorps	xmm0, xmm0
      42:      	nop	word ptr cs:[rax + rax]
      50:      	movss	xmm1, dword ptr [rcx - 0x10]
      55:      	mulss	xmm1, dword ptr [rcx - 0x4]
      5a:      	addss	xmm1, xmm0
      5e:      	movsd	xmm2, qword ptr [rcx - 0xc]
      63:      	movsd	xmm3, qword ptr [rcx]
      67:      	mulps	xmm3, xmm2
      6a:      	addss	xmm1, xmm3
      6e:      	shufps	xmm3, xmm3, 0x55        # xmm3 = xmm3[1,1,1,1]
      72:      	addss	xmm3, xmm1
      76:      	movss	dword ptr [rdx + 4*rax], xmm3
      7b:      	inc	rax
      7e:      	add	rcx, 0x18
      82:      	cmp	r8, rax
      85:      	jne	0x50 <mag_dot_vec3fpc_independent+0x50>
      87:      	movaps	xmm6, xmmword ptr [rsp]
      8b:      	add	rsp, 0x18
      8f:      	ret
      90:      	mov	rax, r8
      93:      	and	rax, -0x4
      97:      	lea	r9, [rcx + 0x5c]
      9b:      	xor	r10d, r10d
      9e:      	xorps	xmm0, xmm0
      a1:      	nop	word ptr cs:[rax + rax]
      b0:      	movss	xmm1, dword ptr [r9 - 0x14]
      b6:      	movss	xmm2, dword ptr [r9 - 0x2c]
      bc:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
      bf:      	movss	xmm1, dword ptr [r9 - 0x44]
      c5:      	movss	xmm4, dword ptr [r9 - 0x5c]
      cb:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
      ce:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
      d1:      	movss	xmm3, dword ptr [r9 - 0x58]
      d7:      	movss	xmm1, dword ptr [r9 - 0x54]
      dd:      	movss	xmm2, dword ptr [r9 - 0x50]
      e3:      	movss	xmm5, dword ptr [r9 - 0x8]
      e9:      	movss	xmm6, dword ptr [r9 - 0x20]
      ef:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
      f2:      	movss	xmm5, dword ptr [r9 - 0x38]
      f8:      	unpcklps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0],xmm2[1],xmm5[1]
      fb:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
      fe:      	mulps	xmm2, xmm4
     101:      	addps	xmm2, xmm0
     104:      	movss	xmm4, dword ptr [r9 - 0x10]
     10a:      	movss	xmm5, dword ptr [r9 - 0x28]
     110:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     113:      	movss	xmm4, dword ptr [r9 - 0x40]
     119:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     11c:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     11f:      	movss	xmm4, dword ptr [r9 - 0x4]
     125:      	movss	xmm5, dword ptr [r9 - 0x1c]
     12b:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     12e:      	movss	xmm4, dword ptr [r9 - 0x34]
     134:      	movss	xmm6, dword ptr [r9 - 0x4c]
     13a:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
     13d:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     140:      	mulps	xmm6, xmm3
     143:      	addps	xmm6, xmm2
     146:      	movss	xmm2, dword ptr [r9 - 0xc]
     14c:      	movss	xmm3, dword ptr [r9 - 0x24]
     152:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     155:      	movss	xmm2, dword ptr [r9 - 0x3c]
     15b:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
     15e:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
     161:      	movss	xmm2, dword ptr [r9]
     166:      	movss	xmm3, dword ptr [r9 - 0x18]
     16c:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     16f:      	movss	xmm2, dword ptr [r9 - 0x30]
     175:      	movss	xmm4, dword ptr [r9 - 0x48]
     17b:      	unpcklps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0],xmm4[1],xmm2[1]
     17e:      	movlhps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0]
     181:      	mulps	xmm4, xmm1
     184:      	addps	xmm4, xmm6
     187:      	movups	xmmword ptr [rdx + 4*r10], xmm4
     18c:      	add	r10, 0x4
     190:      	add	r9, 0x60
     194:      	cmp	rax, r10
     197:      	jne	0xb0 <mag_dot_vec3fpc_independent+0xb0>
     19d:      	cmp	r8, rax
     1a0:      	je	0x87 <mag_dot_vec3fpc_independent+0x87>
     1a6:      	jmp	0x33 <mag_dot_vec3fpc_independent+0x33>
0000000000000000 <dex_dot_vec3fpc_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec3fpc_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec3fpc_dependent+0x31>
       b:      	movss	xmm1, dword ptr [rip]   # 0x13 <dex_dot_vec3fpc_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3d000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xc7 <dex_dot_vec3fpc_dependent+0xc7>
      1f:      	jmp	0xf1 <dex_dot_vec3fpc_dependent+0xf1>
      24:      	movss	xmm0, dword ptr [rip]   # 0x2c <dex_dot_vec3fpc_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3e800000
      2c:      	movss	dword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x28]
      3c:      	movss	xmm0, dword ptr [rip]   # 0x44 <dex_dot_vec3fpc_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3e800000
      44:      	xor	eax, eax
      46:      	movss	xmm1, dword ptr [rip]   # 0x4e <dex_dot_vec3fpc_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3e000000
      4e:      	nop
      50:      	mulss	xmm0, xmm1
      54:      	addss	xmm0, dword ptr [r10 - 0x28]
      5a:      	mulss	xmm0, dword ptr [r10 - 0x1c]
      60:      	movsd	xmm2, qword ptr [r10 - 0x24]
      66:      	movsd	xmm3, qword ptr [r10 - 0x18]
      6c:      	mulps	xmm3, xmm2
      6f:      	movsd	xmm2, qword ptr [r10 - 0xc]
      75:      	movsd	xmm4, qword ptr [r10]
      7a:      	addss	xmm0, xmm3
      7e:      	shufps	xmm3, xmm3, 0x55        # xmm3 = xmm3[1,1,1,1]
      82:      	addss	xmm3, xmm0
      86:      	mulss	xmm3, xmm1
      8a:      	addss	xmm3, dword ptr [r10 - 0x10]
      90:      	mulss	xmm3, dword ptr [r10 - 0x4]
      96:      	mulps	xmm4, xmm2
      99:      	addss	xmm3, xmm4
      9d:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      a1:      	movaps	xmm0, xmm4
      a4:      	addss	xmm0, xmm3
      a8:      	add	rax, 0x2
      ac:      	add	r10, 0x30
      b0:      	cmp	r9, rax
      b3:      	jne	0x50 <dex_dot_vec3fpc_dependent+0x50>
      b5:      	movss	xmm1, dword ptr [rip]   # 0xbd <dex_dot_vec3fpc_dependent+0xbd>
		00000000000000b9:  IMAGE_REL_AMD64_REL32	__real@3e000000
      bd:      	mulss	xmm1, xmm0
      c1:      	test	r8b, 0x1
      c5:      	je	0xf1 <dex_dot_vec3fpc_dependent+0xf1>
      c7:      	lea	rax, [rax + 2*rax]
      cb:      	addss	xmm1, dword ptr [rcx + 8*rax]
      d0:      	mulss	xmm1, dword ptr [rcx + 8*rax + 0xc]
      d6:      	movsd	xmm2, qword ptr [rcx + 8*rax + 0x4]
      dc:      	movsd	xmm0, qword ptr [rcx + 8*rax + 0x10]
      e2:      	mulps	xmm0, xmm2
      e5:      	addss	xmm1, xmm0
      e9:      	shufps	xmm0, xmm0, 0x55        # xmm0 = xmm0[1,1,1,1]
      ed:      	addss	xmm0, xmm1
      f1:      	movss	dword ptr [rdx], xmm0
      f5:      	ret
0000000000000000 <mag_dot_vec3fpc_dependent>:
       0:      	test	r8, r8
       3:      	je	0x58 <mag_dot_vec3fpc_dependent+0x58>
       5:      	add	rcx, 0x10
       9:      	movss	xmm0, dword ptr [rip]   # 0x11 <mag_dot_vec3fpc_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	movss	xmm1, dword ptr [rip]   # 0x19 <mag_dot_vec3fpc_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e000000
      19:      	xorps	xmm2, xmm2
      1c:      	nop	dword ptr [rax]
      20:      	mulss	xmm0, xmm1
      24:      	addss	xmm0, dword ptr [rcx - 0x10]
      29:      	mulss	xmm0, dword ptr [rcx - 0x4]
      2e:      	addss	xmm0, xmm2
      32:      	movsd	xmm3, qword ptr [rcx - 0xc]
      37:      	movsd	xmm4, qword ptr [rcx]
      3b:      	mulps	xmm4, xmm3
      3e:      	addss	xmm0, xmm4
      42:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      46:      	addss	xmm0, xmm4
      4a:      	add	rcx, 0x18
      4e:      	dec	r8
      51:      	jne	0x20 <mag_dot_vec3fpc_dependent+0x20>
      53:      	movss	dword ptr [rdx], xmm0
      57:      	ret
      58:      	movss	xmm0, dword ptr [rip]   # 0x60 <mag_dot_vec3fpc_dependent+0x60>
		000000000000005c:  IMAGE_REL_AMD64_REL32	__real@3e800000
      60:      	movss	dword ptr [rdx], xmm0
      64:      	ret
0000000000000000 <dex_dot_vec3dpc_independent>:
       0:      	test	r8, r8
       3:      	je	0x197 <dex_dot_vec3dpc_independent+0x197>
       9:      	cmp	r8, 0x4
       d:      	jb	0x34 <dex_dot_vec3dpc_independent+0x34>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	lea	r9, [r8 + 2*r8]
      17:      	shl	r9, 0x4
      1b:      	add	r9, rcx
      1e:      	cmp	rdx, r9
      21:      	setb	r9b
      25:      	cmp	rcx, rax
      28:      	setb	al
      2b:      	test	r9b, al
      2e:      	je	0x104 <dex_dot_vec3dpc_independent+0x104>
      34:      	xor	eax, eax
      36:      	mov	r9, rax
      39:      	or	r9, 0x1
      3d:      	test	r8b, 0x1
      41:      	je	0x7e <dex_dot_vec3dpc_independent+0x7e>
      43:      	lea	r10, [rax + 2*rax]
      47:      	shl	r10, 0x4
      4b:      	movsd	xmm0, qword ptr [rcx + r10]
      51:      	mulsd	xmm0, qword ptr [rcx + r10 + 0x18]
      58:      	movupd	xmm1, xmmword ptr [rcx + r10 + 0x8]
      5f:      	movupd	xmm2, xmmword ptr [rcx + r10 + 0x20]
      66:      	mulpd	xmm2, xmm1
      6a:      	addsd	xmm0, xmm2
      6e:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
      72:      	addsd	xmm2, xmm0
      76:      	movsd	qword ptr [rdx + 8*rax], xmm2
      7b:      	mov	rax, r9
      7e:      	cmp	r8, r9
      81:      	je	0x197 <dex_dot_vec3dpc_independent+0x197>
      87:      	lea	r9, [rax + 2*rax]
      8b:      	shl	r9, 0x4
      8f:      	add	rcx, r9
      92:      	add	rcx, 0x50
      96:      	nop	word ptr cs:[rax + rax]
      a0:      	movsd	xmm0, qword ptr [rcx - 0x50]
      a5:      	mulsd	xmm0, qword ptr [rcx - 0x38]
      aa:      	movupd	xmm1, xmmword ptr [rcx - 0x48]
      af:      	movupd	xmm2, xmmword ptr [rcx - 0x30]
      b4:      	mulpd	xmm2, xmm1
      b8:      	addsd	xmm0, xmm2
      bc:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
      c0:      	addsd	xmm2, xmm0
      c4:      	movsd	qword ptr [rdx + 8*rax], xmm2
      c9:      	movsd	xmm0, qword ptr [rcx - 0x20]
      ce:      	mulsd	xmm0, qword ptr [rcx - 0x8]
      d3:      	movupd	xmm1, xmmword ptr [rcx - 0x18]
      d8:      	movupd	xmm2, xmmword ptr [rcx]
      dc:      	mulpd	xmm2, xmm1
      e0:      	addsd	xmm0, xmm2
      e4:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
      e8:      	addsd	xmm2, xmm0
      ec:      	movsd	qword ptr [rdx + 8*rax + 0x8], xmm2
      f2:      	add	rax, 0x2
      f6:      	add	rcx, 0x60
      fa:      	cmp	r8, rax
      fd:      	jne	0xa0 <dex_dot_vec3dpc_independent+0xa0>
      ff:      	jmp	0x197 <dex_dot_vec3dpc_independent+0x197>
     104:      	mov	rax, r8
     107:      	and	rax, -0x2
     10b:      	lea	r9, [rcx + 0x58]
     10f:      	xor	r10d, r10d
     112:      	nop	word ptr cs:[rax + rax]
     120:      	movsd	xmm0, qword ptr [r9 - 0x58]
     126:      	movsd	xmm1, qword ptr [r9 - 0x50]
     12c:      	movsd	xmm2, qword ptr [r9 - 0x40]
     132:      	movhpd	xmm0, qword ptr [r9 - 0x28] # xmm0 = xmm0[0],mem[0]
     138:      	movhpd	xmm2, qword ptr [r9 - 0x10] # xmm2 = xmm2[0],mem[0]
     13e:      	movsd	xmm3, qword ptr [r9 - 0x48]
     144:      	mulpd	xmm2, xmm0
     148:      	movhpd	xmm1, qword ptr [r9 - 0x20] # xmm1 = xmm1[0],mem[0]
     14e:      	movsd	xmm0, qword ptr [r9 - 0x38]
     154:      	movhpd	xmm0, qword ptr [r9 - 0x8] # xmm0 = xmm0[0],mem[0]
     15a:      	mulpd	xmm0, xmm1
     15e:      	addpd	xmm0, xmm2
     162:      	movhpd	xmm3, qword ptr [r9 - 0x18] # xmm3 = xmm3[0],mem[0]
     168:      	movsd	xmm1, qword ptr [r9 - 0x30]
     16e:      	movhpd	xmm1, qword ptr [r9]    # xmm1 = xmm1[0],mem[0]
     173:      	mulpd	xmm1, xmm3
     177:      	addpd	xmm1, xmm0
     17b:      	movupd	xmmword ptr [rdx + 8*r10], xmm1
     181:      	add	r10, 0x2
     185:      	add	r9, 0x60
     189:      	cmp	rax, r10
     18c:      	jne	0x120 <dex_dot_vec3dpc_independent+0x120>
     18e:      	cmp	r8, rax
     191:      	jne	0x36 <dex_dot_vec3dpc_independent+0x36>
     197:      	ret
0000000000000000 <mag_dot_vec3dpc_independent>:
       0:      	test	r8, r8
       3:      	je	0x88 <mag_dot_vec3dpc_independent+0x88>
       9:      	cmp	r8, 0x4
       d:      	jb	0x30 <mag_dot_vec3dpc_independent+0x30>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	lea	r9, [r8 + 2*r8]
      17:      	shl	r9, 0x4
      1b:      	add	r9, rcx
      1e:      	cmp	rdx, r9
      21:      	setb	r9b
      25:      	cmp	rcx, rax
      28:      	setb	al
      2b:      	test	r9b, al
      2e:      	je	0x89 <mag_dot_vec3dpc_independent+0x89>
      30:      	xor	eax, eax
      32:      	lea	r9, [rax + 2*rax]
      36:      	shl	r9, 0x4
      3a:      	add	rcx, r9
      3d:      	add	rcx, 0x20
      41:      	xorpd	xmm0, xmm0
      45:      	nop	word ptr cs:[rax + rax]
      50:      	movsd	xmm1, qword ptr [rcx - 0x20]
      55:      	mulsd	xmm1, qword ptr [rcx - 0x8]
      5a:      	addsd	xmm1, xmm0
      5e:      	movupd	xmm2, xmmword ptr [rcx - 0x18]
      63:      	movupd	xmm3, xmmword ptr [rcx]
      67:      	mulpd	xmm3, xmm2
      6b:      	addsd	xmm1, xmm3
      6f:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      73:      	addsd	xmm3, xmm1
      77:      	movsd	qword ptr [rdx + 8*rax], xmm3
      7c:      	inc	rax
      7f:      	add	rcx, 0x30
      83:      	cmp	r8, rax
      86:      	jne	0x50 <mag_dot_vec3dpc_independent+0x50>
      88:      	ret
      89:      	mov	rax, r8
      8c:      	and	rax, -0x2
      90:      	lea	r9, [rcx + 0x58]
      94:      	xor	r10d, r10d
      97:      	xorpd	xmm0, xmm0
      9b:      	nop	dword ptr [rax + rax]
      a0:      	movsd	xmm1, qword ptr [r9 - 0x58]
      a6:      	movsd	xmm2, qword ptr [r9 - 0x50]
      ac:      	movsd	xmm3, qword ptr [r9 - 0x48]
      b2:      	movsd	xmm4, qword ptr [r9 - 0x40]
      b8:      	movhpd	xmm1, qword ptr [r9 - 0x28] # xmm1 = xmm1[0],mem[0]
      be:      	movhpd	xmm4, qword ptr [r9 - 0x10] # xmm4 = xmm4[0],mem[0]
      c4:      	mulpd	xmm4, xmm1
      c8:      	addpd	xmm4, xmm0
      cc:      	movhpd	xmm2, qword ptr [r9 - 0x20] # xmm2 = xmm2[0],mem[0]
      d2:      	movsd	xmm1, qword ptr [r9 - 0x38]
      d8:      	movhpd	xmm1, qword ptr [r9 - 0x8] # xmm1 = xmm1[0],mem[0]
      de:      	mulpd	xmm1, xmm2
      e2:      	addpd	xmm1, xmm4
      e6:      	movhpd	xmm3, qword ptr [r9 - 0x18] # xmm3 = xmm3[0],mem[0]
      ec:      	movsd	xmm2, qword ptr [r9 - 0x30]
      f2:      	movhpd	xmm2, qword ptr [r9]    # xmm2 = xmm2[0],mem[0]
      f7:      	mulpd	xmm2, xmm3
      fb:      	addpd	xmm2, xmm1
      ff:      	movupd	xmmword ptr [rdx + 8*r10], xmm2
     105:      	add	r10, 0x2
     109:      	add	r9, 0x60
     10d:      	cmp	rax, r10
     110:      	jne	0xa0 <mag_dot_vec3dpc_independent+0xa0>
     112:      	cmp	r8, rax
     115:      	je	0x88 <mag_dot_vec3dpc_independent+0x88>
     11b:      	jmp	0x32 <mag_dot_vec3dpc_independent+0x32>
0000000000000000 <dex_dot_vec3dpc_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec3dpc_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec3dpc_dependent+0x31>
       b:      	movsd	xmm1, qword ptr [rip]   # 0x13 <dex_dot_vec3dpc_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xca <dex_dot_vec3dpc_dependent+0xca>
      1f:      	jmp	0xf9 <dex_dot_vec3dpc_dependent+0xf9>
      24:      	movsd	xmm0, qword ptr [rip]   # 0x2c <dex_dot_vec3dpc_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      2c:      	movsd	qword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x50]
      3c:      	movsd	xmm0, qword ptr [rip]   # 0x44 <dex_dot_vec3dpc_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      44:      	xor	eax, eax
      46:      	movsd	xmm1, qword ptr [rip]   # 0x4e <dex_dot_vec3dpc_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      4e:      	nop
      50:      	mulsd	xmm0, xmm1
      54:      	addsd	xmm0, qword ptr [r10 - 0x50]
      5a:      	mulsd	xmm0, qword ptr [r10 - 0x38]
      60:      	movupd	xmm2, xmmword ptr [r10 - 0x48]
      66:      	movupd	xmm3, xmmword ptr [r10 - 0x30]
      6c:      	mulpd	xmm3, xmm2
      70:      	movupd	xmm2, xmmword ptr [r10 - 0x18]
      76:      	movupd	xmm4, xmmword ptr [r10]
      7b:      	addsd	xmm0, xmm3
      7f:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      83:      	addsd	xmm3, xmm0
      87:      	mulsd	xmm3, xmm1
      8b:      	addsd	xmm3, qword ptr [r10 - 0x20]
      91:      	mulsd	xmm3, qword ptr [r10 - 0x8]
      97:      	mulpd	xmm4, xmm2
      9b:      	addsd	xmm3, xmm4
      9f:      	unpckhpd	xmm4, xmm4              # xmm4 = xmm4[1,1]
      a3:      	movapd	xmm0, xmm4
      a7:      	addsd	xmm0, xmm3
      ab:      	add	rax, 0x2
      af:      	add	r10, 0x60
      b3:      	cmp	r9, rax
      b6:      	jne	0x50 <dex_dot_vec3dpc_dependent+0x50>
      b8:      	movsd	xmm1, qword ptr [rip]   # 0xc0 <dex_dot_vec3dpc_dependent+0xc0>
		00000000000000bc:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      c0:      	mulsd	xmm1, xmm0
      c4:      	test	r8b, 0x1
      c8:      	je	0xf9 <dex_dot_vec3dpc_dependent+0xf9>
      ca:      	lea	rax, [rax + 2*rax]
      ce:      	shl	rax, 0x4
      d2:      	addsd	xmm1, qword ptr [rcx + rax]
      d7:      	mulsd	xmm1, qword ptr [rcx + rax + 0x18]
      dd:      	movupd	xmm2, xmmword ptr [rcx + rax + 0x8]
      e3:      	movupd	xmm0, xmmword ptr [rcx + rax + 0x20]
      e9:      	mulpd	xmm0, xmm2
      ed:      	addsd	xmm1, xmm0
      f1:      	unpckhpd	xmm0, xmm0              # xmm0 = xmm0[1,1]
      f5:      	addsd	xmm0, xmm1
      f9:      	movsd	qword ptr [rdx], xmm0
      fd:      	ret
0000000000000000 <mag_dot_vec3dpc_dependent>:
       0:      	test	r8, r8
       3:      	je	0x59 <mag_dot_vec3dpc_dependent+0x59>
       5:      	add	rcx, 0x20
       9:      	movsd	xmm0, qword ptr [rip]   # 0x11 <mag_dot_vec3dpc_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      11:      	movsd	xmm1, qword ptr [rip]   # 0x19 <mag_dot_vec3dpc_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      19:      	xorpd	xmm2, xmm2
      1d:      	nop	dword ptr [rax]
      20:      	mulsd	xmm0, xmm1
      24:      	addsd	xmm0, qword ptr [rcx - 0x20]
      29:      	mulsd	xmm0, qword ptr [rcx - 0x8]
      2e:      	addsd	xmm0, xmm2
      32:      	movupd	xmm3, xmmword ptr [rcx - 0x18]
      37:      	movupd	xmm4, xmmword ptr [rcx]
      3b:      	mulpd	xmm4, xmm3
      3f:      	addsd	xmm0, xmm4
      43:      	unpckhpd	xmm4, xmm4              # xmm4 = xmm4[1,1]
      47:      	addsd	xmm0, xmm4
      4b:      	add	rcx, 0x30
      4f:      	dec	r8
      52:      	jne	0x20 <mag_dot_vec3dpc_dependent+0x20>
      54:      	movsd	qword ptr [rdx], xmm0
      58:      	ret
      59:      	movsd	xmm0, qword ptr [rip]   # 0x61 <mag_dot_vec3dpc_dependent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      61:      	movsd	qword ptr [rdx], xmm0
      65:      	ret
0000000000000000 <dex_dot_vec3fpd_independent>:
       0:      	test	r8, r8
       3:      	je	0x20d <dex_dot_vec3fpd_independent+0x20d>
       9:      	cmp	r8, 0x5
       d:      	jb	0x33 <dex_dot_vec3fpd_independent+0x33>
       f:      	lea	rax, [rdx + 4*r8]
      13:      	mov	r9, r8
      16:      	shl	r9, 0x5
      1a:      	add	r9, rcx
      1d:      	add	r9, -0x4
      21:      	cmp	rdx, r9
      24:      	setb	r9b
      28:      	cmp	rcx, rax
      2b:      	setb	al
      2e:      	test	r9b, al
      31:      	je	0x3a <dex_dot_vec3fpd_independent+0x3a>
      33:      	xor	eax, eax
      35:      	jmp	0x14a <dex_dot_vec3fpd_independent+0x14a>
      3a:      	mov	eax, r8d
      3d:      	and	eax, 0x3
      40:      	mov	r9d, 0x4
      46:      	cmovne	r9, rax
      4a:      	mov	rax, r8
      4d:      	sub	rax, r9
      50:      	lea	r9, [rcx + 0x78]
      54:      	xor	r10d, r10d
      57:      	nop	word ptr [rax + rax]
      60:      	movss	xmm0, dword ptr [r9 - 0x18]
      66:      	movss	xmm1, dword ptr [r9 - 0x38]
      6c:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
      6f:      	movss	xmm0, dword ptr [r9 - 0x58]
      75:      	movss	xmm3, dword ptr [r9 - 0x78]
      7b:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
      7e:      	movlhps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0]
      81:      	movss	xmm2, dword ptr [r9 - 0x74]
      87:      	movss	xmm0, dword ptr [r9 - 0x70]
      8d:      	movss	xmm1, dword ptr [r9 - 0x68]
      93:      	movss	xmm4, dword ptr [r9 - 0x8]
      99:      	movss	xmm5, dword ptr [r9 - 0x28]
      9f:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
      a2:      	movss	xmm4, dword ptr [r9 - 0x48]
      a8:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
      ab:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
      ae:      	mulps	xmm1, xmm3
      b1:      	movss	xmm3, dword ptr [r9 - 0x14]
      b7:      	movss	xmm4, dword ptr [r9 - 0x34]
      bd:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
      c0:      	movss	xmm3, dword ptr [r9 - 0x54]
      c6:      	unpcklps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0],xmm2[1],xmm3[1]
      c9:      	movlhps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0]
      cc:      	movss	xmm3, dword ptr [r9 - 0x4]
      d2:      	movss	xmm4, dword ptr [r9 - 0x24]
      d8:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
      db:      	movss	xmm3, dword ptr [r9 - 0x44]
      e1:      	movss	xmm5, dword ptr [r9 - 0x64]
      e7:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
      ea:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
      ed:      	mulps	xmm5, xmm2
      f0:      	addps	xmm5, xmm1
      f3:      	movss	xmm1, dword ptr [r9 - 0x10]
      f9:      	movss	xmm2, dword ptr [r9 - 0x30]
      ff:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     102:      	movss	xmm1, dword ptr [r9 - 0x50]
     108:      	unpcklps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     10b:      	movlhps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0]
     10e:      	movss	xmm1, dword ptr [r9]
     113:      	movss	xmm2, dword ptr [r9 - 0x20]
     119:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     11c:      	movss	xmm1, dword ptr [r9 - 0x40]
     122:      	movss	xmm3, dword ptr [r9 - 0x60]
     128:      	unpcklps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0],xmm3[1],xmm1[1]
     12b:      	movlhps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0]
     12e:      	mulps	xmm3, xmm0
     131:      	addps	xmm3, xmm5
     134:      	movups	xmmword ptr [rdx + 4*r10], xmm3
     139:      	add	r10, 0x4
     13d:      	sub	r9, -0x80
     141:      	cmp	rax, r10
     144:      	jne	0x60 <dex_dot_vec3fpd_independent+0x60>
     14a:      	mov	r10d, r8d
     14d:      	sub	r10d, eax
     150:      	lea	r9, [rax + 0x1]
     154:      	test	r10b, 0x1
     158:      	je	0x193 <dex_dot_vec3fpd_independent+0x193>
     15a:      	mov	r10, rax
     15d:      	shl	r10, 0x5
     161:      	movss	xmm0, dword ptr [rcx + r10]
     167:      	mulss	xmm0, dword ptr [rcx + r10 + 0x10]
     16e:      	movsd	xmm1, qword ptr [rcx + r10 + 0x4]
     175:      	movsd	xmm2, qword ptr [rcx + r10 + 0x14]
     17c:      	mulps	xmm2, xmm1
     17f:      	addss	xmm0, xmm2
     183:      	shufps	xmm2, xmm2, 0x55        # xmm2 = xmm2[1,1,1,1]
     187:      	addss	xmm2, xmm0
     18b:      	movss	dword ptr [rdx + 4*rax], xmm2
     190:      	mov	rax, r9
     193:      	cmp	r8, r9
     196:      	je	0x20d <dex_dot_vec3fpd_independent+0x20d>
     198:      	mov	r9, rax
     19b:      	shl	r9, 0x5
     19f:      	add	rcx, r9
     1a2:      	add	rcx, 0x34
     1a6:      	nop	word ptr cs:[rax + rax]
     1b0:      	movss	xmm0, dword ptr [rcx - 0x34]
     1b5:      	mulss	xmm0, dword ptr [rcx - 0x24]
     1ba:      	movsd	xmm1, qword ptr [rcx - 0x30]
     1bf:      	movsd	xmm2, qword ptr [rcx - 0x20]
     1c4:      	mulps	xmm2, xmm1
     1c7:      	addss	xmm0, xmm2
     1cb:      	shufps	xmm2, xmm2, 0x55        # xmm2 = xmm2[1,1,1,1]
     1cf:      	addss	xmm2, xmm0
     1d3:      	movss	dword ptr [rdx + 4*rax], xmm2
     1d8:      	movss	xmm0, dword ptr [rcx - 0x14]
     1dd:      	mulss	xmm0, dword ptr [rcx - 0x4]
     1e2:      	movsd	xmm1, qword ptr [rcx - 0x10]
     1e7:      	movsd	xmm2, qword ptr [rcx]
     1eb:      	mulps	xmm2, xmm1
     1ee:      	addss	xmm0, xmm2
     1f2:      	shufps	xmm2, xmm2, 0x55        # xmm2 = xmm2[1,1,1,1]
     1f6:      	addss	xmm2, xmm0
     1fa:      	movss	dword ptr [rdx + 4*rax + 0x4], xmm2
     200:      	add	rax, 0x2
     204:      	add	rcx, 0x40
     208:      	cmp	r8, rax
     20b:      	jne	0x1b0 <dex_dot_vec3fpd_independent+0x1b0>
     20d:      	ret
0000000000000000 <mag_dot_vec3fpd_independent>:
       0:      	sub	rsp, 0x18
       4:      	movaps	xmmword ptr [rsp], xmm6
       8:      	test	r8, r8
       b:      	je	0x87 <mag_dot_vec3fpd_independent+0x87>
       d:      	cmp	r8, 0x4
      11:      	jb	0x31 <mag_dot_vec3fpd_independent+0x31>
      13:      	lea	rax, [rdx + 4*r8]
      17:      	lea	r9, [r8 + 2*r8]
      1b:      	lea	r9, [rcx + 8*r9]
      1f:      	cmp	rdx, r9
      22:      	setb	r9b
      26:      	cmp	rcx, rax
      29:      	setb	al
      2c:      	test	r9b, al
      2f:      	je	0x90 <mag_dot_vec3fpd_independent+0x90>
      31:      	xor	eax, eax
      33:      	lea	r9, [rax + 2*rax]
      37:      	lea	rcx, [rcx + 8*r9]
      3b:      	add	rcx, 0x10
      3f:      	xorps	xmm0, xmm0
      42:      	nop	word ptr cs:[rax + rax]
      50:      	movss	xmm1, dword ptr [rcx - 0x10]
      55:      	mulss	xmm1, dword ptr [rcx - 0x4]
      5a:      	addss	xmm1, xmm0
      5e:      	movsd	xmm2, qword ptr [rcx - 0xc]
      63:      	movsd	xmm3, qword ptr [rcx]
      67:      	mulps	xmm3, xmm2
      6a:      	addss	xmm1, xmm3
      6e:      	shufps	xmm3, xmm3, 0x55        # xmm3 = xmm3[1,1,1,1]
      72:      	addss	xmm3, xmm1
      76:      	movss	dword ptr [rdx + 4*rax], xmm3
      7b:      	inc	rax
      7e:      	add	rcx, 0x18
      82:      	cmp	r8, rax
      85:      	jne	0x50 <mag_dot_vec3fpd_independent+0x50>
      87:      	movaps	xmm6, xmmword ptr [rsp]
      8b:      	add	rsp, 0x18
      8f:      	ret
      90:      	mov	rax, r8
      93:      	and	rax, -0x4
      97:      	lea	r9, [rcx + 0x5c]
      9b:      	xor	r10d, r10d
      9e:      	xorps	xmm0, xmm0
      a1:      	nop	word ptr cs:[rax + rax]
      b0:      	movss	xmm1, dword ptr [r9 - 0x14]
      b6:      	movss	xmm2, dword ptr [r9 - 0x2c]
      bc:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
      bf:      	movss	xmm1, dword ptr [r9 - 0x44]
      c5:      	movss	xmm4, dword ptr [r9 - 0x5c]
      cb:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
      ce:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
      d1:      	movss	xmm3, dword ptr [r9 - 0x58]
      d7:      	movss	xmm1, dword ptr [r9 - 0x54]
      dd:      	movss	xmm2, dword ptr [r9 - 0x50]
      e3:      	movss	xmm5, dword ptr [r9 - 0x8]
      e9:      	movss	xmm6, dword ptr [r9 - 0x20]
      ef:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
      f2:      	movss	xmm5, dword ptr [r9 - 0x38]
      f8:      	unpcklps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0],xmm2[1],xmm5[1]
      fb:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
      fe:      	mulps	xmm2, xmm4
     101:      	addps	xmm2, xmm0
     104:      	movss	xmm4, dword ptr [r9 - 0x10]
     10a:      	movss	xmm5, dword ptr [r9 - 0x28]
     110:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     113:      	movss	xmm4, dword ptr [r9 - 0x40]
     119:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     11c:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     11f:      	movss	xmm4, dword ptr [r9 - 0x4]
     125:      	movss	xmm5, dword ptr [r9 - 0x1c]
     12b:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     12e:      	movss	xmm4, dword ptr [r9 - 0x34]
     134:      	movss	xmm6, dword ptr [r9 - 0x4c]
     13a:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
     13d:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     140:      	mulps	xmm6, xmm3
     143:      	addps	xmm6, xmm2
     146:      	movss	xmm2, dword ptr [r9 - 0xc]
     14c:      	movss	xmm3, dword ptr [r9 - 0x24]
     152:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     155:      	movss	xmm2, dword ptr [r9 - 0x3c]
     15b:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
     15e:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
     161:      	movss	xmm2, dword ptr [r9]
     166:      	movss	xmm3, dword ptr [r9 - 0x18]
     16c:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     16f:      	movss	xmm2, dword ptr [r9 - 0x30]
     175:      	movss	xmm4, dword ptr [r9 - 0x48]
     17b:      	unpcklps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0],xmm4[1],xmm2[1]
     17e:      	movlhps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0]
     181:      	mulps	xmm4, xmm1
     184:      	addps	xmm4, xmm6
     187:      	movups	xmmword ptr [rdx + 4*r10], xmm4
     18c:      	add	r10, 0x4
     190:      	add	r9, 0x60
     194:      	cmp	rax, r10
     197:      	jne	0xb0 <mag_dot_vec3fpd_independent+0xb0>
     19d:      	cmp	r8, rax
     1a0:      	je	0x87 <mag_dot_vec3fpd_independent+0x87>
     1a6:      	jmp	0x33 <mag_dot_vec3fpd_independent+0x33>
0000000000000000 <dex_dot_vec3fpd_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec3fpd_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec3fpd_dependent+0x31>
       b:      	movss	xmm1, dword ptr [rip]   # 0x13 <dex_dot_vec3fpd_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3d000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xc7 <dex_dot_vec3fpd_dependent+0xc7>
      1f:      	jmp	0xf1 <dex_dot_vec3fpd_dependent+0xf1>
      24:      	movss	xmm0, dword ptr [rip]   # 0x2c <dex_dot_vec3fpd_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3e800000
      2c:      	movss	dword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x34]
      3c:      	movss	xmm0, dword ptr [rip]   # 0x44 <dex_dot_vec3fpd_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3e800000
      44:      	xor	eax, eax
      46:      	movss	xmm1, dword ptr [rip]   # 0x4e <dex_dot_vec3fpd_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3e000000
      4e:      	nop
      50:      	mulss	xmm0, xmm1
      54:      	addss	xmm0, dword ptr [r10 - 0x34]
      5a:      	mulss	xmm0, dword ptr [r10 - 0x24]
      60:      	movsd	xmm2, qword ptr [r10 - 0x30]
      66:      	movsd	xmm3, qword ptr [r10 - 0x20]
      6c:      	mulps	xmm3, xmm2
      6f:      	movsd	xmm2, qword ptr [r10 - 0x10]
      75:      	movsd	xmm4, qword ptr [r10]
      7a:      	addss	xmm0, xmm3
      7e:      	shufps	xmm3, xmm3, 0x55        # xmm3 = xmm3[1,1,1,1]
      82:      	addss	xmm3, xmm0
      86:      	mulss	xmm3, xmm1
      8a:      	addss	xmm3, dword ptr [r10 - 0x14]
      90:      	mulss	xmm3, dword ptr [r10 - 0x4]
      96:      	mulps	xmm4, xmm2
      99:      	addss	xmm3, xmm4
      9d:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      a1:      	movaps	xmm0, xmm4
      a4:      	addss	xmm0, xmm3
      a8:      	add	rax, 0x2
      ac:      	add	r10, 0x40
      b0:      	cmp	r9, rax
      b3:      	jne	0x50 <dex_dot_vec3fpd_dependent+0x50>
      b5:      	movss	xmm1, dword ptr [rip]   # 0xbd <dex_dot_vec3fpd_dependent+0xbd>
		00000000000000b9:  IMAGE_REL_AMD64_REL32	__real@3e000000
      bd:      	mulss	xmm1, xmm0
      c1:      	test	r8b, 0x1
      c5:      	je	0xf1 <dex_dot_vec3fpd_dependent+0xf1>
      c7:      	shl	rax, 0x5
      cb:      	addss	xmm1, dword ptr [rcx + rax]
      d0:      	mulss	xmm1, dword ptr [rcx + rax + 0x10]
      d6:      	movsd	xmm2, qword ptr [rcx + rax + 0x4]
      dc:      	movsd	xmm0, qword ptr [rcx + rax + 0x14]
      e2:      	mulps	xmm0, xmm2
      e5:      	addss	xmm1, xmm0
      e9:      	shufps	xmm0, xmm0, 0x55        # xmm0 = xmm0[1,1,1,1]
      ed:      	addss	xmm0, xmm1
      f1:      	movss	dword ptr [rdx], xmm0
      f5:      	ret
0000000000000000 <mag_dot_vec3fpd_dependent>:
       0:      	test	r8, r8
       3:      	je	0x58 <mag_dot_vec3fpd_dependent+0x58>
       5:      	add	rcx, 0x10
       9:      	movss	xmm0, dword ptr [rip]   # 0x11 <mag_dot_vec3fpd_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	movss	xmm1, dword ptr [rip]   # 0x19 <mag_dot_vec3fpd_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e000000
      19:      	xorps	xmm2, xmm2
      1c:      	nop	dword ptr [rax]
      20:      	mulss	xmm0, xmm1
      24:      	addss	xmm0, dword ptr [rcx - 0x10]
      29:      	mulss	xmm0, dword ptr [rcx - 0x4]
      2e:      	addss	xmm0, xmm2
      32:      	movsd	xmm3, qword ptr [rcx - 0xc]
      37:      	movsd	xmm4, qword ptr [rcx]
      3b:      	mulps	xmm4, xmm3
      3e:      	addss	xmm0, xmm4
      42:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      46:      	addss	xmm0, xmm4
      4a:      	add	rcx, 0x18
      4e:      	dec	r8
      51:      	jne	0x20 <mag_dot_vec3fpd_dependent+0x20>
      53:      	movss	dword ptr [rdx], xmm0
      57:      	ret
      58:      	movss	xmm0, dword ptr [rip]   # 0x60 <mag_dot_vec3fpd_dependent+0x60>
		000000000000005c:  IMAGE_REL_AMD64_REL32	__real@3e800000
      60:      	movss	dword ptr [rdx], xmm0
      64:      	ret
0000000000000000 <dex_dot_vec3dpd_independent>:
       0:      	test	r8, r8
       3:      	je	0x17f <dex_dot_vec3dpd_independent+0x17f>
       9:      	cmp	r8, 0x5
       d:      	jb	0x33 <dex_dot_vec3dpd_independent+0x33>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	mov	r9, r8
      16:      	shl	r9, 0x6
      1a:      	add	r9, rcx
      1d:      	add	r9, -0x8
      21:      	cmp	rdx, r9
      24:      	setb	r9b
      28:      	cmp	rcx, rax
      2b:      	setb	al
      2e:      	test	r9b, al
      31:      	je	0x3a <dex_dot_vec3dpd_independent+0x3a>
      33:      	xor	eax, eax
      35:      	jmp	0xbe <dex_dot_vec3dpd_independent+0xbe>
      3a:      	mov	rax, r8
      3d:      	or	rax, -0x2
      41:      	add	rax, r8
      44:      	lea	r9, [rcx + 0x70]
      48:      	xor	r10d, r10d
      4b:      	nop	dword ptr [rax + rax]
      50:      	movsd	xmm0, qword ptr [r9 - 0x70]
      56:      	movsd	xmm1, qword ptr [r9 - 0x68]
      5c:      	movsd	xmm2, qword ptr [r9 - 0x50]
      62:      	movhpd	xmm0, qword ptr [r9 - 0x30] # xmm0 = xmm0[0],mem[0]
      68:      	movhpd	xmm2, qword ptr [r9 - 0x10] # xmm2 = xmm2[0],mem[0]
      6e:      	movsd	xmm3, qword ptr [r9 - 0x60]
      74:      	mulpd	xmm2, xmm0
      78:      	movhpd	xmm1, qword ptr [r9 - 0x28] # xmm1 = xmm1[0],mem[0]
      7e:      	movsd	xmm0, qword ptr [r9 - 0x48]
      84:      	movhpd	xmm0, qword ptr [r9 - 0x8] # xmm0 = xmm0[0],mem[0]
      8a:      	mulpd	xmm0, xmm1
      8e:      	addpd	xmm0, xmm2
      92:      	movhpd	xmm3, qword ptr [r9 - 0x20] # xmm3 = xmm3[0],mem[0]
      98:      	movsd	xmm1, qword ptr [r9 - 0x40]
      9e:      	movhpd	xmm1, qword ptr [r9]    # xmm1 = xmm1[0],mem[0]
      a3:      	mulpd	xmm1, xmm3
      a7:      	addpd	xmm1, xmm0
      ab:      	movupd	xmmword ptr [rdx + 8*r10], xmm1
      b1:      	add	r10, 0x2
      b5:      	sub	r9, -0x80
      b9:      	cmp	rax, r10
      bc:      	jne	0x50 <dex_dot_vec3dpd_independent+0x50>
      be:      	mov	r10d, r8d
      c1:      	sub	r10d, eax
      c4:      	lea	r9, [rax + 0x1]
      c8:      	test	r10b, 0x1
      cc:      	je	0x108 <dex_dot_vec3dpd_independent+0x108>
      ce:      	mov	r10, rax
      d1:      	shl	r10, 0x6
      d5:      	movsd	xmm0, qword ptr [rcx + r10]
      db:      	mulsd	xmm0, qword ptr [rcx + r10 + 0x20]
      e2:      	movupd	xmm1, xmmword ptr [rcx + r10 + 0x8]
      e9:      	movupd	xmm2, xmmword ptr [rcx + r10 + 0x28]
      f0:      	mulpd	xmm2, xmm1
      f4:      	addsd	xmm0, xmm2
      f8:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
      fc:      	addsd	xmm2, xmm0
     100:      	movsd	qword ptr [rdx + 8*rax], xmm2
     105:      	mov	rax, r9
     108:      	cmp	r8, r9
     10b:      	je	0x17f <dex_dot_vec3dpd_independent+0x17f>
     10d:      	mov	r9, rax
     110:      	shl	r9, 0x6
     114:      	add	rcx, r9
     117:      	add	rcx, 0x68
     11b:      	nop	dword ptr [rax + rax]
     120:      	movsd	xmm0, qword ptr [rcx - 0x68]
     125:      	mulsd	xmm0, qword ptr [rcx - 0x48]
     12a:      	movupd	xmm1, xmmword ptr [rcx - 0x60]
     12f:      	movupd	xmm2, xmmword ptr [rcx - 0x40]
     134:      	mulpd	xmm2, xmm1
     138:      	addsd	xmm0, xmm2
     13c:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
     140:      	addsd	xmm2, xmm0
     144:      	movsd	qword ptr [rdx + 8*rax], xmm2
     149:      	movsd	xmm0, qword ptr [rcx - 0x28]
     14e:      	mulsd	xmm0, qword ptr [rcx - 0x8]
     153:      	movupd	xmm1, xmmword ptr [rcx - 0x20]
     158:      	movupd	xmm2, xmmword ptr [rcx]
     15c:      	mulpd	xmm2, xmm1
     160:      	addsd	xmm0, xmm2
     164:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
     168:      	addsd	xmm2, xmm0
     16c:      	movsd	qword ptr [rdx + 8*rax + 0x8], xmm2
     172:      	add	rax, 0x2
     176:      	sub	rcx, -0x80
     17a:      	cmp	r8, rax
     17d:      	jne	0x120 <dex_dot_vec3dpd_independent+0x120>
     17f:      	ret
0000000000000000 <mag_dot_vec3dpd_independent>:
       0:      	test	r8, r8
       3:      	je	0x88 <mag_dot_vec3dpd_independent+0x88>
       9:      	cmp	r8, 0x4
       d:      	jb	0x30 <mag_dot_vec3dpd_independent+0x30>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	lea	r9, [r8 + 2*r8]
      17:      	shl	r9, 0x4
      1b:      	add	r9, rcx
      1e:      	cmp	rdx, r9
      21:      	setb	r9b
      25:      	cmp	rcx, rax
      28:      	setb	al
      2b:      	test	r9b, al
      2e:      	je	0x89 <mag_dot_vec3dpd_independent+0x89>
      30:      	xor	eax, eax
      32:      	lea	r9, [rax + 2*rax]
      36:      	shl	r9, 0x4
      3a:      	add	rcx, r9
      3d:      	add	rcx, 0x20
      41:      	xorpd	xmm0, xmm0
      45:      	nop	word ptr cs:[rax + rax]
      50:      	movsd	xmm1, qword ptr [rcx - 0x20]
      55:      	mulsd	xmm1, qword ptr [rcx - 0x8]
      5a:      	addsd	xmm1, xmm0
      5e:      	movupd	xmm2, xmmword ptr [rcx - 0x18]
      63:      	movupd	xmm3, xmmword ptr [rcx]
      67:      	mulpd	xmm3, xmm2
      6b:      	addsd	xmm1, xmm3
      6f:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      73:      	addsd	xmm3, xmm1
      77:      	movsd	qword ptr [rdx + 8*rax], xmm3
      7c:      	inc	rax
      7f:      	add	rcx, 0x30
      83:      	cmp	r8, rax
      86:      	jne	0x50 <mag_dot_vec3dpd_independent+0x50>
      88:      	ret
      89:      	mov	rax, r8
      8c:      	and	rax, -0x2
      90:      	lea	r9, [rcx + 0x58]
      94:      	xor	r10d, r10d
      97:      	xorpd	xmm0, xmm0
      9b:      	nop	dword ptr [rax + rax]
      a0:      	movsd	xmm1, qword ptr [r9 - 0x58]
      a6:      	movsd	xmm2, qword ptr [r9 - 0x50]
      ac:      	movsd	xmm3, qword ptr [r9 - 0x48]
      b2:      	movsd	xmm4, qword ptr [r9 - 0x40]
      b8:      	movhpd	xmm1, qword ptr [r9 - 0x28] # xmm1 = xmm1[0],mem[0]
      be:      	movhpd	xmm4, qword ptr [r9 - 0x10] # xmm4 = xmm4[0],mem[0]
      c4:      	mulpd	xmm4, xmm1
      c8:      	addpd	xmm4, xmm0
      cc:      	movhpd	xmm2, qword ptr [r9 - 0x20] # xmm2 = xmm2[0],mem[0]
      d2:      	movsd	xmm1, qword ptr [r9 - 0x38]
      d8:      	movhpd	xmm1, qword ptr [r9 - 0x8] # xmm1 = xmm1[0],mem[0]
      de:      	mulpd	xmm1, xmm2
      e2:      	addpd	xmm1, xmm4
      e6:      	movhpd	xmm3, qword ptr [r9 - 0x18] # xmm3 = xmm3[0],mem[0]
      ec:      	movsd	xmm2, qword ptr [r9 - 0x30]
      f2:      	movhpd	xmm2, qword ptr [r9]    # xmm2 = xmm2[0],mem[0]
      f7:      	mulpd	xmm2, xmm3
      fb:      	addpd	xmm2, xmm1
      ff:      	movupd	xmmword ptr [rdx + 8*r10], xmm2
     105:      	add	r10, 0x2
     109:      	add	r9, 0x60
     10d:      	cmp	rax, r10
     110:      	jne	0xa0 <mag_dot_vec3dpd_independent+0xa0>
     112:      	cmp	r8, rax
     115:      	je	0x88 <mag_dot_vec3dpd_independent+0x88>
     11b:      	jmp	0x32 <mag_dot_vec3dpd_independent+0x32>
0000000000000000 <dex_dot_vec3dpd_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec3dpd_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec3dpd_dependent+0x31>
       b:      	movsd	xmm1, qword ptr [rip]   # 0x13 <dex_dot_vec3dpd_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xca <dex_dot_vec3dpd_dependent+0xca>
      1f:      	jmp	0xf5 <dex_dot_vec3dpd_dependent+0xf5>
      24:      	movsd	xmm0, qword ptr [rip]   # 0x2c <dex_dot_vec3dpd_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      2c:      	movsd	qword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x68]
      3c:      	movsd	xmm0, qword ptr [rip]   # 0x44 <dex_dot_vec3dpd_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      44:      	xor	eax, eax
      46:      	movsd	xmm1, qword ptr [rip]   # 0x4e <dex_dot_vec3dpd_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      4e:      	nop
      50:      	mulsd	xmm0, xmm1
      54:      	addsd	xmm0, qword ptr [r10 - 0x68]
      5a:      	mulsd	xmm0, qword ptr [r10 - 0x48]
      60:      	movupd	xmm2, xmmword ptr [r10 - 0x60]
      66:      	movupd	xmm3, xmmword ptr [r10 - 0x40]
      6c:      	mulpd	xmm3, xmm2
      70:      	movupd	xmm2, xmmword ptr [r10 - 0x20]
      76:      	movupd	xmm4, xmmword ptr [r10]
      7b:      	addsd	xmm0, xmm3
      7f:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      83:      	addsd	xmm3, xmm0
      87:      	mulsd	xmm3, xmm1
      8b:      	addsd	xmm3, qword ptr [r10 - 0x28]
      91:      	mulsd	xmm3, qword ptr [r10 - 0x8]
      97:      	mulpd	xmm4, xmm2
      9b:      	addsd	xmm3, xmm4
      9f:      	unpckhpd	xmm4, xmm4              # xmm4 = xmm4[1,1]
      a3:      	movapd	xmm0, xmm4
      a7:      	addsd	xmm0, xmm3
      ab:      	add	rax, 0x2
      af:      	sub	r10, -0x80
      b3:      	cmp	r9, rax
      b6:      	jne	0x50 <dex_dot_vec3dpd_dependent+0x50>
      b8:      	movsd	xmm1, qword ptr [rip]   # 0xc0 <dex_dot_vec3dpd_dependent+0xc0>
		00000000000000bc:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      c0:      	mulsd	xmm1, xmm0
      c4:      	test	r8b, 0x1
      c8:      	je	0xf5 <dex_dot_vec3dpd_dependent+0xf5>
      ca:      	shl	rax, 0x6
      ce:      	addsd	xmm1, qword ptr [rcx + rax]
      d3:      	mulsd	xmm1, qword ptr [rcx + rax + 0x20]
      d9:      	movupd	xmm2, xmmword ptr [rcx + rax + 0x8]
      df:      	movupd	xmm0, xmmword ptr [rcx + rax + 0x28]
      e5:      	mulpd	xmm0, xmm2
      e9:      	addsd	xmm1, xmm0
      ed:      	unpckhpd	xmm0, xmm0              # xmm0 = xmm0[1,1]
      f1:      	addsd	xmm0, xmm1
      f5:      	movsd	qword ptr [rdx], xmm0
      f9:      	ret
0000000000000000 <mag_dot_vec3dpd_dependent>:
       0:      	test	r8, r8
       3:      	je	0x59 <mag_dot_vec3dpd_dependent+0x59>
       5:      	add	rcx, 0x20
       9:      	movsd	xmm0, qword ptr [rip]   # 0x11 <mag_dot_vec3dpd_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      11:      	movsd	xmm1, qword ptr [rip]   # 0x19 <mag_dot_vec3dpd_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      19:      	xorpd	xmm2, xmm2
      1d:      	nop	dword ptr [rax]
      20:      	mulsd	xmm0, xmm1
      24:      	addsd	xmm0, qword ptr [rcx - 0x20]
      29:      	mulsd	xmm0, qword ptr [rcx - 0x8]
      2e:      	addsd	xmm0, xmm2
      32:      	movupd	xmm3, xmmword ptr [rcx - 0x18]
      37:      	movupd	xmm4, xmmword ptr [rcx]
      3b:      	mulpd	xmm4, xmm3
      3f:      	addsd	xmm0, xmm4
      43:      	unpckhpd	xmm4, xmm4              # xmm4 = xmm4[1,1]
      47:      	addsd	xmm0, xmm4
      4b:      	add	rcx, 0x30
      4f:      	dec	r8
      52:      	jne	0x20 <mag_dot_vec3dpd_dependent+0x20>
      54:      	movsd	qword ptr [rdx], xmm0
      58:      	ret
      59:      	movsd	xmm0, qword ptr [rip]   # 0x61 <mag_dot_vec3dpd_dependent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      61:      	movsd	qword ptr [rdx], xmm0
      65:      	ret
0000000000000000 <dex_dot_vec4f_independent>:
       0:      	test	r8, r8
       3:      	je	0xa7 <dex_dot_vec4f_independent+0xa7>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_dot_vec4f_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x75 <dex_dot_vec4f_independent+0x75>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	lea	r10, [rcx + 0x30]
      1e:      	xor	eax, eax
      20:      	movaps	xmm0, xmmword ptr [r10 - 0x30]
      25:      	mulps	xmm0, xmmword ptr [r10 - 0x20]
      2a:      	movaps	xmm1, xmm0
      2d:      	unpckhpd	xmm1, xmm0              # xmm1 = xmm1[1],xmm0[1]
      31:      	addps	xmm1, xmm0
      34:      	movaps	xmm0, xmm1
      37:      	shufps	xmm0, xmm1, 0x55        # xmm0 = xmm0[1,1],xmm1[1,1]
      3b:      	addss	xmm0, xmm1
      3f:      	movss	dword ptr [rdx + 4*rax], xmm0
      44:      	movaps	xmm0, xmmword ptr [r10 - 0x10]
      49:      	mulps	xmm0, xmmword ptr [r10]
      4d:      	movaps	xmm1, xmm0
      50:      	unpckhpd	xmm1, xmm0              # xmm1 = xmm1[1],xmm0[1]
      54:      	addps	xmm1, xmm0
      57:      	movaps	xmm0, xmm1
      5a:      	shufps	xmm0, xmm1, 0x55        # xmm0 = xmm0[1,1],xmm1[1,1]
      5e:      	addss	xmm0, xmm1
      62:      	movss	dword ptr [rdx + 4*rax + 0x4], xmm0
      68:      	add	rax, 0x2
      6c:      	add	r10, 0x40
      70:      	cmp	r9, rax
      73:      	jne	0x20 <dex_dot_vec4f_independent+0x20>
      75:      	test	r8b, 0x1
      79:      	je	0xa7 <dex_dot_vec4f_independent+0xa7>
      7b:      	mov	r8, rax
      7e:      	shl	r8, 0x5
      82:      	movaps	xmm0, xmmword ptr [rcx + r8]
      87:      	mulps	xmm0, xmmword ptr [rcx + r8 + 0x10]
      8d:      	movaps	xmm1, xmm0
      90:      	unpckhpd	xmm1, xmm0              # xmm1 = xmm1[1],xmm0[1]
      94:      	addps	xmm1, xmm0
      97:      	movaps	xmm0, xmm1
      9a:      	shufps	xmm0, xmm1, 0x55        # xmm0 = xmm0[1,1],xmm1[1,1]
      9e:      	addss	xmm0, xmm1
      a2:      	movss	dword ptr [rdx + 4*rax], xmm0
      a7:      	ret
0000000000000000 <mag_dot_vec4f_independent>:
       0:      	sub	rsp, 0x28
       4:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       9:      	movaps	xmmword ptr [rsp], xmm6
       d:      	test	r8, r8
      10:      	je	0x95 <mag_dot_vec4f_independent+0x95>
      16:      	cmp	r8, 0x4
      1a:      	jb	0x3c <mag_dot_vec4f_independent+0x3c>
      1c:      	lea	rax, [rdx + 4*r8]
      20:      	mov	r9, r8
      23:      	shl	r9, 0x5
      27:      	add	r9, rcx
      2a:      	cmp	rdx, r9
      2d:      	setb	r9b
      31:      	cmp	rcx, rax
      34:      	setb	al
      37:      	test	r9b, al
      3a:      	je	0xa3 <mag_dot_vec4f_independent+0xa3>
      3c:      	xor	eax, eax
      3e:      	mov	r9, rax
      41:      	shl	r9, 0x5
      45:      	add	rcx, r9
      48:      	add	rcx, 0x18
      4c:      	xorps	xmm0, xmm0
      4f:      	nop
      50:      	movsd	xmm1, qword ptr [rcx - 0x18]
      55:      	movsd	xmm2, qword ptr [rcx - 0x10]
      5a:      	movsd	xmm3, qword ptr [rcx - 0x8]
      5f:      	mulps	xmm3, xmm1
      62:      	movsd	xmm1, qword ptr [rcx]
      66:      	mulps	xmm1, xmm2
      69:      	movaps	xmm2, xmm3
      6c:      	addss	xmm2, xmm0
      70:      	shufps	xmm3, xmm3, 0x55        # xmm3 = xmm3[1,1,1,1]
      74:      	addss	xmm3, xmm2
      78:      	addss	xmm3, xmm1
      7c:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
      80:      	addss	xmm1, xmm3
      84:      	movss	dword ptr [rdx + 4*rax], xmm1
      89:      	inc	rax
      8c:      	add	rcx, 0x20
      90:      	cmp	r8, rax
      93:      	jne	0x50 <mag_dot_vec4f_independent+0x50>
      95:      	movaps	xmm6, xmmword ptr [rsp]
      99:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      9e:      	add	rsp, 0x28
      a2:      	ret
      a3:      	mov	rax, r8
      a6:      	and	rax, -0x4
      aa:      	lea	r9, [rcx + 0x7c]
      ae:      	xor	r10d, r10d
      b1:      	xorps	xmm0, xmm0
      b4:      	nop	word ptr cs:[rax + rax]
      c0:      	movss	xmm1, dword ptr [r9 - 0x1c]
      c6:      	movss	xmm2, dword ptr [r9 - 0x3c]
      cc:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
      cf:      	movss	xmm1, dword ptr [r9 - 0x5c]
      d5:      	movss	xmm4, dword ptr [r9 - 0x7c]
      db:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
      de:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
      e1:      	movss	xmm3, dword ptr [r9 - 0x78]
      e7:      	movss	xmm2, dword ptr [r9 - 0x74]
      ed:      	movss	xmm1, dword ptr [r9 - 0x70]
      f3:      	movss	xmm5, dword ptr [r9 - 0xc]
      f9:      	movss	xmm6, dword ptr [r9 - 0x2c]
      ff:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     102:      	movss	xmm5, dword ptr [r9 - 0x4c]
     108:      	movss	xmm7, dword ptr [r9 - 0x6c]
     10e:      	unpcklps	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0],xmm7[1],xmm5[1]
     111:      	movlhps	xmm7, xmm6              # xmm7 = xmm7[0],xmm6[0]
     114:      	mulps	xmm7, xmm4
     117:      	addps	xmm7, xmm0
     11a:      	movss	xmm4, dword ptr [r9 - 0x18]
     120:      	movss	xmm5, dword ptr [r9 - 0x38]
     126:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     129:      	movss	xmm4, dword ptr [r9 - 0x58]
     12f:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     132:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     135:      	movss	xmm4, dword ptr [r9 - 0x8]
     13b:      	movss	xmm5, dword ptr [r9 - 0x28]
     141:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     144:      	movss	xmm4, dword ptr [r9 - 0x48]
     14a:      	movss	xmm6, dword ptr [r9 - 0x68]
     150:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
     153:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     156:      	mulps	xmm6, xmm3
     159:      	addps	xmm6, xmm7
     15c:      	movss	xmm3, dword ptr [r9 - 0x14]
     162:      	movss	xmm4, dword ptr [r9 - 0x34]
     168:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     16b:      	movss	xmm3, dword ptr [r9 - 0x54]
     171:      	unpcklps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0],xmm2[1],xmm3[1]
     174:      	movlhps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0]
     177:      	movss	xmm3, dword ptr [r9 - 0x4]
     17d:      	movss	xmm4, dword ptr [r9 - 0x24]
     183:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     186:      	movss	xmm3, dword ptr [r9 - 0x44]
     18c:      	movss	xmm5, dword ptr [r9 - 0x64]
     192:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     195:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
     198:      	mulps	xmm5, xmm2
     19b:      	addps	xmm5, xmm6
     19e:      	movss	xmm2, dword ptr [r9 - 0x10]
     1a4:      	movss	xmm3, dword ptr [r9 - 0x30]
     1aa:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     1ad:      	movss	xmm2, dword ptr [r9 - 0x50]
     1b3:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
     1b6:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
     1b9:      	movss	xmm2, dword ptr [r9]
     1be:      	movss	xmm3, dword ptr [r9 - 0x20]
     1c4:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     1c7:      	movss	xmm2, dword ptr [r9 - 0x40]
     1cd:      	movss	xmm4, dword ptr [r9 - 0x60]
     1d3:      	unpcklps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0],xmm4[1],xmm2[1]
     1d6:      	movlhps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0]
     1d9:      	mulps	xmm4, xmm1
     1dc:      	addps	xmm4, xmm5
     1df:      	movups	xmmword ptr [rdx + 4*r10], xmm4
     1e4:      	add	r10, 0x4
     1e8:      	sub	r9, -0x80
     1ec:      	cmp	rax, r10
     1ef:      	jne	0xc0 <mag_dot_vec4f_independent+0xc0>
     1f5:      	cmp	r8, rax
     1f8:      	je	0x95 <mag_dot_vec4f_independent+0x95>
     1fe:      	jmp	0x3e <mag_dot_vec4f_independent+0x3e>
0000000000000000 <dex_dot_vec4f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x5b <dex_dot_vec4f_dependent+0x5b>
       5:      	add	rcx, 0x10
       9:      	movss	xmm0, dword ptr [rip]   # 0x11 <dex_dot_vec4f_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	movss	xmm1, dword ptr [rip]   # 0x19 <dex_dot_vec4f_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e000000
      19:      	nop	dword ptr [rax]
      20:      	mulss	xmm0, xmm1
      24:      	addss	xmm0, dword ptr [rcx - 0x10]
      29:      	movss	xmm2, dword ptr [rcx - 0xc]
      2e:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
      31:      	movhps	xmm0, qword ptr [rcx - 0x8] # xmm0 = xmm0[0,1],mem[0,1]
      35:      	mulps	xmm0, xmmword ptr [rcx]
      38:      	movaps	xmm2, xmm0
      3b:      	unpckhpd	xmm2, xmm0              # xmm2 = xmm2[1],xmm0[1]
      3f:      	addps	xmm2, xmm0
      42:      	movaps	xmm0, xmm2
      45:      	shufps	xmm0, xmm2, 0x55        # xmm0 = xmm0[1,1],xmm2[1,1]
      49:      	addss	xmm0, xmm2
      4d:      	add	rcx, 0x20
      51:      	dec	r8
      54:      	jne	0x20 <dex_dot_vec4f_dependent+0x20>
      56:      	movss	dword ptr [rdx], xmm0
      5a:      	ret
      5b:      	movss	xmm0, dword ptr [rip]   # 0x63 <dex_dot_vec4f_dependent+0x63>
		000000000000005f:  IMAGE_REL_AMD64_REL32	__real@3e800000
      63:      	movss	dword ptr [rdx], xmm0
      67:      	ret
0000000000000000 <mag_dot_vec4f_dependent>:
       0:      	movss	xmm0, dword ptr [rip]   # 0x8 <mag_dot_vec4f_dependent+0x8>
		0000000000000004:  IMAGE_REL_AMD64_REL32	__real@3e800000
       8:      	test	r8, r8
       b:      	je	0x69 <mag_dot_vec4f_dependent+0x69>
       d:      	movss	xmm1, dword ptr [rip]   # 0x15 <mag_dot_vec4f_dependent+0x15>
		0000000000000011:  IMAGE_REL_AMD64_REL32	__real@3e000000
      15:      	xorps	xmm2, xmm2
      18:      	nop	dword ptr [rax + rax]
      20:      	mulss	xmm0, xmm1
      24:      	addss	xmm0, dword ptr [rcx]
      28:      	movsd	xmm3, qword ptr [rcx + 0x10]
      2d:      	movss	xmm4, dword ptr [rcx + 0x4]
      32:      	unpcklps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0],xmm0[1],xmm4[1]
      35:      	mulps	xmm0, xmm3
      38:      	movaps	xmm3, xmm0
      3b:      	addss	xmm3, xmm2
      3f:      	shufps	xmm0, xmm0, 0x55        # xmm0 = xmm0[1,1,1,1]
      43:      	addss	xmm0, xmm3
      47:      	movsd	xmm3, qword ptr [rcx + 0x8]
      4c:      	movsd	xmm4, qword ptr [rcx + 0x18]
      51:      	mulps	xmm4, xmm3
      54:      	addss	xmm0, xmm4
      58:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      5c:      	addss	xmm0, xmm4
      60:      	add	rcx, 0x20
      64:      	dec	r8
      67:      	jne	0x20 <mag_dot_vec4f_dependent+0x20>
      69:      	movss	dword ptr [rdx], xmm0
      6d:      	ret
0000000000000000 <dex_dot_vec4d_independent>:
       0:      	test	r8, r8
       3:      	je	0xc4 <dex_dot_vec4d_independent+0xc4>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_dot_vec4d_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x87 <dex_dot_vec4d_independent+0x87>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	lea	r10, [rcx + 0x70]
      1e:      	xor	eax, eax
      20:      	movapd	xmm0, xmmword ptr [r10 - 0x50]
      26:      	movapd	xmm1, xmmword ptr [r10 - 0x40]
      2c:      	mulpd	xmm1, xmmword ptr [r10 - 0x60]
      32:      	mulpd	xmm0, xmmword ptr [r10 - 0x70]
      38:      	addpd	xmm0, xmm1
      3c:      	movapd	xmm1, xmm0
      40:      	unpckhpd	xmm1, xmm0              # xmm1 = xmm1[1],xmm0[1]
      44:      	addsd	xmm1, xmm0
      48:      	movsd	qword ptr [rdx + 8*rax], xmm1
      4d:      	movapd	xmm0, xmmword ptr [r10 - 0x10]
      53:      	movapd	xmm1, xmmword ptr [r10]
      58:      	mulpd	xmm1, xmmword ptr [r10 - 0x20]
      5e:      	mulpd	xmm0, xmmword ptr [r10 - 0x30]
      64:      	addpd	xmm0, xmm1
      68:      	movapd	xmm1, xmm0
      6c:      	unpckhpd	xmm1, xmm0              # xmm1 = xmm1[1],xmm0[1]
      70:      	addsd	xmm1, xmm0
      74:      	movsd	qword ptr [rdx + 8*rax + 0x8], xmm1
      7a:      	add	rax, 0x2
      7e:      	sub	r10, -0x80
      82:      	cmp	r9, rax
      85:      	jne	0x20 <dex_dot_vec4d_independent+0x20>
      87:      	test	r8b, 0x1
      8b:      	je	0xc4 <dex_dot_vec4d_independent+0xc4>
      8d:      	mov	r8, rax
      90:      	shl	r8, 0x6
      94:      	movapd	xmm0, xmmword ptr [rcx + r8 + 0x30]
      9b:      	mulpd	xmm0, xmmword ptr [rcx + r8 + 0x10]
      a2:      	movapd	xmm1, xmmword ptr [rcx + r8 + 0x20]
      a9:      	mulpd	xmm1, xmmword ptr [rcx + r8]
      af:      	addpd	xmm1, xmm0
      b3:      	movapd	xmm0, xmm1
      b7:      	unpckhpd	xmm0, xmm1              # xmm0 = xmm0[1],xmm1[1]
      bb:      	addsd	xmm0, xmm1
      bf:      	movsd	qword ptr [rdx + 8*rax], xmm0
      c4:      	ret
0000000000000000 <mag_dot_vec4d_independent>:
       0:      	test	r8, r8
       3:      	je	0x98 <mag_dot_vec4d_independent+0x98>
       9:      	cmp	r8, 0x1
       d:      	je	0x2f <mag_dot_vec4d_independent+0x2f>
       f:      	lea	rax, [rdx + 8*r8]
      13:      	mov	r9, r8
      16:      	shl	r9, 0x6
      1a:      	add	r9, rcx
      1d:      	cmp	rdx, r9
      20:      	setb	r9b
      24:      	cmp	rcx, rax
      27:      	setb	al
      2a:      	test	r9b, al
      2d:      	je	0x99 <mag_dot_vec4d_independent+0x99>
      2f:      	xor	eax, eax
      31:      	mov	r9, rax
      34:      	shl	r9, 0x6
      38:      	add	rcx, r9
      3b:      	add	rcx, 0x30
      3f:      	xorpd	xmm0, xmm0
      43:      	nop	word ptr cs:[rax + rax]
      50:      	movupd	xmm1, xmmword ptr [rcx - 0x30]
      55:      	movupd	xmm2, xmmword ptr [rcx - 0x20]
      5a:      	movupd	xmm3, xmmword ptr [rcx - 0x10]
      5f:      	mulpd	xmm3, xmm1
      63:      	movupd	xmm1, xmmword ptr [rcx]
      67:      	mulpd	xmm1, xmm2
      6b:      	movapd	xmm2, xmm3
      6f:      	addsd	xmm2, xmm0
      73:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      77:      	addsd	xmm3, xmm2
      7b:      	addsd	xmm3, xmm1
      7f:      	unpckhpd	xmm1, xmm1              # xmm1 = xmm1[1,1]
      83:      	addsd	xmm1, xmm3
      87:      	movsd	qword ptr [rdx + 8*rax], xmm1
      8c:      	inc	rax
      8f:      	add	rcx, 0x40
      93:      	cmp	r8, rax
      96:      	jne	0x50 <mag_dot_vec4d_independent+0x50>
      98:      	ret
      99:      	mov	rax, r8
      9c:      	and	rax, -0x2
      a0:      	lea	r9, [rcx + 0x78]
      a4:      	xor	r10d, r10d
      a7:      	xorpd	xmm0, xmm0
      ab:      	nop	dword ptr [rax + rax]
      b0:      	movsd	xmm1, qword ptr [r9 - 0x78]
      b6:      	movsd	xmm2, qword ptr [r9 - 0x70]
      bc:      	movhpd	xmm1, qword ptr [r9 - 0x38] # xmm1 = xmm1[0],mem[0]
      c2:      	movsd	xmm3, qword ptr [r9 - 0x68]
      c8:      	movsd	xmm4, qword ptr [r9 - 0x58]
      ce:      	movhpd	xmm4, qword ptr [r9 - 0x18] # xmm4 = xmm4[0],mem[0]
      d4:      	movsd	xmm5, qword ptr [r9 - 0x60]
      da:      	mulpd	xmm4, xmm1
      de:      	movhpd	xmm2, qword ptr [r9 - 0x30] # xmm2 = xmm2[0],mem[0]
      e4:      	addpd	xmm4, xmm0
      e8:      	movsd	xmm1, qword ptr [r9 - 0x50]
      ee:      	movhpd	xmm1, qword ptr [r9 - 0x10] # xmm1 = xmm1[0],mem[0]
      f4:      	mulpd	xmm1, xmm2
      f8:      	addpd	xmm1, xmm4
      fc:      	movhpd	xmm3, qword ptr [r9 - 0x28] # xmm3 = xmm3[0],mem[0]
     102:      	movsd	xmm2, qword ptr [r9 - 0x48]
     108:      	movhpd	xmm2, qword ptr [r9 - 0x8] # xmm2 = xmm2[0],mem[0]
     10e:      	mulpd	xmm2, xmm3
     112:      	addpd	xmm2, xmm1
     116:      	movhpd	xmm5, qword ptr [r9 - 0x20] # xmm5 = xmm5[0],mem[0]
     11c:      	movsd	xmm1, qword ptr [r9 - 0x40]
     122:      	movhpd	xmm1, qword ptr [r9]    # xmm1 = xmm1[0],mem[0]
     127:      	mulpd	xmm1, xmm5
     12b:      	addpd	xmm1, xmm2
     12f:      	movupd	xmmword ptr [rdx + 8*r10], xmm1
     135:      	add	r10, 0x2
     139:      	sub	r9, -0x80
     13d:      	cmp	rax, r10
     140:      	jne	0xb0 <mag_dot_vec4d_independent+0xb0>
     146:      	cmp	r8, rax
     149:      	je	0x98 <mag_dot_vec4d_independent+0x98>
     14f:      	jmp	0x31 <mag_dot_vec4d_independent+0x31>
0000000000000000 <dex_dot_vec4d_dependent>:
       0:      	movsd	xmm0, qword ptr [rip]   # 0x8 <dex_dot_vec4d_dependent+0x8>
		0000000000000004:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
       8:      	test	r8, r8
       b:      	je	0x55 <dex_dot_vec4d_dependent+0x55>
       d:      	movsd	xmm1, qword ptr [rip]   # 0x15 <dex_dot_vec4d_dependent+0x15>
		0000000000000011:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      15:      	nop	word ptr cs:[rax + rax]
      20:      	movapd	xmm2, xmmword ptr [rcx + 0x10]
      25:      	mulsd	xmm0, xmm1
      29:      	addsd	xmm0, qword ptr [rcx]
      2d:      	movhpd	xmm0, qword ptr [rcx + 0x8] # xmm0 = xmm0[0],mem[0]
      32:      	mulpd	xmm2, xmmword ptr [rcx + 0x30]
      37:      	mulpd	xmm0, xmmword ptr [rcx + 0x20]
      3c:      	addpd	xmm0, xmm2
      40:      	movapd	xmm2, xmm0
      44:      	unpckhpd	xmm2, xmm0              # xmm2 = xmm2[1],xmm0[1]
      48:      	addsd	xmm0, xmm2
      4c:      	add	rcx, 0x40
      50:      	dec	r8
      53:      	jne	0x20 <dex_dot_vec4d_dependent+0x20>
      55:      	movsd	qword ptr [rdx], xmm0
      59:      	ret
0000000000000000 <mag_dot_vec4d_dependent>:
       0:      	movsd	xmm0, qword ptr [rip]   # 0x8 <mag_dot_vec4d_dependent+0x8>
		0000000000000004:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
       8:      	test	r8, r8
       b:      	je	0x69 <mag_dot_vec4d_dependent+0x69>
       d:      	movsd	xmm1, qword ptr [rip]   # 0x15 <mag_dot_vec4d_dependent+0x15>
		0000000000000011:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      15:      	xorpd	xmm2, xmm2
      19:      	nop	dword ptr [rax]
      20:      	mulsd	xmm0, xmm1
      24:      	addsd	xmm0, qword ptr [rcx]
      28:      	movhpd	xmm0, qword ptr [rcx + 0x8] # xmm0 = xmm0[0],mem[0]
      2d:      	movupd	xmm3, xmmword ptr [rcx + 0x10]
      32:      	movupd	xmm4, xmmword ptr [rcx + 0x20]
      37:      	mulpd	xmm4, xmm0
      3b:      	movupd	xmm0, xmmword ptr [rcx + 0x30]
      40:      	mulpd	xmm0, xmm3
      44:      	movapd	xmm3, xmm4
      48:      	addsd	xmm3, xmm2
      4c:      	unpckhpd	xmm4, xmm4              # xmm4 = xmm4[1,1]
      50:      	addsd	xmm4, xmm3
      54:      	addsd	xmm4, xmm0
      58:      	unpckhpd	xmm0, xmm0              # xmm0 = xmm0[1,1]
      5c:      	addsd	xmm0, xmm4
      60:      	add	rcx, 0x40
      64:      	dec	r8
      67:      	jne	0x20 <mag_dot_vec4d_dependent+0x20>
      69:      	movsd	qword ptr [rdx], xmm0
      6d:      	ret
0000000000000000 <dex_point_matrix4f_independent>:
       0:      	test	r8, r8
       3:      	je	0x58 <dex_point_matrix4f_independent+0x58>
       5:      	add	rcx, 0x48
       9:      	add	rdx, 0x8
       d:      	nop	dword ptr [rax]
      10:      	movss	xmm0, dword ptr [rcx - 0x8]
      15:      	movss	xmm1, dword ptr [rcx - 0x4]
      1a:      	movss	xmm2, dword ptr [rcx]
      1e:      	shufps	xmm2, xmm2, 0x0         # xmm2 = xmm2[0,0,0,0]
      22:      	mulps	xmm2, xmmword ptr [rcx - 0x28]
      26:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      2a:      	mulps	xmm1, xmmword ptr [rcx - 0x38]
      2e:      	shufps	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
      32:      	mulps	xmm0, xmmword ptr [rcx - 0x48]
      36:      	addps	xmm0, xmm1
      39:      	addps	xmm0, xmm2
      3c:      	addps	xmm0, xmmword ptr [rcx - 0x18]
      40:      	movlps	qword ptr [rdx - 0x8], xmm0
      44:      	movhlps	xmm0, xmm0              # xmm0 = xmm0[1,1]
      47:      	movss	dword ptr [rdx], xmm0
      4b:      	add	rcx, 0x50
      4f:      	add	rdx, 0x10
      53:      	dec	r8
      56:      	jne	0x10 <dex_point_matrix4f_independent+0x10>
      58:      	ret
0000000000000000 <mag_point_matrix4f_independent>:
       0:      	sub	rsp, 0x108
       7:      	movaps	xmmword ptr [rsp + 0xf0], xmm15
      10:      	movaps	xmmword ptr [rsp + 0xe0], xmm14
      19:      	movaps	xmmword ptr [rsp + 0xd0], xmm13
      22:      	movaps	xmmword ptr [rsp + 0xc0], xmm12
      2b:      	movaps	xmmword ptr [rsp + 0xb0], xmm11
      34:      	movaps	xmmword ptr [rsp + 0xa0], xmm10
      3d:      	movaps	xmmword ptr [rsp + 0x90], xmm9
      46:      	movaps	xmmword ptr [rsp + 0x80], xmm8
      4f:      	movaps	xmmword ptr [rsp + 0x70], xmm7
      54:      	movaps	xmmword ptr [rsp + 0x60], xmm6
      59:      	test	r8, r8
      5c:      	je	0x1a1 <mag_point_matrix4f_independent+0x1a1>
      62:      	cmp	r8, 0x4
      66:      	jb	0x89 <mag_point_matrix4f_independent+0x89>
      68:      	imul	rax, r8, 0x4c
      6c:      	add	rax, rcx
      6f:      	cmp	rdx, rax
      72:      	jae	0x1fb <mag_point_matrix4f_independent+0x1fb>
      78:      	lea	rax, [r8 + 2*r8]
      7c:      	lea	rax, [rdx + 4*rax]
      80:      	cmp	rcx, rax
      83:      	jae	0x1fb <mag_point_matrix4f_independent+0x1fb>
      89:      	xor	eax, eax
      8b:      	imul	r9, rax, 0x4c
      8f:      	add	rcx, r9
      92:      	add	rcx, 0x48
      96:      	lea	r9, [rax + 2*rax]
      9a:      	lea	rdx, [rdx + 4*r9]
      9e:      	add	rdx, 0x8
      a2:      	sub	r8, rax
      a5:      	xorps	xmm0, xmm0
      a8:      	xorps	xmm1, xmm1
      ab:      	nop	dword ptr [rax + rax]
      b0:      	movss	xmm7, dword ptr [rcx]
      b4:      	movss	xmm6, dword ptr [rcx - 0x20]
      b9:      	mulss	xmm6, xmm7
      bd:      	movss	xmm4, dword ptr [rcx - 0x1c]
      c2:      	mulss	xmm4, xmm7
      c6:      	movss	xmm2, dword ptr [rcx - 0x4]
      cb:      	movsd	xmm5, qword ptr [rcx - 0x8]
      d0:      	movsd	xmm8, qword ptr [rcx - 0x48]
      d6:      	movsd	xmm9, qword ptr [rcx - 0x38]
      dc:      	movsd	xmm3, qword ptr [rcx - 0x28]
      e1:      	movsd	xmm10, qword ptr [rcx - 0x18]
      e7:      	movaps	xmm11, xmm8
      eb:      	unpcklps	xmm11, xmm5             # xmm11 = xmm11[0],xmm5[0],xmm11[1],xmm5[1]
      ef:      	shufps	xmm8, xmm5, 0x1         # xmm8 = xmm8[1,0],xmm5[0,0]
      f4:      	shufps	xmm8, xmm5, 0xe2        # xmm8 = xmm8[2,0],xmm5[2,3]
      f9:      	mulps	xmm8, xmm11
      fd:      	addps	xmm8, xmm0
     101:      	movaps	xmm11, xmm5
     105:      	shufps	xmm11, xmm9, 0x1        # xmm11 = xmm11[1,0],xmm9[0,0]
     10a:      	shufps	xmm11, xmm9, 0xe2       # xmm11 = xmm11[2,0],xmm9[2,3]
     10f:      	shufps	xmm9, xmm5, 0x11        # xmm9 = xmm9[1,0],xmm5[1,0]
     114:      	shufps	xmm9, xmm5, 0xe2        # xmm9 = xmm9[2,0],xmm5[2,3]
     119:      	mulps	xmm9, xmm11
     11d:      	addps	xmm9, xmm8
     121:      	movaps	xmm8, xmm3
     125:      	unpcklps	xmm8, xmm7              # xmm8 = xmm8[0],xmm7[0],xmm8[1],xmm7[1]
     129:      	movss	xmm3, xmm7              # xmm3 = xmm7[0],xmm3[1,2,3]
     12d:      	mulps	xmm3, xmm8
     131:      	addps	xmm3, xmm9
     135:      	addps	xmm3, xmm10
     139:      	movss	xmm7, dword ptr [rcx - 0x40]
     13e:      	mulss	xmm7, xmm5
     142:      	addss	xmm7, xmm1
     146:      	movss	xmm8, dword ptr [rcx - 0x30]
     14c:      	mulss	xmm8, xmm2
     151:      	addss	xmm8, xmm7
     156:      	addss	xmm8, xmm6
     15b:      	addss	xmm8, dword ptr [rcx - 0x10]
     161:      	mulss	xmm5, dword ptr [rcx - 0x3c]
     166:      	addss	xmm5, xmm1
     16a:      	mulss	xmm2, dword ptr [rcx - 0x2c]
     16f:      	addss	xmm2, xmm5
     173:      	addss	xmm2, xmm4
     177:      	addss	xmm2, dword ptr [rcx - 0xc]
     17c:      	divss	xmm8, xmm2
     181:      	unpcklps	xmm2, xmm2              # xmm2 = xmm2[0,0,1,1]
     184:      	divps	xmm3, xmm2
     187:      	movlps	qword ptr [rdx - 0x8], xmm3
     18b:      	movss	dword ptr [rdx], xmm8
     190:      	add	rcx, 0x4c
     194:      	add	rdx, 0xc
     198:      	dec	r8
     19b:      	jne	0xb0 <mag_point_matrix4f_independent+0xb0>
     1a1:      	movaps	xmm6, xmmword ptr [rsp + 0x60]
     1a6:      	movaps	xmm7, xmmword ptr [rsp + 0x70]
     1ab:      	movaps	xmm8, xmmword ptr [rsp + 0x80]
     1b4:      	movaps	xmm9, xmmword ptr [rsp + 0x90]
     1bd:      	movaps	xmm10, xmmword ptr [rsp + 0xa0]
     1c6:      	movaps	xmm11, xmmword ptr [rsp + 0xb0]
     1cf:      	movaps	xmm12, xmmword ptr [rsp + 0xc0]
     1d8:      	movaps	xmm13, xmmword ptr [rsp + 0xd0]
     1e1:      	movaps	xmm14, xmmword ptr [rsp + 0xe0]
     1ea:      	movaps	xmm15, xmmword ptr [rsp + 0xf0]
     1f3:      	add	rsp, 0x108
     1fa:      	ret
     1fb:      	mov	rax, r8
     1fe:      	and	rax, -0x4
     202:      	lea	r9, [rcx + 0x12c]
     209:      	mov	r10, rax
     20c:      	mov	r11, rdx
     20f:      	nop
     210:      	movss	xmm0, dword ptr [r9]
     215:      	movss	xmm15, dword ptr [r9 - 0x4c]
     21b:      	unpcklps	xmm15, xmm0             # xmm15 = xmm15[0],xmm0[0],xmm15[1],xmm0[1]
     21f:      	movss	xmm0, dword ptr [r9 - 0x98]
     228:      	movss	xmm2, dword ptr [r9 - 0xe4]
     231:      	movss	xmm1, dword ptr [r9 - 0x4]
     237:      	unpcklps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0],xmm2[1],xmm0[1]
     23a:      	movaps	xmm3, xmm2
     23d:      	movss	xmm10, dword ptr [r9 - 0x50]
     243:      	movss	xmm0, dword ptr [r9 - 0x9c]
     24c:      	movss	xmm2, dword ptr [r9 - 0xe8]
     255:      	unpcklps	xmm10, xmm1             # xmm10 = xmm10[0],xmm1[0],xmm10[1],xmm1[1]
     259:      	unpcklps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0],xmm2[1],xmm0[1]
     25c:      	movaps	xmmword ptr [rsp + 0x10], xmm2
     261:      	movss	xmm0, dword ptr [r9 - 0x8]
     267:      	movss	xmm9, dword ptr [r9 - 0x54]
     26d:      	unpcklps	xmm9, xmm0              # xmm9 = xmm9[0],xmm0[0],xmm9[1],xmm0[1]
     271:      	movss	xmm0, dword ptr [r9 - 0xa0]
     27a:      	movss	xmm2, dword ptr [r9 - 0xec]
     283:      	movss	xmm1, dword ptr [r9 - 0x40]
     289:      	unpcklps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0],xmm2[1],xmm0[1]
     28c:      	movaps	xmm4, xmm2
     28f:      	movss	xmm2, dword ptr [r9 - 0x8c]
     298:      	movss	xmm0, dword ptr [r9 - 0xd8]
     2a1:      	movss	xmm7, dword ptr [r9 - 0x124]
     2aa:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     2ad:      	movaps	xmmword ptr [rsp], xmm2
     2b1:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     2b4:      	movss	xmm0, dword ptr [r9 - 0x30]
     2ba:      	movss	xmm1, dword ptr [r9 - 0x7c]
     2c0:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     2c3:      	movss	xmm0, dword ptr [r9 - 0xc8]
     2cc:      	movss	xmm14, dword ptr [r9 - 0x114]
     2d5:      	movss	xmm2, dword ptr [r9 - 0x20]
     2db:      	unpcklps	xmm14, xmm0             # xmm14 = xmm14[0],xmm0[0],xmm14[1],xmm0[1]
     2df:      	movss	xmm5, dword ptr [r9 - 0x6c]
     2e5:      	movss	xmm0, dword ptr [r9 - 0xb8]
     2ee:      	movss	xmm6, dword ptr [r9 - 0x104]
     2f7:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     2fa:      	movaps	xmmword ptr [rsp + 0x30], xmm5
     2ff:      	unpcklps	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
     302:      	movss	xmm0, dword ptr [r9 - 0x10]
     308:      	movss	xmm2, dword ptr [r9 - 0x5c]
     30e:      	unpcklps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0],xmm2[1],xmm0[1]
     311:      	movaps	xmmword ptr [rsp + 0x20], xmm2
     316:      	movss	xmm0, dword ptr [r9 - 0xa8]
     31f:      	movss	xmm5, dword ptr [r9 - 0xf4]
     328:      	movss	xmm2, dword ptr [r9 - 0x3c]
     32e:      	unpcklps	xmm5, xmm0              # xmm5 = xmm5[0],xmm0[0],xmm5[1],xmm0[1]
     331:      	movss	xmm13, dword ptr [r9 - 0x88]
     33a:      	unpcklps	xmm13, xmm2             # xmm13 = xmm13[0],xmm2[0],xmm13[1],xmm2[1]
     33e:      	movss	xmm11, dword ptr [r9 - 0x120]
     347:      	movss	xmm0, dword ptr [r9 - 0xd4]
     350:      	unpcklps	xmm11, xmm0             # xmm11 = xmm11[0],xmm0[0],xmm11[1],xmm0[1]
     354:      	movss	xmm0, dword ptr [r9 - 0x2c]
     35a:      	movss	xmm12, dword ptr [r9 - 0x78]
     360:      	unpcklps	xmm12, xmm0             # xmm12 = xmm12[0],xmm0[0],xmm12[1],xmm0[1]
     364:      	movss	xmm0, dword ptr [r9 - 0xc4]
     36d:      	movss	xmm8, dword ptr [r9 - 0x110]
     376:      	unpcklps	xmm8, xmm0              # xmm8 = xmm8[0],xmm0[0],xmm8[1],xmm0[1]
     37a:      	movlhps	xmm3, xmm15             # xmm3 = xmm3[0],xmm15[0]
     37e:      	movaps	xmmword ptr [rsp + 0x50], xmm3
     383:      	movss	xmm2, dword ptr [r9 - 0x1c]
     389:      	movss	xmm3, dword ptr [r9 - 0x68]
     38f:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     392:      	movaps	xmm0, xmmword ptr [rsp + 0x10]
     397:      	movlhps	xmm0, xmm10             # xmm0 = xmm0[0],xmm10[0]
     39b:      	movaps	xmmword ptr [rsp + 0x10], xmm0
     3a0:      	movss	xmm2, dword ptr [r9 - 0xb4]
     3a9:      	movss	xmm10, dword ptr [r9 - 0x100]
     3b2:      	unpcklps	xmm10, xmm2             # xmm10 = xmm10[0],xmm2[0],xmm10[1],xmm2[1]
     3b6:      	movlhps	xmm4, xmm9              # xmm4 = xmm4[0],xmm9[0]
     3ba:      	movaps	xmmword ptr [rsp + 0x40], xmm4
     3bf:      	movss	xmm9, dword ptr [r9 - 0xc]
     3c5:      	movss	xmm2, dword ptr [r9 - 0x58]
     3cb:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
     3cf:      	unpcklpd	xmm7, xmmword ptr [rsp] # xmm7 = xmm7[0],mem[0]
     3d4:      	movss	xmm0, dword ptr [r9 - 0xa4]
     3dd:      	movss	xmm9, dword ptr [r9 - 0xf0]
     3e6:      	unpcklps	xmm9, xmm0              # xmm9 = xmm9[0],xmm0[0],xmm9[1],xmm0[1]
     3ea:      	movlhps	xmm14, xmm1             # xmm14 = xmm14[0],xmm1[0]
     3ee:      	movss	xmm0, dword ptr [r9 - 0x14]
     3f4:      	movss	xmm1, dword ptr [r9 - 0x60]
     3fa:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     3fd:      	unpcklpd	xmm6, xmmword ptr [rsp + 0x30] # xmm6 = xmm6[0],mem[0]
     403:      	movss	xmm0, dword ptr [r9 - 0xac]
     40c:      	movss	xmm15, dword ptr [r9 - 0xf8]
     415:      	unpcklps	xmm15, xmm0             # xmm15 = xmm15[0],xmm0[0],xmm15[1],xmm0[1]
     419:      	unpcklpd	xmm5, xmmword ptr [rsp + 0x20] # xmm5 = xmm5[0],mem[0]
     41f:      	movss	xmm0, dword ptr [r9 - 0x18]
     425:      	movss	xmm4, dword ptr [r9 - 0x64]
     42b:      	unpcklps	xmm4, xmm0              # xmm4 = xmm4[0],xmm0[0],xmm4[1],xmm0[1]
     42e:      	movlhps	xmm11, xmm13            # xmm11 = xmm11[0],xmm13[0]
     432:      	movss	xmm0, dword ptr [r9 - 0xb0]
     43b:      	movss	xmm13, dword ptr [r9 - 0xfc]
     444:      	unpcklps	xmm13, xmm0             # xmm13 = xmm13[0],xmm0[0],xmm13[1],xmm0[1]
     448:      	movlhps	xmm8, xmm12             # xmm8 = xmm8[0],xmm12[0]
     44c:      	movss	xmm0, dword ptr [r9 - 0x44]
     452:      	movss	xmm12, dword ptr [r9 - 0x90]
     45b:      	unpcklps	xmm12, xmm0             # xmm12 = xmm12[0],xmm0[0],xmm12[1],xmm0[1]
     45f:      	movlhps	xmm10, xmm3             # xmm10 = xmm10[0],xmm3[0]
     463:      	movss	xmm0, dword ptr [r9 - 0x128]
     46c:      	movss	xmm3, dword ptr [r9 - 0xdc]
     475:      	unpcklps	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0],xmm0[1],xmm3[1]
     478:      	movlhps	xmm9, xmm2              # xmm9 = xmm9[0],xmm2[0]
     47c:      	movss	xmm2, dword ptr [r9 - 0x48]
     482:      	movss	xmm3, dword ptr [r9 - 0x94]
     48b:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     48e:      	movlhps	xmm15, xmm1             # xmm15 = xmm15[0],xmm1[0]
     492:      	movaps	xmmword ptr [rsp], xmm15
     497:      	movss	xmm2, dword ptr [r9 - 0x12c]
     4a0:      	movss	xmm1, dword ptr [r9 - 0xe0]
     4a9:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     4ac:      	movlhps	xmm13, xmm4             # xmm13 = xmm13[0],xmm4[0]
     4b0:      	movss	xmm1, dword ptr [r9 - 0x38]
     4b6:      	movss	xmm15, dword ptr [r9 - 0x84]
     4bf:      	unpcklps	xmm15, xmm1             # xmm15 = xmm15[0],xmm1[0],xmm15[1],xmm1[1]
     4c3:      	movlhps	xmm0, xmm12             # xmm0 = xmm0[0],xmm12[0]
     4c7:      	movss	xmm4, dword ptr [r9 - 0xd0]
     4d0:      	movss	xmm1, dword ptr [r9 - 0x11c]
     4d9:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     4dc:      	movlhps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0]
     4df:      	movss	xmm3, dword ptr [r9 - 0x34]
     4e5:      	movss	xmm4, dword ptr [r9 - 0x80]
     4eb:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     4ee:      	movlhps	xmm1, xmm15             # xmm1 = xmm1[0],xmm15[0]
     4f2:      	movss	xmm3, dword ptr [r9 - 0xcc]
     4fb:      	movss	xmm15, dword ptr [r9 - 0x118]
     504:      	unpcklps	xmm15, xmm3             # xmm15 = xmm15[0],xmm3[0],xmm15[1],xmm3[1]
     508:      	movlhps	xmm15, xmm4             # xmm15 = xmm15[0],xmm4[0]
     50c:      	movaps	xmm3, xmmword ptr [rsp + 0x40]
     511:      	mulps	xmm7, xmm3
     514:      	mulps	xmm11, xmm3
     518:      	mulps	xmm2, xmm3
     51b:      	mulps	xmm0, xmm3
     51e:      	xorps	xmm3, xmm3
     521:      	addps	xmm7, xmm3
     524:      	movaps	xmm4, xmmword ptr [rsp + 0x10]
     529:      	mulps	xmm14, xmm4
     52d:      	addps	xmm11, xmm3
     531:      	addps	xmm14, xmm7
     535:      	mulps	xmm8, xmm4
     539:      	addps	xmm0, xmm3
     53c:      	addps	xmm2, xmm3
     53f:      	addps	xmm8, xmm11
     543:      	mulps	xmm15, xmm4
     547:      	mulps	xmm1, xmm4
     54a:      	movss	xmm3, dword ptr [r9 - 0x24]
     550:      	addps	xmm15, xmm0
     554:      	movss	xmm4, dword ptr [r9 - 0x70]
     55a:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     55d:      	movss	xmm3, dword ptr [r9 - 0xbc]
     566:      	addps	xmm1, xmm2
     569:      	movss	xmm0, dword ptr [r9 - 0x108]
     572:      	unpcklps	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0],xmm0[1],xmm3[1]
     575:      	movaps	xmm7, xmmword ptr [rsp + 0x50]
     57a:      	mulps	xmm6, xmm7
     57d:      	addps	xmm6, xmm14
     581:      	mulps	xmm10, xmm7
     585:      	movlhps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0]
     588:      	movss	xmm2, dword ptr [r9 - 0x28]
     58e:      	addps	xmm10, xmm8
     592:      	movss	xmm3, dword ptr [r9 - 0x74]
     598:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     59b:      	movss	xmm4, dword ptr [r9 - 0xc0]
     5a4:      	addps	xmm5, xmm6
     5a7:      	movss	xmm2, dword ptr [r9 - 0x10c]
     5b0:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     5b3:      	movlhps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0]
     5b6:      	addps	xmm9, xmm10
     5ba:      	mulps	xmm2, xmm7
     5bd:      	addps	xmm2, xmm1
     5c0:      	addps	xmm2, xmm13
     5c4:      	divps	xmm5, xmm9
     5c8:      	mulps	xmm0, xmm7
     5cb:      	addps	xmm0, xmm15
     5cf:      	addps	xmm0, xmmword ptr [rsp]
     5d3:      	divps	xmm0, xmm9
     5d7:      	divps	xmm2, xmm9
     5db:      	movaps	xmm1, xmm5
     5de:      	movaps	xmm3, xmm0
     5e1:      	shufps	xmm1, xmm2, 0xd4        # xmm1 = xmm1[0,1],xmm2[1,3]
     5e5:      	movlhps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0]
     5e8:      	movaps	xmm4, xmm2
     5eb:      	unpckhpd	xmm4, xmm0              # xmm4 = xmm4[1],xmm0[1]
     5ef:      	shufps	xmm3, xmm1, 0x82        # xmm3 = xmm3[2,0],xmm1[0,2]
     5f3:      	shufps	xmm2, xmm0, 0xff        # xmm2 = xmm2[3,3],xmm0[3,3]
     5f7:      	shufps	xmm2, xmm5, 0xe9        # xmm2 = xmm2[1,2],xmm5[2,3]
     5fb:      	shufps	xmm5, xmm0, 0x55        # xmm5 = xmm5[1,1],xmm0[1,1]
     5ff:      	shufps	xmm5, xmm4, 0x82        # xmm5 = xmm5[2,0],xmm4[0,2]
     603:      	shufps	xmm2, xmm2, 0xd2        # xmm2 = xmm2[2,0,1,3]
     607:      	movups	xmmword ptr [r11], xmm3
     60b:      	movups	xmmword ptr [r11 + 0x10], xmm5
     610:      	movups	xmmword ptr [r11 + 0x20], xmm2
     615:      	add	r9, 0x130
     61c:      	add	r11, 0x30
     620:      	add	r10, -0x4
     624:      	jne	0x210 <mag_point_matrix4f_independent+0x210>
     62a:      	cmp	r8, rax
     62d:      	je	0x1a1 <mag_point_matrix4f_independent+0x1a1>
     633:      	jmp	0x8b <mag_point_matrix4f_independent+0x8b>
0000000000000000 <dex_point_matrix4f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x5d <dex_point_matrix4f_dependent+0x5d>
       5:      	add	rcx, 0x30
       9:      	movsd	xmm0, qword ptr [rip]   # 0x11 <dex_point_matrix4f_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__xmm@0000000000000000bf0000003e800000
      11:      	movss	xmm1, dword ptr [rip]   # 0x19 <dex_point_matrix4f_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3f400000
      19:      	nop	dword ptr [rax]
      20:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      24:      	mulps	xmm1, xmmword ptr [rcx - 0x10]
      28:      	movaps	xmm2, xmm0
      2b:      	shufps	xmm2, xmm0, 0x55        # xmm2 = xmm2[1,1],xmm0[1,1]
      2f:      	mulps	xmm2, xmmword ptr [rcx - 0x20]
      33:      	shufps	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
      37:      	mulps	xmm0, xmmword ptr [rcx - 0x30]
      3b:      	addps	xmm0, xmm2
      3e:      	addps	xmm0, xmm1
      41:      	addps	xmm0, xmmword ptr [rcx]
      44:      	movaps	xmm1, xmm0
      47:      	unpckhpd	xmm1, xmm0              # xmm1 = xmm1[1],xmm0[1]
      4b:      	add	rcx, 0x40
      4f:      	dec	r8
      52:      	jne	0x20 <dex_point_matrix4f_dependent+0x20>
      54:      	movlps	qword ptr [rdx], xmm0
      57:      	movss	dword ptr [rdx + 0x8], xmm1
      5c:      	ret
      5d:      	movsd	xmm0, qword ptr [rip]   # 0x65 <dex_point_matrix4f_dependent+0x65>
		0000000000000061:  IMAGE_REL_AMD64_REL32	__xmm@0000000000000000bf0000003e800000
      65:      	movss	xmm1, dword ptr [rip]   # 0x6d <dex_point_matrix4f_dependent+0x6d>
		0000000000000069:  IMAGE_REL_AMD64_REL32	__real@3f400000
      6d:      	movlps	qword ptr [rdx], xmm0
      70:      	movss	dword ptr [rdx + 0x8], xmm1
      75:      	ret
0000000000000000 <mag_point_matrix4f_dependent>:
       0:      	sub	rsp, 0x38
       4:      	movaps	xmmword ptr [rsp + 0x20], xmm8
       a:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       f:      	movaps	xmmword ptr [rsp], xmm6
      13:      	test	r8, r8
      16:      	je	0xc0 <mag_point_matrix4f_dependent+0xc0>
      1c:      	add	rcx, 0x38
      20:      	movsd	xmm2, qword ptr [rip]   # 0x28 <mag_point_matrix4f_dependent+0x28>
		0000000000000024:  IMAGE_REL_AMD64_REL32	__xmm@0000000000000000bf0000003e800000
      28:      	movss	xmm0, dword ptr [rip]   # 0x30 <mag_point_matrix4f_dependent+0x30>
		000000000000002c:  IMAGE_REL_AMD64_REL32	__real@3f400000
      30:      	xorps	xmm1, xmm1
      33:      	nop	word ptr cs:[rax + rax]
      40:      	movaps	xmm4, xmm2
      43:      	shufps	xmm4, xmm2, 0x0         # xmm4 = xmm4[0,0],xmm2[0,0]
      47:      	movsd	xmm3, qword ptr [rcx - 0x38]
      4c:      	movsd	xmm5, qword ptr [rcx - 0x30]
      51:      	movsd	xmm6, qword ptr [rcx - 0x28]
      56:      	movsd	xmm7, qword ptr [rcx - 0x20]
      5b:      	mulps	xmm3, xmm4
      5e:      	addps	xmm3, xmm1
      61:      	shufps	xmm2, xmm2, 0x55        # xmm2 = xmm2[1,1,1,1]
      65:      	mulps	xmm6, xmm2
      68:      	addps	xmm6, xmm3
      6b:      	movsd	xmm8, qword ptr [rcx - 0x18]
      71:      	shufps	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
      75:      	mulps	xmm8, xmm0
      79:      	addps	xmm8, xmm6
      7d:      	movsd	xmm3, qword ptr [rcx - 0x8]
      82:      	addps	xmm3, xmm8
      86:      	mulps	xmm5, xmm4
      89:      	addps	xmm5, xmm1
      8c:      	mulps	xmm2, xmm7
      8f:      	addps	xmm2, xmm5
      92:      	movsd	xmm4, qword ptr [rcx - 0x10]
      97:      	mulps	xmm4, xmm0
      9a:      	addps	xmm4, xmm2
      9d:      	movsd	xmm0, qword ptr [rcx]
      a1:      	addps	xmm0, xmm4
      a4:      	movaps	xmm2, xmm0
      a7:      	shufps	xmm2, xmm0, 0x55        # xmm2 = xmm2[1,1],xmm0[1,1]
      ab:      	divps	xmm3, xmm2
      ae:      	divss	xmm0, xmm2
      b2:      	add	rcx, 0x40
      b6:      	movaps	xmm2, xmm3
      b9:      	dec	r8
      bc:      	jne	0x40 <mag_point_matrix4f_dependent+0x40>
      be:      	jmp	0xd0 <mag_point_matrix4f_dependent+0xd0>
      c0:      	movsd	xmm3, qword ptr [rip]   # 0xc8 <mag_point_matrix4f_dependent+0xc8>
		00000000000000c4:  IMAGE_REL_AMD64_REL32	__xmm@0000000000000000bf0000003e800000
      c8:      	movss	xmm0, dword ptr [rip]   # 0xd0 <mag_point_matrix4f_dependent+0xd0>
		00000000000000cc:  IMAGE_REL_AMD64_REL32	__real@3f400000
      d0:      	movlps	qword ptr [rdx], xmm3
      d3:      	movss	dword ptr [rdx + 0x8], xmm0
      d8:      	movaps	xmm6, xmmword ptr [rsp]
      dc:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      e1:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
      e7:      	add	rsp, 0x38
      eb:      	ret
0000000000000000 <dex_point_matrix4d_independent>:
       0:      	test	r8, r8
       3:      	je	0x9a <dex_point_matrix4d_independent+0x9a>
       9:      	add	rcx, 0x90
      10:      	add	rdx, 0x10
      14:      	nop	word ptr cs:[rax + rax]
      20:      	movsd	xmm0, qword ptr [rcx]
      24:      	movsd	xmm1, qword ptr [rcx - 0x10]
      29:      	movsd	xmm2, qword ptr [rcx - 0x8]
      2e:      	movapd	xmm3, xmm0
      32:      	unpcklpd	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0]
      36:      	mulpd	xmm3, xmmword ptr [rcx - 0x50]
      3b:      	movapd	xmm4, xmm2
      3f:      	unpcklpd	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
      43:      	mulpd	xmm4, xmmword ptr [rcx - 0x70]
      48:      	movapd	xmm5, xmm1
      4c:      	unpcklpd	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0]
      50:      	mulpd	xmm5, xmmword ptr [rcx - 0x90]
      58:      	addpd	xmm5, xmm4
      5c:      	addpd	xmm5, xmm3
      60:      	addpd	xmm5, xmmword ptr [rcx - 0x30]
      65:      	mulsd	xmm1, qword ptr [rcx - 0x80]
      6a:      	mulsd	xmm2, qword ptr [rcx - 0x60]
      6f:      	addsd	xmm2, xmm1
      73:      	mulsd	xmm0, qword ptr [rcx - 0x40]
      78:      	addsd	xmm0, xmm2
      7c:      	addsd	xmm0, qword ptr [rcx - 0x20]
      81:      	movapd	xmmword ptr [rdx - 0x10], xmm5
      86:      	movsd	qword ptr [rdx], xmm0
      8a:      	add	rcx, 0xa0
      91:      	add	rdx, 0x20
      95:      	dec	r8
      98:      	jne	0x20 <dex_point_matrix4d_independent+0x20>
      9a:      	ret
0000000000000000 <mag_point_matrix4d_independent>:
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
      49:      	je	0x1a6 <mag_point_matrix4d_independent+0x1a6>
      4f:      	cmp	r8, 0x1
      53:      	je	0x79 <mag_point_matrix4d_independent+0x79>
      55:      	imul	rax, r8, 0x98
      5c:      	add	rax, rcx
      5f:      	cmp	rdx, rax
      62:      	jae	0x1e4 <mag_point_matrix4d_independent+0x1e4>
      68:      	lea	rax, [r8 + 2*r8]
      6c:      	lea	rax, [rdx + 8*rax]
      70:      	cmp	rcx, rax
      73:      	jae	0x1e4 <mag_point_matrix4d_independent+0x1e4>
      79:      	xor	eax, eax
      7b:      	imul	r9, rax, 0x98
      82:      	add	rcx, r9
      85:      	add	rcx, 0x90
      8c:      	lea	r9, [rax + 2*rax]
      90:      	lea	rdx, [rdx + 8*r9]
      94:      	add	rdx, 0x10
      98:      	sub	r8, rax
      9b:      	xorpd	xmm0, xmm0
      9f:      	xorpd	xmm1, xmm1
      a3:      	nop	word ptr cs:[rax + rax]
      b0:      	movsd	xmm7, qword ptr [rcx]
      b4:      	movsd	xmm6, qword ptr [rcx - 0x40]
      b9:      	mulsd	xmm6, xmm7
      bd:      	movsd	xmm4, qword ptr [rcx - 0x38]
      c2:      	mulsd	xmm4, xmm7
      c6:      	movsd	xmm2, qword ptr [rcx - 0x8]
      cb:      	movupd	xmm5, xmmword ptr [rcx - 0x10]
      d0:      	movupd	xmm8, xmmword ptr [rcx - 0x90]
      d9:      	movupd	xmm9, xmmword ptr [rcx - 0x70]
      df:      	movupd	xmm3, xmmword ptr [rcx - 0x50]
      e4:      	movupd	xmm10, xmmword ptr [rcx - 0x30]
      ea:      	movapd	xmm11, xmm8
      ef:      	unpcklpd	xmm11, xmm5             # xmm11 = xmm11[0],xmm5[0]
      f4:      	movsd	xmm8, xmm5              # xmm8 = xmm5[0],xmm8[1]
      f9:      	mulpd	xmm8, xmm11
      fe:      	addpd	xmm8, xmm0
     103:      	movapd	xmm11, xmm5
     108:      	movsd	xmm11, xmm9             # xmm11 = xmm9[0],xmm11[1]
     10d:      	movhlps	xmm9, xmm5              # xmm9 = xmm5[1],xmm9[1]
     111:      	mulpd	xmm9, xmm11
     116:      	addpd	xmm9, xmm8
     11b:      	movapd	xmm8, xmm3
     120:      	unpcklpd	xmm8, xmm7              # xmm8 = xmm8[0],xmm7[0]
     125:      	movsd	xmm3, xmm7              # xmm3 = xmm7[0],xmm3[1]
     129:      	mulpd	xmm3, xmm8
     12e:      	addpd	xmm3, xmm9
     133:      	addpd	xmm3, xmm10
     138:      	movsd	xmm7, qword ptr [rcx - 0x80]
     13d:      	mulsd	xmm7, xmm5
     141:      	addsd	xmm7, xmm1
     145:      	movsd	xmm8, qword ptr [rcx - 0x60]
     14b:      	mulsd	xmm8, xmm2
     150:      	addsd	xmm8, xmm7
     155:      	addsd	xmm8, xmm6
     15a:      	addsd	xmm8, qword ptr [rcx - 0x20]
     160:      	mulsd	xmm5, qword ptr [rcx - 0x78]
     165:      	addsd	xmm5, xmm1
     169:      	mulsd	xmm2, qword ptr [rcx - 0x58]
     16e:      	addsd	xmm2, xmm5
     172:      	addsd	xmm2, xmm4
     176:      	addsd	xmm2, qword ptr [rcx - 0x18]
     17b:      	divsd	xmm8, xmm2
     180:      	unpcklpd	xmm2, xmm2              # xmm2 = xmm2[0,0]
     184:      	divpd	xmm3, xmm2
     188:      	movupd	xmmword ptr [rdx - 0x10], xmm3
     18d:      	movsd	qword ptr [rdx], xmm8
     192:      	add	rcx, 0x98
     199:      	add	rdx, 0x18
     19d:      	dec	r8
     1a0:      	jne	0xb0 <mag_point_matrix4d_independent+0xb0>
     1a6:      	movaps	xmm6, xmmword ptr [rsp]
     1aa:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     1af:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     1b5:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     1bb:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     1c1:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     1c7:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     1cd:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     1d3:      	movaps	xmm14, xmmword ptr [rsp + 0x80]
     1dc:      	add	rsp, 0x98
     1e3:      	ret
     1e4:      	mov	rax, r8
     1e7:      	and	rax, -0x2
     1eb:      	lea	r9, [rcx + 0x128]
     1f2:      	xorpd	xmm0, xmm0
     1f6:      	mov	r10, rax
     1f9:      	mov	r11, rdx
     1fc:      	nop	dword ptr [rax]
     200:      	movsd	xmm1, qword ptr [r9 - 0x98]
     209:      	movhpd	xmm1, qword ptr [r9]    # xmm1 = xmm1[0],mem[0]
     20e:      	movsd	xmm4, qword ptr [r9 - 0xa0]
     217:      	movhpd	xmm4, qword ptr [r9 - 0x8] # xmm4 = xmm4[0],mem[0]
     21d:      	movsd	xmm10, qword ptr [r9 - 0xa8]
     226:      	movhpd	xmm10, qword ptr [r9 - 0x10] # xmm10 = xmm10[0],mem[0]
     22c:      	movsd	xmm2, qword ptr [r9 - 0x128]
     235:      	movsd	xmm5, qword ptr [r9 - 0x120]
     23e:      	movsd	xmm8, qword ptr [r9 - 0x118]
     247:      	movhpd	xmm8, qword ptr [r9 - 0x80] # xmm8 = xmm8[0],mem[0]
     24d:      	movsd	xmm9, qword ptr [r9 - 0x110]
     256:      	movsd	xmm7, qword ptr [r9 - 0xf8]
     25f:      	movhpd	xmm7, qword ptr [r9 - 0x60] # xmm7 = xmm7[0],mem[0]
     265:      	movsd	xmm6, qword ptr [r9 - 0xd8]
     26e:      	movhpd	xmm6, qword ptr [r9 - 0x40] # xmm6 = xmm6[0],mem[0]
     274:      	movsd	xmm3, qword ptr [r9 - 0xb8]
     27d:      	movhpd	xmm3, qword ptr [r9 - 0x20] # xmm3 = xmm3[0],mem[0]
     283:      	movhpd	xmm9, qword ptr [r9 - 0x78] # xmm9 = xmm9[0],mem[0]
     289:      	movsd	xmm13, qword ptr [r9 - 0xf0]
     292:      	movhpd	xmm13, qword ptr [r9 - 0x58] # xmm13 = xmm13[0],mem[0]
     298:      	mulpd	xmm8, xmm10
     29d:      	movsd	xmm12, qword ptr [r9 - 0xd0]
     2a6:      	movhpd	xmm12, qword ptr [r9 - 0x38] # xmm12 = xmm12[0],mem[0]
     2ac:      	mulpd	xmm7, xmm4
     2b0:      	movsd	xmm11, qword ptr [r9 - 0xb0]
     2b9:      	movhpd	xmm11, qword ptr [r9 - 0x18] # xmm11 = xmm11[0],mem[0]
     2bf:      	mulpd	xmm6, xmm1
     2c3:      	movsd	xmm14, qword ptr [r9 - 0xc0]
     2cc:      	movhpd	xmm14, qword ptr [r9 - 0x28] # xmm14 = xmm14[0],mem[0]
     2d2:      	mulpd	xmm9, xmm10
     2d7:      	mulpd	xmm13, xmm4
     2dc:      	movhpd	xmm5, qword ptr [r9 - 0x88] # xmm5 = xmm5[0],mem[0]
     2e5:      	addpd	xmm8, xmm0
     2ea:      	movhpd	xmm2, qword ptr [r9 - 0x90] # xmm2 = xmm2[0],mem[0]
     2f3:      	mulpd	xmm2, xmm10
     2f8:      	addpd	xmm9, xmm0
     2fd:      	mulpd	xmm5, xmm10
     302:      	addpd	xmm5, xmm0
     306:      	movsd	xmm10, qword ptr [r9 - 0x108]
     30f:      	addpd	xmm7, xmm8
     314:      	movhpd	xmm10, qword ptr [r9 - 0x70] # xmm10 = xmm10[0],mem[0]
     31a:      	movsd	xmm8, qword ptr [r9 - 0x100]
     323:      	addpd	xmm13, xmm9
     328:      	movhpd	xmm8, qword ptr [r9 - 0x68] # xmm8 = xmm8[0],mem[0]
     32e:      	mulpd	xmm8, xmm4
     333:      	addpd	xmm8, xmm5
     338:      	mulpd	xmm12, xmm1
     33d:      	mulpd	xmm10, xmm4
     342:      	movsd	xmm5, qword ptr [r9 - 0xc8]
     34b:      	addpd	xmm6, xmm7
     34f:      	movhpd	xmm5, qword ptr [r9 - 0x30] # xmm5 = xmm5[0],mem[0]
     355:      	addpd	xmm2, xmm0
     359:      	addpd	xmm12, xmm13
     35e:      	movsd	xmm4, qword ptr [r9 - 0xe0]
     367:      	movhpd	xmm4, qword ptr [r9 - 0x48] # xmm4 = xmm4[0],mem[0]
     36d:      	addpd	xmm3, xmm6
     371:      	movsd	xmm6, qword ptr [r9 - 0xe8]
     37a:      	movhpd	xmm6, qword ptr [r9 - 0x50] # xmm6 = xmm6[0],mem[0]
     380:      	addpd	xmm11, xmm12
     385:      	addpd	xmm10, xmm2
     38a:      	mulpd	xmm6, xmm1
     38e:      	addpd	xmm6, xmm10
     393:      	addpd	xmm6, xmm5
     397:      	mulpd	xmm4, xmm1
     39b:      	addpd	xmm4, xmm8
     3a0:      	addpd	xmm4, xmm14
     3a5:      	divpd	xmm3, xmm11
     3aa:      	divpd	xmm4, xmm11
     3af:      	divpd	xmm6, xmm11
     3b4:      	movapd	xmm1, xmm6
     3b8:      	unpcklpd	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0]
     3bc:      	movsd	xmm6, xmm3              # xmm6 = xmm3[0],xmm6[1]
     3c0:      	unpckhpd	xmm4, xmm3              # xmm4 = xmm4[1],xmm3[1]
     3c4:      	movupd	xmmword ptr [r11 + 0x10], xmm6
     3ca:      	movupd	xmmword ptr [r11 + 0x20], xmm4
     3d0:      	movupd	xmmword ptr [r11], xmm1
     3d5:      	add	r9, 0x130
     3dc:      	add	r11, 0x30
     3e0:      	add	r10, -0x2
     3e4:      	jne	0x200 <mag_point_matrix4d_independent+0x200>
     3ea:      	cmp	r8, rax
     3ed:      	je	0x1a6 <mag_point_matrix4d_independent+0x1a6>
     3f3:      	jmp	0x7b <mag_point_matrix4d_independent+0x7b>
0000000000000000 <dex_point_matrix4d_dependent>:
       0:      	test	r8, r8
       3:      	je	0xa6 <dex_point_matrix4d_dependent+0xa6>
       9:      	add	rcx, 0x70
       d:      	movapd	xmm1, xmmword ptr [rip] # 0x15 <dex_point_matrix4d_dependent+0x15>
		0000000000000011:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fe8000000000000
      15:      	movsd	xmm2, qword ptr [rip]   # 0x1d <dex_point_matrix4d_dependent+0x1d>
		0000000000000019:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      1d:      	movapd	xmm0, xmm2
      21:      	nop	word ptr cs:[rax + rax]
      30:      	movapd	xmm3, xmm1
      34:      	unpcklpd	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0]
      38:      	mulpd	xmm3, xmmword ptr [rcx - 0x30]
      3d:      	movapd	xmm4, xmm1
      41:      	unpckhpd	xmm4, xmm1              # xmm4 = xmm4[1],xmm1[1]
      45:      	mulpd	xmm4, xmmword ptr [rcx - 0x50]
      4a:      	movapd	xmm5, xmmword ptr [rcx - 0x20]
      4f:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
      53:      	mulpd	xmm0, xmmword ptr [rcx - 0x70]
      58:      	addpd	xmm0, xmm4
      5c:      	addpd	xmm0, xmm3
      60:      	addpd	xmm0, xmmword ptr [rcx - 0x10]
      65:      	mulsd	xmm2, qword ptr [rcx - 0x60]
      6a:      	unpcklpd	xmm5, xmmword ptr [rcx - 0x40] # xmm5 = xmm5[0],mem[0]
      6f:      	mulpd	xmm5, xmm1
      73:      	movapd	xmm3, xmm5
      77:      	unpckhpd	xmm3, xmm5              # xmm3 = xmm3[1],xmm5[1]
      7b:      	addsd	xmm3, xmm2
      7f:      	addsd	xmm3, xmm5
      83:      	addsd	xmm3, qword ptr [rcx]
      87:      	movapd	xmm1, xmm0
      8b:      	movsd	xmm1, xmm3              # xmm1 = xmm3[0],xmm1[1]
      8f:      	sub	rcx, -0x80
      93:      	movapd	xmm2, xmm0
      97:      	dec	r8
      9a:      	jne	0x30 <dex_point_matrix4d_dependent+0x30>
      9c:      	movapd	xmmword ptr [rdx], xmm0
      a0:      	movsd	qword ptr [rdx + 0x10], xmm3
      a5:      	ret
      a6:      	movaps	xmm0, xmmword ptr [rip] # 0xad <dex_point_matrix4d_dependent+0xad>
		00000000000000a9:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
      ad:      	movsd	xmm3, qword ptr [rip]   # 0xb5 <dex_point_matrix4d_dependent+0xb5>
		00000000000000b1:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
      b5:      	movaps	xmmword ptr [rdx], xmm0
      b8:      	movsd	qword ptr [rdx + 0x10], xmm3
      bd:      	ret
0000000000000000 <mag_point_matrix4d_dependent>:
       0:      	sub	rsp, 0x38
       4:      	movapd	xmmword ptr [rsp + 0x20], xmm8
       b:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      11:      	movapd	xmmword ptr [rsp], xmm6
      16:      	test	r8, r8
      19:      	je	0xd6 <mag_point_matrix4d_dependent+0xd6>
      1f:      	add	rcx, 0x70
      23:      	movapd	xmm2, xmmword ptr [rip] # 0x2b <mag_point_matrix4d_dependent+0x2b>
		0000000000000027:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
      2b:      	movsd	xmm0, qword ptr [rip]   # 0x33 <mag_point_matrix4d_dependent+0x33>
		000000000000002f:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
      33:      	xorpd	xmm1, xmm1
      37:      	nop	word ptr [rax + rax]
      40:      	movapd	xmm4, xmm2
      44:      	unpcklpd	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
      48:      	movupd	xmm3, xmmword ptr [rcx - 0x70]
      4d:      	movupd	xmm5, xmmword ptr [rcx - 0x60]
      52:      	movupd	xmm6, xmmword ptr [rcx - 0x50]
      57:      	movupd	xmm7, xmmword ptr [rcx - 0x40]
      5c:      	mulpd	xmm3, xmm4
      60:      	addpd	xmm3, xmm1
      64:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
      68:      	mulpd	xmm6, xmm2
      6c:      	addpd	xmm6, xmm3
      70:      	movupd	xmm8, xmmword ptr [rcx - 0x30]
      76:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
      7a:      	mulpd	xmm8, xmm0
      7f:      	addpd	xmm8, xmm6
      84:      	movupd	xmm3, xmmword ptr [rcx - 0x10]
      89:      	addpd	xmm3, xmm8
      8e:      	mulpd	xmm5, xmm4
      92:      	addpd	xmm5, xmm1
      96:      	mulpd	xmm2, xmm7
      9a:      	addpd	xmm2, xmm5
      9e:      	movupd	xmm4, xmmword ptr [rcx - 0x20]
      a3:      	mulpd	xmm4, xmm0
      a7:      	addpd	xmm4, xmm2
      ab:      	movupd	xmm0, xmmword ptr [rcx]
      af:      	addpd	xmm0, xmm4
      b3:      	movapd	xmm2, xmm0
      b7:      	unpckhpd	xmm2, xmm0              # xmm2 = xmm2[1],xmm0[1]
      bb:      	divpd	xmm3, xmm2
      bf:      	divsd	xmm0, xmm2
      c3:      	sub	rcx, -0x80
      c7:      	movapd	xmm2, xmm3
      cb:      	dec	r8
      ce:      	jne	0x40 <mag_point_matrix4d_dependent+0x40>
      d4:      	jmp	0xe6 <mag_point_matrix4d_dependent+0xe6>
      d6:      	movapd	xmm3, xmmword ptr [rip] # 0xde <mag_point_matrix4d_dependent+0xde>
		00000000000000da:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
      de:      	movsd	xmm0, qword ptr [rip]   # 0xe6 <mag_point_matrix4d_dependent+0xe6>
		00000000000000e2:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
      e6:      	movupd	xmmword ptr [rdx], xmm3
      ea:      	movsd	qword ptr [rdx + 0x10], xmm0
      ef:      	movaps	xmm6, xmmword ptr [rsp]
      f3:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      f8:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
      fe:      	add	rsp, 0x38
     102:      	ret
0000000000000000 <dex_rotate_quatf_independent>:
       0:      	sub	rsp, 0x48
       4:      	movaps	xmmword ptr [rsp + 0x30], xmm9
       a:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      10:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      15:      	movaps	xmmword ptr [rsp], xmm6
      19:      	test	r8, r8
      1c:      	je	0x128 <dex_rotate_quatf_independent+0x128>
      22:      	mov	eax, 0x8
      27:      	movss	xmm0, dword ptr [rip]   # 0x2f <dex_rotate_quatf_independent+0x2f>
		000000000000002b:  IMAGE_REL_AMD64_REL32	__real@bf800000
      2f:      	nop
      30:      	movss	xmm2, dword ptr [rcx + 2*rax - 0x8]
      36:      	movsd	xmm5, qword ptr [rcx + 2*rax - 0x10]
      3c:      	movsd	xmm4, qword ptr [rcx + 2*rax]
      41:      	xorps	xmm1, xmm1
      44:      	movlhps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0]
      47:      	movaps	xmm3, xmm5
      4a:      	shufps	xmm3, xmm1, 0x24        # xmm3 = xmm3[0,1],xmm1[2,0]
      4e:      	mulps	xmm3, xmmword ptr [rcx + 2*rax]
      52:      	movsd	xmm1, qword ptr [rcx + 2*rax + 0x8]
      58:      	movaps	xmm6, xmm3
      5b:      	unpckhpd	xmm6, xmm3              # xmm6 = xmm6[1],xmm3[1]
      5f:      	addps	xmm6, xmm3
      62:      	movaps	xmm3, xmm6
      65:      	shufps	xmm3, xmm6, 0x55        # xmm3 = xmm3[1,1],xmm6[1,1]
      69:      	addss	xmm3, xmm6
      6d:      	addss	xmm3, xmm3
      71:      	movaps	xmm7, xmm2
      74:      	mulss	xmm7, xmm3
      78:      	movss	xmm8, dword ptr [rcx + 2*rax - 0x4]
      7f:      	movaps	xmm6, xmm8
      83:      	addss	xmm6, xmm8
      88:      	mulss	xmm8, xmm6
      8d:      	addss	xmm8, xmm0
      92:      	movaps	xmm9, xmm1
      96:      	mulss	xmm9, xmm8
      9b:      	shufps	xmm8, xmm8, 0x0         # xmm8 = xmm8[0,0,0,0]
      a0:      	mulps	xmm8, xmm4
      a4:      	shufps	xmm9, xmm8, 0x30        # xmm9 = xmm9[0,0],xmm8[3,0]
      a9:      	shufps	xmm8, xmm9, 0x84        # xmm8 = xmm8[0,1],xmm9[0,2]
      ae:      	shufps	xmm3, xmm3, 0x0         # xmm3 = xmm3[0,0,0,0]
      b2:      	mulps	xmm3, xmm5
      b5:      	shufps	xmm7, xmm3, 0x30        # xmm7 = xmm7[0,0],xmm3[3,0]
      b9:      	shufps	xmm3, xmm7, 0x84        # xmm3 = xmm3[0,1],xmm7[0,2]
      bd:      	addps	xmm3, xmm8
      c1:      	movaps	xmm7, xmm2
      c4:      	shufps	xmm7, xmm5, 0xd4        # xmm7 = xmm7[0,1],xmm5[1,3]
      c8:      	shufps	xmm7, xmm5, 0xc2        # xmm7 = xmm7[2,0],xmm5[0,3]
      cc:      	movaps	xmm8, xmm1
      d0:      	shufps	xmm8, xmm4, 0x10        # xmm8 = xmm8[0,0],xmm4[1,0]
      d5:      	shufps	xmm8, xmm4, 0xc2        # xmm8 = xmm8[2,0],xmm4[0,3]
      da:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
      dd:      	shufps	xmm2, xmm5, 0xd8        # xmm2 = xmm2[0,2],xmm5[1,3]
      e1:      	mulps	xmm2, xmm8
      e5:      	movlhps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0]
      e8:      	shufps	xmm1, xmm4, 0xd8        # xmm1 = xmm1[0,2],xmm4[1,3]
      ec:      	mulps	xmm1, xmm7
      ef:      	subps	xmm1, xmm2
      f2:      	movaps	xmm2, xmm6
      f5:      	mulss	xmm2, xmm1
      f9:      	shufps	xmm6, xmm6, 0x0         # xmm6 = xmm6[0,0,0,0]
      fd:      	shufps	xmm1, xmm1, 0xe9        # xmm1 = xmm1[1,2,2,3]
     101:      	mulps	xmm1, xmm6
     104:      	movlhps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0]
     107:      	shufps	xmm2, xmm1, 0xd8        # xmm2 = xmm2[0,2],xmm1[1,3]
     10b:      	addps	xmm2, xmm3
     10e:      	movlps	qword ptr [rdx + rax - 0x8], xmm2
     113:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     116:      	movss	dword ptr [rdx + rax], xmm2
     11b:      	add	rax, 0x10
     11f:      	dec	r8
     122:      	jne	0x30 <dex_rotate_quatf_independent+0x30>
     128:      	movaps	xmm6, xmmword ptr [rsp]
     12c:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     131:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     137:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     13d:      	add	rsp, 0x48
     141:      	ret
0000000000000000 <mag_rotate_quatf_independent>:
       0:      	sub	rsp, 0x68
       4:      	movaps	xmmword ptr [rsp + 0x50], xmm11
       a:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      10:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      16:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      1c:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      21:      	movaps	xmmword ptr [rsp], xmm6
      25:      	test	r8, r8
      28:      	je	0x13a <mag_rotate_quatf_independent+0x13a>
      2e:      	cmp	r8, 0x4
      32:      	jb	0x5c <mag_rotate_quatf_independent+0x5c>
      34:      	lea	rax, [r8 + 8*r8]
      38:      	lea	rax, [rax + 2*rax]
      3c:      	add	rax, rcx
      3f:      	add	rax, r8
      42:      	cmp	rdx, rax
      45:      	jae	0x160 <mag_rotate_quatf_independent+0x160>
      4b:      	lea	rax, [r8 + 2*r8]
      4f:      	lea	rax, [rdx + 4*rax]
      53:      	cmp	rcx, rax
      56:      	jae	0x160 <mag_rotate_quatf_independent+0x160>
      5c:      	xor	eax, eax
      5e:      	lea	r9, [rax + 8*rax]
      62:      	lea	r9, [r9 + 2*r9]
      66:      	add	rcx, rax
      69:      	add	rcx, r9
      6c:      	lea	r9, [rax + 2*rax]
      70:      	lea	rdx, [rdx + 4*r9]
      74:      	add	rdx, 0x8
      78:      	sub	r8, rax
      7b:      	nop	dword ptr [rax + rax]
      80:      	movss	xmm4, dword ptr [rcx + 0x18]
      85:      	movss	xmm2, dword ptr [rcx]
      89:      	movss	xmm0, dword ptr [rcx + 0xc]
      8e:      	movsd	xmm3, qword ptr [rcx + 0x4]
      93:      	movsd	xmm6, qword ptr [rcx + 0x10]
      98:      	movaps	xmm1, xmm6
      9b:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
      9f:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
      a3:      	movsd	xmm7, qword ptr [rcx + 0x14]
      a8:      	movaps	xmm5, xmm2
      ab:      	mulps	xmm1, xmm3
      ae:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
      b2:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
      b6:      	mulps	xmm7, xmm5
      b9:      	subps	xmm1, xmm7
      bc:      	movaps	xmm8, xmm3
      c0:      	addps	xmm1, xmm1
      c3:      	movaps	xmm7, xmm0
      c6:      	mulss	xmm8, xmm6
      cb:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
      ce:      	mulps	xmm7, xmm1
      d1:      	addps	xmm7, xmm6
      d4:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
      d8:      	mulss	xmm6, xmm2
      dc:      	subss	xmm6, xmm8
      e1:      	addss	xmm6, xmm6
      e5:      	mulss	xmm0, xmm6
      e9:      	movaps	xmm8, xmm6
      ed:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
      f1:      	mulps	xmm8, xmm3
      f5:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
      f9:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
      fd:      	mulps	xmm6, xmm5
     100:      	addss	xmm0, xmm4
     104:      	subps	xmm8, xmm6
     108:      	mulss	xmm3, xmm1
     10c:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     110:      	addps	xmm8, xmm7
     114:      	mulss	xmm1, xmm2
     118:      	subss	xmm1, xmm3
     11c:      	addss	xmm1, xmm0
     120:      	movlps	qword ptr [rdx - 0x8], xmm8
     125:      	movss	dword ptr [rdx], xmm1
     129:      	add	rcx, 0x1c
     12d:      	add	rdx, 0xc
     131:      	dec	r8
     134:      	jne	0x80 <mag_rotate_quatf_independent+0x80>
     13a:      	movaps	xmm6, xmmword ptr [rsp]
     13e:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     143:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     149:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     14f:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     155:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     15b:      	add	rsp, 0x68
     15f:      	ret
     160:      	mov	rax, r8
     163:      	and	rax, -0x4
     167:      	lea	r9, [rcx + 0x6c]
     16b:      	mov	r10, rax
     16e:      	mov	r11, rdx
     171:      	nop	word ptr cs:[rax + rax]
     180:      	movss	xmm0, dword ptr [r9 - 0x14]
     186:      	movss	xmm4, dword ptr [r9 - 0x30]
     18c:      	movss	xmm1, dword ptr [r9 - 0x4c]
     192:      	unpcklps	xmm4, xmm0              # xmm4 = xmm4[0],xmm0[0],xmm4[1],xmm0[1]
     195:      	movss	xmm3, dword ptr [r9 - 0x6c]
     19b:      	movss	xmm0, dword ptr [r9 - 0x68]
     1a1:      	movss	xmm2, dword ptr [r9 - 0x64]
     1a7:      	unpcklps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     1aa:      	movss	xmm1, dword ptr [r9 - 0x60]
     1b0:      	movss	xmm5, dword ptr [r9]
     1b5:      	movss	xmm6, dword ptr [r9 - 0x1c]
     1bb:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     1be:      	movss	xmm5, dword ptr [r9 - 0x38]
     1c4:      	movss	xmm7, dword ptr [r9 - 0x54]
     1ca:      	movss	xmm8, dword ptr [r9 - 0x4]
     1d0:      	unpcklps	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0],xmm7[1],xmm5[1]
     1d3:      	movss	xmm9, dword ptr [r9 - 0x20]
     1d9:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     1dd:      	movss	xmm8, dword ptr [r9 - 0x3c]
     1e3:      	movlhps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0]
     1e6:      	movss	xmm5, dword ptr [r9 - 0x58]
     1ec:      	unpcklps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0],xmm5[1],xmm8[1]
     1f0:      	movss	xmm4, dword ptr [r9 - 0x10]
     1f6:      	movlhps	xmm7, xmm6              # xmm7 = xmm7[0],xmm6[0]
     1f9:      	movss	xmm6, dword ptr [r9 - 0x2c]
     1ff:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
     202:      	movss	xmm4, dword ptr [r9 - 0x48]
     208:      	movlhps	xmm5, xmm9              # xmm5 = xmm5[0],xmm9[0]
     20c:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     20f:      	movss	xmm4, dword ptr [r9 - 0x8]
     215:      	movss	xmm8, dword ptr [r9 - 0x24]
     21b:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
     21e:      	unpcklps	xmm8, xmm4              # xmm8 = xmm8[0],xmm4[0],xmm8[1],xmm4[1]
     222:      	movss	xmm9, dword ptr [r9 - 0x40]
     228:      	movss	xmm6, dword ptr [r9 - 0x5c]
     22e:      	movaps	xmm4, xmm0
     231:      	unpcklps	xmm6, xmm9              # xmm6 = xmm6[0],xmm9[0],xmm6[1],xmm9[1]
     235:      	movlhps	xmm6, xmm8              # xmm6 = xmm6[0],xmm8[0]
     239:      	movss	xmm9, dword ptr [r9 - 0x18]
     23f:      	movaps	xmm8, xmm2
     243:      	movss	xmm10, dword ptr [r9 - 0x34]
     249:      	unpcklps	xmm10, xmm9             # xmm10 = xmm10[0],xmm9[0],xmm10[1],xmm9[1]
     24d:      	movss	xmm9, dword ptr [r9 - 0x50]
     253:      	mulps	xmm4, xmm7
     256:      	unpcklps	xmm3, xmm9              # xmm3 = xmm3[0],xmm9[0],xmm3[1],xmm9[1]
     25a:      	movlhps	xmm3, xmm10             # xmm3 = xmm3[0],xmm10[0]
     25e:      	movaps	xmm9, xmm5
     262:      	mulps	xmm9, xmm3
     266:      	movaps	xmm10, xmm0
     26a:      	mulps	xmm10, xmm6
     26e:      	movss	xmm11, dword ptr [r9 - 0xc]
     274:      	subps	xmm9, xmm10
     278:      	movss	xmm10, dword ptr [r9 - 0x28]
     27e:      	unpcklps	xmm10, xmm11            # xmm10 = xmm10[0],xmm11[0],xmm10[1],xmm11[1]
     282:      	movss	xmm11, dword ptr [r9 - 0x44]
     288:      	addps	xmm9, xmm9
     28c:      	unpcklps	xmm1, xmm11             # xmm1 = xmm1[0],xmm11[0],xmm1[1],xmm11[1]
     290:      	movlhps	xmm1, xmm10             # xmm1 = xmm1[0],xmm10[0]
     294:      	movaps	xmm10, xmm1
     298:      	mulps	xmm8, xmm6
     29c:      	mulps	xmm10, xmm9
     2a0:      	addps	xmm10, xmm7
     2a4:      	mulps	xmm7, xmm3
     2a7:      	subps	xmm8, xmm7
     2ab:      	addps	xmm8, xmm8
     2af:      	movaps	xmm7, xmm1
     2b2:      	mulps	xmm7, xmm8
     2b6:      	addps	xmm7, xmm5
     2b9:      	mulps	xmm5, xmm2
     2bc:      	subps	xmm4, xmm5
     2bf:      	addps	xmm4, xmm4
     2c2:      	movaps	xmm5, xmm0
     2c5:      	mulps	xmm0, xmm9
     2c9:      	mulps	xmm9, xmm3
     2cd:      	mulps	xmm3, xmm8
     2d1:      	mulps	xmm5, xmm4
     2d4:      	subps	xmm3, xmm5
     2d7:      	mulps	xmm1, xmm4
     2da:      	addps	xmm1, xmm6
     2dd:      	mulps	xmm4, xmm2
     2e0:      	addps	xmm3, xmm10
     2e4:      	mulps	xmm8, xmm2
     2e8:      	subps	xmm0, xmm8
     2ec:      	subps	xmm4, xmm9
     2f0:      	addps	xmm0, xmm1
     2f3:      	addps	xmm4, xmm7
     2f6:      	movaps	xmm1, xmm3
     2f9:      	movaps	xmm2, xmm4
     2fc:      	shufps	xmm1, xmm0, 0xd4        # xmm1 = xmm1[0,1],xmm0[1,3]
     300:      	movlhps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0]
     303:      	movaps	xmm5, xmm0
     306:      	unpckhpd	xmm5, xmm4              # xmm5 = xmm5[1],xmm4[1]
     30a:      	shufps	xmm2, xmm1, 0x82        # xmm2 = xmm2[2,0],xmm1[0,2]
     30e:      	shufps	xmm0, xmm4, 0xff        # xmm0 = xmm0[3,3],xmm4[3,3]
     312:      	shufps	xmm0, xmm3, 0xe9        # xmm0 = xmm0[1,2],xmm3[2,3]
     316:      	shufps	xmm3, xmm4, 0x55        # xmm3 = xmm3[1,1],xmm4[1,1]
     31a:      	shufps	xmm3, xmm5, 0x82        # xmm3 = xmm3[2,0],xmm5[0,2]
     31e:      	shufps	xmm0, xmm0, 0xd2        # xmm0 = xmm0[2,0,1,3]
     322:      	movups	xmmword ptr [r11], xmm2
     326:      	movups	xmmword ptr [r11 + 0x10], xmm3
     32b:      	movups	xmmword ptr [r11 + 0x20], xmm0
     330:      	add	r9, 0x70
     334:      	add	r11, 0x30
     338:      	add	r10, -0x4
     33c:      	jne	0x180 <mag_rotate_quatf_independent+0x180>
     342:      	cmp	r8, rax
     345:      	je	0x13a <mag_rotate_quatf_independent+0x13a>
     34b:      	jmp	0x5e <mag_rotate_quatf_independent+0x5e>
0000000000000000 <dex_rotate_quatf_dependent>:
       0:      	sub	rsp, 0x48
       4:      	movaps	xmmword ptr [rsp + 0x30], xmm9
       a:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      10:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      15:      	movaps	xmmword ptr [rsp], xmm6
      19:      	test	r8, r8
      1c:      	je	0x13c <dex_rotate_quatf_dependent+0x13c>
      22:      	add	rcx, 0xc
      26:      	movsd	xmm2, qword ptr [rip]   # 0x2e <dex_rotate_quatf_dependent+0x2e>
		000000000000002a:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000003f400000bf000000
      2e:      	movss	xmm1, dword ptr [rip]   # 0x36 <dex_rotate_quatf_dependent+0x36>
		0000000000000032:  IMAGE_REL_AMD64_REL32	__real@3e800000
      36:      	movss	xmm0, dword ptr [rip]   # 0x3e <dex_rotate_quatf_dependent+0x3e>
		000000000000003a:  IMAGE_REL_AMD64_REL32	__real@bf800000
      3e:      	nop
      40:      	movss	xmm3, dword ptr [rcx - 0x4]
      45:      	movsd	xmm5, qword ptr [rcx - 0xc]
      4a:      	xorps	xmm4, xmm4
      4d:      	movss	xmm4, xmm1              # xmm4 = xmm1[0],xmm4[1,2,3]
      51:      	shufps	xmm4, xmm2, 0x4c        # xmm4 = xmm4[0,3],xmm2[0,1]
      55:      	shufps	xmm4, xmm4, 0x78        # xmm4 = xmm4[0,2,3,1]
      59:      	xorps	xmm6, xmm6
      5c:      	movlhps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0]
      5f:      	movaps	xmm7, xmm5
      62:      	shufps	xmm7, xmm6, 0x24        # xmm7 = xmm7[0,1],xmm6[2,0]
      66:      	mulps	xmm7, xmm4
      69:      	movaps	xmm6, xmm7
      6c:      	unpckhpd	xmm6, xmm7              # xmm6 = xmm6[1],xmm7[1]
      70:      	addps	xmm6, xmm7
      73:      	movaps	xmm4, xmm6
      76:      	shufps	xmm4, xmm6, 0x55        # xmm4 = xmm4[1,1],xmm6[1,1]
      7a:      	addss	xmm4, xmm6
      7e:      	addss	xmm4, xmm4
      82:      	movaps	xmm7, xmm3
      85:      	mulss	xmm7, xmm4
      89:      	movss	xmm8, dword ptr [rcx]
      8e:      	movaps	xmm6, xmm8
      92:      	addss	xmm6, xmm8
      97:      	mulss	xmm8, xmm6
      9c:      	addss	xmm8, xmm0
      a1:      	movaps	xmm9, xmm1
      a5:      	mulss	xmm9, xmm8
      aa:      	shufps	xmm8, xmm8, 0x0         # xmm8 = xmm8[0,0,0,0]
      af:      	mulps	xmm8, xmm2
      b3:      	movlhps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0]
      b7:      	shufps	xmm9, xmm8, 0xd8        # xmm9 = xmm9[0,2],xmm8[1,3]
      bc:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
      c0:      	mulps	xmm4, xmm5
      c3:      	shufps	xmm7, xmm4, 0x30        # xmm7 = xmm7[0,0],xmm4[3,0]
      c7:      	shufps	xmm4, xmm7, 0x84        # xmm4 = xmm4[0,1],xmm7[0,2]
      cb:      	addps	xmm4, xmm9
      cf:      	movaps	xmm7, xmm3
      d2:      	shufps	xmm7, xmm5, 0xd4        # xmm7 = xmm7[0,1],xmm5[1,3]
      d6:      	shufps	xmm7, xmm5, 0xc2        # xmm7 = xmm7[2,0],xmm5[0,3]
      da:      	movaps	xmm8, xmm1
      de:      	shufps	xmm8, xmm2, 0x30        # xmm8 = xmm8[0,0],xmm2[3,0]
      e3:      	shufps	xmm1, xmm2, 0xd4        # xmm1 = xmm1[0,1],xmm2[1,3]
      e7:      	shufps	xmm1, xmm2, 0xc2        # xmm1 = xmm1[2,0],xmm2[0,3]
      eb:      	shufps	xmm2, xmm8, 0x84        # xmm2 = xmm2[0,1],xmm8[0,2]
      f0:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
      f3:      	shufps	xmm3, xmm5, 0xd8        # xmm3 = xmm3[0,2],xmm5[1,3]
      f7:      	mulps	xmm3, xmm2
      fa:      	mulps	xmm1, xmm7
      fd:      	subps	xmm1, xmm3
     100:      	movaps	xmm3, xmm6
     103:      	mulss	xmm3, xmm1
     107:      	shufps	xmm6, xmm6, 0x0         # xmm6 = xmm6[0,0,0,0]
     10b:      	shufps	xmm1, xmm1, 0xe9        # xmm1 = xmm1[1,2,2,3]
     10f:      	mulps	xmm1, xmm6
     112:      	movlhps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0]
     115:      	shufps	xmm3, xmm1, 0xd8        # xmm3 = xmm3[0,2],xmm1[1,3]
     119:      	addps	xmm3, xmm4
     11c:      	movaps	xmm2, xmm3
     11f:      	shufps	xmm2, xmm3, 0xe9        # xmm2 = xmm2[1,2],xmm3[2,3]
     123:      	add	rcx, 0x10
     127:      	movaps	xmm1, xmm3
     12a:      	dec	r8
     12d:      	jne	0x40 <dex_rotate_quatf_dependent+0x40>
     133:      	movaps	xmm0, xmm3
     136:      	unpckhpd	xmm0, xmm3              # xmm0 = xmm0[1],xmm3[1]
     13a:      	jmp	0x14c <dex_rotate_quatf_dependent+0x14c>
     13c:      	movsd	xmm3, qword ptr [rip]   # 0x144 <dex_rotate_quatf_dependent+0x144>
		0000000000000140:  IMAGE_REL_AMD64_REL32	__xmm@0000000000000000bf0000003e800000
     144:      	movss	xmm0, dword ptr [rip]   # 0x14c <dex_rotate_quatf_dependent+0x14c>
		0000000000000148:  IMAGE_REL_AMD64_REL32	__real@3f400000
     14c:      	movlps	qword ptr [rdx], xmm3
     14f:      	movss	dword ptr [rdx + 0x8], xmm0
     154:      	movaps	xmm6, xmmword ptr [rsp]
     158:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     15d:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     163:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     169:      	add	rsp, 0x48
     16d:      	ret
0000000000000000 <mag_rotate_quatf_dependent>:
       0:      	sub	rsp, 0x38
       4:      	movaps	xmmword ptr [rsp + 0x20], xmm8
       a:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       f:      	movaps	xmmword ptr [rsp], xmm6
      13:      	movsd	xmm0, qword ptr [rip]   # 0x1b <mag_rotate_quatf_dependent+0x1b>
		0000000000000017:  IMAGE_REL_AMD64_REL32	__xmm@0000000000000000bf0000003e800000
      1b:      	test	r8, r8
      1e:      	je	0xe1 <mag_rotate_quatf_dependent+0xe1>
      24:      	movss	xmm6, dword ptr [rip]   # 0x2c <mag_rotate_quatf_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3f400000
      2c:      	nop	dword ptr [rax]
      30:      	movss	xmm2, dword ptr [rcx]
      34:      	movaps	xmm5, xmm0
      37:      	shufps	xmm5, xmm0, 0x55        # xmm5 = xmm5[1,1],xmm0[1,1]
      3b:      	mulss	xmm5, xmm2
      3f:      	movss	xmm3, dword ptr [rcx + 0xc]
      44:      	movsd	xmm4, qword ptr [rcx + 0x4]
      49:      	movaps	xmm1, xmm0
      4c:      	shufps	xmm1, xmm0, 0xe1        # xmm1 = xmm1[1,0],xmm0[2,3]
      50:      	movss	xmm1, xmm6              # xmm1 = xmm6[0],xmm1[1,2,3]
      54:      	mulps	xmm1, xmm4
      57:      	movaps	xmm7, xmm0
      5a:      	mulss	xmm7, xmm4
      5e:      	subss	xmm5, xmm7
      62:      	addss	xmm5, xmm5
      66:      	movaps	xmm7, xmm3
      69:      	mulss	xmm3, xmm5
      6d:      	addss	xmm3, xmm6
      71:      	shufps	xmm6, xmm0, 0xd4        # xmm6 = xmm6[0,1],xmm0[1,3]
      75:      	shufps	xmm6, xmm0, 0xe2        # xmm6 = xmm6[2,0],xmm0[2,3]
      79:      	movaps	xmm8, xmm2
      7d:      	shufps	xmm8, xmm4, 0xd4        # xmm8 = xmm8[0,1],xmm4[1,3]
      82:      	shufps	xmm8, xmm4, 0x52        # xmm8 = xmm8[2,0],xmm4[1,1]
      87:      	mulps	xmm6, xmm8
      8b:      	subps	xmm1, xmm6
      8e:      	addps	xmm1, xmm1
      91:      	shufps	xmm7, xmm7, 0x0         # xmm7 = xmm7[0,0,0,0]
      95:      	mulps	xmm7, xmm1
      98:      	addps	xmm7, xmm0
      9b:      	movaps	xmm0, xmm1
      9e:      	shufps	xmm0, xmm1, 0xe1        # xmm0 = xmm0[1,0],xmm1[2,3]
      a2:      	movss	xmm0, xmm5              # xmm0 = xmm5[0],xmm0[1,2,3]
      a6:      	mulps	xmm0, xmm4
      a9:      	shufps	xmm5, xmm1, 0xd4        # xmm5 = xmm5[0,1],xmm1[1,3]
      ad:      	shufps	xmm5, xmm1, 0xe2        # xmm5 = xmm5[2,0],xmm1[2,3]
      b1:      	mulps	xmm5, xmm8
      b5:      	subps	xmm0, xmm5
      b8:      	addps	xmm0, xmm7
      bb:      	mulss	xmm4, xmm1
      bf:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
      c3:      	mulss	xmm1, xmm2
      c7:      	subss	xmm1, xmm4
      cb:      	addss	xmm1, xmm3
      cf:      	add	rcx, 0x10
      d3:      	movaps	xmm6, xmm1
      d6:      	dec	r8
      d9:      	jne	0x30 <mag_rotate_quatf_dependent+0x30>
      df:      	jmp	0xe9 <mag_rotate_quatf_dependent+0xe9>
      e1:      	movss	xmm1, dword ptr [rip]   # 0xe9 <mag_rotate_quatf_dependent+0xe9>
		00000000000000e5:  IMAGE_REL_AMD64_REL32	__real@3f400000
      e9:      	movlps	qword ptr [rdx], xmm0
      ec:      	movss	dword ptr [rdx + 0x8], xmm1
      f1:      	movaps	xmm6, xmmword ptr [rsp]
      f5:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      fa:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     100:      	add	rsp, 0x38
     104:      	ret
0000000000000000 <dex_rotate_quatd_independent>:
       0:      	sub	rsp, 0x48
       4:      	movapd	xmmword ptr [rsp + 0x30], xmm9
       b:      	movapd	xmmword ptr [rsp + 0x20], xmm8
      12:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      18:      	movapd	xmmword ptr [rsp], xmm6
      1d:      	test	r8, r8
      20:      	je	0x13a <dex_rotate_quatd_independent+0x13a>
      26:      	mov	eax, 0x10
      2b:      	movsd	xmm0, qword ptr [rip]   # 0x33 <dex_rotate_quatd_independent+0x33>
		000000000000002f:  IMAGE_REL_AMD64_REL32	__real@bff0000000000000
      33:      	nop	word ptr cs:[rax + rax]
      40:      	movsd	xmm6, qword ptr [rcx + 2*rax - 0x10]
      46:      	movsd	xmm1, qword ptr [rcx + 2*rax + 0x10]
      4c:      	movsd	xmm7, qword ptr [rcx + 2*rax - 0x10]
      52:      	mulpd	xmm7, xmmword ptr [rcx + 2*rax + 0x10]
      58:      	movapd	xmm5, xmmword ptr [rcx + 2*rax - 0x20]
      5e:      	movsd	xmm3, qword ptr [rcx + 2*rax - 0x8]
      64:      	movapd	xmm2, xmm3
      68:      	addsd	xmm2, xmm3
      6c:      	mulsd	xmm3, xmm2
      70:      	addsd	xmm3, xmm0
      74:      	movapd	xmm4, xmmword ptr [rcx + 2*rax]
      79:      	movapd	xmm8, xmm5
      7e:      	mulpd	xmm8, xmm4
      83:      	addpd	xmm8, xmm7
      88:      	movapd	xmm9, xmm8
      8d:      	unpckhpd	xmm9, xmm8              # xmm9 = xmm9[1],xmm8[1]
      92:      	addsd	xmm9, xmm8
      97:      	addsd	xmm9, xmm9
      9c:      	movapd	xmm8, xmm6
      a1:      	mulsd	xmm8, xmm9
      a6:      	unpcklpd	xmm9, xmm9              # xmm9 = xmm9[0,0]
      ab:      	mulpd	xmm9, xmm5
      b0:      	movapd	xmm7, xmm1
      b4:      	mulsd	xmm7, xmm3
      b8:      	unpcklpd	xmm3, xmm3              # xmm3 = xmm3[0,0]
      bc:      	mulpd	xmm3, xmm4
      c0:      	addpd	xmm3, xmm9
      c5:      	addsd	xmm7, xmm8
      ca:      	movapd	xmm8, xmm5
      cf:      	shufpd	xmm8, xmm6, 0x1         # xmm8 = xmm8[1],xmm6[0]
      d5:      	movapd	xmm9, xmm4
      da:      	shufpd	xmm9, xmm1, 0x1         # xmm9 = xmm9[1],xmm1[0]
      e0:      	unpcklpd	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
      e4:      	mulpd	xmm6, xmm9
      e9:      	unpcklpd	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0]
      ed:      	mulpd	xmm1, xmm8
      f2:      	subpd	xmm1, xmm6
      f6:      	movapd	xmm6, xmm5
      fa:      	unpckhpd	xmm6, xmm5              # xmm6 = xmm6[1],xmm5[1]
      fe:      	mulsd	xmm6, xmm4
     102:      	unpckhpd	xmm4, xmm4              # xmm4 = xmm4[1,1]
     106:      	mulsd	xmm4, xmm5
     10a:      	subsd	xmm4, xmm6
     10e:      	mulsd	xmm4, xmm2
     112:      	unpcklpd	xmm2, xmm2              # xmm2 = xmm2[0,0]
     116:      	mulpd	xmm2, xmm1
     11a:      	addpd	xmm2, xmm3
     11e:      	addsd	xmm4, xmm7
     122:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm2
     128:      	movsd	qword ptr [rdx + rax], xmm4
     12d:      	add	rax, 0x20
     131:      	dec	r8
     134:      	jne	0x40 <dex_rotate_quatd_independent+0x40>
     13a:      	movaps	xmm6, xmmword ptr [rsp]
     13e:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     143:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     149:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     14f:      	add	rsp, 0x48
     153:      	ret
0000000000000000 <mag_rotate_quatd_independent>:
       0:      	sub	rsp, 0x58
       4:      	movapd	xmmword ptr [rsp + 0x40], xmm10
       b:      	movapd	xmmword ptr [rsp + 0x30], xmm9
      12:      	movapd	xmmword ptr [rsp + 0x20], xmm8
      19:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      1f:      	movapd	xmmword ptr [rsp], xmm6
      24:      	test	r8, r8
      27:      	je	0x131 <mag_rotate_quatd_independent+0x131>
      2d:      	cmp	r8, 0x1
      31:      	je	0x54 <mag_rotate_quatd_independent+0x54>
      33:      	imul	rax, r8, 0x38
      37:      	add	rax, rcx
      3a:      	cmp	rdx, rax
      3d:      	jae	0x151 <mag_rotate_quatd_independent+0x151>
      43:      	lea	rax, [r8 + 2*r8]
      47:      	lea	rax, [rdx + 8*rax]
      4b:      	cmp	rcx, rax
      4e:      	jae	0x151 <mag_rotate_quatd_independent+0x151>
      54:      	xor	eax, eax
      56:      	imul	r9, rax, 0x38
      5a:      	add	rcx, r9
      5d:      	lea	r9, [rax + 2*rax]
      61:      	lea	rdx, [rdx + 8*r9]
      65:      	add	rdx, 0x10
      69:      	sub	r8, rax
      6c:      	nop	dword ptr [rax]
      70:      	movsd	xmm5, qword ptr [rcx + 0x30]
      75:      	movsd	xmm0, qword ptr [rcx]
      79:      	movupd	xmm2, xmmword ptr [rcx + 0x8]
      7e:      	movupd	xmm3, xmmword ptr [rcx + 0x20]
      83:      	movsd	xmm1, qword ptr [rcx + 0x18]
      88:      	movapd	xmm6, xmm2
      8c:      	unpcklpd	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0]
      90:      	mulpd	xmm6, xmm3
      94:      	movapd	xmm7, xmm3
      98:      	movapd	xmm4, xmm6
      9c:      	unpckhpd	xmm4, xmm6              # xmm4 = xmm4[1],xmm6[1]
      a0:      	subsd	xmm4, xmm6
      a4:      	shufpd	xmm7, xmm5, 0x1         # xmm7 = xmm7[1],xmm5[0]
      a9:      	addsd	xmm4, xmm4
      ad:      	movapd	xmm6, xmm1
      b1:      	mulsd	xmm1, xmm4
      b5:      	addsd	xmm1, xmm5
      b9:      	unpcklpd	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0]
      bd:      	movapd	xmm8, xmm2
      c2:      	mulpd	xmm5, xmm2
      c6:      	shufpd	xmm8, xmm0, 0x1         # xmm8 = xmm8[1],xmm0[0]
      cc:      	mulpd	xmm7, xmm8
      d1:      	subpd	xmm5, xmm7
      d5:      	addpd	xmm5, xmm5
      d9:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
      dd:      	mulpd	xmm6, xmm5
      e1:      	movapd	xmm7, xmm5
      e5:      	shufpd	xmm7, xmm4, 0x1         # xmm7 = xmm7[1],xmm4[0]
      ea:      	unpcklpd	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
      ee:      	mulpd	xmm4, xmm2
      f2:      	mulpd	xmm7, xmm8
      f7:      	addpd	xmm6, xmm3
      fb:      	subpd	xmm4, xmm7
      ff:      	mulsd	xmm2, xmm5
     103:      	unpckhpd	xmm5, xmm5              # xmm5 = xmm5[1,1]
     107:      	addpd	xmm4, xmm6
     10b:      	mulsd	xmm5, xmm0
     10f:      	subsd	xmm5, xmm2
     113:      	addsd	xmm5, xmm1
     117:      	movupd	xmmword ptr [rdx - 0x10], xmm4
     11c:      	movsd	qword ptr [rdx], xmm5
     120:      	add	rcx, 0x38
     124:      	add	rdx, 0x18
     128:      	dec	r8
     12b:      	jne	0x70 <mag_rotate_quatd_independent+0x70>
     131:      	movaps	xmm6, xmmword ptr [rsp]
     135:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     13a:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     140:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     146:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     14c:      	add	rsp, 0x58
     150:      	ret
     151:      	mov	rax, r8
     154:      	and	rax, -0x2
     158:      	lea	r9, [rcx + 0x68]
     15c:      	mov	r10, rax
     15f:      	mov	r11, rdx
     162:      	nop	word ptr cs:[rax + rax]
     170:      	movsd	xmm3, qword ptr [r9 - 0x68]
     176:      	movsd	xmm0, qword ptr [r9 - 0x60]
     17c:      	movsd	xmm1, qword ptr [r9 - 0x58]
     182:      	movhpd	xmm0, qword ptr [r9 - 0x28] # xmm0 = xmm0[0],mem[0]
     188:      	movsd	xmm10, qword ptr [r9 - 0x38]
     18e:      	movsd	xmm8, qword ptr [r9 - 0x40]
     194:      	movhpd	xmm8, qword ptr [r9 - 0x8] # xmm8 = xmm8[0],mem[0]
     19a:      	movhpd	xmm10, qword ptr [r9]   # xmm10 = xmm10[0],mem[0]
     19f:      	movsd	xmm4, qword ptr [r9 - 0x50]
     1a5:      	movhpd	xmm1, qword ptr [r9 - 0x20] # xmm1 = xmm1[0],mem[0]
     1ab:      	movapd	xmm2, xmm0
     1af:      	movsd	xmm6, qword ptr [r9 - 0x48]
     1b5:      	movhpd	xmm6, qword ptr [r9 - 0x10] # xmm6 = xmm6[0],mem[0]
     1bb:      	movapd	xmm5, xmm1
     1bf:      	movhpd	xmm3, qword ptr [r9 - 0x30] # xmm3 = xmm3[0],mem[0]
     1c5:      	movapd	xmm7, xmm8
     1ca:      	mulpd	xmm7, xmm3
     1ce:      	movapd	xmm9, xmm0
     1d3:      	mulpd	xmm9, xmm6
     1d8:      	subpd	xmm7, xmm9
     1dd:      	addpd	xmm7, xmm7
     1e1:      	movhpd	xmm4, qword ptr [r9 - 0x18] # xmm4 = xmm4[0],mem[0]
     1e7:      	movapd	xmm9, xmm4
     1ec:      	mulpd	xmm2, xmm10
     1f1:      	mulpd	xmm9, xmm7
     1f6:      	addpd	xmm9, xmm10
     1fb:      	mulpd	xmm5, xmm6
     1ff:      	mulpd	xmm10, xmm3
     204:      	subpd	xmm5, xmm10
     209:      	addpd	xmm5, xmm5
     20d:      	movapd	xmm10, xmm4
     212:      	mulpd	xmm10, xmm5
     217:      	addpd	xmm10, xmm8
     21c:      	mulpd	xmm8, xmm1
     221:      	subpd	xmm2, xmm8
     226:      	addpd	xmm2, xmm2
     22a:      	movapd	xmm8, xmm0
     22f:      	mulpd	xmm0, xmm7
     233:      	mulpd	xmm7, xmm3
     237:      	mulpd	xmm3, xmm5
     23b:      	mulpd	xmm8, xmm2
     240:      	subpd	xmm3, xmm8
     245:      	mulpd	xmm4, xmm2
     249:      	addpd	xmm4, xmm6
     24d:      	addpd	xmm3, xmm9
     252:      	mulpd	xmm2, xmm1
     256:      	mulpd	xmm5, xmm1
     25a:      	subpd	xmm0, xmm5
     25e:      	addpd	xmm0, xmm4
     262:      	subpd	xmm2, xmm7
     266:      	addpd	xmm2, xmm10
     26b:      	movapd	xmm1, xmm0
     26f:      	unpcklpd	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0]
     273:      	movsd	xmm0, xmm3              # xmm0 = xmm3[0],xmm0[1]
     277:      	unpckhpd	xmm2, xmm3              # xmm2 = xmm2[1],xmm3[1]
     27b:      	movupd	xmmword ptr [r11 + 0x10], xmm0
     281:      	movupd	xmmword ptr [r11 + 0x20], xmm2
     287:      	movupd	xmmword ptr [r11], xmm1
     28c:      	add	r9, 0x70
     290:      	add	r11, 0x30
     294:      	add	r10, -0x2
     298:      	jne	0x170 <mag_rotate_quatd_independent+0x170>
     29e:      	cmp	r8, rax
     2a1:      	je	0x131 <mag_rotate_quatd_independent+0x131>
     2a7:      	jmp	0x56 <mag_rotate_quatd_independent+0x56>
0000000000000000 <dex_rotate_quatd_dependent>:
       0:      	sub	rsp, 0x68
       4:      	movapd	xmmword ptr [rsp + 0x50], xmm11
       b:      	movapd	xmmword ptr [rsp + 0x40], xmm10
      12:      	movapd	xmmword ptr [rsp + 0x30], xmm9
      19:      	movapd	xmmword ptr [rsp + 0x20], xmm8
      20:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      26:      	movapd	xmmword ptr [rsp], xmm6
      2b:      	test	r8, r8
      2e:      	je	0x13a <dex_rotate_quatd_dependent+0x13a>
      34:      	add	rcx, 0x18
      38:      	movapd	xmm0, xmmword ptr [rip] # 0x40 <dex_rotate_quatd_dependent+0x40>
		000000000000003c:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
      40:      	movsd	xmm1, qword ptr [rip]   # 0x48 <dex_rotate_quatd_dependent+0x48>
		0000000000000044:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
      48:      	movsd	xmm2, qword ptr [rip]   # 0x50 <dex_rotate_quatd_dependent+0x50>
		000000000000004c:  IMAGE_REL_AMD64_REL32	__real@bff0000000000000
      50:      	movsd	xmm4, qword ptr [rcx - 0x8]
      55:      	movapd	xmm3, xmm1
      59:      	mulsd	xmm3, xmm4
      5d:      	movq	xmm6, xmm3              # xmm6 = xmm3[0],zero
      61:      	movsd	xmm5, qword ptr [rcx]
      65:      	movapd	xmm3, xmm5
      69:      	addsd	xmm3, xmm5
      6d:      	mulsd	xmm5, xmm3
      71:      	addsd	xmm5, xmm2
      75:      	movapd	xmm7, xmm1
      79:      	mulsd	xmm7, xmm5
      7d:      	unpcklpd	xmm5, xmm5              # xmm5 = xmm5[0,0]
      81:      	mulpd	xmm5, xmm0
      85:      	movapd	xmm9, xmm0
      8a:      	shufpd	xmm9, xmm1, 0x1         # xmm9 = xmm9[1],xmm1[0]
      90:      	unpcklpd	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0]
      94:      	movapd	xmm10, xmmword ptr [rcx - 0x18]
      9a:      	movapd	xmm8, xmm0
      9f:      	mulpd	xmm8, xmm10
      a4:      	addpd	xmm8, xmm6
      a9:      	movapd	xmm6, xmm8
      ae:      	unpckhpd	xmm6, xmm8              # xmm6 = xmm6[1],xmm8[1]
      b3:      	addsd	xmm6, xmm8
      b8:      	addsd	xmm6, xmm6
      bc:      	movapd	xmm8, xmm4
      c1:      	mulsd	xmm8, xmm6
      c6:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
      ca:      	mulpd	xmm6, xmm10
      cf:      	movapd	xmm11, xmm10
      d4:      	shufpd	xmm11, xmm4, 0x1        # xmm11 = xmm11[1],xmm4[0]
      da:      	unpcklpd	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0]
      df:      	shufpd	xmm10, xmm10, 0x1       # xmm10 = xmm10[1,0]
      e5:      	addsd	xmm8, xmm7
      ea:      	addpd	xmm6, xmm5
      ee:      	mulpd	xmm11, xmm1
      f3:      	mulpd	xmm4, xmm9
      f8:      	subpd	xmm11, xmm4
      fd:      	mulpd	xmm10, xmm0
     102:      	movapd	xmm1, xmm10
     107:      	unpckhpd	xmm1, xmm10             # xmm1 = xmm1[1],xmm10[1]
     10c:      	subsd	xmm1, xmm10
     111:      	movapd	xmm0, xmm3
     115:      	unpcklpd	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0]
     119:      	mulpd	xmm0, xmm11
     11e:      	addpd	xmm0, xmm6
     122:      	mulsd	xmm1, xmm3
     126:      	addsd	xmm1, xmm8
     12b:      	add	rcx, 0x20
     12f:      	dec	r8
     132:      	jne	0x50 <dex_rotate_quatd_dependent+0x50>
     138:      	jmp	0x14a <dex_rotate_quatd_dependent+0x14a>
     13a:      	movapd	xmm0, xmmword ptr [rip] # 0x142 <dex_rotate_quatd_dependent+0x142>
		000000000000013e:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
     142:      	movsd	xmm1, qword ptr [rip]   # 0x14a <dex_rotate_quatd_dependent+0x14a>
		0000000000000146:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
     14a:      	movapd	xmmword ptr [rdx], xmm0
     14e:      	movsd	qword ptr [rdx + 0x10], xmm1
     153:      	movaps	xmm6, xmmword ptr [rsp]
     157:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     15c:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     162:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     168:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     16e:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     174:      	add	rsp, 0x68
     178:      	ret
0000000000000000 <mag_rotate_quatd_dependent>:
       0:      	sub	rsp, 0x38
       4:      	movapd	xmmword ptr [rsp + 0x20], xmm8
       b:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      11:      	movapd	xmmword ptr [rsp], xmm6
      16:      	test	r8, r8
      19:      	je	0xe8 <mag_rotate_quatd_dependent+0xe8>
      1f:      	movapd	xmm3, xmmword ptr [rip] # 0x27 <mag_rotate_quatd_dependent+0x27>
		0000000000000023:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
      27:      	movsd	xmm0, qword ptr [rip]   # 0x2f <mag_rotate_quatd_dependent+0x2f>
		000000000000002b:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
      2f:      	nop
      30:      	movsd	xmm1, qword ptr [rcx + 0x18]
      35:      	movupd	xmm4, xmmword ptr [rcx + 0x8]
      3a:      	movapd	xmm2, xmm0
      3e:      	unpcklpd	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0]
      42:      	mulpd	xmm2, xmm4
      46:      	movapd	xmm5, xmm3
      4a:      	shufpd	xmm5, xmm0, 0x1         # xmm5 = xmm5[1],xmm0[0]
      4f:      	movsd	xmm8, qword ptr [rcx]
      54:      	movapd	xmm6, xmm4
      58:      	shufpd	xmm6, xmm8, 0x1         # xmm6 = xmm6[1],xmm8[0]
      5e:      	mulpd	xmm5, xmm6
      62:      	subpd	xmm2, xmm5
      66:      	movapd	xmm7, xmm4
      6a:      	unpcklpd	xmm7, xmm8              # xmm7 = xmm7[0],xmm8[0]
      6f:      	addpd	xmm2, xmm2
      73:      	movapd	xmm8, xmm1
      78:      	unpcklpd	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0]
      7d:      	mulpd	xmm8, xmm2
      82:      	addpd	xmm8, xmm3
      87:      	mulpd	xmm3, xmm7
      8b:      	movapd	xmm5, xmm3
      8f:      	unpckhpd	xmm5, xmm3              # xmm5 = xmm5[1],xmm3[1]
      93:      	subsd	xmm5, xmm3
      97:      	addsd	xmm5, xmm5
      9b:      	mulsd	xmm1, xmm5
      9f:      	addsd	xmm1, xmm0
      a3:      	movapd	xmm0, xmm2
      a7:      	shufpd	xmm0, xmm5, 0x1         # xmm0 = xmm0[1],xmm5[0]
      ac:      	unpcklpd	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0]
      b0:      	mulpd	xmm5, xmm4
      b4:      	mulpd	xmm0, xmm6
      b8:      	subpd	xmm5, xmm0
      bc:      	addpd	xmm5, xmm8
      c1:      	mulpd	xmm2, xmm7
      c5:      	movapd	xmm0, xmm2
      c9:      	unpckhpd	xmm0, xmm2              # xmm0 = xmm0[1],xmm2[1]
      cd:      	subsd	xmm0, xmm2
      d1:      	addsd	xmm0, xmm1
      d5:      	add	rcx, 0x20
      d9:      	movapd	xmm3, xmm5
      dd:      	dec	r8
      e0:      	jne	0x30 <mag_rotate_quatd_dependent+0x30>
      e6:      	jmp	0xf8 <mag_rotate_quatd_dependent+0xf8>
      e8:      	movapd	xmm5, xmmword ptr [rip] # 0xf0 <mag_rotate_quatd_dependent+0xf0>
		00000000000000ec:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
      f0:      	movsd	xmm0, qword ptr [rip]   # 0xf8 <mag_rotate_quatd_dependent+0xf8>
		00000000000000f4:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
      f8:      	movupd	xmmword ptr [rdx], xmm5
      fc:      	movsd	qword ptr [rdx + 0x10], xmm0
     101:      	movaps	xmm6, xmmword ptr [rsp]
     105:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     10a:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     110:      	add	rsp, 0x38
     114:      	ret
