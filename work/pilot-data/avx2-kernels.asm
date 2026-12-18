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
      9e:      	vmulps	xmm0, xmm1, xmm0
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
      da:      	vmulps	xmm0, xmm1, xmm0
      de:      	vmovshdup	xmm1, xmm0      # xmm1 = xmm0[1,1,3,3]
      e2:      	vaddss	xmm0, xmm0, xmm1
      e6:      	vmovss	dword ptr [rdx + 4*rax], xmm0
      eb:      	vmovsd	xmm0, qword ptr [rcx - 0x8]
      f0:      	vmovsd	xmm1, qword ptr [rcx]
      f4:      	vmulps	xmm0, xmm1, xmm0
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
0000000000000000 <mag_dot_vec2f_independent>:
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
      4b:      	je	0x26b <mag_dot_vec2f_independent+0x26b>
      51:      	cmp	r8, 0x8
      55:      	jb	0x7b <mag_dot_vec2f_independent+0x7b>
      57:      	lea	rax, [rdx + 4*r8]
      5b:      	mov	r9, r8
      5e:      	shl	r9, 0x4
      62:      	add	r9, rcx
      65:      	cmp	rdx, r9
      68:      	setb	r9b
      6c:      	cmp	rcx, rax
      6f:      	setb	al
      72:      	test	r9b, al
      75:      	je	0x130 <mag_dot_vec2f_independent+0x130>
      7b:      	xor	eax, eax
      7d:      	mov	r9, rax
      80:      	or	r9, 0x1
      84:      	test	r8b, 0x1
      88:      	je	0xba <mag_dot_vec2f_independent+0xba>
      8a:      	mov	r10, rax
      8d:      	shl	r10, 0x4
      91:      	vmovsd	xmm0, qword ptr [rcx + r10]
      97:      	vmovsd	xmm1, qword ptr [rcx + r10 + 0x8]
      9e:      	vmulps	xmm0, xmm0, xmm1
      a2:      	vxorps	xmm1, xmm1, xmm1
      a6:      	vaddss	xmm1, xmm0, xmm1
      aa:      	vmovshdup	xmm0, xmm0      # xmm0 = xmm0[1,1,3,3]
      ae:      	vaddss	xmm0, xmm1, xmm0
      b2:      	vmovss	dword ptr [rdx + 4*rax], xmm0
      b7:      	mov	rax, r9
      ba:      	cmp	r8, r9
      bd:      	je	0x26b <mag_dot_vec2f_independent+0x26b>
      c3:      	mov	r9, rax
      c6:      	shl	r9, 0x4
      ca:      	add	rcx, r9
      cd:      	add	rcx, 0x18
      d1:      	vxorps	xmm0, xmm0, xmm0
      d5:      	nop	word ptr cs:[rax + rax]
      e0:      	vmovsd	xmm1, qword ptr [rcx - 0x18]
      e5:      	vmovsd	xmm2, qword ptr [rcx - 0x10]
      ea:      	vmulps	xmm1, xmm1, xmm2
      ee:      	vaddss	xmm2, xmm1, xmm0
      f2:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
      f6:      	vaddss	xmm1, xmm2, xmm1
      fa:      	vmovss	dword ptr [rdx + 4*rax], xmm1
      ff:      	vmovsd	xmm1, qword ptr [rcx - 0x8]
     104:      	vmovsd	xmm2, qword ptr [rcx]
     108:      	vmulps	xmm1, xmm1, xmm2
     10c:      	vaddss	xmm2, xmm1, xmm0
     110:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
     114:      	vaddss	xmm1, xmm2, xmm1
     118:      	vmovss	dword ptr [rdx + 4*rax + 0x4], xmm1
     11e:      	add	rax, 0x2
     122:      	add	rcx, 0x20
     126:      	cmp	r8, rax
     129:      	jne	0xe0 <mag_dot_vec2f_independent+0xe0>
     12b:      	jmp	0x26b <mag_dot_vec2f_independent+0x26b>
     130:      	mov	rax, r8
     133:      	and	rax, -0x8
     137:      	xor	r9d, r9d
     13a:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x143 <mag_dot_vec2f_independent+0x143>
		000000000000013f:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     143:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x14c <mag_dot_vec2f_independent+0x14c>
		0000000000000148:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     14c:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x155 <mag_dot_vec2f_independent+0x155>
		0000000000000151:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     155:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x15e <mag_dot_vec2f_independent+0x15e>
		000000000000015a:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     15e:      	mov	r10, rcx
     161:      	nop	word ptr cs:[rax + rax]
     170:      	vmovups	ymm5, ymmword ptr [r10]
     175:      	vmovups	ymm8, ymmword ptr [r10 + 0x20]
     17b:      	vmovups	ymm6, ymmword ptr [r10 + 0x40]
     181:      	vmovups	ymm7, ymmword ptr [r10 + 0x60]
     187:      	vpermps	ymm9, ymm0, ymm7
     18c:      	vpermps	ymm10, ymm0, ymm6
     191:      	vblendps	ymm9, ymm10, ymm9, 0xc0 # ymm9 = ymm10[0,1,2,3,4,5],ymm9[6,7]
     197:      	vpermps	ymm10, ymm0, ymm8
     19c:      	vmovups	xmm11, xmmword ptr [r10]
     1a1:      	vmovups	xmm12, xmmword ptr [r10 + 0x10]
     1a7:      	vmovups	xmm13, xmmword ptr [r10 + 0x20]
     1ad:      	vunpcklps	xmm14, xmm11, xmm12 # xmm14 = xmm11[0],xmm12[0],xmm11[1],xmm12[1]
     1b2:      	vblendps	xmm10, xmm10, xmm14, 0x3 # xmm10 = xmm14[0,1],xmm10[2,3]
     1b8:      	vblendps	ymm9, ymm10, ymm9, 0xf0 # ymm9 = ymm10[0,1,2,3],ymm9[4,5,6,7]
     1be:      	vpermps	ymm10, ymm1, ymm7
     1c3:      	vpermps	ymm14, ymm1, ymm6
     1c8:      	vblendps	ymm10, ymm14, ymm10, 0xc0 # ymm10 = ymm14[0,1,2,3,4,5],ymm10[6,7]
     1ce:      	vmovups	xmm14, xmmword ptr [r10 + 0x30]
     1d4:      	vunpcklps	xmm15, xmm13, xmm14 # xmm15 = xmm13[0],xmm14[0],xmm13[1],xmm14[1]
     1d9:      	vpermps	ymm4, ymm1, ymm5
     1de:      	vblendps	xmm4, xmm15, xmm4, 0x3  # xmm4 = xmm4[0,1],xmm15[2,3]
     1e4:      	vblendps	ymm4, ymm4, ymm10, 0xf0 # ymm4 = ymm4[0,1,2,3],ymm10[4,5,6,7]
     1ea:      	vpermps	ymm10, ymm2, ymm7
     1ef:      	vpermps	ymm15, ymm2, ymm6
     1f4:      	vblendps	ymm10, ymm15, ymm10, 0xc0 # ymm10 = ymm15[0,1,2,3,4,5],ymm10[6,7]
     1fa:      	vunpckhps	xmm11, xmm11, xmm12 # xmm11 = xmm11[2],xmm12[2],xmm11[3],xmm12[3]
     1ff:      	vpermps	ymm8, ymm2, ymm8
     204:      	vblendps	xmm8, xmm8, xmm11, 0x3  # xmm8 = xmm11[0,1],xmm8[2,3]
     20a:      	vblendps	ymm8, ymm8, ymm10, 0xf0 # ymm8 = ymm8[0,1,2,3],ymm10[4,5,6,7]
     210:      	vmulps	ymm8, ymm9, ymm8
     215:      	vpermps	ymm7, ymm3, ymm7
     21a:      	vpermps	ymm6, ymm3, ymm6
     21f:      	vblendps	ymm6, ymm6, ymm7, 0xc0  # ymm6 = ymm6[0,1,2,3,4,5],ymm7[6,7]
     225:      	vunpckhps	xmm7, xmm13, xmm14 # xmm7 = xmm13[2],xmm14[2],xmm13[3],xmm14[3]
     22a:      	vpermps	ymm5, ymm3, ymm5
     22f:      	vblendps	xmm5, xmm7, xmm5, 0x3   # xmm5 = xmm5[0,1],xmm7[2,3]
     235:      	vblendps	ymm5, ymm5, ymm6, 0xf0  # ymm5 = ymm5[0,1,2,3],ymm6[4,5,6,7]
     23b:      	vmulps	ymm4, ymm4, ymm5
     23f:      	vaddps	ymm5, ymm8, ymmword ptr [rip] # 0x247 <mag_dot_vec2f_independent+0x247>
		0000000000000243:  IMAGE_REL_AMD64_REL32	__ymm@0000000000000000000000000000000000000000000000000000000000000000
     247:      	vaddps	ymm4, ymm5, ymm4
     24b:      	vmovups	ymmword ptr [rdx + 4*r9], ymm4
     251:      	add	r9, 0x8
     255:      	sub	r10, -0x80
     259:      	cmp	rax, r9
     25c:      	jne	0x170 <mag_dot_vec2f_independent+0x170>
     262:      	cmp	r8, rax
     265:      	jne	0x7d <mag_dot_vec2f_independent+0x7d>
     26b:      	vmovaps	xmm6, xmmword ptr [rsp]
     270:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     276:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     27c:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     282:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     288:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     28e:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     294:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     29a:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     2a3:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     2ac:      	add	rsp, 0xa8
     2b3:      	vzeroupper
     2b6:      	ret
0000000000000000 <dex_dot_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec2f_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec2f_dependent+0x31>
       b:      	vmovss	xmm1, dword ptr [rip]   # 0x13 <dex_dot_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3d000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xaa <dex_dot_vec2f_dependent+0xaa>
      1f:      	jmp	0xc9 <dex_dot_vec2f_dependent+0xc9>
      24:      	vmovss	xmm0, dword ptr [rip]   # 0x2c <dex_dot_vec2f_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3e800000
      2c:      	vmovss	dword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x1c]
      3c:      	vmovss	xmm0, dword ptr [rip]   # 0x44 <dex_dot_vec2f_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3e800000
      44:      	xor	eax, eax
      46:      	vmovss	xmm1, dword ptr [rip]   # 0x4e <dex_dot_vec2f_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3e000000
      4e:      	nop
      50:      	vmulss	xmm0, xmm0, xmm1
      54:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x1c]
      5a:      	vmulss	xmm0, xmm0, dword ptr [r10 - 0x14]
      60:      	vmovss	xmm2, dword ptr [r10 - 0x18]
      66:      	vmovss	xmm3, dword ptr [r10 - 0x8]
      6c:      	vmulss	xmm2, xmm2, dword ptr [r10 - 0x10]
      72:      	vaddss	xmm0, xmm0, xmm2
      76:      	vmulss	xmm0, xmm0, xmm1
      7a:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0xc]
      80:      	vmulss	xmm0, xmm0, dword ptr [r10 - 0x4]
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
      ae:      	vaddss	xmm0, xmm1, dword ptr [rcx + rax]
      b3:      	vmulss	xmm0, xmm0, dword ptr [rcx + rax + 0x8]
      b9:      	vmovss	xmm1, dword ptr [rcx + rax + 0x4]
      bf:      	vmulss	xmm1, xmm1, dword ptr [rcx + rax + 0xc]
      c5:      	vaddss	xmm0, xmm0, xmm1
      c9:      	vmovss	dword ptr [rdx], xmm0
      cd:      	ret
0000000000000000 <mag_dot_vec2f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <mag_dot_vec2f_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <mag_dot_vec2f_dependent+0x31>
       b:      	vmovss	xmm1, dword ptr [rip]   # 0x13 <mag_dot_vec2f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3d000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xc2 <mag_dot_vec2f_dependent+0xc2>
      1f:      	jmp	0xe9 <mag_dot_vec2f_dependent+0xe9>
      24:      	vmovss	xmm0, dword ptr [rip]   # 0x2c <mag_dot_vec2f_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3e800000
      2c:      	vmovss	dword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x1c]
      3c:      	vmovss	xmm0, dword ptr [rip]   # 0x44 <mag_dot_vec2f_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3e800000
      44:      	xor	eax, eax
      46:      	vmovss	xmm1, dword ptr [rip]   # 0x4e <mag_dot_vec2f_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3e000000
      4e:      	vxorps	xmm2, xmm2, xmm2
      52:      	nop	word ptr cs:[rax + rax]
      60:      	vmulss	xmm0, xmm0, xmm1
      64:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x1c]
      6a:      	vmulss	xmm0, xmm0, dword ptr [r10 - 0x14]
      70:      	vaddss	xmm0, xmm0, xmm2
      74:      	vmovss	xmm3, dword ptr [r10 - 0x18]
      7a:      	vmulss	xmm3, xmm3, dword ptr [r10 - 0x10]
      80:      	vaddss	xmm0, xmm0, xmm3
      84:      	vmulss	xmm0, xmm0, xmm1
      88:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0xc]
      8e:      	vmulss	xmm0, xmm0, dword ptr [r10 - 0x4]
      94:      	vmovss	xmm3, dword ptr [r10 - 0x8]
      9a:      	vaddss	xmm0, xmm0, xmm2
      9e:      	vmulss	xmm3, xmm3, dword ptr [r10]
      a3:      	vaddss	xmm0, xmm0, xmm3
      a7:      	add	rax, 0x2
      ab:      	add	r10, 0x20
      af:      	cmp	r9, rax
      b2:      	jne	0x60 <mag_dot_vec2f_dependent+0x60>
      b4:      	vmulss	xmm1, xmm0, dword ptr [rip] # 0xbc <mag_dot_vec2f_dependent+0xbc>
		00000000000000b8:  IMAGE_REL_AMD64_REL32	__real@3e000000
      bc:      	test	r8b, 0x1
      c0:      	je	0xe9 <mag_dot_vec2f_dependent+0xe9>
      c2:      	shl	rax, 0x4
      c6:      	vaddss	xmm0, xmm1, dword ptr [rcx + rax]
      cb:      	vmovss	xmm1, dword ptr [rcx + rax + 0x4]
      d1:      	vmulss	xmm0, xmm0, dword ptr [rcx + rax + 0x8]
      d7:      	vxorps	xmm2, xmm2, xmm2
      db:      	vaddss	xmm0, xmm0, xmm2
      df:      	vmulss	xmm1, xmm1, dword ptr [rcx + rax + 0xc]
      e5:      	vaddss	xmm0, xmm0, xmm1
      e9:      	vmovss	dword ptr [rdx], xmm0
      ed:      	ret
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
      5e:      	vmovupd	xmm0, xmmword ptr [rcx + r10 + 0x10]
      65:      	vmulpd	xmm0, xmm0, xmmword ptr [rcx + r10]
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
      90:      	vmovupd	xmm0, xmmword ptr [rcx - 0x20]
      95:      	vmulpd	xmm0, xmm0, xmmword ptr [rcx - 0x30]
      9a:      	vshufpd	xmm1, xmm0, xmm0, 0x1   # xmm1 = xmm0[1,0]
      9f:      	vaddsd	xmm0, xmm0, xmm1
      a3:      	vmovsd	qword ptr [rdx + 8*rax], xmm0
      a8:      	vmovupd	xmm0, xmmword ptr [rcx]
      ac:      	vmulpd	xmm0, xmm0, xmmword ptr [rcx - 0x10]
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
     154:      	vmulpd	ymm2, ymm3, ymm2
     158:      	vunpckhpd	ymm3, ymm4, ymm5 # ymm3 = ymm4[1],ymm5[1],ymm4[3],ymm5[3]
     15c:      	vunpckhpd	ymm0, ymm0, ymm1 # ymm0 = ymm0[1],ymm1[1],ymm0[3],ymm1[3]
     160:      	vmulpd	ymm0, ymm0, ymm3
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
     1ac:      	vmulpd	ymm3, ymm4, ymm3
     1b0:      	vunpckhpd	ymm4, ymm5, ymm6 # ymm4 = ymm5[1],ymm6[1],ymm5[3],ymm6[3]
     1b4:      	vunpckhpd	ymm1, ymm1, ymm2 # ymm1 = ymm1[1],ymm2[1],ymm1[3],ymm2[3]
     1b8:      	vmulpd	ymm1, ymm1, ymm4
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
     1f8:      	vmulpd	ymm4, ymm5, ymm4
     1fc:      	vunpckhpd	ymm5, ymm6, ymm7 # ymm5 = ymm6[1],ymm7[1],ymm6[3],ymm7[3]
     200:      	vunpckhpd	ymm2, ymm2, ymm3 # ymm2 = ymm2[1],ymm3[1],ymm2[3],ymm3[3]
     204:      	vmulpd	ymm2, ymm2, ymm5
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
     244:      	vmulpd	ymm5, ymm6, ymm5
     248:      	vunpckhpd	ymm6, ymm7, ymm8 # ymm6 = ymm7[1],ymm8[1],ymm7[3],ymm8[3]
     24d:      	vunpckhpd	ymm3, ymm3, ymm4 # ymm3 = ymm3[1],ymm4[1],ymm3[3],ymm4[3]
     251:      	vmulpd	ymm3, ymm3, ymm6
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
     2e7:      	vmulpd	ymm2, ymm3, ymm2
     2eb:      	vunpckhpd	ymm3, ymm4, ymm5 # ymm3 = ymm4[1],ymm5[1],ymm4[3],ymm5[3]
     2ef:      	vunpckhpd	ymm0, ymm0, ymm1 # ymm0 = ymm0[1],ymm1[1],ymm0[3],ymm1[3]
     2f3:      	vmulpd	ymm0, ymm0, ymm3
     2f7:      	vaddpd	ymm0, ymm2, ymm0
     2fb:      	vmovupd	ymmword ptr [rdx + 8*r9], ymm0
     301:      	add	r9, 0x4
     305:      	sub	r10, -0x80
     309:      	cmp	rax, r9
     30c:      	jne	0x2b0 <dex_dot_vec2d_independent+0x2b0>
     30e:      	cmp	r8, rax
     311:      	je	0xcd <dex_dot_vec2d_independent+0xcd>
     317:      	jmp	0x4a <dex_dot_vec2d_independent+0x4a>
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
0000000000000000 <dex_dot_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec2d_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec2d_dependent+0x31>
       b:      	vmovsd	xmm1, qword ptr [rip]   # 0x13 <dex_dot_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xaa <dex_dot_vec2d_dependent+0xaa>
      1f:      	jmp	0xc9 <dex_dot_vec2d_dependent+0xc9>
      24:      	vmovsd	xmm0, qword ptr [rip]   # 0x2c <dex_dot_vec2d_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      2c:      	vmovsd	qword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x38]
      3c:      	vmovsd	xmm0, qword ptr [rip]   # 0x44 <dex_dot_vec2d_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      44:      	xor	eax, eax
      46:      	vmovsd	xmm1, qword ptr [rip]   # 0x4e <dex_dot_vec2d_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      4e:      	nop
      50:      	vmulsd	xmm0, xmm0, xmm1
      54:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x38]
      5a:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x28]
      60:      	vmovsd	xmm2, qword ptr [r10 - 0x30]
      66:      	vmovsd	xmm3, qword ptr [r10 - 0x10]
      6c:      	vmulsd	xmm2, xmm2, qword ptr [r10 - 0x20]
      72:      	vaddsd	xmm0, xmm0, xmm2
      76:      	vmulsd	xmm0, xmm0, xmm1
      7a:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x18]
      80:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x8]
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
      ae:      	vaddsd	xmm0, xmm1, qword ptr [rcx + rax]
      b3:      	vmulsd	xmm0, xmm0, qword ptr [rcx + rax + 0x10]
      b9:      	vmovsd	xmm1, qword ptr [rcx + rax + 0x8]
      bf:      	vmulsd	xmm1, xmm1, qword ptr [rcx + rax + 0x18]
      c5:      	vaddsd	xmm0, xmm0, xmm1
      c9:      	vmovsd	qword ptr [rdx], xmm0
      cd:      	ret
0000000000000000 <mag_dot_vec2d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <mag_dot_vec2d_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <mag_dot_vec2d_dependent+0x31>
       b:      	vmovsd	xmm1, qword ptr [rip]   # 0x13 <mag_dot_vec2d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xc2 <mag_dot_vec2d_dependent+0xc2>
      1f:      	jmp	0xe9 <mag_dot_vec2d_dependent+0xe9>
      24:      	vmovsd	xmm0, qword ptr [rip]   # 0x2c <mag_dot_vec2d_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      2c:      	vmovsd	qword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x38]
      3c:      	vmovsd	xmm0, qword ptr [rip]   # 0x44 <mag_dot_vec2d_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      44:      	xor	eax, eax
      46:      	vmovsd	xmm1, qword ptr [rip]   # 0x4e <mag_dot_vec2d_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      4e:      	vxorpd	xmm2, xmm2, xmm2
      52:      	nop	word ptr cs:[rax + rax]
      60:      	vmulsd	xmm0, xmm0, xmm1
      64:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x38]
      6a:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x28]
      70:      	vaddsd	xmm0, xmm0, xmm2
      74:      	vmovsd	xmm3, qword ptr [r10 - 0x30]
      7a:      	vmulsd	xmm3, xmm3, qword ptr [r10 - 0x20]
      80:      	vaddsd	xmm0, xmm0, xmm3
      84:      	vmulsd	xmm0, xmm0, xmm1
      88:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x18]
      8e:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x8]
      94:      	vmovsd	xmm3, qword ptr [r10 - 0x10]
      9a:      	vaddsd	xmm0, xmm0, xmm2
      9e:      	vmulsd	xmm3, xmm3, qword ptr [r10]
      a3:      	vaddsd	xmm0, xmm0, xmm3
      a7:      	add	rax, 0x2
      ab:      	add	r10, 0x40
      af:      	cmp	r9, rax
      b2:      	jne	0x60 <mag_dot_vec2d_dependent+0x60>
      b4:      	vmulsd	xmm1, xmm0, qword ptr [rip] # 0xbc <mag_dot_vec2d_dependent+0xbc>
		00000000000000b8:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      bc:      	test	r8b, 0x1
      c0:      	je	0xe9 <mag_dot_vec2d_dependent+0xe9>
      c2:      	shl	rax, 0x5
      c6:      	vaddsd	xmm0, xmm1, qword ptr [rcx + rax]
      cb:      	vmovsd	xmm1, qword ptr [rcx + rax + 0x8]
      d1:      	vmulsd	xmm0, xmm0, qword ptr [rcx + rax + 0x10]
      d7:      	vxorpd	xmm2, xmm2, xmm2
      db:      	vaddsd	xmm0, xmm0, xmm2
      df:      	vmulsd	xmm1, xmm1, qword ptr [rcx + rax + 0x18]
      e5:      	vaddsd	xmm0, xmm0, xmm1
      e9:      	vmovsd	qword ptr [rdx], xmm0
      ed:      	ret
0000000000000000 <dex_dot_vec3f_independent>:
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
      39:      	je	0x32f <dex_dot_vec3f_independent+0x32f>
      3f:      	cmp	r8, 0x9
      43:      	jb	0x69 <dex_dot_vec3f_independent+0x69>
      45:      	lea	rax, [rdx + 4*r8]
      49:      	mov	r9, r8
      4c:      	shl	r9, 0x5
      50:      	add	r9, rcx
      53:      	add	r9, -0x4
      57:      	cmp	rdx, r9
      5a:      	setb	r9b
      5e:      	cmp	rcx, rax
      61:      	setb	al
      64:      	test	r9b, al
      67:      	je	0x70 <dex_dot_vec3f_independent+0x70>
      69:      	xor	eax, eax
      6b:      	jmp	0x265 <dex_dot_vec3f_independent+0x265>
      70:      	mov	eax, r8d
      73:      	and	eax, 0x7
      76:      	mov	r9d, 0x8
      7c:      	cmovne	r9, rax
      80:      	mov	rax, r8
      83:      	sub	rax, r9
      86:      	xor	r9d, r9d
      89:      	mov	r10, rcx
      8c:      	nop	dword ptr [rax]
      90:      	vmovups	ymm0, ymmword ptr [r10 + 0x60]
      96:      	vmovups	ymm1, ymmword ptr [r10 + 0x40]
      9c:      	vmovups	xmm7, xmmword ptr [r10 + 0xa0]
      a5:      	vmovups	xmm8, xmmword ptr [r10 + 0x80]
      ae:      	vunpcklps	xmm2, xmm8, xmm7 # xmm2 = xmm8[0],xmm7[0],xmm8[1],xmm7[1]
      b2:      	vinsertf128	ymm2, ymm0, xmm2, 0x1
      b8:      	vmovups	xmm4, xmmword ptr [r10 + 0xc0]
      c1:      	vmovups	xmm9, xmmword ptr [r10 + 0xe0]
      ca:      	vmovlhps	xmm3, xmm9, xmm4        # xmm3 = xmm9[0],xmm4[0]
      ce:      	vshufps	xmm3, xmm3, xmm3, 0x24  # xmm3 = xmm3[0,1,2,0]
      d3:      	vinsertf128	ymm3, ymm0, xmm3, 0x1
      d9:      	vblendps	ymm2, ymm2, ymm3, 0xc0  # ymm2 = ymm2[0,1,2,3,4,5],ymm3[6,7]
      df:      	vmovups	xmm10, xmmword ptr [r10]
      e4:      	vmovups	xmm11, xmmword ptr [r10 + 0x20]
      ea:      	vmovups	xmm12, xmmword ptr [r10 + 0x40]
      f0:      	vmovups	xmm13, xmmword ptr [r10 + 0x60]
      f6:      	vmovlhps	xmm3, xmm13, xmm12      # xmm3 = xmm13[0],xmm12[0]
      fb:      	vunpcklps	xmm5, xmm10, xmm11 # xmm5 = xmm10[0],xmm11[0],xmm10[1],xmm11[1]
     100:      	vshufps	xmm3, xmm5, xmm3, 0x24  # xmm3 = xmm5[0,1],xmm3[2,0]
     105:      	vblendps	ymm6, ymm2, ymm3, 0xf   # ymm6 = ymm3[0,1,2,3],ymm2[4,5,6,7]
     10b:      	vunpcklps	xmm2, xmm4, xmm9 # xmm2 = xmm4[0],xmm9[0],xmm4[1],xmm9[1]
     110:      	vinsertf128	ymm2, ymm0, xmm2, 0x1
     116:      	vinsertps	xmm3, xmm7, xmm8, 0x4c # xmm3 = xmm8[1],xmm7[1],zero,zero
     11c:      	vinsertf128	ymm3, ymm0, xmm3, 0x1
     122:      	vblendps	ymm3, ymm3, ymm2, 0xc0  # ymm3 = ymm3[0,1,2,3,4,5],ymm2[6,7]
     128:      	vunpcklps	xmm2, xmm12, xmm13 # xmm2 = xmm12[0],xmm13[0],xmm12[1],xmm13[1]
     12d:      	vinsertps	xmm5, xmm11, xmm10, 0x4c # xmm5 = xmm10[1],xmm11[1],zero,zero
     133:      	vblendps	xmm5, xmm2, xmm5, 0x3   # xmm5 = xmm5[0,1],xmm2[2,3]
     139:      	vmovups	ymm2, ymmword ptr [r10 + 0x20]
     13f:      	vblendps	ymm5, ymm3, ymm5, 0xf   # ymm5 = ymm5[0,1,2,3],ymm3[4,5,6,7]
     145:      	vmovups	ymm3, ymmword ptr [r10]
     14a:      	vinsertps	xmm9, xmm4, xmm9, 0xb3 # xmm9 = zero,zero,xmm4[2],xmm9[2]
     150:      	vmovups	ymm4, ymmword ptr [r10 + 0xa0]
     159:      	vunpckhps	xmm7, xmm8, xmm7 # xmm7 = xmm8[2],xmm7[2],xmm8[3],xmm7[3]
     15d:      	vmovups	ymm8, ymmword ptr [r10 + 0x80]
     166:      	vinsertf128	ymm9, ymm0, xmm9, 0x1
     16c:      	vinsertf128	ymm7, ymm0, xmm7, 0x1
     172:      	vblendps	ymm7, ymm7, ymm9, 0xc0  # ymm7 = ymm7[0,1,2,3,4,5],ymm9[6,7]
     178:      	vmovups	ymm9, ymmword ptr [r10 + 0xc0]
     181:      	vinsertps	xmm12, xmm12, xmm13, 0xb3 # xmm12 = zero,zero,xmm12[2],xmm13[2]
     187:      	vmovups	ymm13, ymmword ptr [r10 + 0xe0]
     190:      	vunpckhps	xmm10, xmm10, xmm11 # xmm10 = xmm10[2],xmm11[2],xmm10[3],xmm11[3]
     195:      	vblendps	xmm10, xmm12, xmm10, 0x3 # xmm10 = xmm10[0,1],xmm12[2,3]
     19b:      	vblendps	ymm7, ymm7, ymm10, 0xf  # ymm7 = ymm10[0,1,2,3],ymm7[4,5,6,7]
     1a1:      	vunpcklpd	ymm10, ymm13, ymm9 # ymm10 = ymm13[0],ymm9[0],ymm13[2],ymm9[2]
     1a6:      	vunpcklps	ymm11, ymm8, ymm4 # ymm11 = ymm8[0],ymm4[0],ymm8[1],ymm4[1],ymm8[4],ymm4[4],ymm8[5],ymm4[5]
     1aa:      	vshufps	ymm10, ymm11, ymm10, 0x24 # ymm10 = ymm11[0,1],ymm10[2,0],ymm11[4,5],ymm10[6,4]
     1b0:      	vunpcklps	ymm11, ymm3, ymm2 # ymm11 = ymm3[0],ymm2[0],ymm3[1],ymm2[1],ymm3[4],ymm2[4],ymm3[5],ymm2[5]
     1b4:      	vextractf128	xmm11, ymm11, 0x1
     1ba:      	vunpcklps	ymm12, ymm1, ymm0 # ymm12 = ymm1[0],ymm0[0],ymm1[1],ymm0[1],ymm1[4],ymm0[4],ymm1[5],ymm0[5]
     1be:      	vpermpd	ymm12, ymm12, 0xaa      # ymm12 = ymm12[2,2,2,2]
     1c4:      	vblendps	xmm11, xmm12, xmm11, 0x3 # xmm11 = xmm11[0,1],xmm12[2,3]
     1ca:      	vblendps	ymm10, ymm10, ymm11, 0xf # ymm10 = ymm11[0,1,2,3],ymm10[4,5,6,7]
     1d0:      	vmulps	ymm6, ymm10, ymm6
     1d4:      	vunpcklps	ymm10, ymm9, ymm13 # ymm10 = ymm9[0],ymm13[0],ymm9[1],ymm13[1],ymm9[4],ymm13[4],ymm9[5],ymm13[5]
     1d9:      	vshufps	ymm11, ymm4, ymm8, 0x11 # ymm11 = ymm4[1,0],ymm8[1,0],ymm4[5,4],ymm8[5,4]
     1df:      	vshufps	ymm10, ymm11, ymm10, 0xe2 # ymm10 = ymm11[2,0],ymm10[2,3],ymm11[6,4],ymm10[6,7]
     1e5:      	vshufps	ymm11, ymm2, ymm3, 0x11 # ymm11 = ymm2[1,0],ymm3[1,0],ymm2[5,4],ymm3[5,4]
     1ea:      	vextractf128	xmm11, ymm11, 0x1
     1f0:      	vshufps	ymm12, ymm0, ymm1, 0x11 # ymm12 = ymm0[1,0],ymm1[1,0],ymm0[5,4],ymm1[5,4]
     1f5:      	vshufps	ymm12, ymm12, ymm12, 0xe2 # ymm12 = ymm12[2,0,2,3,6,4,6,7]
     1fb:      	vpermpd	ymm12, ymm12, 0xaa      # ymm12 = ymm12[2,2,2,2]
     201:      	vshufps	xmm11, xmm11, xmm12, 0xe2 # xmm11 = xmm11[2,0],xmm12[2,3]
     207:      	vblendps	ymm10, ymm10, ymm11, 0xf # ymm10 = ymm11[0,1,2,3],ymm10[4,5,6,7]
     20d:      	vmulps	ymm5, ymm10, ymm5
     211:      	vaddps	ymm5, ymm6, ymm5
     215:      	vunpckhpd	ymm6, ymm13, ymm9 # ymm6 = ymm13[1],ymm9[1],ymm13[3],ymm9[3]
     21a:      	vunpckhps	ymm4, ymm8, ymm4 # ymm4 = ymm8[2],ymm4[2],ymm8[3],ymm4[3],ymm8[6],ymm4[6],ymm8[7],ymm4[7]
     21e:      	vshufps	ymm4, ymm4, ymm6, 0x24  # ymm4 = ymm4[0,1],ymm6[2,0],ymm4[4,5],ymm6[6,4]
     223:      	vunpckhps	ymm2, ymm3, ymm2 # ymm2 = ymm3[2],ymm2[2],ymm3[3],ymm2[3],ymm3[6],ymm2[6],ymm3[7],ymm2[7]
     227:      	vunpckhps	ymm0, ymm1, ymm0 # ymm0 = ymm1[2],ymm0[2],ymm1[3],ymm0[3],ymm1[6],ymm0[6],ymm1[7],ymm0[7]
     22b:      	vextractf128	xmm1, ymm2, 0x1
     231:      	vpermpd	ymm0, ymm0, 0xaa        # ymm0 = ymm0[2,2,2,2]
     237:      	vblendps	xmm0, xmm0, xmm1, 0x3   # xmm0 = xmm1[0,1],xmm0[2,3]
     23d:      	vblendps	ymm0, ymm4, ymm0, 0xf   # ymm0 = ymm0[0,1,2,3],ymm4[4,5,6,7]
     243:      	vmulps	ymm0, ymm7, ymm0
     247:      	vaddps	ymm0, ymm5, ymm0
     24b:      	vmovups	ymmword ptr [rdx + 4*r9], ymm0
     251:      	add	r9, 0x8
     255:      	add	r10, 0x100
     25c:      	cmp	rax, r9
     25f:      	jne	0x90 <dex_dot_vec3f_independent+0x90>
     265:      	mov	r10d, r8d
     268:      	sub	r10d, eax
     26b:      	lea	r9, [rax + 0x1]
     26f:      	test	r10b, 0x1
     273:      	je	0x2af <dex_dot_vec3f_independent+0x2af>
     275:      	mov	r10, rax
     278:      	shl	r10, 0x5
     27c:      	vmovss	xmm0, dword ptr [rcx + r10]
     282:      	vmulss	xmm0, xmm0, dword ptr [rcx + r10 + 0x10]
     289:      	vmovsd	xmm1, qword ptr [rcx + r10 + 0x4]
     290:      	vmovsd	xmm2, qword ptr [rcx + r10 + 0x14]
     297:      	vmulps	xmm1, xmm1, xmm2
     29b:      	vaddss	xmm0, xmm0, xmm1
     29f:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
     2a3:      	vaddss	xmm0, xmm0, xmm1
     2a7:      	vmovss	dword ptr [rdx + 4*rax], xmm0
     2ac:      	mov	rax, r9
     2af:      	cmp	r8, r9
     2b2:      	je	0x32f <dex_dot_vec3f_independent+0x32f>
     2b4:      	mov	r9, rax
     2b7:      	shl	r9, 0x5
     2bb:      	add	rcx, r9
     2be:      	add	rcx, 0x34
     2c2:      	nop	word ptr cs:[rax + rax]
     2d0:      	vmovss	xmm0, dword ptr [rcx - 0x34]
     2d5:      	vmulss	xmm0, xmm0, dword ptr [rcx - 0x24]
     2da:      	vmovsd	xmm1, qword ptr [rcx - 0x30]
     2df:      	vmovsd	xmm2, qword ptr [rcx - 0x20]
     2e4:      	vmulps	xmm1, xmm1, xmm2
     2e8:      	vaddss	xmm0, xmm0, xmm1
     2ec:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
     2f0:      	vaddss	xmm0, xmm0, xmm1
     2f4:      	vmovss	dword ptr [rdx + 4*rax], xmm0
     2f9:      	vmovss	xmm0, dword ptr [rcx - 0x14]
     2fe:      	vmulss	xmm0, xmm0, dword ptr [rcx - 0x4]
     303:      	vmovsd	xmm1, qword ptr [rcx - 0x10]
     308:      	vmovsd	xmm2, qword ptr [rcx]
     30c:      	vmulps	xmm1, xmm1, xmm2
     310:      	vaddss	xmm0, xmm0, xmm1
     314:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
     318:      	vaddss	xmm0, xmm0, xmm1
     31c:      	vmovss	dword ptr [rdx + 4*rax + 0x4], xmm0
     322:      	add	rax, 0x2
     326:      	add	rcx, 0x40
     32a:      	cmp	r8, rax
     32d:      	jne	0x2d0 <dex_dot_vec3f_independent+0x2d0>
     32f:      	vmovaps	xmm6, xmmword ptr [rsp]
     334:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     33a:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     340:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     346:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     34c:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     352:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     358:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     35e:      	add	rsp, 0x88
     365:      	vzeroupper
     368:      	ret
0000000000000000 <mag_dot_vec3f_independent>:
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
      4b:      	je	0xc8 <mag_dot_vec3f_independent+0xc8>
      4d:      	cmp	r8, 0x8
      51:      	jb	0x75 <mag_dot_vec3f_independent+0x75>
      53:      	lea	rax, [rdx + 4*r8]
      57:      	lea	r9, [r8 + 2*r8]
      5b:      	lea	r9, [rcx + 8*r9]
      5f:      	cmp	rdx, r9
      62:      	setb	r9b
      66:      	cmp	rcx, rax
      69:      	setb	al
      6c:      	test	r9b, al
      6f:      	je	0x114 <mag_dot_vec3f_independent+0x114>
      75:      	xor	eax, eax
      77:      	lea	r9, [rax + 2*rax]
      7b:      	lea	rcx, [rcx + 8*r9]
      7f:      	add	rcx, 0x10
      83:      	vxorps	xmm0, xmm0, xmm0
      87:      	nop	word ptr [rax + rax]
      90:      	vmovss	xmm1, dword ptr [rcx - 0x10]
      95:      	vmulss	xmm1, xmm1, dword ptr [rcx - 0x4]
      9a:      	vaddss	xmm1, xmm1, xmm0
      9e:      	vmovsd	xmm2, qword ptr [rcx - 0xc]
      a3:      	vmovsd	xmm3, qword ptr [rcx]
      a7:      	vmulps	xmm2, xmm2, xmm3
      ab:      	vaddss	xmm1, xmm1, xmm2
      af:      	vmovshdup	xmm2, xmm2      # xmm2 = xmm2[1,1,3,3]
      b3:      	vaddss	xmm1, xmm1, xmm2
      b7:      	vmovss	dword ptr [rdx + 4*rax], xmm1
      bc:      	inc	rax
      bf:      	add	rcx, 0x18
      c3:      	cmp	r8, rax
      c6:      	jne	0x90 <mag_dot_vec3f_independent+0x90>
      c8:      	vmovaps	xmm6, xmmword ptr [rsp]
      cd:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      d3:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      d9:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      df:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      e5:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
      eb:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
      f1:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
      f7:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     100:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     109:      	add	rsp, 0xa8
     110:      	vzeroupper
     113:      	ret
     114:      	mov	rax, r8
     117:      	and	rax, -0x8
     11b:      	xor	r9d, r9d
     11e:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x127 <mag_dot_vec3f_independent+0x127>
		0000000000000123:  IMAGE_REL_AMD64_REL32	__real@0000000200000004
     127:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x130 <mag_dot_vec3f_independent+0x130>
		000000000000012c:  IMAGE_REL_AMD64_REL32	__real@0000000300000005
     130:      	vbroadcastf128	ymm4, xmmword ptr [rip] # ymm4 = mem[0,1,0,1]
                                                # 0x139 <mag_dot_vec3f_independent+0x139>
		0000000000000135:  IMAGE_REL_AMD64_REL32	__xmm@00000006000000000000000200000000
     139:      	vbroadcastf128	ymm5, xmmword ptr [rip] # ymm5 = mem[0,1,0,1]
                                                # 0x142 <mag_dot_vec3f_independent+0x142>
		000000000000013e:  IMAGE_REL_AMD64_REL32	__xmm@00000007000000010000000300000000
     142:      	vxorps	xmm6, xmm6, xmm6
     146:      	mov	r10, rcx
     149:      	nop	dword ptr [rax]
     150:      	vmovups	ymm8, ymmword ptr [r10 + 0x80]
     159:      	vmovups	ymm9, ymmword ptr [r10 + 0xa0]
     162:      	vmovups	ymm11, ymmword ptr [r10]
     167:      	vmovups	ymm12, ymmword ptr [r10 + 0x20]
     16d:      	vmovups	ymm10, ymmword ptr [r10 + 0x40]
     173:      	vmovups	ymm7, ymmword ptr [r10 + 0x60]
     179:      	vpermpd	ymm13, ymm7, 0x34       # ymm13 = ymm7[0,1,3,0]
     17f:      	vshufps	ymm13, ymm13, ymm10, 0xa2 # ymm13 = ymm13[2,0],ymm10[2,2],ymm13[6,4],ymm10[6,6]
     185:      	vblendps	ymm14, ymm11, ymm12, 0x30 # ymm14 = ymm11[0,1,2,3],ymm12[4,5],ymm11[6,7]
     18b:      	vmovaps	xmm0, xmmword ptr [rip] # 0x193 <mag_dot_vec3f_independent+0x193>
		000000000000018f:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000040000000600000000
     193:      	vpermps	ymm15, ymm0, ymm14
     198:      	vblendps	ymm13, ymm15, ymm13, 0xf8 # ymm13 = ymm15[0,1,2],ymm13[3,4,5,6,7]
     19e:      	vblendps	ymm15, ymm9, ymm8, 0xf0 # ymm15 = ymm9[0,1,2,3],ymm8[4,5,6,7]
     1a4:      	vpermps	ymm0, ymm1, ymm15
     1a9:      	vblendps	ymm0, ymm13, ymm0, 0xc0 # ymm0 = ymm13[0,1,2,3,4,5],ymm0[6,7]
     1af:      	vmovaps	xmm2, xmmword ptr [rip] # 0x1b7 <mag_dot_vec3f_independent+0x1b7>
		00000000000001b3:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000050000000700000001
     1b7:      	vpermps	ymm13, ymm2, ymm14
     1bc:      	vperm2f128	ymm14, ymm10, ymm7, 0x20 # ymm14 = ymm10[0,1],ymm7[0,1]
     1c2:      	vshufps	ymm14, ymm7, ymm14, 0x13 # ymm14 = ymm7[3,0],ymm14[1,0],ymm7[7,4],ymm14[5,4]
     1c8:      	vshufps	ymm14, ymm14, ymm10, 0xe2 # ymm14 = ymm14[2,0],ymm10[2,3],ymm14[6,4],ymm10[6,7]
     1ce:      	vblendps	ymm13, ymm13, ymm14, 0xf8 # ymm13 = ymm13[0,1,2],ymm14[3,4,5,6,7]
     1d4:      	vpermps	ymm14, ymm3, ymm15
     1d9:      	vblendps	ymm13, ymm13, ymm14, 0xc0 # ymm13 = ymm13[0,1,2,3,4,5],ymm14[6,7]
     1df:      	vblendps	ymm14, ymm10, ymm7, 0xcc # ymm14 = ymm10[0,1],ymm7[2,3],ymm10[4,5],ymm7[6,7]
     1e5:      	vshufps	ymm14, ymm14, ymm14, 0xe2 # ymm14 = ymm14[2,0,2,3,6,4,6,7]
     1eb:      	vpermpd	ymm14, ymm14, 0xc8      # ymm14 = ymm14[0,2,0,3]
     1f1:      	vshufps	ymm15, ymm11, ymm12, 0x2 # ymm15 = ymm11[2,0],ymm12[0,0],ymm11[6,4],ymm12[4,4]
     1f7:      	vshufps	ymm15, ymm15, ymm12, 0xe8 # ymm15 = ymm15[0,2],ymm12[2,3],ymm15[4,6],ymm12[6,7]
     1fd:      	vpermpd	ymm15, ymm15, 0xec      # ymm15 = ymm15[0,3,2,3]
     203:      	vblendps	ymm14, ymm15, ymm14, 0xf8 # ymm14 = ymm15[0,1,2],ymm14[3,4,5,6,7]
     209:      	vblendps	ymm15, ymm9, ymm8, 0xcc # ymm15 = ymm9[0,1],ymm8[2,3],ymm9[4,5],ymm8[6,7]
     20f:      	vshufps	ymm15, ymm8, ymm15, 0x20 # ymm15 = ymm8[0,0],ymm15[2,0],ymm8[4,4],ymm15[6,4]
     215:      	vpermpd	ymm15, ymm15, 0xc4      # ymm15 = ymm15[0,1,0,3]
     21b:      	vblendps	ymm14, ymm14, ymm15, 0xe0 # ymm14 = ymm14[0,1,2,3,4],ymm15[5,6,7]
     221:      	vshufps	ymm15, ymm10, ymm7, 0x31 # ymm15 = ymm10[1,0],ymm7[3,0],ymm10[5,4],ymm7[7,4]
     226:      	vshufps	ymm15, ymm15, ymm15, 0xe2 # ymm15 = ymm15[2,0,2,3,6,4,6,7]
     22c:      	vpermpd	ymm15, ymm15, 0xc8      # ymm15 = ymm15[0,2,0,3]
     232:      	vshufps	ymm2, ymm11, ymm12, 0x13 # ymm2 = ymm11[3,0],ymm12[1,0],ymm11[7,4],ymm12[5,4]
     238:      	vshufps	ymm2, ymm2, ymm12, 0xf8 # ymm2 = ymm2[0,2],ymm12[3,3],ymm2[4,6],ymm12[7,7]
     23e:      	vpermpd	ymm2, ymm2, 0xec        # ymm2 = ymm2[0,3,2,3]
     244:      	vblendps	ymm2, ymm2, ymm15, 0xf8 # ymm2 = ymm2[0,1,2],ymm15[3,4,5,6,7]
     24a:      	vshufps	ymm15, ymm9, ymm8, 0x31 # ymm15 = ymm9[1,0],ymm8[3,0],ymm9[5,4],ymm8[7,4]
     250:      	vshufps	ymm15, ymm8, ymm15, 0x24 # ymm15 = ymm8[0,1],ymm15[2,0],ymm8[4,5],ymm15[6,4]
     256:      	vpermpd	ymm15, ymm15, 0xc4      # ymm15 = ymm15[0,1,0,3]
     25c:      	vblendps	ymm2, ymm2, ymm15, 0xe0 # ymm2 = ymm2[0,1,2,3,4],ymm15[5,6,7]
     262:      	vmulps	ymm0, ymm0, ymm2
     266:      	vblendps	ymm2, ymm12, ymm11, 0xf0 # ymm2 = ymm12[0,1,2,3],ymm11[4,5,6,7]
     26c:      	vpermps	ymm11, ymm1, ymm2
     271:      	vmovupd	xmm12, xmmword ptr [r10 + 0x50]
     277:      	vshufpd	ymm10, ymm12, ymm10, 0x9 # ymm10 = ymm12[1],ymm10[0],ymm12[2],ymm10[3]
     27d:      	vshufps	ymm10, ymm7, ymm10, 0x24 # ymm10 = ymm7[0,1],ymm10[2,0],ymm7[4,5],ymm10[6,4]
     283:      	vblendps	ymm10, ymm10, ymm11, 0x3 # ymm10 = ymm11[0,1],ymm10[2,3,4,5,6,7]
     289:      	vblendps	ymm8, ymm9, ymm8, 0xc   # ymm8 = ymm9[0,1],ymm8[2,3],ymm9[4,5,6,7]
     28f:      	vpermps	ymm9, ymm4, ymm8
     294:      	vblendps	ymm9, ymm10, ymm9, 0xe0 # ymm9 = ymm10[0,1,2,3,4],ymm9[5,6,7]
     29a:      	vmulps	ymm9, ymm13, ymm9
     29f:      	vaddps	ymm0, ymm0, ymm6
     2a3:      	vaddps	ymm0, ymm9, ymm0
     2a7:      	vmovups	xmm9, xmmword ptr [r10 + 0x40]
     2ad:      	vshufps	ymm9, ymm12, ymm9, 0x13 # ymm9 = ymm12[3,0],ymm9[1,0],ymm12[7,4],ymm9[5,4]
     2b3:      	vshufps	ymm7, ymm7, ymm9, 0x25  # ymm7 = ymm7[1,1],ymm9[2,0],ymm7[5,5],ymm9[6,4]
     2b9:      	vpermps	ymm2, ymm3, ymm2
     2be:      	vblendps	ymm2, ymm7, ymm2, 0x3   # ymm2 = ymm2[0,1],ymm7[2,3,4,5,6,7]
     2c4:      	vpermps	ymm7, ymm5, ymm8
     2c9:      	vblendps	ymm2, ymm2, ymm7, 0xe0  # ymm2 = ymm2[0,1,2,3,4],ymm7[5,6,7]
     2cf:      	vmulps	ymm2, ymm14, ymm2
     2d3:      	vaddps	ymm0, ymm0, ymm2
     2d7:      	vmovups	ymmword ptr [rdx + 4*r9], ymm0
     2dd:      	add	r9, 0x8
     2e1:      	add	r10, 0xc0
     2e8:      	cmp	rax, r9
     2eb:      	jne	0x150 <mag_dot_vec3f_independent+0x150>
     2f1:      	cmp	r8, rax
     2f4:      	je	0xc8 <mag_dot_vec3f_independent+0xc8>
     2fa:      	jmp	0x77 <mag_dot_vec3f_independent+0x77>
0000000000000000 <dex_dot_vec3f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec3f_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec3f_dependent+0x31>
       b:      	vmovss	xmm1, dword ptr [rip]   # 0x13 <dex_dot_vec3f_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3d000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xc2 <dex_dot_vec3f_dependent+0xc2>
      1f:      	jmp	0xed <dex_dot_vec3f_dependent+0xed>
      24:      	vmovss	xmm0, dword ptr [rip]   # 0x2c <dex_dot_vec3f_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3e800000
      2c:      	vmovss	dword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x34]
      3c:      	vmovss	xmm0, dword ptr [rip]   # 0x44 <dex_dot_vec3f_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3e800000
      44:      	xor	eax, eax
      46:      	vmovss	xmm1, dword ptr [rip]   # 0x4e <dex_dot_vec3f_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3e000000
      4e:      	nop
      50:      	vmulss	xmm0, xmm0, xmm1
      54:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x34]
      5a:      	vmulss	xmm0, xmm0, dword ptr [r10 - 0x24]
      60:      	vmovsd	xmm2, qword ptr [r10 - 0x30]
      66:      	vmovsd	xmm3, qword ptr [r10 - 0x20]
      6c:      	vmulps	xmm2, xmm2, xmm3
      70:      	vmovsd	xmm3, qword ptr [r10 - 0x10]
      76:      	vmovsd	xmm4, qword ptr [r10]
      7b:      	vmulps	xmm3, xmm3, xmm4
      7f:      	vaddss	xmm0, xmm0, xmm2
      83:      	vmovshdup	xmm2, xmm2      # xmm2 = xmm2[1,1,3,3]
      87:      	vaddss	xmm0, xmm0, xmm2
      8b:      	vmulss	xmm0, xmm0, xmm1
      8f:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x14]
      95:      	vmulss	xmm0, xmm0, dword ptr [r10 - 0x4]
      9b:      	vaddss	xmm0, xmm0, xmm3
      9f:      	vmovshdup	xmm2, xmm3      # xmm2 = xmm3[1,1,3,3]
      a3:      	vaddss	xmm0, xmm0, xmm2
      a7:      	add	rax, 0x2
      ab:      	add	r10, 0x40
      af:      	cmp	r9, rax
      b2:      	jne	0x50 <dex_dot_vec3f_dependent+0x50>
      b4:      	vmulss	xmm1, xmm0, dword ptr [rip] # 0xbc <dex_dot_vec3f_dependent+0xbc>
		00000000000000b8:  IMAGE_REL_AMD64_REL32	__real@3e000000
      bc:      	test	r8b, 0x1
      c0:      	je	0xed <dex_dot_vec3f_dependent+0xed>
      c2:      	shl	rax, 0x5
      c6:      	vaddss	xmm0, xmm1, dword ptr [rcx + rax]
      cb:      	vmulss	xmm0, xmm0, dword ptr [rcx + rax + 0x10]
      d1:      	vmovsd	xmm1, qword ptr [rcx + rax + 0x4]
      d7:      	vmovsd	xmm2, qword ptr [rcx + rax + 0x14]
      dd:      	vmulps	xmm1, xmm1, xmm2
      e1:      	vaddss	xmm0, xmm0, xmm1
      e5:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
      e9:      	vaddss	xmm0, xmm0, xmm1
      ed:      	vmovss	dword ptr [rdx], xmm0
      f1:      	ret
0000000000000000 <mag_dot_vec3f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x59 <mag_dot_vec3f_dependent+0x59>
       5:      	add	rcx, 0x10
       9:      	vmovss	xmm2, dword ptr [rip]   # 0x11 <mag_dot_vec3f_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	vmovss	xmm0, dword ptr [rip]   # 0x19 <mag_dot_vec3f_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e000000
      19:      	vxorps	xmm1, xmm1, xmm1
      1d:      	nop	dword ptr [rax]
      20:      	vmulss	xmm2, xmm2, xmm0
      24:      	vaddss	xmm2, xmm2, dword ptr [rcx - 0x10]
      29:      	vmulss	xmm2, xmm2, dword ptr [rcx - 0x4]
      2e:      	vaddss	xmm2, xmm2, xmm1
      32:      	vmovsd	xmm3, qword ptr [rcx - 0xc]
      37:      	vmovsd	xmm4, qword ptr [rcx]
      3b:      	vmulps	xmm3, xmm3, xmm4
      3f:      	vaddss	xmm2, xmm2, xmm3
      43:      	vmovshdup	xmm3, xmm3      # xmm3 = xmm3[1,1,3,3]
      47:      	vaddss	xmm2, xmm2, xmm3
      4b:      	add	rcx, 0x18
      4f:      	dec	r8
      52:      	jne	0x20 <mag_dot_vec3f_dependent+0x20>
      54:      	vmovss	dword ptr [rdx], xmm2
      58:      	ret
      59:      	vmovss	xmm2, dword ptr [rip]   # 0x61 <mag_dot_vec3f_dependent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      61:      	vmovss	dword ptr [rdx], xmm2
      65:      	ret
0000000000000000 <dex_dot_vec3d_independent>:
       0:      	test	r8, r8
       3:      	je	0x219 <dex_dot_vec3d_independent+0x219>
       9:      	cmp	r8, 0x9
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
      35:      	jmp	0x162 <dex_dot_vec3d_independent+0x162>
      3a:      	mov	eax, r8d
      3d:      	and	eax, 0x3
      40:      	mov	r9d, 0x4
      46:      	cmovne	r9, rax
      4a:      	mov	rax, r8
      4d:      	sub	rax, r9
      50:      	lea	r9, [rcx + 0xf0]
      57:      	xor	r10d, r10d
      5a:      	nop	word ptr [rax + rax]
      60:      	vmovsd	xmm0, qword ptr [r9 - 0x70]
      66:      	vmovhpd	xmm0, xmm0, qword ptr [r9 - 0x30] # xmm0 = xmm0[0],mem[0]
      6c:      	vmovsd	xmm1, qword ptr [r9 - 0xf0]
      75:      	vmovsd	xmm2, qword ptr [r9 - 0xe8]
      7e:      	vmovsd	xmm3, qword ptr [r9 - 0xe0]
      87:      	vmovsd	xmm4, qword ptr [r9 - 0xd0]
      90:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0xb0] # xmm1 = xmm1[0],mem[0]
      99:      	vinsertf128	ymm0, ymm1, xmm0, 0x1
      9f:      	vmovsd	xmm1, qword ptr [r9 - 0x50]
      a5:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0x10] # xmm1 = xmm1[0],mem[0]
      ab:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x90] # xmm4 = xmm4[0],mem[0]
      b4:      	vinsertf128	ymm1, ymm4, xmm1, 0x1
      ba:      	vmovsd	xmm4, qword ptr [r9 - 0x68]
      c0:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x28] # xmm4 = xmm4[0],mem[0]
      c6:      	vmulpd	ymm0, ymm0, ymm1
      ca:      	vmovhpd	xmm1, xmm2, qword ptr [r9 - 0xa8] # xmm1 = xmm2[0],mem[0]
      d3:      	vinsertf128	ymm1, ymm1, xmm4, 0x1
      d9:      	vmovsd	xmm2, qword ptr [r9 - 0x48]
      df:      	vmovhpd	xmm2, xmm2, qword ptr [r9 - 0x8] # xmm2 = xmm2[0],mem[0]
      e5:      	vmovsd	xmm4, qword ptr [r9 - 0xc8]
      ee:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x88] # xmm4 = xmm4[0],mem[0]
      f7:      	vinsertf128	ymm2, ymm4, xmm2, 0x1
      fd:      	vmovsd	xmm4, qword ptr [r9 - 0x60]
     103:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x20] # xmm4 = xmm4[0],mem[0]
     109:      	vmovhpd	xmm3, xmm3, qword ptr [r9 - 0xa0] # xmm3 = xmm3[0],mem[0]
     112:      	vmulpd	ymm1, ymm1, ymm2
     116:      	vmovsd	xmm2, qword ptr [r9 - 0x40]
     11c:      	vmovhpd	xmm2, xmm2, qword ptr [r9] # xmm2 = xmm2[0],mem[0]
     121:      	vaddpd	ymm0, ymm0, ymm1
     125:      	vmovsd	xmm1, qword ptr [r9 - 0xc0]
     12e:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0x80] # xmm1 = xmm1[0],mem[0]
     134:      	vinsertf128	ymm3, ymm3, xmm4, 0x1
     13a:      	vinsertf128	ymm1, ymm1, xmm2, 0x1
     140:      	vmulpd	ymm1, ymm3, ymm1
     144:      	vaddpd	ymm0, ymm0, ymm1
     148:      	vmovupd	ymmword ptr [rdx + 8*r10], ymm0
     14e:      	add	r10, 0x4
     152:      	add	r9, 0x100
     159:      	cmp	rax, r10
     15c:      	jne	0x60 <dex_dot_vec3d_independent+0x60>
     162:      	mov	r10d, r8d
     165:      	sub	r10d, eax
     168:      	lea	r9, [rax + 0x1]
     16c:      	test	r10b, 0x1
     170:      	je	0x1a9 <dex_dot_vec3d_independent+0x1a9>
     172:      	mov	r10, rax
     175:      	shl	r10, 0x6
     179:      	vmovsd	xmm0, qword ptr [rcx + r10]
     17f:      	vmulsd	xmm0, xmm0, qword ptr [rcx + r10 + 0x20]
     186:      	vmovupd	xmm1, xmmword ptr [rcx + r10 + 0x8]
     18d:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx + r10 + 0x28]
     194:      	vaddsd	xmm0, xmm0, xmm1
     198:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
     19d:      	vaddsd	xmm0, xmm0, xmm1
     1a1:      	vmovsd	qword ptr [rdx + 8*rax], xmm0
     1a6:      	mov	rax, r9
     1a9:      	cmp	r8, r9
     1ac:      	je	0x219 <dex_dot_vec3d_independent+0x219>
     1ae:      	mov	r9, rax
     1b1:      	shl	r9, 0x6
     1b5:      	add	rcx, r9
     1b8:      	add	rcx, 0x68
     1bc:      	nop	dword ptr [rax]
     1c0:      	vmovsd	xmm0, qword ptr [rcx - 0x68]
     1c5:      	vmulsd	xmm0, xmm0, qword ptr [rcx - 0x48]
     1ca:      	vmovupd	xmm1, xmmword ptr [rcx - 0x60]
     1cf:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx - 0x40]
     1d4:      	vaddsd	xmm0, xmm0, xmm1
     1d8:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
     1dd:      	vaddsd	xmm0, xmm0, xmm1
     1e1:      	vmovsd	qword ptr [rdx + 8*rax], xmm0
     1e6:      	vmovsd	xmm0, qword ptr [rcx - 0x28]
     1eb:      	vmulsd	xmm0, xmm0, qword ptr [rcx - 0x8]
     1f0:      	vmovupd	xmm1, xmmword ptr [rcx - 0x20]
     1f5:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx]
     1f9:      	vaddsd	xmm0, xmm0, xmm1
     1fd:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
     202:      	vaddsd	xmm0, xmm0, xmm1
     206:      	vmovsd	qword ptr [rdx + 8*rax + 0x8], xmm0
     20c:      	add	rax, 0x2
     210:      	sub	rcx, -0x80
     214:      	cmp	r8, rax
     217:      	jne	0x1c0 <dex_dot_vec3d_independent+0x1c0>
     219:      	vzeroupper
     21c:      	ret
0000000000000000 <mag_dot_vec3d_independent>:
       0:      	sub	rsp, 0x58
       4:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
       a:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      10:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      16:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      1c:      	vmovapd	xmmword ptr [rsp], xmm6
      21:      	test	r8, r8
      24:      	je	0xa5 <mag_dot_vec3d_independent+0xa5>
      26:      	cmp	r8, 0x4
      2a:      	jb	0x4d <mag_dot_vec3d_independent+0x4d>
      2c:      	lea	rax, [rdx + 8*r8]
      30:      	lea	r9, [r8 + 2*r8]
      34:      	shl	r9, 0x4
      38:      	add	r9, rcx
      3b:      	cmp	rdx, r9
      3e:      	setb	r9b
      42:      	cmp	rcx, rax
      45:      	setb	al
      48:      	test	r9b, al
      4b:      	je	0xca <mag_dot_vec3d_independent+0xca>
      4d:      	xor	eax, eax
      4f:      	lea	r9, [rax + 2*rax]
      53:      	shl	r9, 0x4
      57:      	add	rcx, r9
      5a:      	add	rcx, 0x20
      5e:      	vxorpd	xmm0, xmm0, xmm0
      62:      	nop	word ptr cs:[rax + rax]
      70:      	vmovsd	xmm1, qword ptr [rcx - 0x20]
      75:      	vmulsd	xmm1, xmm1, qword ptr [rcx - 0x8]
      7a:      	vmovupd	xmm2, xmmword ptr [rcx - 0x18]
      7f:      	vmulpd	xmm2, xmm2, xmmword ptr [rcx]
      83:      	vaddsd	xmm1, xmm1, xmm0
      87:      	vaddsd	xmm1, xmm1, xmm2
      8b:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      90:      	vaddsd	xmm1, xmm1, xmm2
      94:      	vmovsd	qword ptr [rdx + 8*rax], xmm1
      99:      	inc	rax
      9c:      	add	rcx, 0x30
      a0:      	cmp	r8, rax
      a3:      	jne	0x70 <mag_dot_vec3d_independent+0x70>
      a5:      	vmovaps	xmm6, xmmword ptr [rsp]
      aa:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      b0:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      b6:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      bc:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      c2:      	add	rsp, 0x58
      c6:      	vzeroupper
      c9:      	ret
      ca:      	mov	rax, r8
      cd:      	and	rax, -0x4
      d1:      	xor	r9d, r9d
      d4:      	vxorpd	xmm0, xmm0, xmm0
      d8:      	mov	r10, rcx
      db:      	nop	dword ptr [rax + rax]
      e0:      	vmovupd	ymm1, ymmword ptr [r10 + 0xa0]
      e9:      	vmovupd	ymm2, ymmword ptr [r10 + 0x60]
      ef:      	vmovupd	ymm3, ymmword ptr [r10 + 0x80]
      f8:      	vinsertf128	ymm4, ymm0, xmmword ptr [r10 + 0x60], 0x1
      ff:      	vunpcklpd	ymm5, ymm4, ymm3 # ymm5 = ymm4[0],ymm3[0],ymm4[2],ymm3[2]
     103:      	vmovupd	xmm6, xmmword ptr [r10]
     108:      	vmovupd	xmm7, xmmword ptr [r10 + 0x10]
     10e:      	vmovupd	xmm8, xmmword ptr [r10 + 0x20]
     114:      	vmovupd	xmm9, xmmword ptr [r10 + 0x30]
     11a:      	vunpcklpd	xmm10, xmm6, xmm9 # xmm10 = xmm6[0],xmm9[0]
     11f:      	vblendpd	ymm5, ymm10, ymm5, 0xc  # ymm5 = ymm10[0,1],ymm5[2,3]
     125:      	vunpckhpd	ymm3, ymm4, ymm3 # ymm3 = ymm4[1],ymm3[1],ymm4[3],ymm3[3]
     129:      	vunpckhpd	xmm4, xmm6, xmm9 # xmm4 = xmm6[1],xmm9[1]
     12e:      	vblendpd	ymm3, ymm4, ymm3, 0xc   # ymm3 = ymm4[0,1],ymm3[2,3]
     134:      	vinsertf128	ymm4, ymm0, xmmword ptr [r10 + 0xa0], 0x1
     13e:      	vunpcklpd	ymm6, ymm2, ymm4 # ymm6 = ymm2[0],ymm4[0],ymm2[2],ymm4[2]
     142:      	vmovupd	xmm9, xmmword ptr [r10 + 0x40]
     148:      	vunpcklpd	xmm10, xmm7, xmm9 # xmm10 = xmm7[0],xmm9[0]
     14d:      	vblendpd	ymm6, ymm10, ymm6, 0xc  # ymm6 = ymm10[0,1],ymm6[2,3]
     153:      	vunpckhpd	ymm2, ymm2, ymm4 # ymm2 = ymm2[1],ymm4[1],ymm2[3],ymm4[3]
     157:      	vunpckhpd	xmm4, xmm7, xmm9 # xmm4 = xmm7[1],xmm9[1]
     15c:      	vblendpd	ymm2, ymm4, ymm2, 0xc   # ymm2 = ymm4[0,1],ymm2[2,3]
     162:      	vmulpd	ymm2, ymm5, ymm2
     166:      	vinsertf128	ymm4, ymm0, xmmword ptr [r10 + 0x80], 0x1
     170:      	vaddpd	ymm2, ymm2, ymm0
     174:      	vunpcklpd	ymm5, ymm4, ymm1 # ymm5 = ymm4[0],ymm1[0],ymm4[2],ymm1[2]
     178:      	vmovupd	xmm7, xmmword ptr [r10 + 0x50]
     17e:      	vunpcklpd	xmm9, xmm8, xmm7 # xmm9 = xmm8[0],xmm7[0]
     182:      	vblendpd	ymm5, ymm9, ymm5, 0xc   # ymm5 = ymm9[0,1],ymm5[2,3]
     188:      	vmulpd	ymm3, ymm3, ymm5
     18c:      	vaddpd	ymm2, ymm2, ymm3
     190:      	vunpckhpd	ymm1, ymm4, ymm1 # ymm1 = ymm4[1],ymm1[1],ymm4[3],ymm1[3]
     194:      	vunpckhpd	xmm3, xmm8, xmm7 # xmm3 = xmm8[1],xmm7[1]
     198:      	vblendpd	ymm1, ymm3, ymm1, 0xc   # ymm1 = ymm3[0,1],ymm1[2,3]
     19e:      	vmulpd	ymm1, ymm6, ymm1
     1a2:      	vaddpd	ymm1, ymm2, ymm1
     1a6:      	vmovupd	ymmword ptr [rdx + 8*r9], ymm1
     1ac:      	add	r9, 0x4
     1b0:      	add	r10, 0xc0
     1b7:      	cmp	rax, r9
     1ba:      	jne	0xe0 <mag_dot_vec3d_independent+0xe0>
     1c0:      	cmp	r8, rax
     1c3:      	je	0xa5 <mag_dot_vec3d_independent+0xa5>
     1c9:      	jmp	0x4f <mag_dot_vec3d_independent+0x4f>
0000000000000000 <dex_dot_vec3d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec3d_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec3d_dependent+0x31>
       b:      	vmovsd	xmm1, qword ptr [rip]   # 0x13 <dex_dot_vec3d_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xbc <dex_dot_vec3d_dependent+0xbc>
      1f:      	jmp	0xe4 <dex_dot_vec3d_dependent+0xe4>
      24:      	vmovsd	xmm0, qword ptr [rip]   # 0x2c <dex_dot_vec3d_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      2c:      	vmovsd	qword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x68]
      3c:      	vmovsd	xmm0, qword ptr [rip]   # 0x44 <dex_dot_vec3d_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      44:      	xor	eax, eax
      46:      	vmovsd	xmm1, qword ptr [rip]   # 0x4e <dex_dot_vec3d_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      4e:      	nop
      50:      	vmulsd	xmm0, xmm0, xmm1
      54:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x68]
      5a:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x48]
      60:      	vmovupd	xmm2, xmmword ptr [r10 - 0x60]
      66:      	vmovupd	xmm3, xmmword ptr [r10 - 0x20]
      6c:      	vmulpd	xmm2, xmm2, xmmword ptr [r10 - 0x40]
      72:      	vaddsd	xmm0, xmm0, xmm2
      76:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      7b:      	vaddsd	xmm0, xmm0, xmm2
      7f:      	vmulsd	xmm0, xmm0, xmm1
      83:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x28]
      89:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x8]
      8f:      	vmulpd	xmm2, xmm3, xmmword ptr [r10]
      94:      	vaddsd	xmm0, xmm0, xmm2
      98:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      9d:      	vaddsd	xmm0, xmm0, xmm2
      a1:      	add	rax, 0x2
      a5:      	sub	r10, -0x80
      a9:      	cmp	r9, rax
      ac:      	jne	0x50 <dex_dot_vec3d_dependent+0x50>
      ae:      	vmulsd	xmm1, xmm0, qword ptr [rip] # 0xb6 <dex_dot_vec3d_dependent+0xb6>
		00000000000000b2:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      b6:      	test	r8b, 0x1
      ba:      	je	0xe4 <dex_dot_vec3d_dependent+0xe4>
      bc:      	shl	rax, 0x6
      c0:      	vaddsd	xmm0, xmm1, qword ptr [rcx + rax]
      c5:      	vmulsd	xmm0, xmm0, qword ptr [rcx + rax + 0x20]
      cb:      	vmovupd	xmm1, xmmword ptr [rcx + rax + 0x8]
      d1:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx + rax + 0x28]
      d7:      	vaddsd	xmm0, xmm0, xmm1
      db:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
      e0:      	vaddsd	xmm0, xmm0, xmm1
      e4:      	vmovsd	qword ptr [rdx], xmm0
      e8:      	ret
0000000000000000 <mag_dot_vec3d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x56 <mag_dot_vec3d_dependent+0x56>
       5:      	add	rcx, 0x20
       9:      	vmovsd	xmm2, qword ptr [rip]   # 0x11 <mag_dot_vec3d_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      11:      	vmovsd	xmm0, qword ptr [rip]   # 0x19 <mag_dot_vec3d_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      19:      	vxorpd	xmm1, xmm1, xmm1
      1d:      	nop	dword ptr [rax]
      20:      	vmulsd	xmm2, xmm2, xmm0
      24:      	vaddsd	xmm2, xmm2, qword ptr [rcx - 0x20]
      29:      	vmulsd	xmm2, xmm2, qword ptr [rcx - 0x8]
      2e:      	vaddsd	xmm2, xmm2, xmm1
      32:      	vmovupd	xmm3, xmmword ptr [rcx - 0x18]
      37:      	vmulpd	xmm3, xmm3, xmmword ptr [rcx]
      3b:      	vaddsd	xmm2, xmm2, xmm3
      3f:      	vshufpd	xmm3, xmm3, xmm3, 0x1   # xmm3 = xmm3[1,0]
      44:      	vaddsd	xmm2, xmm2, xmm3
      48:      	add	rcx, 0x30
      4c:      	dec	r8
      4f:      	jne	0x20 <mag_dot_vec3d_dependent+0x20>
      51:      	vmovsd	qword ptr [rdx], xmm2
      55:      	ret
      56:      	vmovsd	xmm2, qword ptr [rip]   # 0x5e <mag_dot_vec3d_dependent+0x5e>
		000000000000005a:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      5e:      	vmovsd	qword ptr [rdx], xmm2
      62:      	ret
0000000000000000 <dex_dot_vec3fpc_independent>:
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
      4b:      	je	0x31d <dex_dot_vec3fpc_independent+0x31d>
      51:      	cmp	r8, 0x8
      55:      	jb	0x79 <dex_dot_vec3fpc_independent+0x79>
      57:      	lea	rax, [rdx + 4*r8]
      5b:      	lea	r9, [r8 + 2*r8]
      5f:      	lea	r9, [rcx + 8*r9]
      63:      	cmp	rdx, r9
      66:      	setb	r9b
      6a:      	cmp	rcx, rax
      6d:      	setb	al
      70:      	test	r9b, al
      73:      	je	0x144 <dex_dot_vec3fpc_independent+0x144>
      79:      	xor	eax, eax
      7b:      	mov	r9, rax
      7e:      	or	r9, 0x1
      82:      	test	r8b, 0x1
      86:      	je	0xbf <dex_dot_vec3fpc_independent+0xbf>
      88:      	lea	r10, [rax + 2*rax]
      8c:      	vmovss	xmm0, dword ptr [rcx + 8*r10]
      92:      	vmulss	xmm0, xmm0, dword ptr [rcx + 8*r10 + 0xc]
      99:      	vmovsd	xmm1, qword ptr [rcx + 8*r10 + 0x4]
      a0:      	vmovsd	xmm2, qword ptr [rcx + 8*r10 + 0x10]
      a7:      	vmulps	xmm1, xmm1, xmm2
      ab:      	vaddss	xmm0, xmm0, xmm1
      af:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
      b3:      	vaddss	xmm0, xmm0, xmm1
      b7:      	vmovss	dword ptr [rdx + 4*rax], xmm0
      bc:      	mov	rax, r9
      bf:      	cmp	r8, r9
      c2:      	je	0x31d <dex_dot_vec3fpc_independent+0x31d>
      c8:      	lea	r9, [rax + 2*rax]
      cc:      	lea	rcx, [rcx + 8*r9]
      d0:      	add	rcx, 0x28
      d4:      	nop	word ptr cs:[rax + rax]
      e0:      	vmovss	xmm0, dword ptr [rcx - 0x28]
      e5:      	vmulss	xmm0, xmm0, dword ptr [rcx - 0x1c]
      ea:      	vmovsd	xmm1, qword ptr [rcx - 0x24]
      ef:      	vmovsd	xmm2, qword ptr [rcx - 0x18]
      f4:      	vmulps	xmm1, xmm1, xmm2
      f8:      	vaddss	xmm0, xmm0, xmm1
      fc:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
     100:      	vaddss	xmm0, xmm0, xmm1
     104:      	vmovss	dword ptr [rdx + 4*rax], xmm0
     109:      	vmovss	xmm0, dword ptr [rcx - 0x10]
     10e:      	vmulss	xmm0, xmm0, dword ptr [rcx - 0x4]
     113:      	vmovsd	xmm1, qword ptr [rcx - 0xc]
     118:      	vmovsd	xmm2, qword ptr [rcx]
     11c:      	vmulps	xmm1, xmm1, xmm2
     120:      	vaddss	xmm0, xmm0, xmm1
     124:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
     128:      	vaddss	xmm0, xmm0, xmm1
     12c:      	vmovss	dword ptr [rdx + 4*rax + 0x4], xmm0
     132:      	add	rax, 0x2
     136:      	add	rcx, 0x30
     13a:      	cmp	r8, rax
     13d:      	jne	0xe0 <dex_dot_vec3fpc_independent+0xe0>
     13f:      	jmp	0x31d <dex_dot_vec3fpc_independent+0x31d>
     144:      	mov	rax, r8
     147:      	and	rax, -0x8
     14b:      	xor	r9d, r9d
     14e:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x157 <dex_dot_vec3fpc_independent+0x157>
		0000000000000153:  IMAGE_REL_AMD64_REL32	__real@0000000200000004
     157:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x160 <dex_dot_vec3fpc_independent+0x160>
		000000000000015c:  IMAGE_REL_AMD64_REL32	__real@0000000300000005
     160:      	vbroadcastf128	ymm3, xmmword ptr [rip] # ymm3 = mem[0,1,0,1]
                                                # 0x169 <dex_dot_vec3fpc_independent+0x169>
		0000000000000165:  IMAGE_REL_AMD64_REL32	__xmm@00000006000000000000000200000000
     169:      	vmovaps	xmm4, xmmword ptr [rip] # 0x171 <dex_dot_vec3fpc_independent+0x171>
		000000000000016d:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000050000000700000001
     171:      	vbroadcastf128	ymm5, xmmword ptr [rip] # ymm5 = mem[0,1,0,1]
                                                # 0x17a <dex_dot_vec3fpc_independent+0x17a>
		0000000000000176:  IMAGE_REL_AMD64_REL32	__xmm@00000007000000010000000300000000
     17a:      	mov	r10, rcx
     17d:      	nop	dword ptr [rax]
     180:      	vmovups	ymm7, ymmword ptr [r10 + 0x80]
     189:      	vmovups	ymm8, ymmword ptr [r10 + 0xa0]
     192:      	vmovups	ymm10, ymmword ptr [r10]
     197:      	vmovups	ymm11, ymmword ptr [r10 + 0x20]
     19d:      	vmovups	ymm9, ymmword ptr [r10 + 0x40]
     1a3:      	vmovups	ymm6, ymmword ptr [r10 + 0x60]
     1a9:      	vpermpd	ymm12, ymm6, 0x34       # ymm12 = ymm6[0,1,3,0]
     1af:      	vshufps	ymm12, ymm12, ymm9, 0xa2 # ymm12 = ymm12[2,0],ymm9[2,2],ymm12[6,4],ymm9[6,6]
     1b5:      	vblendps	ymm13, ymm10, ymm11, 0x30 # ymm13 = ymm10[0,1,2,3],ymm11[4,5],ymm10[6,7]
     1bb:      	vmovaps	xmm0, xmmword ptr [rip] # 0x1c3 <dex_dot_vec3fpc_independent+0x1c3>
		00000000000001bf:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000040000000600000000
     1c3:      	vpermps	ymm14, ymm0, ymm13
     1c8:      	vblendps	ymm12, ymm14, ymm12, 0xf8 # ymm12 = ymm14[0,1,2],ymm12[3,4,5,6,7]
     1ce:      	vblendps	ymm14, ymm8, ymm7, 0xf0 # ymm14 = ymm8[0,1,2,3],ymm7[4,5,6,7]
     1d4:      	vpermps	ymm15, ymm1, ymm14
     1d9:      	vblendps	ymm15, ymm12, ymm15, 0xc0 # ymm15 = ymm12[0,1,2,3,4,5],ymm15[6,7]
     1df:      	vpermps	ymm12, ymm4, ymm13
     1e4:      	vperm2f128	ymm13, ymm9, ymm6, 0x20 # ymm13 = ymm9[0,1],ymm6[0,1]
     1ea:      	vshufps	ymm13, ymm6, ymm13, 0x13 # ymm13 = ymm6[3,0],ymm13[1,0],ymm6[7,4],ymm13[5,4]
     1f0:      	vshufps	ymm13, ymm13, ymm9, 0xe2 # ymm13 = ymm13[2,0],ymm9[2,3],ymm13[6,4],ymm9[6,7]
     1f6:      	vblendps	ymm12, ymm12, ymm13, 0xf8 # ymm12 = ymm12[0,1,2],ymm13[3,4,5,6,7]
     1fc:      	vpermps	ymm13, ymm2, ymm14
     201:      	vblendps	ymm12, ymm12, ymm13, 0xc0 # ymm12 = ymm12[0,1,2,3,4,5],ymm13[6,7]
     207:      	vblendps	ymm13, ymm9, ymm6, 0xcc # ymm13 = ymm9[0,1],ymm6[2,3],ymm9[4,5],ymm6[6,7]
     20d:      	vshufps	ymm13, ymm13, ymm13, 0xe2 # ymm13 = ymm13[2,0,2,3,6,4,6,7]
     213:      	vpermpd	ymm13, ymm13, 0xc8      # ymm13 = ymm13[0,2,0,3]
     219:      	vshufps	ymm14, ymm10, ymm11, 0x2 # ymm14 = ymm10[2,0],ymm11[0,0],ymm10[6,4],ymm11[4,4]
     21f:      	vshufps	ymm14, ymm14, ymm11, 0xe8 # ymm14 = ymm14[0,2],ymm11[2,3],ymm14[4,6],ymm11[6,7]
     225:      	vpermpd	ymm14, ymm14, 0xec      # ymm14 = ymm14[0,3,2,3]
     22b:      	vblendps	ymm13, ymm14, ymm13, 0xf8 # ymm13 = ymm14[0,1,2],ymm13[3,4,5,6,7]
     231:      	vblendps	ymm14, ymm8, ymm7, 0xcc # ymm14 = ymm8[0,1],ymm7[2,3],ymm8[4,5],ymm7[6,7]
     237:      	vshufps	ymm14, ymm7, ymm14, 0x20 # ymm14 = ymm7[0,0],ymm14[2,0],ymm7[4,4],ymm14[6,4]
     23d:      	vpermpd	ymm14, ymm14, 0xc4      # ymm14 = ymm14[0,1,0,3]
     243:      	vblendps	ymm13, ymm13, ymm14, 0xe0 # ymm13 = ymm13[0,1,2,3,4],ymm14[5,6,7]
     249:      	vshufps	ymm14, ymm9, ymm6, 0x31 # ymm14 = ymm9[1,0],ymm6[3,0],ymm9[5,4],ymm6[7,4]
     24e:      	vshufps	ymm14, ymm14, ymm14, 0xe2 # ymm14 = ymm14[2,0,2,3,6,4,6,7]
     254:      	vpermpd	ymm14, ymm14, 0xc8      # ymm14 = ymm14[0,2,0,3]
     25a:      	vshufps	ymm0, ymm10, ymm11, 0x13 # ymm0 = ymm10[3,0],ymm11[1,0],ymm10[7,4],ymm11[5,4]
     260:      	vshufps	ymm0, ymm0, ymm11, 0xf8 # ymm0 = ymm0[0,2],ymm11[3,3],ymm0[4,6],ymm11[7,7]
     266:      	vpermpd	ymm0, ymm0, 0xec        # ymm0 = ymm0[0,3,2,3]
     26c:      	vblendps	ymm0, ymm0, ymm14, 0xf8 # ymm0 = ymm0[0,1,2],ymm14[3,4,5,6,7]
     272:      	vshufps	ymm14, ymm8, ymm7, 0x31 # ymm14 = ymm8[1,0],ymm7[3,0],ymm8[5,4],ymm7[7,4]
     277:      	vshufps	ymm14, ymm7, ymm14, 0x24 # ymm14 = ymm7[0,1],ymm14[2,0],ymm7[4,5],ymm14[6,4]
     27d:      	vpermpd	ymm14, ymm14, 0xc4      # ymm14 = ymm14[0,1,0,3]
     283:      	vblendps	ymm0, ymm0, ymm14, 0xe0 # ymm0 = ymm0[0,1,2,3,4],ymm14[5,6,7]
     289:      	vmulps	ymm0, ymm15, ymm0
     28d:      	vblendps	ymm10, ymm11, ymm10, 0xf0 # ymm10 = ymm11[0,1,2,3],ymm10[4,5,6,7]
     293:      	vpermps	ymm11, ymm1, ymm10
     298:      	vmovupd	xmm14, xmmword ptr [r10 + 0x50]
     29e:      	vshufpd	ymm9, ymm14, ymm9, 0x9  # ymm9 = ymm14[1],ymm9[0],ymm14[2],ymm9[3]
     2a4:      	vshufps	ymm9, ymm6, ymm9, 0x24  # ymm9 = ymm6[0,1],ymm9[2,0],ymm6[4,5],ymm9[6,4]
     2aa:      	vblendps	ymm9, ymm9, ymm11, 0x3  # ymm9 = ymm11[0,1],ymm9[2,3,4,5,6,7]
     2b0:      	vblendps	ymm7, ymm8, ymm7, 0xc   # ymm7 = ymm8[0,1],ymm7[2,3],ymm8[4,5,6,7]
     2b6:      	vpermps	ymm8, ymm3, ymm7
     2bb:      	vblendps	ymm8, ymm9, ymm8, 0xe0  # ymm8 = ymm9[0,1,2,3,4],ymm8[5,6,7]
     2c1:      	vmulps	ymm8, ymm12, ymm8
     2c6:      	vaddps	ymm0, ymm8, ymm0
     2ca:      	vmovups	xmm8, xmmword ptr [r10 + 0x40]
     2d0:      	vshufps	ymm8, ymm14, ymm8, 0x13 # ymm8 = ymm14[3,0],ymm8[1,0],ymm14[7,4],ymm8[5,4]
     2d6:      	vshufps	ymm6, ymm6, ymm8, 0x25  # ymm6 = ymm6[1,1],ymm8[2,0],ymm6[5,5],ymm8[6,4]
     2dc:      	vpermps	ymm8, ymm2, ymm10
     2e1:      	vblendps	ymm6, ymm6, ymm8, 0x3   # ymm6 = ymm8[0,1],ymm6[2,3,4,5,6,7]
     2e7:      	vpermps	ymm7, ymm5, ymm7
     2ec:      	vblendps	ymm6, ymm6, ymm7, 0xe0  # ymm6 = ymm6[0,1,2,3,4],ymm7[5,6,7]
     2f2:      	vmulps	ymm6, ymm13, ymm6
     2f6:      	vaddps	ymm0, ymm0, ymm6
     2fa:      	vmovups	ymmword ptr [rdx + 4*r9], ymm0
     300:      	add	r9, 0x8
     304:      	add	r10, 0xc0
     30b:      	cmp	rax, r9
     30e:      	jne	0x180 <dex_dot_vec3fpc_independent+0x180>
     314:      	cmp	r8, rax
     317:      	jne	0x7b <dex_dot_vec3fpc_independent+0x7b>
     31d:      	vmovaps	xmm6, xmmword ptr [rsp]
     322:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     328:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     32e:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     334:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     33a:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     340:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     346:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     34c:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     355:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     35e:      	add	rsp, 0xa8
     365:      	vzeroupper
     368:      	ret
0000000000000000 <mag_dot_vec3fpc_independent>:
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
      4b:      	je	0xc8 <mag_dot_vec3fpc_independent+0xc8>
      4d:      	cmp	r8, 0x8
      51:      	jb	0x75 <mag_dot_vec3fpc_independent+0x75>
      53:      	lea	rax, [rdx + 4*r8]
      57:      	lea	r9, [r8 + 2*r8]
      5b:      	lea	r9, [rcx + 8*r9]
      5f:      	cmp	rdx, r9
      62:      	setb	r9b
      66:      	cmp	rcx, rax
      69:      	setb	al
      6c:      	test	r9b, al
      6f:      	je	0x114 <mag_dot_vec3fpc_independent+0x114>
      75:      	xor	eax, eax
      77:      	lea	r9, [rax + 2*rax]
      7b:      	lea	rcx, [rcx + 8*r9]
      7f:      	add	rcx, 0x10
      83:      	vxorps	xmm0, xmm0, xmm0
      87:      	nop	word ptr [rax + rax]
      90:      	vmovss	xmm1, dword ptr [rcx - 0x10]
      95:      	vmulss	xmm1, xmm1, dword ptr [rcx - 0x4]
      9a:      	vaddss	xmm1, xmm1, xmm0
      9e:      	vmovsd	xmm2, qword ptr [rcx - 0xc]
      a3:      	vmovsd	xmm3, qword ptr [rcx]
      a7:      	vmulps	xmm2, xmm2, xmm3
      ab:      	vaddss	xmm1, xmm1, xmm2
      af:      	vmovshdup	xmm2, xmm2      # xmm2 = xmm2[1,1,3,3]
      b3:      	vaddss	xmm1, xmm1, xmm2
      b7:      	vmovss	dword ptr [rdx + 4*rax], xmm1
      bc:      	inc	rax
      bf:      	add	rcx, 0x18
      c3:      	cmp	r8, rax
      c6:      	jne	0x90 <mag_dot_vec3fpc_independent+0x90>
      c8:      	vmovaps	xmm6, xmmword ptr [rsp]
      cd:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      d3:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      d9:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      df:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      e5:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
      eb:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
      f1:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
      f7:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     100:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     109:      	add	rsp, 0xa8
     110:      	vzeroupper
     113:      	ret
     114:      	mov	rax, r8
     117:      	and	rax, -0x8
     11b:      	xor	r9d, r9d
     11e:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x127 <mag_dot_vec3fpc_independent+0x127>
		0000000000000123:  IMAGE_REL_AMD64_REL32	__real@0000000200000004
     127:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x130 <mag_dot_vec3fpc_independent+0x130>
		000000000000012c:  IMAGE_REL_AMD64_REL32	__real@0000000300000005
     130:      	vbroadcastf128	ymm4, xmmword ptr [rip] # ymm4 = mem[0,1,0,1]
                                                # 0x139 <mag_dot_vec3fpc_independent+0x139>
		0000000000000135:  IMAGE_REL_AMD64_REL32	__xmm@00000006000000000000000200000000
     139:      	vbroadcastf128	ymm5, xmmword ptr [rip] # ymm5 = mem[0,1,0,1]
                                                # 0x142 <mag_dot_vec3fpc_independent+0x142>
		000000000000013e:  IMAGE_REL_AMD64_REL32	__xmm@00000007000000010000000300000000
     142:      	vxorps	xmm6, xmm6, xmm6
     146:      	mov	r10, rcx
     149:      	nop	dword ptr [rax]
     150:      	vmovups	ymm8, ymmword ptr [r10 + 0x80]
     159:      	vmovups	ymm9, ymmword ptr [r10 + 0xa0]
     162:      	vmovups	ymm11, ymmword ptr [r10]
     167:      	vmovups	ymm12, ymmword ptr [r10 + 0x20]
     16d:      	vmovups	ymm10, ymmword ptr [r10 + 0x40]
     173:      	vmovups	ymm7, ymmword ptr [r10 + 0x60]
     179:      	vpermpd	ymm13, ymm7, 0x34       # ymm13 = ymm7[0,1,3,0]
     17f:      	vshufps	ymm13, ymm13, ymm10, 0xa2 # ymm13 = ymm13[2,0],ymm10[2,2],ymm13[6,4],ymm10[6,6]
     185:      	vblendps	ymm14, ymm11, ymm12, 0x30 # ymm14 = ymm11[0,1,2,3],ymm12[4,5],ymm11[6,7]
     18b:      	vmovaps	xmm0, xmmword ptr [rip] # 0x193 <mag_dot_vec3fpc_independent+0x193>
		000000000000018f:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000040000000600000000
     193:      	vpermps	ymm15, ymm0, ymm14
     198:      	vblendps	ymm13, ymm15, ymm13, 0xf8 # ymm13 = ymm15[0,1,2],ymm13[3,4,5,6,7]
     19e:      	vblendps	ymm15, ymm9, ymm8, 0xf0 # ymm15 = ymm9[0,1,2,3],ymm8[4,5,6,7]
     1a4:      	vpermps	ymm0, ymm1, ymm15
     1a9:      	vblendps	ymm0, ymm13, ymm0, 0xc0 # ymm0 = ymm13[0,1,2,3,4,5],ymm0[6,7]
     1af:      	vmovaps	xmm2, xmmword ptr [rip] # 0x1b7 <mag_dot_vec3fpc_independent+0x1b7>
		00000000000001b3:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000050000000700000001
     1b7:      	vpermps	ymm13, ymm2, ymm14
     1bc:      	vperm2f128	ymm14, ymm10, ymm7, 0x20 # ymm14 = ymm10[0,1],ymm7[0,1]
     1c2:      	vshufps	ymm14, ymm7, ymm14, 0x13 # ymm14 = ymm7[3,0],ymm14[1,0],ymm7[7,4],ymm14[5,4]
     1c8:      	vshufps	ymm14, ymm14, ymm10, 0xe2 # ymm14 = ymm14[2,0],ymm10[2,3],ymm14[6,4],ymm10[6,7]
     1ce:      	vblendps	ymm13, ymm13, ymm14, 0xf8 # ymm13 = ymm13[0,1,2],ymm14[3,4,5,6,7]
     1d4:      	vpermps	ymm14, ymm3, ymm15
     1d9:      	vblendps	ymm13, ymm13, ymm14, 0xc0 # ymm13 = ymm13[0,1,2,3,4,5],ymm14[6,7]
     1df:      	vblendps	ymm14, ymm10, ymm7, 0xcc # ymm14 = ymm10[0,1],ymm7[2,3],ymm10[4,5],ymm7[6,7]
     1e5:      	vshufps	ymm14, ymm14, ymm14, 0xe2 # ymm14 = ymm14[2,0,2,3,6,4,6,7]
     1eb:      	vpermpd	ymm14, ymm14, 0xc8      # ymm14 = ymm14[0,2,0,3]
     1f1:      	vshufps	ymm15, ymm11, ymm12, 0x2 # ymm15 = ymm11[2,0],ymm12[0,0],ymm11[6,4],ymm12[4,4]
     1f7:      	vshufps	ymm15, ymm15, ymm12, 0xe8 # ymm15 = ymm15[0,2],ymm12[2,3],ymm15[4,6],ymm12[6,7]
     1fd:      	vpermpd	ymm15, ymm15, 0xec      # ymm15 = ymm15[0,3,2,3]
     203:      	vblendps	ymm14, ymm15, ymm14, 0xf8 # ymm14 = ymm15[0,1,2],ymm14[3,4,5,6,7]
     209:      	vblendps	ymm15, ymm9, ymm8, 0xcc # ymm15 = ymm9[0,1],ymm8[2,3],ymm9[4,5],ymm8[6,7]
     20f:      	vshufps	ymm15, ymm8, ymm15, 0x20 # ymm15 = ymm8[0,0],ymm15[2,0],ymm8[4,4],ymm15[6,4]
     215:      	vpermpd	ymm15, ymm15, 0xc4      # ymm15 = ymm15[0,1,0,3]
     21b:      	vblendps	ymm14, ymm14, ymm15, 0xe0 # ymm14 = ymm14[0,1,2,3,4],ymm15[5,6,7]
     221:      	vshufps	ymm15, ymm10, ymm7, 0x31 # ymm15 = ymm10[1,0],ymm7[3,0],ymm10[5,4],ymm7[7,4]
     226:      	vshufps	ymm15, ymm15, ymm15, 0xe2 # ymm15 = ymm15[2,0,2,3,6,4,6,7]
     22c:      	vpermpd	ymm15, ymm15, 0xc8      # ymm15 = ymm15[0,2,0,3]
     232:      	vshufps	ymm2, ymm11, ymm12, 0x13 # ymm2 = ymm11[3,0],ymm12[1,0],ymm11[7,4],ymm12[5,4]
     238:      	vshufps	ymm2, ymm2, ymm12, 0xf8 # ymm2 = ymm2[0,2],ymm12[3,3],ymm2[4,6],ymm12[7,7]
     23e:      	vpermpd	ymm2, ymm2, 0xec        # ymm2 = ymm2[0,3,2,3]
     244:      	vblendps	ymm2, ymm2, ymm15, 0xf8 # ymm2 = ymm2[0,1,2],ymm15[3,4,5,6,7]
     24a:      	vshufps	ymm15, ymm9, ymm8, 0x31 # ymm15 = ymm9[1,0],ymm8[3,0],ymm9[5,4],ymm8[7,4]
     250:      	vshufps	ymm15, ymm8, ymm15, 0x24 # ymm15 = ymm8[0,1],ymm15[2,0],ymm8[4,5],ymm15[6,4]
     256:      	vpermpd	ymm15, ymm15, 0xc4      # ymm15 = ymm15[0,1,0,3]
     25c:      	vblendps	ymm2, ymm2, ymm15, 0xe0 # ymm2 = ymm2[0,1,2,3,4],ymm15[5,6,7]
     262:      	vmulps	ymm0, ymm0, ymm2
     266:      	vblendps	ymm2, ymm12, ymm11, 0xf0 # ymm2 = ymm12[0,1,2,3],ymm11[4,5,6,7]
     26c:      	vpermps	ymm11, ymm1, ymm2
     271:      	vmovupd	xmm12, xmmword ptr [r10 + 0x50]
     277:      	vshufpd	ymm10, ymm12, ymm10, 0x9 # ymm10 = ymm12[1],ymm10[0],ymm12[2],ymm10[3]
     27d:      	vshufps	ymm10, ymm7, ymm10, 0x24 # ymm10 = ymm7[0,1],ymm10[2,0],ymm7[4,5],ymm10[6,4]
     283:      	vblendps	ymm10, ymm10, ymm11, 0x3 # ymm10 = ymm11[0,1],ymm10[2,3,4,5,6,7]
     289:      	vblendps	ymm8, ymm9, ymm8, 0xc   # ymm8 = ymm9[0,1],ymm8[2,3],ymm9[4,5,6,7]
     28f:      	vpermps	ymm9, ymm4, ymm8
     294:      	vblendps	ymm9, ymm10, ymm9, 0xe0 # ymm9 = ymm10[0,1,2,3,4],ymm9[5,6,7]
     29a:      	vmulps	ymm9, ymm13, ymm9
     29f:      	vaddps	ymm0, ymm0, ymm6
     2a3:      	vaddps	ymm0, ymm9, ymm0
     2a7:      	vmovups	xmm9, xmmword ptr [r10 + 0x40]
     2ad:      	vshufps	ymm9, ymm12, ymm9, 0x13 # ymm9 = ymm12[3,0],ymm9[1,0],ymm12[7,4],ymm9[5,4]
     2b3:      	vshufps	ymm7, ymm7, ymm9, 0x25  # ymm7 = ymm7[1,1],ymm9[2,0],ymm7[5,5],ymm9[6,4]
     2b9:      	vpermps	ymm2, ymm3, ymm2
     2be:      	vblendps	ymm2, ymm7, ymm2, 0x3   # ymm2 = ymm2[0,1],ymm7[2,3,4,5,6,7]
     2c4:      	vpermps	ymm7, ymm5, ymm8
     2c9:      	vblendps	ymm2, ymm2, ymm7, 0xe0  # ymm2 = ymm2[0,1,2,3,4],ymm7[5,6,7]
     2cf:      	vmulps	ymm2, ymm14, ymm2
     2d3:      	vaddps	ymm0, ymm0, ymm2
     2d7:      	vmovups	ymmword ptr [rdx + 4*r9], ymm0
     2dd:      	add	r9, 0x8
     2e1:      	add	r10, 0xc0
     2e8:      	cmp	rax, r9
     2eb:      	jne	0x150 <mag_dot_vec3fpc_independent+0x150>
     2f1:      	cmp	r8, rax
     2f4:      	je	0xc8 <mag_dot_vec3fpc_independent+0xc8>
     2fa:      	jmp	0x77 <mag_dot_vec3fpc_independent+0x77>
0000000000000000 <dex_dot_vec3fpc_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec3fpc_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec3fpc_dependent+0x31>
       b:      	vmovss	xmm1, dword ptr [rip]   # 0x13 <dex_dot_vec3fpc_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3d000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xc2 <dex_dot_vec3fpc_dependent+0xc2>
      1f:      	jmp	0xed <dex_dot_vec3fpc_dependent+0xed>
      24:      	vmovss	xmm0, dword ptr [rip]   # 0x2c <dex_dot_vec3fpc_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3e800000
      2c:      	vmovss	dword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x28]
      3c:      	vmovss	xmm0, dword ptr [rip]   # 0x44 <dex_dot_vec3fpc_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3e800000
      44:      	xor	eax, eax
      46:      	vmovss	xmm1, dword ptr [rip]   # 0x4e <dex_dot_vec3fpc_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3e000000
      4e:      	nop
      50:      	vmulss	xmm0, xmm0, xmm1
      54:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x28]
      5a:      	vmulss	xmm0, xmm0, dword ptr [r10 - 0x1c]
      60:      	vmovsd	xmm2, qword ptr [r10 - 0x24]
      66:      	vmovsd	xmm3, qword ptr [r10 - 0x18]
      6c:      	vmulps	xmm2, xmm2, xmm3
      70:      	vmovsd	xmm3, qword ptr [r10 - 0xc]
      76:      	vmovsd	xmm4, qword ptr [r10]
      7b:      	vmulps	xmm3, xmm3, xmm4
      7f:      	vaddss	xmm0, xmm0, xmm2
      83:      	vmovshdup	xmm2, xmm2      # xmm2 = xmm2[1,1,3,3]
      87:      	vaddss	xmm0, xmm0, xmm2
      8b:      	vmulss	xmm0, xmm0, xmm1
      8f:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x10]
      95:      	vmulss	xmm0, xmm0, dword ptr [r10 - 0x4]
      9b:      	vaddss	xmm0, xmm0, xmm3
      9f:      	vmovshdup	xmm2, xmm3      # xmm2 = xmm3[1,1,3,3]
      a3:      	vaddss	xmm0, xmm0, xmm2
      a7:      	add	rax, 0x2
      ab:      	add	r10, 0x30
      af:      	cmp	r9, rax
      b2:      	jne	0x50 <dex_dot_vec3fpc_dependent+0x50>
      b4:      	vmulss	xmm1, xmm0, dword ptr [rip] # 0xbc <dex_dot_vec3fpc_dependent+0xbc>
		00000000000000b8:  IMAGE_REL_AMD64_REL32	__real@3e000000
      bc:      	test	r8b, 0x1
      c0:      	je	0xed <dex_dot_vec3fpc_dependent+0xed>
      c2:      	lea	rax, [rax + 2*rax]
      c6:      	vaddss	xmm0, xmm1, dword ptr [rcx + 8*rax]
      cb:      	vmulss	xmm0, xmm0, dword ptr [rcx + 8*rax + 0xc]
      d1:      	vmovsd	xmm1, qword ptr [rcx + 8*rax + 0x4]
      d7:      	vmovsd	xmm2, qword ptr [rcx + 8*rax + 0x10]
      dd:      	vmulps	xmm1, xmm1, xmm2
      e1:      	vaddss	xmm0, xmm0, xmm1
      e5:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
      e9:      	vaddss	xmm0, xmm0, xmm1
      ed:      	vmovss	dword ptr [rdx], xmm0
      f1:      	ret
0000000000000000 <mag_dot_vec3fpc_dependent>:
       0:      	test	r8, r8
       3:      	je	0x59 <mag_dot_vec3fpc_dependent+0x59>
       5:      	add	rcx, 0x10
       9:      	vmovss	xmm2, dword ptr [rip]   # 0x11 <mag_dot_vec3fpc_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	vmovss	xmm0, dword ptr [rip]   # 0x19 <mag_dot_vec3fpc_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e000000
      19:      	vxorps	xmm1, xmm1, xmm1
      1d:      	nop	dword ptr [rax]
      20:      	vmulss	xmm2, xmm2, xmm0
      24:      	vaddss	xmm2, xmm2, dword ptr [rcx - 0x10]
      29:      	vmulss	xmm2, xmm2, dword ptr [rcx - 0x4]
      2e:      	vaddss	xmm2, xmm2, xmm1
      32:      	vmovsd	xmm3, qword ptr [rcx - 0xc]
      37:      	vmovsd	xmm4, qword ptr [rcx]
      3b:      	vmulps	xmm3, xmm3, xmm4
      3f:      	vaddss	xmm2, xmm2, xmm3
      43:      	vmovshdup	xmm3, xmm3      # xmm3 = xmm3[1,1,3,3]
      47:      	vaddss	xmm2, xmm2, xmm3
      4b:      	add	rcx, 0x18
      4f:      	dec	r8
      52:      	jne	0x20 <mag_dot_vec3fpc_dependent+0x20>
      54:      	vmovss	dword ptr [rdx], xmm2
      58:      	ret
      59:      	vmovss	xmm2, dword ptr [rip]   # 0x61 <mag_dot_vec3fpc_dependent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      61:      	vmovss	dword ptr [rdx], xmm2
      65:      	ret
0000000000000000 <dex_dot_vec3dpc_independent>:
       0:      	sub	rsp, 0x48
       4:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
       a:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      10:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      16:      	vmovapd	xmmword ptr [rsp], xmm6
      1b:      	test	r8, r8
      1e:      	je	0x205 <dex_dot_vec3dpc_independent+0x205>
      24:      	cmp	r8, 0x8
      28:      	jb	0x4f <dex_dot_vec3dpc_independent+0x4f>
      2a:      	lea	rax, [rdx + 8*r8]
      2e:      	lea	r9, [r8 + 2*r8]
      32:      	shl	r9, 0x4
      36:      	add	r9, rcx
      39:      	cmp	rdx, r9
      3c:      	setb	r9b
      40:      	cmp	rcx, rax
      43:      	setb	al
      46:      	test	r9b, al
      49:      	je	0x10e <dex_dot_vec3dpc_independent+0x10e>
      4f:      	xor	eax, eax
      51:      	mov	r9, rax
      54:      	or	r9, 0x1
      58:      	test	r8b, 0x1
      5c:      	je	0x96 <dex_dot_vec3dpc_independent+0x96>
      5e:      	lea	r10, [rax + 2*rax]
      62:      	shl	r10, 0x4
      66:      	vmovsd	xmm0, qword ptr [rcx + r10]
      6c:      	vmulsd	xmm0, xmm0, qword ptr [rcx + r10 + 0x18]
      73:      	vmovupd	xmm1, xmmword ptr [rcx + r10 + 0x8]
      7a:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx + r10 + 0x20]
      81:      	vaddsd	xmm0, xmm0, xmm1
      85:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
      8a:      	vaddsd	xmm0, xmm0, xmm1
      8e:      	vmovsd	qword ptr [rdx + 8*rax], xmm0
      93:      	mov	rax, r9
      96:      	cmp	r8, r9
      99:      	je	0x205 <dex_dot_vec3dpc_independent+0x205>
      9f:      	lea	r9, [rax + 2*rax]
      a3:      	shl	r9, 0x4
      a7:      	add	rcx, r9
      aa:      	add	rcx, 0x50
      ae:      	nop
      b0:      	vmovsd	xmm0, qword ptr [rcx - 0x50]
      b5:      	vmulsd	xmm0, xmm0, qword ptr [rcx - 0x38]
      ba:      	vmovupd	xmm1, xmmword ptr [rcx - 0x48]
      bf:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx - 0x30]
      c4:      	vaddsd	xmm0, xmm0, xmm1
      c8:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
      cd:      	vaddsd	xmm0, xmm0, xmm1
      d1:      	vmovsd	qword ptr [rdx + 8*rax], xmm0
      d6:      	vmovsd	xmm0, qword ptr [rcx - 0x20]
      db:      	vmulsd	xmm0, xmm0, qword ptr [rcx - 0x8]
      e0:      	vmovupd	xmm1, xmmword ptr [rcx - 0x18]
      e5:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx]
      e9:      	vaddsd	xmm0, xmm0, xmm1
      ed:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
      f2:      	vaddsd	xmm0, xmm0, xmm1
      f6:      	vmovsd	qword ptr [rdx + 8*rax + 0x8], xmm0
      fc:      	add	rax, 0x2
     100:      	add	rcx, 0x60
     104:      	cmp	r8, rax
     107:      	jne	0xb0 <dex_dot_vec3dpc_independent+0xb0>
     109:      	jmp	0x205 <dex_dot_vec3dpc_independent+0x205>
     10e:      	mov	rax, r8
     111:      	and	rax, -0x4
     115:      	xor	r9d, r9d
     118:      	mov	r10, rcx
     11b:      	nop	dword ptr [rax + rax]
     120:      	vmovupd	ymm0, ymmword ptr [r10 + 0xa0]
     129:      	vmovupd	ymm1, ymmword ptr [r10 + 0x60]
     12f:      	vmovupd	ymm2, ymmword ptr [r10 + 0x80]
     138:      	vinsertf128	ymm3, ymm0, xmmword ptr [r10 + 0x60], 0x1
     13f:      	vunpcklpd	ymm4, ymm3, ymm2 # ymm4 = ymm3[0],ymm2[0],ymm3[2],ymm2[2]
     143:      	vmovupd	xmm5, xmmword ptr [r10]
     148:      	vmovupd	xmm6, xmmword ptr [r10 + 0x10]
     14e:      	vmovupd	xmm7, xmmword ptr [r10 + 0x20]
     154:      	vmovupd	xmm8, xmmword ptr [r10 + 0x30]
     15a:      	vunpcklpd	xmm9, xmm5, xmm8 # xmm9 = xmm5[0],xmm8[0]
     15f:      	vblendpd	ymm4, ymm9, ymm4, 0xc   # ymm4 = ymm9[0,1],ymm4[2,3]
     165:      	vunpckhpd	ymm2, ymm3, ymm2 # ymm2 = ymm3[1],ymm2[1],ymm3[3],ymm2[3]
     169:      	vunpckhpd	xmm3, xmm5, xmm8 # xmm3 = xmm5[1],xmm8[1]
     16e:      	vblendpd	ymm2, ymm3, ymm2, 0xc   # ymm2 = ymm3[0,1],ymm2[2,3]
     174:      	vinsertf128	ymm3, ymm0, xmmword ptr [r10 + 0xa0], 0x1
     17e:      	vunpcklpd	ymm5, ymm1, ymm3 # ymm5 = ymm1[0],ymm3[0],ymm1[2],ymm3[2]
     182:      	vmovupd	xmm8, xmmword ptr [r10 + 0x40]
     188:      	vunpcklpd	xmm9, xmm6, xmm8 # xmm9 = xmm6[0],xmm8[0]
     18d:      	vblendpd	ymm5, ymm9, ymm5, 0xc   # ymm5 = ymm9[0,1],ymm5[2,3]
     193:      	vunpckhpd	ymm1, ymm1, ymm3 # ymm1 = ymm1[1],ymm3[1],ymm1[3],ymm3[3]
     197:      	vunpckhpd	xmm3, xmm6, xmm8 # xmm3 = xmm6[1],xmm8[1]
     19c:      	vblendpd	ymm1, ymm3, ymm1, 0xc   # ymm1 = ymm3[0,1],ymm1[2,3]
     1a2:      	vinsertf128	ymm3, ymm0, xmmword ptr [r10 + 0x80], 0x1
     1ac:      	vmulpd	ymm1, ymm4, ymm1
     1b0:      	vunpcklpd	ymm4, ymm3, ymm0 # ymm4 = ymm3[0],ymm0[0],ymm3[2],ymm0[2]
     1b4:      	vmovupd	xmm6, xmmword ptr [r10 + 0x50]
     1ba:      	vunpcklpd	xmm8, xmm7, xmm6 # xmm8 = xmm7[0],xmm6[0]
     1be:      	vblendpd	ymm4, ymm8, ymm4, 0xc   # ymm4 = ymm8[0,1],ymm4[2,3]
     1c4:      	vmulpd	ymm2, ymm2, ymm4
     1c8:      	vaddpd	ymm1, ymm1, ymm2
     1cc:      	vunpckhpd	ymm0, ymm3, ymm0 # ymm0 = ymm3[1],ymm0[1],ymm3[3],ymm0[3]
     1d0:      	vunpckhpd	xmm2, xmm7, xmm6 # xmm2 = xmm7[1],xmm6[1]
     1d4:      	vblendpd	ymm0, ymm2, ymm0, 0xc   # ymm0 = ymm2[0,1],ymm0[2,3]
     1da:      	vmulpd	ymm0, ymm5, ymm0
     1de:      	vaddpd	ymm0, ymm1, ymm0
     1e2:      	vmovupd	ymmword ptr [rdx + 8*r9], ymm0
     1e8:      	add	r9, 0x4
     1ec:      	add	r10, 0xc0
     1f3:      	cmp	rax, r9
     1f6:      	jne	0x120 <dex_dot_vec3dpc_independent+0x120>
     1fc:      	cmp	r8, rax
     1ff:      	jne	0x51 <dex_dot_vec3dpc_independent+0x51>
     205:      	vmovaps	xmm6, xmmword ptr [rsp]
     20a:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     210:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     216:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     21c:      	add	rsp, 0x48
     220:      	vzeroupper
     223:      	ret
0000000000000000 <mag_dot_vec3dpc_independent>:
       0:      	sub	rsp, 0x58
       4:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
       a:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      10:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      16:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      1c:      	vmovapd	xmmword ptr [rsp], xmm6
      21:      	test	r8, r8
      24:      	je	0xa5 <mag_dot_vec3dpc_independent+0xa5>
      26:      	cmp	r8, 0x4
      2a:      	jb	0x4d <mag_dot_vec3dpc_independent+0x4d>
      2c:      	lea	rax, [rdx + 8*r8]
      30:      	lea	r9, [r8 + 2*r8]
      34:      	shl	r9, 0x4
      38:      	add	r9, rcx
      3b:      	cmp	rdx, r9
      3e:      	setb	r9b
      42:      	cmp	rcx, rax
      45:      	setb	al
      48:      	test	r9b, al
      4b:      	je	0xca <mag_dot_vec3dpc_independent+0xca>
      4d:      	xor	eax, eax
      4f:      	lea	r9, [rax + 2*rax]
      53:      	shl	r9, 0x4
      57:      	add	rcx, r9
      5a:      	add	rcx, 0x20
      5e:      	vxorpd	xmm0, xmm0, xmm0
      62:      	nop	word ptr cs:[rax + rax]
      70:      	vmovsd	xmm1, qword ptr [rcx - 0x20]
      75:      	vmulsd	xmm1, xmm1, qword ptr [rcx - 0x8]
      7a:      	vmovupd	xmm2, xmmword ptr [rcx - 0x18]
      7f:      	vmulpd	xmm2, xmm2, xmmword ptr [rcx]
      83:      	vaddsd	xmm1, xmm1, xmm0
      87:      	vaddsd	xmm1, xmm1, xmm2
      8b:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      90:      	vaddsd	xmm1, xmm1, xmm2
      94:      	vmovsd	qword ptr [rdx + 8*rax], xmm1
      99:      	inc	rax
      9c:      	add	rcx, 0x30
      a0:      	cmp	r8, rax
      a3:      	jne	0x70 <mag_dot_vec3dpc_independent+0x70>
      a5:      	vmovaps	xmm6, xmmword ptr [rsp]
      aa:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      b0:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      b6:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      bc:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      c2:      	add	rsp, 0x58
      c6:      	vzeroupper
      c9:      	ret
      ca:      	mov	rax, r8
      cd:      	and	rax, -0x4
      d1:      	xor	r9d, r9d
      d4:      	vxorpd	xmm0, xmm0, xmm0
      d8:      	mov	r10, rcx
      db:      	nop	dword ptr [rax + rax]
      e0:      	vmovupd	ymm1, ymmword ptr [r10 + 0xa0]
      e9:      	vmovupd	ymm2, ymmword ptr [r10 + 0x60]
      ef:      	vmovupd	ymm3, ymmword ptr [r10 + 0x80]
      f8:      	vinsertf128	ymm4, ymm0, xmmword ptr [r10 + 0x60], 0x1
      ff:      	vunpcklpd	ymm5, ymm4, ymm3 # ymm5 = ymm4[0],ymm3[0],ymm4[2],ymm3[2]
     103:      	vmovupd	xmm6, xmmword ptr [r10]
     108:      	vmovupd	xmm7, xmmword ptr [r10 + 0x10]
     10e:      	vmovupd	xmm8, xmmword ptr [r10 + 0x20]
     114:      	vmovupd	xmm9, xmmword ptr [r10 + 0x30]
     11a:      	vunpcklpd	xmm10, xmm6, xmm9 # xmm10 = xmm6[0],xmm9[0]
     11f:      	vblendpd	ymm5, ymm10, ymm5, 0xc  # ymm5 = ymm10[0,1],ymm5[2,3]
     125:      	vunpckhpd	ymm3, ymm4, ymm3 # ymm3 = ymm4[1],ymm3[1],ymm4[3],ymm3[3]
     129:      	vunpckhpd	xmm4, xmm6, xmm9 # xmm4 = xmm6[1],xmm9[1]
     12e:      	vblendpd	ymm3, ymm4, ymm3, 0xc   # ymm3 = ymm4[0,1],ymm3[2,3]
     134:      	vinsertf128	ymm4, ymm0, xmmword ptr [r10 + 0xa0], 0x1
     13e:      	vunpcklpd	ymm6, ymm2, ymm4 # ymm6 = ymm2[0],ymm4[0],ymm2[2],ymm4[2]
     142:      	vmovupd	xmm9, xmmword ptr [r10 + 0x40]
     148:      	vunpcklpd	xmm10, xmm7, xmm9 # xmm10 = xmm7[0],xmm9[0]
     14d:      	vblendpd	ymm6, ymm10, ymm6, 0xc  # ymm6 = ymm10[0,1],ymm6[2,3]
     153:      	vunpckhpd	ymm2, ymm2, ymm4 # ymm2 = ymm2[1],ymm4[1],ymm2[3],ymm4[3]
     157:      	vunpckhpd	xmm4, xmm7, xmm9 # xmm4 = xmm7[1],xmm9[1]
     15c:      	vblendpd	ymm2, ymm4, ymm2, 0xc   # ymm2 = ymm4[0,1],ymm2[2,3]
     162:      	vmulpd	ymm2, ymm5, ymm2
     166:      	vinsertf128	ymm4, ymm0, xmmword ptr [r10 + 0x80], 0x1
     170:      	vaddpd	ymm2, ymm2, ymm0
     174:      	vunpcklpd	ymm5, ymm4, ymm1 # ymm5 = ymm4[0],ymm1[0],ymm4[2],ymm1[2]
     178:      	vmovupd	xmm7, xmmword ptr [r10 + 0x50]
     17e:      	vunpcklpd	xmm9, xmm8, xmm7 # xmm9 = xmm8[0],xmm7[0]
     182:      	vblendpd	ymm5, ymm9, ymm5, 0xc   # ymm5 = ymm9[0,1],ymm5[2,3]
     188:      	vmulpd	ymm3, ymm3, ymm5
     18c:      	vaddpd	ymm2, ymm2, ymm3
     190:      	vunpckhpd	ymm1, ymm4, ymm1 # ymm1 = ymm4[1],ymm1[1],ymm4[3],ymm1[3]
     194:      	vunpckhpd	xmm3, xmm8, xmm7 # xmm3 = xmm8[1],xmm7[1]
     198:      	vblendpd	ymm1, ymm3, ymm1, 0xc   # ymm1 = ymm3[0,1],ymm1[2,3]
     19e:      	vmulpd	ymm1, ymm6, ymm1
     1a2:      	vaddpd	ymm1, ymm2, ymm1
     1a6:      	vmovupd	ymmword ptr [rdx + 8*r9], ymm1
     1ac:      	add	r9, 0x4
     1b0:      	add	r10, 0xc0
     1b7:      	cmp	rax, r9
     1ba:      	jne	0xe0 <mag_dot_vec3dpc_independent+0xe0>
     1c0:      	cmp	r8, rax
     1c3:      	je	0xa5 <mag_dot_vec3dpc_independent+0xa5>
     1c9:      	jmp	0x4f <mag_dot_vec3dpc_independent+0x4f>
0000000000000000 <dex_dot_vec3dpc_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec3dpc_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec3dpc_dependent+0x31>
       b:      	vmovsd	xmm1, qword ptr [rip]   # 0x13 <dex_dot_vec3dpc_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xbc <dex_dot_vec3dpc_dependent+0xbc>
      1f:      	jmp	0xe8 <dex_dot_vec3dpc_dependent+0xe8>
      24:      	vmovsd	xmm0, qword ptr [rip]   # 0x2c <dex_dot_vec3dpc_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      2c:      	vmovsd	qword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x50]
      3c:      	vmovsd	xmm0, qword ptr [rip]   # 0x44 <dex_dot_vec3dpc_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      44:      	xor	eax, eax
      46:      	vmovsd	xmm1, qword ptr [rip]   # 0x4e <dex_dot_vec3dpc_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      4e:      	nop
      50:      	vmulsd	xmm0, xmm0, xmm1
      54:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x50]
      5a:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x38]
      60:      	vmovupd	xmm2, xmmword ptr [r10 - 0x48]
      66:      	vmovupd	xmm3, xmmword ptr [r10 - 0x18]
      6c:      	vmulpd	xmm2, xmm2, xmmword ptr [r10 - 0x30]
      72:      	vaddsd	xmm0, xmm0, xmm2
      76:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      7b:      	vaddsd	xmm0, xmm0, xmm2
      7f:      	vmulsd	xmm0, xmm0, xmm1
      83:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x20]
      89:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x8]
      8f:      	vmulpd	xmm2, xmm3, xmmword ptr [r10]
      94:      	vaddsd	xmm0, xmm0, xmm2
      98:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      9d:      	vaddsd	xmm0, xmm0, xmm2
      a1:      	add	rax, 0x2
      a5:      	add	r10, 0x60
      a9:      	cmp	r9, rax
      ac:      	jne	0x50 <dex_dot_vec3dpc_dependent+0x50>
      ae:      	vmulsd	xmm1, xmm0, qword ptr [rip] # 0xb6 <dex_dot_vec3dpc_dependent+0xb6>
		00000000000000b2:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      b6:      	test	r8b, 0x1
      ba:      	je	0xe8 <dex_dot_vec3dpc_dependent+0xe8>
      bc:      	lea	rax, [rax + 2*rax]
      c0:      	shl	rax, 0x4
      c4:      	vaddsd	xmm0, xmm1, qword ptr [rcx + rax]
      c9:      	vmulsd	xmm0, xmm0, qword ptr [rcx + rax + 0x18]
      cf:      	vmovupd	xmm1, xmmword ptr [rcx + rax + 0x8]
      d5:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx + rax + 0x20]
      db:      	vaddsd	xmm0, xmm0, xmm1
      df:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
      e4:      	vaddsd	xmm0, xmm0, xmm1
      e8:      	vmovsd	qword ptr [rdx], xmm0
      ec:      	ret
0000000000000000 <mag_dot_vec3dpc_dependent>:
       0:      	test	r8, r8
       3:      	je	0x56 <mag_dot_vec3dpc_dependent+0x56>
       5:      	add	rcx, 0x20
       9:      	vmovsd	xmm2, qword ptr [rip]   # 0x11 <mag_dot_vec3dpc_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      11:      	vmovsd	xmm0, qword ptr [rip]   # 0x19 <mag_dot_vec3dpc_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      19:      	vxorpd	xmm1, xmm1, xmm1
      1d:      	nop	dword ptr [rax]
      20:      	vmulsd	xmm2, xmm2, xmm0
      24:      	vaddsd	xmm2, xmm2, qword ptr [rcx - 0x20]
      29:      	vmulsd	xmm2, xmm2, qword ptr [rcx - 0x8]
      2e:      	vaddsd	xmm2, xmm2, xmm1
      32:      	vmovupd	xmm3, xmmword ptr [rcx - 0x18]
      37:      	vmulpd	xmm3, xmm3, xmmword ptr [rcx]
      3b:      	vaddsd	xmm2, xmm2, xmm3
      3f:      	vshufpd	xmm3, xmm3, xmm3, 0x1   # xmm3 = xmm3[1,0]
      44:      	vaddsd	xmm2, xmm2, xmm3
      48:      	add	rcx, 0x30
      4c:      	dec	r8
      4f:      	jne	0x20 <mag_dot_vec3dpc_dependent+0x20>
      51:      	vmovsd	qword ptr [rdx], xmm2
      55:      	ret
      56:      	vmovsd	xmm2, qword ptr [rip]   # 0x5e <mag_dot_vec3dpc_dependent+0x5e>
		000000000000005a:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      5e:      	vmovsd	qword ptr [rdx], xmm2
      62:      	ret
0000000000000000 <dex_dot_vec3fpd_independent>:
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
      39:      	je	0x32f <dex_dot_vec3fpd_independent+0x32f>
      3f:      	cmp	r8, 0x9
      43:      	jb	0x69 <dex_dot_vec3fpd_independent+0x69>
      45:      	lea	rax, [rdx + 4*r8]
      49:      	mov	r9, r8
      4c:      	shl	r9, 0x5
      50:      	add	r9, rcx
      53:      	add	r9, -0x4
      57:      	cmp	rdx, r9
      5a:      	setb	r9b
      5e:      	cmp	rcx, rax
      61:      	setb	al
      64:      	test	r9b, al
      67:      	je	0x70 <dex_dot_vec3fpd_independent+0x70>
      69:      	xor	eax, eax
      6b:      	jmp	0x265 <dex_dot_vec3fpd_independent+0x265>
      70:      	mov	eax, r8d
      73:      	and	eax, 0x7
      76:      	mov	r9d, 0x8
      7c:      	cmovne	r9, rax
      80:      	mov	rax, r8
      83:      	sub	rax, r9
      86:      	xor	r9d, r9d
      89:      	mov	r10, rcx
      8c:      	nop	dword ptr [rax]
      90:      	vmovups	ymm0, ymmword ptr [r10 + 0x60]
      96:      	vmovups	ymm1, ymmword ptr [r10 + 0x40]
      9c:      	vmovups	xmm7, xmmword ptr [r10 + 0xa0]
      a5:      	vmovups	xmm8, xmmword ptr [r10 + 0x80]
      ae:      	vunpcklps	xmm2, xmm8, xmm7 # xmm2 = xmm8[0],xmm7[0],xmm8[1],xmm7[1]
      b2:      	vinsertf128	ymm2, ymm0, xmm2, 0x1
      b8:      	vmovups	xmm4, xmmword ptr [r10 + 0xc0]
      c1:      	vmovups	xmm9, xmmword ptr [r10 + 0xe0]
      ca:      	vmovlhps	xmm3, xmm9, xmm4        # xmm3 = xmm9[0],xmm4[0]
      ce:      	vshufps	xmm3, xmm3, xmm3, 0x24  # xmm3 = xmm3[0,1,2,0]
      d3:      	vinsertf128	ymm3, ymm0, xmm3, 0x1
      d9:      	vblendps	ymm2, ymm2, ymm3, 0xc0  # ymm2 = ymm2[0,1,2,3,4,5],ymm3[6,7]
      df:      	vmovups	xmm10, xmmword ptr [r10]
      e4:      	vmovups	xmm11, xmmword ptr [r10 + 0x20]
      ea:      	vmovups	xmm12, xmmword ptr [r10 + 0x40]
      f0:      	vmovups	xmm13, xmmword ptr [r10 + 0x60]
      f6:      	vmovlhps	xmm3, xmm13, xmm12      # xmm3 = xmm13[0],xmm12[0]
      fb:      	vunpcklps	xmm5, xmm10, xmm11 # xmm5 = xmm10[0],xmm11[0],xmm10[1],xmm11[1]
     100:      	vshufps	xmm3, xmm5, xmm3, 0x24  # xmm3 = xmm5[0,1],xmm3[2,0]
     105:      	vblendps	ymm6, ymm2, ymm3, 0xf   # ymm6 = ymm3[0,1,2,3],ymm2[4,5,6,7]
     10b:      	vunpcklps	xmm2, xmm4, xmm9 # xmm2 = xmm4[0],xmm9[0],xmm4[1],xmm9[1]
     110:      	vinsertf128	ymm2, ymm0, xmm2, 0x1
     116:      	vinsertps	xmm3, xmm7, xmm8, 0x4c # xmm3 = xmm8[1],xmm7[1],zero,zero
     11c:      	vinsertf128	ymm3, ymm0, xmm3, 0x1
     122:      	vblendps	ymm3, ymm3, ymm2, 0xc0  # ymm3 = ymm3[0,1,2,3,4,5],ymm2[6,7]
     128:      	vunpcklps	xmm2, xmm12, xmm13 # xmm2 = xmm12[0],xmm13[0],xmm12[1],xmm13[1]
     12d:      	vinsertps	xmm5, xmm11, xmm10, 0x4c # xmm5 = xmm10[1],xmm11[1],zero,zero
     133:      	vblendps	xmm5, xmm2, xmm5, 0x3   # xmm5 = xmm5[0,1],xmm2[2,3]
     139:      	vmovups	ymm2, ymmword ptr [r10 + 0x20]
     13f:      	vblendps	ymm5, ymm3, ymm5, 0xf   # ymm5 = ymm5[0,1,2,3],ymm3[4,5,6,7]
     145:      	vmovups	ymm3, ymmword ptr [r10]
     14a:      	vinsertps	xmm9, xmm4, xmm9, 0xb3 # xmm9 = zero,zero,xmm4[2],xmm9[2]
     150:      	vmovups	ymm4, ymmword ptr [r10 + 0xa0]
     159:      	vunpckhps	xmm7, xmm8, xmm7 # xmm7 = xmm8[2],xmm7[2],xmm8[3],xmm7[3]
     15d:      	vmovups	ymm8, ymmword ptr [r10 + 0x80]
     166:      	vinsertf128	ymm9, ymm0, xmm9, 0x1
     16c:      	vinsertf128	ymm7, ymm0, xmm7, 0x1
     172:      	vblendps	ymm7, ymm7, ymm9, 0xc0  # ymm7 = ymm7[0,1,2,3,4,5],ymm9[6,7]
     178:      	vmovups	ymm9, ymmword ptr [r10 + 0xc0]
     181:      	vinsertps	xmm12, xmm12, xmm13, 0xb3 # xmm12 = zero,zero,xmm12[2],xmm13[2]
     187:      	vmovups	ymm13, ymmword ptr [r10 + 0xe0]
     190:      	vunpckhps	xmm10, xmm10, xmm11 # xmm10 = xmm10[2],xmm11[2],xmm10[3],xmm11[3]
     195:      	vblendps	xmm10, xmm12, xmm10, 0x3 # xmm10 = xmm10[0,1],xmm12[2,3]
     19b:      	vblendps	ymm7, ymm7, ymm10, 0xf  # ymm7 = ymm10[0,1,2,3],ymm7[4,5,6,7]
     1a1:      	vunpcklpd	ymm10, ymm13, ymm9 # ymm10 = ymm13[0],ymm9[0],ymm13[2],ymm9[2]
     1a6:      	vunpcklps	ymm11, ymm8, ymm4 # ymm11 = ymm8[0],ymm4[0],ymm8[1],ymm4[1],ymm8[4],ymm4[4],ymm8[5],ymm4[5]
     1aa:      	vshufps	ymm10, ymm11, ymm10, 0x24 # ymm10 = ymm11[0,1],ymm10[2,0],ymm11[4,5],ymm10[6,4]
     1b0:      	vunpcklps	ymm11, ymm3, ymm2 # ymm11 = ymm3[0],ymm2[0],ymm3[1],ymm2[1],ymm3[4],ymm2[4],ymm3[5],ymm2[5]
     1b4:      	vextractf128	xmm11, ymm11, 0x1
     1ba:      	vunpcklps	ymm12, ymm1, ymm0 # ymm12 = ymm1[0],ymm0[0],ymm1[1],ymm0[1],ymm1[4],ymm0[4],ymm1[5],ymm0[5]
     1be:      	vpermpd	ymm12, ymm12, 0xaa      # ymm12 = ymm12[2,2,2,2]
     1c4:      	vblendps	xmm11, xmm12, xmm11, 0x3 # xmm11 = xmm11[0,1],xmm12[2,3]
     1ca:      	vblendps	ymm10, ymm10, ymm11, 0xf # ymm10 = ymm11[0,1,2,3],ymm10[4,5,6,7]
     1d0:      	vmulps	ymm6, ymm10, ymm6
     1d4:      	vunpcklps	ymm10, ymm9, ymm13 # ymm10 = ymm9[0],ymm13[0],ymm9[1],ymm13[1],ymm9[4],ymm13[4],ymm9[5],ymm13[5]
     1d9:      	vshufps	ymm11, ymm4, ymm8, 0x11 # ymm11 = ymm4[1,0],ymm8[1,0],ymm4[5,4],ymm8[5,4]
     1df:      	vshufps	ymm10, ymm11, ymm10, 0xe2 # ymm10 = ymm11[2,0],ymm10[2,3],ymm11[6,4],ymm10[6,7]
     1e5:      	vshufps	ymm11, ymm2, ymm3, 0x11 # ymm11 = ymm2[1,0],ymm3[1,0],ymm2[5,4],ymm3[5,4]
     1ea:      	vextractf128	xmm11, ymm11, 0x1
     1f0:      	vshufps	ymm12, ymm0, ymm1, 0x11 # ymm12 = ymm0[1,0],ymm1[1,0],ymm0[5,4],ymm1[5,4]
     1f5:      	vshufps	ymm12, ymm12, ymm12, 0xe2 # ymm12 = ymm12[2,0,2,3,6,4,6,7]
     1fb:      	vpermpd	ymm12, ymm12, 0xaa      # ymm12 = ymm12[2,2,2,2]
     201:      	vshufps	xmm11, xmm11, xmm12, 0xe2 # xmm11 = xmm11[2,0],xmm12[2,3]
     207:      	vblendps	ymm10, ymm10, ymm11, 0xf # ymm10 = ymm11[0,1,2,3],ymm10[4,5,6,7]
     20d:      	vmulps	ymm5, ymm10, ymm5
     211:      	vaddps	ymm5, ymm6, ymm5
     215:      	vunpckhpd	ymm6, ymm13, ymm9 # ymm6 = ymm13[1],ymm9[1],ymm13[3],ymm9[3]
     21a:      	vunpckhps	ymm4, ymm8, ymm4 # ymm4 = ymm8[2],ymm4[2],ymm8[3],ymm4[3],ymm8[6],ymm4[6],ymm8[7],ymm4[7]
     21e:      	vshufps	ymm4, ymm4, ymm6, 0x24  # ymm4 = ymm4[0,1],ymm6[2,0],ymm4[4,5],ymm6[6,4]
     223:      	vunpckhps	ymm2, ymm3, ymm2 # ymm2 = ymm3[2],ymm2[2],ymm3[3],ymm2[3],ymm3[6],ymm2[6],ymm3[7],ymm2[7]
     227:      	vunpckhps	ymm0, ymm1, ymm0 # ymm0 = ymm1[2],ymm0[2],ymm1[3],ymm0[3],ymm1[6],ymm0[6],ymm1[7],ymm0[7]
     22b:      	vextractf128	xmm1, ymm2, 0x1
     231:      	vpermpd	ymm0, ymm0, 0xaa        # ymm0 = ymm0[2,2,2,2]
     237:      	vblendps	xmm0, xmm0, xmm1, 0x3   # xmm0 = xmm1[0,1],xmm0[2,3]
     23d:      	vblendps	ymm0, ymm4, ymm0, 0xf   # ymm0 = ymm0[0,1,2,3],ymm4[4,5,6,7]
     243:      	vmulps	ymm0, ymm7, ymm0
     247:      	vaddps	ymm0, ymm5, ymm0
     24b:      	vmovups	ymmword ptr [rdx + 4*r9], ymm0
     251:      	add	r9, 0x8
     255:      	add	r10, 0x100
     25c:      	cmp	rax, r9
     25f:      	jne	0x90 <dex_dot_vec3fpd_independent+0x90>
     265:      	mov	r10d, r8d
     268:      	sub	r10d, eax
     26b:      	lea	r9, [rax + 0x1]
     26f:      	test	r10b, 0x1
     273:      	je	0x2af <dex_dot_vec3fpd_independent+0x2af>
     275:      	mov	r10, rax
     278:      	shl	r10, 0x5
     27c:      	vmovss	xmm0, dword ptr [rcx + r10]
     282:      	vmulss	xmm0, xmm0, dword ptr [rcx + r10 + 0x10]
     289:      	vmovsd	xmm1, qword ptr [rcx + r10 + 0x4]
     290:      	vmovsd	xmm2, qword ptr [rcx + r10 + 0x14]
     297:      	vmulps	xmm1, xmm1, xmm2
     29b:      	vaddss	xmm0, xmm0, xmm1
     29f:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
     2a3:      	vaddss	xmm0, xmm0, xmm1
     2a7:      	vmovss	dword ptr [rdx + 4*rax], xmm0
     2ac:      	mov	rax, r9
     2af:      	cmp	r8, r9
     2b2:      	je	0x32f <dex_dot_vec3fpd_independent+0x32f>
     2b4:      	mov	r9, rax
     2b7:      	shl	r9, 0x5
     2bb:      	add	rcx, r9
     2be:      	add	rcx, 0x34
     2c2:      	nop	word ptr cs:[rax + rax]
     2d0:      	vmovss	xmm0, dword ptr [rcx - 0x34]
     2d5:      	vmulss	xmm0, xmm0, dword ptr [rcx - 0x24]
     2da:      	vmovsd	xmm1, qword ptr [rcx - 0x30]
     2df:      	vmovsd	xmm2, qword ptr [rcx - 0x20]
     2e4:      	vmulps	xmm1, xmm1, xmm2
     2e8:      	vaddss	xmm0, xmm0, xmm1
     2ec:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
     2f0:      	vaddss	xmm0, xmm0, xmm1
     2f4:      	vmovss	dword ptr [rdx + 4*rax], xmm0
     2f9:      	vmovss	xmm0, dword ptr [rcx - 0x14]
     2fe:      	vmulss	xmm0, xmm0, dword ptr [rcx - 0x4]
     303:      	vmovsd	xmm1, qword ptr [rcx - 0x10]
     308:      	vmovsd	xmm2, qword ptr [rcx]
     30c:      	vmulps	xmm1, xmm1, xmm2
     310:      	vaddss	xmm0, xmm0, xmm1
     314:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
     318:      	vaddss	xmm0, xmm0, xmm1
     31c:      	vmovss	dword ptr [rdx + 4*rax + 0x4], xmm0
     322:      	add	rax, 0x2
     326:      	add	rcx, 0x40
     32a:      	cmp	r8, rax
     32d:      	jne	0x2d0 <dex_dot_vec3fpd_independent+0x2d0>
     32f:      	vmovaps	xmm6, xmmword ptr [rsp]
     334:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     33a:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     340:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     346:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     34c:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     352:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     358:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     35e:      	add	rsp, 0x88
     365:      	vzeroupper
     368:      	ret
0000000000000000 <mag_dot_vec3fpd_independent>:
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
      4b:      	je	0xc8 <mag_dot_vec3fpd_independent+0xc8>
      4d:      	cmp	r8, 0x8
      51:      	jb	0x75 <mag_dot_vec3fpd_independent+0x75>
      53:      	lea	rax, [rdx + 4*r8]
      57:      	lea	r9, [r8 + 2*r8]
      5b:      	lea	r9, [rcx + 8*r9]
      5f:      	cmp	rdx, r9
      62:      	setb	r9b
      66:      	cmp	rcx, rax
      69:      	setb	al
      6c:      	test	r9b, al
      6f:      	je	0x114 <mag_dot_vec3fpd_independent+0x114>
      75:      	xor	eax, eax
      77:      	lea	r9, [rax + 2*rax]
      7b:      	lea	rcx, [rcx + 8*r9]
      7f:      	add	rcx, 0x10
      83:      	vxorps	xmm0, xmm0, xmm0
      87:      	nop	word ptr [rax + rax]
      90:      	vmovss	xmm1, dword ptr [rcx - 0x10]
      95:      	vmulss	xmm1, xmm1, dword ptr [rcx - 0x4]
      9a:      	vaddss	xmm1, xmm1, xmm0
      9e:      	vmovsd	xmm2, qword ptr [rcx - 0xc]
      a3:      	vmovsd	xmm3, qword ptr [rcx]
      a7:      	vmulps	xmm2, xmm2, xmm3
      ab:      	vaddss	xmm1, xmm1, xmm2
      af:      	vmovshdup	xmm2, xmm2      # xmm2 = xmm2[1,1,3,3]
      b3:      	vaddss	xmm1, xmm1, xmm2
      b7:      	vmovss	dword ptr [rdx + 4*rax], xmm1
      bc:      	inc	rax
      bf:      	add	rcx, 0x18
      c3:      	cmp	r8, rax
      c6:      	jne	0x90 <mag_dot_vec3fpd_independent+0x90>
      c8:      	vmovaps	xmm6, xmmword ptr [rsp]
      cd:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      d3:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      d9:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      df:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      e5:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
      eb:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
      f1:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
      f7:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     100:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     109:      	add	rsp, 0xa8
     110:      	vzeroupper
     113:      	ret
     114:      	mov	rax, r8
     117:      	and	rax, -0x8
     11b:      	xor	r9d, r9d
     11e:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x127 <mag_dot_vec3fpd_independent+0x127>
		0000000000000123:  IMAGE_REL_AMD64_REL32	__real@0000000200000004
     127:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x130 <mag_dot_vec3fpd_independent+0x130>
		000000000000012c:  IMAGE_REL_AMD64_REL32	__real@0000000300000005
     130:      	vbroadcastf128	ymm4, xmmword ptr [rip] # ymm4 = mem[0,1,0,1]
                                                # 0x139 <mag_dot_vec3fpd_independent+0x139>
		0000000000000135:  IMAGE_REL_AMD64_REL32	__xmm@00000006000000000000000200000000
     139:      	vbroadcastf128	ymm5, xmmword ptr [rip] # ymm5 = mem[0,1,0,1]
                                                # 0x142 <mag_dot_vec3fpd_independent+0x142>
		000000000000013e:  IMAGE_REL_AMD64_REL32	__xmm@00000007000000010000000300000000
     142:      	vxorps	xmm6, xmm6, xmm6
     146:      	mov	r10, rcx
     149:      	nop	dword ptr [rax]
     150:      	vmovups	ymm8, ymmword ptr [r10 + 0x80]
     159:      	vmovups	ymm9, ymmword ptr [r10 + 0xa0]
     162:      	vmovups	ymm11, ymmword ptr [r10]
     167:      	vmovups	ymm12, ymmword ptr [r10 + 0x20]
     16d:      	vmovups	ymm10, ymmword ptr [r10 + 0x40]
     173:      	vmovups	ymm7, ymmword ptr [r10 + 0x60]
     179:      	vpermpd	ymm13, ymm7, 0x34       # ymm13 = ymm7[0,1,3,0]
     17f:      	vshufps	ymm13, ymm13, ymm10, 0xa2 # ymm13 = ymm13[2,0],ymm10[2,2],ymm13[6,4],ymm10[6,6]
     185:      	vblendps	ymm14, ymm11, ymm12, 0x30 # ymm14 = ymm11[0,1,2,3],ymm12[4,5],ymm11[6,7]
     18b:      	vmovaps	xmm0, xmmword ptr [rip] # 0x193 <mag_dot_vec3fpd_independent+0x193>
		000000000000018f:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000040000000600000000
     193:      	vpermps	ymm15, ymm0, ymm14
     198:      	vblendps	ymm13, ymm15, ymm13, 0xf8 # ymm13 = ymm15[0,1,2],ymm13[3,4,5,6,7]
     19e:      	vblendps	ymm15, ymm9, ymm8, 0xf0 # ymm15 = ymm9[0,1,2,3],ymm8[4,5,6,7]
     1a4:      	vpermps	ymm0, ymm1, ymm15
     1a9:      	vblendps	ymm0, ymm13, ymm0, 0xc0 # ymm0 = ymm13[0,1,2,3,4,5],ymm0[6,7]
     1af:      	vmovaps	xmm2, xmmword ptr [rip] # 0x1b7 <mag_dot_vec3fpd_independent+0x1b7>
		00000000000001b3:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000050000000700000001
     1b7:      	vpermps	ymm13, ymm2, ymm14
     1bc:      	vperm2f128	ymm14, ymm10, ymm7, 0x20 # ymm14 = ymm10[0,1],ymm7[0,1]
     1c2:      	vshufps	ymm14, ymm7, ymm14, 0x13 # ymm14 = ymm7[3,0],ymm14[1,0],ymm7[7,4],ymm14[5,4]
     1c8:      	vshufps	ymm14, ymm14, ymm10, 0xe2 # ymm14 = ymm14[2,0],ymm10[2,3],ymm14[6,4],ymm10[6,7]
     1ce:      	vblendps	ymm13, ymm13, ymm14, 0xf8 # ymm13 = ymm13[0,1,2],ymm14[3,4,5,6,7]
     1d4:      	vpermps	ymm14, ymm3, ymm15
     1d9:      	vblendps	ymm13, ymm13, ymm14, 0xc0 # ymm13 = ymm13[0,1,2,3,4,5],ymm14[6,7]
     1df:      	vblendps	ymm14, ymm10, ymm7, 0xcc # ymm14 = ymm10[0,1],ymm7[2,3],ymm10[4,5],ymm7[6,7]
     1e5:      	vshufps	ymm14, ymm14, ymm14, 0xe2 # ymm14 = ymm14[2,0,2,3,6,4,6,7]
     1eb:      	vpermpd	ymm14, ymm14, 0xc8      # ymm14 = ymm14[0,2,0,3]
     1f1:      	vshufps	ymm15, ymm11, ymm12, 0x2 # ymm15 = ymm11[2,0],ymm12[0,0],ymm11[6,4],ymm12[4,4]
     1f7:      	vshufps	ymm15, ymm15, ymm12, 0xe8 # ymm15 = ymm15[0,2],ymm12[2,3],ymm15[4,6],ymm12[6,7]
     1fd:      	vpermpd	ymm15, ymm15, 0xec      # ymm15 = ymm15[0,3,2,3]
     203:      	vblendps	ymm14, ymm15, ymm14, 0xf8 # ymm14 = ymm15[0,1,2],ymm14[3,4,5,6,7]
     209:      	vblendps	ymm15, ymm9, ymm8, 0xcc # ymm15 = ymm9[0,1],ymm8[2,3],ymm9[4,5],ymm8[6,7]
     20f:      	vshufps	ymm15, ymm8, ymm15, 0x20 # ymm15 = ymm8[0,0],ymm15[2,0],ymm8[4,4],ymm15[6,4]
     215:      	vpermpd	ymm15, ymm15, 0xc4      # ymm15 = ymm15[0,1,0,3]
     21b:      	vblendps	ymm14, ymm14, ymm15, 0xe0 # ymm14 = ymm14[0,1,2,3,4],ymm15[5,6,7]
     221:      	vshufps	ymm15, ymm10, ymm7, 0x31 # ymm15 = ymm10[1,0],ymm7[3,0],ymm10[5,4],ymm7[7,4]
     226:      	vshufps	ymm15, ymm15, ymm15, 0xe2 # ymm15 = ymm15[2,0,2,3,6,4,6,7]
     22c:      	vpermpd	ymm15, ymm15, 0xc8      # ymm15 = ymm15[0,2,0,3]
     232:      	vshufps	ymm2, ymm11, ymm12, 0x13 # ymm2 = ymm11[3,0],ymm12[1,0],ymm11[7,4],ymm12[5,4]
     238:      	vshufps	ymm2, ymm2, ymm12, 0xf8 # ymm2 = ymm2[0,2],ymm12[3,3],ymm2[4,6],ymm12[7,7]
     23e:      	vpermpd	ymm2, ymm2, 0xec        # ymm2 = ymm2[0,3,2,3]
     244:      	vblendps	ymm2, ymm2, ymm15, 0xf8 # ymm2 = ymm2[0,1,2],ymm15[3,4,5,6,7]
     24a:      	vshufps	ymm15, ymm9, ymm8, 0x31 # ymm15 = ymm9[1,0],ymm8[3,0],ymm9[5,4],ymm8[7,4]
     250:      	vshufps	ymm15, ymm8, ymm15, 0x24 # ymm15 = ymm8[0,1],ymm15[2,0],ymm8[4,5],ymm15[6,4]
     256:      	vpermpd	ymm15, ymm15, 0xc4      # ymm15 = ymm15[0,1,0,3]
     25c:      	vblendps	ymm2, ymm2, ymm15, 0xe0 # ymm2 = ymm2[0,1,2,3,4],ymm15[5,6,7]
     262:      	vmulps	ymm0, ymm0, ymm2
     266:      	vblendps	ymm2, ymm12, ymm11, 0xf0 # ymm2 = ymm12[0,1,2,3],ymm11[4,5,6,7]
     26c:      	vpermps	ymm11, ymm1, ymm2
     271:      	vmovupd	xmm12, xmmword ptr [r10 + 0x50]
     277:      	vshufpd	ymm10, ymm12, ymm10, 0x9 # ymm10 = ymm12[1],ymm10[0],ymm12[2],ymm10[3]
     27d:      	vshufps	ymm10, ymm7, ymm10, 0x24 # ymm10 = ymm7[0,1],ymm10[2,0],ymm7[4,5],ymm10[6,4]
     283:      	vblendps	ymm10, ymm10, ymm11, 0x3 # ymm10 = ymm11[0,1],ymm10[2,3,4,5,6,7]
     289:      	vblendps	ymm8, ymm9, ymm8, 0xc   # ymm8 = ymm9[0,1],ymm8[2,3],ymm9[4,5,6,7]
     28f:      	vpermps	ymm9, ymm4, ymm8
     294:      	vblendps	ymm9, ymm10, ymm9, 0xe0 # ymm9 = ymm10[0,1,2,3,4],ymm9[5,6,7]
     29a:      	vmulps	ymm9, ymm13, ymm9
     29f:      	vaddps	ymm0, ymm0, ymm6
     2a3:      	vaddps	ymm0, ymm9, ymm0
     2a7:      	vmovups	xmm9, xmmword ptr [r10 + 0x40]
     2ad:      	vshufps	ymm9, ymm12, ymm9, 0x13 # ymm9 = ymm12[3,0],ymm9[1,0],ymm12[7,4],ymm9[5,4]
     2b3:      	vshufps	ymm7, ymm7, ymm9, 0x25  # ymm7 = ymm7[1,1],ymm9[2,0],ymm7[5,5],ymm9[6,4]
     2b9:      	vpermps	ymm2, ymm3, ymm2
     2be:      	vblendps	ymm2, ymm7, ymm2, 0x3   # ymm2 = ymm2[0,1],ymm7[2,3,4,5,6,7]
     2c4:      	vpermps	ymm7, ymm5, ymm8
     2c9:      	vblendps	ymm2, ymm2, ymm7, 0xe0  # ymm2 = ymm2[0,1,2,3,4],ymm7[5,6,7]
     2cf:      	vmulps	ymm2, ymm14, ymm2
     2d3:      	vaddps	ymm0, ymm0, ymm2
     2d7:      	vmovups	ymmword ptr [rdx + 4*r9], ymm0
     2dd:      	add	r9, 0x8
     2e1:      	add	r10, 0xc0
     2e8:      	cmp	rax, r9
     2eb:      	jne	0x150 <mag_dot_vec3fpd_independent+0x150>
     2f1:      	cmp	r8, rax
     2f4:      	je	0xc8 <mag_dot_vec3fpd_independent+0xc8>
     2fa:      	jmp	0x77 <mag_dot_vec3fpd_independent+0x77>
0000000000000000 <dex_dot_vec3fpd_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec3fpd_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec3fpd_dependent+0x31>
       b:      	vmovss	xmm1, dword ptr [rip]   # 0x13 <dex_dot_vec3fpd_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3d000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xc2 <dex_dot_vec3fpd_dependent+0xc2>
      1f:      	jmp	0xed <dex_dot_vec3fpd_dependent+0xed>
      24:      	vmovss	xmm0, dword ptr [rip]   # 0x2c <dex_dot_vec3fpd_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3e800000
      2c:      	vmovss	dword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x34]
      3c:      	vmovss	xmm0, dword ptr [rip]   # 0x44 <dex_dot_vec3fpd_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3e800000
      44:      	xor	eax, eax
      46:      	vmovss	xmm1, dword ptr [rip]   # 0x4e <dex_dot_vec3fpd_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3e000000
      4e:      	nop
      50:      	vmulss	xmm0, xmm0, xmm1
      54:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x34]
      5a:      	vmulss	xmm0, xmm0, dword ptr [r10 - 0x24]
      60:      	vmovsd	xmm2, qword ptr [r10 - 0x30]
      66:      	vmovsd	xmm3, qword ptr [r10 - 0x20]
      6c:      	vmulps	xmm2, xmm2, xmm3
      70:      	vmovsd	xmm3, qword ptr [r10 - 0x10]
      76:      	vmovsd	xmm4, qword ptr [r10]
      7b:      	vmulps	xmm3, xmm3, xmm4
      7f:      	vaddss	xmm0, xmm0, xmm2
      83:      	vmovshdup	xmm2, xmm2      # xmm2 = xmm2[1,1,3,3]
      87:      	vaddss	xmm0, xmm0, xmm2
      8b:      	vmulss	xmm0, xmm0, xmm1
      8f:      	vaddss	xmm0, xmm0, dword ptr [r10 - 0x14]
      95:      	vmulss	xmm0, xmm0, dword ptr [r10 - 0x4]
      9b:      	vaddss	xmm0, xmm0, xmm3
      9f:      	vmovshdup	xmm2, xmm3      # xmm2 = xmm3[1,1,3,3]
      a3:      	vaddss	xmm0, xmm0, xmm2
      a7:      	add	rax, 0x2
      ab:      	add	r10, 0x40
      af:      	cmp	r9, rax
      b2:      	jne	0x50 <dex_dot_vec3fpd_dependent+0x50>
      b4:      	vmulss	xmm1, xmm0, dword ptr [rip] # 0xbc <dex_dot_vec3fpd_dependent+0xbc>
		00000000000000b8:  IMAGE_REL_AMD64_REL32	__real@3e000000
      bc:      	test	r8b, 0x1
      c0:      	je	0xed <dex_dot_vec3fpd_dependent+0xed>
      c2:      	shl	rax, 0x5
      c6:      	vaddss	xmm0, xmm1, dword ptr [rcx + rax]
      cb:      	vmulss	xmm0, xmm0, dword ptr [rcx + rax + 0x10]
      d1:      	vmovsd	xmm1, qword ptr [rcx + rax + 0x4]
      d7:      	vmovsd	xmm2, qword ptr [rcx + rax + 0x14]
      dd:      	vmulps	xmm1, xmm1, xmm2
      e1:      	vaddss	xmm0, xmm0, xmm1
      e5:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
      e9:      	vaddss	xmm0, xmm0, xmm1
      ed:      	vmovss	dword ptr [rdx], xmm0
      f1:      	ret
0000000000000000 <mag_dot_vec3fpd_dependent>:
       0:      	test	r8, r8
       3:      	je	0x59 <mag_dot_vec3fpd_dependent+0x59>
       5:      	add	rcx, 0x10
       9:      	vmovss	xmm2, dword ptr [rip]   # 0x11 <mag_dot_vec3fpd_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	vmovss	xmm0, dword ptr [rip]   # 0x19 <mag_dot_vec3fpd_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e000000
      19:      	vxorps	xmm1, xmm1, xmm1
      1d:      	nop	dword ptr [rax]
      20:      	vmulss	xmm2, xmm2, xmm0
      24:      	vaddss	xmm2, xmm2, dword ptr [rcx - 0x10]
      29:      	vmulss	xmm2, xmm2, dword ptr [rcx - 0x4]
      2e:      	vaddss	xmm2, xmm2, xmm1
      32:      	vmovsd	xmm3, qword ptr [rcx - 0xc]
      37:      	vmovsd	xmm4, qword ptr [rcx]
      3b:      	vmulps	xmm3, xmm3, xmm4
      3f:      	vaddss	xmm2, xmm2, xmm3
      43:      	vmovshdup	xmm3, xmm3      # xmm3 = xmm3[1,1,3,3]
      47:      	vaddss	xmm2, xmm2, xmm3
      4b:      	add	rcx, 0x18
      4f:      	dec	r8
      52:      	jne	0x20 <mag_dot_vec3fpd_dependent+0x20>
      54:      	vmovss	dword ptr [rdx], xmm2
      58:      	ret
      59:      	vmovss	xmm2, dword ptr [rip]   # 0x61 <mag_dot_vec3fpd_dependent+0x61>
		000000000000005d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      61:      	vmovss	dword ptr [rdx], xmm2
      65:      	ret
0000000000000000 <dex_dot_vec3dpd_independent>:
       0:      	test	r8, r8
       3:      	je	0x219 <dex_dot_vec3dpd_independent+0x219>
       9:      	cmp	r8, 0x9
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
      35:      	jmp	0x162 <dex_dot_vec3dpd_independent+0x162>
      3a:      	mov	eax, r8d
      3d:      	and	eax, 0x3
      40:      	mov	r9d, 0x4
      46:      	cmovne	r9, rax
      4a:      	mov	rax, r8
      4d:      	sub	rax, r9
      50:      	lea	r9, [rcx + 0xf0]
      57:      	xor	r10d, r10d
      5a:      	nop	word ptr [rax + rax]
      60:      	vmovsd	xmm0, qword ptr [r9 - 0x70]
      66:      	vmovhpd	xmm0, xmm0, qword ptr [r9 - 0x30] # xmm0 = xmm0[0],mem[0]
      6c:      	vmovsd	xmm1, qword ptr [r9 - 0xf0]
      75:      	vmovsd	xmm2, qword ptr [r9 - 0xe8]
      7e:      	vmovsd	xmm3, qword ptr [r9 - 0xe0]
      87:      	vmovsd	xmm4, qword ptr [r9 - 0xd0]
      90:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0xb0] # xmm1 = xmm1[0],mem[0]
      99:      	vinsertf128	ymm0, ymm1, xmm0, 0x1
      9f:      	vmovsd	xmm1, qword ptr [r9 - 0x50]
      a5:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0x10] # xmm1 = xmm1[0],mem[0]
      ab:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x90] # xmm4 = xmm4[0],mem[0]
      b4:      	vinsertf128	ymm1, ymm4, xmm1, 0x1
      ba:      	vmovsd	xmm4, qword ptr [r9 - 0x68]
      c0:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x28] # xmm4 = xmm4[0],mem[0]
      c6:      	vmulpd	ymm0, ymm0, ymm1
      ca:      	vmovhpd	xmm1, xmm2, qword ptr [r9 - 0xa8] # xmm1 = xmm2[0],mem[0]
      d3:      	vinsertf128	ymm1, ymm1, xmm4, 0x1
      d9:      	vmovsd	xmm2, qword ptr [r9 - 0x48]
      df:      	vmovhpd	xmm2, xmm2, qword ptr [r9 - 0x8] # xmm2 = xmm2[0],mem[0]
      e5:      	vmovsd	xmm4, qword ptr [r9 - 0xc8]
      ee:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x88] # xmm4 = xmm4[0],mem[0]
      f7:      	vinsertf128	ymm2, ymm4, xmm2, 0x1
      fd:      	vmovsd	xmm4, qword ptr [r9 - 0x60]
     103:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x20] # xmm4 = xmm4[0],mem[0]
     109:      	vmovhpd	xmm3, xmm3, qword ptr [r9 - 0xa0] # xmm3 = xmm3[0],mem[0]
     112:      	vmulpd	ymm1, ymm1, ymm2
     116:      	vmovsd	xmm2, qword ptr [r9 - 0x40]
     11c:      	vmovhpd	xmm2, xmm2, qword ptr [r9] # xmm2 = xmm2[0],mem[0]
     121:      	vaddpd	ymm0, ymm0, ymm1
     125:      	vmovsd	xmm1, qword ptr [r9 - 0xc0]
     12e:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0x80] # xmm1 = xmm1[0],mem[0]
     134:      	vinsertf128	ymm3, ymm3, xmm4, 0x1
     13a:      	vinsertf128	ymm1, ymm1, xmm2, 0x1
     140:      	vmulpd	ymm1, ymm3, ymm1
     144:      	vaddpd	ymm0, ymm0, ymm1
     148:      	vmovupd	ymmword ptr [rdx + 8*r10], ymm0
     14e:      	add	r10, 0x4
     152:      	add	r9, 0x100
     159:      	cmp	rax, r10
     15c:      	jne	0x60 <dex_dot_vec3dpd_independent+0x60>
     162:      	mov	r10d, r8d
     165:      	sub	r10d, eax
     168:      	lea	r9, [rax + 0x1]
     16c:      	test	r10b, 0x1
     170:      	je	0x1a9 <dex_dot_vec3dpd_independent+0x1a9>
     172:      	mov	r10, rax
     175:      	shl	r10, 0x6
     179:      	vmovsd	xmm0, qword ptr [rcx + r10]
     17f:      	vmulsd	xmm0, xmm0, qword ptr [rcx + r10 + 0x20]
     186:      	vmovupd	xmm1, xmmword ptr [rcx + r10 + 0x8]
     18d:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx + r10 + 0x28]
     194:      	vaddsd	xmm0, xmm0, xmm1
     198:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
     19d:      	vaddsd	xmm0, xmm0, xmm1
     1a1:      	vmovsd	qword ptr [rdx + 8*rax], xmm0
     1a6:      	mov	rax, r9
     1a9:      	cmp	r8, r9
     1ac:      	je	0x219 <dex_dot_vec3dpd_independent+0x219>
     1ae:      	mov	r9, rax
     1b1:      	shl	r9, 0x6
     1b5:      	add	rcx, r9
     1b8:      	add	rcx, 0x68
     1bc:      	nop	dword ptr [rax]
     1c0:      	vmovsd	xmm0, qword ptr [rcx - 0x68]
     1c5:      	vmulsd	xmm0, xmm0, qword ptr [rcx - 0x48]
     1ca:      	vmovupd	xmm1, xmmword ptr [rcx - 0x60]
     1cf:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx - 0x40]
     1d4:      	vaddsd	xmm0, xmm0, xmm1
     1d8:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
     1dd:      	vaddsd	xmm0, xmm0, xmm1
     1e1:      	vmovsd	qword ptr [rdx + 8*rax], xmm0
     1e6:      	vmovsd	xmm0, qword ptr [rcx - 0x28]
     1eb:      	vmulsd	xmm0, xmm0, qword ptr [rcx - 0x8]
     1f0:      	vmovupd	xmm1, xmmword ptr [rcx - 0x20]
     1f5:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx]
     1f9:      	vaddsd	xmm0, xmm0, xmm1
     1fd:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
     202:      	vaddsd	xmm0, xmm0, xmm1
     206:      	vmovsd	qword ptr [rdx + 8*rax + 0x8], xmm0
     20c:      	add	rax, 0x2
     210:      	sub	rcx, -0x80
     214:      	cmp	r8, rax
     217:      	jne	0x1c0 <dex_dot_vec3dpd_independent+0x1c0>
     219:      	vzeroupper
     21c:      	ret
0000000000000000 <mag_dot_vec3dpd_independent>:
       0:      	sub	rsp, 0x58
       4:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
       a:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      10:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      16:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      1c:      	vmovapd	xmmword ptr [rsp], xmm6
      21:      	test	r8, r8
      24:      	je	0xa5 <mag_dot_vec3dpd_independent+0xa5>
      26:      	cmp	r8, 0x4
      2a:      	jb	0x4d <mag_dot_vec3dpd_independent+0x4d>
      2c:      	lea	rax, [rdx + 8*r8]
      30:      	lea	r9, [r8 + 2*r8]
      34:      	shl	r9, 0x4
      38:      	add	r9, rcx
      3b:      	cmp	rdx, r9
      3e:      	setb	r9b
      42:      	cmp	rcx, rax
      45:      	setb	al
      48:      	test	r9b, al
      4b:      	je	0xca <mag_dot_vec3dpd_independent+0xca>
      4d:      	xor	eax, eax
      4f:      	lea	r9, [rax + 2*rax]
      53:      	shl	r9, 0x4
      57:      	add	rcx, r9
      5a:      	add	rcx, 0x20
      5e:      	vxorpd	xmm0, xmm0, xmm0
      62:      	nop	word ptr cs:[rax + rax]
      70:      	vmovsd	xmm1, qword ptr [rcx - 0x20]
      75:      	vmulsd	xmm1, xmm1, qword ptr [rcx - 0x8]
      7a:      	vmovupd	xmm2, xmmword ptr [rcx - 0x18]
      7f:      	vmulpd	xmm2, xmm2, xmmword ptr [rcx]
      83:      	vaddsd	xmm1, xmm1, xmm0
      87:      	vaddsd	xmm1, xmm1, xmm2
      8b:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      90:      	vaddsd	xmm1, xmm1, xmm2
      94:      	vmovsd	qword ptr [rdx + 8*rax], xmm1
      99:      	inc	rax
      9c:      	add	rcx, 0x30
      a0:      	cmp	r8, rax
      a3:      	jne	0x70 <mag_dot_vec3dpd_independent+0x70>
      a5:      	vmovaps	xmm6, xmmword ptr [rsp]
      aa:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      b0:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      b6:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      bc:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      c2:      	add	rsp, 0x58
      c6:      	vzeroupper
      c9:      	ret
      ca:      	mov	rax, r8
      cd:      	and	rax, -0x4
      d1:      	xor	r9d, r9d
      d4:      	vxorpd	xmm0, xmm0, xmm0
      d8:      	mov	r10, rcx
      db:      	nop	dword ptr [rax + rax]
      e0:      	vmovupd	ymm1, ymmword ptr [r10 + 0xa0]
      e9:      	vmovupd	ymm2, ymmword ptr [r10 + 0x60]
      ef:      	vmovupd	ymm3, ymmword ptr [r10 + 0x80]
      f8:      	vinsertf128	ymm4, ymm0, xmmword ptr [r10 + 0x60], 0x1
      ff:      	vunpcklpd	ymm5, ymm4, ymm3 # ymm5 = ymm4[0],ymm3[0],ymm4[2],ymm3[2]
     103:      	vmovupd	xmm6, xmmword ptr [r10]
     108:      	vmovupd	xmm7, xmmword ptr [r10 + 0x10]
     10e:      	vmovupd	xmm8, xmmword ptr [r10 + 0x20]
     114:      	vmovupd	xmm9, xmmword ptr [r10 + 0x30]
     11a:      	vunpcklpd	xmm10, xmm6, xmm9 # xmm10 = xmm6[0],xmm9[0]
     11f:      	vblendpd	ymm5, ymm10, ymm5, 0xc  # ymm5 = ymm10[0,1],ymm5[2,3]
     125:      	vunpckhpd	ymm3, ymm4, ymm3 # ymm3 = ymm4[1],ymm3[1],ymm4[3],ymm3[3]
     129:      	vunpckhpd	xmm4, xmm6, xmm9 # xmm4 = xmm6[1],xmm9[1]
     12e:      	vblendpd	ymm3, ymm4, ymm3, 0xc   # ymm3 = ymm4[0,1],ymm3[2,3]
     134:      	vinsertf128	ymm4, ymm0, xmmword ptr [r10 + 0xa0], 0x1
     13e:      	vunpcklpd	ymm6, ymm2, ymm4 # ymm6 = ymm2[0],ymm4[0],ymm2[2],ymm4[2]
     142:      	vmovupd	xmm9, xmmword ptr [r10 + 0x40]
     148:      	vunpcklpd	xmm10, xmm7, xmm9 # xmm10 = xmm7[0],xmm9[0]
     14d:      	vblendpd	ymm6, ymm10, ymm6, 0xc  # ymm6 = ymm10[0,1],ymm6[2,3]
     153:      	vunpckhpd	ymm2, ymm2, ymm4 # ymm2 = ymm2[1],ymm4[1],ymm2[3],ymm4[3]
     157:      	vunpckhpd	xmm4, xmm7, xmm9 # xmm4 = xmm7[1],xmm9[1]
     15c:      	vblendpd	ymm2, ymm4, ymm2, 0xc   # ymm2 = ymm4[0,1],ymm2[2,3]
     162:      	vmulpd	ymm2, ymm5, ymm2
     166:      	vinsertf128	ymm4, ymm0, xmmword ptr [r10 + 0x80], 0x1
     170:      	vaddpd	ymm2, ymm2, ymm0
     174:      	vunpcklpd	ymm5, ymm4, ymm1 # ymm5 = ymm4[0],ymm1[0],ymm4[2],ymm1[2]
     178:      	vmovupd	xmm7, xmmword ptr [r10 + 0x50]
     17e:      	vunpcklpd	xmm9, xmm8, xmm7 # xmm9 = xmm8[0],xmm7[0]
     182:      	vblendpd	ymm5, ymm9, ymm5, 0xc   # ymm5 = ymm9[0,1],ymm5[2,3]
     188:      	vmulpd	ymm3, ymm3, ymm5
     18c:      	vaddpd	ymm2, ymm2, ymm3
     190:      	vunpckhpd	ymm1, ymm4, ymm1 # ymm1 = ymm4[1],ymm1[1],ymm4[3],ymm1[3]
     194:      	vunpckhpd	xmm3, xmm8, xmm7 # xmm3 = xmm8[1],xmm7[1]
     198:      	vblendpd	ymm1, ymm3, ymm1, 0xc   # ymm1 = ymm3[0,1],ymm1[2,3]
     19e:      	vmulpd	ymm1, ymm6, ymm1
     1a2:      	vaddpd	ymm1, ymm2, ymm1
     1a6:      	vmovupd	ymmword ptr [rdx + 8*r9], ymm1
     1ac:      	add	r9, 0x4
     1b0:      	add	r10, 0xc0
     1b7:      	cmp	rax, r9
     1ba:      	jne	0xe0 <mag_dot_vec3dpd_independent+0xe0>
     1c0:      	cmp	r8, rax
     1c3:      	je	0xa5 <mag_dot_vec3dpd_independent+0xa5>
     1c9:      	jmp	0x4f <mag_dot_vec3dpd_independent+0x4f>
0000000000000000 <dex_dot_vec3dpd_dependent>:
       0:      	test	r8, r8
       3:      	je	0x24 <dex_dot_vec3dpd_dependent+0x24>
       5:      	cmp	r8, 0x1
       9:      	jne	0x31 <dex_dot_vec3dpd_dependent+0x31>
       b:      	vmovsd	xmm1, qword ptr [rip]   # 0x13 <dex_dot_vec3dpd_dependent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@3fa0000000000000
      13:      	xor	eax, eax
      15:      	test	r8b, 0x1
      19:      	jne	0xbc <dex_dot_vec3dpd_dependent+0xbc>
      1f:      	jmp	0xe4 <dex_dot_vec3dpd_dependent+0xe4>
      24:      	vmovsd	xmm0, qword ptr [rip]   # 0x2c <dex_dot_vec3dpd_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      2c:      	vmovsd	qword ptr [rdx], xmm0
      30:      	ret
      31:      	mov	r9, r8
      34:      	and	r9, -0x2
      38:      	lea	r10, [rcx + 0x68]
      3c:      	vmovsd	xmm0, qword ptr [rip]   # 0x44 <dex_dot_vec3dpd_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      44:      	xor	eax, eax
      46:      	vmovsd	xmm1, qword ptr [rip]   # 0x4e <dex_dot_vec3dpd_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      4e:      	nop
      50:      	vmulsd	xmm0, xmm0, xmm1
      54:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x68]
      5a:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x48]
      60:      	vmovupd	xmm2, xmmword ptr [r10 - 0x60]
      66:      	vmovupd	xmm3, xmmword ptr [r10 - 0x20]
      6c:      	vmulpd	xmm2, xmm2, xmmword ptr [r10 - 0x40]
      72:      	vaddsd	xmm0, xmm0, xmm2
      76:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      7b:      	vaddsd	xmm0, xmm0, xmm2
      7f:      	vmulsd	xmm0, xmm0, xmm1
      83:      	vaddsd	xmm0, xmm0, qword ptr [r10 - 0x28]
      89:      	vmulsd	xmm0, xmm0, qword ptr [r10 - 0x8]
      8f:      	vmulpd	xmm2, xmm3, xmmword ptr [r10]
      94:      	vaddsd	xmm0, xmm0, xmm2
      98:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      9d:      	vaddsd	xmm0, xmm0, xmm2
      a1:      	add	rax, 0x2
      a5:      	sub	r10, -0x80
      a9:      	cmp	r9, rax
      ac:      	jne	0x50 <dex_dot_vec3dpd_dependent+0x50>
      ae:      	vmulsd	xmm1, xmm0, qword ptr [rip] # 0xb6 <dex_dot_vec3dpd_dependent+0xb6>
		00000000000000b2:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      b6:      	test	r8b, 0x1
      ba:      	je	0xe4 <dex_dot_vec3dpd_dependent+0xe4>
      bc:      	shl	rax, 0x6
      c0:      	vaddsd	xmm0, xmm1, qword ptr [rcx + rax]
      c5:      	vmulsd	xmm0, xmm0, qword ptr [rcx + rax + 0x20]
      cb:      	vmovupd	xmm1, xmmword ptr [rcx + rax + 0x8]
      d1:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx + rax + 0x28]
      d7:      	vaddsd	xmm0, xmm0, xmm1
      db:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
      e0:      	vaddsd	xmm0, xmm0, xmm1
      e4:      	vmovsd	qword ptr [rdx], xmm0
      e8:      	ret
0000000000000000 <mag_dot_vec3dpd_dependent>:
       0:      	test	r8, r8
       3:      	je	0x56 <mag_dot_vec3dpd_dependent+0x56>
       5:      	add	rcx, 0x20
       9:      	vmovsd	xmm2, qword ptr [rip]   # 0x11 <mag_dot_vec3dpd_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      11:      	vmovsd	xmm0, qword ptr [rip]   # 0x19 <mag_dot_vec3dpd_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      19:      	vxorpd	xmm1, xmm1, xmm1
      1d:      	nop	dword ptr [rax]
      20:      	vmulsd	xmm2, xmm2, xmm0
      24:      	vaddsd	xmm2, xmm2, qword ptr [rcx - 0x20]
      29:      	vmulsd	xmm2, xmm2, qword ptr [rcx - 0x8]
      2e:      	vaddsd	xmm2, xmm2, xmm1
      32:      	vmovupd	xmm3, xmmword ptr [rcx - 0x18]
      37:      	vmulpd	xmm3, xmm3, xmmword ptr [rcx]
      3b:      	vaddsd	xmm2, xmm2, xmm3
      3f:      	vshufpd	xmm3, xmm3, xmm3, 0x1   # xmm3 = xmm3[1,0]
      44:      	vaddsd	xmm2, xmm2, xmm3
      48:      	add	rcx, 0x30
      4c:      	dec	r8
      4f:      	jne	0x20 <mag_dot_vec3dpd_dependent+0x20>
      51:      	vmovsd	qword ptr [rdx], xmm2
      55:      	ret
      56:      	vmovsd	xmm2, qword ptr [rip]   # 0x5e <mag_dot_vec3dpd_dependent+0x5e>
		000000000000005a:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      5e:      	vmovsd	qword ptr [rdx], xmm2
      62:      	ret
0000000000000000 <dex_dot_vec4f_independent>:
       0:      	test	r8, r8
       3:      	je	0xa1 <dex_dot_vec4f_independent+0xa1>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_dot_vec4f_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x71 <dex_dot_vec4f_independent+0x71>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	lea	r10, [rcx + 0x30]
      1e:      	xor	eax, eax
      20:      	vmovaps	xmm0, xmmword ptr [r10 - 0x30]
      26:      	vmulps	xmm0, xmm0, xmmword ptr [r10 - 0x20]
      2c:      	vshufpd	xmm1, xmm0, xmm0, 0x1   # xmm1 = xmm0[1,0]
      31:      	vaddps	xmm0, xmm0, xmm1
      35:      	vmovshdup	xmm1, xmm0      # xmm1 = xmm0[1,1,3,3]
      39:      	vaddss	xmm0, xmm0, xmm1
      3d:      	vmovss	dword ptr [rdx + 4*rax], xmm0
      42:      	vmovaps	xmm0, xmmword ptr [r10 - 0x10]
      48:      	vmulps	xmm0, xmm0, xmmword ptr [r10]
      4d:      	vshufpd	xmm1, xmm0, xmm0, 0x1   # xmm1 = xmm0[1,0]
      52:      	vaddps	xmm0, xmm0, xmm1
      56:      	vmovshdup	xmm1, xmm0      # xmm1 = xmm0[1,1,3,3]
      5a:      	vaddss	xmm0, xmm0, xmm1
      5e:      	vmovss	dword ptr [rdx + 4*rax + 0x4], xmm0
      64:      	add	rax, 0x2
      68:      	add	r10, 0x40
      6c:      	cmp	r9, rax
      6f:      	jne	0x20 <dex_dot_vec4f_independent+0x20>
      71:      	test	r8b, 0x1
      75:      	je	0xa1 <dex_dot_vec4f_independent+0xa1>
      77:      	mov	r8, rax
      7a:      	shl	r8, 0x5
      7e:      	vmovaps	xmm0, xmmword ptr [rcx + r8]
      84:      	vmulps	xmm0, xmm0, xmmword ptr [rcx + r8 + 0x10]
      8b:      	vshufpd	xmm1, xmm0, xmm0, 0x1   # xmm1 = xmm0[1,0]
      90:      	vaddps	xmm0, xmm0, xmm1
      94:      	vmovshdup	xmm1, xmm0      # xmm1 = xmm0[1,1,3,3]
      98:      	vaddss	xmm0, xmm0, xmm1
      9c:      	vmovss	dword ptr [rdx + 4*rax], xmm0
      a1:      	ret
0000000000000000 <mag_dot_vec4f_independent>:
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
      4b:      	je	0xd4 <mag_dot_vec4f_independent+0xd4>
      51:      	cmp	r8, 0x8
      55:      	jb	0x7b <mag_dot_vec4f_independent+0x7b>
      57:      	lea	rax, [rdx + 4*r8]
      5b:      	mov	r9, r8
      5e:      	shl	r9, 0x5
      62:      	add	r9, rcx
      65:      	cmp	rdx, r9
      68:      	setb	r9b
      6c:      	cmp	rcx, rax
      6f:      	setb	al
      72:      	test	r9b, al
      75:      	je	0x120 <mag_dot_vec4f_independent+0x120>
      7b:      	xor	eax, eax
      7d:      	mov	r9, rax
      80:      	shl	r9, 0x5
      84:      	add	rcx, r9
      87:      	add	rcx, 0x18
      8b:      	vxorps	xmm0, xmm0, xmm0
      8f:      	nop
      90:      	vmovsd	xmm1, qword ptr [rcx - 0x18]
      95:      	vmovsd	xmm2, qword ptr [rcx - 0x10]
      9a:      	vmovsd	xmm3, qword ptr [rcx - 0x8]
      9f:      	vmulps	xmm1, xmm1, xmm3
      a3:      	vmovsd	xmm3, qword ptr [rcx]
      a7:      	vmulps	xmm2, xmm2, xmm3
      ab:      	vaddss	xmm3, xmm1, xmm0
      af:      	vmovshdup	xmm1, xmm1      # xmm1 = xmm1[1,1,3,3]
      b3:      	vaddss	xmm1, xmm3, xmm1
      b7:      	vaddss	xmm1, xmm1, xmm2
      bb:      	vmovshdup	xmm2, xmm2      # xmm2 = xmm2[1,1,3,3]
      bf:      	vaddss	xmm1, xmm1, xmm2
      c3:      	vmovss	dword ptr [rdx + 4*rax], xmm1
      c8:      	inc	rax
      cb:      	add	rcx, 0x20
      cf:      	cmp	r8, rax
      d2:      	jne	0x90 <mag_dot_vec4f_independent+0x90>
      d4:      	vmovaps	xmm6, xmmword ptr [rsp]
      d9:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      df:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      e5:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      eb:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      f1:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
      f7:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
      fd:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     103:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     10c:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     115:      	add	rsp, 0xa8
     11c:      	vzeroupper
     11f:      	ret
     120:      	mov	rax, r8
     123:      	and	rax, -0x8
     127:      	xor	r9d, r9d
     12a:      	vxorps	xmm0, xmm0, xmm0
     12e:      	mov	r10, rcx
     131:      	nop	word ptr cs:[rax + rax]
     140:      	vmovups	ymm1, ymmword ptr [r10 + 0x60]
     146:      	vmovups	ymm2, ymmword ptr [r10 + 0x40]
     14c:      	vmovups	xmm8, xmmword ptr [r10 + 0xa0]
     155:      	vmovups	xmm9, xmmword ptr [r10 + 0x80]
     15e:      	vunpcklps	xmm3, xmm9, xmm8 # xmm3 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     163:      	vinsertf128	ymm3, ymm0, xmm3, 0x1
     169:      	vmovups	xmm5, xmmword ptr [r10 + 0xc0]
     172:      	vmovups	xmm11, xmmword ptr [r10 + 0xe0]
     17b:      	vmovlhps	xmm4, xmm11, xmm5       # xmm4 = xmm11[0],xmm5[0]
     17f:      	vshufps	xmm4, xmm4, xmm4, 0x24  # xmm4 = xmm4[0,1,2,0]
     184:      	vinsertf128	ymm4, ymm0, xmm4, 0x1
     18a:      	vblendps	ymm3, ymm3, ymm4, 0xc0  # ymm3 = ymm3[0,1,2,3,4,5],ymm4[6,7]
     190:      	vmovups	xmm13, xmmword ptr [r10]
     195:      	vmovups	xmm14, xmmword ptr [r10 + 0x20]
     19b:      	vmovups	xmm12, xmmword ptr [r10 + 0x40]
     1a1:      	vmovups	xmm15, xmmword ptr [r10 + 0x60]
     1a7:      	vmovlhps	xmm4, xmm15, xmm12      # xmm4 = xmm15[0],xmm12[0]
     1ac:      	vunpcklps	xmm6, xmm13, xmm14 # xmm6 = xmm13[0],xmm14[0],xmm13[1],xmm14[1]
     1b1:      	vshufps	xmm4, xmm6, xmm4, 0x24  # xmm4 = xmm6[0,1],xmm4[2,0]
     1b6:      	vblendps	ymm10, ymm3, ymm4, 0xf  # ymm10 = ymm4[0,1,2,3],ymm3[4,5,6,7]
     1bc:      	vunpcklps	xmm3, xmm5, xmm11 # xmm3 = xmm5[0],xmm11[0],xmm5[1],xmm11[1]
     1c1:      	vinsertf128	ymm3, ymm0, xmm3, 0x1
     1c7:      	vinsertps	xmm4, xmm8, xmm9, 0x4c # xmm4 = xmm9[1],xmm8[1],zero,zero
     1cd:      	vinsertf128	ymm4, ymm0, xmm4, 0x1
     1d3:      	vblendps	ymm3, ymm4, ymm3, 0xc0  # ymm3 = ymm4[0,1,2,3,4,5],ymm3[6,7]
     1d9:      	vunpcklps	xmm4, xmm12, xmm15 # xmm4 = xmm12[0],xmm15[0],xmm12[1],xmm15[1]
     1de:      	vinsertps	xmm6, xmm14, xmm13, 0x4c # xmm6 = xmm13[1],xmm14[1],zero,zero
     1e4:      	vblendps	xmm4, xmm4, xmm6, 0x3   # xmm4 = xmm6[0,1],xmm4[2,3]
     1ea:      	vblendps	ymm7, ymm3, ymm4, 0xf   # ymm7 = ymm4[0,1,2,3],ymm3[4,5,6,7]
     1f0:      	vinsertps	xmm3, xmm5, xmm11, 0xb3 # xmm3 = zero,zero,xmm5[2],xmm11[2]
     1f6:      	vinsertf128	ymm3, ymm0, xmm3, 0x1
     1fc:      	vunpckhps	xmm4, xmm9, xmm8 # xmm4 = xmm9[2],xmm8[2],xmm9[3],xmm8[3]
     201:      	vinsertf128	ymm4, ymm0, xmm4, 0x1
     207:      	vblendps	ymm4, ymm4, ymm3, 0xc0  # ymm4 = ymm4[0,1,2,3,4,5],ymm3[6,7]
     20d:      	vinsertps	xmm3, xmm12, xmm15, 0xb3 # xmm3 = zero,zero,xmm12[2],xmm15[2]
     213:      	vunpckhps	xmm6, xmm13, xmm14 # xmm6 = xmm13[2],xmm14[2],xmm13[3],xmm14[3]
     218:      	vblendps	xmm6, xmm3, xmm6, 0x3   # xmm6 = xmm6[0,1],xmm3[2,3]
     21e:      	vmovups	ymm3, ymmword ptr [r10 + 0x20]
     224:      	vblendps	ymm6, ymm4, ymm6, 0xf   # ymm6 = ymm6[0,1,2,3],ymm4[4,5,6,7]
     22a:      	vmovups	ymm4, ymmword ptr [r10]
     22f:      	vunpckhps	xmm11, xmm5, xmm11 # xmm11 = xmm5[2],xmm11[2],xmm5[3],xmm11[3]
     234:      	vmovups	ymm5, ymmword ptr [r10 + 0xa0]
     23d:      	vshufps	xmm8, xmm8, xmm9, 0x33  # xmm8 = xmm8[3,0],xmm9[3,0]
     243:      	vmovups	ymm9, ymmword ptr [r10 + 0x80]
     24c:      	vinsertf128	ymm11, ymm0, xmm11, 0x1
     252:      	vshufps	xmm8, xmm8, xmm8, 0xe2  # xmm8 = xmm8[2,0,2,3]
     258:      	vinsertf128	ymm8, ymm0, xmm8, 0x1
     25e:      	vblendps	ymm8, ymm8, ymm11, 0xc0 # ymm8 = ymm8[0,1,2,3,4,5],ymm11[6,7]
     264:      	vmovups	ymm11, ymmword ptr [r10 + 0xc0]
     26d:      	vunpckhps	xmm15, xmm12, xmm15 # xmm15 = xmm12[2],xmm15[2],xmm12[3],xmm15[3]
     272:      	vmovups	ymm12, ymmword ptr [r10 + 0xe0]
     27b:      	vshufps	xmm13, xmm14, xmm13, 0x33 # xmm13 = xmm14[3,0],xmm13[3,0]
     281:      	vshufps	xmm13, xmm13, xmm15, 0xe2 # xmm13 = xmm13[2,0],xmm15[2,3]
     287:      	vblendps	ymm8, ymm8, ymm13, 0xf  # ymm8 = ymm13[0,1,2,3],ymm8[4,5,6,7]
     28d:      	vunpcklpd	ymm13, ymm12, ymm11 # ymm13 = ymm12[0],ymm11[0],ymm12[2],ymm11[2]
     292:      	vunpcklps	ymm14, ymm9, ymm5 # ymm14 = ymm9[0],ymm5[0],ymm9[1],ymm5[1],ymm9[4],ymm5[4],ymm9[5],ymm5[5]
     296:      	vshufps	ymm13, ymm14, ymm13, 0x24 # ymm13 = ymm14[0,1],ymm13[2,0],ymm14[4,5],ymm13[6,4]
     29c:      	vunpcklps	ymm14, ymm4, ymm3 # ymm14 = ymm4[0],ymm3[0],ymm4[1],ymm3[1],ymm4[4],ymm3[4],ymm4[5],ymm3[5]
     2a0:      	vextractf128	xmm14, ymm14, 0x1
     2a6:      	vunpcklps	ymm15, ymm2, ymm1 # ymm15 = ymm2[0],ymm1[0],ymm2[1],ymm1[1],ymm2[4],ymm1[4],ymm2[5],ymm1[5]
     2aa:      	vpermpd	ymm15, ymm15, 0xaa      # ymm15 = ymm15[2,2,2,2]
     2b0:      	vblendps	xmm14, xmm15, xmm14, 0x3 # xmm14 = xmm14[0,1],xmm15[2,3]
     2b6:      	vblendps	ymm13, ymm13, ymm14, 0xf # ymm13 = ymm14[0,1,2,3],ymm13[4,5,6,7]
     2bc:      	vmulps	ymm10, ymm10, ymm13
     2c1:      	vunpcklps	ymm13, ymm11, ymm12 # ymm13 = ymm11[0],ymm12[0],ymm11[1],ymm12[1],ymm11[4],ymm12[4],ymm11[5],ymm12[5]
     2c6:      	vshufps	ymm14, ymm5, ymm9, 0x11 # ymm14 = ymm5[1,0],ymm9[1,0],ymm5[5,4],ymm9[5,4]
     2cc:      	vshufps	ymm13, ymm14, ymm13, 0xe2 # ymm13 = ymm14[2,0],ymm13[2,3],ymm14[6,4],ymm13[6,7]
     2d2:      	vshufps	ymm14, ymm3, ymm4, 0x11 # ymm14 = ymm3[1,0],ymm4[1,0],ymm3[5,4],ymm4[5,4]
     2d7:      	vextractf128	xmm14, ymm14, 0x1
     2dd:      	vshufps	ymm15, ymm1, ymm2, 0x11 # ymm15 = ymm1[1,0],ymm2[1,0],ymm1[5,4],ymm2[5,4]
     2e2:      	vshufps	ymm15, ymm15, ymm15, 0xe2 # ymm15 = ymm15[2,0,2,3,6,4,6,7]
     2e8:      	vpermpd	ymm15, ymm15, 0xaa      # ymm15 = ymm15[2,2,2,2]
     2ee:      	vshufps	xmm14, xmm14, xmm15, 0xe2 # xmm14 = xmm14[2,0],xmm15[2,3]
     2f4:      	vaddps	ymm10, ymm10, ymm0
     2f8:      	vblendps	ymm13, ymm13, ymm14, 0xf # ymm13 = ymm14[0,1,2,3],ymm13[4,5,6,7]
     2fe:      	vmulps	ymm7, ymm13, ymm7
     302:      	vaddps	ymm7, ymm10, ymm7
     306:      	vunpckhpd	ymm10, ymm12, ymm11 # ymm10 = ymm12[1],ymm11[1],ymm12[3],ymm11[3]
     30b:      	vunpckhps	ymm13, ymm9, ymm5 # ymm13 = ymm9[2],ymm5[2],ymm9[3],ymm5[3],ymm9[6],ymm5[6],ymm9[7],ymm5[7]
     30f:      	vshufps	ymm10, ymm13, ymm10, 0x24 # ymm10 = ymm13[0,1],ymm10[2,0],ymm13[4,5],ymm10[6,4]
     315:      	vunpckhps	ymm13, ymm4, ymm3 # ymm13 = ymm4[2],ymm3[2],ymm4[3],ymm3[3],ymm4[6],ymm3[6],ymm4[7],ymm3[7]
     319:      	vextractf128	xmm13, ymm13, 0x1
     31f:      	vunpckhps	ymm14, ymm2, ymm1 # ymm14 = ymm2[2],ymm1[2],ymm2[3],ymm1[3],ymm2[6],ymm1[6],ymm2[7],ymm1[7]
     323:      	vpermpd	ymm14, ymm14, 0xaa      # ymm14 = ymm14[2,2,2,2]
     329:      	vblendps	xmm13, xmm14, xmm13, 0x3 # xmm13 = xmm13[0,1],xmm14[2,3]
     32f:      	vblendps	ymm10, ymm10, ymm13, 0xf # ymm10 = ymm13[0,1,2,3],ymm10[4,5,6,7]
     335:      	vmulps	ymm6, ymm10, ymm6
     339:      	vaddps	ymm6, ymm7, ymm6
     33d:      	vunpckhps	ymm7, ymm11, ymm12 # ymm7 = ymm11[2],ymm12[2],ymm11[3],ymm12[3],ymm11[6],ymm12[6],ymm11[7],ymm12[7]
     342:      	vshufps	ymm5, ymm5, ymm9, 0x33  # ymm5 = ymm5[3,0],ymm9[3,0],ymm5[7,4],ymm9[7,4]
     348:      	vshufps	ymm5, ymm5, ymm7, 0xe2  # ymm5 = ymm5[2,0],ymm7[2,3],ymm5[6,4],ymm7[6,7]
     34d:      	vshufps	ymm3, ymm3, ymm4, 0x33  # ymm3 = ymm3[3,0],ymm4[3,0],ymm3[7,4],ymm4[7,4]
     352:      	vshufps	ymm1, ymm1, ymm2, 0x33  # ymm1 = ymm1[3,0],ymm2[3,0],ymm1[7,4],ymm2[7,4]
     357:      	vextractf128	xmm2, ymm3, 0x1
     35d:      	vshufps	ymm1, ymm1, ymm1, 0xe2  # ymm1 = ymm1[2,0,2,3,6,4,6,7]
     362:      	vpermpd	ymm1, ymm1, 0xaa        # ymm1 = ymm1[2,2,2,2]
     368:      	vshufps	xmm1, xmm2, xmm1, 0xe2  # xmm1 = xmm2[2,0],xmm1[2,3]
     36d:      	vblendps	ymm1, ymm5, ymm1, 0xf   # ymm1 = ymm1[0,1,2,3],ymm5[4,5,6,7]
     373:      	vmulps	ymm1, ymm8, ymm1
     377:      	vaddps	ymm1, ymm6, ymm1
     37b:      	vmovups	ymmword ptr [rdx + 4*r9], ymm1
     381:      	add	r9, 0x8
     385:      	add	r10, 0x100
     38c:      	cmp	rax, r9
     38f:      	jne	0x140 <mag_dot_vec4f_independent+0x140>
     395:      	cmp	r8, rax
     398:      	je	0xd4 <mag_dot_vec4f_independent+0xd4>
     39e:      	jmp	0x7d <mag_dot_vec4f_independent+0x7d>
0000000000000000 <dex_dot_vec4f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x58 <dex_dot_vec4f_dependent+0x58>
       5:      	add	rcx, 0x10
       9:      	vmovss	xmm1, dword ptr [rip]   # 0x11 <dex_dot_vec4f_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	vmovss	xmm0, dword ptr [rip]   # 0x19 <dex_dot_vec4f_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e000000
      19:      	nop	dword ptr [rax]
      20:      	vmulss	xmm1, xmm1, xmm0
      24:      	vaddss	xmm1, xmm1, dword ptr [rcx - 0x10]
      29:      	vinsertps	xmm1, xmm1, dword ptr [rcx - 0xc], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
      30:      	vmovhps	xmm1, xmm1, qword ptr [rcx - 0x8] # xmm1 = xmm1[0,1],mem[0,1]
      35:      	vmulps	xmm1, xmm1, xmmword ptr [rcx]
      39:      	vshufpd	xmm2, xmm1, xmm1, 0x1   # xmm2 = xmm1[1,0]
      3e:      	vaddps	xmm1, xmm1, xmm2
      42:      	vmovshdup	xmm2, xmm1      # xmm2 = xmm1[1,1,3,3]
      46:      	vaddss	xmm1, xmm1, xmm2
      4a:      	add	rcx, 0x20
      4e:      	dec	r8
      51:      	jne	0x20 <dex_dot_vec4f_dependent+0x20>
      53:      	vmovss	dword ptr [rdx], xmm1
      57:      	ret
      58:      	vmovss	xmm1, dword ptr [rip]   # 0x60 <dex_dot_vec4f_dependent+0x60>
		000000000000005c:  IMAGE_REL_AMD64_REL32	__real@3e800000
      60:      	vmovss	dword ptr [rdx], xmm1
      64:      	ret
0000000000000000 <mag_dot_vec4f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x67 <mag_dot_vec4f_dependent+0x67>
       5:      	add	rcx, 0x18
       9:      	vmovss	xmm2, dword ptr [rip]   # 0x11 <mag_dot_vec4f_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	vmovss	xmm0, dword ptr [rip]   # 0x19 <mag_dot_vec4f_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3e000000
      19:      	vxorps	xmm1, xmm1, xmm1
      1d:      	nop	dword ptr [rax]
      20:      	vmovss	xmm3, dword ptr [rcx - 0x14]
      25:      	vmulss	xmm2, xmm2, xmm0
      29:      	vaddss	xmm2, xmm2, dword ptr [rcx - 0x18]
      2e:      	vmulss	xmm2, xmm2, dword ptr [rcx - 0x8]
      33:      	vaddss	xmm2, xmm2, xmm1
      37:      	vmulss	xmm3, xmm3, dword ptr [rcx - 0x4]
      3c:      	vaddss	xmm2, xmm2, xmm3
      40:      	vmovsd	xmm3, qword ptr [rcx - 0x10]
      45:      	vmovsd	xmm4, qword ptr [rcx]
      49:      	vmulps	xmm3, xmm3, xmm4
      4d:      	vaddss	xmm2, xmm2, xmm3
      51:      	vmovshdup	xmm3, xmm3      # xmm3 = xmm3[1,1,3,3]
      55:      	vaddss	xmm2, xmm2, xmm3
      59:      	add	rcx, 0x20
      5d:      	dec	r8
      60:      	jne	0x20 <mag_dot_vec4f_dependent+0x20>
      62:      	vmovss	dword ptr [rdx], xmm2
      66:      	ret
      67:      	vmovss	xmm2, dword ptr [rip]   # 0x6f <mag_dot_vec4f_dependent+0x6f>
		000000000000006b:  IMAGE_REL_AMD64_REL32	__real@3e800000
      6f:      	vmovss	dword ptr [rdx], xmm2
      73:      	ret
0000000000000000 <dex_dot_vec4d_independent>:
       0:      	test	r8, r8
       3:      	je	0xa7 <dex_dot_vec4d_independent+0xa7>
       9:      	cmp	r8, 0x1
       d:      	jne	0x13 <dex_dot_vec4d_independent+0x13>
       f:      	xor	eax, eax
      11:      	jmp	0x75 <dex_dot_vec4d_independent+0x75>
      13:      	mov	r9, r8
      16:      	and	r9, -0x2
      1a:      	lea	r10, [rcx + 0x60]
      1e:      	xor	eax, eax
      20:      	vmovapd	ymm0, ymmword ptr [r10 - 0x60]
      26:      	vmulpd	ymm0, ymm0, ymmword ptr [r10 - 0x40]
      2c:      	vextractf128	xmm1, ymm0, 0x1
      32:      	vaddpd	xmm0, xmm0, xmm1
      36:      	vshufpd	xmm1, xmm0, xmm0, 0x1   # xmm1 = xmm0[1,0]
      3b:      	vaddsd	xmm0, xmm0, xmm1
      3f:      	vmovsd	qword ptr [rdx + 8*rax], xmm0
      44:      	vmovapd	ymm0, ymmword ptr [r10 - 0x20]
      4a:      	vmulpd	ymm0, ymm0, ymmword ptr [r10]
      4f:      	vextractf128	xmm1, ymm0, 0x1
      55:      	vaddpd	xmm0, xmm0, xmm1
      59:      	vshufpd	xmm1, xmm0, xmm0, 0x1   # xmm1 = xmm0[1,0]
      5e:      	vaddsd	xmm0, xmm0, xmm1
      62:      	vmovsd	qword ptr [rdx + 8*rax + 0x8], xmm0
      68:      	add	rax, 0x2
      6c:      	sub	r10, -0x80
      70:      	cmp	r9, rax
      73:      	jne	0x20 <dex_dot_vec4d_independent+0x20>
      75:      	test	r8b, 0x1
      79:      	je	0xa7 <dex_dot_vec4d_independent+0xa7>
      7b:      	mov	r8, rax
      7e:      	shl	r8, 0x6
      82:      	vmovapd	ymm0, ymmword ptr [rcx + r8]
      88:      	vmulpd	ymm0, ymm0, ymmword ptr [rcx + r8 + 0x20]
      8f:      	vextractf128	xmm1, ymm0, 0x1
      95:      	vaddpd	xmm0, xmm0, xmm1
      99:      	vshufpd	xmm1, xmm0, xmm0, 0x1   # xmm1 = xmm0[1,0]
      9e:      	vaddsd	xmm0, xmm0, xmm1
      a2:      	vmovsd	qword ptr [rdx + 8*rax], xmm0
      a7:      	vzeroupper
      aa:      	ret
0000000000000000 <mag_dot_vec4d_independent>:
       0:      	sub	rsp, 0x18
       4:      	vmovapd	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0x8e <mag_dot_vec4d_independent+0x8e>
      12:      	cmp	r8, 0x4
      16:      	jb	0x38 <mag_dot_vec4d_independent+0x38>
      18:      	lea	rax, [rdx + 8*r8]
      1c:      	mov	r9, r8
      1f:      	shl	r9, 0x6
      23:      	add	r9, rcx
      26:      	cmp	rdx, r9
      29:      	setb	r9b
      2d:      	cmp	rcx, rax
      30:      	setb	al
      33:      	test	r9b, al
      36:      	je	0x9b <mag_dot_vec4d_independent+0x9b>
      38:      	xor	eax, eax
      3a:      	mov	r9, rax
      3d:      	shl	r9, 0x6
      41:      	add	rcx, r9
      44:      	add	rcx, 0x30
      48:      	vxorpd	xmm0, xmm0, xmm0
      4c:      	nop	dword ptr [rax]
      50:      	vmovupd	xmm1, xmmword ptr [rcx - 0x30]
      55:      	vmovupd	xmm2, xmmword ptr [rcx - 0x20]
      5a:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx - 0x10]
      5f:      	vaddsd	xmm3, xmm1, xmm0
      63:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
      68:      	vmulpd	xmm2, xmm2, xmmword ptr [rcx]
      6c:      	vaddsd	xmm1, xmm3, xmm1
      70:      	vaddsd	xmm1, xmm1, xmm2
      74:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      79:      	vaddsd	xmm1, xmm1, xmm2
      7d:      	vmovsd	qword ptr [rdx + 8*rax], xmm1
      82:      	inc	rax
      85:      	add	rcx, 0x40
      89:      	cmp	r8, rax
      8c:      	jne	0x50 <mag_dot_vec4d_independent+0x50>
      8e:      	vmovaps	xmm6, xmmword ptr [rsp]
      93:      	add	rsp, 0x18
      97:      	vzeroupper
      9a:      	ret
      9b:      	mov	rax, r8
      9e:      	and	rax, -0x4
      a2:      	lea	r9, [rcx + 0xf8]
      a9:      	xor	r10d, r10d
      ac:      	vxorpd	xmm0, xmm0, xmm0
      b0:      	vmovsd	xmm1, qword ptr [r9 - 0x78]
      b6:      	vmovhpd	xmm2, xmm1, qword ptr [r9 - 0x38] # xmm2 = xmm1[0],mem[0]
      bc:      	vmovsd	xmm1, qword ptr [r9 - 0xf8]
      c5:      	vmovsd	xmm3, qword ptr [r9 - 0xf0]
      ce:      	vmovsd	xmm4, qword ptr [r9 - 0xe8]
      d7:      	vmovhpd	xmm5, xmm1, qword ptr [r9 - 0xb8] # xmm5 = xmm1[0],mem[0]
      e0:      	vmovsd	xmm1, qword ptr [r9 - 0xe0]
      e9:      	vmovsd	xmm6, qword ptr [r9 - 0x58]
      ef:      	vmovhpd	xmm6, xmm6, qword ptr [r9 - 0x18] # xmm6 = xmm6[0],mem[0]
      f5:      	vinsertf128	ymm2, ymm5, xmm2, 0x1
      fb:      	vmovsd	xmm5, qword ptr [r9 - 0xd8]
     104:      	vmovhpd	xmm5, xmm5, qword ptr [r9 - 0x98] # xmm5 = xmm5[0],mem[0]
     10d:      	vinsertf128	ymm5, ymm5, xmm6, 0x1
     113:      	vmulpd	ymm2, ymm2, ymm5
     117:      	vaddpd	ymm2, ymm2, ymm0
     11b:      	vmovsd	xmm5, qword ptr [r9 - 0x70]
     121:      	vmovhpd	xmm5, xmm5, qword ptr [r9 - 0x30] # xmm5 = xmm5[0],mem[0]
     127:      	vmovhpd	xmm3, xmm3, qword ptr [r9 - 0xb0] # xmm3 = xmm3[0],mem[0]
     130:      	vinsertf128	ymm3, ymm3, xmm5, 0x1
     136:      	vmovsd	xmm5, qword ptr [r9 - 0x50]
     13c:      	vmovhpd	xmm5, xmm5, qword ptr [r9 - 0x10] # xmm5 = xmm5[0],mem[0]
     142:      	vmovsd	xmm6, qword ptr [r9 - 0xd0]
     14b:      	vmovhpd	xmm6, xmm6, qword ptr [r9 - 0x90] # xmm6 = xmm6[0],mem[0]
     154:      	vinsertf128	ymm5, ymm6, xmm5, 0x1
     15a:      	vmulpd	ymm3, ymm3, ymm5
     15e:      	vmovsd	xmm5, qword ptr [r9 - 0x68]
     164:      	vmovhpd	xmm5, xmm5, qword ptr [r9 - 0x28] # xmm5 = xmm5[0],mem[0]
     16a:      	vaddpd	ymm2, ymm2, ymm3
     16e:      	vmovhpd	xmm3, xmm4, qword ptr [r9 - 0xa8] # xmm3 = xmm4[0],mem[0]
     177:      	vinsertf128	ymm3, ymm3, xmm5, 0x1
     17d:      	vmovsd	xmm4, qword ptr [r9 - 0x48]
     183:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x8] # xmm4 = xmm4[0],mem[0]
     189:      	vmovsd	xmm5, qword ptr [r9 - 0xc8]
     192:      	vmovhpd	xmm5, xmm5, qword ptr [r9 - 0x88] # xmm5 = xmm5[0],mem[0]
     19b:      	vinsertf128	ymm4, ymm5, xmm4, 0x1
     1a1:      	vmovsd	xmm5, qword ptr [r9 - 0x60]
     1a7:      	vmovhpd	xmm5, xmm5, qword ptr [r9 - 0x20] # xmm5 = xmm5[0],mem[0]
     1ad:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0xa0] # xmm1 = xmm1[0],mem[0]
     1b6:      	vmulpd	ymm3, ymm3, ymm4
     1ba:      	vmovsd	xmm4, qword ptr [r9 - 0x40]
     1c0:      	vmovhpd	xmm4, xmm4, qword ptr [r9] # xmm4 = xmm4[0],mem[0]
     1c5:      	vaddpd	ymm2, ymm2, ymm3
     1c9:      	vmovsd	xmm3, qword ptr [r9 - 0xc0]
     1d2:      	vmovhpd	xmm3, xmm3, qword ptr [r9 - 0x80] # xmm3 = xmm3[0],mem[0]
     1d8:      	vinsertf128	ymm1, ymm1, xmm5, 0x1
     1de:      	vinsertf128	ymm3, ymm3, xmm4, 0x1
     1e4:      	vmulpd	ymm1, ymm1, ymm3
     1e8:      	vaddpd	ymm1, ymm2, ymm1
     1ec:      	vmovupd	ymmword ptr [rdx + 8*r10], ymm1
     1f2:      	add	r10, 0x4
     1f6:      	add	r9, 0x100
     1fd:      	cmp	rax, r10
     200:      	jne	0xb0 <mag_dot_vec4d_independent+0xb0>
     206:      	cmp	r8, rax
     209:      	je	0x8e <mag_dot_vec4d_independent+0x8e>
     20f:      	jmp	0x3a <mag_dot_vec4d_independent+0x3a>
0000000000000000 <dex_dot_vec4d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x6e <dex_dot_vec4d_dependent+0x6e>
       5:      	add	rcx, 0x20
       9:      	vmovsd	xmm1, qword ptr [rip]   # 0x11 <dex_dot_vec4d_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      11:      	vmovsd	xmm0, qword ptr [rip]   # 0x19 <dex_dot_vec4d_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      19:      	nop	dword ptr [rax]
      20:      	vmovupd	xmm2, xmmword ptr [rcx - 0x18]
      25:      	vmulsd	xmm1, xmm1, xmm0
      29:      	vaddsd	xmm1, xmm1, qword ptr [rcx - 0x20]
      2e:      	vpermpd	ymm2, ymm2, 0xd0        # ymm2 = ymm2[0,0,1,3]
      34:      	vblendpd	ymm1, ymm2, ymm1, 0x1   # ymm1 = ymm1[0],ymm2[1,2,3]
      3a:      	vbroadcastsd	ymm2, qword ptr [rcx - 0x8]
      40:      	vblendpd	ymm1, ymm1, ymm2, 0x8   # ymm1 = ymm1[0,1,2],ymm2[3]
      46:      	vmulpd	ymm1, ymm1, ymmword ptr [rcx]
      4a:      	vextractf128	xmm2, ymm1, 0x1
      50:      	vaddpd	xmm1, xmm1, xmm2
      54:      	vshufpd	xmm2, xmm1, xmm1, 0x1   # xmm2 = xmm1[1,0]
      59:      	vaddsd	xmm1, xmm1, xmm2
      5d:      	add	rcx, 0x40
      61:      	dec	r8
      64:      	jne	0x20 <dex_dot_vec4d_dependent+0x20>
      66:      	vmovsd	qword ptr [rdx], xmm1
      6a:      	vzeroupper
      6d:      	ret
      6e:      	vmovsd	xmm1, qword ptr [rip]   # 0x76 <dex_dot_vec4d_dependent+0x76>
		0000000000000072:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      76:      	vmovsd	qword ptr [rdx], xmm1
      7a:      	ret
0000000000000000 <mag_dot_vec4d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x64 <mag_dot_vec4d_dependent+0x64>
       5:      	add	rcx, 0x30
       9:      	vmovsd	xmm2, qword ptr [rip]   # 0x11 <mag_dot_vec4d_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      11:      	vmovsd	xmm0, qword ptr [rip]   # 0x19 <mag_dot_vec4d_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3fc0000000000000
      19:      	vxorpd	xmm1, xmm1, xmm1
      1d:      	nop	dword ptr [rax]
      20:      	vmovsd	xmm3, qword ptr [rcx - 0x28]
      25:      	vmulsd	xmm2, xmm2, xmm0
      29:      	vaddsd	xmm2, xmm2, qword ptr [rcx - 0x30]
      2e:      	vmulsd	xmm2, xmm2, qword ptr [rcx - 0x10]
      33:      	vaddsd	xmm2, xmm2, xmm1
      37:      	vmulsd	xmm3, xmm3, qword ptr [rcx - 0x8]
      3c:      	vaddsd	xmm2, xmm2, xmm3
      40:      	vmovupd	xmm3, xmmword ptr [rcx - 0x20]
      45:      	vmulpd	xmm3, xmm3, xmmword ptr [rcx]
      49:      	vaddsd	xmm2, xmm2, xmm3
      4d:      	vshufpd	xmm3, xmm3, xmm3, 0x1   # xmm3 = xmm3[1,0]
      52:      	vaddsd	xmm2, xmm2, xmm3
      56:      	add	rcx, 0x40
      5a:      	dec	r8
      5d:      	jne	0x20 <mag_dot_vec4d_dependent+0x20>
      5f:      	vmovsd	qword ptr [rdx], xmm2
      63:      	ret
      64:      	vmovsd	xmm2, qword ptr [rip]   # 0x6c <mag_dot_vec4d_dependent+0x6c>
		0000000000000068:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      6c:      	vmovsd	qword ptr [rdx], xmm2
      70:      	ret
0000000000000000 <dex_point_matrix4f_independent>:
       0:      	test	r8, r8
       3:      	je	0x55 <dex_point_matrix4f_independent+0x55>
       5:      	add	rcx, 0x48
       9:      	add	rdx, 0x8
       d:      	nop	dword ptr [rax]
      10:      	vbroadcastss	xmm0, dword ptr [rcx]
      15:      	vmulps	xmm0, xmm0, xmmword ptr [rcx - 0x28]
      1a:      	vbroadcastss	xmm1, dword ptr [rcx - 0x4]
      20:      	vmulps	xmm1, xmm1, xmmword ptr [rcx - 0x38]
      25:      	vbroadcastss	xmm2, dword ptr [rcx - 0x8]
      2b:      	vmulps	xmm2, xmm2, xmmword ptr [rcx - 0x48]
      30:      	vaddps	xmm1, xmm1, xmm2
      34:      	vaddps	xmm0, xmm0, xmm1
      38:      	vaddps	xmm0, xmm0, xmmword ptr [rcx - 0x18]
      3d:      	vmovlps	qword ptr [rdx - 0x8], xmm0
      42:      	vextractps	dword ptr [rdx], xmm0, 0x2
      48:      	add	rcx, 0x50
      4c:      	add	rdx, 0x10
      50:      	dec	r8
      53:      	jne	0x10 <dex_point_matrix4f_independent+0x10>
      55:      	ret
0000000000000000 <mag_point_matrix4f_independent>:
       0:      	sub	rsp, 0x118
       7:      	vmovaps	xmmword ptr [rsp + 0x100], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0xf0], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm13
      22:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm12
      2b:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm11
      34:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm10
      3d:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm9
      46:      	vmovaps	xmmword ptr [rsp + 0x90], xmm8
      4f:      	vmovaps	xmmword ptr [rsp + 0x80], xmm7
      58:      	vmovaps	xmmword ptr [rsp + 0x70], xmm6
      5e:      	test	r8, r8
      61:      	je	0x18a <mag_point_matrix4f_independent+0x18a>
      67:      	cmp	r8, 0x8
      6b:      	jb	0x8e <mag_point_matrix4f_independent+0x8e>
      6d:      	imul	rax, r8, 0x4c
      71:      	add	rax, rcx
      74:      	cmp	rdx, rax
      77:      	jae	0x1ec <mag_point_matrix4f_independent+0x1ec>
      7d:      	lea	rax, [r8 + 2*r8]
      81:      	lea	rax, [rdx + 4*rax]
      85:      	cmp	rcx, rax
      88:      	jae	0x1ec <mag_point_matrix4f_independent+0x1ec>
      8e:      	xor	eax, eax
      90:      	imul	r9, rax, 0x4c
      94:      	add	rcx, r9
      97:      	add	rcx, 0x48
      9b:      	lea	r9, [rax + 2*rax]
      9f:      	lea	rdx, [rdx + 4*r9]
      a3:      	add	rdx, 0x8
      a7:      	sub	r8, rax
      aa:      	vxorps	xmm0, xmm0, xmm0
      ae:      	vxorps	xmm1, xmm1, xmm1
      b2:      	nop	word ptr cs:[rax + rax]
      c0:      	vmovss	xmm2, dword ptr [rcx]
      c4:      	vmulss	xmm3, xmm2, dword ptr [rcx - 0x20]
      c9:      	vmulss	xmm4, xmm2, dword ptr [rcx - 0x1c]
      ce:      	vmovss	xmm5, dword ptr [rcx - 0x4]
      d3:      	vmovsd	xmm6, qword ptr [rcx - 0x8]
      d8:      	vmovsd	xmm7, qword ptr [rcx - 0x48]
      dd:      	vmovsd	xmm8, qword ptr [rcx - 0x38]
      e2:      	vmovsd	xmm9, qword ptr [rcx - 0x28]
      e7:      	vmovsd	xmm10, qword ptr [rcx - 0x18]
      ec:      	vinsertps	xmm11, xmm7, xmm6, 0x1c # xmm11 = xmm7[0],xmm6[0],zero,zero
      f2:      	vinsertps	xmm7, xmm6, xmm7, 0x50 # xmm7 = xmm6[0],xmm7[1],xmm6[2,3]
      f8:      	vmulps	xmm7, xmm11, xmm7
      fc:      	vaddps	xmm7, xmm7, xmm0
     100:      	vinsertps	xmm11, xmm8, xmm6, 0x50 # xmm11 = xmm8[0],xmm6[1],xmm8[2,3]
     106:      	vinsertps	xmm8, xmm8, xmm6, 0x4c # xmm8 = xmm6[1],xmm8[1],zero,zero
     10c:      	vmulps	xmm8, xmm11, xmm8
     111:      	vaddps	xmm7, xmm8, xmm7
     115:      	vinsertps	xmm8, xmm9, xmm2, 0x10 # xmm8 = xmm9[0],xmm2[0],xmm9[2,3]
     11b:      	vinsertps	xmm2, xmm2, xmm9, 0x5c # xmm2 = xmm2[0],xmm9[1],zero,zero
     121:      	vmulps	xmm2, xmm8, xmm2
     125:      	vaddps	xmm2, xmm7, xmm2
     129:      	vmulss	xmm7, xmm6, dword ptr [rcx - 0x40]
     12e:      	vaddss	xmm7, xmm7, xmm1
     132:      	vmulss	xmm8, xmm5, dword ptr [rcx - 0x30]
     137:      	vaddss	xmm7, xmm8, xmm7
     13b:      	vaddss	xmm3, xmm7, xmm3
     13f:      	vaddss	xmm3, xmm3, dword ptr [rcx - 0x10]
     144:      	vmulss	xmm6, xmm6, dword ptr [rcx - 0x3c]
     149:      	vaddps	xmm2, xmm10, xmm2
     14d:      	vaddss	xmm6, xmm6, xmm1
     151:      	vmulss	xmm5, xmm5, dword ptr [rcx - 0x2c]
     156:      	vaddss	xmm5, xmm6, xmm5
     15a:      	vaddss	xmm4, xmm5, xmm4
     15e:      	vaddss	xmm4, xmm4, dword ptr [rcx - 0xc]
     163:      	vbroadcastss	xmm5, xmm4
     168:      	vdivps	xmm2, xmm2, xmm5
     16c:      	vdivss	xmm3, xmm3, xmm4
     170:      	vmovlps	qword ptr [rdx - 0x8], xmm2
     175:      	vmovss	dword ptr [rdx], xmm3
     179:      	add	rcx, 0x4c
     17d:      	add	rdx, 0xc
     181:      	dec	r8
     184:      	jne	0xc0 <mag_point_matrix4f_independent+0xc0>
     18a:      	vmovaps	xmm6, xmmword ptr [rsp + 0x70]
     190:      	vmovaps	xmm7, xmmword ptr [rsp + 0x80]
     199:      	vmovaps	xmm8, xmmword ptr [rsp + 0x90]
     1a2:      	vmovaps	xmm9, xmmword ptr [rsp + 0xa0]
     1ab:      	vmovaps	xmm10, xmmword ptr [rsp + 0xb0]
     1b4:      	vmovaps	xmm11, xmmword ptr [rsp + 0xc0]
     1bd:      	vmovaps	xmm12, xmmword ptr [rsp + 0xd0]
     1c6:      	vmovaps	xmm13, xmmword ptr [rsp + 0xe0]
     1cf:      	vmovaps	xmm14, xmmword ptr [rsp + 0xf0]
     1d8:      	vmovaps	xmm15, xmmword ptr [rsp + 0x100]
     1e1:      	add	rsp, 0x118
     1e8:      	vzeroupper
     1eb:      	ret
     1ec:      	mov	rax, r8
     1ef:      	and	rax, -0x8
     1f3:      	lea	r9, [rcx + 0x25c]
     1fa:      	mov	r10, rax
     1fd:      	mov	r11, rdx
     200:      	vmovss	xmm0, dword ptr [r9 - 0xe4]
     209:      	vinsertps	xmm1, xmm0, dword ptr [r9 - 0x98], 0x10 # xmm1 = xmm0[0],mem[0],xmm0[2,3]
     213:      	vmovss	xmm0, dword ptr [r9 - 0x214]
     21c:      	vinsertps	xmm2, xmm0, dword ptr [r9 - 0x1c8], 0x10 # xmm2 = xmm0[0],mem[0],xmm0[2,3]
     226:      	vmovss	xmm0, dword ptr [r9 - 0xe8]
     22f:      	vinsertps	xmm0, xmm0, dword ptr [r9 - 0x9c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     239:      	vmovss	xmm3, dword ptr [r9 - 0x218]
     242:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0x1cc], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     24c:      	vmovss	xmm4, dword ptr [r9 - 0xec]
     255:      	vinsertps	xmm6, xmm4, dword ptr [r9 - 0xa0], 0x10 # xmm6 = xmm4[0],mem[0],xmm4[2,3]
     25f:      	vmovss	xmm4, dword ptr [r9 - 0x21c]
     268:      	vinsertps	xmm8, xmm4, dword ptr [r9 - 0x1d0], 0x10 # xmm8 = xmm4[0],mem[0],xmm4[2,3]
     272:      	vmovss	xmm4, dword ptr [r9 - 0x124]
     27b:      	vinsertps	xmm7, xmm4, dword ptr [r9 - 0xd8], 0x10 # xmm7 = xmm4[0],mem[0],xmm4[2,3]
     285:      	vmovss	xmm4, dword ptr [r9 - 0x254]
     28e:      	vinsertps	xmm1, xmm1, dword ptr [r9 - 0x4c], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     295:      	vinsertps	xmm9, xmm4, dword ptr [r9 - 0x208], 0x10 # xmm9 = xmm4[0],mem[0],xmm4[2,3]
     29f:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x17c], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     2a9:      	vmovss	xmm4, dword ptr [r9 - 0x114]
     2b2:      	vinsertps	xmm5, xmm0, dword ptr [r9 - 0x50], 0x20 # xmm5 = xmm0[0,1],mem[0],xmm0[3]
     2b9:      	vinsertps	xmm0, xmm4, dword ptr [r9 - 0xc8], 0x10 # xmm0 = xmm4[0],mem[0],xmm4[2,3]
     2c3:      	vinsertps	xmm4, xmm3, dword ptr [r9 - 0x180], 0x20 # xmm4 = xmm3[0,1],mem[0],xmm3[3]
     2cd:      	vmovss	xmm3, dword ptr [r9 - 0x244]
     2d6:      	vinsertps	xmm6, xmm6, dword ptr [r9 - 0x54], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     2dd:      	vinsertps	xmm10, xmm3, dword ptr [r9 - 0x1f8], 0x10 # xmm10 = xmm3[0],mem[0],xmm3[2,3]
     2e7:      	vinsertps	xmm3, xmm8, dword ptr [r9 - 0x184], 0x20 # xmm3 = xmm8[0,1],mem[0],xmm8[3]
     2f1:      	vmovss	xmm8, dword ptr [r9 - 0x104]
     2fa:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x8c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     304:      	vinsertps	xmm11, xmm8, dword ptr [r9 - 0xb8], 0x10 # xmm11 = xmm8[0],mem[0],xmm8[2,3]
     30e:      	vinsertps	xmm8, xmm9, dword ptr [r9 - 0x1bc], 0x20 # xmm8 = xmm9[0,1],mem[0],xmm9[3]
     318:      	vmovaps	xmmword ptr [rsp + 0x10], xmm8
     31e:      	vmovss	xmm12, dword ptr [r9 - 0x234]
     327:      	vinsertps	xmm9, xmm0, dword ptr [r9 - 0x7c], 0x20 # xmm9 = xmm0[0,1],mem[0],xmm0[3]
     32e:      	vinsertps	xmm0, xmm12, dword ptr [r9 - 0x1e8], 0x10 # xmm0 = xmm12[0],mem[0],xmm12[2,3]
     338:      	vinsertps	xmm10, xmm10, dword ptr [r9 - 0x1ac], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
     342:      	vmovss	xmm12, dword ptr [r9 - 0xf4]
     34b:      	vinsertps	xmm14, xmm11, dword ptr [r9 - 0x6c], 0x20 # xmm14 = xmm11[0,1],mem[0],xmm11[3]
     352:      	vinsertps	xmm12, xmm12, dword ptr [r9 - 0xa8], 0x10 # xmm12 = xmm12[0],mem[0],xmm12[2,3]
     35c:      	vinsertps	xmm0, xmm0, dword ptr [r9 - 0x19c], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     366:      	vmovaps	xmmword ptr [rsp], xmm0
     36b:      	vmovss	xmm0, dword ptr [r9 - 0x224]
     374:      	vinsertps	xmm12, xmm12, dword ptr [r9 - 0x5c], 0x20 # xmm12 = xmm12[0,1],mem[0],xmm12[3]
     37b:      	vinsertps	xmm0, xmm0, dword ptr [r9 - 0x1d8], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     385:      	vinsertps	xmm13, xmm0, dword ptr [r9 - 0x18c], 0x20 # xmm13 = xmm0[0,1],mem[0],xmm0[3]
     38f:      	vmovss	xmm0, dword ptr [r9 - 0x250]
     398:      	vmovss	xmm15, dword ptr [r9 - 0x120]
     3a1:      	vinsertps	xmm1, xmm1, dword ptr [r9], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     3a7:      	vinsertps	xmm15, xmm15, dword ptr [r9 - 0xd4], 0x10 # xmm15 = xmm15[0],mem[0],xmm15[2,3]
     3b1:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x130], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     3bb:      	vinsertps	xmm15, xmm15, dword ptr [r9 - 0x88], 0x20 # xmm15 = xmm15[0,1],mem[0],xmm15[3]
     3c5:      	vinsertps	xmm5, xmm5, dword ptr [r9 - 0x4], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     3cc:      	vinsertps	xmm0, xmm0, dword ptr [r9 - 0x204], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     3d6:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x134], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     3e0:      	vinsertps	xmm11, xmm0, dword ptr [r9 - 0x1b8], 0x20 # xmm11 = xmm0[0,1],mem[0],xmm0[3]
     3ea:      	vinsertps	xmm6, xmm6, dword ptr [r9 - 0x8], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
     3f1:      	vinsertf128	ymm0, ymm2, xmm1, 0x1
     3f7:      	vmovups	ymmword ptr [rsp + 0x50], ymm0
     3fd:      	vmovss	xmm2, dword ptr [r9 - 0x110]
     406:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0x138], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     410:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0xc4], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     41a:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x40], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
     421:      	vinsertps	xmm8, xmm2, dword ptr [r9 - 0x78], 0x20 # xmm8 = xmm2[0,1],mem[0],xmm2[3]
     428:      	vmovaps	xmm0, xmmword ptr [rsp + 0x10]
     42e:      	vinsertps	xmm0, xmm0, dword ptr [r9 - 0x170], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     438:      	vinsertf128	ymm1, ymm4, xmm5, 0x1
     43e:      	vmovups	ymmword ptr [rsp + 0x30], ymm1
     444:      	vmovss	xmm4, dword ptr [r9 - 0x240]
     44d:      	vinsertps	xmm9, xmm9, dword ptr [r9 - 0x30], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
     454:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x1f4], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     45e:      	vinsertps	xmm10, xmm10, dword ptr [r9 - 0x160], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
     468:      	vinsertps	xmm2, xmm4, dword ptr [r9 - 0x1a8], 0x20 # xmm2 = xmm4[0,1],mem[0],xmm4[3]
     472:      	vinsertps	xmm4, xmm14, dword ptr [r9 - 0x20], 0x30 # xmm4 = xmm14[0,1,2],mem[0]
     479:      	vinsertf128	ymm5, ymm3, xmm6, 0x1
     47f:      	vmovss	xmm3, dword ptr [r9 - 0x100]
     488:      	vmovaps	xmm6, xmmword ptr [rsp]
     48d:      	vinsertps	xmm6, xmm6, dword ptr [r9 - 0x150], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
     497:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0xb4], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     4a1:      	vinsertps	xmm12, xmm12, dword ptr [r9 - 0x10], 0x30 # xmm12 = xmm12[0,1,2],mem[0]
     4a8:      	vmovaps	xmmword ptr [rsp + 0x10], xmm12
     4ae:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0x68], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     4b5:      	vinsertps	xmm14, xmm13, dword ptr [r9 - 0x140], 0x30 # xmm14 = xmm13[0,1,2],mem[0]
     4bf:      	vinsertf128	ymm7, ymm0, xmm7, 0x1
     4c5:      	vmovss	xmm12, dword ptr [r9 - 0x230]
     4ce:      	vinsertps	xmm0, xmm15, dword ptr [r9 - 0x3c], 0x30 # xmm0 = xmm15[0,1,2],mem[0]
     4d5:      	vmovaps	xmmword ptr [rsp], xmm0
     4da:      	vinsertps	xmm13, xmm12, dword ptr [r9 - 0x1e4], 0x10 # xmm13 = xmm12[0],mem[0],xmm12[2,3]
     4e4:      	vinsertps	xmm12, xmm11, dword ptr [r9 - 0x16c], 0x30 # xmm12 = xmm11[0,1,2],mem[0]
     4ee:      	vinsertps	xmm13, xmm13, dword ptr [r9 - 0x198], 0x20 # xmm13 = xmm13[0,1],mem[0],xmm13[3]
     4f8:      	vinsertps	xmm8, xmm8, dword ptr [r9 - 0x2c], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
     4ff:      	vinsertf128	ymm0, ymm10, xmm9, 0x1
     505:      	vmovss	xmm9, dword ptr [r9 - 0xf0]
     50e:      	vinsertps	xmm15, xmm2, dword ptr [r9 - 0x15c], 0x30 # xmm15 = xmm2[0,1,2],mem[0]
     518:      	vinsertps	xmm2, xmm9, dword ptr [r9 - 0xa4], 0x10 # xmm2 = xmm9[0],mem[0],xmm9[2,3]
     522:      	vinsertps	xmm10, xmm3, dword ptr [r9 - 0x1c], 0x30 # xmm10 = xmm3[0,1,2],mem[0]
     529:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x58], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     530:      	vinsertps	xmm13, xmm13, dword ptr [r9 - 0x14c], 0x30 # xmm13 = xmm13[0,1,2],mem[0]
     53a:      	vmulps	ymm3, ymm5, ymm7
     53e:      	vinsertps	xmm9, xmm2, dword ptr [r9 - 0xc], 0x30 # xmm9 = xmm2[0,1,2],mem[0]
     545:      	vmulps	ymm0, ymm1, ymm0
     549:      	vmovss	xmm2, dword ptr [r9 - 0x220]
     552:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x1d4], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     55c:      	vxorps	xmm1, xmm1, xmm1
     560:      	vaddps	ymm3, ymm3, ymm1
     564:      	vaddps	ymm3, ymm3, ymm0
     568:      	vinsertps	xmm0, xmm2, dword ptr [r9 - 0x188], 0x20 # xmm0 = xmm2[0,1],mem[0],xmm2[3]
     572:      	vmovss	xmm2, dword ptr [r9 - 0xf8]
     57b:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0xac], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     585:      	vinsertps	xmm0, xmm0, dword ptr [r9 - 0x13c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     58f:      	vinsertf128	ymm6, ymm6, xmm4, 0x1
     595:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x60], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     59c:      	vmovss	xmm4, dword ptr [r9 - 0x228]
     5a5:      	vinsertps	xmm7, xmm4, dword ptr [r9 - 0x1dc], 0x10 # xmm7 = xmm4[0],mem[0],xmm4[2,3]
     5af:      	vinsertps	xmm4, xmm2, dword ptr [r9 - 0x14], 0x30 # xmm4 = xmm2[0,1,2],mem[0]
     5b6:      	vinsertf128	ymm1, ymm14, xmmword ptr [rsp + 0x10], 0x1
     5be:      	vmovups	ymmword ptr [rsp + 0x10], ymm1
     5c4:      	vinsertps	xmm2, xmm7, dword ptr [r9 - 0x190], 0x20 # xmm2 = xmm7[0,1],mem[0],xmm7[3]
     5ce:      	vmovss	xmm7, dword ptr [r9 - 0xfc]
     5d7:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0xb0], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     5e1:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x144], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     5eb:      	vinsertf128	ymm12, ymm12, xmmword ptr [rsp], 0x1
     5f2:      	vinsertps	xmm1, xmm7, dword ptr [r9 - 0x64], 0x20 # xmm1 = xmm7[0,1],mem[0],xmm7[3]
     5f9:      	vmovss	xmm7, dword ptr [r9 - 0x22c]
     602:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x1e0], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     60c:      	vinsertps	xmm1, xmm1, dword ptr [r9 - 0x18], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     613:      	vinsertf128	ymm11, ymm15, xmm8, 0x1
     619:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x194], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     623:      	vmovss	xmm8, dword ptr [r9 - 0x128]
     62c:      	vinsertps	xmm15, xmm8, dword ptr [r9 - 0xdc], 0x10 # xmm15 = xmm8[0],mem[0],xmm8[2,3]
     636:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x148], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
     640:      	vinsertf128	ymm14, ymm13, xmm10, 0x1
     646:      	vinsertps	xmm10, xmm15, dword ptr [r9 - 0x90], 0x20 # xmm10 = xmm15[0,1],mem[0],xmm15[3]
     650:      	vmovss	xmm13, dword ptr [r9 - 0x258]
     659:      	vinsertps	xmm13, xmm13, dword ptr [r9 - 0x20c], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
     663:      	vinsertps	xmm10, xmm10, dword ptr [r9 - 0x44], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
     66a:      	vinsertf128	ymm15, ymm0, xmm9, 0x1
     670:      	vinsertps	xmm0, xmm13, dword ptr [r9 - 0x1c0], 0x20 # xmm0 = xmm13[0,1],mem[0],xmm13[3]
     67a:      	vmovss	xmm9, dword ptr [r9 - 0x12c]
     683:      	vinsertps	xmm13, xmm9, dword ptr [r9 - 0xe0], 0x10 # xmm13 = xmm9[0],mem[0],xmm9[2,3]
     68d:      	vinsertps	xmm0, xmm0, dword ptr [r9 - 0x174], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     697:      	vinsertf128	ymm9, ymm2, xmm4, 0x1
     69d:      	vinsertps	xmm2, xmm13, dword ptr [r9 - 0x94], 0x20 # xmm2 = xmm13[0,1],mem[0],xmm13[3]
     6a7:      	vmovss	xmm4, dword ptr [r9 - 0x25c]
     6b0:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x210], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     6ba:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x48], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     6c1:      	vinsertf128	ymm8, ymm7, xmm1, 0x1
     6c7:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x1c4], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     6d1:      	vmovss	xmm7, dword ptr [r9 - 0x11c]
     6da:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0xd0], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     6e4:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x178], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     6ee:      	vinsertf128	ymm0, ymm0, xmm10, 0x1
     6f4:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x84], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     6fe:      	vmovss	xmm10, dword ptr [r9 - 0x24c]
     707:      	vinsertps	xmm10, xmm10, dword ptr [r9 - 0x200], 0x10 # xmm10 = xmm10[0],mem[0],xmm10[2,3]
     711:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x38], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
     718:      	vinsertf128	ymm2, ymm4, xmm2, 0x1
     71e:      	vinsertps	xmm4, xmm10, dword ptr [r9 - 0x1b4], 0x20 # xmm4 = xmm10[0,1],mem[0],xmm10[3]
     728:      	vmulps	ymm13, ymm12, ymm5
     72c:      	vmovss	xmm10, dword ptr [r9 - 0x118]
     735:      	vinsertps	xmm10, xmm10, dword ptr [r9 - 0xcc], 0x10 # xmm10 = xmm10[0],mem[0],xmm10[2,3]
     73f:      	vmulps	ymm12, ymm5, ymm2
     743:      	vmulps	ymm1, ymm5, ymm0
     747:      	vinsertps	xmm2, xmm10, dword ptr [r9 - 0x80], 0x20 # xmm2 = xmm10[0,1],mem[0],xmm10[3]
     74e:      	vmovss	xmm5, dword ptr [r9 - 0x248]
     757:      	vinsertps	xmm5, xmm5, dword ptr [r9 - 0x1fc], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     761:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x168], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     76b:      	vinsertps	xmm5, xmm5, dword ptr [r9 - 0x1b0], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     775:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x34], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     77c:      	vinsertf128	ymm4, ymm4, xmm7, 0x1
     782:      	vinsertps	xmm5, xmm5, dword ptr [r9 - 0x164], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     78c:      	vmovss	xmm7, dword ptr [r9 - 0x108]
     795:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0xbc], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     79f:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x70], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     7a6:      	vinsertf128	ymm2, ymm5, xmm2, 0x1
     7ac:      	vinsertps	xmm5, xmm7, dword ptr [r9 - 0x24], 0x30 # xmm5 = xmm7[0,1,2],mem[0]
     7b3:      	vmovups	ymm0, ymmword ptr [rsp + 0x30]
     7b9:      	vmulps	ymm7, ymm11, ymm0
     7bd:      	vmovss	xmm10, dword ptr [r9 - 0x238]
     7c6:      	vinsertps	xmm10, xmm10, dword ptr [r9 - 0x1ec], 0x10 # xmm10 = xmm10[0],mem[0],xmm10[2,3]
     7d0:      	vmulps	ymm2, ymm0, ymm2
     7d4:      	vmulps	ymm4, ymm0, ymm4
     7d8:      	vinsertps	xmm10, xmm10, dword ptr [r9 - 0x1a0], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
     7e2:      	vmovss	xmm11, dword ptr [r9 - 0x10c]
     7eb:      	vinsertps	xmm11, xmm11, dword ptr [r9 - 0xc0], 0x10 # xmm11 = xmm11[0],mem[0],xmm11[2,3]
     7f5:      	vinsertps	xmm10, xmm10, dword ptr [r9 - 0x154], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
     7ff:      	vinsertf128	ymm5, ymm10, xmm5, 0x1
     805:      	vinsertps	xmm10, xmm11, dword ptr [r9 - 0x74], 0x20 # xmm10 = xmm11[0,1],mem[0],xmm11[3]
     80c:      	vxorps	xmm0, xmm0, xmm0
     810:      	vaddps	ymm11, ymm13, ymm0
     814:      	vaddps	ymm0, ymm1, ymm0
     818:      	vxorps	xmm1, xmm1, xmm1
     81c:      	vinsertps	xmm10, xmm10, dword ptr [r9 - 0x28], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
     823:      	vaddps	ymm7, ymm11, ymm7
     827:      	vmovss	xmm11, dword ptr [r9 - 0x23c]
     830:      	vinsertps	xmm11, xmm11, dword ptr [r9 - 0x1f0], 0x10 # xmm11 = xmm11[0],mem[0],xmm11[2,3]
     83a:      	vaddps	ymm0, ymm0, ymm2
     83e:      	vaddps	ymm2, ymm12, ymm1
     842:      	vinsertps	xmm11, xmm11, dword ptr [r9 - 0x1a4], 0x20 # xmm11 = xmm11[0,1],mem[0],xmm11[3]
     84c:      	vaddps	ymm2, ymm2, ymm4
     850:      	vmovups	ymm12, ymmword ptr [rsp + 0x50]
     856:      	vmulps	ymm4, ymm12, ymm6
     85a:      	vinsertps	xmm6, xmm11, dword ptr [r9 - 0x158], 0x30 # xmm6 = xmm11[0,1,2],mem[0]
     864:      	vaddps	ymm3, ymm3, ymm4
     868:      	vinsertf128	ymm4, ymm6, xmm10, 0x1
     86e:      	vmulps	ymm6, ymm12, ymm14
     873:      	vmulps	ymm4, ymm12, ymm4
     877:      	vaddps	ymm6, ymm7, ymm6
     87b:      	vaddps	ymm2, ymm2, ymm4
     87f:      	vmulps	ymm4, ymm12, ymm5
     883:      	vaddps	ymm0, ymm0, ymm4
     887:      	vaddps	ymm4, ymm15, ymm6
     88b:      	vaddps	ymm0, ymm9, ymm0
     88f:      	vdivps	ymm0, ymm0, ymm4
     893:      	vaddps	ymm1, ymm8, ymm2
     897:      	vdivps	ymm1, ymm1, ymm4
     89b:      	vaddps	ymm2, ymm3, ymmword ptr [rsp + 0x10]
     8a1:      	vdivps	ymm2, ymm2, ymm4
     8a5:      	vpermpd	ymm3, ymm1, 0x60        # ymm3 = ymm1[0,0,2,1]
     8ab:      	vshufps	xmm4, xmm0, xmm0, 0xa1  # xmm4 = xmm0[1,0,2,2]
     8b0:      	vpermpd	ymm4, ymm4, 0x44        # ymm4 = ymm4[0,1,0,1]
     8b6:      	vbroadcastsd	ymm5, xmm2
     8bb:      	vpermpd	ymm6, ymm1, 0xff        # ymm6 = ymm1[3,3,3,3]
     8c1:      	vshufps	ymm7, ymm0, ymm0, 0xf9  # ymm7 = ymm0[1,2,3,3,5,6,7,7]
     8c6:      	vblendps	ymm3, ymm3, ymm4, 0x92  # ymm3 = ymm3[0],ymm4[1],ymm3[2,3],ymm4[4],ymm3[5,6],ymm4[7]
     8cc:      	vpermpd	ymm4, ymm7, 0xea        # ymm4 = ymm7[2,2,2,3]
     8d2:      	vblendps	ymm4, ymm4, ymm6, 0x24  # ymm4 = ymm4[0,1],ymm6[2],ymm4[3,4],ymm6[5],ymm4[6,7]
     8d8:      	vpermpd	ymm6, ymm2, 0xf6        # ymm6 = ymm2[2,1,3,3]
     8de:      	vblendps	ymm3, ymm3, ymm5, 0x24  # ymm3 = ymm3[0,1],ymm5[2],ymm3[3,4],ymm5[5],ymm3[6,7]
     8e4:      	vshufps	ymm0, ymm0, ymm0, 0xf0  # ymm0 = ymm0[0,0,3,3,4,4,7,7]
     8e9:      	vshufpd	ymm1, ymm1, ymm1, 0x1   # ymm1 = ymm1[1,0,2,2]
     8ee:      	vblendps	ymm0, ymm1, ymm0, 0x24  # ymm0 = ymm1[0,1],ymm0[2],ymm1[3,4],ymm0[5],ymm1[6,7]
     8f4:      	vblendps	ymm1, ymm4, ymm6, 0x92  # ymm1 = ymm4[0],ymm6[1],ymm4[2,3],ymm6[4],ymm4[5,6],ymm6[7]
     8fa:      	vshufpd	ymm2, ymm2, ymm2, 0x3   # ymm2 = ymm2[1,1,2,2]
     8ff:      	vblendps	ymm0, ymm0, ymm2, 0x49  # ymm0 = ymm2[0],ymm0[1,2],ymm2[3],ymm0[4,5],ymm2[6],ymm0[7]
     905:      	vmovups	ymmword ptr [r11 + 0x20], ymm0
     90b:      	vmovups	ymmword ptr [r11 + 0x40], ymm1
     911:      	vmovups	ymmword ptr [r11], ymm3
     916:      	add	r9, 0x260
     91d:      	add	r11, 0x60
     921:      	add	r10, -0x8
     925:      	jne	0x200 <mag_point_matrix4f_independent+0x200>
     92b:      	cmp	r8, rax
     92e:      	je	0x18a <mag_point_matrix4f_independent+0x18a>
     934:      	jmp	0x90 <mag_point_matrix4f_independent+0x90>
0000000000000000 <dex_point_matrix4f_dependent>:
       0:      	test	r8, r8
       3:      	je	0x76 <dex_point_matrix4f_dependent+0x76>
       5:      	add	rcx, 0x30
       9:      	vmovss	xmm0, dword ptr [rip]   # 0x11 <dex_point_matrix4f_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	vmovss	xmm2, dword ptr [rip]   # 0x19 <dex_point_matrix4f_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@bf000000
      19:      	vmovss	xmm1, dword ptr [rip]   # 0x21 <dex_point_matrix4f_dependent+0x21>
		000000000000001d:  IMAGE_REL_AMD64_REL32	__real@3f400000
      21:      	nop	word ptr cs:[rax + rax]
      30:      	vbroadcastss	xmm1, xmm1
      35:      	vmulps	xmm1, xmm1, xmmword ptr [rcx - 0x10]
      3a:      	vbroadcastss	xmm2, xmm2
      3f:      	vmulps	xmm2, xmm2, xmmword ptr [rcx - 0x20]
      44:      	vbroadcastss	xmm0, xmm0
      49:      	vmulps	xmm0, xmm0, xmmword ptr [rcx - 0x30]
      4e:      	vaddps	xmm0, xmm2, xmm0
      52:      	vaddps	xmm0, xmm1, xmm0
      56:      	vaddps	xmm0, xmm0, xmmword ptr [rcx]
      5a:      	vmovshdup	xmm2, xmm0      # xmm2 = xmm0[1,1,3,3]
      5e:      	vshufpd	xmm1, xmm0, xmm0, 0x1   # xmm1 = xmm0[1,0]
      63:      	add	rcx, 0x40
      67:      	dec	r8
      6a:      	jne	0x30 <dex_point_matrix4f_dependent+0x30>
      6c:      	vmovlps	qword ptr [rdx], xmm0
      70:      	vmovss	dword ptr [rdx + 0x8], xmm1
      75:      	ret
      76:      	vmovsd	xmm0, qword ptr [rip]   # 0x7e <dex_point_matrix4f_dependent+0x7e>
		000000000000007a:  IMAGE_REL_AMD64_REL32	__xmm@0000000000000000bf0000003e800000
      7e:      	vmovss	xmm1, dword ptr [rip]   # 0x86 <dex_point_matrix4f_dependent+0x86>
		0000000000000082:  IMAGE_REL_AMD64_REL32	__real@3f400000
      86:      	vmovlps	qword ptr [rdx], xmm0
      8a:      	vmovss	dword ptr [rdx + 0x8], xmm1
      8f:      	ret
0000000000000000 <mag_point_matrix4f_dependent>:
       0:      	sub	rsp, 0x28
       4:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
       a:      	vmovaps	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0xcd <mag_point_matrix4f_dependent+0xcd>
      18:      	add	rcx, 0x38
      1c:      	vmovss	xmm1, dword ptr [rip]   # 0x24 <mag_point_matrix4f_dependent+0x24>
		0000000000000020:  IMAGE_REL_AMD64_REL32	__real@3f400000
      24:      	vmovss	xmm3, dword ptr [rip]   # 0x2c <mag_point_matrix4f_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@bf000000
      2c:      	vmovss	xmm2, dword ptr [rip]   # 0x34 <mag_point_matrix4f_dependent+0x34>
		0000000000000030:  IMAGE_REL_AMD64_REL32	__real@3e800000
      34:      	vxorps	xmm0, xmm0, xmm0
      38:      	nop	dword ptr [rax + rax]
      40:      	vbroadcastss	xmm2, xmm2
      45:      	vmovsd	xmm4, qword ptr [rcx - 0x38]
      4a:      	vmovsd	xmm5, qword ptr [rcx - 0x30]
      4f:      	vmovsd	xmm6, qword ptr [rcx - 0x28]
      54:      	vmovsd	xmm7, qword ptr [rcx - 0x20]
      59:      	vmulps	xmm4, xmm2, xmm4
      5d:      	vaddps	xmm4, xmm4, xmm0
      61:      	vbroadcastss	xmm3, xmm3
      66:      	vmulps	xmm6, xmm3, xmm6
      6a:      	vaddps	xmm4, xmm4, xmm6
      6e:      	vmovsd	xmm6, qword ptr [rcx - 0x18]
      73:      	vbroadcastss	xmm1, xmm1
      78:      	vmulps	xmm6, xmm1, xmm6
      7c:      	vaddps	xmm4, xmm4, xmm6
      80:      	vmovsd	xmm6, qword ptr [rcx - 0x8]
      85:      	vaddps	xmm4, xmm6, xmm4
      89:      	vmulps	xmm2, xmm2, xmm5
      8d:      	vaddps	xmm2, xmm2, xmm0
      91:      	vmulps	xmm3, xmm3, xmm7
      95:      	vaddps	xmm2, xmm2, xmm3
      99:      	vmovsd	xmm3, qword ptr [rcx - 0x10]
      9e:      	vmulps	xmm1, xmm1, xmm3
      a2:      	vaddps	xmm1, xmm2, xmm1
      a6:      	vmovsd	xmm2, qword ptr [rcx]
      aa:      	vaddps	xmm1, xmm2, xmm1
      ae:      	vmovshdup	xmm5, xmm1      # xmm5 = xmm1[1,1,3,3]
      b2:      	vdivps	xmm2, xmm4, xmm5
      b6:      	vmovshdup	xmm3, xmm2      # xmm3 = xmm2[1,1,3,3]
      ba:      	vdivss	xmm1, xmm1, xmm5
      be:      	add	rcx, 0x40
      c2:      	dec	r8
      c5:      	jne	0x40 <mag_point_matrix4f_dependent+0x40>
      cb:      	jmp	0xdd <mag_point_matrix4f_dependent+0xdd>
      cd:      	vmovsd	xmm2, qword ptr [rip]   # 0xd5 <mag_point_matrix4f_dependent+0xd5>
		00000000000000d1:  IMAGE_REL_AMD64_REL32	__xmm@0000000000000000bf0000003e800000
      d5:      	vmovss	xmm1, dword ptr [rip]   # 0xdd <mag_point_matrix4f_dependent+0xdd>
		00000000000000d9:  IMAGE_REL_AMD64_REL32	__real@3f400000
      dd:      	vmovlps	qword ptr [rdx], xmm2
      e1:      	vmovss	dword ptr [rdx + 0x8], xmm1
      e6:      	vmovaps	xmm6, xmmword ptr [rsp]
      eb:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      f1:      	add	rsp, 0x28
      f5:      	ret
0000000000000000 <dex_point_matrix4d_independent>:
       0:      	test	r8, r8
       3:      	je	0x5f <dex_point_matrix4d_independent+0x5f>
       5:      	add	rcx, 0x90
       c:      	add	rdx, 0x10
      10:      	vbroadcastsd	ymm0, qword ptr [rcx]
      15:      	vmulpd	ymm0, ymm0, ymmword ptr [rcx - 0x50]
      1a:      	vbroadcastsd	ymm1, qword ptr [rcx - 0x8]
      20:      	vmulpd	ymm1, ymm1, ymmword ptr [rcx - 0x70]
      25:      	vbroadcastsd	ymm2, qword ptr [rcx - 0x10]
      2b:      	vmulpd	ymm2, ymm2, ymmword ptr [rcx - 0x90]
      33:      	vaddpd	ymm1, ymm1, ymm2
      37:      	vaddpd	ymm0, ymm0, ymm1
      3b:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx - 0x30]
      40:      	vextractf128	xmm1, ymm0, 0x1
      46:      	vmovapd	xmmword ptr [rdx - 0x10], xmm0
      4b:      	vmovlpd	qword ptr [rdx], xmm1
      4f:      	add	rcx, 0xa0
      56:      	add	rdx, 0x20
      5a:      	dec	r8
      5d:      	jne	0x10 <dex_point_matrix4d_independent+0x10>
      5f:      	vzeroupper
      62:      	ret
0000000000000000 <mag_point_matrix4d_independent>:
       0:      	sub	rsp, 0x138
       7:      	vmovapd	xmmword ptr [rsp + 0x120], xmm15
      10:      	vmovapd	xmmword ptr [rsp + 0x110], xmm14
      19:      	vmovapd	xmmword ptr [rsp + 0x100], xmm13
      22:      	vmovapd	xmmword ptr [rsp + 0xf0], xmm12
      2b:      	vmovapd	xmmword ptr [rsp + 0xe0], xmm11
      34:      	vmovapd	xmmword ptr [rsp + 0xd0], xmm10
      3d:      	vmovapd	xmmword ptr [rsp + 0xc0], xmm9
      46:      	vmovapd	xmmword ptr [rsp + 0xb0], xmm8
      4f:      	vmovapd	xmmword ptr [rsp + 0xa0], xmm7
      58:      	vmovapd	xmmword ptr [rsp + 0x90], xmm6
      61:      	test	r8, r8
      64:      	je	0x185 <mag_point_matrix4d_independent+0x185>
      6a:      	cmp	r8, 0x4
      6e:      	jb	0x94 <mag_point_matrix4d_independent+0x94>
      70:      	imul	rax, r8, 0x98
      77:      	add	rax, rcx
      7a:      	cmp	rdx, rax
      7d:      	jae	0x1ea <mag_point_matrix4d_independent+0x1ea>
      83:      	lea	rax, [r8 + 2*r8]
      87:      	lea	rax, [rdx + 8*rax]
      8b:      	cmp	rcx, rax
      8e:      	jae	0x1ea <mag_point_matrix4d_independent+0x1ea>
      94:      	xor	eax, eax
      96:      	imul	r9, rax, 0x98
      9d:      	add	rcx, r9
      a0:      	add	rcx, 0x90
      a7:      	lea	r9, [rax + 2*rax]
      ab:      	lea	rdx, [rdx + 8*r9]
      af:      	add	rdx, 0x10
      b3:      	sub	r8, rax
      b6:      	vxorpd	xmm0, xmm0, xmm0
      ba:      	vxorpd	xmm1, xmm1, xmm1
      be:      	nop
      c0:      	vmovsd	xmm2, qword ptr [rcx]
      c4:      	vmulsd	xmm3, xmm2, qword ptr [rcx - 0x40]
      c9:      	vmulsd	xmm4, xmm2, qword ptr [rcx - 0x38]
      ce:      	vmovupd	xmm5, xmmword ptr [rcx - 0x90]
      d6:      	vmovupd	xmm6, xmmword ptr [rcx - 0x70]
      db:      	vmovupd	xmm7, xmmword ptr [rcx - 0x50]
      e0:      	vmovupd	xmm8, xmmword ptr [rcx - 0x10]
      e5:      	vunpcklpd	xmm9, xmm5, xmm8 # xmm9 = xmm5[0],xmm8[0]
      ea:      	vblendpd	xmm5, xmm5, xmm8, 0x1   # xmm5 = xmm8[0],xmm5[1]
      f0:      	vmulpd	xmm5, xmm9, xmm5
      f4:      	vaddpd	xmm5, xmm5, xmm0
      f8:      	vblendpd	xmm9, xmm8, xmm6, 0x1   # xmm9 = xmm6[0],xmm8[1]
      fe:      	vunpckhpd	xmm6, xmm8, xmm6 # xmm6 = xmm8[1],xmm6[1]
     102:      	vmulpd	xmm6, xmm9, xmm6
     106:      	vaddpd	xmm5, xmm5, xmm6
     10a:      	vunpcklpd	xmm6, xmm7, xmm2 # xmm6 = xmm7[0],xmm2[0]
     10e:      	vblendpd	xmm2, xmm7, xmm2, 0x1   # xmm2 = xmm2[0],xmm7[1]
     114:      	vmulpd	xmm2, xmm6, xmm2
     118:      	vaddpd	xmm2, xmm5, xmm2
     11c:      	vaddpd	xmm2, xmm2, xmmword ptr [rcx - 0x30]
     121:      	vmovsd	xmm5, qword ptr [rcx - 0x8]
     126:      	vmulsd	xmm6, xmm8, qword ptr [rcx - 0x80]
     12b:      	vaddsd	xmm6, xmm6, xmm1
     12f:      	vmulsd	xmm7, xmm5, qword ptr [rcx - 0x60]
     134:      	vaddsd	xmm6, xmm6, xmm7
     138:      	vaddsd	xmm3, xmm6, xmm3
     13c:      	vaddsd	xmm3, xmm3, qword ptr [rcx - 0x20]
     141:      	vmulsd	xmm6, xmm8, qword ptr [rcx - 0x78]
     146:      	vaddsd	xmm6, xmm6, xmm1
     14a:      	vmulsd	xmm5, xmm5, qword ptr [rcx - 0x58]
     14f:      	vaddsd	xmm5, xmm6, xmm5
     153:      	vaddsd	xmm4, xmm5, xmm4
     157:      	vaddsd	xmm4, xmm4, qword ptr [rcx - 0x18]
     15c:      	vmovddup	xmm5, xmm4              # xmm5 = xmm4[0,0]
     160:      	vdivpd	xmm2, xmm2, xmm5
     164:      	vdivsd	xmm3, xmm3, xmm4
     168:      	vmovupd	xmmword ptr [rdx - 0x10], xmm2
     16d:      	vmovsd	qword ptr [rdx], xmm3
     171:      	add	rcx, 0x98
     178:      	add	rdx, 0x18
     17c:      	dec	r8
     17f:      	jne	0xc0 <mag_point_matrix4d_independent+0xc0>
     185:      	vmovaps	xmm6, xmmword ptr [rsp + 0x90]
     18e:      	vmovaps	xmm7, xmmword ptr [rsp + 0xa0]
     197:      	vmovaps	xmm8, xmmword ptr [rsp + 0xb0]
     1a0:      	vmovaps	xmm9, xmmword ptr [rsp + 0xc0]
     1a9:      	vmovaps	xmm10, xmmword ptr [rsp + 0xd0]
     1b2:      	vmovaps	xmm11, xmmword ptr [rsp + 0xe0]
     1bb:      	vmovaps	xmm12, xmmword ptr [rsp + 0xf0]
     1c4:      	vmovaps	xmm13, xmmword ptr [rsp + 0x100]
     1cd:      	vmovaps	xmm14, xmmword ptr [rsp + 0x110]
     1d6:      	vmovaps	xmm15, xmmword ptr [rsp + 0x120]
     1df:      	add	rsp, 0x138
     1e6:      	vzeroupper
     1e9:      	ret
     1ea:      	mov	rax, r8
     1ed:      	and	rax, -0x4
     1f1:      	lea	r9, [rcx + 0x258]
     1f8:      	mov	r10, rax
     1fb:      	mov	r11, rdx
     1fe:      	nop
     200:      	vmovsd	xmm0, qword ptr [r9 - 0x98]
     209:      	vmovhpd	xmm1, xmm0, qword ptr [r9] # xmm1 = xmm0[0],mem[0]
     20e:      	vmovsd	xmm0, qword ptr [r9 - 0x1c8]
     217:      	vmovhpd	xmm3, xmm0, qword ptr [r9 - 0x130] # xmm3 = xmm0[0],mem[0]
     220:      	vmovsd	xmm0, qword ptr [r9 - 0xa0]
     229:      	vmovhpd	xmm5, xmm0, qword ptr [r9 - 0x8] # xmm5 = xmm0[0],mem[0]
     22f:      	vmovsd	xmm0, qword ptr [r9 - 0x1d0]
     238:      	vmovhpd	xmm14, xmm0, qword ptr [r9 - 0x138] # xmm14 = xmm0[0],mem[0]
     241:      	vmovsd	xmm0, qword ptr [r9 - 0xa8]
     24a:      	vmovhps	xmm0, xmm0, qword ptr [r9 - 0x10] # xmm0 = xmm0[0,1],mem[0,1]
     250:      	vmovaps	xmmword ptr [rsp + 0x50], xmm0
     256:      	vmovsd	xmm0, qword ptr [r9 - 0x1d8]
     25f:      	vmovhpd	xmm6, xmm0, qword ptr [r9 - 0x140] # xmm6 = xmm0[0],mem[0]
     268:      	vmovsd	xmm0, qword ptr [r9 - 0x118]
     271:      	vmovhps	xmm0, xmm0, qword ptr [r9 - 0x80] # xmm0 = xmm0[0,1],mem[0,1]
     277:      	vmovaps	xmmword ptr [rsp + 0x30], xmm0
     27d:      	vmovsd	xmm0, qword ptr [r9 - 0x248]
     286:      	vmovhps	xmm0, xmm0, qword ptr [r9 - 0x1b0] # xmm0 = xmm0[0,1],mem[0,1]
     28f:      	vmovups	ymmword ptr [rsp + 0x70], ymm0
     295:      	vmovsd	xmm2, qword ptr [r9 - 0x250]
     29e:      	vmovsd	xmm0, qword ptr [r9 - 0xf8]
     2a7:      	vmovhps	xmm0, xmm0, qword ptr [r9 - 0x60] # xmm0 = xmm0[0,1],mem[0,1]
     2ad:      	vmovaps	xmmword ptr [rsp + 0x20], xmm0
     2b3:      	vmovsd	xmm0, qword ptr [r9 - 0x240]
     2bc:      	vmovsd	xmm10, qword ptr [r9 - 0x228]
     2c5:      	vmovhpd	xmm10, xmm10, qword ptr [r9 - 0x190] # xmm10 = xmm10[0],mem[0]
     2ce:      	vmovsd	xmm11, qword ptr [r9 - 0xd8]
     2d7:      	vmovhps	xmm4, xmm11, qword ptr [r9 - 0x40] # xmm4 = xmm11[0,1],mem[0,1]
     2dd:      	vmovaps	xmmword ptr [rsp + 0x10], xmm4
     2e3:      	vmovsd	xmm12, qword ptr [r9 - 0x110]
     2ec:      	vmovhpd	xmm13, xmm12, qword ptr [r9 - 0x78] # xmm13 = xmm12[0],mem[0]
     2f2:      	vmovhpd	xmm11, xmm0, qword ptr [r9 - 0x1a8] # xmm11 = xmm0[0],mem[0]
     2fb:      	vmovsd	xmm12, qword ptr [r9 - 0x208]
     304:      	vmovsd	xmm0, qword ptr [r9 - 0x120]
     30d:      	vmovhps	xmm0, xmm0, qword ptr [r9 - 0x88] # xmm0 = xmm0[0,1],mem[0,1]
     316:      	vmovaps	xmmword ptr [rsp], xmm0
     31b:      	vmovhpd	xmm9, xmm2, qword ptr [r9 - 0x1b8] # xmm9 = xmm2[0],mem[0]
     324:      	vmovhpd	xmm4, xmm12, qword ptr [r9 - 0x170] # xmm4 = xmm12[0],mem[0]
     32d:      	vmovsd	xmm12, qword ptr [r9 - 0xb8]
     336:      	vmovhps	xmm7, xmm12, qword ptr [r9 - 0x20] # xmm7 = xmm12[0,1],mem[0,1]
     33c:      	vinsertf128	ymm8, ymm3, xmm1, 0x1
     342:      	vmovsd	xmm12, qword ptr [r9 - 0x1e8]
     34b:      	vmovhps	xmm3, xmm12, qword ptr [r9 - 0x150] # xmm3 = xmm12[0,1],mem[0,1]
     354:      	vinsertf128	ymm12, ymm14, xmm5, 0x1
     35a:      	vmovsd	xmm15, qword ptr [r9 - 0xf0]
     363:      	vmovhpd	xmm5, xmm15, qword ptr [r9 - 0x58] # xmm5 = xmm15[0],mem[0]
     369:      	vinsertf128	ymm6, ymm6, xmmword ptr [rsp + 0x50], 0x1
     371:      	vmovsd	xmm15, qword ptr [r9 - 0x220]
     37a:      	vmovhpd	xmm1, xmm15, qword ptr [r9 - 0x188] # xmm1 = xmm15[0],mem[0]
     383:      	vmovupd	ymm0, ymmword ptr [rsp + 0x70]
     389:      	vinsertf128	ymm15, ymm0, xmmword ptr [rsp + 0x30], 0x1
     391:      	vmovsd	xmm14, qword ptr [r9 - 0xd0]
     39a:      	vmovhpd	xmm2, xmm14, qword ptr [r9 - 0x38] # xmm2 = xmm14[0],mem[0]
     3a0:      	vinsertf128	ymm14, ymm10, xmmword ptr [rsp + 0x20], 0x1
     3a8:      	vmovsd	xmm10, qword ptr [r9 - 0x200]
     3b1:      	vmovhpd	xmm0, xmm10, qword ptr [r9 - 0x168] # xmm0 = xmm10[0],mem[0]
     3ba:      	vinsertf128	ymm10, ymm4, xmmword ptr [rsp + 0x10], 0x1
     3c2:      	vmovsd	xmm4, qword ptr [r9 - 0xb0]
     3cb:      	vmovhps	xmm4, xmm4, qword ptr [r9 - 0x18] # xmm4 = xmm4[0,1],mem[0,1]
     3d1:      	vinsertf128	ymm3, ymm3, xmm7, 0x1
     3d7:      	vmovups	ymmword ptr [rsp + 0x50], ymm3
     3dd:      	vmovsd	xmm3, qword ptr [r9 - 0x1e0]
     3e6:      	vmovhps	xmm3, xmm3, qword ptr [r9 - 0x148] # xmm3 = xmm3[0,1],mem[0,1]
     3ef:      	vinsertf128	ymm13, ymm11, xmm13, 0x1
     3f5:      	vmovsd	xmm7, qword ptr [r9 - 0xc0]
     3fe:      	vmovhpd	xmm7, xmm7, qword ptr [r9 - 0x28] # xmm7 = xmm7[0],mem[0]
     404:      	vinsertf128	ymm11, ymm1, xmm5, 0x1
     40a:      	vmovsd	xmm1, qword ptr [r9 - 0x1f0]
     413:      	vmovhpd	xmm5, xmm1, qword ptr [r9 - 0x158] # xmm5 = xmm1[0],mem[0]
     41c:      	vinsertf128	ymm1, ymm0, xmm2, 0x1
     422:      	vmovsd	xmm0, qword ptr [r9 - 0xc8]
     42b:      	vmovhpd	xmm2, xmm0, qword ptr [r9 - 0x30] # xmm2 = xmm0[0],mem[0]
     431:      	vinsertf128	ymm0, ymm3, xmm4, 0x1
     437:      	vmovups	ymmword ptr [rsp + 0x30], ymm0
     43d:      	vmovsd	xmm3, qword ptr [r9 - 0x1f8]
     446:      	vmovhpd	xmm4, xmm3, qword ptr [r9 - 0x160] # xmm4 = xmm3[0],mem[0]
     44f:      	vinsertf128	ymm3, ymm5, xmm7, 0x1
     455:      	vmovsd	xmm5, qword ptr [r9 - 0x128]
     45e:      	vmovhpd	xmm5, xmm5, qword ptr [r9 - 0x90] # xmm5 = xmm5[0],mem[0]
     467:      	vinsertf128	ymm2, ymm4, xmm2, 0x1
     46d:      	vmovsd	xmm4, qword ptr [r9 - 0x258]
     476:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x1c0] # xmm4 = xmm4[0],mem[0]
     47f:      	vinsertf128	ymm7, ymm9, xmmword ptr [rsp], 0x1
     486:      	vmovsd	xmm9, qword ptr [r9 - 0x108]
     48f:      	vmovhpd	xmm9, xmm9, qword ptr [r9 - 0x70] # xmm9 = xmm9[0],mem[0]
     495:      	vinsertf128	ymm4, ymm4, xmm5, 0x1
     49b:      	vmovsd	xmm5, qword ptr [r9 - 0x238]
     4a4:      	vmovhpd	xmm5, xmm5, qword ptr [r9 - 0x1a0] # xmm5 = xmm5[0],mem[0]
     4ad:      	vinsertf128	ymm5, ymm5, xmm9, 0x1
     4b3:      	vmovsd	xmm9, qword ptr [r9 - 0x100]
     4bc:      	vmovhpd	xmm9, xmm9, qword ptr [r9 - 0x68] # xmm9 = xmm9[0],mem[0]
     4c2:      	vmovsd	xmm0, qword ptr [r9 - 0x230]
     4cb:      	vmovhpd	xmm0, xmm0, qword ptr [r9 - 0x198] # xmm0 = xmm0[0],mem[0]
     4d4:      	vinsertf128	ymm0, ymm0, xmm9, 0x1
     4da:      	vmulpd	ymm9, ymm15, ymm6
     4de:      	vmulpd	ymm13, ymm13, ymm6
     4e2:      	vmulpd	ymm4, ymm6, ymm4
     4e6:      	vmulpd	ymm6, ymm6, ymm7
     4ea:      	vmulpd	ymm7, ymm12, ymm14
     4ef:      	vmulpd	ymm11, ymm12, ymm11
     4f4:      	vmulpd	ymm0, ymm12, ymm0
     4f8:      	vmulpd	ymm5, ymm12, ymm5
     4fc:      	vxorpd	xmm14, xmm14, xmm14
     501:      	vaddpd	ymm9, ymm9, ymm14
     506:      	vmulpd	ymm10, ymm8, ymm10
     50b:      	vaddpd	ymm12, ymm13, ymm14
     510:      	vaddpd	ymm7, ymm9, ymm7
     514:      	vmulpd	ymm1, ymm8, ymm1
     518:      	vaddpd	ymm6, ymm14, ymm6
     51c:      	vaddpd	ymm4, ymm14, ymm4
     520:      	vaddpd	ymm9, ymm12, ymm11
     525:      	vmovsd	xmm11, qword ptr [r9 - 0xe0]
     52e:      	vmovhpd	xmm11, xmm11, qword ptr [r9 - 0x48] # xmm11 = xmm11[0],mem[0]
     534:      	vaddpd	ymm0, ymm6, ymm0
     538:      	vmovsd	xmm6, qword ptr [r9 - 0x210]
     541:      	vmovhpd	xmm6, xmm6, qword ptr [r9 - 0x178] # xmm6 = xmm6[0],mem[0]
     54a:      	vaddpd	ymm4, ymm4, ymm5
     54e:      	vmovsd	xmm5, qword ptr [r9 - 0xe8]
     557:      	vmovhpd	xmm5, xmm5, qword ptr [r9 - 0x50] # xmm5 = xmm5[0],mem[0]
     55d:      	vaddpd	ymm7, ymm10, ymm7
     561:      	vmovsd	xmm10, qword ptr [r9 - 0x218]
     56a:      	vmovhpd	xmm10, xmm10, qword ptr [r9 - 0x180] # xmm10 = xmm10[0],mem[0]
     573:      	vaddpd	ymm1, ymm9, ymm1
     577:      	vinsertf128	ymm6, ymm6, xmm11, 0x1
     57d:      	vinsertf128	ymm5, ymm10, xmm5, 0x1
     583:      	vmulpd	ymm5, ymm8, ymm5
     587:      	vaddpd	ymm7, ymm7, ymmword ptr [rsp + 0x50]
     58d:      	vaddpd	ymm4, ymm4, ymm5
     591:      	vmulpd	ymm5, ymm8, ymm6
     595:      	vaddpd	ymm0, ymm0, ymm5
     599:      	vaddpd	ymm1, ymm1, ymmword ptr [rsp + 0x30]
     59f:      	vaddpd	ymm0, ymm3, ymm0
     5a3:      	vdivpd	ymm0, ymm0, ymm1
     5a7:      	vaddpd	ymm2, ymm2, ymm4
     5ab:      	vdivpd	ymm3, ymm7, ymm1
     5af:      	vdivpd	ymm1, ymm2, ymm1
     5b3:      	vinsertf128	ymm2, ymm1, xmm3, 0x1
     5b9:      	vmovddup	xmm4, xmm0              # xmm4 = xmm0[0,0]
     5bd:      	vperm2f128	ymm4, ymm4, ymm1, 0x20 # ymm4 = ymm4[0,1],ymm1[0,1]
     5c3:      	vperm2f128	ymm5, ymm1, ymm3, 0x31 # ymm5 = ymm1[2,3],ymm3[2,3]
     5c9:      	vblendpd	ymm2, ymm2, ymm4, 0xa   # ymm2 = ymm2[0],ymm4[1],ymm2[2],ymm4[3]
     5cf:      	vshufpd	ymm4, ymm0, ymm0, 0x5   # ymm4 = ymm0[1,0,3,2]
     5d4:      	vperm2f128	ymm4, ymm3, ymm4, 0x31 # ymm4 = ymm3[2,3],ymm4[2,3]
     5da:      	vshufpd	ymm0, ymm0, ymm0, 0x1   # ymm0 = ymm0[1,0,2,2]
     5df:      	vblendpd	ymm4, ymm4, ymm5, 0xa   # ymm4 = ymm4[0],ymm5[1],ymm4[2],ymm5[3]
     5e5:      	vblendpd	ymm0, ymm0, ymm1, 0x4   # ymm0 = ymm0[0,1],ymm1[2],ymm0[3]
     5eb:      	vblendpd	ymm0, ymm0, ymm3, 0x2   # ymm0 = ymm0[0],ymm3[1],ymm0[2,3]
     5f1:      	vmovupd	ymmword ptr [r11 + 0x40], ymm4
     5f7:      	vmovupd	ymmword ptr [r11 + 0x20], ymm0
     5fd:      	vmovupd	ymmword ptr [r11], ymm2
     602:      	add	r9, 0x260
     609:      	add	r11, 0x60
     60d:      	add	r10, -0x4
     611:      	jne	0x200 <mag_point_matrix4d_independent+0x200>
     617:      	cmp	r8, rax
     61a:      	je	0x185 <mag_point_matrix4d_independent+0x185>
     620:      	jmp	0x96 <mag_point_matrix4d_independent+0x96>
0000000000000000 <dex_point_matrix4d_dependent>:
       0:      	test	r8, r8
       3:      	je	0x67 <dex_point_matrix4d_dependent+0x67>
       5:      	add	rcx, 0x60
       9:      	vmovapd	xmm0, xmmword ptr [rip] # 0x11 <dex_point_matrix4d_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
      11:      	vmovsd	xmm1, qword ptr [rip]   # 0x19 <dex_point_matrix4d_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
      19:      	nop	dword ptr [rax]
      20:      	vbroadcastsd	ymm1, xmm1
      25:      	vmulpd	ymm1, ymm1, ymmword ptr [rcx - 0x20]
      2a:      	vpermpd	ymm2, ymm0, 0x55        # ymm2 = ymm0[1,1,1,1]
      30:      	vmulpd	ymm2, ymm2, ymmword ptr [rcx - 0x40]
      35:      	vbroadcastsd	ymm0, xmm0
      3a:      	vmulpd	ymm0, ymm0, ymmword ptr [rcx - 0x60]
      3f:      	vaddpd	ymm0, ymm2, ymm0
      43:      	vaddpd	ymm0, ymm1, ymm0
      47:      	vaddpd	ymm0, ymm0, ymmword ptr [rcx]
      4b:      	vextractf128	xmm1, ymm0, 0x1
      51:      	sub	rcx, -0x80
      55:      	dec	r8
      58:      	jne	0x20 <dex_point_matrix4d_dependent+0x20>
      5a:      	vmovapd	xmmword ptr [rdx], xmm0
      5e:      	vmovsd	qword ptr [rdx + 0x10], xmm1
      63:      	vzeroupper
      66:      	ret
      67:      	vmovaps	xmm0, xmmword ptr [rip] # 0x6f <dex_point_matrix4d_dependent+0x6f>
		000000000000006b:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
      6f:      	vmovsd	xmm1, qword ptr [rip]   # 0x77 <dex_point_matrix4d_dependent+0x77>
		0000000000000073:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
      77:      	vmovaps	xmmword ptr [rdx], xmm0
      7b:      	vmovsd	qword ptr [rdx + 0x10], xmm1
      80:      	vzeroupper
      83:      	ret
0000000000000000 <mag_point_matrix4d_dependent>:
       0:      	test	r8, r8
       3:      	je	0xa1 <mag_point_matrix4d_dependent+0xa1>
       9:      	add	rcx, 0x70
       d:      	vmovapd	xmm2, xmmword ptr [rip] # 0x15 <mag_point_matrix4d_dependent+0x15>
		0000000000000011:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
      15:      	vmovsd	xmm1, qword ptr [rip]   # 0x1d <mag_point_matrix4d_dependent+0x1d>
		0000000000000019:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
      1d:      	vxorpd	xmm0, xmm0, xmm0
      21:      	nop	word ptr cs:[rax + rax]
      30:      	vmovddup	xmm3, xmm2              # xmm3 = xmm2[0,0]
      34:      	vmulpd	xmm4, xmm3, xmmword ptr [rcx - 0x70]
      39:      	vaddpd	xmm4, xmm4, xmm0
      3d:      	vshufpd	xmm2, xmm2, xmm2, 0x3   # xmm2 = xmm2[1,1]
      42:      	vmulpd	xmm5, xmm2, xmmword ptr [rcx - 0x50]
      47:      	vaddpd	xmm4, xmm4, xmm5
      4b:      	vmovddup	xmm1, xmm1              # xmm1 = xmm1[0,0]
      4f:      	vmulpd	xmm5, xmm1, xmmword ptr [rcx - 0x30]
      54:      	vaddpd	xmm4, xmm4, xmm5
      58:      	vaddpd	xmm4, xmm4, xmmword ptr [rcx - 0x10]
      5d:      	vmulpd	xmm3, xmm3, xmmword ptr [rcx - 0x60]
      62:      	vaddpd	xmm3, xmm3, xmm0
      66:      	vmulpd	xmm2, xmm2, xmmword ptr [rcx - 0x40]
      6b:      	vaddpd	xmm2, xmm3, xmm2
      6f:      	vmulpd	xmm1, xmm1, xmmword ptr [rcx - 0x20]
      74:      	vaddpd	xmm1, xmm2, xmm1
      78:      	vaddpd	xmm1, xmm1, xmmword ptr [rcx]
      7c:      	vshufpd	xmm2, xmm1, xmm1, 0x3   # xmm2 = xmm1[1,1]
      81:      	vdivpd	xmm2, xmm4, xmm2
      85:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      8a:      	vdivsd	xmm1, xmm1, xmm3
      8e:      	sub	rcx, -0x80
      92:      	dec	r8
      95:      	jne	0x30 <mag_point_matrix4d_dependent+0x30>
      97:      	vmovupd	xmmword ptr [rdx], xmm2
      9b:      	vmovsd	qword ptr [rdx + 0x10], xmm1
      a0:      	ret
      a1:      	vmovaps	xmm2, xmmword ptr [rip] # 0xa9 <mag_point_matrix4d_dependent+0xa9>
		00000000000000a5:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
      a9:      	vmovsd	xmm1, qword ptr [rip]   # 0xb1 <mag_point_matrix4d_dependent+0xb1>
		00000000000000ad:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
      b1:      	vmovups	xmmword ptr [rdx], xmm2
      b5:      	vmovsd	qword ptr [rdx + 0x10], xmm1
      ba:      	ret
0000000000000000 <dex_rotate_quatf_independent>:
       0:      	sub	rsp, 0x48
       4:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
       a:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      10:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      16:      	vmovaps	xmmword ptr [rsp], xmm6
      1b:      	test	r8, r8
      1e:      	je	0x135 <dex_rotate_quatf_independent+0x135>
      24:      	mov	eax, 0x8
      29:      	vmovss	xmm0, dword ptr [rip]   # 0x31 <dex_rotate_quatf_independent+0x31>
		000000000000002d:  IMAGE_REL_AMD64_REL32	__real@bf800000
      31:      	nop	word ptr cs:[rax + rax]
      40:      	vmovsd	xmm2, qword ptr [rcx + 2*rax - 0xc]
      46:      	vmovd	xmm3, dword ptr [rcx + 2*rax - 0x10]
      4c:      	vmovsd	xmm1, qword ptr [rcx + 2*rax]
      51:      	vmovss	xmm4, dword ptr [rcx + 2*rax + 0x8]
      57:      	vinsertps	xmm5, xmm1, xmm4, 0x20 # xmm5 = xmm1[0,1],xmm4[0],xmm1[3]
      5d:      	vinsertps	xmm5, xmm5, dword ptr [rcx + 2*rax + 0xc], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
      65:      	vmovq	xmm6, xmm3              # xmm6 = xmm3[0],zero
      69:      	vshufps	xmm6, xmm6, xmm2, 0x4c  # xmm6 = xmm6[0,3],xmm2[0,1]
      6e:      	vshufps	xmm6, xmm6, xmm6, 0x78  # xmm6 = xmm6[0,2,3,1]
      73:      	vmulps	xmm5, xmm6, xmm5
      77:      	vshufpd	xmm6, xmm5, xmm5, 0x1   # xmm6 = xmm5[1,0]
      7c:      	vaddps	xmm5, xmm5, xmm6
      80:      	vmovshdup	xmm6, xmm5      # xmm6 = xmm5[1,1,3,3]
      84:      	vaddss	xmm5, xmm5, xmm6
      88:      	vaddss	xmm5, xmm5, xmm5
      8c:      	vmulss	xmm6, xmm3, xmm5
      90:      	vmovss	xmm7, dword ptr [rcx + 2*rax - 0x4]
      96:      	vaddss	xmm8, xmm7, xmm7
      9a:      	vmulss	xmm7, xmm8, xmm7
      9e:      	vaddss	xmm7, xmm7, xmm0
      a2:      	vmulss	xmm9, xmm4, xmm7
      a6:      	vbroadcastss	xmm7, xmm7
      ab:      	vmulps	xmm7, xmm1, xmm7
      af:      	vinsertps	xmm7, xmm7, xmm9, 0x20 # xmm7 = xmm7[0,1],xmm9[0],xmm7[3]
      b5:      	vbroadcastss	xmm5, xmm5
      ba:      	vmulps	xmm5, xmm2, xmm5
      be:      	vmovlhps	xmm6, xmm6, xmm5        # xmm6 = xmm6[0],xmm5[0]
      c2:      	vshufps	xmm5, xmm6, xmm5, 0xd8  # xmm5 = xmm6[0,2],xmm5[1,3]
      c7:      	vaddps	xmm5, xmm7, xmm5
      cb:      	vinsertps	xmm6, xmm2, xmm3, 0x20 # xmm6 = xmm2[0,1],xmm3[0],xmm2[3]
      d1:      	vshufps	xmm7, xmm1, xmm1, 0xc5  # xmm7 = xmm1[1,1,0,3]
      d6:      	vinsertps	xmm7, xmm7, xmm4, 0x10 # xmm7 = xmm7[0],xmm4[0],xmm7[2,3]
      dc:      	vshufps	xmm2, xmm2, xmm2, 0xc5  # xmm2 = xmm2[1,1,0,3]
      e1:      	vinsertps	xmm2, xmm2, xmm3, 0x10 # xmm2 = xmm2[0],xmm3[0],xmm2[2,3]
      e7:      	vmulps	xmm2, xmm2, xmm7
      eb:      	vmovlhps	xmm3, xmm4, xmm1        # xmm3 = xmm4[0],xmm1[0]
      ef:      	vshufps	xmm1, xmm3, xmm1, 0xd8  # xmm1 = xmm3[0,2],xmm1[1,3]
      f4:      	vmulps	xmm1, xmm6, xmm1
      f8:      	vsubps	xmm1, xmm1, xmm2
      fc:      	vmulss	xmm2, xmm8, xmm1
     100:      	vbroadcastss	xmm3, xmm8
     105:      	vshufps	xmm1, xmm1, xmm1, 0xe9  # xmm1 = xmm1[1,2,2,3]
     10a:      	vmulps	xmm1, xmm3, xmm1
     10e:      	vmovlhps	xmm2, xmm2, xmm1        # xmm2 = xmm2[0],xmm1[0]
     112:      	vshufps	xmm1, xmm2, xmm1, 0xd8  # xmm1 = xmm2[0,2],xmm1[1,3]
     117:      	vaddps	xmm1, xmm1, xmm5
     11b:      	vmovlps	qword ptr [rdx + rax - 0x8], xmm1
     121:      	vextractps	dword ptr [rdx + rax], xmm1, 0x2
     128:      	add	rax, 0x10
     12c:      	dec	r8
     12f:      	jne	0x40 <dex_rotate_quatf_independent+0x40>
     135:      	vmovaps	xmm6, xmmword ptr [rsp]
     13a:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     140:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     146:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     14c:      	add	rsp, 0x48
     150:      	ret
0000000000000000 <mag_rotate_quatf_independent>:
       0:      	sub	rsp, 0x68
       4:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
       a:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      10:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      16:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      1c:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      22:      	vmovaps	xmmword ptr [rsp], xmm6
      27:      	test	r8, r8
      2a:      	je	0x13a <mag_rotate_quatf_independent+0x13a>
      30:      	cmp	r8, 0x8
      34:      	jb	0x5e <mag_rotate_quatf_independent+0x5e>
      36:      	lea	rax, [r8 + 8*r8]
      3a:      	lea	rax, [rax + 2*rax]
      3e:      	add	rax, rcx
      41:      	add	rax, r8
      44:      	cmp	rdx, rax
      47:      	jae	0x165 <mag_rotate_quatf_independent+0x165>
      4d:      	lea	rax, [r8 + 2*r8]
      51:      	lea	rax, [rdx + 4*rax]
      55:      	cmp	rcx, rax
      58:      	jae	0x165 <mag_rotate_quatf_independent+0x165>
      5e:      	xor	eax, eax
      60:      	lea	r9, [rax + 8*rax]
      64:      	lea	r9, [r9 + 2*r9]
      68:      	add	rcx, rax
      6b:      	add	rcx, r9
      6e:      	lea	r9, [rax + 2*rax]
      72:      	lea	rdx, [rdx + 4*r9]
      76:      	add	rdx, 0x8
      7a:      	sub	r8, rax
      7d:      	nop	dword ptr [rax]
      80:      	vmovss	xmm0, dword ptr [rcx + 0x18]
      85:      	vmovss	xmm1, dword ptr [rcx]
      89:      	vmovsd	xmm2, qword ptr [rcx + 0x4]
      8e:      	vmovsd	xmm3, qword ptr [rcx + 0x10]
      93:      	vbroadcastss	xmm4, xmm3
      98:      	vblendps	xmm4, xmm4, xmm0, 0x1   # xmm4 = xmm0[0],xmm4[1,2,3]
      9e:      	vmulps	xmm5, xmm2, xmm4
      a2:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
      a8:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
      ad:      	vmovshdup	xmm6, xmm2      # xmm6 = xmm2[1,1,3,3]
      b1:      	vinsertps	xmm6, xmm6, xmm1, 0x10 # xmm6 = xmm6[0],xmm1[0],xmm6[2,3]
      b7:      	vmulps	xmm4, xmm4, xmm6
      bb:      	vsubps	xmm4, xmm5, xmm4
      bf:      	vmovshdup	xmm5, xmm3      # xmm5 = xmm3[1,1,3,3]
      c3:      	vmulss	xmm5, xmm5, xmm1
      c7:      	vmulss	xmm7, xmm2, xmm3
      cb:      	vsubss	xmm5, xmm5, xmm7
      cf:      	vaddps	xmm4, xmm4, xmm4
      d3:      	vaddss	xmm5, xmm5, xmm5
      d7:      	vbroadcastss	xmm7, dword ptr [rcx + 0xc]
      dd:      	vmulps	xmm8, xmm7, xmm4
      e1:      	vmulss	xmm7, xmm7, xmm5
      e5:      	vaddps	xmm3, xmm8, xmm3
      e9:      	vaddss	xmm0, xmm0, xmm7
      ed:      	vunpcklps	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
      f1:      	vmulps	xmm7, xmm2, xmm7
      f5:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
      fb:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     100:      	vmulps	xmm5, xmm6, xmm5
     104:      	vsubps	xmm5, xmm7, xmm5
     108:      	vaddps	xmm3, xmm3, xmm5
     10c:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     110:      	vmulss	xmm1, xmm1, xmm5
     114:      	vmulss	xmm2, xmm2, xmm4
     118:      	vsubss	xmm1, xmm1, xmm2
     11c:      	vaddss	xmm0, xmm0, xmm1
     120:      	vmovlps	qword ptr [rdx - 0x8], xmm3
     125:      	vmovss	dword ptr [rdx], xmm0
     129:      	add	rcx, 0x1c
     12d:      	add	rdx, 0xc
     131:      	dec	r8
     134:      	jne	0x80 <mag_rotate_quatf_independent+0x80>
     13a:      	vmovaps	xmm6, xmmword ptr [rsp]
     13f:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     145:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     14b:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     151:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     157:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     15d:      	add	rsp, 0x68
     161:      	vzeroupper
     164:      	ret
     165:      	mov	rax, r8
     168:      	and	rax, -0x8
     16c:      	lea	r9, [rcx + 0xdc]
     173:      	mov	r10, rax
     176:      	mov	r11, rdx
     179:      	nop	dword ptr [rax]
     180:      	vmovss	xmm0, dword ptr [r9 - 0x68]
     186:      	vinsertps	xmm0, xmm0, dword ptr [r9 - 0x4c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     18d:      	vinsertps	xmm0, xmm0, dword ptr [r9 - 0x30], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     194:      	vinsertps	xmm0, xmm0, dword ptr [r9 - 0x14], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     19b:      	vmovss	xmm3, dword ptr [r9 - 0xdc]
     1a4:      	vmovss	xmm1, dword ptr [r9 - 0xd8]
     1ad:      	vmovss	xmm5, dword ptr [r9 - 0xd4]
     1b6:      	vinsertps	xmm1, xmm1, dword ptr [r9 - 0xbc], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     1c0:      	vinsertps	xmm2, xmm1, dword ptr [r9 - 0xa0], 0x20 # xmm2 = xmm1[0,1],mem[0],xmm1[3]
     1ca:      	vmovss	xmm1, dword ptr [r9 - 0xd0]
     1d3:      	vinsertps	xmm2, xmm2, dword ptr [r9 - 0x84], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     1dd:      	vmovss	xmm4, dword ptr [r9 - 0x54]
     1e3:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x38], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     1ea:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x1c], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     1f1:      	vinsertf128	ymm0, ymm2, xmm0, 0x1
     1f7:      	vinsertps	xmm2, xmm4, dword ptr [r9], 0x30 # xmm2 = xmm4[0,1,2],mem[0]
     1fd:      	vmovss	xmm4, dword ptr [r9 - 0xc4]
     206:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0xa8], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     210:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x8c], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     21a:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x70], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     221:      	vinsertf128	ymm2, ymm4, xmm2, 0x1
     227:      	vmovss	xmm4, dword ptr [r9 - 0x58]
     22d:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x3c], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     234:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x20], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     23b:      	vmulps	ymm6, ymm0, ymm2
     23f:      	vinsertps	xmm4, xmm4, dword ptr [r9 - 0x4], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     246:      	vmovss	xmm7, dword ptr [r9 - 0xc8]
     24f:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0xac], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     259:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x90], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     263:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x74], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
     26a:      	vinsertf128	ymm4, ymm7, xmm4, 0x1
     270:      	vmovss	xmm7, dword ptr [r9 - 0x64]
     276:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x48], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     27d:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x2c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     284:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x10], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
     28b:      	vinsertps	xmm5, xmm5, dword ptr [r9 - 0xb8], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     295:      	vinsertps	xmm5, xmm5, dword ptr [r9 - 0x9c], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     29f:      	vinsertps	xmm5, xmm5, dword ptr [r9 - 0x80], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     2a6:      	vinsertf128	ymm5, ymm5, xmm7, 0x1
     2ac:      	vmovss	xmm7, dword ptr [r9 - 0x5c]
     2b2:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x40], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     2b9:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x24], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     2c0:      	vinsertps	xmm7, xmm7, dword ptr [r9 - 0x8], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
     2c7:      	vmulps	ymm8, ymm4, ymm5
     2cb:      	vmovss	xmm9, dword ptr [r9 - 0xcc]
     2d4:      	vinsertps	xmm9, xmm9, dword ptr [r9 - 0xb0], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
     2de:      	vinsertps	xmm9, xmm9, dword ptr [r9 - 0x94], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
     2e8:      	vinsertps	xmm9, xmm9, dword ptr [r9 - 0x78], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
     2ef:      	vsubps	ymm8, ymm6, ymm8
     2f4:      	vinsertf128	ymm6, ymm9, xmm7, 0x1
     2fa:      	vmulps	ymm7, ymm5, ymm6
     2fe:      	vmovss	xmm9, dword ptr [r9 - 0x6c]
     304:      	vinsertps	xmm9, xmm9, dword ptr [r9 - 0x50], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
     30b:      	vinsertps	xmm9, xmm9, dword ptr [r9 - 0x34], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
     312:      	vinsertps	xmm9, xmm9, dword ptr [r9 - 0x18], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
     319:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0xc0], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     323:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0xa4], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     32d:      	vinsertps	xmm3, xmm3, dword ptr [r9 - 0x88], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     337:      	vinsertf128	ymm3, ymm3, xmm9, 0x1
     33d:      	vmulps	ymm9, ymm2, ymm3
     341:      	vsubps	ymm7, ymm7, ymm9
     346:      	vmulps	ymm9, ymm4, ymm3
     34a:      	vmulps	ymm10, ymm0, ymm6
     34e:      	vsubps	ymm9, ymm9, ymm10
     353:      	vaddps	ymm8, ymm8, ymm8
     358:      	vaddps	ymm7, ymm7, ymm7
     35c:      	vaddps	ymm9, ymm9, ymm9
     361:      	vmovss	xmm10, dword ptr [r9 - 0x60]
     367:      	vinsertps	xmm10, xmm10, dword ptr [r9 - 0x44], 0x10 # xmm10 = xmm10[0],mem[0],xmm10[2,3]
     36e:      	vinsertps	xmm10, xmm10, dword ptr [r9 - 0x28], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
     375:      	vinsertps	xmm10, xmm10, dword ptr [r9 - 0xc], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
     37c:      	vinsertps	xmm1, xmm1, dword ptr [r9 - 0xb4], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     386:      	vinsertps	xmm1, xmm1, dword ptr [r9 - 0x98], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     390:      	vinsertps	xmm1, xmm1, dword ptr [r9 - 0x7c], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     397:      	vinsertf128	ymm1, ymm1, xmm10, 0x1
     39d:      	vmulps	ymm10, ymm9, ymm1
     3a1:      	vaddps	ymm2, ymm10, ymm2
     3a5:      	vmulps	ymm10, ymm3, ymm7
     3a9:      	vmulps	ymm11, ymm8, ymm0
     3ad:      	vsubps	ymm10, ymm10, ymm11
     3b2:      	vaddps	ymm2, ymm10, ymm2
     3b6:      	vmulps	ymm10, ymm1, ymm7
     3ba:      	vmulps	ymm1, ymm8, ymm1
     3be:      	vaddps	ymm1, ymm6, ymm1
     3c2:      	vaddps	ymm4, ymm10, ymm4
     3c6:      	vmulps	ymm0, ymm9, ymm0
     3ca:      	vmulps	ymm6, ymm8, ymm5
     3ce:      	vmulps	ymm5, ymm5, ymm7
     3d2:      	vsubps	ymm0, ymm0, ymm5
     3d6:      	vaddps	ymm0, ymm1, ymm0
     3da:      	vmulps	ymm1, ymm9, ymm3
     3de:      	vsubps	ymm1, ymm6, ymm1
     3e2:      	vaddps	ymm1, ymm4, ymm1
     3e6:      	vpermpd	ymm3, ymm0, 0x60        # ymm3 = ymm0[0,0,2,1]
     3ec:      	vshufps	xmm4, xmm1, xmm1, 0xa1  # xmm4 = xmm1[1,0,2,2]
     3f1:      	vpermpd	ymm4, ymm4, 0x44        # ymm4 = ymm4[0,1,0,1]
     3f7:      	vblendps	ymm3, ymm3, ymm4, 0x92  # ymm3 = ymm3[0],ymm4[1],ymm3[2,3],ymm4[4],ymm3[5,6],ymm4[7]
     3fd:      	vbroadcastsd	ymm4, xmm2
     402:      	vblendps	ymm3, ymm3, ymm4, 0x24  # ymm3 = ymm3[0,1],ymm4[2],ymm3[3,4],ymm4[5],ymm3[6,7]
     408:      	vpermpd	ymm4, ymm0, 0xff        # ymm4 = ymm0[3,3,3,3]
     40e:      	vshufps	ymm5, ymm1, ymm1, 0xf9  # ymm5 = ymm1[1,2,3,3,5,6,7,7]
     413:      	vpermpd	ymm5, ymm5, 0xea        # ymm5 = ymm5[2,2,2,3]
     419:      	vblendps	ymm4, ymm5, ymm4, 0x24  # ymm4 = ymm5[0,1],ymm4[2],ymm5[3,4],ymm4[5],ymm5[6,7]
     41f:      	vpermpd	ymm5, ymm2, 0xf6        # ymm5 = ymm2[2,1,3,3]
     425:      	vblendps	ymm4, ymm4, ymm5, 0x92  # ymm4 = ymm4[0],ymm5[1],ymm4[2,3],ymm5[4],ymm4[5,6],ymm5[7]
     42b:      	vshufps	ymm1, ymm1, ymm1, 0xf0  # ymm1 = ymm1[0,0,3,3,4,4,7,7]
     430:      	vshufpd	ymm0, ymm0, ymm0, 0x1   # ymm0 = ymm0[1,0,2,2]
     435:      	vblendps	ymm0, ymm0, ymm1, 0x24  # ymm0 = ymm0[0,1],ymm1[2],ymm0[3,4],ymm1[5],ymm0[6,7]
     43b:      	vshufpd	ymm1, ymm2, ymm2, 0x3   # ymm1 = ymm2[1,1,2,2]
     440:      	vblendps	ymm0, ymm0, ymm1, 0x49  # ymm0 = ymm1[0],ymm0[1,2],ymm1[3],ymm0[4,5],ymm1[6],ymm0[7]
     446:      	vmovups	ymmword ptr [r11 + 0x20], ymm0
     44c:      	vmovups	ymmword ptr [r11 + 0x40], ymm4
     452:      	vmovups	ymmword ptr [r11], ymm3
     457:      	add	r9, 0xe0
     45e:      	add	r11, 0x60
     462:      	add	r10, -0x8
     466:      	jne	0x180 <mag_rotate_quatf_independent+0x180>
     46c:      	cmp	r8, rax
     46f:      	je	0x13a <mag_rotate_quatf_independent+0x13a>
     475:      	jmp	0x60 <mag_rotate_quatf_independent+0x60>
0000000000000000 <dex_rotate_quatf_dependent>:
       0:      	sub	rsp, 0x68
       4:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
       a:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      10:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      16:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      1c:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      22:      	vmovaps	xmmword ptr [rsp], xmm6
      27:      	test	r8, r8
      2a:      	je	0x139 <dex_rotate_quatf_dependent+0x139>
      30:      	vmovsd	xmm3, qword ptr [rip]   # 0x38 <dex_rotate_quatf_dependent+0x38>
		0000000000000034:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000003f400000bf000000
      38:      	vmovss	xmm2, dword ptr [rip]   # 0x40 <dex_rotate_quatf_dependent+0x40>
		000000000000003c:  IMAGE_REL_AMD64_REL32	__real@3f400000
      40:      	vmovd	xmm0, dword ptr [rip]   # 0x48 <dex_rotate_quatf_dependent+0x48>
		0000000000000044:  IMAGE_REL_AMD64_REL32	__real@3e800000
      48:      	vmovss	xmm1, dword ptr [rip]   # 0x50 <dex_rotate_quatf_dependent+0x50>
		000000000000004c:  IMAGE_REL_AMD64_REL32	__real@bf800000
      50:      	vmovsd	xmm4, qword ptr [rcx + 0x4]
      55:      	vmovd	xmm5, dword ptr [rcx]
      59:      	vmovq	xmm6, xmm0              # xmm6 = xmm0[0],zero
      5d:      	vshufps	xmm6, xmm6, xmm3, 0x4c  # xmm6 = xmm6[0,3],xmm3[0,1]
      62:      	vshufps	xmm6, xmm6, xmm6, 0x78  # xmm6 = xmm6[0,2,3,1]
      67:      	vmovq	xmm7, xmm5              # xmm7 = xmm5[0],zero
      6b:      	vshufps	xmm7, xmm7, xmm4, 0x4c  # xmm7 = xmm7[0,3],xmm4[0,1]
      70:      	vshufps	xmm7, xmm7, xmm7, 0x78  # xmm7 = xmm7[0,2,3,1]
      75:      	vmulps	xmm6, xmm6, xmm7
      79:      	vshufpd	xmm7, xmm6, xmm6, 0x1   # xmm7 = xmm6[1,0]
      7e:      	vaddps	xmm6, xmm6, xmm7
      82:      	vmovshdup	xmm7, xmm6      # xmm7 = xmm6[1,1,3,3]
      86:      	vaddss	xmm6, xmm6, xmm7
      8a:      	vaddss	xmm6, xmm6, xmm6
      8e:      	vmulss	xmm7, xmm5, xmm6
      92:      	vmovss	xmm8, dword ptr [rcx + 0xc]
      97:      	vaddss	xmm9, xmm8, xmm8
      9c:      	vmulss	xmm8, xmm8, xmm9
      a1:      	vaddss	xmm8, xmm8, xmm1
      a5:      	vmulss	xmm10, xmm8, xmm0
      a9:      	vmulss	xmm11, xmm8, xmm3
      ad:      	vinsertps	xmm10, xmm10, xmm11, 0x10 # xmm10 = xmm10[0],xmm11[0],xmm10[2,3]
      b3:      	vmulss	xmm2, xmm8, xmm2
      b7:      	vinsertps	xmm2, xmm10, xmm2, 0x20 # xmm2 = xmm10[0,1],xmm2[0],xmm10[3]
      bd:      	vbroadcastss	xmm6, xmm6
      c2:      	vmulps	xmm6, xmm4, xmm6
      c6:      	vmovlhps	xmm7, xmm7, xmm6        # xmm7 = xmm7[0],xmm6[0]
      ca:      	vshufps	xmm6, xmm7, xmm6, 0xd8  # xmm6 = xmm7[0,2],xmm6[1,3]
      cf:      	vaddps	xmm2, xmm2, xmm6
      d3:      	vinsertps	xmm6, xmm4, xmm5, 0x20 # xmm6 = xmm4[0,1],xmm5[0],xmm4[3]
      d9:      	vinsertps	xmm7, xmm3, xmm0, 0x20 # xmm7 = xmm3[0,1],xmm0[0],xmm3[3]
      df:      	vshufps	xmm4, xmm4, xmm4, 0xc5  # xmm4 = xmm4[1,1,0,3]
      e4:      	vinsertps	xmm4, xmm4, xmm5, 0x10 # xmm4 = xmm4[0],xmm5[0],xmm4[2,3]
      ea:      	vmulps	xmm4, xmm7, xmm4
      ee:      	vshufps	xmm3, xmm3, xmm3, 0xc5  # xmm3 = xmm3[1,1,0,3]
      f3:      	vinsertps	xmm0, xmm3, xmm0, 0x10 # xmm0 = xmm3[0],xmm0[0],xmm3[2,3]
      f9:      	vmulps	xmm0, xmm0, xmm6
      fd:      	vsubps	xmm0, xmm0, xmm4
     101:      	vmulss	xmm3, xmm9, xmm0
     105:      	vbroadcastss	xmm4, xmm9
     10a:      	vshufps	xmm0, xmm0, xmm0, 0xe9  # xmm0 = xmm0[1,2,2,3]
     10f:      	vmulps	xmm0, xmm4, xmm0
     113:      	vmovlhps	xmm3, xmm3, xmm0        # xmm3 = xmm3[0],xmm0[0]
     117:      	vshufps	xmm0, xmm3, xmm0, 0xd8  # xmm0 = xmm3[0,2],xmm0[1,3]
     11c:      	vaddps	xmm0, xmm0, xmm2
     120:      	vshufpd	xmm2, xmm0, xmm0, 0x1   # xmm2 = xmm0[1,0]
     125:      	vshufps	xmm3, xmm0, xmm0, 0xe9  # xmm3 = xmm0[1,2,2,3]
     12a:      	add	rcx, 0x10
     12e:      	dec	r8
     131:      	jne	0x50 <dex_rotate_quatf_dependent+0x50>
     137:      	jmp	0x149 <dex_rotate_quatf_dependent+0x149>
     139:      	vmovq	xmm0, qword ptr [rip]   # 0x141 <dex_rotate_quatf_dependent+0x141>
		000000000000013d:  IMAGE_REL_AMD64_REL32	__xmm@0000000000000000bf0000003e800000
     141:      	vmovss	xmm2, dword ptr [rip]   # 0x149 <dex_rotate_quatf_dependent+0x149>
		0000000000000145:  IMAGE_REL_AMD64_REL32	__real@3f400000
     149:      	vmovq	qword ptr [rdx], xmm0
     14d:      	vmovss	dword ptr [rdx + 0x8], xmm2
     152:      	vmovaps	xmm6, xmmword ptr [rsp]
     157:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     15d:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     163:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     169:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     16f:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     175:      	add	rsp, 0x68
     179:      	ret
0000000000000000 <mag_rotate_quatf_dependent>:
       0:      	sub	rsp, 0x38
       4:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
       a:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      10:      	vmovaps	xmmword ptr [rsp], xmm6
      15:      	vmovsd	xmm0, qword ptr [rip]   # 0x1d <mag_rotate_quatf_dependent+0x1d>
		0000000000000019:  IMAGE_REL_AMD64_REL32	__xmm@0000000000000000bf0000003e800000
      1d:      	vmovss	xmm1, dword ptr [rip]   # 0x25 <mag_rotate_quatf_dependent+0x25>
		0000000000000021:  IMAGE_REL_AMD64_REL32	__real@3f400000
      25:      	test	r8, r8
      28:      	je	0xda <mag_rotate_quatf_dependent+0xda>
      2e:      	nop
      30:      	vmovss	xmm2, dword ptr [rcx]
      34:      	vmovshdup	xmm3, xmm0      # xmm3 = xmm0[1,1,3,3]
      38:      	vmulss	xmm3, xmm3, xmm2
      3c:      	vmovsd	xmm4, qword ptr [rcx + 0x4]
      41:      	vbroadcastss	xmm5, xmm0
      46:      	vblendps	xmm5, xmm5, xmm1, 0x1   # xmm5 = xmm1[0],xmm5[1,2,3]
      4c:      	vmulps	xmm6, xmm5, xmm4
      50:      	vblendps	xmm5, xmm5, xmm0, 0x2   # xmm5 = xmm5[0],xmm0[1],xmm5[2,3]
      56:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
      5b:      	vmovshdup	xmm7, xmm4      # xmm7 = xmm4[1,1,3,3]
      5f:      	vinsertps	xmm7, xmm7, xmm2, 0x10 # xmm7 = xmm7[0],xmm2[0],xmm7[2,3]
      65:      	vmulps	xmm5, xmm5, xmm7
      69:      	vsubps	xmm5, xmm6, xmm5
      6d:      	vmulss	xmm6, xmm0, xmm4
      71:      	vsubss	xmm3, xmm3, xmm6
      75:      	vaddps	xmm5, xmm5, xmm5
      79:      	vaddss	xmm3, xmm3, xmm3
      7d:      	vbroadcastss	xmm6, dword ptr [rcx + 0xc]
      83:      	vmulps	xmm8, xmm6, xmm5
      87:      	vmulss	xmm6, xmm6, xmm3
      8b:      	vaddps	xmm0, xmm8, xmm0
      8f:      	vaddss	xmm1, xmm1, xmm6
      93:      	vbroadcastss	xmm6, xmm5
      98:      	vblendps	xmm3, xmm6, xmm3, 0x1   # xmm3 = xmm3[0],xmm6[1,2,3]
      9e:      	vmulps	xmm6, xmm4, xmm3
      a2:      	vblendps	xmm3, xmm3, xmm5, 0x2   # xmm3 = xmm3[0],xmm5[1],xmm3[2,3]
      a8:      	vshufps	xmm3, xmm3, xmm3, 0xe1  # xmm3 = xmm3[1,0,2,3]
      ad:      	vmulps	xmm3, xmm7, xmm3
      b1:      	vsubps	xmm3, xmm6, xmm3
      b5:      	vaddps	xmm0, xmm0, xmm3
      b9:      	vmovshdup	xmm3, xmm5      # xmm3 = xmm5[1,1,3,3]
      bd:      	vmulss	xmm2, xmm2, xmm3
      c1:      	vmulss	xmm3, xmm4, xmm5
      c5:      	vsubss	xmm2, xmm2, xmm3
      c9:      	vaddss	xmm1, xmm1, xmm2
      cd:      	add	rcx, 0x10
      d1:      	dec	r8
      d4:      	jne	0x30 <mag_rotate_quatf_dependent+0x30>
      da:      	vmovlps	qword ptr [rdx], xmm0
      de:      	vmovss	dword ptr [rdx + 0x8], xmm1
      e3:      	vmovaps	xmm6, xmmword ptr [rsp]
      e8:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      ee:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      f4:      	add	rsp, 0x38
      f8:      	ret
0000000000000000 <dex_rotate_quatd_independent>:
       0:      	sub	rsp, 0x58
       4:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
       a:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      10:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      16:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      1c:      	vmovapd	xmmword ptr [rsp], xmm6
      21:      	test	r8, r8
      24:      	je	0x148 <dex_rotate_quatd_independent+0x148>
      2a:      	mov	eax, 0x10
      2f:      	vxorpd	xmm0, xmm0, xmm0
      33:      	vmovsd	xmm1, qword ptr [rip]   # 0x3b <dex_rotate_quatd_independent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@bff0000000000000
      3b:      	nop	dword ptr [rax + rax]
      40:      	vmovapd	xmm4, xmmword ptr [rcx + 2*rax - 0x20]
      46:      	vmovapd	xmm2, xmmword ptr [rcx + 2*rax]
      4b:      	vmovapd	xmm3, xmmword ptr [rcx + 2*rax + 0x10]
      51:      	vbroadcastsd	ymm5, qword ptr [rcx + 2*rax - 0x10]
      58:      	vblendpd	ymm6, ymm4, ymm5, 0x4   # ymm6 = ymm4[0,1],ymm5[2],ymm4[3]
      5e:      	vblendpd	ymm6, ymm6, ymm0, 0x8   # ymm6 = ymm6[0,1,2],ymm0[3]
      64:      	vmulpd	ymm6, ymm6, ymmword ptr [rcx + 2*rax]
      69:      	vextractf128	xmm7, ymm6, 0x1
      6f:      	vaddpd	xmm6, xmm6, xmm7
      73:      	vshufpd	xmm7, xmm6, xmm6, 0x1   # xmm7 = xmm6[1,0]
      78:      	vaddsd	xmm6, xmm6, xmm7
      7c:      	vaddsd	xmm7, xmm6, xmm6
      80:      	vmulsd	xmm8, xmm5, xmm7
      84:      	vmovsd	xmm9, qword ptr [rcx + 2*rax - 0x8]
      8a:      	vaddsd	xmm6, xmm9, xmm9
      8f:      	vmulsd	xmm9, xmm9, xmm6
      93:      	vaddsd	xmm9, xmm9, xmm1
      97:      	vmulsd	xmm10, xmm9, xmm3
      9b:      	vmovddup	xmm9, xmm9              # xmm9 = xmm9[0,0]
      a0:      	vmulpd	xmm9, xmm9, xmm2
      a4:      	vbroadcastsd	ymm10, xmm10
      a9:      	vblendpd	ymm9, ymm9, ymm10, 0x4  # ymm9 = ymm9[0,1],ymm10[2],ymm9[3]
      af:      	vmovddup	xmm7, xmm7              # xmm7 = xmm7[0,0]
      b3:      	vmulpd	xmm7, xmm4, xmm7
      b7:      	vbroadcastsd	ymm8, xmm8
      bc:      	vblendpd	ymm7, ymm7, ymm8, 0x4   # ymm7 = ymm7[0,1],ymm8[2],ymm7[3]
      c2:      	vaddpd	ymm7, ymm9, ymm7
      c6:      	vpermpd	ymm8, ymm4, 0xc5        # ymm8 = ymm4[1,1,0,3]
      cc:      	vunpcklpd	xmm9, xmm8, xmm5 # xmm9 = xmm8[0],xmm5[0]
      d0:      	vblendpd	ymm8, ymm8, ymm9, 0x3   # ymm8 = ymm9[0,1],ymm8[2,3]
      d6:      	vshufpd	xmm9, xmm2, xmm3, 0x1   # xmm9 = xmm2[1],xmm3[0]
      db:      	vinsertf128	ymm9, ymm9, xmm2, 0x1
      e1:      	vpermpd	ymm4, ymm4, 0xd0        # ymm4 = ymm4[0,0,1,3]
      e7:      	vblendpd	ymm4, ymm4, ymm5, 0x1   # ymm4 = ymm5[0],ymm4[1,2,3]
      ed:      	vmulpd	ymm4, ymm9, ymm4
      f1:      	vunpcklpd	xmm2, xmm3, xmm2 # xmm2 = xmm3[0],xmm2[0]
      f5:      	vmovddup	xmm3, qword ptr [rcx + 2*rax + 0x8] # xmm3 = mem[0,0]
      fb:      	vinsertf128	ymm2, ymm2, xmm3, 0x1
     101:      	vmulpd	ymm2, ymm8, ymm2
     105:      	vsubpd	ymm2, ymm2, ymm4
     109:      	vextractf128	xmm3, ymm2, 0x1
     10f:      	vmulsd	xmm3, xmm6, xmm3
     113:      	vmovddup	xmm4, xmm6              # xmm4 = xmm6[0,0]
     117:      	vmulpd	ymm2, ymm4, ymm2
     11b:      	vbroadcastsd	ymm3, xmm3
     120:      	vblendpd	ymm2, ymm2, ymm3, 0x4   # ymm2 = ymm2[0,1],ymm3[2],ymm2[3]
     126:      	vaddpd	ymm2, ymm2, ymm7
     12a:      	vextractf128	xmm3, ymm2, 0x1
     130:      	vmovapd	xmmword ptr [rdx + rax - 0x10], xmm2
     136:      	vmovlpd	qword ptr [rdx + rax], xmm3
     13b:      	add	rax, 0x20
     13f:      	dec	r8
     142:      	jne	0x40 <dex_rotate_quatd_independent+0x40>
     148:      	vmovaps	xmm6, xmmword ptr [rsp]
     14d:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     153:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     159:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     15f:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     165:      	add	rsp, 0x58
     169:      	vzeroupper
     16c:      	ret
0000000000000000 <mag_rotate_quatd_independent>:
       0:      	sub	rsp, 0x68
       4:      	vmovapd	xmmword ptr [rsp + 0x50], xmm11
       a:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
      10:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      16:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      1c:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      22:      	vmovapd	xmmword ptr [rsp], xmm6
      27:      	test	r8, r8
      2a:      	je	0x11a <mag_rotate_quatd_independent+0x11a>
      30:      	cmp	r8, 0x4
      34:      	jb	0x57 <mag_rotate_quatd_independent+0x57>
      36:      	imul	rax, r8, 0x38
      3a:      	add	rax, rcx
      3d:      	cmp	rdx, rax
      40:      	jae	0x145 <mag_rotate_quatd_independent+0x145>
      46:      	lea	rax, [r8 + 2*r8]
      4a:      	lea	rax, [rdx + 8*rax]
      4e:      	cmp	rcx, rax
      51:      	jae	0x145 <mag_rotate_quatd_independent+0x145>
      57:      	xor	eax, eax
      59:      	imul	r9, rax, 0x38
      5d:      	add	rcx, r9
      60:      	lea	r9, [rax + 2*rax]
      64:      	lea	rdx, [rdx + 8*r9]
      68:      	add	rdx, 0x10
      6c:      	sub	r8, rax
      6f:      	nop
      70:      	vmovsd	xmm0, qword ptr [rcx + 0x30]
      75:      	vmovsd	xmm1, qword ptr [rcx]
      79:      	vmovupd	xmm2, xmmword ptr [rcx + 0x8]
      7e:      	vmovupd	xmm3, xmmword ptr [rcx + 0x20]
      83:      	vmovddup	xmm4, qword ptr [rcx + 0x20] # xmm4 = mem[0,0]
      88:      	vblendpd	xmm4, xmm4, xmm0, 0x1   # xmm4 = xmm0[0],xmm4[1]
      8e:      	vmulpd	xmm4, xmm2, xmm4
      92:      	vshufpd	xmm5, xmm3, xmm0, 0x1   # xmm5 = xmm3[1],xmm0[0]
      97:      	vmovddup	xmm6, qword ptr [rcx + 0x10] # xmm6 = mem[0,0]
      9c:      	vunpcklpd	xmm6, xmm6, xmm1 # xmm6 = xmm6[0],xmm1[0]
      a0:      	vmulpd	xmm5, xmm5, xmm6
      a4:      	vsubpd	xmm4, xmm4, xmm5
      a8:      	vmulsd	xmm5, xmm1, qword ptr [rcx + 0x28]
      ad:      	vmulsd	xmm7, xmm2, xmm3
      b1:      	vsubsd	xmm5, xmm5, xmm7
      b5:      	vaddpd	xmm4, xmm4, xmm4
      b9:      	vaddsd	xmm5, xmm5, xmm5
      bd:      	vmovddup	xmm7, qword ptr [rcx + 0x18] # xmm7 = mem[0,0]
      c2:      	vmulpd	xmm8, xmm7, xmm4
      c6:      	vmulsd	xmm7, xmm7, xmm5
      ca:      	vaddpd	xmm3, xmm8, xmm3
      ce:      	vaddsd	xmm0, xmm0, xmm7
      d2:      	vunpcklpd	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0]
      d6:      	vmulpd	xmm7, xmm2, xmm7
      da:      	vshufpd	xmm5, xmm4, xmm5, 0x1   # xmm5 = xmm4[1],xmm5[0]
      df:      	vmulpd	xmm5, xmm6, xmm5
      e3:      	vsubpd	xmm5, xmm7, xmm5
      e7:      	vaddpd	xmm3, xmm3, xmm5
      eb:      	vshufpd	xmm5, xmm4, xmm4, 0x1   # xmm5 = xmm4[1,0]
      f0:      	vmulsd	xmm1, xmm1, xmm5
      f4:      	vmulsd	xmm2, xmm2, xmm4
      f8:      	vsubsd	xmm1, xmm1, xmm2
      fc:      	vaddsd	xmm0, xmm0, xmm1
     100:      	vmovupd	xmmword ptr [rdx - 0x10], xmm3
     105:      	vmovsd	qword ptr [rdx], xmm0
     109:      	add	rcx, 0x38
     10d:      	add	rdx, 0x18
     111:      	dec	r8
     114:      	jne	0x70 <mag_rotate_quatd_independent+0x70>
     11a:      	vmovaps	xmm6, xmmword ptr [rsp]
     11f:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     125:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     12b:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     131:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     137:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     13d:      	add	rsp, 0x68
     141:      	vzeroupper
     144:      	ret
     145:      	mov	rax, r8
     148:      	and	rax, -0x4
     14c:      	lea	r9, [rcx + 0xd8]
     153:      	mov	r10, rax
     156:      	mov	r11, rdx
     159:      	nop	dword ptr [rax]
     160:      	vmovsd	xmm0, qword ptr [r9 - 0x60]
     166:      	vmovhpd	xmm0, xmm0, qword ptr [r9 - 0x28] # xmm0 = xmm0[0],mem[0]
     16c:      	vmovsd	xmm5, qword ptr [r9 - 0xd8]
     175:      	vmovsd	xmm1, qword ptr [r9 - 0xd0]
     17e:      	vmovsd	xmm4, qword ptr [r9 - 0xc8]
     187:      	vmovhpd	xmm2, xmm1, qword ptr [r9 - 0x98] # xmm2 = xmm1[0],mem[0]
     190:      	vmovsd	xmm1, qword ptr [r9 - 0xc0]
     199:      	vmovsd	xmm3, qword ptr [r9 - 0x38]
     19f:      	vmovhpd	xmm3, xmm3, qword ptr [r9] # xmm3 = xmm3[0],mem[0]
     1a4:      	vinsertf128	ymm0, ymm2, xmm0, 0x1
     1aa:      	vmovsd	xmm2, qword ptr [r9 - 0xa8]
     1b3:      	vmovhpd	xmm2, xmm2, qword ptr [r9 - 0x70] # xmm2 = xmm2[0],mem[0]
     1b9:      	vinsertf128	ymm2, ymm2, xmm3, 0x1
     1bf:      	vmovsd	xmm3, qword ptr [r9 - 0x40]
     1c5:      	vmovhpd	xmm3, xmm3, qword ptr [r9 - 0x8] # xmm3 = xmm3[0],mem[0]
     1cb:      	vmulpd	ymm6, ymm0, ymm2
     1cf:      	vmovsd	xmm7, qword ptr [r9 - 0xb0]
     1d8:      	vmovhpd	xmm7, xmm7, qword ptr [r9 - 0x78] # xmm7 = xmm7[0],mem[0]
     1de:      	vinsertf128	ymm3, ymm7, xmm3, 0x1
     1e4:      	vmovsd	xmm7, qword ptr [r9 - 0x58]
     1ea:      	vmovhpd	xmm7, xmm7, qword ptr [r9 - 0x20] # xmm7 = xmm7[0],mem[0]
     1f0:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x90] # xmm4 = xmm4[0],mem[0]
     1f9:      	vinsertf128	ymm4, ymm4, xmm7, 0x1
     1ff:      	vmulpd	ymm7, ymm3, ymm4
     203:      	vsubpd	ymm6, ymm6, ymm7
     207:      	vmovsd	xmm7, qword ptr [r9 - 0x48]
     20d:      	vmovhpd	xmm7, xmm7, qword ptr [r9 - 0x10] # xmm7 = xmm7[0],mem[0]
     213:      	vmovsd	xmm8, qword ptr [r9 - 0xb8]
     21c:      	vmovhpd	xmm8, xmm8, qword ptr [r9 - 0x80] # xmm8 = xmm8[0],mem[0]
     222:      	vinsertf128	ymm7, ymm8, xmm7, 0x1
     228:      	vmulpd	ymm8, ymm4, ymm7
     22c:      	vmovsd	xmm9, qword ptr [r9 - 0x68]
     232:      	vmovhpd	xmm9, xmm9, qword ptr [r9 - 0x30] # xmm9 = xmm9[0],mem[0]
     238:      	vmovhpd	xmm5, xmm5, qword ptr [r9 - 0xa0] # xmm5 = xmm5[0],mem[0]
     241:      	vinsertf128	ymm5, ymm5, xmm9, 0x1
     247:      	vmulpd	ymm9, ymm2, ymm5
     24b:      	vsubpd	ymm8, ymm8, ymm9
     250:      	vmulpd	ymm9, ymm3, ymm5
     254:      	vmulpd	ymm10, ymm0, ymm7
     258:      	vsubpd	ymm9, ymm9, ymm10
     25d:      	vaddpd	ymm6, ymm6, ymm6
     261:      	vaddpd	ymm8, ymm8, ymm8
     266:      	vaddpd	ymm9, ymm9, ymm9
     26b:      	vmovsd	xmm10, qword ptr [r9 - 0x50]
     271:      	vmovhpd	xmm10, xmm10, qword ptr [r9 - 0x18] # xmm10 = xmm10[0],mem[0]
     277:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0x88] # xmm1 = xmm1[0],mem[0]
     280:      	vinsertf128	ymm1, ymm1, xmm10, 0x1
     286:      	vmulpd	ymm10, ymm9, ymm1
     28a:      	vaddpd	ymm2, ymm10, ymm2
     28e:      	vmulpd	ymm10, ymm8, ymm5
     292:      	vmulpd	ymm11, ymm0, ymm6
     296:      	vsubpd	ymm10, ymm10, ymm11
     29b:      	vaddpd	ymm2, ymm10, ymm2
     29f:      	vmulpd	ymm10, ymm8, ymm1
     2a3:      	vmulpd	ymm1, ymm1, ymm6
     2a7:      	vaddpd	ymm1, ymm7, ymm1
     2ab:      	vaddpd	ymm3, ymm10, ymm3
     2af:      	vmulpd	ymm0, ymm9, ymm0
     2b3:      	vmulpd	ymm6, ymm4, ymm6
     2b7:      	vmulpd	ymm4, ymm8, ymm4
     2bb:      	vsubpd	ymm0, ymm0, ymm4
     2bf:      	vaddpd	ymm0, ymm1, ymm0
     2c3:      	vmulpd	ymm1, ymm9, ymm5
     2c7:      	vsubpd	ymm1, ymm6, ymm1
     2cb:      	vaddpd	ymm1, ymm3, ymm1
     2cf:      	vinsertf128	ymm3, ymm0, xmm2, 0x1
     2d5:      	vmovddup	xmm4, xmm1              # xmm4 = xmm1[0,0]
     2d9:      	vperm2f128	ymm4, ymm4, ymm0, 0x20 # ymm4 = ymm4[0,1],ymm0[0,1]
     2df:      	vblendpd	ymm3, ymm3, ymm4, 0xa   # ymm3 = ymm3[0],ymm4[1],ymm3[2],ymm4[3]
     2e5:      	vperm2f128	ymm4, ymm0, ymm2, 0x31 # ymm4 = ymm0[2,3],ymm2[2,3]
     2eb:      	vshufpd	ymm5, ymm1, ymm1, 0x5   # ymm5 = ymm1[1,0,3,2]
     2f0:      	vperm2f128	ymm5, ymm2, ymm5, 0x31 # ymm5 = ymm2[2,3],ymm5[2,3]
     2f6:      	vblendpd	ymm4, ymm5, ymm4, 0xa   # ymm4 = ymm5[0],ymm4[1],ymm5[2],ymm4[3]
     2fc:      	vshufpd	ymm1, ymm1, ymm1, 0x1   # ymm1 = ymm1[1,0,2,2]
     301:      	vblendpd	ymm0, ymm1, ymm0, 0x4   # ymm0 = ymm1[0,1],ymm0[2],ymm1[3]
     307:      	vblendpd	ymm0, ymm0, ymm2, 0x2   # ymm0 = ymm0[0],ymm2[1],ymm0[2,3]
     30d:      	vmovupd	ymmword ptr [r11 + 0x40], ymm4
     313:      	vmovupd	ymmword ptr [r11 + 0x20], ymm0
     319:      	vmovupd	ymmword ptr [r11], ymm3
     31e:      	add	r9, 0xe0
     325:      	add	r11, 0x60
     329:      	add	r10, -0x4
     32d:      	jne	0x160 <mag_rotate_quatd_independent+0x160>
     333:      	cmp	r8, rax
     336:      	je	0x11a <mag_rotate_quatd_independent+0x11a>
     33c:      	jmp	0x59 <mag_rotate_quatd_independent+0x59>
0000000000000000 <dex_rotate_quatd_dependent>:
       0:      	sub	rsp, 0x68
       4:      	vmovapd	xmmword ptr [rsp + 0x50], xmm11
       a:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
      10:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      16:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      1c:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      22:      	vmovapd	xmmword ptr [rsp], xmm6
      27:      	test	r8, r8
      2a:      	je	0x160 <dex_rotate_quatd_dependent+0x160>
      30:      	add	rcx, 0x18
      34:      	vmovapd	xmm2, xmmword ptr [rip] # 0x3c <dex_rotate_quatd_dependent+0x3c>
		0000000000000038:  IMAGE_REL_AMD64_REL32	__xmm@3fe8000000000000bfe0000000000000
      3c:      	vmovsd	xmm3, qword ptr [rip]   # 0x44 <dex_rotate_quatd_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      44:      	vxorpd	xmm0, xmm0, xmm0
      48:      	vmovsd	xmm1, qword ptr [rip]   # 0x50 <dex_rotate_quatd_dependent+0x50>
		000000000000004c:  IMAGE_REL_AMD64_REL32	__real@bff0000000000000
      50:      	vmovapd	xmm4, xmmword ptr [rcx - 0x18]
      55:      	vbroadcastsd	ymm3, xmm3
      5a:      	vmovapd	xmm6, xmm3
      5e:      	vpermpd	ymm7, ymm2, 0xd0        # ymm7 = ymm2[0,0,1,3]
      64:      	vbroadcastsd	ymm5, qword ptr [rcx - 0x8]
      6a:      	vblendpd	ymm6, ymm6, ymm7, 0x6   # ymm6 = ymm6[0],ymm7[1,2],ymm6[3]
      70:      	vblendpd	ymm7, ymm4, ymm5, 0x4   # ymm7 = ymm4[0,1],ymm5[2],ymm4[3]
      76:      	vblendpd	ymm7, ymm7, ymm0, 0x8   # ymm7 = ymm7[0,1,2],ymm0[3]
      7c:      	vmulpd	ymm6, ymm6, ymm7
      80:      	vextractf128	xmm7, ymm6, 0x1
      86:      	vaddpd	xmm6, xmm6, xmm7
      8a:      	vshufpd	xmm7, xmm6, xmm6, 0x1   # xmm7 = xmm6[1,0]
      8f:      	vaddsd	xmm6, xmm6, xmm7
      93:      	vaddsd	xmm7, xmm6, xmm6
      97:      	vmulsd	xmm8, xmm5, xmm7
      9b:      	vmovsd	xmm9, qword ptr [rcx]
      9f:      	vaddsd	xmm6, xmm9, xmm9
      a4:      	vmulsd	xmm9, xmm9, xmm6
      a8:      	vaddsd	xmm9, xmm9, xmm1
      ac:      	vunpcklpd	xmm10, xmm3, xmm2 # xmm10 = xmm3[0],xmm2[0]
      b0:      	vshufpd	xmm11, xmm2, xmm2, 0x1  # xmm11 = xmm2[1,0]
      b5:      	vmulsd	xmm11, xmm11, xmm9
      ba:      	vmovddup	xmm9, xmm9              # xmm9 = xmm9[0,0]
      bf:      	vmulpd	xmm9, xmm10, xmm9
      c4:      	vbroadcastsd	ymm10, xmm11
      c9:      	vblendpd	ymm9, ymm9, ymm10, 0x4  # ymm9 = ymm9[0,1],ymm10[2],ymm9[3]
      cf:      	vmovddup	xmm7, xmm7              # xmm7 = xmm7[0,0]
      d3:      	vmulpd	xmm7, xmm4, xmm7
      d7:      	vbroadcastsd	ymm8, xmm8
      dc:      	vblendpd	ymm7, ymm7, ymm8, 0x4   # ymm7 = ymm7[0,1],ymm8[2],ymm7[3]
      e2:      	vaddpd	ymm7, ymm9, ymm7
      e6:      	vpermpd	ymm8, ymm4, 0xc5        # ymm8 = ymm4[1,1,0,3]
      ec:      	vunpcklpd	xmm9, xmm8, xmm5 # xmm9 = xmm8[0],xmm5[0]
      f0:      	vblendpd	ymm8, ymm8, ymm9, 0x3   # ymm8 = ymm9[0,1],ymm8[2,3]
      f6:      	vblendpd	ymm9, ymm2, ymm3, 0x4   # ymm9 = ymm2[0,1],ymm3[2],ymm2[3]
      fc:      	vpermpd	ymm4, ymm4, 0xd0        # ymm4 = ymm4[0,0,1,3]
     102:      	vblendpd	ymm4, ymm4, ymm5, 0x1   # ymm4 = ymm5[0],ymm4[1,2,3]
     108:      	vmulpd	ymm4, ymm9, ymm4
     10c:      	vpermpd	ymm2, ymm2, 0xc5        # ymm2 = ymm2[1,1,0,3]
     112:      	vunpcklpd	xmm3, xmm2, xmm3 # xmm3 = xmm2[0],xmm3[0]
     116:      	vblendpd	ymm2, ymm2, ymm3, 0x3   # ymm2 = ymm3[0,1],ymm2[2,3]
     11c:      	vmulpd	ymm2, ymm8, ymm2
     120:      	vsubpd	ymm2, ymm2, ymm4
     124:      	vextractf128	xmm3, ymm2, 0x1
     12a:      	vmulsd	xmm3, xmm6, xmm3
     12e:      	vmovddup	xmm4, xmm6              # xmm4 = xmm6[0,0]
     132:      	vmulpd	ymm2, ymm4, ymm2
     136:      	vbroadcastsd	ymm3, xmm3
     13b:      	vblendpd	ymm2, ymm2, ymm3, 0x4   # ymm2 = ymm2[0,1],ymm3[2],ymm2[3]
     141:      	vaddpd	ymm3, ymm2, ymm7
     145:      	vpermpd	ymm2, ymm3, 0xe9        # ymm2 = ymm3[1,2,2,3]
     14b:      	add	rcx, 0x20
     14f:      	dec	r8
     152:      	jne	0x50 <dex_rotate_quatd_dependent+0x50>
     158:      	vextractf128	xmm0, ymm3, 0x1
     15e:      	jmp	0x170 <dex_rotate_quatd_dependent+0x170>
     160:      	vmovapd	xmm3, xmmword ptr [rip] # 0x168 <dex_rotate_quatd_dependent+0x168>
		0000000000000164:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
     168:      	vmovsd	xmm0, qword ptr [rip]   # 0x170 <dex_rotate_quatd_dependent+0x170>
		000000000000016c:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
     170:      	vmovapd	xmmword ptr [rdx], xmm3
     174:      	vmovsd	qword ptr [rdx + 0x10], xmm0
     179:      	vmovaps	xmm6, xmmword ptr [rsp]
     17e:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     184:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     18a:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     190:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     196:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     19c:      	add	rsp, 0x68
     1a0:      	vzeroupper
     1a3:      	ret
0000000000000000 <mag_rotate_quatd_dependent>:
       0:      	sub	rsp, 0x38
       4:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
       a:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      10:      	vmovapd	xmmword ptr [rsp], xmm6
      15:      	vmovapd	xmm0, xmmword ptr [rip] # 0x1d <mag_rotate_quatd_dependent+0x1d>
		0000000000000019:  IMAGE_REL_AMD64_REL32	__xmm@bfe00000000000003fd0000000000000
      1d:      	vmovsd	xmm1, qword ptr [rip]   # 0x25 <mag_rotate_quatd_dependent+0x25>
		0000000000000021:  IMAGE_REL_AMD64_REL32	__real@3fe8000000000000
      25:      	test	r8, r8
      28:      	je	0xc0 <mag_rotate_quatd_dependent+0xc0>
      2e:      	nop
      30:      	vmovsd	xmm2, qword ptr [rcx]
      34:      	vshufpd	xmm3, xmm0, xmm0, 0x1   # xmm3 = xmm0[1,0]
      39:      	vmulsd	xmm3, xmm3, xmm2
      3d:      	vmovupd	xmm4, xmmword ptr [rcx + 0x8]
      42:      	vunpcklpd	xmm5, xmm1, xmm0 # xmm5 = xmm1[0],xmm0[0]
      46:      	vmulpd	xmm5, xmm5, xmm4
      4a:      	vshufpd	xmm6, xmm0, xmm1, 0x1   # xmm6 = xmm0[1],xmm1[0]
      4f:      	vmovddup	xmm7, qword ptr [rcx + 0x10] # xmm7 = mem[0,0]
      54:      	vunpcklpd	xmm7, xmm7, xmm2 # xmm7 = xmm7[0],xmm2[0]
      58:      	vmulpd	xmm6, xmm6, xmm7
      5c:      	vsubpd	xmm5, xmm5, xmm6
      60:      	vmulsd	xmm6, xmm0, xmm4
      64:      	vsubsd	xmm3, xmm3, xmm6
      68:      	vaddpd	xmm5, xmm5, xmm5
      6c:      	vaddsd	xmm3, xmm3, xmm3
      70:      	vmovddup	xmm6, qword ptr [rcx + 0x18] # xmm6 = mem[0,0]
      75:      	vmulpd	xmm8, xmm6, xmm5
      79:      	vmulsd	xmm6, xmm6, xmm3
      7d:      	vaddpd	xmm0, xmm8, xmm0
      81:      	vaddsd	xmm1, xmm1, xmm6
      85:      	vunpcklpd	xmm6, xmm3, xmm5 # xmm6 = xmm3[0],xmm5[0]
      89:      	vmulpd	xmm6, xmm4, xmm6
      8d:      	vshufpd	xmm3, xmm5, xmm3, 0x1   # xmm3 = xmm5[1],xmm3[0]
      92:      	vmulpd	xmm3, xmm7, xmm3
      96:      	vsubpd	xmm3, xmm6, xmm3
      9a:      	vaddpd	xmm0, xmm0, xmm3
      9e:      	vshufpd	xmm3, xmm5, xmm5, 0x1   # xmm3 = xmm5[1,0]
      a3:      	vmulsd	xmm2, xmm2, xmm3
      a7:      	vmulsd	xmm3, xmm4, xmm5
      ab:      	vsubsd	xmm2, xmm2, xmm3
      af:      	vaddsd	xmm1, xmm1, xmm2
      b3:      	add	rcx, 0x20
      b7:      	dec	r8
      ba:      	jne	0x30 <mag_rotate_quatd_dependent+0x30>
      c0:      	vmovupd	xmmword ptr [rdx], xmm0
      c4:      	vmovsd	qword ptr [rdx + 0x10], xmm1
      c9:      	vmovaps	xmm6, xmmword ptr [rsp]
      ce:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      d4:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      da:      	add	rsp, 0x38
      de:      	ret
