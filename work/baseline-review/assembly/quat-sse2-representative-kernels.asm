0000000000000000 <dex_ctor_copy_Quatf_independent>:
       0:      	test	r8, r8
       3:      	je	0x93 <dex_ctor_copy_Quatf_independent+0x93>
       9:      	mov	eax, r8d
       c:      	and	eax, 0x3
       f:      	cmp	r8, 0x4
      13:      	jae	0x1a <dex_ctor_copy_Quatf_independent+0x1a>
      15:      	xor	r9d, r9d
      18:      	jmp	0x6b <dex_ctor_copy_Quatf_independent+0x6b>
      1a:      	and	r8, -0x4
      1e:      	mov	r10d, 0x30
      24:      	xor	r9d, r9d
      27:      	nop	word ptr [rax + rax]
      30:      	movaps	xmm0, xmmword ptr [rcx + r10 - 0x30]
      36:      	movaps	xmmword ptr [rdx + r10 - 0x30], xmm0
      3c:      	movaps	xmm0, xmmword ptr [rcx + r10 - 0x20]
      42:      	movaps	xmmword ptr [rdx + r10 - 0x20], xmm0
      48:      	movaps	xmm0, xmmword ptr [rcx + r10 - 0x10]
      4e:      	movaps	xmmword ptr [rdx + r10 - 0x10], xmm0
      54:      	movaps	xmm0, xmmword ptr [rcx + r10]
      59:      	movaps	xmmword ptr [rdx + r10], xmm0
      5e:      	add	r9, 0x4
      62:      	add	r10, 0x40
      66:      	cmp	r8, r9
      69:      	jne	0x30 <dex_ctor_copy_Quatf_independent+0x30>
      6b:      	test	rax, rax
      6e:      	je	0x93 <dex_ctor_copy_Quatf_independent+0x93>
      70:      	shl	r9, 0x4
      74:      	add	rdx, r9
      77:      	add	rcx, r9
      7a:      	shl	eax, 0x4
      7d:      	xor	r8d, r8d
      80:      	movaps	xmm0, xmmword ptr [rcx + r8]
      85:      	movaps	xmmword ptr [rdx + r8], xmm0
      8a:      	add	r8, 0x10
      8e:      	cmp	rax, r8
      91:      	jne	0x80 <dex_ctor_copy_Quatf_independent+0x80>
      93:      	ret

0000000000000000 <mag_ctor_copy_Quatf_independent>:
       0:      	test	r8, r8
       3:      	je	0x93 <mag_ctor_copy_Quatf_independent+0x93>
       9:      	mov	eax, r8d
       c:      	and	eax, 0x3
       f:      	cmp	r8, 0x4
      13:      	jae	0x1a <mag_ctor_copy_Quatf_independent+0x1a>
      15:      	xor	r9d, r9d
      18:      	jmp	0x6b <mag_ctor_copy_Quatf_independent+0x6b>
      1a:      	and	r8, -0x4
      1e:      	mov	r10d, 0x30
      24:      	xor	r9d, r9d
      27:      	nop	word ptr [rax + rax]
      30:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x30]
      36:      	movups	xmmword ptr [rdx + r10 - 0x30], xmm0
      3c:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x20]
      42:      	movups	xmmword ptr [rdx + r10 - 0x20], xmm0
      48:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x10]
      4e:      	movups	xmmword ptr [rdx + r10 - 0x10], xmm0
      54:      	movups	xmm0, xmmword ptr [rcx + r10]
      59:      	movups	xmmword ptr [rdx + r10], xmm0
      5e:      	add	r9, 0x4
      62:      	add	r10, 0x40
      66:      	cmp	r8, r9
      69:      	jne	0x30 <mag_ctor_copy_Quatf_independent+0x30>
      6b:      	test	rax, rax
      6e:      	je	0x93 <mag_ctor_copy_Quatf_independent+0x93>
      70:      	shl	r9, 0x4
      74:      	add	rdx, r9
      77:      	add	rcx, r9
      7a:      	shl	eax, 0x4
      7d:      	xor	r8d, r8d
      80:      	movups	xmm0, xmmword ptr [rcx + r8]
      85:      	movups	xmmword ptr [rdx + r8], xmm0
      8a:      	add	r8, 0x10
      8e:      	cmp	rax, r8
      91:      	jne	0x80 <mag_ctor_copy_Quatf_independent+0x80>
      93:      	ret

0000000000000000 <dex_ctor_copy_Quatd4_independent>:
       0:      	sub	rsp, 0x88
       7:      	test	r8, r8
       a:      	je	0xd2 <dex_ctor_copy_Quatd4_independent+0xd2>
      10:      	lea	rax, [rsp + 0x20]
      15:      	add	rcx, 0x60
      19:      	xor	r9d, r9d
      1c:      	nop	dword ptr [rax]
      20:      	movaps	xmm0, xmmword ptr [rcx + r9 - 0x60]
      26:      	movaps	xmm1, xmmword ptr [rcx + r9 - 0x50]
      2c:      	movaps	xmmword ptr [rsp + 0x10], xmm1
      31:      	movaps	xmmword ptr [rsp], xmm0
      35:      	movaps	xmm0, xmmword ptr [rcx + r9 - 0x40]
      3b:      	movaps	xmm1, xmmword ptr [rcx + r9 - 0x30]
      41:      	movaps	xmmword ptr [rax + 0x10], xmm1
      45:      	movaps	xmmword ptr [rax], xmm0
      48:      	movaps	xmm0, xmmword ptr [rcx + r9 - 0x20]
      4e:      	movaps	xmm1, xmmword ptr [rcx + r9 - 0x10]
      54:      	movaps	xmmword ptr [rax + 0x30], xmm1
      58:      	movaps	xmmword ptr [rax + 0x20], xmm0
      5c:      	movaps	xmm0, xmmword ptr [rcx + r9]
      61:      	movaps	xmm1, xmmword ptr [rcx + r9 + 0x10]
      67:      	movaps	xmmword ptr [rax + 0x50], xmm1
      6b:      	movaps	xmmword ptr [rax + 0x40], xmm0
      6f:      	movaps	xmm0, xmmword ptr [rsp + 0x70]
      74:      	movaps	xmmword ptr [rdx + r9 + 0x70], xmm0
      7a:      	movaps	xmm0, xmmword ptr [rsp + 0x60]
      7f:      	movaps	xmmword ptr [rdx + r9 + 0x60], xmm0
      85:      	movaps	xmm0, xmmword ptr [rsp + 0x50]
      8a:      	movaps	xmmword ptr [rdx + r9 + 0x50], xmm0
      90:      	movaps	xmm0, xmmword ptr [rsp + 0x40]
      95:      	movaps	xmmword ptr [rdx + r9 + 0x40], xmm0
      9b:      	movaps	xmm0, xmmword ptr [rsp]
      9f:      	movaps	xmm1, xmmword ptr [rsp + 0x10]
      a4:      	movaps	xmm2, xmmword ptr [rsp + 0x20]
      a9:      	movaps	xmm3, xmmword ptr [rsp + 0x30]
      ae:      	movaps	xmmword ptr [rdx + r9 + 0x30], xmm3
      b4:      	movaps	xmmword ptr [rdx + r9 + 0x20], xmm2
      ba:      	movaps	xmmword ptr [rdx + r9 + 0x10], xmm1
      c0:      	movaps	xmmword ptr [rdx + r9], xmm0
      c5:      	sub	r9, -0x80
      c9:      	dec	r8
      cc:      	jne	0x20 <dex_ctor_copy_Quatd4_independent+0x20>
      d2:      	add	rsp, 0x88
      d9:      	ret

0000000000000000 <mag_ctor_copy_Quatd4_independent>:
       0:      	test	r8, r8
       3:      	je	0x17e <mag_ctor_copy_Quatd4_independent+0x17e>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <mag_ctor_copy_Quatd4_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x126 <mag_ctor_copy_Quatd4_independent+0x126>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0xe0
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	movups	xmm0, xmmword ptr [rcx + r10 - 0xe0]
      39:      	movups	xmm1, xmmword ptr [rcx + r10 - 0xd0]
      42:      	movups	xmmword ptr [rdx + r10 - 0xd0], xmm1
      4b:      	movups	xmmword ptr [rdx + r10 - 0xe0], xmm0
      54:      	movups	xmm0, xmmword ptr [rcx + r10 - 0xc0]
      5d:      	movups	xmm1, xmmword ptr [rcx + r10 - 0xb0]
      66:      	movups	xmmword ptr [rdx + r10 - 0xb0], xmm1
      6f:      	movups	xmmword ptr [rdx + r10 - 0xc0], xmm0
      78:      	movups	xmm0, xmmword ptr [rcx + r10 - 0xa0]
      81:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x90]
      8a:      	movups	xmmword ptr [rdx + r10 - 0x90], xmm1
      93:      	movups	xmmword ptr [rdx + r10 - 0xa0], xmm0
      9c:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x80]
      a2:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x70]
      a8:      	movups	xmmword ptr [rdx + r10 - 0x70], xmm1
      ae:      	movups	xmmword ptr [rdx + r10 - 0x80], xmm0
      b4:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x60]
      ba:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x50]
      c0:      	movups	xmmword ptr [rdx + r10 - 0x50], xmm1
      c6:      	movups	xmmword ptr [rdx + r10 - 0x60], xmm0
      cc:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x40]
      d2:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x30]
      d8:      	movups	xmmword ptr [rdx + r10 - 0x30], xmm1
      de:      	movups	xmmword ptr [rdx + r10 - 0x40], xmm0
      e4:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x20]
      ea:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x10]
      f0:      	movups	xmmword ptr [rdx + r10 - 0x10], xmm1
      f6:      	movups	xmmword ptr [rdx + r10 - 0x20], xmm0
      fc:      	movups	xmm0, xmmword ptr [rcx + r10]
     101:      	movups	xmm1, xmmword ptr [rcx + r10 + 0x10]
     107:      	movups	xmmword ptr [rdx + r10 + 0x10], xmm1
     10d:      	movups	xmmword ptr [rdx + r10], xmm0
     112:      	add	rax, 0x2
     116:      	add	r10, 0x100
     11d:      	cmp	r9, rax
     120:      	jne	0x30 <mag_ctor_copy_Quatd4_independent+0x30>
     126:      	test	r8b, 0x1
     12a:      	je	0x17e <mag_ctor_copy_Quatd4_independent+0x17e>
     12c:      	shl	rax, 0x7
     130:      	movups	xmm0, xmmword ptr [rcx + rax]
     134:      	movups	xmm1, xmmword ptr [rcx + rax + 0x10]
     139:      	movups	xmmword ptr [rdx + rax + 0x10], xmm1
     13e:      	movups	xmmword ptr [rdx + rax], xmm0
     142:      	movups	xmm0, xmmword ptr [rcx + rax + 0x20]
     147:      	movups	xmm1, xmmword ptr [rcx + rax + 0x30]
     14c:      	movups	xmmword ptr [rdx + rax + 0x30], xmm1
     151:      	movups	xmmword ptr [rdx + rax + 0x20], xmm0
     156:      	movups	xmm0, xmmword ptr [rcx + rax + 0x40]
     15b:      	movups	xmm1, xmmword ptr [rcx + rax + 0x50]
     160:      	movups	xmmword ptr [rdx + rax + 0x50], xmm1
     165:      	movups	xmmword ptr [rdx + rax + 0x40], xmm0
     16a:      	movups	xmm0, xmmword ptr [rcx + rax + 0x60]
     16f:      	movups	xmm1, xmmword ptr [rcx + rax + 0x70]
     174:      	movups	xmmword ptr [rdx + rax + 0x70], xmm1
     179:      	movups	xmmword ptr [rdx + rax + 0x60], xmm0
     17e:      	ret

0000000000000000 <dex_normalized_Quatf_independent>:
       0:      	test	r8, r8
       3:      	je	0x62 <dex_normalized_Quatf_independent+0x62>
       5:      	xor	eax, eax
       7:      	movss	xmm0, dword ptr [rip]   # 0xf <dex_normalized_Quatf_independent+0xf>
		000000000000000b:  IMAGE_REL_AMD64_REL32	__real@34000000
       f:      	movss	xmm1, dword ptr [rip]   # 0x17 <dex_normalized_Quatf_independent+0x17>
		0000000000000013:  IMAGE_REL_AMD64_REL32	__real@3f800000
      17:      	nop	word ptr [rax + rax]
      20:      	movaps	xmm2, xmmword ptr [rcx + rax]
      24:      	movaps	xmm3, xmm2
      27:      	mulps	xmm3, xmm2
      2a:      	movaps	xmm4, xmm3
      2d:      	unpckhpd	xmm4, xmm3              # xmm4 = xmm4[1],xmm3[1]
      31:      	addps	xmm4, xmm3
      34:      	movaps	xmm3, xmm4
      37:      	shufps	xmm3, xmm4, 0x55        # xmm3 = xmm3[1,1],xmm4[1,1]
      3b:      	addss	xmm3, xmm4
      3f:      	sqrtss	xmm3, xmm3
      43:      	addss	xmm3, xmm0
      47:      	movaps	xmm4, xmm1
      4a:      	divss	xmm4, xmm3
      4e:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
      52:      	mulps	xmm4, xmm2
      55:      	movaps	xmmword ptr [rdx + rax], xmm4
      59:      	add	rax, 0x10
      5d:      	dec	r8
      60:      	jne	0x20 <dex_normalized_Quatf_independent+0x20>
      62:      	ret

0000000000000000 <mag_normalized_Quatf_independent>:
       0:      	sub	rsp, 0x28
       4:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       9:      	movaps	xmmword ptr [rsp], xmm6
       d:      	test	r8, r8
      10:      	je	0x92 <mag_normalized_Quatf_independent+0x92>
      16:      	cmp	r8, 0x4
      1a:      	jb	0x3c <mag_normalized_Quatf_independent+0x3c>
      1c:      	mov	rax, r8
      1f:      	shl	rax, 0x4
      23:      	lea	r9, [rdx + rax]
      27:      	add	rax, rcx
      2a:      	cmp	rdx, rax
      2d:      	setb	al
      30:      	cmp	rcx, r9
      33:      	setb	r9b
      37:      	test	al, r9b
      3a:      	je	0xa0 <mag_normalized_Quatf_independent+0xa0>
      3c:      	xor	eax, eax
      3e:      	sub	r8, rax
      41:      	shl	rax, 0x4
      45:      	nop	word ptr cs:[rax + rax]
      50:      	movups	xmm0, xmmword ptr [rcx + rax]
      54:      	movaps	xmm1, xmm0
      57:      	mulps	xmm1, xmm0
      5a:      	movaps	xmm2, xmm1
      5d:      	movaps	xmm3, xmm1
      60:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      64:      	addss	xmm3, xmm1
      68:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      6c:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      6f:      	addss	xmm3, xmm2
      73:      	addss	xmm3, xmm1
      77:      	xorps	xmm1, xmm1
      7a:      	sqrtss	xmm1, xmm3
      7e:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      82:      	divps	xmm0, xmm1
      85:      	movups	xmmword ptr [rdx + rax], xmm0
      89:      	add	rax, 0x10
      8d:      	dec	r8
      90:      	jne	0x50 <mag_normalized_Quatf_independent+0x50>
      92:      	movaps	xmm6, xmmword ptr [rsp]
      96:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      9b:      	add	rsp, 0x28
      9f:      	ret
      a0:      	mov	rax, r8
      a3:      	and	rax, -0x4
      a7:      	xor	r9d, r9d
      aa:      	mov	r10, rax
      ad:      	nop	dword ptr [rax]
      b0:      	movss	xmm0, dword ptr [rcx + r9 + 0x30]
      b7:      	movss	xmm1, dword ptr [rcx + r9 + 0x20]
      be:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
      c1:      	movss	xmm2, dword ptr [rcx + r9 + 0x10]
      c8:      	movss	xmm0, dword ptr [rcx + r9]
      ce:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
      d1:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
      d4:      	movss	xmm1, dword ptr [rcx + r9 + 0x4]
      db:      	movss	xmm2, dword ptr [rcx + r9 + 0x8]
      e2:      	movss	xmm3, dword ptr [rcx + r9 + 0xc]
      e9:      	movss	xmm4, dword ptr [rcx + r9 + 0x34]
      f0:      	movss	xmm5, dword ptr [rcx + r9 + 0x24]
      f7:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
      fa:      	movss	xmm4, dword ptr [rcx + r9 + 0x14]
     101:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     104:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     107:      	movss	xmm4, dword ptr [rcx + r9 + 0x38]
     10e:      	movss	xmm5, dword ptr [rcx + r9 + 0x28]
     115:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     118:      	movss	xmm4, dword ptr [rcx + r9 + 0x18]
     11f:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     122:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     125:      	movaps	xmm4, xmm0
     128:      	mulps	xmm4, xmm0
     12b:      	movaps	xmm5, xmm1
     12e:      	mulps	xmm5, xmm1
     131:      	addps	xmm5, xmm4
     134:      	movaps	xmm4, xmm2
     137:      	mulps	xmm4, xmm2
     13a:      	addps	xmm4, xmm5
     13d:      	movss	xmm5, dword ptr [rcx + r9 + 0x3c]
     144:      	movss	xmm6, dword ptr [rcx + r9 + 0x2c]
     14b:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     14e:      	movss	xmm5, dword ptr [rcx + r9 + 0x1c]
     155:      	unpcklps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0],xmm3[1],xmm5[1]
     158:      	movlhps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     15b:      	movaps	xmm5, xmm3
     15e:      	mulps	xmm5, xmm3
     161:      	addps	xmm5, xmm4
     164:      	sqrtps	xmm4, xmm5
     167:      	divps	xmm1, xmm4
     16a:      	divps	xmm0, xmm4
     16d:      	divps	xmm2, xmm4
     170:      	divps	xmm3, xmm4
     173:      	movaps	xmm4, xmm3
     176:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     179:      	movaps	xmm5, xmm0
     17c:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     17f:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     183:      	movaps	xmm4, xmm2
     186:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     189:      	movaps	xmm6, xmm1
     18c:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     190:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     194:      	movaps	xmm4, xmm3
     197:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     19b:      	movaps	xmm7, xmm0
     19e:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     1a1:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     1a5:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     1a8:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     1ac:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     1b0:      	movups	xmmword ptr [rdx + r9 + 0x30], xmm1
     1b6:      	movups	xmmword ptr [rdx + r9 + 0x20], xmm7
     1bc:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm6
     1c2:      	movups	xmmword ptr [rdx + r9], xmm5
     1c7:      	add	r9, 0x40
     1cb:      	add	r10, -0x4
     1cf:      	jne	0xb0 <mag_normalized_Quatf_independent+0xb0>
     1d5:      	cmp	r8, rax
     1d8:      	je	0x92 <mag_normalized_Quatf_independent+0x92>
     1de:      	jmp	0x3e <mag_normalized_Quatf_independent+0x3e>

0000000000000000 <dex_normalized_Quatf_dependent>:
       0:      	test	r8, r8
       3:      	je	0x82 <dex_normalized_Quatf_dependent+0x82>
       5:      	add	rcx, 0x8
       9:      	movss	xmm0, dword ptr [rip]   # 0x11 <dex_normalized_Quatf_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	movss	xmm1, dword ptr [rip]   # 0x19 <dex_normalized_Quatf_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3c800000
      19:      	movss	xmm2, dword ptr [rip]   # 0x21 <dex_normalized_Quatf_dependent+0x21>
		000000000000001d:  IMAGE_REL_AMD64_REL32	__real@34000000
      21:      	movss	xmm3, dword ptr [rip]   # 0x29 <dex_normalized_Quatf_dependent+0x29>
		0000000000000025:  IMAGE_REL_AMD64_REL32	__real@3f800000
      29:      	nop	dword ptr [rax]
      30:      	mulss	xmm0, xmm1
      34:      	addss	xmm0, dword ptr [rcx - 0x8]
      39:      	movss	xmm4, dword ptr [rcx - 0x4]
      3e:      	unpcklps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0],xmm0[1],xmm4[1]
      41:      	movhps	xmm0, qword ptr [rcx]   # xmm0 = xmm0[0,1],mem[0,1]
      44:      	movaps	xmm4, xmm0
      47:      	mulps	xmm4, xmm0
      4a:      	movaps	xmm5, xmm4
      4d:      	unpckhpd	xmm5, xmm4              # xmm5 = xmm5[1],xmm4[1]
      51:      	addps	xmm5, xmm4
      54:      	movaps	xmm4, xmm5
      57:      	shufps	xmm4, xmm5, 0x55        # xmm4 = xmm4[1,1],xmm5[1,1]
      5b:      	addss	xmm4, xmm5
      5f:      	sqrtss	xmm4, xmm4
      63:      	addss	xmm4, xmm2
      67:      	movaps	xmm5, xmm3
      6a:      	divss	xmm5, xmm4
      6e:      	shufps	xmm5, xmm5, 0x0         # xmm5 = xmm5[0,0,0,0]
      72:      	mulps	xmm0, xmm5
      75:      	add	rcx, 0x10
      79:      	dec	r8
      7c:      	jne	0x30 <dex_normalized_Quatf_dependent+0x30>
      7e:      	movaps	xmmword ptr [rdx], xmm0
      81:      	ret
      82:      	movaps	xmm0, xmmword ptr [rip] # 0x89 <dex_normalized_Quatf_dependent+0x89>
		0000000000000085:  IMAGE_REL_AMD64_REL32	__xmm@3f800000000000000000000000000000
      89:      	movaps	xmmword ptr [rdx], xmm0
      8c:      	ret

0000000000000000 <mag_normalized_Quatf_dependent>:
       0:      	test	r8, r8
       3:      	je	0x7b <mag_normalized_Quatf_dependent+0x7b>
       5:      	add	rcx, 0x8
       9:      	movss	xmm0, dword ptr [rip]   # 0x11 <mag_normalized_Quatf_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	movss	xmm3, dword ptr [rip]   # 0x19 <mag_normalized_Quatf_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3c800000
      19:      	nop	dword ptr [rax]
      20:      	movss	xmm2, dword ptr [rcx - 0x4]
      25:      	movsd	xmm1, qword ptr [rcx]
      29:      	mulss	xmm0, xmm3
      2d:      	addss	xmm0, dword ptr [rcx - 0x8]
      32:      	movaps	xmm4, xmm0
      35:      	mulss	xmm4, xmm0
      39:      	movaps	xmm5, xmm2
      3c:      	mulss	xmm5, xmm2
      40:      	addss	xmm5, xmm4
      44:      	movaps	xmm4, xmm1
      47:      	mulps	xmm4, xmm1
      4a:      	addss	xmm5, xmm4
      4e:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      52:      	addss	xmm4, xmm5
      56:      	sqrtss	xmm4, xmm4
      5a:      	divss	xmm0, xmm4
      5e:      	add	rcx, 0x10
      62:      	dec	r8
      65:      	jne	0x20 <mag_normalized_Quatf_dependent+0x20>
      67:      	divss	xmm2, xmm4
      6b:      	unpcklps	xmm4, xmm4              # xmm4 = xmm4[0,0,1,1]
      6e:      	divps	xmm1, xmm4
      71:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
      74:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
      77:      	movups	xmmword ptr [rdx], xmm0
      7a:      	ret
      7b:      	movaps	xmm0, xmmword ptr [rip] # 0x82 <mag_normalized_Quatf_dependent+0x82>
		000000000000007e:  IMAGE_REL_AMD64_REL32	__xmm@3f800000000000000000000000000000
      82:      	movups	xmmword ptr [rdx], xmm0
      85:      	ret

0000000000000000 <dex_normalized_Quatd4_independent>:
       0:      	sub	rsp, 0x78
       4:      	movapd	xmmword ptr [rsp + 0x60], xmm12
       b:      	movapd	xmmword ptr [rsp + 0x50], xmm11
      12:      	movapd	xmmword ptr [rsp + 0x40], xmm10
      19:      	movapd	xmmword ptr [rsp + 0x30], xmm9
      20:      	movapd	xmmword ptr [rsp + 0x20], xmm8
      27:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      2d:      	movapd	xmmword ptr [rsp], xmm6
      32:      	test	r8, r8
      35:      	je	0x17d <dex_normalized_Quatd4_independent+0x17d>
      3b:      	mov	eax, 0x70
      40:      	movapd	xmm0, xmmword ptr [rip] # 0x48 <dex_normalized_Quatd4_independent+0x48>
		0000000000000044:  IMAGE_REL_AMD64_REL32	__xmm@3cb00000000000003cb0000000000000
      48:      	movapd	xmm1, xmmword ptr [rip] # 0x50 <dex_normalized_Quatd4_independent+0x50>
		000000000000004c:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      50:      	movapd	xmm3, xmmword ptr [rcx + rax - 0x70]
      56:      	movapd	xmm2, xmmword ptr [rcx + rax - 0x60]
      5c:      	movapd	xmm5, xmmword ptr [rcx + rax - 0x50]
      62:      	movapd	xmm4, xmmword ptr [rcx + rax - 0x40]
      68:      	movapd	xmm7, xmmword ptr [rcx + rax - 0x30]
      6e:      	movapd	xmm6, xmmword ptr [rcx + rax - 0x20]
      74:      	movapd	xmm8, xmmword ptr [rcx + rax - 0x10]
      7b:      	movapd	xmm9, xmmword ptr [rcx + rax]
      81:      	movapd	xmm10, xmm9
      86:      	mulpd	xmm10, xmm9
      8b:      	movapd	xmm11, xmm4
      90:      	mulpd	xmm11, xmm4
      95:      	movapd	xmm12, xmm2
      9a:      	mulpd	xmm12, xmm2
      9f:      	addpd	xmm12, xmm11
      a4:      	movapd	xmm11, xmm6
      a9:      	mulpd	xmm11, xmm6
      ae:      	addpd	xmm12, xmm11
      b3:      	movapd	xmm11, xmm5
      b8:      	mulpd	xmm11, xmm5
      bd:      	addpd	xmm12, xmm10
      c2:      	movapd	xmm10, xmm3
      c7:      	mulpd	xmm10, xmm3
      cc:      	addpd	xmm10, xmm11
      d1:      	movapd	xmm11, xmm7
      d6:      	mulpd	xmm11, xmm7
      db:      	addpd	xmm10, xmm11
      e0:      	movapd	xmm11, xmm8
      e5:      	mulpd	xmm11, xmm8
      ea:      	addpd	xmm10, xmm11
      ef:      	sqrtpd	xmm11, xmm12
      f4:      	sqrtpd	xmm10, xmm10
      f9:      	addpd	xmm11, xmm0
      fe:      	addpd	xmm10, xmm0
     103:      	movapd	xmm12, xmm1
     108:      	divpd	xmm12, xmm11
     10d:      	movapd	xmm11, xmm1
     112:      	divpd	xmm11, xmm10
     117:      	mulpd	xmm2, xmm12
     11c:      	mulpd	xmm4, xmm12
     121:      	mulpd	xmm6, xmm12
     126:      	mulpd	xmm12, xmm9
     12b:      	mulpd	xmm3, xmm11
     130:      	mulpd	xmm5, xmm11
     135:      	mulpd	xmm7, xmm11
     13a:      	mulpd	xmm11, xmm8
     13f:      	movapd	xmmword ptr [rdx + rax - 0x70], xmm3
     145:      	movapd	xmmword ptr [rdx + rax - 0x60], xmm2
     14b:      	movapd	xmmword ptr [rdx + rax - 0x50], xmm5
     151:      	movapd	xmmword ptr [rdx + rax - 0x40], xmm4
     157:      	movapd	xmmword ptr [rdx + rax - 0x30], xmm7
     15d:      	movapd	xmmword ptr [rdx + rax - 0x20], xmm6
     163:      	movapd	xmmword ptr [rdx + rax - 0x10], xmm11
     16a:      	movapd	xmmword ptr [rdx + rax], xmm12
     170:      	sub	rax, -0x80
     174:      	dec	r8
     177:      	jne	0x50 <dex_normalized_Quatd4_independent+0x50>
     17d:      	movaps	xmm6, xmmword ptr [rsp]
     181:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     186:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     18c:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     192:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     198:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     19e:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     1a4:      	add	rsp, 0x78
     1a8:      	ret

0000000000000000 <mag_normalized_Quatd4_independent>:
       0:      	sub	rsp, 0x28
       4:      	movapd	xmmword ptr [rsp + 0x10], xmm7
       a:      	movapd	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0x1a7 <mag_normalized_Quatd4_independent+0x1a7>
      18:      	cmp	r8, 0x1
      1c:      	je	0x42 <mag_normalized_Quatd4_independent+0x42>
      1e:      	mov	rax, r8
      21:      	shl	rax, 0x7
      25:      	lea	r9, [rdx + rax]
      29:      	add	rax, rcx
      2c:      	cmp	rdx, rax
      2f:      	setb	al
      32:      	cmp	rcx, r9
      35:      	setb	r9b
      39:      	test	al, r9b
      3c:      	je	0x1b5 <mag_normalized_Quatd4_independent+0x1b5>
      42:      	xor	eax, eax
      44:      	sub	r8, rax
      47:      	shl	rax, 0x7
      4b:      	or	rax, 0x70
      4f:      	nop
      50:      	movupd	xmm0, xmmword ptr [rcx + rax - 0x70]
      56:      	movupd	xmm1, xmmword ptr [rcx + rax - 0x60]
      5c:      	movapd	xmm2, xmm0
      60:      	mulpd	xmm2, xmm0
      64:      	movapd	xmm3, xmm1
      68:      	mulpd	xmm3, xmm1
      6c:      	movapd	xmm4, xmm2
      70:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
      74:      	addsd	xmm4, xmm2
      78:      	addsd	xmm4, xmm3
      7c:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      80:      	addsd	xmm3, xmm4
      84:      	xorps	xmm2, xmm2
      87:      	sqrtsd	xmm2, xmm3
      8b:      	unpcklpd	xmm2, xmm2              # xmm2 = xmm2[0,0]
      8f:      	divpd	xmm0, xmm2
      93:      	divpd	xmm1, xmm2
      97:      	movupd	xmmword ptr [rdx + rax - 0x70], xmm0
      9d:      	movupd	xmmword ptr [rdx + rax - 0x60], xmm1
      a3:      	movupd	xmm0, xmmword ptr [rcx + rax - 0x50]
      a9:      	movupd	xmm1, xmmword ptr [rcx + rax - 0x40]
      af:      	movapd	xmm2, xmm0
      b3:      	mulpd	xmm2, xmm0
      b7:      	movapd	xmm3, xmm1
      bb:      	mulpd	xmm3, xmm1
      bf:      	movapd	xmm4, xmm2
      c3:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
      c7:      	addsd	xmm4, xmm2
      cb:      	addsd	xmm4, xmm3
      cf:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
      d3:      	addsd	xmm3, xmm4
      d7:      	xorps	xmm2, xmm2
      da:      	sqrtsd	xmm2, xmm3
      de:      	unpcklpd	xmm2, xmm2              # xmm2 = xmm2[0,0]
      e2:      	divpd	xmm0, xmm2
      e6:      	divpd	xmm1, xmm2
      ea:      	movupd	xmmword ptr [rdx + rax - 0x50], xmm0
      f0:      	movupd	xmmword ptr [rdx + rax - 0x40], xmm1
      f6:      	movupd	xmm0, xmmword ptr [rcx + rax - 0x30]
      fc:      	movupd	xmm1, xmmword ptr [rcx + rax - 0x20]
     102:      	movapd	xmm2, xmm0
     106:      	mulpd	xmm2, xmm0
     10a:      	movapd	xmm3, xmm1
     10e:      	mulpd	xmm3, xmm1
     112:      	movapd	xmm4, xmm2
     116:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     11a:      	addsd	xmm4, xmm2
     11e:      	addsd	xmm4, xmm3
     122:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
     126:      	addsd	xmm3, xmm4
     12a:      	xorps	xmm2, xmm2
     12d:      	sqrtsd	xmm2, xmm3
     131:      	unpcklpd	xmm2, xmm2              # xmm2 = xmm2[0,0]
     135:      	divpd	xmm0, xmm2
     139:      	divpd	xmm1, xmm2
     13d:      	movupd	xmmword ptr [rdx + rax - 0x30], xmm0
     143:      	movupd	xmmword ptr [rdx + rax - 0x20], xmm1
     149:      	movupd	xmm0, xmmword ptr [rcx + rax - 0x10]
     14f:      	movupd	xmm1, xmmword ptr [rcx + rax]
     154:      	movapd	xmm2, xmm0
     158:      	mulpd	xmm2, xmm0
     15c:      	movapd	xmm3, xmm1
     160:      	mulpd	xmm3, xmm1
     164:      	movapd	xmm4, xmm2
     168:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     16c:      	addsd	xmm4, xmm2
     170:      	addsd	xmm4, xmm3
     174:      	unpckhpd	xmm3, xmm3              # xmm3 = xmm3[1,1]
     178:      	addsd	xmm3, xmm4
     17c:      	xorps	xmm2, xmm2
     17f:      	sqrtsd	xmm2, xmm3
     183:      	unpcklpd	xmm2, xmm2              # xmm2 = xmm2[0,0]
     187:      	divpd	xmm0, xmm2
     18b:      	divpd	xmm1, xmm2
     18f:      	movupd	xmmword ptr [rdx + rax - 0x10], xmm0
     195:      	movupd	xmmword ptr [rdx + rax], xmm1
     19a:      	sub	rax, -0x80
     19e:      	dec	r8
     1a1:      	jne	0x50 <mag_normalized_Quatd4_independent+0x50>
     1a7:      	movaps	xmm6, xmmword ptr [rsp]
     1ab:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     1b0:      	add	rsp, 0x28
     1b4:      	ret
     1b5:      	mov	rax, r8
     1b8:      	and	rax, -0x2
     1bc:      	xor	r9d, r9d
     1bf:      	mov	r10, rax
     1c2:      	nop	word ptr cs:[rax + rax]
     1d0:      	movsd	xmm0, qword ptr [rcx + r9]
     1d6:      	movsd	xmm1, qword ptr [rcx + r9 + 0x8]
     1dd:      	movsd	xmm3, qword ptr [rcx + r9 + 0x10]
     1e4:      	movhpd	xmm0, qword ptr [rcx + r9 + 0x80] # xmm0 = xmm0[0],mem[0]
     1ee:      	movhpd	xmm1, qword ptr [rcx + r9 + 0x88] # xmm1 = xmm1[0],mem[0]
     1f8:      	movsd	xmm2, qword ptr [rcx + r9 + 0x18]
     1ff:      	movhpd	xmm3, qword ptr [rcx + r9 + 0x90] # xmm3 = xmm3[0],mem[0]
     209:      	movapd	xmm4, xmm0
     20d:      	mulpd	xmm4, xmm0
     211:      	movapd	xmm5, xmm1
     215:      	mulpd	xmm5, xmm1
     219:      	addpd	xmm5, xmm4
     21d:      	movapd	xmm4, xmm3
     221:      	mulpd	xmm4, xmm3
     225:      	movhpd	xmm2, qword ptr [rcx + r9 + 0x98] # xmm2 = xmm2[0],mem[0]
     22f:      	addpd	xmm4, xmm5
     233:      	movapd	xmm5, xmm2
     237:      	mulpd	xmm5, xmm2
     23b:      	addpd	xmm5, xmm4
     23f:      	sqrtpd	xmm4, xmm5
     243:      	divpd	xmm0, xmm4
     247:      	divpd	xmm1, xmm4
     24b:      	divpd	xmm3, xmm4
     24f:      	divpd	xmm2, xmm4
     253:      	movapd	xmm4, xmm0
     257:      	unpcklpd	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0]
     25b:      	movupd	xmmword ptr [rdx + r9], xmm4
     261:      	unpckhpd	xmm1, xmm3              # xmm1 = xmm1[1],xmm3[1]
     265:      	unpcklpd	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0]
     269:      	movupd	xmmword ptr [rdx + r9 + 0x10], xmm3
     270:      	movupd	xmmword ptr [rdx + r9 + 0x88], xmm1
     27a:      	movsd	xmm5, qword ptr [rcx + r9 + 0x20]
     281:      	movsd	xmm3, qword ptr [rcx + r9 + 0x28]
     288:      	movsd	xmm4, qword ptr [rcx + r9 + 0x30]
     28f:      	movsd	xmm1, qword ptr [rcx + r9 + 0x38]
     296:      	movhpd	xmm5, qword ptr [rcx + r9 + 0xa0] # xmm5 = xmm5[0],mem[0]
     2a0:      	movhpd	xmm3, qword ptr [rcx + r9 + 0xa8] # xmm3 = xmm3[0],mem[0]
     2aa:      	movhpd	xmm4, qword ptr [rcx + r9 + 0xb0] # xmm4 = xmm4[0],mem[0]
     2b4:      	movapd	xmm6, xmm5
     2b8:      	mulpd	xmm6, xmm5
     2bc:      	movapd	xmm7, xmm3
     2c0:      	mulpd	xmm7, xmm3
     2c4:      	addpd	xmm7, xmm6
     2c8:      	movapd	xmm6, xmm4
     2cc:      	mulpd	xmm6, xmm4
     2d0:      	addpd	xmm6, xmm7
     2d4:      	movhpd	xmm1, qword ptr [rcx + r9 + 0xb8] # xmm1 = xmm1[0],mem[0]
     2de:      	movapd	xmm7, xmm1
     2e2:      	mulpd	xmm7, xmm1
     2e6:      	addpd	xmm7, xmm6
     2ea:      	sqrtpd	xmm6, xmm7
     2ee:      	divpd	xmm5, xmm6
     2f2:      	divpd	xmm3, xmm6
     2f6:      	divpd	xmm4, xmm6
     2fa:      	divpd	xmm1, xmm6
     2fe:      	unpckhpd	xmm2, xmm5              # xmm2 = xmm2[1],xmm5[1]
     302:      	unpcklpd	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0]
     306:      	movupd	xmmword ptr [rdx + r9 + 0x20], xmm5
     30d:      	movupd	xmmword ptr [rdx + r9 + 0x98], xmm2
     317:      	unpckhpd	xmm3, xmm4              # xmm3 = xmm3[1],xmm4[1]
     31b:      	unpcklpd	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0]
     31f:      	movupd	xmmword ptr [rdx + r9 + 0x30], xmm4
     326:      	movupd	xmmword ptr [rdx + r9 + 0xa8], xmm3
     330:      	movsd	xmm5, qword ptr [rcx + r9 + 0x40]
     337:      	movsd	xmm3, qword ptr [rcx + r9 + 0x48]
     33e:      	movsd	xmm4, qword ptr [rcx + r9 + 0x50]
     345:      	movsd	xmm2, qword ptr [rcx + r9 + 0x58]
     34c:      	movhpd	xmm5, qword ptr [rcx + r9 + 0xc0] # xmm5 = xmm5[0],mem[0]
     356:      	movhpd	xmm3, qword ptr [rcx + r9 + 0xc8] # xmm3 = xmm3[0],mem[0]
     360:      	movhpd	xmm4, qword ptr [rcx + r9 + 0xd0] # xmm4 = xmm4[0],mem[0]
     36a:      	movapd	xmm6, xmm5
     36e:      	mulpd	xmm6, xmm5
     372:      	movapd	xmm7, xmm3
     376:      	mulpd	xmm7, xmm3
     37a:      	addpd	xmm7, xmm6
     37e:      	movapd	xmm6, xmm4
     382:      	mulpd	xmm6, xmm4
     386:      	addpd	xmm6, xmm7
     38a:      	movhpd	xmm2, qword ptr [rcx + r9 + 0xd8] # xmm2 = xmm2[0],mem[0]
     394:      	movapd	xmm7, xmm2
     398:      	mulpd	xmm7, xmm2
     39c:      	addpd	xmm7, xmm6
     3a0:      	sqrtpd	xmm6, xmm7
     3a4:      	divpd	xmm5, xmm6
     3a8:      	divpd	xmm3, xmm6
     3ac:      	divpd	xmm4, xmm6
     3b0:      	divpd	xmm2, xmm6
     3b4:      	unpckhpd	xmm1, xmm5              # xmm1 = xmm1[1],xmm5[1]
     3b8:      	unpcklpd	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0]
     3bc:      	movupd	xmmword ptr [rdx + r9 + 0x40], xmm5
     3c3:      	movupd	xmmword ptr [rdx + r9 + 0xb8], xmm1
     3cd:      	unpckhpd	xmm3, xmm4              # xmm3 = xmm3[1],xmm4[1]
     3d1:      	unpcklpd	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     3d5:      	movupd	xmmword ptr [rdx + r9 + 0x50], xmm4
     3dc:      	movupd	xmmword ptr [rdx + r9 + 0xc8], xmm3
     3e6:      	movsd	xmm5, qword ptr [rcx + r9 + 0x60]
     3ed:      	movsd	xmm3, qword ptr [rcx + r9 + 0x68]
     3f4:      	movsd	xmm4, qword ptr [rcx + r9 + 0x70]
     3fb:      	movsd	xmm1, qword ptr [rcx + r9 + 0x78]
     402:      	movhpd	xmm5, qword ptr [rcx + r9 + 0xe0] # xmm5 = xmm5[0],mem[0]
     40c:      	movhpd	xmm3, qword ptr [rcx + r9 + 0xe8] # xmm3 = xmm3[0],mem[0]
     416:      	movhpd	xmm4, qword ptr [rcx + r9 + 0xf0] # xmm4 = xmm4[0],mem[0]
     420:      	movapd	xmm6, xmm5
     424:      	mulpd	xmm6, xmm5
     428:      	movapd	xmm7, xmm3
     42c:      	mulpd	xmm7, xmm3
     430:      	addpd	xmm7, xmm6
     434:      	movapd	xmm6, xmm4
     438:      	mulpd	xmm6, xmm4
     43c:      	addpd	xmm6, xmm7
     440:      	movhpd	xmm1, qword ptr [rcx + r9 + 0xf8] # xmm1 = xmm1[0],mem[0]
     44a:      	movapd	xmm7, xmm1
     44e:      	mulpd	xmm7, xmm1
     452:      	addpd	xmm7, xmm6
     456:      	sqrtpd	xmm6, xmm7
     45a:      	divpd	xmm5, xmm6
     45e:      	divpd	xmm3, xmm6
     462:      	divpd	xmm4, xmm6
     466:      	divpd	xmm1, xmm6
     46a:      	unpckhpd	xmm2, xmm5              # xmm2 = xmm2[1],xmm5[1]
     46e:      	unpcklpd	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0]
     472:      	movupd	xmmword ptr [rdx + r9 + 0x60], xmm5
     479:      	movupd	xmmword ptr [rdx + r9 + 0xd8], xmm2
     483:      	movlpd	qword ptr [rdx + r9 + 0x70], xmm4
     48a:      	movhlps	xmm4, xmm3              # xmm4 = xmm3[1],xmm4[1]
     48d:      	movups	xmmword ptr [rdx + r9 + 0xe8], xmm4
     496:      	movsd	xmm0, xmm1              # xmm0 = xmm1[0],xmm0[1]
     49a:      	movupd	xmmword ptr [rdx + r9 + 0x78], xmm0
     4a1:      	movhpd	qword ptr [rdx + r9 + 0xf8], xmm1
     4ab:      	add	r9, 0x100
     4b2:      	add	r10, -0x2
     4b6:      	jne	0x1d0 <mag_normalized_Quatd4_independent+0x1d0>
     4bc:      	cmp	r8, rax
     4bf:      	je	0x1a7 <mag_normalized_Quatd4_independent+0x1a7>
     4c5:      	jmp	0x44 <mag_normalized_Quatd4_independent+0x44>

0000000000000000 <dex_rotateSSE2_Quatf_independent>:
       0:      	sub	rsp, 0x28
       4:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       9:      	movaps	xmmword ptr [rsp], xmm6
       d:      	test	r8, r8
      10:      	je	0xbe <dex_rotateSSE2_Quatf_independent+0xbe>
      16:      	mov	eax, 0x8
      1b:      	nop	dword ptr [rax + rax]
      20:      	movsd	xmm0, qword ptr [rcx + 2*rax + 0x4]
      26:      	movaps	xmm3, xmmword ptr [rcx + 2*rax - 0x10]
      2b:      	movss	xmm2, dword ptr [rcx + 2*rax]
      30:      	movaps	xmm1, xmm0
      33:      	shufps	xmm1, xmm2, 0x4         # xmm1 = xmm1[0,1],xmm2[0,0]
      37:      	movaps	xmm4, xmm3
      3a:      	shufps	xmm4, xmm3, 0xc9        # xmm4 = xmm4[1,2],xmm3[0,3]
      3e:      	shufps	xmm0, xmm2, 0x1         # xmm0 = xmm0[1,0],xmm2[0,0]
      42:      	shufps	xmm0, xmm0, 0xd8        # xmm0 = xmm0[0,2,1,3]
      46:      	movaps	xmm2, xmm3
      49:      	shufps	xmm2, xmm3, 0xd2        # xmm2 = xmm2[2,0],xmm3[1,3]
      4d:      	mulps	xmm4, xmm0
      50:      	mulps	xmm2, xmm1
      53:      	subps	xmm2, xmm4
      56:      	movaps	xmm4, xmm2
      59:      	addss	xmm4, xmm2
      5d:      	addps	xmm2, xmm2
      60:      	movaps	xmm5, xmm2
      63:      	shufps	xmm5, xmm2, 0xe9        # xmm5 = xmm5[1,2],xmm2[2,3]
      67:      	movss	xmm6, dword ptr [rcx + 2*rax + 0xc]
      6d:      	movaps	xmm7, xmm6
      70:      	mulss	xmm7, xmm4
      74:      	shufps	xmm6, xmm6, 0x0         # xmm6 = xmm6[0,0,0,0]
      78:      	mulps	xmm6, xmm5
      7b:      	movlhps	xmm7, xmm6              # xmm7 = xmm7[0],xmm6[0]
      7e:      	shufps	xmm7, xmm6, 0xd8        # xmm7 = xmm7[0,2],xmm6[1,3]
      82:      	addps	xmm7, xmm3
      85:      	movaps	xmm3, xmm2
      88:      	movsd	xmm3, xmm4              # xmm3 = xmm4[0],xmm3[1]
      8c:      	shufps	xmm4, xmm2, 0xf4        # xmm4 = xmm4[0,1],xmm2[3,3]
      90:      	shufps	xmm3, xmm2, 0xd2        # xmm3 = xmm3[2,0],xmm2[1,3]
      94:      	shufps	xmm2, xmm4, 0x89        # xmm2 = xmm2[1,2],xmm4[0,2]
      98:      	mulps	xmm2, xmm0
      9b:      	mulps	xmm3, xmm1
      9e:      	subps	xmm3, xmm2
      a1:      	addps	xmm3, xmm7
      a4:      	movlps	qword ptr [rdx + rax - 0x8], xmm3
      a9:      	movhlps	xmm3, xmm3              # xmm3 = xmm3[1,1]
      ac:      	movss	dword ptr [rdx + rax], xmm3
      b1:      	add	rax, 0x10
      b5:      	dec	r8
      b8:      	jne	0x20 <dex_rotateSSE2_Quatf_independent+0x20>
      be:      	movaps	xmm6, xmmword ptr [rsp]
      c2:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      c7:      	add	rsp, 0x28
      cb:      	ret

0000000000000000 <mag_rotateSSE2_Quatf_independent>:
       0:      	sub	rsp, 0x68
       4:      	movaps	xmmword ptr [rsp + 0x50], xmm11
       a:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      10:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      16:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      1c:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      21:      	movaps	xmmword ptr [rsp], xmm6
      25:      	test	r8, r8
      28:      	je	0x13a <mag_rotateSSE2_Quatf_independent+0x13a>
      2e:      	cmp	r8, 0x4
      32:      	jb	0x58 <mag_rotateSSE2_Quatf_independent+0x58>
      34:      	mov	rax, r8
      37:      	shl	rax, 0x5
      3b:      	add	rax, rcx
      3e:      	cmp	rdx, rax
      41:      	jae	0x160 <mag_rotateSSE2_Quatf_independent+0x160>
      47:      	lea	rax, [r8 + 2*r8]
      4b:      	lea	rax, [rdx + 4*rax]
      4f:      	cmp	rcx, rax
      52:      	jae	0x160 <mag_rotateSSE2_Quatf_independent+0x160>
      58:      	xor	eax, eax
      5a:      	mov	r9, rax
      5d:      	shl	r9, 0x5
      61:      	add	rcx, r9
      64:      	add	rcx, 0x1c
      68:      	lea	r9, [rax + 2*rax]
      6c:      	lea	rdx, [rdx + 4*r9]
      70:      	add	rdx, 0x8
      74:      	sub	r8, rax
      77:      	nop	word ptr [rax + rax]
      80:      	movss	xmm4, dword ptr [rcx - 0x14]
      85:      	movss	xmm2, dword ptr [rcx - 0xc]
      8a:      	movss	xmm0, dword ptr [rcx]
      8e:      	movsd	xmm3, qword ptr [rcx - 0x8]
      93:      	movsd	xmm6, qword ptr [rcx - 0x1c]
      98:      	movsd	xmm7, qword ptr [rcx - 0x18]
      9d:      	movaps	xmm1, xmm6
      a0:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
      a4:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
      a8:      	movaps	xmm5, xmm2
      ab:      	mulps	xmm1, xmm3
      ae:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
      b2:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
      b6:      	mulps	xmm7, xmm5
      b9:      	subps	xmm1, xmm7
      bc:      	addps	xmm1, xmm1
      bf:      	movaps	xmm7, xmm0
      c2:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
      c5:      	movaps	xmm8, xmm6
      c9:      	mulps	xmm7, xmm1
      cc:      	addps	xmm7, xmm6
      cf:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
      d3:      	mulss	xmm6, xmm2
      d7:      	mulss	xmm8, xmm3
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
     129:      	add	rcx, 0x20
     12d:      	add	rdx, 0xc
     131:      	dec	r8
     134:      	jne	0x80 <mag_rotateSSE2_Quatf_independent+0x80>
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
     167:      	lea	r9, [rcx + 0x7c]
     16b:      	mov	r10, rax
     16e:      	mov	r11, rdx
     171:      	nop	word ptr cs:[rax + rax]
     180:      	movss	xmm0, dword ptr [r9 - 0x1c]
     186:      	movss	xmm4, dword ptr [r9 - 0x3c]
     18c:      	movss	xmm2, dword ptr [r9 - 0x5c]
     192:      	unpcklps	xmm4, xmm0              # xmm4 = xmm4[0],xmm0[0],xmm4[1],xmm0[1]
     195:      	movss	xmm1, dword ptr [r9 - 0x7c]
     19b:      	movss	xmm3, dword ptr [r9 - 0x78]
     1a1:      	movss	xmm5, dword ptr [r9 - 0x74]
     1a7:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
     1aa:      	movss	xmm2, dword ptr [r9 - 0x6c]
     1b0:      	movss	xmm0, dword ptr [r9 - 0x18]
     1b6:      	movss	xmm6, dword ptr [r9 - 0x38]
     1bc:      	unpcklps	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
     1bf:      	movss	xmm0, dword ptr [r9 - 0x58]
     1c5:      	movss	xmm7, dword ptr [r9 - 0x14]
     1cb:      	movss	xmm8, dword ptr [r9 - 0x34]
     1d1:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
     1d4:      	unpcklps	xmm8, xmm7              # xmm8 = xmm8[0],xmm7[0],xmm8[1],xmm7[1]
     1d8:      	movss	xmm0, dword ptr [r9 - 0x54]
     1de:      	unpcklps	xmm5, xmm0              # xmm5 = xmm5[0],xmm0[0],xmm5[1],xmm0[1]
     1e1:      	movlhps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0]
     1e4:      	movss	xmm0, dword ptr [r9 - 0x8]
     1ea:      	movss	xmm4, dword ptr [r9 - 0x28]
     1f0:      	unpcklps	xmm4, xmm0              # xmm4 = xmm4[0],xmm0[0],xmm4[1],xmm0[1]
     1f3:      	movlhps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     1f6:      	movss	xmm6, dword ptr [r9 - 0x48]
     1fc:      	movss	xmm0, dword ptr [r9 - 0x68]
     202:      	unpcklps	xmm0, xmm6              # xmm0 = xmm0[0],xmm6[0],xmm0[1],xmm6[1]
     205:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     209:      	movss	xmm6, dword ptr [r9 - 0x4]
     20f:      	movss	xmm7, dword ptr [r9 - 0x24]
     215:      	unpcklps	xmm7, xmm6              # xmm7 = xmm7[0],xmm6[0],xmm7[1],xmm6[1]
     218:      	movlhps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0]
     21b:      	movss	xmm6, dword ptr [r9 - 0x44]
     221:      	movss	xmm4, dword ptr [r9 - 0x64]
     227:      	unpcklps	xmm4, xmm6              # xmm4 = xmm4[0],xmm6[0],xmm4[1],xmm6[1]
     22a:      	movlhps	xmm4, xmm7              # xmm4 = xmm4[0],xmm7[0]
     22d:      	movss	xmm6, dword ptr [r9 - 0xc]
     233:      	movss	xmm7, dword ptr [r9 - 0x2c]
     239:      	unpcklps	xmm7, xmm6              # xmm7 = xmm7[0],xmm6[0],xmm7[1],xmm6[1]
     23c:      	movaps	xmm6, xmm1
     23f:      	movss	xmm8, dword ptr [r9 - 0x4c]
     245:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     249:      	movlhps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0]
     24c:      	mulps	xmm6, xmm4
     24f:      	movaps	xmm8, xmm5
     253:      	mulps	xmm8, xmm2
     257:      	movaps	xmm7, xmm3
     25a:      	mulps	xmm7, xmm2
     25d:      	movaps	xmm9, xmm1
     261:      	mulps	xmm9, xmm0
     265:      	movss	xmm10, dword ptr [r9]
     26a:      	subps	xmm6, xmm8
     26e:      	movss	xmm11, dword ptr [r9 - 0x20]
     274:      	unpcklps	xmm11, xmm10            # xmm11 = xmm11[0],xmm10[0],xmm11[1],xmm10[1]
     278:      	movss	xmm10, dword ptr [r9 - 0x40]
     27e:      	subps	xmm7, xmm9
     282:      	movss	xmm8, dword ptr [r9 - 0x60]
     288:      	unpcklps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0],xmm8[1],xmm10[1]
     28c:      	movlhps	xmm8, xmm11             # xmm8 = xmm8[0],xmm11[0]
     290:      	addps	xmm7, xmm7
     293:      	movaps	xmm9, xmm8
     297:      	mulps	xmm9, xmm7
     29b:      	addps	xmm9, xmm5
     29f:      	addps	xmm6, xmm6
     2a2:      	movaps	xmm10, xmm8
     2a6:      	mulps	xmm10, xmm6
     2aa:      	mulps	xmm5, xmm0
     2ad:      	addps	xmm10, xmm3
     2b1:      	mulps	xmm3, xmm4
     2b4:      	subps	xmm5, xmm3
     2b7:      	addps	xmm5, xmm5
     2ba:      	movaps	xmm3, xmm0
     2bd:      	mulps	xmm0, xmm7
     2c0:      	mulps	xmm7, xmm2
     2c3:      	mulps	xmm2, xmm6
     2c6:      	mulps	xmm3, xmm5
     2c9:      	subps	xmm2, xmm3
     2cc:      	mulps	xmm8, xmm5
     2d0:      	addps	xmm8, xmm1
     2d4:      	mulps	xmm5, xmm4
     2d7:      	addps	xmm2, xmm9
     2db:      	mulps	xmm6, xmm4
     2de:      	subps	xmm0, xmm6
     2e1:      	subps	xmm5, xmm7
     2e4:      	addps	xmm0, xmm8
     2e8:      	addps	xmm5, xmm10
     2ec:      	movaps	xmm1, xmm2
     2ef:      	movaps	xmm3, xmm5
     2f2:      	shufps	xmm1, xmm0, 0xd4        # xmm1 = xmm1[0,1],xmm0[1,3]
     2f6:      	movlhps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0]
     2f9:      	movaps	xmm4, xmm0
     2fc:      	unpckhpd	xmm4, xmm5              # xmm4 = xmm4[1],xmm5[1]
     300:      	shufps	xmm3, xmm1, 0x82        # xmm3 = xmm3[2,0],xmm1[0,2]
     304:      	shufps	xmm0, xmm5, 0xff        # xmm0 = xmm0[3,3],xmm5[3,3]
     308:      	shufps	xmm0, xmm2, 0xe9        # xmm0 = xmm0[1,2],xmm2[2,3]
     30c:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
     310:      	shufps	xmm2, xmm4, 0x82        # xmm2 = xmm2[2,0],xmm4[0,2]
     314:      	shufps	xmm0, xmm0, 0xd2        # xmm0 = xmm0[2,0,1,3]
     318:      	movups	xmmword ptr [r11], xmm3
     31c:      	movups	xmmword ptr [r11 + 0x10], xmm2
     321:      	movups	xmmword ptr [r11 + 0x20], xmm0
     326:      	sub	r9, -0x80
     32a:      	add	r11, 0x30
     32e:      	add	r10, -0x4
     332:      	jne	0x180 <mag_rotateSSE2_Quatf_independent+0x180>
     338:      	cmp	r8, rax
     33b:      	je	0x13a <mag_rotateSSE2_Quatf_independent+0x13a>
     341:      	jmp	0x5a <mag_rotateSSE2_Quatf_independent+0x5a>

0000000000000000 <dex_inverse_unit_Quatf8_independent>:
       0:      	sub	rsp, 0x38
       4:      	movaps	xmmword ptr [rsp + 0x20], xmm6
       9:      	test	r8, r8
       c:      	je	0x9b <dex_inverse_unit_Quatf8_independent+0x9b>
      12:      	mov	eax, 0x60
      17:      	movaps	xmm0, xmmword ptr [rip] # 0x1e <dex_inverse_unit_Quatf8_independent+0x1e>
		000000000000001a:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      1e:      	nop
      20:      	movaps	xmm1, xmmword ptr [rcx + rax]
      24:      	movaps	xmm2, xmmword ptr [rcx + rax + 0x10]
      29:      	movaps	xmmword ptr [rsp + 0x10], xmm2
      2e:      	movaps	xmmword ptr [rsp], xmm1
      32:      	movaps	xmm1, xmmword ptr [rcx + rax - 0x10]
      37:      	xorps	xmm1, xmm0
      3a:      	movaps	xmm2, xmmword ptr [rcx + rax - 0x20]
      3f:      	xorps	xmm2, xmm0
      42:      	movaps	xmm3, xmmword ptr [rcx + rax - 0x30]
      47:      	xorps	xmm3, xmm0
      4a:      	movaps	xmm4, xmmword ptr [rcx + rax - 0x40]
      4f:      	xorps	xmm4, xmm0
      52:      	movaps	xmm5, xmmword ptr [rcx + rax - 0x50]
      57:      	xorps	xmm5, xmm0
      5a:      	movaps	xmm6, xmmword ptr [rcx + rax - 0x60]
      5f:      	xorps	xmm6, xmm0
      62:      	movaps	xmmword ptr [rdx + rax - 0x60], xmm6
      67:      	movaps	xmmword ptr [rdx + rax - 0x50], xmm5
      6c:      	movaps	xmmword ptr [rdx + rax - 0x40], xmm4
      71:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm3
      76:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm2
      7b:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm1
      80:      	movaps	xmm1, xmmword ptr [rsp]
      84:      	movaps	xmm2, xmmword ptr [rsp + 0x10]
      89:      	movaps	xmmword ptr [rdx + rax], xmm1
      8d:      	movaps	xmmword ptr [rdx + rax + 0x10], xmm2
      92:      	sub	rax, -0x80
      96:      	dec	r8
      99:      	jne	0x20 <dex_inverse_unit_Quatf8_independent+0x20>
      9b:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      a0:      	add	rsp, 0x38
      a4:      	ret

0000000000000000 <mag_inverse_unit_Quatf8_independent>:
       0:      	test	r8, r8
       3:      	je	0x163 <mag_inverse_unit_Quatf8_independent+0x163>
       9:      	mov	eax, 0x7c
       e:      	movaps	xmm0, xmmword ptr [rip] # 0x15 <mag_inverse_unit_Quatf8_independent+0x15>
		0000000000000011:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      15:      	mov	r9d, 0x80000000
      1b:      	nop	dword ptr [rax + rax]
      20:      	movss	xmm1, dword ptr [rcx + rax - 0x70]
      26:      	movsd	xmm2, qword ptr [rcx + rax - 0x7c]
      2c:      	xorps	xmm2, xmm0
      2f:      	mov	r10d, dword ptr [rcx + rax - 0x74]
      34:      	xor	r10d, r9d
      37:      	movlps	qword ptr [rdx + rax - 0x7c], xmm2
      3c:      	mov	dword ptr [rdx + rax - 0x74], r10d
      41:      	movss	dword ptr [rdx + rax - 0x70], xmm1
      47:      	movss	xmm1, dword ptr [rcx + rax - 0x60]
      4d:      	movsd	xmm2, qword ptr [rcx + rax - 0x6c]
      53:      	xorps	xmm2, xmm0
      56:      	mov	r10d, dword ptr [rcx + rax - 0x64]
      5b:      	xor	r10d, r9d
      5e:      	movlps	qword ptr [rdx + rax - 0x6c], xmm2
      63:      	mov	dword ptr [rdx + rax - 0x64], r10d
      68:      	movss	dword ptr [rdx + rax - 0x60], xmm1
      6e:      	movss	xmm1, dword ptr [rcx + rax - 0x50]
      74:      	movsd	xmm2, qword ptr [rcx + rax - 0x5c]
      7a:      	xorps	xmm2, xmm0
      7d:      	mov	r10d, dword ptr [rcx + rax - 0x54]
      82:      	xor	r10d, r9d
      85:      	movlps	qword ptr [rdx + rax - 0x5c], xmm2
      8a:      	mov	dword ptr [rdx + rax - 0x54], r10d
      8f:      	movss	dword ptr [rdx + rax - 0x50], xmm1
      95:      	movss	xmm1, dword ptr [rcx + rax - 0x40]
      9b:      	movsd	xmm2, qword ptr [rcx + rax - 0x4c]
      a1:      	xorps	xmm2, xmm0
      a4:      	mov	r10d, dword ptr [rcx + rax - 0x44]
      a9:      	xor	r10d, r9d
      ac:      	movlps	qword ptr [rdx + rax - 0x4c], xmm2
      b1:      	mov	dword ptr [rdx + rax - 0x44], r10d
      b6:      	movss	dword ptr [rdx + rax - 0x40], xmm1
      bc:      	movss	xmm1, dword ptr [rcx + rax - 0x30]
      c2:      	movsd	xmm2, qword ptr [rcx + rax - 0x3c]
      c8:      	xorps	xmm2, xmm0
      cb:      	mov	r10d, dword ptr [rcx + rax - 0x34]
      d0:      	xor	r10d, r9d
      d3:      	movlps	qword ptr [rdx + rax - 0x3c], xmm2
      d8:      	mov	dword ptr [rdx + rax - 0x34], r10d
      dd:      	movss	dword ptr [rdx + rax - 0x30], xmm1
      e3:      	movss	xmm1, dword ptr [rcx + rax - 0x20]
      e9:      	movsd	xmm2, qword ptr [rcx + rax - 0x2c]
      ef:      	xorps	xmm2, xmm0
      f2:      	mov	r10d, dword ptr [rcx + rax - 0x24]
      f7:      	xor	r10d, r9d
      fa:      	movlps	qword ptr [rdx + rax - 0x2c], xmm2
      ff:      	mov	dword ptr [rdx + rax - 0x24], r10d
     104:      	movss	dword ptr [rdx + rax - 0x20], xmm1
     10a:      	movss	xmm1, dword ptr [rcx + rax - 0x10]
     110:      	movsd	xmm2, qword ptr [rcx + rax - 0x1c]
     116:      	xorps	xmm2, xmm0
     119:      	mov	r10d, dword ptr [rcx + rax - 0x14]
     11e:      	xor	r10d, r9d
     121:      	movlps	qword ptr [rdx + rax - 0x1c], xmm2
     126:      	mov	dword ptr [rdx + rax - 0x14], r10d
     12b:      	movss	dword ptr [rdx + rax - 0x10], xmm1
     131:      	movss	xmm1, dword ptr [rcx + rax]
     136:      	movsd	xmm2, qword ptr [rcx + rax - 0xc]
     13c:      	xorps	xmm2, xmm0
     13f:      	mov	r10d, dword ptr [rcx + rax - 0x4]
     144:      	xor	r10d, r9d
     147:      	movlps	qword ptr [rdx + rax - 0xc], xmm2
     14c:      	mov	dword ptr [rdx + rax - 0x4], r10d
     151:      	movss	dword ptr [rdx + rax], xmm1
     156:      	sub	rax, -0x80
     15a:      	dec	r8
     15d:      	jne	0x20 <mag_inverse_unit_Quatf8_independent+0x20>
     163:      	ret

0000000000000000 <dex_inverse_Quatf_independent>:
       0:      	sub	rsp, 0x18
       4:      	movaps	xmmword ptr [rsp], xmm6
       8:      	test	r8, r8
       b:      	je	0x87 <dex_inverse_Quatf_independent+0x87>
       d:      	xor	eax, eax
       f:      	movaps	xmm0, xmmword ptr [rip] # 0x16 <dex_inverse_Quatf_independent+0x16>
		0000000000000012:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      16:      	nop	word ptr cs:[rax + rax]
      20:      	movsd	xmm3, qword ptr [rcx + rax + 0x4]
      26:      	movss	xmm1, dword ptr [rcx + rax]
      2b:      	movaps	xmm2, xmm1
      2e:      	xorps	xmm2, xmm0
      31:      	unpcklps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0],xmm1[1],xmm3[1]
      34:      	movss	xmm4, dword ptr [rcx + rax + 0xc]
      3a:      	movaps	xmm5, xmm4
      3d:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
      41:      	shufps	xmm1, xmm5, 0x24        # xmm1 = xmm1[0,1],xmm5[2,0]
      45:      	mulps	xmm1, xmmword ptr [rcx + rax]
      49:      	movaps	xmm5, xmm1
      4c:      	shufps	xmm5, xmm1, 0xff        # xmm5 = xmm5[3,3],xmm1[3,3]
      50:      	movaps	xmm6, xmm1
      53:      	shufps	xmm6, xmm1, 0x55        # xmm6 = xmm6[1,1],xmm1[1,1]
      57:      	addss	xmm6, xmm1
      5b:      	movhlps	xmm1, xmm1              # xmm1 = xmm1[1,1]
      5e:      	addss	xmm1, xmm6
      62:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      66:      	addps	xmm1, xmm5
      69:      	xorps	xmm3, xmm0
      6c:      	movlhps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0]
      6f:      	shufps	xmm4, xmm3, 0xd4        # xmm4 = xmm4[0,1],xmm3[1,3]
      73:      	shufps	xmm2, xmm4, 0x28        # xmm2 = xmm2[0,2],xmm4[2,0]
      77:      	divps	xmm2, xmm1
      7a:      	movaps	xmmword ptr [rdx + rax], xmm2
      7e:      	add	rax, 0x10
      82:      	dec	r8
      85:      	jne	0x20 <dex_inverse_Quatf_independent+0x20>
      87:      	movaps	xmm6, xmmword ptr [rsp]
      8b:      	add	rsp, 0x18
      8f:      	ret

0000000000000000 <mag_inverse_Quatf_independent>:
       0:      	sub	rsp, 0x38
       4:      	movaps	xmmword ptr [rsp + 0x20], xmm8
       a:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       f:      	movaps	xmmword ptr [rsp], xmm6
      13:      	test	r8, r8
      16:      	je	0xb3 <mag_inverse_Quatf_independent+0xb3>
      1c:      	cmp	r8, 0x4
      20:      	jb	0x46 <mag_inverse_Quatf_independent+0x46>
      22:      	mov	rax, r8
      25:      	shl	rax, 0x4
      29:      	lea	r9, [rdx + rax]
      2d:      	add	rax, rcx
      30:      	cmp	rdx, rax
      33:      	setb	al
      36:      	cmp	rcx, r9
      39:      	setb	r9b
      3d:      	test	al, r9b
      40:      	je	0xc7 <mag_inverse_Quatf_independent+0xc7>
      46:      	xor	eax, eax
      48:      	sub	r8, rax
      4b:      	shl	rax, 0x4
      4f:      	movaps	xmm0, xmmword ptr [rip] # 0x56 <mag_inverse_Quatf_independent+0x56>
		0000000000000052:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      56:      	nop	word ptr cs:[rax + rax]
      60:      	movsd	xmm1, qword ptr [rcx + rax]
      65:      	movsd	xmm2, qword ptr [rcx + rax + 0x8]
      6b:      	movaps	xmm3, xmm2
      6e:      	xorps	xmm3, xmm0
      71:      	movaps	xmm4, xmm2
      74:      	mulps	xmm4, xmm2
      77:      	movaps	xmm5, xmm1
      7a:      	mulps	xmm5, xmm1
      7d:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
      81:      	xorps	xmm1, xmm0
      84:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
      88:      	movaps	xmm2, xmm5
      8b:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
      8f:      	addss	xmm2, xmm5
      93:      	addss	xmm2, xmm4
      97:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      9b:      	addss	xmm4, xmm2
      9f:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
      a3:      	divps	xmm1, xmm4
      a6:      	movups	xmmword ptr [rdx + rax], xmm1
      aa:      	add	rax, 0x10
      ae:      	dec	r8
      b1:      	jne	0x60 <mag_inverse_Quatf_independent+0x60>
      b3:      	movaps	xmm6, xmmword ptr [rsp]
      b7:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      bc:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
      c2:      	add	rsp, 0x38
      c6:      	ret
      c7:      	mov	rax, r8
      ca:      	and	rax, -0x4
      ce:      	xor	r9d, r9d
      d1:      	movaps	xmm0, xmmword ptr [rip] # 0xd8 <mag_inverse_Quatf_independent+0xd8>
		00000000000000d4:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      d8:      	mov	r10, rax
      db:      	nop	dword ptr [rax + rax]
      e0:      	movss	xmm1, dword ptr [rcx + r9 + 0x30]
      e7:      	movss	xmm2, dword ptr [rcx + r9 + 0x20]
      ee:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
      f1:      	movss	xmm3, dword ptr [rcx + r9 + 0x10]
      f8:      	movss	xmm1, dword ptr [rcx + r9]
      fe:      	unpcklps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0],xmm1[1],xmm3[1]
     101:      	movlhps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0]
     104:      	movss	xmm2, dword ptr [rcx + r9 + 0x4]
     10b:      	movss	xmm5, dword ptr [rcx + r9 + 0x8]
     112:      	movss	xmm3, dword ptr [rcx + r9 + 0xc]
     119:      	movss	xmm4, dword ptr [rcx + r9 + 0x34]
     120:      	movss	xmm6, dword ptr [rcx + r9 + 0x24]
     127:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
     12a:      	movss	xmm4, dword ptr [rcx + r9 + 0x14]
     131:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     134:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
     137:      	movss	xmm4, dword ptr [rcx + r9 + 0x38]
     13e:      	movss	xmm6, dword ptr [rcx + r9 + 0x28]
     145:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
     148:      	movss	xmm4, dword ptr [rcx + r9 + 0x18]
     14f:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     152:      	movlhps	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0]
     155:      	movaps	xmm4, xmm5
     158:      	xorps	xmm4, xmm0
     15b:      	movss	xmm6, dword ptr [rcx + r9 + 0x3c]
     162:      	movss	xmm7, dword ptr [rcx + r9 + 0x2c]
     169:      	unpcklps	xmm7, xmm6              # xmm7 = xmm7[0],xmm6[0],xmm7[1],xmm6[1]
     16c:      	movss	xmm6, dword ptr [rcx + r9 + 0x1c]
     173:      	unpcklps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0],xmm3[1],xmm6[1]
     176:      	movlhps	xmm3, xmm7              # xmm3 = xmm3[0],xmm7[0]
     179:      	movaps	xmm6, xmm1
     17c:      	mulps	xmm6, xmm1
     17f:      	movaps	xmm7, xmm2
     182:      	mulps	xmm7, xmm2
     185:      	addps	xmm7, xmm6
     188:      	mulps	xmm5, xmm5
     18b:      	addps	xmm5, xmm7
     18e:      	movaps	xmm6, xmm3
     191:      	mulps	xmm6, xmm3
     194:      	addps	xmm6, xmm5
     197:      	xorps	xmm1, xmm0
     19a:      	xorps	xmm2, xmm0
     19d:      	divps	xmm2, xmm6
     1a0:      	divps	xmm1, xmm6
     1a3:      	divps	xmm4, xmm6
     1a6:      	divps	xmm3, xmm6
     1a9:      	movaps	xmm5, xmm3
     1ac:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
     1af:      	movaps	xmm6, xmm1
     1b2:      	unpcklps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0],xmm6[1],xmm2[1]
     1b5:      	shufps	xmm6, xmm5, 0x24        # xmm6 = xmm6[0,1],xmm5[2,0]
     1b9:      	movaps	xmm5, xmm4
     1bc:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     1bf:      	movaps	xmm7, xmm2
     1c2:      	shufps	xmm7, xmm1, 0x11        # xmm7 = xmm7[1,0],xmm1[1,0]
     1c6:      	shufps	xmm7, xmm5, 0xe2        # xmm7 = xmm7[2,0],xmm5[2,3]
     1ca:      	movaps	xmm5, xmm3
     1cd:      	unpckhpd	xmm5, xmm4              # xmm5 = xmm5[1],xmm4[1]
     1d1:      	movaps	xmm8, xmm1
     1d5:      	unpckhps	xmm8, xmm2              # xmm8 = xmm8[2],xmm2[2],xmm8[3],xmm2[3]
     1d9:      	shufps	xmm8, xmm5, 0x24        # xmm8 = xmm8[0,1],xmm5[2,0]
     1de:      	unpckhps	xmm4, xmm3              # xmm4 = xmm4[2],xmm3[2],xmm4[3],xmm3[3]
     1e1:      	shufps	xmm2, xmm1, 0x33        # xmm2 = xmm2[3,0],xmm1[3,0]
     1e5:      	shufps	xmm2, xmm4, 0xe2        # xmm2 = xmm2[2,0],xmm4[2,3]
     1e9:      	movups	xmmword ptr [rdx + r9 + 0x30], xmm2
     1ef:      	movups	xmmword ptr [rdx + r9 + 0x20], xmm8
     1f5:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm7
     1fb:      	movups	xmmword ptr [rdx + r9], xmm6
     200:      	add	r9, 0x40
     204:      	add	r10, -0x4
     208:      	jne	0xe0 <mag_inverse_Quatf_independent+0xe0>
     20e:      	cmp	r8, rax
     211:      	je	0xb3 <mag_inverse_Quatf_independent+0xb3>
     217:      	jmp	0x48 <mag_inverse_Quatf_independent+0x48>

0000000000000000 <dex_slerp_static_nearnegative_Quatd_dependent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0xc0
       a:      	movapd	xmmword ptr [rsp + 0xb0], xmm15
      14:      	movapd	xmmword ptr [rsp + 0xa0], xmm14
      1e:      	movapd	xmmword ptr [rsp + 0x90], xmm13
      28:      	movapd	xmmword ptr [rsp + 0x80], xmm12
      32:      	movapd	xmmword ptr [rsp + 0x70], xmm11
      39:      	movapd	xmmword ptr [rsp + 0x60], xmm10
      40:      	movapd	xmmword ptr [rsp + 0x50], xmm9
      47:      	movapd	xmmword ptr [rsp + 0x40], xmm8
      4e:      	movapd	xmmword ptr [rsp + 0x30], xmm7
      54:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      5a:      	mov	rsi, rdx
      5d:      	test	r8, r8
      60:      	je	0x2a7 <dex_slerp_static_nearnegative_Quatd_dependent+0x2a7>
      66:      	mov	rdi, r8
      69:      	mov	rbx, rcx
      6c:      	add	rbx, 0x40
      70:      	movsd	xmm6, qword ptr [rip]   # 0x78 <dex_slerp_static_nearnegative_Quatd_dependent+0x78>
		0000000000000074:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      78:      	movsd	xmm3, qword ptr [rip]   # 0x80 <dex_slerp_static_nearnegative_Quatd_dependent+0x80>
		000000000000007c:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      80:      	movapd	xmm4, xmmword ptr [rip] # 0x88 <dex_slerp_static_nearnegative_Quatd_dependent+0x88>
		0000000000000084:  IMAGE_REL_AMD64_REL32	__xmm@80000000000000008000000000000000
      88:      	movsd	xmm5, qword ptr [rip]   # 0x90 <dex_slerp_static_nearnegative_Quatd_dependent+0x90>
		000000000000008c:  IMAGE_REL_AMD64_REL32	__real@bff0000000000000
      90:      	movsd	xmm8, qword ptr [rip]   # 0x99 <dex_slerp_static_nearnegative_Quatd_dependent+0x99>
		0000000000000095:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      99:      	movsd	xmm9, qword ptr [rip]   # 0xa2 <dex_slerp_static_nearnegative_Quatd_dependent+0xa2>
		000000000000009e:  IMAGE_REL_AMD64_REL32	__real@3feffbe76c8b4396
      a2:      	movsd	xmm11, qword ptr [rip]  # 0xab <dex_slerp_static_nearnegative_Quatd_dependent+0xab>
		00000000000000a7:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      ab:      	movapd	xmm13, xmmword ptr [rip] # 0xb4 <dex_slerp_static_nearnegative_Quatd_dependent+0xb4>
		00000000000000b0:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
      b4:      	jmp	0x13b <dex_slerp_static_nearnegative_Quatd_dependent+0x13b>
      b9:      	nop	dword ptr [rax]
      c0:      	subpd	xmm14, xmm15
      c5:      	subpd	xmm12, xmm10
      ca:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
      ce:      	mulpd	xmm14, xmm6
      d3:      	mulpd	xmm6, xmm12
      d8:      	addpd	xmm14, xmm15
      dd:      	addpd	xmm6, xmm10
      e2:      	movapd	xmm1, xmm14
      e7:      	mulpd	xmm1, xmm14
      ec:      	movapd	xmm0, xmm6
      f0:      	mulpd	xmm0, xmm6
      f4:      	addpd	xmm0, xmm1
      f8:      	movapd	xmm12, xmm6
      fd:      	movapd	xmm1, xmm0
     101:      	unpckhpd	xmm1, xmm0              # xmm1 = xmm1[1],xmm0[1]
     105:      	addsd	xmm1, xmm0
     109:      	sqrtsd	xmm1, xmm1
     10d:      	addsd	xmm1, xmm11
     112:      	movapd	xmm0, xmm8
     117:      	divsd	xmm0, xmm1
     11b:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
     11f:      	mulpd	xmm12, xmm0
     124:      	movapd	xmm6, xmm12
     129:      	andpd	xmm6, xmm13
     12e:      	add	rbx, 0x50
     132:      	dec	rdi
     135:      	je	0x2a0 <dex_slerp_static_nearnegative_Quatd_dependent+0x2a0>
     13b:      	mulsd	xmm6, xmm3
     13f:      	movapd	xmm12, xmmword ptr [rbx - 0x30]
     145:      	movapd	xmm14, xmmword ptr [rbx - 0x20]
     14b:      	movapd	xmm10, xmmword ptr [rbx - 0x10]
     151:      	movapd	xmm15, xmmword ptr [rbx]
     156:      	movapd	xmm1, xmm12
     15b:      	mulpd	xmm1, xmm10
     160:      	movapd	xmm0, xmm14
     165:      	mulpd	xmm0, xmm15
     16a:      	movapd	xmm2, xmm1
     16e:      	unpckhpd	xmm2, xmm1              # xmm2 = xmm2[1],xmm1[1]
     172:      	addsd	xmm2, xmm1
     176:      	addsd	xmm2, xmm0
     17a:      	unpckhpd	xmm0, xmm0              # xmm0 = xmm0[1,1]
     17e:      	addsd	xmm0, xmm2
     182:      	movapd	xmm1, xmm0
     186:      	xorpd	xmm1, xmm4
     18a:      	ucomisd	xmm1, xmm0
     18e:      	jbe	0x19a <dex_slerp_static_nearnegative_Quatd_dependent+0x19a>
     190:      	xorpd	xmm14, xmm4
     195:      	xorpd	xmm12, xmm4
     19a:      	addsd	xmm6, qword ptr [rbx - 0x40]
     19f:      	maxsd	xmm1, xmm0
     1a3:      	movapd	xmm0, xmm5
     1a7:      	maxsd	xmm0, xmm1
     1ab:      	movapd	xmm7, xmm8
     1b0:      	cmpltsd	xmm7, xmm1
     1b5:      	movapd	xmm1, xmm7
     1b9:      	andnpd	xmm1, xmm0
     1bd:      	andpd	xmm7, xmm8
     1c2:      	orpd	xmm7, xmm1
     1c6:      	ucomisd	xmm7, xmm9
     1cb:      	ja	0xc0 <dex_slerp_static_nearnegative_Quatd_dependent+0xc0>
     1d1:      	movapd	xmm0, xmm7
     1d5:      	movapd	xmm13, xmm4
     1da:      	movapd	xmm11, xmm5
     1df:      	call	0x1e4 <dex_slerp_static_nearnegative_Quatd_dependent+0x1e4>
		00000000000001e0:  IMAGE_REL_AMD64_REL32	acos
     1e4:      	movapd	xmm8, xmm0
     1e9:      	mulsd	xmm6, xmm0
     1ed:      	movapd	xmm0, xmm6
     1f1:      	call	0x1f6 <dex_slerp_static_nearnegative_Quatd_dependent+0x1f6>
		00000000000001f2:  IMAGE_REL_AMD64_REL32	sin
     1f6:      	movapd	xmm9, xmm0
     1fb:      	movapd	xmm0, xmm8
     200:      	call	0x205 <dex_slerp_static_nearnegative_Quatd_dependent+0x205>
		0000000000000201:  IMAGE_REL_AMD64_REL32	sin
     205:      	movapd	xmm8, xmm0
     20a:      	movapd	xmm0, xmm6
     20e:      	call	0x213 <dex_slerp_static_nearnegative_Quatd_dependent+0x213>
		000000000000020f:  IMAGE_REL_AMD64_REL32	cos
     213:      	movapd	xmm5, xmm11
     218:      	movsd	xmm11, qword ptr [rip]  # 0x221 <dex_slerp_static_nearnegative_Quatd_dependent+0x221>
		000000000000021d:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
     221:      	movapd	xmm4, xmm13
     226:      	movapd	xmm13, xmmword ptr [rip] # 0x22f <dex_slerp_static_nearnegative_Quatd_dependent+0x22f>
		000000000000022b:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
     22f:      	movsd	xmm3, qword ptr [rip]   # 0x237 <dex_slerp_static_nearnegative_Quatd_dependent+0x237>
		0000000000000233:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
     237:      	mulsd	xmm7, xmm9
     23c:      	divsd	xmm7, xmm8
     241:      	subsd	xmm0, xmm7
     245:      	divsd	xmm9, xmm8
     24a:      	movsd	xmm8, qword ptr [rip]   # 0x253 <dex_slerp_static_nearnegative_Quatd_dependent+0x253>
		000000000000024f:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     253:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
     257:      	mulpd	xmm15, xmm0
     25c:      	mulpd	xmm10, xmm0
     261:      	unpcklpd	xmm9, xmm9              # xmm9 = xmm9[0,0]
     266:      	mulpd	xmm14, xmm9
     26b:      	addpd	xmm14, xmm15
     270:      	mulpd	xmm12, xmm9
     275:      	movsd	xmm9, qword ptr [rip]   # 0x27e <dex_slerp_static_nearnegative_Quatd_dependent+0x27e>
		000000000000027a:  IMAGE_REL_AMD64_REL32	__real@3feffbe76c8b4396
     27e:      	addpd	xmm12, xmm10
     283:      	movapd	xmm1, xmm14
     288:      	mulpd	xmm1, xmm14
     28d:      	movapd	xmm0, xmm12
     292:      	mulpd	xmm0, xmm12
     297:      	addpd	xmm0, xmm1
     29b:      	jmp	0xfd <dex_slerp_static_nearnegative_Quatd_dependent+0xfd>
     2a0:      	mulpd	xmm14, xmm0
     2a5:      	jmp	0x2ba <dex_slerp_static_nearnegative_Quatd_dependent+0x2ba>
     2a7:      	xorpd	xmm12, xmm12
     2ac:      	xorpd	xmm14, xmm14
     2b1:      	movhpd	xmm14, qword ptr [rip]  # xmm14 = xmm14[0],mem[0]
                                                # 0x2ba <dex_slerp_static_nearnegative_Quatd_dependent+0x2ba>
		00000000000002b6:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     2ba:      	movapd	xmmword ptr [rsi], xmm12
     2bf:      	movapd	xmmword ptr [rsi + 0x10], xmm14
     2c5:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     2ca:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     2cf:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     2d5:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     2db:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     2e1:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     2e7:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     2f0:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     2f9:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     302:      	movaps	xmm15, xmmword ptr [rsp + 0xb0]
     30b:      	add	rsp, 0xc0
     312:      	pop	rbx
     313:      	pop	rdi
     314:      	pop	rsi
     315:      	ret

0000000000000000 <mag_slerp_static_nearnegative_Quatd_dependent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0xc0
       a:      	movapd	xmmword ptr [rsp + 0xb0], xmm15
      14:      	movapd	xmmword ptr [rsp + 0xa0], xmm14
      1e:      	movapd	xmmword ptr [rsp + 0x90], xmm13
      28:      	movapd	xmmword ptr [rsp + 0x80], xmm12
      32:      	movapd	xmmword ptr [rsp + 0x70], xmm11
      39:      	movapd	xmmword ptr [rsp + 0x60], xmm10
      40:      	movapd	xmmword ptr [rsp + 0x50], xmm9
      47:      	movapd	xmmword ptr [rsp + 0x40], xmm8
      4e:      	movapd	xmmword ptr [rsp + 0x30], xmm7
      54:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      5a:      	mov	rsi, rdx
      5d:      	test	r8, r8
      60:      	je	0x1de <mag_slerp_static_nearnegative_Quatd_dependent+0x1de>
      66:      	mov	rdi, r8
      69:      	mov	rbx, rcx
      6c:      	movsd	xmm6, qword ptr [rip]   # 0x74 <mag_slerp_static_nearnegative_Quatd_dependent+0x74>
		0000000000000070:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      74:      	movsd	xmm2, qword ptr [rip]   # 0x7c <mag_slerp_static_nearnegative_Quatd_dependent+0x7c>
		0000000000000078:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      7c:      	xorpd	xmm4, xmm4
      80:      	movapd	xmm15, xmmword ptr [rip] # 0x89 <mag_slerp_static_nearnegative_Quatd_dependent+0x89>
		0000000000000085:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
      89:      	movsd	xmm10, qword ptr [rip]  # 0x92 <mag_slerp_static_nearnegative_Quatd_dependent+0x92>
		000000000000008e:  IMAGE_REL_AMD64_REL32	__real@3fefffffffffffa6
      92:      	movsd	xmm12, qword ptr [rip]  # 0x9b <mag_slerp_static_nearnegative_Quatd_dependent+0x9b>
		0000000000000097:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      9b:      	jmp	0x12e <mag_slerp_static_nearnegative_Quatd_dependent+0x12e>
      a0:      	call	0xa5 <mag_slerp_static_nearnegative_Quatd_dependent+0xa5>
		00000000000000a1:  IMAGE_REL_AMD64_REL32	acos
      a5:      	movapd	xmm7, xmm0
      a9:      	movapd	xmm0, xmm12
      ae:      	subsd	xmm0, xmm6
      b2:      	mulsd	xmm0, xmm7
      b6:      	call	0xbb <mag_slerp_static_nearnegative_Quatd_dependent+0xbb>
		00000000000000b7:  IMAGE_REL_AMD64_REL32	sin
      bb:      	movapd	xmm8, xmm0
      c0:      	mulsd	xmm6, xmm7
      c4:      	movapd	xmm0, xmm6
      c8:      	call	0xcd <mag_slerp_static_nearnegative_Quatd_dependent+0xcd>
		00000000000000c9:  IMAGE_REL_AMD64_REL32	sin
      cd:      	unpcklpd	xmm8, xmm8              # xmm8 = xmm8[0,0]
      d2:      	mulpd	xmm11, xmm8
      d7:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
      db:      	mulpd	xmm14, xmm0
      e0:      	addpd	xmm14, xmm11
      e5:      	mulpd	xmm13, xmm8
      ea:      	mulpd	xmm9, xmm0
      ef:      	addpd	xmm9, xmm13
      f4:      	movapd	xmm0, xmm7
      f8:      	call	0xfd <mag_slerp_static_nearnegative_Quatd_dependent+0xfd>
		00000000000000f9:  IMAGE_REL_AMD64_REL32	sin
      fd:      	xorpd	xmm4, xmm4
     101:      	movsd	xmm2, qword ptr [rip]   # 0x109 <mag_slerp_static_nearnegative_Quatd_dependent+0x109>
		0000000000000105:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
     109:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
     10d:      	divpd	xmm14, xmm0
     112:      	divpd	xmm9, xmm0
     117:      	movapd	xmm6, xmm14
     11c:      	andpd	xmm6, xmm15
     121:      	add	rbx, 0x48
     125:      	dec	rdi
     128:      	je	0x1f1 <mag_slerp_static_nearnegative_Quatd_dependent+0x1f1>
     12e:      	movupd	xmm14, xmmword ptr [rbx + 0x8]
     134:      	movupd	xmm9, xmmword ptr [rbx + 0x18]
     13a:      	movupd	xmm11, xmmword ptr [rbx + 0x28]
     140:      	movupd	xmm13, xmmword ptr [rbx + 0x38]
     146:      	mulsd	xmm6, xmm2
     14a:      	movapd	xmm1, xmm14
     14f:      	mulpd	xmm1, xmm11
     154:      	movapd	xmm0, xmm1
     158:      	addsd	xmm0, xmm4
     15c:      	unpckhpd	xmm1, xmm1              # xmm1 = xmm1[1,1]
     160:      	addsd	xmm1, xmm0
     164:      	movapd	xmm0, xmm9
     169:      	mulpd	xmm0, xmm13
     16e:      	addsd	xmm1, xmm0
     172:      	unpckhpd	xmm0, xmm0              # xmm0 = xmm0[1,1]
     176:      	addsd	xmm0, xmm1
     17a:      	ucomisd	xmm4, xmm0
     17e:      	jbe	0x192 <mag_slerp_static_nearnegative_Quatd_dependent+0x192>
     180:      	movapd	xmm1, xmmword ptr [rip] # 0x188 <mag_slerp_static_nearnegative_Quatd_dependent+0x188>
		0000000000000184:  IMAGE_REL_AMD64_REL32	__xmm@80000000000000008000000000000000
     188:      	xorpd	xmm11, xmm1
     18d:      	xorpd	xmm13, xmm1
     192:      	addsd	xmm6, qword ptr [rbx]
     196:      	andpd	xmm0, xmm15
     19b:      	ucomisd	xmm0, xmm10
     1a0:      	jb	0xa0 <mag_slerp_static_nearnegative_Quatd_dependent+0xa0>
     1a6:      	movapd	xmm0, xmm12
     1ab:      	subsd	xmm0, xmm6
     1af:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
     1b3:      	mulpd	xmm11, xmm0
     1b8:      	mulpd	xmm0, xmm13
     1bd:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
     1c1:      	mulpd	xmm14, xmm6
     1c6:      	addpd	xmm14, xmm11
     1cb:      	mulpd	xmm6, xmm9
     1d0:      	addpd	xmm6, xmm0
     1d4:      	movapd	xmm9, xmm6
     1d9:      	jmp	0x117 <mag_slerp_static_nearnegative_Quatd_dependent+0x117>
     1de:      	xorpd	xmm14, xmm14
     1e3:      	xorpd	xmm9, xmm9
     1e8:      	movhpd	xmm9, qword ptr [rip]   # xmm9 = xmm9[0],mem[0]
                                                # 0x1f1 <mag_slerp_static_nearnegative_Quatd_dependent+0x1f1>
		00000000000001ed:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     1f1:      	movupd	xmmword ptr [rsi], xmm14
     1f6:      	movupd	xmmword ptr [rsi + 0x10], xmm9
     1fc:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     201:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     206:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     20c:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     212:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     218:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     21e:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     227:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     230:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     239:      	movaps	xmm15, xmmword ptr [rsp + 0xb0]
     242:      	add	rsp, 0xc0
     249:      	pop	rbx
     24a:      	pop	rdi
     24b:      	pop	rsi
     24c:      	ret

0000000000000000 <dex_slerp_static_transition_Quatf8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xc0
       e:      	mov	rax, qword ptr [rip]    # 0x15 <dex_slerp_static_transition_Quatf8_independent+0x15>
		0000000000000011:  IMAGE_REL_AMD64_REL32	__security_cookie
      15:      	xor	rax, rsp
      18:      	mov	qword ptr [rsp + 0xb8], rax
      20:      	test	r8, r8
      23:      	je	0xbb <dex_slerp_static_transition_Quatf8_independent+0xbb>
      29:      	mov	rsi, r8
      2c:      	mov	rdi, rdx
      2f:      	mov	rbx, rcx
      32:      	lea	r14, [rsp + 0xb7]
      3a:      	lea	r15, [rsp + 0x30]
      3f:      	nop
      40:      	lea	r9, [rbx + 0x20]
      44:      	lea	r8, [rbx + 0xa0]
      4b:      	mov	qword ptr [rsp + 0x20], rbx
      50:      	mov	rcx, r14
      53:      	mov	rdx, r15
      56:      	call	0x5b <dex_slerp_static_transition_Quatf8_independent+0x5b>
		0000000000000057:  IMAGE_REL_AMD64_REL32	??$?RV?$Quaternion@VVec8f@@@dex@@V01@VVec8f@@@<lambda_1>@?0??gfx@?$Fixture@Uslerp_static_transition_spec@quatbench@@M$07@quatbench@@SA@AEBV?$tuple@V?$Quaternion@VVec8f@@@dex@@V12@VVec8f@@@std@@@Z@QEBA?A?<auto>@@AEBV?$Quaternion@VVec8f@@@dex@@1AEBVVec8f@@@Z
      5b:      	movaps	xmm0, xmmword ptr [rsp + 0xa0]
      63:      	movaps	xmmword ptr [rdi + 0x70], xmm0
      67:      	movaps	xmm0, xmmword ptr [rsp + 0x90]
      6f:      	movaps	xmmword ptr [rdi + 0x60], xmm0
      73:      	movaps	xmm0, xmmword ptr [rsp + 0x80]
      7b:      	movaps	xmmword ptr [rdi + 0x50], xmm0
      7f:      	movaps	xmm0, xmmword ptr [rsp + 0x70]
      84:      	movaps	xmmword ptr [rdi + 0x40], xmm0
      88:      	movaps	xmm0, xmmword ptr [rsp + 0x30]
      8d:      	movaps	xmm1, xmmword ptr [rsp + 0x40]
      92:      	movaps	xmm2, xmmword ptr [rsp + 0x50]
      97:      	movaps	xmm3, xmmword ptr [rsp + 0x60]
      9c:      	movaps	xmmword ptr [rdi + 0x30], xmm3
      a0:      	movaps	xmmword ptr [rdi + 0x20], xmm2
      a4:      	movaps	xmmword ptr [rdi + 0x10], xmm1
      a8:      	movaps	xmmword ptr [rdi], xmm0
      ab:      	add	rbx, 0x120
      b2:      	sub	rdi, -0x80
      b6:      	dec	rsi
      b9:      	jne	0x40 <dex_slerp_static_transition_Quatf8_independent+0x40>
      bb:      	mov	rcx, qword ptr [rsp + 0xb8]
      c3:      	xor	rcx, rsp
      c6:      	cmp	rcx, qword ptr [rip]    # 0xcd <dex_slerp_static_transition_Quatf8_independent+0xcd>
		00000000000000c9:  IMAGE_REL_AMD64_REL32	__security_cookie
      cd:      	jne	0xde <dex_slerp_static_transition_Quatf8_independent+0xde>
      cf:      	add	rsp, 0xc0
      d6:      	pop	rbx
      d7:      	pop	rdi
      d8:      	pop	rsi
      d9:      	pop	r14
      db:      	pop	r15
      dd:      	ret
      de:      	call	0xe3 <dex_slerp_static_transition_Quatf8_independent+0xe3>
		00000000000000df:  IMAGE_REL_AMD64_REL32	__security_check_cookie
      e3:      	int3

0000000000000000 <mag_slerp_static_transition_Quatf8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbx
       b:      	sub	rsp, 0xb0
      12:      	movaps	xmmword ptr [rsp + 0xa0], xmm14
      1b:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      24:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      2d:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      33:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      39:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      3f:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      45:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      4a:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      4f:      	test	r8, r8
      52:      	je	0x1a9 <mag_slerp_static_transition_Quatf8_independent+0x1a9>
      58:      	mov	rsi, r8
      5b:      	mov	rdi, rdx
      5e:      	mov	rbx, rcx
      61:      	xor	r14d, r14d
      64:      	xorps	xmm9, xmm9
      68:      	movaps	xmm10, xmmword ptr [rip] # 0x70 <mag_slerp_static_transition_Quatf8_independent+0x70>
		000000000000006c:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      70:      	movaps	xmm11, xmmword ptr [rip] # 0x78 <mag_slerp_static_transition_Quatf8_independent+0x78>
		0000000000000074:  IMAGE_REL_AMD64_REL32	__xmm@7fffffff7fffffff7fffffff7fffffff
      78:      	movss	xmm12, dword ptr [rip]  # 0x81 <mag_slerp_static_transition_Quatf8_independent+0x81>
		000000000000007d:  IMAGE_REL_AMD64_REL32	__real@3f7fff58
      81:      	mov	r15, qword ptr [rip]    # 0x88 <mag_slerp_static_transition_Quatf8_independent+0x88>
		0000000000000084:  IMAGE_REL_AMD64_REL32	__imp_acosf
      88:      	movss	xmm13, dword ptr [rip]  # 0x91 <mag_slerp_static_transition_Quatf8_independent+0x91>
		000000000000008d:  IMAGE_REL_AMD64_REL32	__real@3f800000
      91:      	mov	r12, qword ptr [rip]    # 0x98 <mag_slerp_static_transition_Quatf8_independent+0x98>
		0000000000000094:  IMAGE_REL_AMD64_REL32	__imp_sinf
      98:      	jmp	0xb7 <mag_slerp_static_transition_Quatf8_independent+0xb7>
      9a:      	nop	word ptr [rax + rax]
      a0:      	inc	r14
      a3:      	add	rbx, 0x120
      aa:      	sub	rdi, -0x80
      ae:      	cmp	r14, rsi
      b1:      	je	0x1a9 <mag_slerp_static_transition_Quatf8_independent+0x1a9>
      b7:      	mov	r13d, 0x8
      bd:      	jmp	0x11c <mag_slerp_static_transition_Quatf8_independent+0x11c>
      bf:      	nop
      c0:      	call	r15
      c3:      	movaps	xmm7, xmm0
      c6:      	movaps	xmm0, xmm13
      ca:      	subss	xmm0, xmm6
      ce:      	mulss	xmm0, xmm7
      d2:      	call	r12
      d5:      	movaps	xmm8, xmm0
      d9:      	mulss	xmm6, xmm7
      dd:      	movaps	xmm0, xmm6
      e0:      	call	r12
      e3:      	movaps	xmm6, xmm0
      e6:      	shufps	xmm8, xmm8, 0x0         # xmm8 = xmm8[0,0,0,0]
      eb:      	mulps	xmm14, xmm8
      ef:      	movups	xmm0, xmmword ptr [rbx + 4*r13]
      f4:      	shufps	xmm6, xmm6, 0x0         # xmm6 = xmm6[0,0,0,0]
      f8:      	mulps	xmm6, xmm0
      fb:      	addps	xmm6, xmm14
      ff:      	movaps	xmm0, xmm7
     102:      	call	r12
     105:      	shufps	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
     109:      	divps	xmm6, xmm0
     10c:      	movups	xmmword ptr [rdi + 4*r13 - 0x20], xmm6
     112:      	add	r13, 0x4
     116:      	cmp	r13, 0x28
     11a:      	je	0xa0 <mag_slerp_static_transition_Quatf8_independent+0xa0>
     11c:      	movups	xmm1, xmmword ptr [rbx + 4*r13]
     121:      	movups	xmm14, xmmword ptr [rbx + 4*r13 + 0x80]
     12a:      	movaps	xmm0, xmm1
     12d:      	mulps	xmm0, xmm14
     131:      	movaps	xmm2, xmm0
     134:      	addss	xmm2, xmm9
     139:      	movaps	xmm3, xmm0
     13c:      	shufps	xmm3, xmm0, 0x55        # xmm3 = xmm3[1,1],xmm0[1,1]
     140:      	addss	xmm3, xmm2
     144:      	movaps	xmm2, xmm0
     147:      	unpckhpd	xmm2, xmm0              # xmm2 = xmm2[1],xmm0[1]
     14b:      	addss	xmm2, xmm3
     14f:      	shufps	xmm0, xmm0, 0xff        # xmm0 = xmm0[3,3,3,3]
     153:      	addss	xmm0, xmm2
     157:      	ucomiss	xmm9, xmm0
     15b:      	jbe	0x161 <mag_slerp_static_transition_Quatf8_independent+0x161>
     15d:      	xorps	xmm14, xmm10
     161:      	movss	xmm6, dword ptr [rbx + r13 - 0x8]
     168:      	andps	xmm0, xmm11
     16c:      	ucomiss	xmm0, xmm12
     170:      	jb	0xc0 <mag_slerp_static_transition_Quatf8_independent+0xc0>
     176:      	movaps	xmm0, xmm13
     17a:      	subss	xmm0, xmm6
     17e:      	shufps	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
     182:      	mulps	xmm0, xmm14
     186:      	shufps	xmm6, xmm6, 0x0         # xmm6 = xmm6[0,0,0,0]
     18a:      	mulps	xmm6, xmm1
     18d:      	addps	xmm6, xmm0
     190:      	movups	xmmword ptr [rdi + 4*r13 - 0x20], xmm6
     196:      	add	r13, 0x4
     19a:      	cmp	r13, 0x28
     19e:      	jne	0x11c <mag_slerp_static_transition_Quatf8_independent+0x11c>
     1a4:      	jmp	0xa0 <mag_slerp_static_transition_Quatf8_independent+0xa0>
     1a9:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     1ae:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     1b3:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     1b9:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     1bf:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     1c5:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     1cb:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     1d4:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     1dd:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     1e6:      	add	rsp, 0xb0
     1ed:      	pop	rbx
     1ee:      	pop	rdi
     1ef:      	pop	rsi
     1f0:      	pop	r12
     1f2:      	pop	r13
     1f4:      	pop	r14
     1f6:      	pop	r15
     1f8:      	ret

0000000000000000 <dex_ctor_copy_Quatd8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x128
      10:      	test	r8, r8
      13:      	je	0x128 <dex_ctor_copy_Quatd8_independent+0x128>
      19:      	mov	rsi, r8
      1c:      	mov	rdi, rdx
      1f:      	mov	rbx, rcx
      22:      	lea	r15, [rsp + 0x60]
      27:      	add	rbx, 0xc0
      2e:      	xor	r12d, r12d
      31:      	lea	r14, [rsp + 0x20]
      36:      	nop	word ptr cs:[rax + rax]
      40:      	movaps	xmm0, xmmword ptr [rbx + r12 - 0xc0]
      49:      	movaps	xmm1, xmmword ptr [rbx + r12 - 0xb0]
      52:      	movaps	xmm2, xmmword ptr [rbx + r12 - 0xa0]
      5b:      	movaps	xmm3, xmmword ptr [rbx + r12 - 0x90]
      64:      	movaps	xmmword ptr [rsp + 0x50], xmm3
      69:      	movaps	xmmword ptr [rsp + 0x40], xmm2
      6e:      	movaps	xmmword ptr [rsp + 0x30], xmm1
      73:      	movaps	xmmword ptr [rsp + 0x20], xmm0
      78:      	movaps	xmm0, xmmword ptr [rbx + r12 - 0x80]
      7e:      	movaps	xmm1, xmmword ptr [rbx + r12 - 0x70]
      84:      	movaps	xmm2, xmmword ptr [rbx + r12 - 0x60]
      8a:      	movaps	xmm3, xmmword ptr [rbx + r12 - 0x50]
      90:      	movaps	xmmword ptr [r15 + 0x30], xmm3
      95:      	movaps	xmmword ptr [r15 + 0x20], xmm2
      9a:      	movaps	xmmword ptr [r15 + 0x10], xmm1
      9f:      	movaps	xmmword ptr [r15], xmm0
      a3:      	movaps	xmm0, xmmword ptr [rbx + r12 - 0x40]
      a9:      	movaps	xmm1, xmmword ptr [rbx + r12 - 0x30]
      af:      	movaps	xmm2, xmmword ptr [rbx + r12 - 0x20]
      b5:      	movaps	xmm3, xmmword ptr [rbx + r12 - 0x10]
      bb:      	movaps	xmmword ptr [r15 + 0x70], xmm3
      c0:      	movaps	xmmword ptr [r15 + 0x60], xmm2
      c5:      	movaps	xmmword ptr [r15 + 0x50], xmm1
      ca:      	movaps	xmmword ptr [r15 + 0x40], xmm0
      cf:      	movaps	xmm0, xmmword ptr [rbx + r12]
      d4:      	movaps	xmm1, xmmword ptr [rbx + r12 + 0x10]
      da:      	movaps	xmm2, xmmword ptr [rbx + r12 + 0x20]
      e0:      	movaps	xmm3, xmmword ptr [rbx + r12 + 0x30]
      e6:      	movaps	xmmword ptr [r15 + 0xb0], xmm3
      ee:      	movaps	xmmword ptr [r15 + 0xa0], xmm2
      f6:      	movaps	xmmword ptr [r15 + 0x90], xmm1
      fe:      	movaps	xmmword ptr [r15 + 0x80], xmm0
     106:      	lea	rcx, [rdi + r12]
     10a:      	mov	r8d, 0x100
     110:      	mov	rdx, r14
     113:      	call	0x118 <dex_ctor_copy_Quatd8_independent+0x118>
		0000000000000114:  IMAGE_REL_AMD64_REL32	memcpy
     118:      	add	r12, 0x100
     11f:      	dec	rsi
     122:      	jne	0x40 <dex_ctor_copy_Quatd8_independent+0x40>
     128:      	add	rsp, 0x128
     12f:      	pop	rbx
     130:      	pop	rdi
     131:      	pop	rsi
     132:      	pop	r12
     134:      	pop	r14
     136:      	pop	r15
     138:      	ret

0000000000000000 <mag_ctor_copy_Quatd8_independent>:
       0:      	test	r8, r8
       3:      	je	0x322 <mag_ctor_copy_Quatd8_independent+0x322>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <mag_ctor_copy_Quatd8_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x246 <mag_ctor_copy_Quatd8_independent+0x246>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0x1e0
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x1e0]
      39:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x1d0]
      42:      	movups	xmmword ptr [rdx + r10 - 0x1d0], xmm1
      4b:      	movups	xmmword ptr [rdx + r10 - 0x1e0], xmm0
      54:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x1c0]
      5d:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x1b0]
      66:      	movups	xmmword ptr [rdx + r10 - 0x1b0], xmm1
      6f:      	movups	xmmword ptr [rdx + r10 - 0x1c0], xmm0
      78:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x1a0]
      81:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x190]
      8a:      	movups	xmmword ptr [rdx + r10 - 0x190], xmm1
      93:      	movups	xmmword ptr [rdx + r10 - 0x1a0], xmm0
      9c:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x180]
      a5:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x170]
      ae:      	movups	xmmword ptr [rdx + r10 - 0x170], xmm1
      b7:      	movups	xmmword ptr [rdx + r10 - 0x180], xmm0
      c0:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x160]
      c9:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x150]
      d2:      	movups	xmmword ptr [rdx + r10 - 0x150], xmm1
      db:      	movups	xmmword ptr [rdx + r10 - 0x160], xmm0
      e4:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x140]
      ed:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x130]
      f6:      	movups	xmmword ptr [rdx + r10 - 0x130], xmm1
      ff:      	movups	xmmword ptr [rdx + r10 - 0x140], xmm0
     108:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x120]
     111:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x110]
     11a:      	movups	xmmword ptr [rdx + r10 - 0x110], xmm1
     123:      	movups	xmmword ptr [rdx + r10 - 0x120], xmm0
     12c:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x100]
     135:      	movups	xmm1, xmmword ptr [rcx + r10 - 0xf0]
     13e:      	movups	xmmword ptr [rdx + r10 - 0xf0], xmm1
     147:      	movups	xmmword ptr [rdx + r10 - 0x100], xmm0
     150:      	movups	xmm0, xmmword ptr [rcx + r10 - 0xe0]
     159:      	movups	xmm1, xmmword ptr [rcx + r10 - 0xd0]
     162:      	movups	xmmword ptr [rdx + r10 - 0xd0], xmm1
     16b:      	movups	xmmword ptr [rdx + r10 - 0xe0], xmm0
     174:      	movups	xmm0, xmmword ptr [rcx + r10 - 0xc0]
     17d:      	movups	xmm1, xmmword ptr [rcx + r10 - 0xb0]
     186:      	movups	xmmword ptr [rdx + r10 - 0xb0], xmm1
     18f:      	movups	xmmword ptr [rdx + r10 - 0xc0], xmm0
     198:      	movups	xmm0, xmmword ptr [rcx + r10 - 0xa0]
     1a1:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x90]
     1aa:      	movups	xmmword ptr [rdx + r10 - 0x90], xmm1
     1b3:      	movups	xmmword ptr [rdx + r10 - 0xa0], xmm0
     1bc:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x80]
     1c2:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x70]
     1c8:      	movups	xmmword ptr [rdx + r10 - 0x70], xmm1
     1ce:      	movups	xmmword ptr [rdx + r10 - 0x80], xmm0
     1d4:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x60]
     1da:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x50]
     1e0:      	movups	xmmword ptr [rdx + r10 - 0x50], xmm1
     1e6:      	movups	xmmword ptr [rdx + r10 - 0x60], xmm0
     1ec:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x40]
     1f2:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x30]
     1f8:      	movups	xmmword ptr [rdx + r10 - 0x30], xmm1
     1fe:      	movups	xmmword ptr [rdx + r10 - 0x40], xmm0
     204:      	movups	xmm0, xmmword ptr [rcx + r10 - 0x20]
     20a:      	movups	xmm1, xmmword ptr [rcx + r10 - 0x10]
     210:      	movups	xmmword ptr [rdx + r10 - 0x10], xmm1
     216:      	movups	xmmword ptr [rdx + r10 - 0x20], xmm0
     21c:      	movups	xmm0, xmmword ptr [rcx + r10]
     221:      	movups	xmm1, xmmword ptr [rcx + r10 + 0x10]
     227:      	movups	xmmword ptr [rdx + r10 + 0x10], xmm1
     22d:      	movups	xmmword ptr [rdx + r10], xmm0
     232:      	add	rax, 0x2
     236:      	add	r10, 0x200
     23d:      	cmp	r9, rax
     240:      	jne	0x30 <mag_ctor_copy_Quatd8_independent+0x30>
     246:      	test	r8b, 0x1
     24a:      	je	0x322 <mag_ctor_copy_Quatd8_independent+0x322>
     250:      	shl	rax, 0x8
     254:      	movups	xmm0, xmmword ptr [rcx + rax]
     258:      	movups	xmm1, xmmword ptr [rcx + rax + 0x10]
     25d:      	movups	xmmword ptr [rdx + rax + 0x10], xmm1
     262:      	movups	xmmword ptr [rdx + rax], xmm0
     266:      	movups	xmm0, xmmword ptr [rcx + rax + 0x20]
     26b:      	movups	xmm1, xmmword ptr [rcx + rax + 0x30]
     270:      	movups	xmmword ptr [rdx + rax + 0x30], xmm1
     275:      	movups	xmmword ptr [rdx + rax + 0x20], xmm0
     27a:      	movups	xmm0, xmmword ptr [rcx + rax + 0x40]
     27f:      	movups	xmm1, xmmword ptr [rcx + rax + 0x50]
     284:      	movups	xmmword ptr [rdx + rax + 0x50], xmm1
     289:      	movups	xmmword ptr [rdx + rax + 0x40], xmm0
     28e:      	movups	xmm0, xmmword ptr [rcx + rax + 0x60]
     293:      	movups	xmm1, xmmword ptr [rcx + rax + 0x70]
     298:      	movups	xmmword ptr [rdx + rax + 0x70], xmm1
     29d:      	movups	xmmword ptr [rdx + rax + 0x60], xmm0
     2a2:      	movups	xmm0, xmmword ptr [rcx + rax + 0x80]
     2aa:      	movups	xmm1, xmmword ptr [rcx + rax + 0x90]
     2b2:      	movups	xmmword ptr [rdx + rax + 0x90], xmm1
     2ba:      	movups	xmmword ptr [rdx + rax + 0x80], xmm0
     2c2:      	movups	xmm0, xmmword ptr [rcx + rax + 0xa0]
     2ca:      	movups	xmm1, xmmword ptr [rcx + rax + 0xb0]
     2d2:      	movups	xmmword ptr [rdx + rax + 0xb0], xmm1
     2da:      	movups	xmmword ptr [rdx + rax + 0xa0], xmm0
     2e2:      	movups	xmm0, xmmword ptr [rcx + rax + 0xc0]
     2ea:      	movups	xmm1, xmmword ptr [rcx + rax + 0xd0]
     2f2:      	movups	xmmword ptr [rdx + rax + 0xd0], xmm1
     2fa:      	movups	xmmword ptr [rdx + rax + 0xc0], xmm0
     302:      	movups	xmm0, xmmword ptr [rcx + rax + 0xe0]
     30a:      	movups	xmm1, xmmword ptr [rcx + rax + 0xf0]
     312:      	movups	xmmword ptr [rdx + rax + 0xf0], xmm1
     31a:      	movups	xmmword ptr [rdx + rax + 0xe0], xmm0
     322:      	ret

0000000000000000 <dex_normalize_Quatf16_independent>:
       0:      	sub	rsp, 0x138
       7:      	movaps	xmmword ptr [rsp + 0x120], xmm15
      10:      	movaps	xmmword ptr [rsp + 0x110], xmm14
      19:      	movaps	xmmword ptr [rsp + 0x100], xmm13
      22:      	movaps	xmmword ptr [rsp + 0xf0], xmm12
      2b:      	movaps	xmmword ptr [rsp + 0xe0], xmm11
      34:      	movaps	xmmword ptr [rsp + 0xd0], xmm10
      3d:      	movaps	xmmword ptr [rsp + 0xc0], xmm9
      46:      	movaps	xmmword ptr [rsp + 0xb0], xmm8
      4f:      	movaps	xmmword ptr [rsp + 0xa0], xmm7
      57:      	movaps	xmmword ptr [rsp + 0x90], xmm6
      5f:      	test	r8, r8
      62:      	je	0x2b7 <dex_normalize_Quatf16_independent+0x2b7>
      68:      	mov	eax, 0xf0
      6d:      	nop	dword ptr [rax]
      70:      	movaps	xmm13, xmmword ptr [rcx + rax - 0xe0]
      79:      	movaps	xmmword ptr [rsp + 0x30], xmm13
      7f:      	movaps	xmm12, xmmword ptr [rcx + rax - 0xd0]
      88:      	movaps	xmm11, xmmword ptr [rcx + rax - 0xc0]
      91:      	movaps	xmm6, xmmword ptr [rcx + rax - 0xa0]
      99:      	movaps	xmmword ptr [rsp + 0x40], xmm6
      9e:      	movaps	xmm8, xmmword ptr [rcx + rax - 0x90]
      a7:      	movaps	xmmword ptr [rsp + 0x60], xmm8
      ad:      	movaps	xmm3, xmmword ptr [rcx + rax - 0x80]
      b2:      	movaps	xmmword ptr [rsp + 0x50], xmm3
      b7:      	movaps	xmm5, xmmword ptr [rcx + rax - 0x60]
      bc:      	movaps	xmmword ptr [rsp + 0x20], xmm5
      c1:      	movaps	xmm9, xmmword ptr [rcx + rax - 0x50]
      c7:      	movaps	xmm4, xmmword ptr [rcx + rax - 0x40]
      cc:      	movaps	xmm7, xmmword ptr [rcx + rax - 0x20]
      d1:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      d6:      	movaps	xmm2, xmmword ptr [rcx + rax - 0x10]
      db:      	movaps	xmmword ptr [rsp + 0x80], xmm2
      e3:      	movaps	xmm0, xmmword ptr [rcx + rax]
      e7:      	movaps	xmmword ptr [rsp + 0x70], xmm0
      ec:      	mulps	xmm0, xmm0
      ef:      	mulps	xmm2, xmm2
      f2:      	mulps	xmm3, xmm3
      f5:      	movaps	xmm1, xmm11
      f9:      	mulps	xmm1, xmm11
      fd:      	addps	xmm1, xmm3
     100:      	movaps	xmm3, xmm4
     103:      	movaps	xmm10, xmm4
     107:      	mulps	xmm3, xmm4
     10a:      	addps	xmm1, xmm3
     10d:      	movaps	xmm3, xmm8
     111:      	mulps	xmm3, xmm8
     115:      	addps	xmm1, xmm0
     118:      	movaps	xmm0, xmm12
     11c:      	movaps	xmm8, xmm12
     120:      	mulps	xmm0, xmm12
     124:      	addps	xmm0, xmm3
     127:      	movaps	xmm3, xmm9
     12b:      	mulps	xmm3, xmm9
     12f:      	addps	xmm0, xmm3
     132:      	movaps	xmm3, xmm6
     135:      	mulps	xmm3, xmm6
     138:      	addps	xmm0, xmm2
     13b:      	mulps	xmm13, xmm13
     13f:      	addps	xmm13, xmm3
     143:      	movaps	xmm2, xmm5
     146:      	mulps	xmm2, xmm5
     149:      	addps	xmm13, xmm2
     14d:      	movaps	xmm2, xmm7
     150:      	mulps	xmm2, xmm7
     153:      	addps	xmm13, xmm2
     157:      	movaps	xmm14, xmmword ptr [rcx + rax - 0xb0]
     160:      	movaps	xmm2, xmm14
     164:      	mulps	xmm2, xmm14
     168:      	movaps	xmm12, xmmword ptr [rcx + rax - 0xf0]
     171:      	movaps	xmm4, xmm12
     175:      	mulps	xmm4, xmm12
     179:      	addps	xmm4, xmm2
     17c:      	movaps	xmm15, xmmword ptr [rcx + rax - 0x70]
     182:      	movaps	xmm2, xmm15
     186:      	mulps	xmm2, xmm15
     18a:      	addps	xmm4, xmm2
     18d:      	movaps	xmm2, xmmword ptr [rcx + rax - 0x30]
     192:      	movaps	xmmword ptr [rsp], xmm2
     196:      	mulps	xmm2, xmm2
     199:      	addps	xmm4, xmm2
     19c:      	sqrtps	xmm1, xmm1
     19f:      	movaps	xmm6, xmmword ptr [rip] # 0x1a6 <dex_normalize_Quatf16_independent+0x1a6>
		00000000000001a2:  IMAGE_REL_AMD64_REL32	__xmm@34000000340000003400000034000000
     1a6:      	addps	xmm1, xmm6
     1a9:      	movaps	xmm5, xmmword ptr [rip] # 0x1b0 <dex_normalize_Quatf16_independent+0x1b0>
		00000000000001ac:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
     1b0:      	movaps	xmm3, xmm5
     1b3:      	divps	xmm3, xmm1
     1b6:      	sqrtps	xmm0, xmm0
     1b9:      	addps	xmm0, xmm6
     1bc:      	movaps	xmm2, xmm5
     1bf:      	divps	xmm2, xmm0
     1c2:      	sqrtps	xmm0, xmm13
     1c6:      	addps	xmm0, xmm6
     1c9:      	movaps	xmm1, xmm5
     1cc:      	divps	xmm1, xmm0
     1cf:      	sqrtps	xmm4, xmm4
     1d2:      	addps	xmm4, xmm6
     1d5:      	movaps	xmm0, xmm5
     1d8:      	divps	xmm0, xmm4
     1db:      	mulps	xmm11, xmm3
     1df:      	movaps	xmm13, xmmword ptr [rsp + 0x50]
     1e5:      	mulps	xmm13, xmm3
     1e9:      	mulps	xmm10, xmm3
     1ed:      	mulps	xmm3, xmmword ptr [rsp + 0x70]
     1f2:      	movaps	xmm7, xmm8
     1f6:      	mulps	xmm7, xmm2
     1f9:      	movaps	xmm8, xmmword ptr [rsp + 0x60]
     1ff:      	mulps	xmm8, xmm2
     203:      	mulps	xmm9, xmm2
     207:      	mulps	xmm2, xmmword ptr [rsp + 0x80]
     20f:      	movaps	xmm4, xmmword ptr [rsp + 0x30]
     214:      	mulps	xmm4, xmm1
     217:      	movaps	xmm6, xmmword ptr [rsp + 0x40]
     21c:      	mulps	xmm6, xmm1
     21f:      	movaps	xmm5, xmmword ptr [rsp + 0x20]
     224:      	mulps	xmm5, xmm1
     227:      	mulps	xmm1, xmmword ptr [rsp + 0x10]
     22c:      	mulps	xmm12, xmm0
     230:      	mulps	xmm14, xmm0
     234:      	mulps	xmm15, xmm0
     238:      	mulps	xmm0, xmmword ptr [rsp]
     23c:      	movaps	xmmword ptr [rdx + rax - 0xf0], xmm12
     245:      	movaps	xmmword ptr [rdx + rax - 0xe0], xmm4
     24d:      	movaps	xmmword ptr [rdx + rax - 0xd0], xmm7
     255:      	movaps	xmmword ptr [rdx + rax - 0xc0], xmm11
     25e:      	movaps	xmmword ptr [rdx + rax - 0xb0], xmm14
     267:      	movaps	xmmword ptr [rdx + rax - 0xa0], xmm6
     26f:      	movaps	xmmword ptr [rdx + rax - 0x90], xmm8
     278:      	movaps	xmmword ptr [rdx + rax - 0x80], xmm13
     27e:      	movaps	xmmword ptr [rdx + rax - 0x70], xmm15
     284:      	movaps	xmmword ptr [rdx + rax - 0x60], xmm5
     289:      	movaps	xmmword ptr [rdx + rax - 0x50], xmm9
     28f:      	movaps	xmmword ptr [rdx + rax - 0x40], xmm10
     295:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm0
     29a:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm1
     29f:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm2
     2a4:      	movaps	xmmword ptr [rdx + rax], xmm3
     2a8:      	add	rax, 0x100
     2ae:      	dec	r8
     2b1:      	jne	0x70 <dex_normalize_Quatf16_independent+0x70>
     2b7:      	movaps	xmm6, xmmword ptr [rsp + 0x90]
     2bf:      	movaps	xmm7, xmmword ptr [rsp + 0xa0]
     2c7:      	movaps	xmm8, xmmword ptr [rsp + 0xb0]
     2d0:      	movaps	xmm9, xmmword ptr [rsp + 0xc0]
     2d9:      	movaps	xmm10, xmmword ptr [rsp + 0xd0]
     2e2:      	movaps	xmm11, xmmword ptr [rsp + 0xe0]
     2eb:      	movaps	xmm12, xmmword ptr [rsp + 0xf0]
     2f4:      	movaps	xmm13, xmmword ptr [rsp + 0x100]
     2fd:      	movaps	xmm14, xmmword ptr [rsp + 0x110]
     306:      	movaps	xmm15, xmmword ptr [rsp + 0x120]
     30f:      	add	rsp, 0x138
     316:      	ret

0000000000000000 <mag_normalize_Quatf16_independent>:
       0:      	sub	rsp, 0x28
       4:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       9:      	movaps	xmmword ptr [rsp], xmm6
       d:      	test	r8, r8
      10:      	je	0x92b <mag_normalize_Quatf16_independent+0x92b>
      16:      	mov	rax, r8
      19:      	shl	rax, 0x8
      1d:      	lea	r9, [rdx + rax]
      21:      	add	rax, rcx
      24:      	cmp	rdx, rax
      27:      	setb	r10b
      2b:      	cmp	rcx, r9
      2e:      	setb	al
      31:      	and	al, r10b
      34:      	mov	r9d, 0xf0
      3a:      	jmp	0x448 <mag_normalize_Quatf16_independent+0x448>
      3f:      	nop
      40:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xf0]
      49:      	movaps	xmm1, xmm0
      4c:      	mulps	xmm1, xmm0
      4f:      	movaps	xmm2, xmm1
      52:      	movaps	xmm3, xmm1
      55:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      59:      	addss	xmm3, xmm1
      5d:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      61:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      64:      	addss	xmm3, xmm2
      68:      	addss	xmm3, xmm1
      6c:      	xorps	xmm1, xmm1
      6f:      	sqrtss	xmm1, xmm3
      73:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      77:      	divps	xmm0, xmm1
      7a:      	movups	xmmword ptr [rdx + r9 - 0xf0], xmm0
      83:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xe0]
      8c:      	movaps	xmm1, xmm0
      8f:      	mulps	xmm1, xmm0
      92:      	movaps	xmm2, xmm1
      95:      	movaps	xmm3, xmm1
      98:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      9c:      	addss	xmm3, xmm1
      a0:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      a4:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      a7:      	addss	xmm3, xmm2
      ab:      	addss	xmm3, xmm1
      af:      	xorps	xmm1, xmm1
      b2:      	sqrtss	xmm1, xmm3
      b6:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      ba:      	divps	xmm0, xmm1
      bd:      	movups	xmmword ptr [rdx + r9 - 0xe0], xmm0
      c6:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xd0]
      cf:      	movaps	xmm1, xmm0
      d2:      	mulps	xmm1, xmm0
      d5:      	movaps	xmm2, xmm1
      d8:      	movaps	xmm3, xmm1
      db:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      df:      	addss	xmm3, xmm1
      e3:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      e7:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      ea:      	addss	xmm3, xmm2
      ee:      	addss	xmm3, xmm1
      f2:      	xorps	xmm1, xmm1
      f5:      	sqrtss	xmm1, xmm3
      f9:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      fd:      	divps	xmm0, xmm1
     100:      	movups	xmmword ptr [rdx + r9 - 0xd0], xmm0
     109:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xc0]
     112:      	movaps	xmm1, xmm0
     115:      	mulps	xmm1, xmm0
     118:      	movaps	xmm2, xmm1
     11b:      	movaps	xmm3, xmm1
     11e:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     122:      	addss	xmm3, xmm1
     126:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     12a:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     12d:      	addss	xmm3, xmm2
     131:      	addss	xmm3, xmm1
     135:      	xorps	xmm1, xmm1
     138:      	sqrtss	xmm1, xmm3
     13c:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     140:      	divps	xmm0, xmm1
     143:      	movups	xmmword ptr [rdx + r9 - 0xc0], xmm0
     14c:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xb0]
     155:      	movaps	xmm1, xmm0
     158:      	mulps	xmm1, xmm0
     15b:      	movaps	xmm2, xmm1
     15e:      	movaps	xmm3, xmm1
     161:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     165:      	addss	xmm3, xmm1
     169:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     16d:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     170:      	addss	xmm3, xmm2
     174:      	addss	xmm3, xmm1
     178:      	xorps	xmm1, xmm1
     17b:      	sqrtss	xmm1, xmm3
     17f:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     183:      	divps	xmm0, xmm1
     186:      	movups	xmmword ptr [rdx + r9 - 0xb0], xmm0
     18f:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xa0]
     198:      	movaps	xmm1, xmm0
     19b:      	mulps	xmm1, xmm0
     19e:      	movaps	xmm2, xmm1
     1a1:      	movaps	xmm3, xmm1
     1a4:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     1a8:      	addss	xmm3, xmm1
     1ac:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     1b0:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     1b3:      	addss	xmm3, xmm2
     1b7:      	addss	xmm3, xmm1
     1bb:      	xorps	xmm1, xmm1
     1be:      	sqrtss	xmm1, xmm3
     1c2:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     1c6:      	divps	xmm0, xmm1
     1c9:      	movups	xmmword ptr [rdx + r9 - 0xa0], xmm0
     1d2:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x90]
     1db:      	movaps	xmm1, xmm0
     1de:      	mulps	xmm1, xmm0
     1e1:      	movaps	xmm2, xmm1
     1e4:      	movaps	xmm3, xmm1
     1e7:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     1eb:      	addss	xmm3, xmm1
     1ef:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     1f3:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     1f6:      	addss	xmm3, xmm2
     1fa:      	addss	xmm3, xmm1
     1fe:      	xorps	xmm1, xmm1
     201:      	sqrtss	xmm1, xmm3
     205:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     209:      	divps	xmm0, xmm1
     20c:      	movups	xmmword ptr [rdx + r9 - 0x90], xmm0
     215:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x80]
     21b:      	movaps	xmm1, xmm0
     21e:      	mulps	xmm1, xmm0
     221:      	movaps	xmm2, xmm1
     224:      	movaps	xmm3, xmm1
     227:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     22b:      	addss	xmm3, xmm1
     22f:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     233:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     236:      	addss	xmm3, xmm2
     23a:      	addss	xmm3, xmm1
     23e:      	xorps	xmm1, xmm1
     241:      	sqrtss	xmm1, xmm3
     245:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     249:      	divps	xmm0, xmm1
     24c:      	movups	xmmword ptr [rdx + r9 - 0x80], xmm0
     252:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x70]
     258:      	movaps	xmm1, xmm0
     25b:      	mulps	xmm1, xmm0
     25e:      	movaps	xmm2, xmm1
     261:      	movaps	xmm3, xmm1
     264:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     268:      	addss	xmm3, xmm1
     26c:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     270:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     273:      	addss	xmm3, xmm2
     277:      	addss	xmm3, xmm1
     27b:      	xorps	xmm1, xmm1
     27e:      	sqrtss	xmm1, xmm3
     282:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     286:      	divps	xmm0, xmm1
     289:      	movups	xmmword ptr [rdx + r9 - 0x70], xmm0
     28f:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x60]
     295:      	movaps	xmm1, xmm0
     298:      	mulps	xmm1, xmm0
     29b:      	movaps	xmm2, xmm1
     29e:      	movaps	xmm3, xmm1
     2a1:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     2a5:      	addss	xmm3, xmm1
     2a9:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     2ad:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     2b0:      	addss	xmm3, xmm2
     2b4:      	addss	xmm3, xmm1
     2b8:      	xorps	xmm1, xmm1
     2bb:      	sqrtss	xmm1, xmm3
     2bf:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     2c3:      	divps	xmm0, xmm1
     2c6:      	movups	xmmword ptr [rdx + r9 - 0x60], xmm0
     2cc:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x50]
     2d2:      	movaps	xmm1, xmm0
     2d5:      	mulps	xmm1, xmm0
     2d8:      	movaps	xmm2, xmm1
     2db:      	movaps	xmm3, xmm1
     2de:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     2e2:      	addss	xmm3, xmm1
     2e6:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     2ea:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     2ed:      	addss	xmm3, xmm2
     2f1:      	addss	xmm3, xmm1
     2f5:      	xorps	xmm1, xmm1
     2f8:      	sqrtss	xmm1, xmm3
     2fc:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     300:      	divps	xmm0, xmm1
     303:      	movups	xmmword ptr [rdx + r9 - 0x50], xmm0
     309:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x40]
     30f:      	movaps	xmm1, xmm0
     312:      	mulps	xmm1, xmm0
     315:      	movaps	xmm2, xmm1
     318:      	movaps	xmm3, xmm1
     31b:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     31f:      	addss	xmm3, xmm1
     323:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     327:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     32a:      	addss	xmm3, xmm2
     32e:      	addss	xmm3, xmm1
     332:      	xorps	xmm1, xmm1
     335:      	sqrtss	xmm1, xmm3
     339:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     33d:      	divps	xmm0, xmm1
     340:      	movups	xmmword ptr [rdx + r9 - 0x40], xmm0
     346:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x30]
     34c:      	movaps	xmm1, xmm0
     34f:      	mulps	xmm1, xmm0
     352:      	movaps	xmm2, xmm1
     355:      	movaps	xmm3, xmm1
     358:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     35c:      	addss	xmm3, xmm1
     360:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     364:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     367:      	addss	xmm3, xmm2
     36b:      	addss	xmm3, xmm1
     36f:      	xorps	xmm1, xmm1
     372:      	sqrtss	xmm1, xmm3
     376:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     37a:      	divps	xmm0, xmm1
     37d:      	movups	xmmword ptr [rdx + r9 - 0x30], xmm0
     383:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x20]
     389:      	movaps	xmm1, xmm0
     38c:      	mulps	xmm1, xmm0
     38f:      	movaps	xmm2, xmm1
     392:      	movaps	xmm3, xmm1
     395:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     399:      	addss	xmm3, xmm1
     39d:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     3a1:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     3a4:      	addss	xmm3, xmm2
     3a8:      	addss	xmm3, xmm1
     3ac:      	xorps	xmm1, xmm1
     3af:      	sqrtss	xmm1, xmm3
     3b3:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     3b7:      	divps	xmm0, xmm1
     3ba:      	movups	xmmword ptr [rdx + r9 - 0x20], xmm0
     3c0:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x10]
     3c6:      	movaps	xmm1, xmm0
     3c9:      	mulps	xmm1, xmm0
     3cc:      	movaps	xmm2, xmm1
     3cf:      	movaps	xmm3, xmm1
     3d2:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     3d6:      	addss	xmm3, xmm1
     3da:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     3de:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     3e1:      	addss	xmm3, xmm2
     3e5:      	addss	xmm3, xmm1
     3e9:      	xorps	xmm1, xmm1
     3ec:      	sqrtss	xmm1, xmm3
     3f0:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     3f4:      	divps	xmm0, xmm1
     3f7:      	movups	xmmword ptr [rdx + r9 - 0x10], xmm0
     3fd:      	movups	xmm0, xmmword ptr [rcx + r9]
     402:      	movaps	xmm1, xmm0
     405:      	mulps	xmm1, xmm0
     408:      	movaps	xmm2, xmm1
     40b:      	movaps	xmm3, xmm1
     40e:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     412:      	addss	xmm3, xmm1
     416:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     41a:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     41d:      	addss	xmm3, xmm2
     421:      	addss	xmm3, xmm1
     425:      	xorps	xmm1, xmm1
     428:      	sqrtss	xmm1, xmm3
     42c:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     430:      	divps	xmm0, xmm1
     433:      	movups	xmmword ptr [rdx + r9], xmm0
     438:      	add	r9, 0x100
     43f:      	dec	r8
     442:      	je	0x92b <mag_normalize_Quatf16_independent+0x92b>
     448:      	test	al, al
     44a:      	jne	0x40 <mag_normalize_Quatf16_independent+0x40>
     450:      	movss	xmm0, dword ptr [rcx + r9 - 0xc0]
     45a:      	movss	xmm1, dword ptr [rcx + r9 - 0xd0]
     464:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     467:      	movss	xmm2, dword ptr [rcx + r9 - 0xe0]
     471:      	movss	xmm0, dword ptr [rcx + r9 - 0xf0]
     47b:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     47e:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     481:      	movss	xmm1, dword ptr [rcx + r9 - 0xec]
     48b:      	movss	xmm2, dword ptr [rcx + r9 - 0xe8]
     495:      	movss	xmm3, dword ptr [rcx + r9 - 0xe4]
     49f:      	movss	xmm4, dword ptr [rcx + r9 - 0xbc]
     4a9:      	movss	xmm5, dword ptr [rcx + r9 - 0xcc]
     4b3:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     4b6:      	movss	xmm4, dword ptr [rcx + r9 - 0xdc]
     4c0:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     4c3:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     4c6:      	movss	xmm4, dword ptr [rcx + r9 - 0xb8]
     4d0:      	movss	xmm5, dword ptr [rcx + r9 - 0xc8]
     4da:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     4dd:      	movss	xmm4, dword ptr [rcx + r9 - 0xd8]
     4e7:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     4ea:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     4ed:      	movss	xmm4, dword ptr [rcx + r9 - 0xb4]
     4f7:      	movss	xmm5, dword ptr [rcx + r9 - 0xc4]
     501:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     504:      	movss	xmm4, dword ptr [rcx + r9 - 0xd4]
     50e:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     511:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     514:      	movaps	xmm4, xmm0
     517:      	mulps	xmm4, xmm0
     51a:      	movaps	xmm5, xmm1
     51d:      	mulps	xmm5, xmm1
     520:      	addps	xmm5, xmm4
     523:      	movaps	xmm4, xmm2
     526:      	mulps	xmm4, xmm2
     529:      	addps	xmm4, xmm5
     52c:      	movaps	xmm5, xmm3
     52f:      	mulps	xmm5, xmm3
     532:      	addps	xmm5, xmm4
     535:      	sqrtps	xmm4, xmm5
     538:      	divps	xmm1, xmm4
     53b:      	divps	xmm0, xmm4
     53e:      	divps	xmm2, xmm4
     541:      	divps	xmm3, xmm4
     544:      	movaps	xmm4, xmm3
     547:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     54a:      	movaps	xmm5, xmm0
     54d:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     550:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     554:      	movaps	xmm4, xmm2
     557:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     55a:      	movaps	xmm6, xmm1
     55d:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     561:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     565:      	movaps	xmm4, xmm3
     568:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     56c:      	movaps	xmm7, xmm0
     56f:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     572:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     576:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     579:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     57d:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     581:      	movups	xmmword ptr [rdx + r9 - 0xc0], xmm1
     58a:      	movups	xmmword ptr [rdx + r9 - 0xd0], xmm7
     593:      	movups	xmmword ptr [rdx + r9 - 0xe0], xmm6
     59c:      	movups	xmmword ptr [rdx + r9 - 0xf0], xmm5
     5a5:      	movss	xmm0, dword ptr [rcx + r9 - 0x80]
     5ac:      	movss	xmm1, dword ptr [rcx + r9 - 0x90]
     5b6:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     5b9:      	movss	xmm2, dword ptr [rcx + r9 - 0xa0]
     5c3:      	movss	xmm0, dword ptr [rcx + r9 - 0xb0]
     5cd:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     5d0:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     5d3:      	movss	xmm1, dword ptr [rcx + r9 - 0xac]
     5dd:      	movss	xmm2, dword ptr [rcx + r9 - 0xa8]
     5e7:      	movss	xmm3, dword ptr [rcx + r9 - 0xa4]
     5f1:      	movss	xmm4, dword ptr [rcx + r9 - 0x7c]
     5f8:      	movss	xmm5, dword ptr [rcx + r9 - 0x8c]
     602:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     605:      	movss	xmm4, dword ptr [rcx + r9 - 0x9c]
     60f:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     612:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     615:      	movss	xmm4, dword ptr [rcx + r9 - 0x78]
     61c:      	movss	xmm5, dword ptr [rcx + r9 - 0x88]
     626:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     629:      	movss	xmm4, dword ptr [rcx + r9 - 0x98]
     633:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     636:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     639:      	movss	xmm4, dword ptr [rcx + r9 - 0x74]
     640:      	movss	xmm5, dword ptr [rcx + r9 - 0x84]
     64a:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     64d:      	movss	xmm4, dword ptr [rcx + r9 - 0x94]
     657:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     65a:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     65d:      	movaps	xmm4, xmm0
     660:      	mulps	xmm4, xmm0
     663:      	movaps	xmm5, xmm1
     666:      	mulps	xmm5, xmm1
     669:      	addps	xmm5, xmm4
     66c:      	movaps	xmm4, xmm2
     66f:      	mulps	xmm4, xmm2
     672:      	addps	xmm4, xmm5
     675:      	movaps	xmm5, xmm3
     678:      	mulps	xmm5, xmm3
     67b:      	addps	xmm5, xmm4
     67e:      	sqrtps	xmm4, xmm5
     681:      	divps	xmm1, xmm4
     684:      	divps	xmm0, xmm4
     687:      	divps	xmm2, xmm4
     68a:      	divps	xmm3, xmm4
     68d:      	movaps	xmm4, xmm3
     690:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     693:      	movaps	xmm5, xmm0
     696:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     699:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     69d:      	movaps	xmm4, xmm2
     6a0:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     6a3:      	movaps	xmm6, xmm1
     6a6:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     6aa:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     6ae:      	movaps	xmm4, xmm3
     6b1:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     6b5:      	movaps	xmm7, xmm0
     6b8:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     6bb:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     6bf:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     6c2:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     6c6:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     6ca:      	movups	xmmword ptr [rdx + r9 - 0x80], xmm1
     6d0:      	movups	xmmword ptr [rdx + r9 - 0x90], xmm7
     6d9:      	movups	xmmword ptr [rdx + r9 - 0xa0], xmm6
     6e2:      	movups	xmmword ptr [rdx + r9 - 0xb0], xmm5
     6eb:      	movss	xmm0, dword ptr [rcx + r9 - 0x40]
     6f2:      	movss	xmm1, dword ptr [rcx + r9 - 0x50]
     6f9:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     6fc:      	movss	xmm2, dword ptr [rcx + r9 - 0x60]
     703:      	movss	xmm0, dword ptr [rcx + r9 - 0x70]
     70a:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     70d:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     710:      	movss	xmm1, dword ptr [rcx + r9 - 0x6c]
     717:      	movss	xmm2, dword ptr [rcx + r9 - 0x68]
     71e:      	movss	xmm3, dword ptr [rcx + r9 - 0x64]
     725:      	movss	xmm4, dword ptr [rcx + r9 - 0x3c]
     72c:      	movss	xmm5, dword ptr [rcx + r9 - 0x4c]
     733:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     736:      	movss	xmm4, dword ptr [rcx + r9 - 0x5c]
     73d:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     740:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     743:      	movss	xmm4, dword ptr [rcx + r9 - 0x38]
     74a:      	movss	xmm5, dword ptr [rcx + r9 - 0x48]
     751:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     754:      	movss	xmm4, dword ptr [rcx + r9 - 0x58]
     75b:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     75e:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     761:      	movss	xmm4, dword ptr [rcx + r9 - 0x34]
     768:      	movss	xmm5, dword ptr [rcx + r9 - 0x44]
     76f:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     772:      	movss	xmm4, dword ptr [rcx + r9 - 0x54]
     779:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     77c:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     77f:      	movaps	xmm4, xmm0
     782:      	mulps	xmm4, xmm0
     785:      	movaps	xmm5, xmm1
     788:      	mulps	xmm5, xmm1
     78b:      	addps	xmm5, xmm4
     78e:      	movaps	xmm4, xmm2
     791:      	mulps	xmm4, xmm2
     794:      	addps	xmm4, xmm5
     797:      	movaps	xmm5, xmm3
     79a:      	mulps	xmm5, xmm3
     79d:      	addps	xmm5, xmm4
     7a0:      	sqrtps	xmm4, xmm5
     7a3:      	divps	xmm1, xmm4
     7a6:      	divps	xmm0, xmm4
     7a9:      	divps	xmm2, xmm4
     7ac:      	divps	xmm3, xmm4
     7af:      	movaps	xmm4, xmm3
     7b2:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     7b5:      	movaps	xmm5, xmm0
     7b8:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     7bb:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     7bf:      	movaps	xmm4, xmm2
     7c2:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     7c5:      	movaps	xmm6, xmm1
     7c8:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     7cc:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     7d0:      	movaps	xmm4, xmm3
     7d3:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     7d7:      	movaps	xmm7, xmm0
     7da:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     7dd:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     7e1:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     7e4:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     7e8:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     7ec:      	movups	xmmword ptr [rdx + r9 - 0x40], xmm1
     7f2:      	movups	xmmword ptr [rdx + r9 - 0x50], xmm7
     7f8:      	movups	xmmword ptr [rdx + r9 - 0x60], xmm6
     7fe:      	movups	xmmword ptr [rdx + r9 - 0x70], xmm5
     804:      	movss	xmm0, dword ptr [rcx + r9]
     80a:      	movss	xmm1, dword ptr [rcx + r9 - 0x10]
     811:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     814:      	movss	xmm2, dword ptr [rcx + r9 - 0x20]
     81b:      	movss	xmm0, dword ptr [rcx + r9 - 0x30]
     822:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     825:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     828:      	movss	xmm1, dword ptr [rcx + r9 - 0x2c]
     82f:      	movss	xmm2, dword ptr [rcx + r9 - 0x28]
     836:      	movss	xmm3, dword ptr [rcx + r9 - 0x24]
     83d:      	movss	xmm4, dword ptr [rcx + r9 + 0x4]
     844:      	movss	xmm5, dword ptr [rcx + r9 - 0xc]
     84b:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     84e:      	movss	xmm4, dword ptr [rcx + r9 - 0x1c]
     855:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     858:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     85b:      	movss	xmm4, dword ptr [rcx + r9 + 0x8]
     862:      	movss	xmm5, dword ptr [rcx + r9 - 0x8]
     869:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     86c:      	movss	xmm4, dword ptr [rcx + r9 - 0x18]
     873:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     876:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     879:      	movss	xmm4, dword ptr [rcx + r9 + 0xc]
     880:      	movss	xmm5, dword ptr [rcx + r9 - 0x4]
     887:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     88a:      	movss	xmm4, dword ptr [rcx + r9 - 0x14]
     891:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     894:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     897:      	movaps	xmm4, xmm0
     89a:      	mulps	xmm4, xmm0
     89d:      	movaps	xmm5, xmm1
     8a0:      	mulps	xmm5, xmm1
     8a3:      	addps	xmm5, xmm4
     8a6:      	movaps	xmm4, xmm2
     8a9:      	mulps	xmm4, xmm2
     8ac:      	addps	xmm4, xmm5
     8af:      	movaps	xmm5, xmm3
     8b2:      	mulps	xmm5, xmm3
     8b5:      	addps	xmm5, xmm4
     8b8:      	sqrtps	xmm4, xmm5
     8bb:      	divps	xmm1, xmm4
     8be:      	divps	xmm0, xmm4
     8c1:      	divps	xmm2, xmm4
     8c4:      	divps	xmm3, xmm4
     8c7:      	movaps	xmm4, xmm3
     8ca:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     8cd:      	movaps	xmm5, xmm0
     8d0:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     8d3:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     8d7:      	movaps	xmm4, xmm2
     8da:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     8dd:      	movaps	xmm6, xmm1
     8e0:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     8e4:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     8e8:      	movaps	xmm4, xmm3
     8eb:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     8ef:      	movaps	xmm7, xmm0
     8f2:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     8f5:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     8f9:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     8fc:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     900:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     904:      	movups	xmmword ptr [rdx + r9], xmm1
     909:      	movups	xmmword ptr [rdx + r9 - 0x10], xmm7
     90f:      	movups	xmmword ptr [rdx + r9 - 0x20], xmm6
     915:      	movups	xmmword ptr [rdx + r9 - 0x30], xmm5
     91b:      	add	r9, 0x100
     922:      	dec	r8
     925:      	jne	0x448 <mag_normalize_Quatf16_independent+0x448>
     92b:      	movaps	xmm6, xmmword ptr [rsp]
     92f:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     934:      	add	rsp, 0x28
     938:      	ret

0000000000000000 <dex_hamilton_Quatf4_independent>:
       0:      	sub	rsp, 0x78
       4:      	movaps	xmmword ptr [rsp + 0x60], xmm12
       a:      	movaps	xmmword ptr [rsp + 0x50], xmm11
      10:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      16:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      1c:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      22:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      27:      	movaps	xmmword ptr [rsp], xmm6
      2b:      	test	r8, r8
      2e:      	je	0x10f <dex_hamilton_Quatf4_independent+0x10f>
      34:      	mov	eax, 0x30
      39:      	nop	dword ptr [rax]
      40:      	movaps	xmm1, xmmword ptr [rcx + 2*rax]
      44:      	movaps	xmm7, xmmword ptr [rcx + 2*rax - 0x60]
      49:      	movaps	xmm3, xmmword ptr [rcx + 2*rax - 0x50]
      4e:      	movaps	xmm0, xmmword ptr [rcx + 2*rax - 0x40]
      53:      	movaps	xmm2, xmmword ptr [rcx + 2*rax - 0x30]
      58:      	movaps	xmm6, xmmword ptr [rcx + 2*rax - 0x10]
      5d:      	movaps	xmm4, xmmword ptr [rcx + 2*rax - 0x20]
      62:      	movaps	xmm9, xmm2
      66:      	mulps	xmm9, xmm4
      6a:      	movaps	xmm5, xmmword ptr [rcx + 2*rax + 0x10]
      6f:      	movaps	xmm8, xmm1
      73:      	mulps	xmm8, xmm7
      77:      	movaps	xmm10, xmm0
      7b:      	mulps	xmm10, xmm4
      7f:      	movaps	xmm11, xmm6
      83:      	mulps	xmm11, xmm7
      87:      	movaps	xmm12, xmm3
      8b:      	mulps	xmm12, xmm4
      8f:      	mulps	xmm4, xmm7
      92:      	mulps	xmm7, xmm5
      95:      	addps	xmm7, xmm9
      99:      	movaps	xmm9, xmm0
      9d:      	mulps	xmm9, xmm6
      a1:      	addps	xmm7, xmm9
      a5:      	movaps	xmm9, xmm3
      a9:      	mulps	xmm9, xmm1
      ad:      	subps	xmm7, xmm9
      b1:      	movaps	xmm9, xmm3
      b5:      	mulps	xmm3, xmm6
      b8:      	mulps	xmm6, xmm2
      bb:      	mulps	xmm9, xmm5
      bf:      	subps	xmm9, xmm10
      c3:      	addps	xmm9, xmm6
      c7:      	addps	xmm9, xmm8
      cb:      	movaps	xmm6, xmm1
      ce:      	mulps	xmm6, xmm2
      d1:      	mulps	xmm1, xmm0
      d4:      	mulps	xmm0, xmm5
      d7:      	addps	xmm0, xmm12
      db:      	subps	xmm0, xmm11
      df:      	addps	xmm0, xmm6
      e2:      	mulps	xmm2, xmm5
      e5:      	subps	xmm2, xmm4
      e8:      	subps	xmm2, xmm3
      eb:      	subps	xmm2, xmm1
      ee:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm7
      f3:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm9
      f9:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm0
      fe:      	movaps	xmmword ptr [rdx + rax], xmm2
     102:      	add	rax, 0x40
     106:      	dec	r8
     109:      	jne	0x40 <dex_hamilton_Quatf4_independent+0x40>
     10f:      	movaps	xmm6, xmmword ptr [rsp]
     113:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     118:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     11e:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     124:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     12a:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     130:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     136:      	add	rsp, 0x78
     13a:      	ret

0000000000000000 <mag_hamilton_Quatf4_independent>:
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
      40:      	je	0x3f7 <mag_hamilton_Quatf4_independent+0x3f7>
      46:      	cmp	r8, 0x4
      4a:      	jb	0x76 <mag_hamilton_Quatf4_independent+0x76>
      4c:      	mov	rax, r8
      4f:      	shl	rax, 0x6
      53:      	add	rax, rdx
      56:      	mov	r9, r8
      59:      	shl	r9, 0x7
      5d:      	add	r9, rcx
      60:      	cmp	rdx, r9
      63:      	setb	r9b
      67:      	cmp	rcx, rax
      6a:      	setb	al
      6d:      	test	r9b, al
      70:      	je	0x435 <mag_hamilton_Quatf4_independent+0x435>
      76:      	xor	eax, eax
      78:      	mov	r9, rax
      7b:      	shl	r9, 0x7
      7f:      	add	rcx, r9
      82:      	sub	r8, rax
      85:      	shl	rax, 0x6
      89:      	add	rdx, rax
      8c:      	mov	eax, 0x30
      91:      	xorps	xmm0, xmm0
      94:      	nop	word ptr cs:[rax + rax]
      a0:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0x60]
      a5:      	movss	xmm5, dword ptr [rcx + 2*rax - 0x5c]
      ab:      	movsd	xmm4, qword ptr [rcx + 2*rax - 0x20]
      b1:      	movsd	xmm1, qword ptr [rcx + 2*rax - 0x18]
      b7:      	movaps	xmm8, xmm2
      bb:      	unpckhpd	xmm8, xmm2              # xmm8 = xmm8[1],xmm2[1]
      c0:      	movsd	xmm7, qword ptr [rcx + 2*rax - 0x1c]
      c6:      	movaps	xmm3, xmm7
      c9:      	shufps	xmm3, xmm7, 0x55        # xmm3 = xmm3[1,1],xmm7[1,1]
      cd:      	mulss	xmm3, xmm5
      d1:      	mulss	xmm8, xmm4
      d6:      	movlhps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
      da:      	movaps	xmm6, xmm5
      dd:      	mulss	xmm6, xmm4
      e1:      	movaps	xmm9, xmm2
      e5:      	mulss	xmm9, xmm7
      ea:      	movaps	xmm3, xmm2
      ed:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
      f1:      	mulps	xmm3, xmm7
      f4:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
      f8:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
      fc:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
      ff:      	shufps	xmm9, xmm2, 0x30        # xmm9 = xmm9[0,0],xmm2[3,0]
     104:      	shufps	xmm8, xmm9, 0x82        # xmm8 = xmm8[2,0],xmm9[0,2]
     109:      	subps	xmm3, xmm8
     10d:      	mulps	xmm6, xmm2
     110:      	movaps	xmm8, xmm2
     114:      	mulss	xmm8, xmm4
     119:      	addss	xmm8, xmm0
     11e:      	mulss	xmm5, xmm7
     122:      	movaps	xmm7, xmm2
     125:      	shufps	xmm7, xmm1, 0xdf        # xmm7 = xmm7[3,3],xmm1[1,3]
     129:      	movaps	xmm9, xmm2
     12d:      	shufps	xmm9, xmm8, 0x2f        # xmm9 = xmm9[3,3],xmm8[2,0]
     132:      	movaps	xmm8, xmm2
     136:      	movsd	xmm8, xmm4              # xmm8 = xmm4[0],xmm8[1]
     13b:      	mulps	xmm8, xmm7
     13f:      	shufps	xmm4, xmm5, 0x24        # xmm4 = xmm4[0,1],xmm5[2,0]
     143:      	addps	xmm4, xmm9
     147:      	shufps	xmm4, xmm8, 0x23        # xmm4 = xmm4[3,0],xmm8[2,0]
     14c:      	shufps	xmm8, xmm4, 0x24        # xmm8 = xmm8[0,1],xmm4[2,0]
     151:      	shufps	xmm2, xmm2, 0xb4        # xmm2 = xmm2[0,1,3,2]
     155:      	shufps	xmm1, xmm1, 0x5         # xmm1 = xmm1[1,1,0,0]
     159:      	mulps	xmm1, xmm2
     15c:      	addps	xmm1, xmm8
     160:      	addps	xmm3, xmm1
     163:      	subps	xmm6, xmm1
     166:      	shufps	xmm6, xmm3, 0x23        # xmm6 = xmm6[3,0],xmm3[2,0]
     16a:      	shufps	xmm3, xmm6, 0x24        # xmm3 = xmm3[0,1],xmm6[2,0]
     16e:      	movups	xmmword ptr [rdx + rax - 0x30], xmm3
     173:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0x50]
     178:      	movss	xmm5, dword ptr [rcx + 2*rax - 0x4c]
     17e:      	movsd	xmm4, qword ptr [rcx + 2*rax - 0x10]
     184:      	movsd	xmm1, qword ptr [rcx + 2*rax - 0x8]
     18a:      	movaps	xmm8, xmm2
     18e:      	unpckhpd	xmm8, xmm2              # xmm8 = xmm8[1],xmm2[1]
     193:      	movsd	xmm7, qword ptr [rcx + 2*rax - 0xc]
     199:      	movaps	xmm3, xmm7
     19c:      	shufps	xmm3, xmm7, 0x55        # xmm3 = xmm3[1,1],xmm7[1,1]
     1a0:      	mulss	xmm3, xmm5
     1a4:      	mulss	xmm8, xmm4
     1a9:      	movlhps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
     1ad:      	movaps	xmm6, xmm5
     1b0:      	mulss	xmm6, xmm4
     1b4:      	movaps	xmm9, xmm2
     1b8:      	mulss	xmm9, xmm7
     1bd:      	movaps	xmm3, xmm2
     1c0:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     1c4:      	mulps	xmm3, xmm7
     1c7:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
     1cb:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
     1cf:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
     1d2:      	shufps	xmm9, xmm2, 0x30        # xmm9 = xmm9[0,0],xmm2[3,0]
     1d7:      	shufps	xmm8, xmm9, 0x82        # xmm8 = xmm8[2,0],xmm9[0,2]
     1dc:      	subps	xmm3, xmm8
     1e0:      	mulps	xmm6, xmm2
     1e3:      	movaps	xmm8, xmm2
     1e7:      	mulss	xmm8, xmm4
     1ec:      	addss	xmm8, xmm0
     1f1:      	mulss	xmm5, xmm7
     1f5:      	movaps	xmm7, xmm2
     1f8:      	shufps	xmm7, xmm1, 0xdf        # xmm7 = xmm7[3,3],xmm1[1,3]
     1fc:      	movaps	xmm9, xmm2
     200:      	shufps	xmm9, xmm8, 0x2f        # xmm9 = xmm9[3,3],xmm8[2,0]
     205:      	movaps	xmm8, xmm2
     209:      	movsd	xmm8, xmm4              # xmm8 = xmm4[0],xmm8[1]
     20e:      	mulps	xmm8, xmm7
     212:      	shufps	xmm4, xmm5, 0x24        # xmm4 = xmm4[0,1],xmm5[2,0]
     216:      	addps	xmm4, xmm9
     21a:      	shufps	xmm4, xmm8, 0x23        # xmm4 = xmm4[3,0],xmm8[2,0]
     21f:      	shufps	xmm8, xmm4, 0x24        # xmm8 = xmm8[0,1],xmm4[2,0]
     224:      	shufps	xmm2, xmm2, 0xb4        # xmm2 = xmm2[0,1,3,2]
     228:      	shufps	xmm1, xmm1, 0x5         # xmm1 = xmm1[1,1,0,0]
     22c:      	mulps	xmm1, xmm2
     22f:      	addps	xmm1, xmm8
     233:      	addps	xmm3, xmm1
     236:      	subps	xmm6, xmm1
     239:      	shufps	xmm6, xmm3, 0x23        # xmm6 = xmm6[3,0],xmm3[2,0]
     23d:      	shufps	xmm3, xmm6, 0x24        # xmm3 = xmm3[0,1],xmm6[2,0]
     241:      	movups	xmmword ptr [rdx + rax - 0x20], xmm3
     246:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0x40]
     24b:      	movss	xmm5, dword ptr [rcx + 2*rax - 0x3c]
     251:      	movsd	xmm4, qword ptr [rcx + 2*rax]
     256:      	movsd	xmm1, qword ptr [rcx + 2*rax + 0x8]
     25c:      	movaps	xmm8, xmm2
     260:      	unpckhpd	xmm8, xmm2              # xmm8 = xmm8[1],xmm2[1]
     265:      	movsd	xmm7, qword ptr [rcx + 2*rax + 0x4]
     26b:      	movaps	xmm3, xmm7
     26e:      	shufps	xmm3, xmm7, 0x55        # xmm3 = xmm3[1,1],xmm7[1,1]
     272:      	mulss	xmm3, xmm5
     276:      	mulss	xmm8, xmm4
     27b:      	movlhps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
     27f:      	movaps	xmm6, xmm5
     282:      	mulss	xmm6, xmm4
     286:      	movaps	xmm9, xmm2
     28a:      	mulss	xmm9, xmm7
     28f:      	movaps	xmm3, xmm2
     292:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     296:      	mulps	xmm3, xmm7
     299:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
     29d:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
     2a1:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
     2a4:      	shufps	xmm9, xmm2, 0x30        # xmm9 = xmm9[0,0],xmm2[3,0]
     2a9:      	shufps	xmm8, xmm9, 0x82        # xmm8 = xmm8[2,0],xmm9[0,2]
     2ae:      	subps	xmm3, xmm8
     2b2:      	mulps	xmm6, xmm2
     2b5:      	movaps	xmm8, xmm2
     2b9:      	mulss	xmm8, xmm4
     2be:      	addss	xmm8, xmm0
     2c3:      	mulss	xmm5, xmm7
     2c7:      	movaps	xmm7, xmm2
     2ca:      	shufps	xmm7, xmm1, 0xdf        # xmm7 = xmm7[3,3],xmm1[1,3]
     2ce:      	movaps	xmm9, xmm2
     2d2:      	shufps	xmm9, xmm8, 0x2f        # xmm9 = xmm9[3,3],xmm8[2,0]
     2d7:      	movaps	xmm8, xmm2
     2db:      	movsd	xmm8, xmm4              # xmm8 = xmm4[0],xmm8[1]
     2e0:      	mulps	xmm8, xmm7
     2e4:      	shufps	xmm4, xmm5, 0x24        # xmm4 = xmm4[0,1],xmm5[2,0]
     2e8:      	addps	xmm4, xmm9
     2ec:      	shufps	xmm4, xmm8, 0x23        # xmm4 = xmm4[3,0],xmm8[2,0]
     2f1:      	shufps	xmm8, xmm4, 0x24        # xmm8 = xmm8[0,1],xmm4[2,0]
     2f6:      	shufps	xmm2, xmm2, 0xb4        # xmm2 = xmm2[0,1,3,2]
     2fa:      	shufps	xmm1, xmm1, 0x5         # xmm1 = xmm1[1,1,0,0]
     2fe:      	mulps	xmm1, xmm2
     301:      	addps	xmm1, xmm8
     305:      	addps	xmm3, xmm1
     308:      	subps	xmm6, xmm1
     30b:      	shufps	xmm6, xmm3, 0x23        # xmm6 = xmm6[3,0],xmm3[2,0]
     30f:      	shufps	xmm3, xmm6, 0x24        # xmm3 = xmm3[0,1],xmm6[2,0]
     313:      	movups	xmmword ptr [rdx + rax - 0x10], xmm3
     318:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0x30]
     31d:      	movss	xmm5, dword ptr [rcx + 2*rax - 0x2c]
     323:      	movsd	xmm4, qword ptr [rcx + 2*rax + 0x10]
     329:      	movsd	xmm1, qword ptr [rcx + 2*rax + 0x18]
     32f:      	movaps	xmm8, xmm2
     333:      	unpckhpd	xmm8, xmm2              # xmm8 = xmm8[1],xmm2[1]
     338:      	movsd	xmm7, qword ptr [rcx + 2*rax + 0x14]
     33e:      	movaps	xmm3, xmm7
     341:      	shufps	xmm3, xmm7, 0x55        # xmm3 = xmm3[1,1],xmm7[1,1]
     345:      	mulss	xmm3, xmm5
     349:      	mulss	xmm8, xmm4
     34e:      	movlhps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
     352:      	movaps	xmm6, xmm5
     355:      	mulss	xmm6, xmm4
     359:      	movaps	xmm9, xmm2
     35d:      	mulss	xmm9, xmm7
     362:      	movaps	xmm3, xmm2
     365:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     369:      	mulps	xmm3, xmm7
     36c:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
     370:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
     374:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
     377:      	shufps	xmm9, xmm2, 0x30        # xmm9 = xmm9[0,0],xmm2[3,0]
     37c:      	shufps	xmm8, xmm9, 0x82        # xmm8 = xmm8[2,0],xmm9[0,2]
     381:      	subps	xmm3, xmm8
     385:      	mulps	xmm6, xmm2
     388:      	movaps	xmm8, xmm2
     38c:      	mulss	xmm8, xmm4
     391:      	addss	xmm8, xmm0
     396:      	mulss	xmm5, xmm7
     39a:      	movaps	xmm7, xmm2
     39d:      	shufps	xmm7, xmm1, 0xdf        # xmm7 = xmm7[3,3],xmm1[1,3]
     3a1:      	movaps	xmm9, xmm2
     3a5:      	shufps	xmm9, xmm8, 0x2f        # xmm9 = xmm9[3,3],xmm8[2,0]
     3aa:      	movaps	xmm8, xmm2
     3ae:      	movsd	xmm8, xmm4              # xmm8 = xmm4[0],xmm8[1]
     3b3:      	mulps	xmm8, xmm7
     3b7:      	shufps	xmm4, xmm5, 0x24        # xmm4 = xmm4[0,1],xmm5[2,0]
     3bb:      	addps	xmm4, xmm9
     3bf:      	shufps	xmm4, xmm8, 0x23        # xmm4 = xmm4[3,0],xmm8[2,0]
     3c4:      	shufps	xmm8, xmm4, 0x24        # xmm8 = xmm8[0,1],xmm4[2,0]
     3c9:      	shufps	xmm2, xmm2, 0xb4        # xmm2 = xmm2[0,1,3,2]
     3cd:      	shufps	xmm1, xmm1, 0x5         # xmm1 = xmm1[1,1,0,0]
     3d1:      	mulps	xmm1, xmm2
     3d4:      	addps	xmm1, xmm8
     3d8:      	addps	xmm3, xmm1
     3db:      	subps	xmm6, xmm1
     3de:      	shufps	xmm6, xmm3, 0x23        # xmm6 = xmm6[3,0],xmm3[2,0]
     3e2:      	shufps	xmm3, xmm6, 0x24        # xmm3 = xmm3[0,1],xmm6[2,0]
     3e6:      	movups	xmmword ptr [rdx + rax], xmm3
     3ea:      	add	rax, 0x40
     3ee:      	dec	r8
     3f1:      	jne	0xa0 <mag_hamilton_Quatf4_independent+0xa0>
     3f7:      	movaps	xmm6, xmmword ptr [rsp]
     3fb:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     400:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     406:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     40c:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     412:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     418:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     41e:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     424:      	movaps	xmm14, xmmword ptr [rsp + 0x80]
     42d:      	add	rsp, 0x98
     434:      	ret
     435:      	mov	rax, r8
     438:      	and	rax, -0x4
     43c:      	lea	r9, [rcx + 0x1fc]
     443:      	xor	r10d, r10d
     446:      	xorps	xmm0, xmm0
     449:      	mov	r11, rax
     44c:      	nop	dword ptr [rax]
     450:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x30]
     457:      	movss	xmm2, dword ptr [r9 + 2*r10 - 0xb0]
     461:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     464:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x130]
     46e:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x1b0]
     478:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     47c:      	movlhps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0]
     480:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x7c]
     487:      	movss	xmm2, dword ptr [r9 + 2*r10 - 0xfc]
     491:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     494:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x17c]
     49e:      	movss	xmm4, dword ptr [r9 + 2*r10 - 0x1fc]
     4a8:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
     4ab:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     4ae:      	movss	xmm2, dword ptr [r9 + 2*r10 - 0x1f8]
     4b8:      	movss	xmm3, dword ptr [r9 + 2*r10 - 0x1f4]
     4c2:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x1f0]
     4cc:      	movaps	xmm5, xmm8
     4d0:      	movaps	xmm7, xmm8
     4d4:      	movss	xmm6, dword ptr [r9 + 2*r10 - 0x70]
     4db:      	movss	xmm9, dword ptr [r9 + 2*r10 - 0xf0]
     4e5:      	unpcklps	xmm9, xmm6              # xmm9 = xmm9[0],xmm6[0],xmm9[1],xmm6[1]
     4e9:      	movss	xmm6, dword ptr [r9 + 2*r10 - 0x170]
     4f3:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
     4f6:      	movlhps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0]
     4fa:      	movaps	xmm6, xmm1
     4fd:      	movaps	xmm9, xmm1
     501:      	movaps	xmm10, xmm1
     505:      	mulps	xmm1, xmm8
     509:      	movaps	xmm11, xmm8
     50d:      	mulps	xmm11, xmm4
     511:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x78]
     518:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0xf8]
     522:      	unpcklps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0],xmm12[1],xmm8[1]
     526:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x178]
     530:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     534:      	movlhps	xmm2, xmm12             # xmm2 = xmm2[0],xmm12[0]
     538:      	mulps	xmm5, xmm2
     53b:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x74]
     542:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0xf4]
     54c:      	unpcklps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0],xmm12[1],xmm8[1]
     550:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x174]
     55a:      	unpcklps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0],xmm3[1],xmm8[1]
     55e:      	movlhps	xmm3, xmm12             # xmm3 = xmm3[0],xmm12[0]
     562:      	mulps	xmm7, xmm3
     565:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x3c]
     56c:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0xbc]
     576:      	unpcklps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0],xmm12[1],xmm8[1]
     57a:      	movss	xmm13, dword ptr [r9 + 2*r10 - 0x13c]
     584:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x1bc]
     58e:      	unpcklps	xmm8, xmm13             # xmm8 = xmm8[0],xmm13[0],xmm8[1],xmm13[1]
     592:      	movlhps	xmm8, xmm12             # xmm8 = xmm8[0],xmm12[0]
     596:      	mulps	xmm6, xmm8
     59a:      	addps	xmm6, xmm11
     59e:      	movss	xmm11, dword ptr [r9 + 2*r10 - 0x38]
     5a5:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0xb8]
     5af:      	unpcklps	xmm12, xmm11            # xmm12 = xmm12[0],xmm11[0],xmm12[1],xmm11[1]
     5b3:      	movss	xmm13, dword ptr [r9 + 2*r10 - 0x138]
     5bd:      	movss	xmm11, dword ptr [r9 + 2*r10 - 0x1b8]
     5c7:      	unpcklps	xmm11, xmm13            # xmm11 = xmm11[0],xmm13[0],xmm11[1],xmm13[1]
     5cb:      	movlhps	xmm11, xmm12            # xmm11 = xmm11[0],xmm12[0]
     5cf:      	mulps	xmm9, xmm11
     5d3:      	addps	xmm9, xmm5
     5d7:      	movss	xmm5, dword ptr [r9 + 2*r10 - 0x34]
     5de:      	movss	xmm13, dword ptr [r9 + 2*r10 - 0xb4]
     5e8:      	unpcklps	xmm13, xmm5             # xmm13 = xmm13[0],xmm5[0],xmm13[1],xmm5[1]
     5ec:      	movss	xmm5, dword ptr [r9 + 2*r10 - 0x134]
     5f6:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0x1b4]
     600:      	unpcklps	xmm12, xmm5             # xmm12 = xmm12[0],xmm5[0],xmm12[1],xmm5[1]
     604:      	movlhps	xmm12, xmm13            # xmm12 = xmm12[0],xmm13[0]
     608:      	mulps	xmm10, xmm12
     60c:      	addps	xmm10, xmm7
     610:      	movaps	xmm7, xmm2
     613:      	mulps	xmm7, xmm12
     617:      	movaps	xmm13, xmm3
     61b:      	mulps	xmm13, xmm8
     61f:      	movaps	xmm5, xmm2
     622:      	mulps	xmm5, xmm8
     626:      	movaps	xmm14, xmm4
     62a:      	mulps	xmm8, xmm4
     62e:      	mulps	xmm4, xmm12
     632:      	mulps	xmm12, xmm3
     636:      	mulps	xmm3, xmm11
     63a:      	subps	xmm3, xmm7
     63d:      	addps	xmm3, xmm6
     640:      	subps	xmm4, xmm13
     644:      	addps	xmm4, xmm9
     648:      	mulps	xmm14, xmm11
     64c:      	subps	xmm5, xmm14
     650:      	addps	xmm5, xmm10
     654:      	addps	xmm8, xmm0
     658:      	mulps	xmm11, xmm2
     65c:      	addps	xmm11, xmm8
     660:      	addps	xmm12, xmm11
     664:      	subps	xmm1, xmm12
     668:      	movaps	xmm2, xmm3
     66b:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     66e:      	movaps	xmm6, xmm1
     671:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     674:      	shufps	xmm2, xmm6, 0x24        # xmm2 = xmm2[0,1],xmm6[2,0]
     678:      	movups	xmmword ptr [rdx + r10], xmm2
     67d:      	movaps	xmm2, xmm4
     680:      	shufps	xmm2, xmm3, 0x11        # xmm2 = xmm2[1,0],xmm3[1,0]
     684:      	movaps	xmm6, xmm1
     687:      	shufps	xmm6, xmm5, 0x11        # xmm6 = xmm6[1,0],xmm5[1,0]
     68b:      	shufps	xmm2, xmm6, 0x22        # xmm2 = xmm2[2,0],xmm6[2,0]
     68f:      	movups	xmmword ptr [rdx + r10 + 0x40], xmm2
     695:      	movaps	xmm2, xmm3
     698:      	unpckhps	xmm2, xmm4              # xmm2 = xmm2[2],xmm4[2],xmm2[3],xmm4[3]
     69b:      	movaps	xmm6, xmm5
     69e:      	unpckhps	xmm6, xmm1              # xmm6 = xmm6[2],xmm1[2],xmm6[3],xmm1[3]
     6a1:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
     6a4:      	movups	xmmword ptr [rdx + r10 + 0x80], xmm2
     6ad:      	shufps	xmm4, xmm3, 0xff        # xmm4 = xmm4[3,3],xmm3[3,3]
     6b1:      	shufps	xmm1, xmm5, 0xff        # xmm1 = xmm1[3,3],xmm5[3,3]
     6b5:      	shufps	xmm4, xmm1, 0x22        # xmm4 = xmm4[2,0],xmm1[2,0]
     6b9:      	movups	xmmword ptr [rdx + r10 + 0xc0], xmm4
     6c2:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x20]
     6c9:      	movss	xmm2, dword ptr [r9 + 2*r10 - 0xa0]
     6d3:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     6d6:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x120]
     6e0:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x1a0]
     6ea:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     6ee:      	movlhps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0]
     6f2:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x6c]
     6f9:      	movss	xmm2, dword ptr [r9 + 2*r10 - 0xec]
     703:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     706:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x16c]
     710:      	movss	xmm4, dword ptr [r9 + 2*r10 - 0x1ec]
     71a:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
     71d:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     720:      	movss	xmm2, dword ptr [r9 + 2*r10 - 0x1e8]
     72a:      	movss	xmm3, dword ptr [r9 + 2*r10 - 0x1e4]
     734:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x1e0]
     73e:      	movaps	xmm5, xmm8
     742:      	movaps	xmm7, xmm8
     746:      	movss	xmm6, dword ptr [r9 + 2*r10 - 0x60]
     74d:      	movss	xmm9, dword ptr [r9 + 2*r10 - 0xe0]
     757:      	unpcklps	xmm9, xmm6              # xmm9 = xmm9[0],xmm6[0],xmm9[1],xmm6[1]
     75b:      	movss	xmm6, dword ptr [r9 + 2*r10 - 0x160]
     765:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
     768:      	movlhps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0]
     76c:      	movaps	xmm6, xmm1
     76f:      	movaps	xmm9, xmm1
     773:      	movaps	xmm10, xmm1
     777:      	mulps	xmm1, xmm8
     77b:      	movaps	xmm11, xmm8
     77f:      	mulps	xmm11, xmm4
     783:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x68]
     78a:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0xe8]
     794:      	unpcklps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0],xmm12[1],xmm8[1]
     798:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x168]
     7a2:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     7a6:      	movlhps	xmm2, xmm12             # xmm2 = xmm2[0],xmm12[0]
     7aa:      	mulps	xmm5, xmm2
     7ad:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x64]
     7b4:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0xe4]
     7be:      	unpcklps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0],xmm12[1],xmm8[1]
     7c2:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x164]
     7cc:      	unpcklps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0],xmm3[1],xmm8[1]
     7d0:      	movlhps	xmm3, xmm12             # xmm3 = xmm3[0],xmm12[0]
     7d4:      	mulps	xmm7, xmm3
     7d7:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x2c]
     7de:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0xac]
     7e8:      	unpcklps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0],xmm12[1],xmm8[1]
     7ec:      	movss	xmm13, dword ptr [r9 + 2*r10 - 0x12c]
     7f6:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x1ac]
     800:      	unpcklps	xmm8, xmm13             # xmm8 = xmm8[0],xmm13[0],xmm8[1],xmm13[1]
     804:      	movlhps	xmm8, xmm12             # xmm8 = xmm8[0],xmm12[0]
     808:      	mulps	xmm6, xmm8
     80c:      	addps	xmm6, xmm11
     810:      	movss	xmm11, dword ptr [r9 + 2*r10 - 0x28]
     817:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0xa8]
     821:      	unpcklps	xmm12, xmm11            # xmm12 = xmm12[0],xmm11[0],xmm12[1],xmm11[1]
     825:      	movss	xmm13, dword ptr [r9 + 2*r10 - 0x128]
     82f:      	movss	xmm11, dword ptr [r9 + 2*r10 - 0x1a8]
     839:      	unpcklps	xmm11, xmm13            # xmm11 = xmm11[0],xmm13[0],xmm11[1],xmm13[1]
     83d:      	movlhps	xmm11, xmm12            # xmm11 = xmm11[0],xmm12[0]
     841:      	mulps	xmm9, xmm11
     845:      	addps	xmm9, xmm5
     849:      	movss	xmm5, dword ptr [r9 + 2*r10 - 0x24]
     850:      	movss	xmm13, dword ptr [r9 + 2*r10 - 0xa4]
     85a:      	unpcklps	xmm13, xmm5             # xmm13 = xmm13[0],xmm5[0],xmm13[1],xmm5[1]
     85e:      	movss	xmm5, dword ptr [r9 + 2*r10 - 0x124]
     868:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0x1a4]
     872:      	unpcklps	xmm12, xmm5             # xmm12 = xmm12[0],xmm5[0],xmm12[1],xmm5[1]
     876:      	movlhps	xmm12, xmm13            # xmm12 = xmm12[0],xmm13[0]
     87a:      	mulps	xmm10, xmm12
     87e:      	addps	xmm10, xmm7
     882:      	movaps	xmm7, xmm2
     885:      	mulps	xmm7, xmm12
     889:      	movaps	xmm13, xmm3
     88d:      	mulps	xmm13, xmm8
     891:      	movaps	xmm5, xmm2
     894:      	mulps	xmm5, xmm8
     898:      	movaps	xmm14, xmm4
     89c:      	mulps	xmm8, xmm4
     8a0:      	mulps	xmm4, xmm12
     8a4:      	mulps	xmm12, xmm3
     8a8:      	mulps	xmm3, xmm11
     8ac:      	subps	xmm3, xmm7
     8af:      	addps	xmm3, xmm6
     8b2:      	subps	xmm4, xmm13
     8b6:      	addps	xmm4, xmm9
     8ba:      	mulps	xmm14, xmm11
     8be:      	subps	xmm5, xmm14
     8c2:      	addps	xmm5, xmm10
     8c6:      	addps	xmm8, xmm0
     8ca:      	mulps	xmm11, xmm2
     8ce:      	addps	xmm11, xmm8
     8d2:      	addps	xmm12, xmm11
     8d6:      	subps	xmm1, xmm12
     8da:      	movaps	xmm2, xmm3
     8dd:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     8e0:      	movaps	xmm6, xmm1
     8e3:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     8e6:      	shufps	xmm2, xmm6, 0x24        # xmm2 = xmm2[0,1],xmm6[2,0]
     8ea:      	movups	xmmword ptr [rdx + r10 + 0x10], xmm2
     8f0:      	movaps	xmm2, xmm4
     8f3:      	shufps	xmm2, xmm3, 0x11        # xmm2 = xmm2[1,0],xmm3[1,0]
     8f7:      	movaps	xmm6, xmm1
     8fa:      	shufps	xmm6, xmm5, 0x11        # xmm6 = xmm6[1,0],xmm5[1,0]
     8fe:      	shufps	xmm2, xmm6, 0x22        # xmm2 = xmm2[2,0],xmm6[2,0]
     902:      	movups	xmmword ptr [rdx + r10 + 0x50], xmm2
     908:      	movaps	xmm2, xmm3
     90b:      	unpckhps	xmm2, xmm4              # xmm2 = xmm2[2],xmm4[2],xmm2[3],xmm4[3]
     90e:      	movaps	xmm6, xmm5
     911:      	unpckhps	xmm6, xmm1              # xmm6 = xmm6[2],xmm1[2],xmm6[3],xmm1[3]
     914:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
     917:      	movups	xmmword ptr [rdx + r10 + 0x90], xmm2
     920:      	shufps	xmm4, xmm3, 0xff        # xmm4 = xmm4[3,3],xmm3[3,3]
     924:      	shufps	xmm1, xmm5, 0xff        # xmm1 = xmm1[3,3],xmm5[3,3]
     928:      	shufps	xmm4, xmm1, 0x22        # xmm4 = xmm4[2,0],xmm1[2,0]
     92c:      	movups	xmmword ptr [rdx + r10 + 0xd0], xmm4
     935:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x10]
     93c:      	movss	xmm2, dword ptr [r9 + 2*r10 - 0x90]
     946:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     949:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x110]
     953:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x190]
     95d:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     961:      	movlhps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0]
     965:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x5c]
     96c:      	movss	xmm2, dword ptr [r9 + 2*r10 - 0xdc]
     976:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     979:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x15c]
     983:      	movss	xmm4, dword ptr [r9 + 2*r10 - 0x1dc]
     98d:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
     990:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     993:      	movss	xmm2, dword ptr [r9 + 2*r10 - 0x1d8]
     99d:      	movss	xmm3, dword ptr [r9 + 2*r10 - 0x1d4]
     9a7:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x1d0]
     9b1:      	movaps	xmm5, xmm8
     9b5:      	movaps	xmm7, xmm8
     9b9:      	movss	xmm6, dword ptr [r9 + 2*r10 - 0x50]
     9c0:      	movss	xmm9, dword ptr [r9 + 2*r10 - 0xd0]
     9ca:      	unpcklps	xmm9, xmm6              # xmm9 = xmm9[0],xmm6[0],xmm9[1],xmm6[1]
     9ce:      	movss	xmm6, dword ptr [r9 + 2*r10 - 0x150]
     9d8:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
     9db:      	movlhps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0]
     9df:      	movaps	xmm6, xmm1
     9e2:      	movaps	xmm9, xmm1
     9e6:      	movaps	xmm10, xmm1
     9ea:      	mulps	xmm1, xmm8
     9ee:      	movaps	xmm11, xmm8
     9f2:      	mulps	xmm11, xmm4
     9f6:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x58]
     9fd:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0xd8]
     a07:      	unpcklps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0],xmm12[1],xmm8[1]
     a0b:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x158]
     a15:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     a19:      	movlhps	xmm2, xmm12             # xmm2 = xmm2[0],xmm12[0]
     a1d:      	mulps	xmm5, xmm2
     a20:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x54]
     a27:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0xd4]
     a31:      	unpcklps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0],xmm12[1],xmm8[1]
     a35:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x154]
     a3f:      	unpcklps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0],xmm3[1],xmm8[1]
     a43:      	movlhps	xmm3, xmm12             # xmm3 = xmm3[0],xmm12[0]
     a47:      	mulps	xmm7, xmm3
     a4a:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x1c]
     a51:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0x9c]
     a5b:      	unpcklps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0],xmm12[1],xmm8[1]
     a5f:      	movss	xmm13, dword ptr [r9 + 2*r10 - 0x11c]
     a69:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x19c]
     a73:      	unpcklps	xmm8, xmm13             # xmm8 = xmm8[0],xmm13[0],xmm8[1],xmm13[1]
     a77:      	movlhps	xmm8, xmm12             # xmm8 = xmm8[0],xmm12[0]
     a7b:      	mulps	xmm6, xmm8
     a7f:      	addps	xmm6, xmm11
     a83:      	movss	xmm11, dword ptr [r9 + 2*r10 - 0x18]
     a8a:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0x98]
     a94:      	unpcklps	xmm12, xmm11            # xmm12 = xmm12[0],xmm11[0],xmm12[1],xmm11[1]
     a98:      	movss	xmm13, dword ptr [r9 + 2*r10 - 0x118]
     aa2:      	movss	xmm11, dword ptr [r9 + 2*r10 - 0x198]
     aac:      	unpcklps	xmm11, xmm13            # xmm11 = xmm11[0],xmm13[0],xmm11[1],xmm13[1]
     ab0:      	movlhps	xmm11, xmm12            # xmm11 = xmm11[0],xmm12[0]
     ab4:      	mulps	xmm9, xmm11
     ab8:      	addps	xmm9, xmm5
     abc:      	movss	xmm5, dword ptr [r9 + 2*r10 - 0x14]
     ac3:      	movss	xmm13, dword ptr [r9 + 2*r10 - 0x94]
     acd:      	unpcklps	xmm13, xmm5             # xmm13 = xmm13[0],xmm5[0],xmm13[1],xmm5[1]
     ad1:      	movss	xmm5, dword ptr [r9 + 2*r10 - 0x114]
     adb:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0x194]
     ae5:      	unpcklps	xmm12, xmm5             # xmm12 = xmm12[0],xmm5[0],xmm12[1],xmm5[1]
     ae9:      	movlhps	xmm12, xmm13            # xmm12 = xmm12[0],xmm13[0]
     aed:      	mulps	xmm10, xmm12
     af1:      	addps	xmm10, xmm7
     af5:      	movaps	xmm7, xmm2
     af8:      	mulps	xmm7, xmm12
     afc:      	movaps	xmm13, xmm3
     b00:      	mulps	xmm13, xmm8
     b04:      	movaps	xmm5, xmm2
     b07:      	mulps	xmm5, xmm8
     b0b:      	movaps	xmm14, xmm4
     b0f:      	mulps	xmm8, xmm4
     b13:      	mulps	xmm4, xmm12
     b17:      	mulps	xmm12, xmm3
     b1b:      	mulps	xmm3, xmm11
     b1f:      	subps	xmm3, xmm7
     b22:      	addps	xmm3, xmm6
     b25:      	subps	xmm4, xmm13
     b29:      	addps	xmm4, xmm9
     b2d:      	mulps	xmm14, xmm11
     b31:      	subps	xmm5, xmm14
     b35:      	addps	xmm5, xmm10
     b39:      	addps	xmm8, xmm0
     b3d:      	mulps	xmm11, xmm2
     b41:      	addps	xmm11, xmm8
     b45:      	addps	xmm12, xmm11
     b49:      	subps	xmm1, xmm12
     b4d:      	movaps	xmm2, xmm3
     b50:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     b53:      	movaps	xmm6, xmm1
     b56:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     b59:      	shufps	xmm2, xmm6, 0x24        # xmm2 = xmm2[0,1],xmm6[2,0]
     b5d:      	movups	xmmword ptr [rdx + r10 + 0x20], xmm2
     b63:      	movaps	xmm2, xmm4
     b66:      	shufps	xmm2, xmm3, 0x11        # xmm2 = xmm2[1,0],xmm3[1,0]
     b6a:      	movaps	xmm6, xmm1
     b6d:      	shufps	xmm6, xmm5, 0x11        # xmm6 = xmm6[1,0],xmm5[1,0]
     b71:      	shufps	xmm2, xmm6, 0x22        # xmm2 = xmm2[2,0],xmm6[2,0]
     b75:      	movups	xmmword ptr [rdx + r10 + 0x60], xmm2
     b7b:      	movaps	xmm2, xmm3
     b7e:      	unpckhps	xmm2, xmm4              # xmm2 = xmm2[2],xmm4[2],xmm2[3],xmm4[3]
     b81:      	movaps	xmm6, xmm5
     b84:      	unpckhps	xmm6, xmm1              # xmm6 = xmm6[2],xmm1[2],xmm6[3],xmm1[3]
     b87:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
     b8a:      	movups	xmmword ptr [rdx + r10 + 0xa0], xmm2
     b93:      	shufps	xmm4, xmm3, 0xff        # xmm4 = xmm4[3,3],xmm3[3,3]
     b97:      	shufps	xmm1, xmm5, 0xff        # xmm1 = xmm1[3,3],xmm5[3,3]
     b9b:      	shufps	xmm4, xmm1, 0x22        # xmm4 = xmm4[2,0],xmm1[2,0]
     b9f:      	movups	xmmword ptr [rdx + r10 + 0xe0], xmm4
     ba8:      	movss	xmm1, dword ptr [r9 + 2*r10]
     bae:      	movss	xmm2, dword ptr [r9 + 2*r10 - 0x80]
     bb5:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     bb8:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x100]
     bc2:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x180]
     bcc:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     bd0:      	movlhps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0]
     bd4:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x4c]
     bdb:      	movss	xmm2, dword ptr [r9 + 2*r10 - 0xcc]
     be5:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     be8:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x14c]
     bf2:      	movss	xmm4, dword ptr [r9 + 2*r10 - 0x1cc]
     bfc:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
     bff:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     c02:      	movss	xmm2, dword ptr [r9 + 2*r10 - 0x1c8]
     c0c:      	movss	xmm3, dword ptr [r9 + 2*r10 - 0x1c4]
     c16:      	movss	xmm1, dword ptr [r9 + 2*r10 - 0x1c0]
     c20:      	movaps	xmm5, xmm8
     c24:      	movaps	xmm7, xmm8
     c28:      	movss	xmm6, dword ptr [r9 + 2*r10 - 0x40]
     c2f:      	movss	xmm9, dword ptr [r9 + 2*r10 - 0xc0]
     c39:      	unpcklps	xmm9, xmm6              # xmm9 = xmm9[0],xmm6[0],xmm9[1],xmm6[1]
     c3d:      	movss	xmm6, dword ptr [r9 + 2*r10 - 0x140]
     c47:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
     c4a:      	movlhps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0]
     c4e:      	movaps	xmm6, xmm1
     c51:      	movaps	xmm9, xmm1
     c55:      	movaps	xmm10, xmm1
     c59:      	mulps	xmm1, xmm8
     c5d:      	movaps	xmm11, xmm8
     c61:      	mulps	xmm11, xmm4
     c65:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x48]
     c6c:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0xc8]
     c76:      	unpcklps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0],xmm12[1],xmm8[1]
     c7a:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x148]
     c84:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     c88:      	movlhps	xmm2, xmm12             # xmm2 = xmm2[0],xmm12[0]
     c8c:      	mulps	xmm5, xmm2
     c8f:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x44]
     c96:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0xc4]
     ca0:      	unpcklps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0],xmm12[1],xmm8[1]
     ca4:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x144]
     cae:      	unpcklps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0],xmm3[1],xmm8[1]
     cb2:      	movlhps	xmm3, xmm12             # xmm3 = xmm3[0],xmm12[0]
     cb6:      	mulps	xmm7, xmm3
     cb9:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0xc]
     cc0:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0x8c]
     cca:      	unpcklps	xmm12, xmm8             # xmm12 = xmm12[0],xmm8[0],xmm12[1],xmm8[1]
     cce:      	movss	xmm13, dword ptr [r9 + 2*r10 - 0x10c]
     cd8:      	movss	xmm8, dword ptr [r9 + 2*r10 - 0x18c]
     ce2:      	unpcklps	xmm8, xmm13             # xmm8 = xmm8[0],xmm13[0],xmm8[1],xmm13[1]
     ce6:      	movlhps	xmm8, xmm12             # xmm8 = xmm8[0],xmm12[0]
     cea:      	mulps	xmm6, xmm8
     cee:      	addps	xmm6, xmm11
     cf2:      	movss	xmm11, dword ptr [r9 + 2*r10 - 0x8]
     cf9:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0x88]
     d03:      	unpcklps	xmm12, xmm11            # xmm12 = xmm12[0],xmm11[0],xmm12[1],xmm11[1]
     d07:      	movss	xmm13, dword ptr [r9 + 2*r10 - 0x108]
     d11:      	movss	xmm11, dword ptr [r9 + 2*r10 - 0x188]
     d1b:      	unpcklps	xmm11, xmm13            # xmm11 = xmm11[0],xmm13[0],xmm11[1],xmm13[1]
     d1f:      	movlhps	xmm11, xmm12            # xmm11 = xmm11[0],xmm12[0]
     d23:      	mulps	xmm9, xmm11
     d27:      	addps	xmm9, xmm5
     d2b:      	movss	xmm5, dword ptr [r9 + 2*r10 - 0x4]
     d32:      	movss	xmm13, dword ptr [r9 + 2*r10 - 0x84]
     d3c:      	unpcklps	xmm13, xmm5             # xmm13 = xmm13[0],xmm5[0],xmm13[1],xmm5[1]
     d40:      	movss	xmm5, dword ptr [r9 + 2*r10 - 0x104]
     d4a:      	movss	xmm12, dword ptr [r9 + 2*r10 - 0x184]
     d54:      	unpcklps	xmm12, xmm5             # xmm12 = xmm12[0],xmm5[0],xmm12[1],xmm5[1]
     d58:      	movlhps	xmm12, xmm13            # xmm12 = xmm12[0],xmm13[0]
     d5c:      	mulps	xmm10, xmm12
     d60:      	addps	xmm10, xmm7
     d64:      	movaps	xmm7, xmm2
     d67:      	mulps	xmm7, xmm12
     d6b:      	movaps	xmm13, xmm3
     d6f:      	mulps	xmm13, xmm8
     d73:      	movaps	xmm5, xmm2
     d76:      	mulps	xmm5, xmm8
     d7a:      	movaps	xmm14, xmm4
     d7e:      	mulps	xmm8, xmm4
     d82:      	mulps	xmm4, xmm12
     d86:      	mulps	xmm12, xmm3
     d8a:      	mulps	xmm3, xmm11
     d8e:      	subps	xmm3, xmm7
     d91:      	addps	xmm3, xmm6
     d94:      	subps	xmm4, xmm13
     d98:      	addps	xmm4, xmm9
     d9c:      	mulps	xmm14, xmm11
     da0:      	subps	xmm5, xmm14
     da4:      	addps	xmm5, xmm10
     da8:      	addps	xmm8, xmm0
     dac:      	mulps	xmm11, xmm2
     db0:      	addps	xmm11, xmm8
     db4:      	addps	xmm12, xmm11
     db8:      	subps	xmm1, xmm12
     dbc:      	movaps	xmm2, xmm3
     dbf:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     dc2:      	movaps	xmm6, xmm1
     dc5:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     dc8:      	shufps	xmm2, xmm6, 0x24        # xmm2 = xmm2[0,1],xmm6[2,0]
     dcc:      	movups	xmmword ptr [rdx + r10 + 0x30], xmm2
     dd2:      	movaps	xmm2, xmm4
     dd5:      	shufps	xmm2, xmm3, 0x11        # xmm2 = xmm2[1,0],xmm3[1,0]
     dd9:      	movaps	xmm6, xmm1
     ddc:      	shufps	xmm6, xmm5, 0x11        # xmm6 = xmm6[1,0],xmm5[1,0]
     de0:      	shufps	xmm2, xmm6, 0x22        # xmm2 = xmm2[2,0],xmm6[2,0]
     de4:      	movups	xmmword ptr [rdx + r10 + 0x70], xmm2
     dea:      	movaps	xmm2, xmm3
     ded:      	unpckhps	xmm2, xmm4              # xmm2 = xmm2[2],xmm4[2],xmm2[3],xmm4[3]
     df0:      	movaps	xmm6, xmm5
     df3:      	unpckhps	xmm6, xmm1              # xmm6 = xmm6[2],xmm1[2],xmm6[3],xmm1[3]
     df6:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
     df9:      	movups	xmmword ptr [rdx + r10 + 0xb0], xmm2
     e02:      	shufps	xmm4, xmm3, 0xff        # xmm4 = xmm4[3,3],xmm3[3,3]
     e06:      	shufps	xmm1, xmm5, 0xff        # xmm1 = xmm1[3,3],xmm5[3,3]
     e0a:      	shufps	xmm4, xmm1, 0x22        # xmm4 = xmm4[2,0],xmm1[2,0]
     e0e:      	movups	xmmword ptr [rdx + r10 + 0xf0], xmm4
     e17:      	add	r10, 0x100
     e1e:      	add	r11, -0x4
     e22:      	jne	0x450 <mag_hamilton_Quatf4_independent+0x450>
     e28:      	cmp	r8, rax
     e2b:      	je	0x3f7 <mag_hamilton_Quatf4_independent+0x3f7>
     e31:      	jmp	0x78 <mag_hamilton_Quatf4_independent+0x78>

0000000000000000 <dex_rotateSSE2_Quatf4_independent>:
       0:      	sub	rsp, 0x78
       4:      	movaps	xmmword ptr [rsp + 0x60], xmm12
       a:      	movaps	xmmword ptr [rsp + 0x50], xmm11
      10:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      16:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      1c:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      22:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      27:      	movaps	xmmword ptr [rsp], xmm6
      2b:      	test	r8, r8
      2e:      	je	0x104 <dex_rotateSSE2_Quatf4_independent+0x104>
      34:      	add	rcx, 0x70
      38:      	add	rdx, 0x20
      3c:      	nop	dword ptr [rax]
      40:      	movaps	xmm0, xmmword ptr [rcx - 0x10]
      44:      	movaps	xmm7, xmmword ptr [rcx - 0x20]
      48:      	movaps	xmm6, xmmword ptr [rcx - 0x70]
      4c:      	movaps	xmm4, xmmword ptr [rcx - 0x60]
      50:      	movaps	xmm5, xmmword ptr [rcx - 0x50]
      54:      	movaps	xmm1, xmmword ptr [rcx - 0x30]
      58:      	movaps	xmm3, xmm0
      5b:      	mulps	xmm3, xmm4
      5e:      	movaps	xmm2, xmm7
      61:      	mulps	xmm2, xmm5
      64:      	subps	xmm2, xmm3
      67:      	movaps	xmm8, xmm1
      6b:      	mulps	xmm8, xmm5
      6f:      	movaps	xmm3, xmm0
      72:      	mulps	xmm3, xmm6
      75:      	subps	xmm3, xmm8
      79:      	addps	xmm2, xmm2
      7c:      	movaps	xmm8, xmmword ptr [rcx]
      80:      	movaps	xmm9, xmm8
      84:      	mulps	xmm9, xmm2
      88:      	movaps	xmm11, xmm0
      8c:      	movaps	xmm10, xmm7
      90:      	mulps	xmm0, xmm2
      93:      	mulps	xmm2, xmm7
      96:      	mulps	xmm7, xmm6
      99:      	movaps	xmm12, xmm1
      9d:      	mulps	xmm12, xmm4
      a1:      	subps	xmm12, xmm7
      a5:      	addps	xmm3, xmm3
      a8:      	addps	xmm12, xmm12
      ac:      	addps	xmm9, xmm6
      b0:      	movaps	xmm6, xmm8
      b4:      	mulps	xmm6, xmm3
      b7:      	mulps	xmm8, xmm12
      bb:      	addps	xmm6, xmm4
      be:      	addps	xmm8, xmm5
      c2:      	mulps	xmm11, xmm3
      c6:      	mulps	xmm10, xmm12
      ca:      	subps	xmm10, xmm11
      ce:      	addps	xmm10, xmm9
      d2:      	mulps	xmm12, xmm1
      d6:      	subps	xmm0, xmm12
      da:      	addps	xmm0, xmm6
      dd:      	mulps	xmm3, xmm1
      e0:      	subps	xmm3, xmm2
      e3:      	addps	xmm3, xmm8
      e7:      	movaps	xmmword ptr [rdx - 0x20], xmm10
      ec:      	movaps	xmmword ptr [rdx - 0x10], xmm0
      f0:      	movaps	xmmword ptr [rdx], xmm3
      f3:      	sub	rcx, -0x80
      f7:      	add	rdx, 0x30
      fb:      	dec	r8
      fe:      	jne	0x40 <dex_rotateSSE2_Quatf4_independent+0x40>
     104:      	movaps	xmm6, xmmword ptr [rsp]
     108:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     10d:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     113:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     119:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     11f:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     125:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     12b:      	add	rsp, 0x78
     12f:      	ret

0000000000000000 <mag_rotateSSE2_Quatf4_independent>:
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
      37:      	je	0x34b <mag_rotateSSE2_Quatf4_independent+0x34b>
      3d:      	cmp	r8, 0x4
      41:      	jb	0x6a <mag_rotateSSE2_Quatf4_independent+0x6a>
      43:      	mov	rax, r8
      46:      	shl	rax, 0x7
      4a:      	add	rax, rcx
      4d:      	cmp	rdx, rax
      50:      	jae	0x380 <mag_rotateSSE2_Quatf4_independent+0x380>
      56:      	lea	rax, [r8 + 2*r8]
      5a:      	shl	rax, 0x4
      5e:      	add	rax, rdx
      61:      	cmp	rcx, rax
      64:      	jae	0x380 <mag_rotateSSE2_Quatf4_independent+0x380>
      6a:      	xor	eax, eax
      6c:      	mov	r9, rax
      6f:      	shl	r9, 0x7
      73:      	add	rcx, r9
      76:      	add	rcx, 0x7c
      7a:      	lea	r9, [rax + 2*rax]
      7e:      	shl	r9, 0x4
      82:      	add	rdx, r9
      85:      	add	rdx, 0x2c
      89:      	sub	r8, rax
      8c:      	nop	dword ptr [rax]
      90:      	movss	xmm4, dword ptr [rcx - 0x74]
      95:      	movss	xmm2, dword ptr [rcx - 0x3c]
      9a:      	movss	xmm0, dword ptr [rcx - 0x30]
      9f:      	movsd	xmm3, qword ptr [rcx - 0x38]
      a4:      	movsd	xmm6, qword ptr [rcx - 0x7c]
      a9:      	movsd	xmm7, qword ptr [rcx - 0x78]
      ae:      	movaps	xmm1, xmm6
      b1:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
      b5:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
      b9:      	movaps	xmm5, xmm2
      bc:      	mulps	xmm1, xmm3
      bf:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
      c3:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
      c7:      	mulps	xmm7, xmm5
      ca:      	subps	xmm1, xmm7
      cd:      	addps	xmm1, xmm1
      d0:      	movaps	xmm7, xmm0
      d3:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
      d6:      	movaps	xmm8, xmm6
      da:      	mulps	xmm7, xmm1
      dd:      	addps	xmm7, xmm6
      e0:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
      e4:      	mulss	xmm6, xmm2
      e8:      	mulss	xmm8, xmm3
      ed:      	subss	xmm6, xmm8
      f2:      	addss	xmm6, xmm6
      f6:      	mulss	xmm0, xmm6
      fa:      	movaps	xmm8, xmm6
      fe:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     102:      	mulps	xmm8, xmm3
     106:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     10a:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     10e:      	mulps	xmm6, xmm5
     111:      	addss	xmm0, xmm4
     115:      	subps	xmm8, xmm6
     119:      	mulss	xmm3, xmm1
     11d:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     121:      	addps	xmm8, xmm7
     125:      	mulss	xmm1, xmm2
     129:      	subss	xmm1, xmm3
     12d:      	addss	xmm1, xmm0
     131:      	movlps	qword ptr [rdx - 0x2c], xmm8
     136:      	movss	dword ptr [rdx - 0x24], xmm1
     13b:      	movss	xmm4, dword ptr [rcx - 0x64]
     140:      	movss	xmm2, dword ptr [rcx - 0x2c]
     145:      	movss	xmm0, dword ptr [rcx - 0x20]
     14a:      	movsd	xmm3, qword ptr [rcx - 0x28]
     14f:      	movsd	xmm6, qword ptr [rcx - 0x6c]
     154:      	movsd	xmm7, qword ptr [rcx - 0x68]
     159:      	movaps	xmm1, xmm6
     15c:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     160:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     164:      	movaps	xmm5, xmm2
     167:      	mulps	xmm1, xmm3
     16a:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     16e:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     172:      	mulps	xmm7, xmm5
     175:      	subps	xmm1, xmm7
     178:      	addps	xmm1, xmm1
     17b:      	movaps	xmm7, xmm0
     17e:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     181:      	movaps	xmm8, xmm6
     185:      	mulps	xmm7, xmm1
     188:      	addps	xmm7, xmm6
     18b:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     18f:      	mulss	xmm6, xmm2
     193:      	mulss	xmm8, xmm3
     198:      	subss	xmm6, xmm8
     19d:      	addss	xmm6, xmm6
     1a1:      	mulss	xmm0, xmm6
     1a5:      	movaps	xmm8, xmm6
     1a9:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     1ad:      	mulps	xmm8, xmm3
     1b1:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     1b5:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     1b9:      	mulps	xmm6, xmm5
     1bc:      	addss	xmm0, xmm4
     1c0:      	subps	xmm8, xmm6
     1c4:      	mulss	xmm3, xmm1
     1c8:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     1cc:      	addps	xmm8, xmm7
     1d0:      	mulss	xmm1, xmm2
     1d4:      	subss	xmm1, xmm3
     1d8:      	addss	xmm1, xmm0
     1dc:      	movlps	qword ptr [rdx - 0x20], xmm8
     1e1:      	movss	dword ptr [rdx - 0x18], xmm1
     1e6:      	movss	xmm4, dword ptr [rcx - 0x54]
     1eb:      	movss	xmm2, dword ptr [rcx - 0x1c]
     1f0:      	movss	xmm0, dword ptr [rcx - 0x10]
     1f5:      	movsd	xmm3, qword ptr [rcx - 0x18]
     1fa:      	movsd	xmm6, qword ptr [rcx - 0x5c]
     1ff:      	movsd	xmm7, qword ptr [rcx - 0x58]
     204:      	movaps	xmm1, xmm6
     207:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     20b:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     20f:      	movaps	xmm5, xmm2
     212:      	mulps	xmm1, xmm3
     215:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     219:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     21d:      	mulps	xmm7, xmm5
     220:      	subps	xmm1, xmm7
     223:      	addps	xmm1, xmm1
     226:      	movaps	xmm7, xmm0
     229:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     22c:      	movaps	xmm8, xmm6
     230:      	mulps	xmm7, xmm1
     233:      	addps	xmm7, xmm6
     236:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     23a:      	mulss	xmm6, xmm2
     23e:      	mulss	xmm8, xmm3
     243:      	subss	xmm6, xmm8
     248:      	addss	xmm6, xmm6
     24c:      	mulss	xmm0, xmm6
     250:      	movaps	xmm8, xmm6
     254:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     258:      	mulps	xmm8, xmm3
     25c:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     260:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     264:      	mulps	xmm6, xmm5
     267:      	addss	xmm0, xmm4
     26b:      	subps	xmm8, xmm6
     26f:      	mulss	xmm3, xmm1
     273:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     277:      	addps	xmm8, xmm7
     27b:      	mulss	xmm1, xmm2
     27f:      	subss	xmm1, xmm3
     283:      	addss	xmm1, xmm0
     287:      	movlps	qword ptr [rdx - 0x14], xmm8
     28c:      	movss	dword ptr [rdx - 0xc], xmm1
     291:      	movss	xmm4, dword ptr [rcx - 0x44]
     296:      	movss	xmm2, dword ptr [rcx - 0xc]
     29b:      	movss	xmm0, dword ptr [rcx]
     29f:      	movsd	xmm3, qword ptr [rcx - 0x8]
     2a4:      	movsd	xmm6, qword ptr [rcx - 0x4c]
     2a9:      	movsd	xmm7, qword ptr [rcx - 0x48]
     2ae:      	movaps	xmm1, xmm6
     2b1:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     2b5:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     2b9:      	movaps	xmm5, xmm2
     2bc:      	mulps	xmm1, xmm3
     2bf:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     2c3:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     2c7:      	mulps	xmm7, xmm5
     2ca:      	subps	xmm1, xmm7
     2cd:      	addps	xmm1, xmm1
     2d0:      	movaps	xmm7, xmm0
     2d3:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     2d6:      	movaps	xmm8, xmm6
     2da:      	mulps	xmm7, xmm1
     2dd:      	addps	xmm7, xmm6
     2e0:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     2e4:      	mulss	xmm6, xmm2
     2e8:      	mulss	xmm8, xmm3
     2ed:      	subss	xmm6, xmm8
     2f2:      	addss	xmm6, xmm6
     2f6:      	mulss	xmm0, xmm6
     2fa:      	movaps	xmm8, xmm6
     2fe:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     302:      	mulps	xmm8, xmm3
     306:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     30a:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     30e:      	mulps	xmm6, xmm5
     311:      	addss	xmm0, xmm4
     315:      	subps	xmm8, xmm6
     319:      	mulss	xmm3, xmm1
     31d:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     321:      	addps	xmm8, xmm7
     325:      	mulss	xmm1, xmm2
     329:      	subss	xmm1, xmm3
     32d:      	addss	xmm1, xmm0
     331:      	movlps	qword ptr [rdx - 0x8], xmm8
     336:      	movss	dword ptr [rdx], xmm1
     33a:      	sub	rcx, -0x80
     33e:      	add	rdx, 0x30
     342:      	dec	r8
     345:      	jne	0x90 <mag_rotateSSE2_Quatf4_independent+0x90>
     34b:      	movaps	xmm6, xmmword ptr [rsp]
     34f:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     354:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     35a:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     360:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     366:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     36c:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     372:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     378:      	add	rsp, 0x88
     37f:      	ret
     380:      	mov	rax, r8
     383:      	and	rax, -0x4
     387:      	lea	r9, [rcx + 0x1fc]
     38e:      	mov	r10, rax
     391:      	mov	r11, rdx
     394:      	nop	word ptr cs:[rax + rax]
     3a0:      	movss	xmm2, dword ptr [r9 - 0x7c]
     3a6:      	movss	xmm0, dword ptr [r9 - 0xfc]
     3af:      	movss	xmm3, dword ptr [r9 - 0x17c]
     3b8:      	movss	xmm1, dword ptr [r9 - 0x1fc]
     3c1:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     3c4:      	movss	xmm4, dword ptr [r9 - 0x1f8]
     3cd:      	movss	xmm6, dword ptr [r9 - 0x1f4]
     3d6:      	movss	xmm2, dword ptr [r9 - 0x1bc]
     3df:      	unpcklps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0],xmm1[1],xmm3[1]
     3e2:      	movss	xmm3, dword ptr [r9 - 0x78]
     3e8:      	movss	xmm5, dword ptr [r9 - 0xf8]
     3f1:      	movss	xmm7, dword ptr [r9 - 0x178]
     3fa:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     3fd:      	unpcklps	xmm4, xmm7              # xmm4 = xmm4[0],xmm7[0],xmm4[1],xmm7[1]
     400:      	movss	xmm3, dword ptr [r9 - 0x74]
     406:      	movss	xmm7, dword ptr [r9 - 0xf4]
     40f:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     412:      	movss	xmm3, dword ptr [r9 - 0x174]
     41b:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     41e:      	movss	xmm3, dword ptr [r9 - 0x38]
     424:      	movlhps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0]
     427:      	movss	xmm0, dword ptr [r9 - 0xb8]
     430:      	unpcklps	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0],xmm0[1],xmm3[1]
     433:      	movss	xmm3, dword ptr [r9 - 0x138]
     43c:      	movlhps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     43f:      	movss	xmm5, dword ptr [r9 - 0x1b8]
     448:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     44b:      	movss	xmm3, dword ptr [r9 - 0x34]
     451:      	movlhps	xmm6, xmm7              # xmm6 = xmm6[0],xmm7[0]
     454:      	movss	xmm7, dword ptr [r9 - 0xb4]
     45d:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     460:      	movss	xmm8, dword ptr [r9 - 0x134]
     469:      	movlhps	xmm5, xmm0              # xmm5 = xmm5[0],xmm0[0]
     46c:      	movss	xmm3, dword ptr [r9 - 0x1b4]
     475:      	unpcklps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0],xmm3[1],xmm8[1]
     479:      	movss	xmm0, dword ptr [r9 - 0x3c]
     47f:      	movlhps	xmm3, xmm7              # xmm3 = xmm3[0],xmm7[0]
     482:      	movss	xmm7, dword ptr [r9 - 0xbc]
     48b:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     48e:      	movss	xmm8, dword ptr [r9 - 0x13c]
     497:      	movaps	xmm0, xmm1
     49a:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     49e:      	movlhps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0]
     4a1:      	movaps	xmm8, xmm6
     4a5:      	mulps	xmm0, xmm3
     4a8:      	mulps	xmm8, xmm2
     4ac:      	movaps	xmm7, xmm4
     4af:      	mulps	xmm7, xmm2
     4b2:      	subps	xmm0, xmm8
     4b6:      	movaps	xmm8, xmm1
     4ba:      	mulps	xmm8, xmm5
     4be:      	movss	xmm9, dword ptr [r9 - 0x30]
     4c4:      	subps	xmm7, xmm8
     4c8:      	movss	xmm10, dword ptr [r9 - 0xb0]
     4d1:      	movss	xmm11, dword ptr [r9 - 0x130]
     4da:      	movss	xmm8, dword ptr [r9 - 0x1b0]
     4e3:      	unpcklps	xmm10, xmm9             # xmm10 = xmm10[0],xmm9[0],xmm10[1],xmm9[1]
     4e7:      	unpcklps	xmm8, xmm11             # xmm8 = xmm8[0],xmm11[0],xmm8[1],xmm11[1]
     4eb:      	movlhps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0]
     4ef:      	movaps	xmm9, xmm8
     4f3:      	addps	xmm7, xmm7
     4f6:      	movaps	xmm10, xmm8
     4fa:      	mulps	xmm8, xmm7
     4fe:      	addps	xmm8, xmm6
     502:      	addps	xmm0, xmm0
     505:      	mulps	xmm10, xmm0
     509:      	addps	xmm10, xmm4
     50d:      	mulps	xmm6, xmm5
     510:      	mulps	xmm4, xmm3
     513:      	subps	xmm6, xmm4
     516:      	addps	xmm6, xmm6
     519:      	mulps	xmm9, xmm6
     51d:      	movaps	xmm4, xmm3
     520:      	mulps	xmm3, xmm6
     523:      	mulps	xmm6, xmm5
     526:      	mulps	xmm5, xmm7
     529:      	mulps	xmm4, xmm0
     52c:      	addps	xmm9, xmm1
     530:      	subps	xmm5, xmm4
     533:      	mulps	xmm7, xmm2
     536:      	subps	xmm3, xmm7
     539:      	addps	xmm5, xmm9
     53d:      	addps	xmm3, xmm10
     541:      	mulps	xmm0, xmm2
     544:      	subps	xmm0, xmm6
     547:      	addps	xmm0, xmm8
     54b:      	movss	dword ptr [r11], xmm5
     550:      	movss	dword ptr [r11 + 0x4], xmm3
     556:      	movaps	xmm1, xmm3
     559:      	shufps	xmm1, xmm5, 0x11        # xmm1 = xmm1[1,0],xmm5[1,0]
     55d:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
     561:      	movaps	xmm2, xmm5
     564:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     567:      	movlps	qword ptr [r11 + 0x30], xmm1
     56c:      	movlps	qword ptr [r11 + 0x60], xmm2
     571:      	shufps	xmm3, xmm5, 0xff        # xmm3 = xmm3[3,3],xmm5[3,3]
     575:      	shufps	xmm3, xmm5, 0xe2        # xmm3 = xmm3[2,0],xmm5[2,3]
     579:      	movlps	qword ptr [r11 + 0x90], xmm3
     581:      	movss	dword ptr [r11 + 0x8], xmm0
     587:      	movss	xmm2, dword ptr [r9 - 0x6c]
     58d:      	movss	xmm3, dword ptr [r9 - 0xec]
     596:      	movss	xmm4, dword ptr [r9 - 0x16c]
     59f:      	movss	xmm1, dword ptr [r9 - 0x1ec]
     5a8:      	movss	xmm5, dword ptr [r9 - 0x1e8]
     5b1:      	movss	xmm7, dword ptr [r9 - 0x1e4]
     5ba:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     5bd:      	movss	xmm2, dword ptr [r9 - 0x1ac]
     5c6:      	movss	xmm6, dword ptr [r9 - 0x68]
     5cc:      	movss	xmm8, dword ptr [r9 - 0xe8]
     5d5:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     5d8:      	unpcklps	xmm8, xmm6              # xmm8 = xmm8[0],xmm6[0],xmm8[1],xmm6[1]
     5dc:      	movss	xmm4, dword ptr [r9 - 0x168]
     5e5:      	movss	xmm6, dword ptr [r9 - 0x64]
     5eb:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     5ee:      	movss	xmm4, dword ptr [r9 - 0xe4]
     5f7:      	unpcklps	xmm4, xmm6              # xmm4 = xmm4[0],xmm6[0],xmm4[1],xmm6[1]
     5fa:      	movss	xmm6, dword ptr [r9 - 0x164]
     603:      	unpcklps	xmm7, xmm6              # xmm7 = xmm7[0],xmm6[0],xmm7[1],xmm6[1]
     606:      	movss	xmm6, dword ptr [r9 - 0x28]
     60c:      	movss	xmm9, dword ptr [r9 - 0xa8]
     615:      	unpcklps	xmm9, xmm6              # xmm9 = xmm9[0],xmm6[0],xmm9[1],xmm6[1]
     619:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
     61c:      	movss	xmm3, dword ptr [r9 - 0x128]
     625:      	movss	xmm6, dword ptr [r9 - 0x1a8]
     62e:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     631:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     635:      	movss	xmm3, dword ptr [r9 - 0x24]
     63b:      	movss	xmm8, dword ptr [r9 - 0xa4]
     644:      	unpcklps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0],xmm8[1],xmm3[1]
     648:      	movlhps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0]
     64b:      	movss	xmm4, dword ptr [r9 - 0x124]
     654:      	movss	xmm3, dword ptr [r9 - 0x1a4]
     65d:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     660:      	movlhps	xmm6, xmm9              # xmm6 = xmm6[0],xmm9[0]
     664:      	movlhps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0]
     668:      	movss	xmm8, dword ptr [r9 - 0x2c]
     66e:      	movss	xmm9, dword ptr [r9 - 0xac]
     677:      	movaps	xmm4, xmm1
     67a:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     67e:      	movss	xmm8, dword ptr [r9 - 0x12c]
     687:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     68b:      	mulps	xmm4, xmm3
     68e:      	movlhps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0]
     692:      	movaps	xmm12, xmm7
     696:      	movaps	xmm8, xmm5
     69a:      	mulps	xmm8, xmm2
     69e:      	movaps	xmm10, xmm1
     6a2:      	movss	xmm9, dword ptr [r9 - 0x20]
     6a8:      	movss	xmm11, dword ptr [r9 - 0xa0]
     6b1:      	mulps	xmm10, xmm6
     6b5:      	unpcklps	xmm11, xmm9             # xmm11 = xmm11[0],xmm9[0],xmm11[1],xmm9[1]
     6b9:      	movss	xmm13, dword ptr [r9 - 0x120]
     6c2:      	movss	xmm9, dword ptr [r9 - 0x1a0]
     6cb:      	subps	xmm8, xmm10
     6cf:      	unpcklps	xmm9, xmm13             # xmm9 = xmm9[0],xmm13[0],xmm9[1],xmm13[1]
     6d3:      	movlhps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0]
     6d7:      	movaps	xmm11, xmm9
     6db:      	addps	xmm8, xmm8
     6df:      	movaps	xmm10, xmm9
     6e3:      	mulps	xmm9, xmm8
     6e7:      	addps	xmm9, xmm7
     6eb:      	mulps	xmm12, xmm2
     6ef:      	subps	xmm4, xmm12
     6f3:      	addps	xmm4, xmm4
     6f6:      	mulps	xmm7, xmm6
     6f9:      	mulps	xmm10, xmm4
     6fd:      	addps	xmm10, xmm5
     701:      	mulps	xmm5, xmm3
     704:      	subps	xmm7, xmm5
     707:      	addps	xmm7, xmm7
     70a:      	movaps	xmm5, xmm3
     70d:      	mulps	xmm11, xmm7
     711:      	mulps	xmm3, xmm7
     714:      	mulps	xmm7, xmm6
     717:      	addps	xmm11, xmm1
     71b:      	mulps	xmm6, xmm8
     71f:      	mulps	xmm5, xmm4
     722:      	subps	xmm6, xmm5
     725:      	addps	xmm6, xmm11
     729:      	mulps	xmm8, xmm2
     72d:      	subps	xmm3, xmm8
     731:      	mulps	xmm4, xmm2
     734:      	addps	xmm3, xmm10
     738:      	subps	xmm4, xmm7
     73b:      	addps	xmm4, xmm9
     73f:      	movss	dword ptr [r11 + 0xc], xmm6
     745:      	movaps	xmm1, xmm6
     748:      	shufps	xmm1, xmm0, 0x11        # xmm1 = xmm1[1,0],xmm0[1,0]
     74c:      	movaps	xmm2, xmm4
     74f:      	shufps	xmm2, xmm3, 0x11        # xmm2 = xmm2[1,0],xmm3[1,0]
     753:      	shufps	xmm1, xmm2, 0x22        # xmm1 = xmm1[2,0],xmm2[2,0]
     757:      	movaps	xmm2, xmm0
     75a:      	unpckhps	xmm2, xmm6              # xmm2 = xmm2[2],xmm6[2],xmm2[3],xmm6[3]
     75d:      	movaps	xmm5, xmm3
     760:      	movups	xmmword ptr [r11 + 0x38], xmm1
     765:      	unpckhps	xmm5, xmm4              # xmm5 = xmm5[2],xmm4[2],xmm5[3],xmm4[3]
     768:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     76b:      	shufps	xmm6, xmm0, 0xff        # xmm6 = xmm6[3,3],xmm0[3,3]
     76f:      	movups	xmmword ptr [r11 + 0x68], xmm2
     774:      	movaps	xmm0, xmm4
     777:      	shufps	xmm0, xmm3, 0xff        # xmm0 = xmm0[3,3],xmm3[3,3]
     77b:      	shufps	xmm6, xmm0, 0x22        # xmm6 = xmm6[2,0],xmm0[2,0]
     77f:      	movups	xmmword ptr [r11 + 0x98], xmm6
     787:      	movss	dword ptr [r11 + 0x10], xmm3
     78d:      	movss	dword ptr [r11 + 0x14], xmm4
     793:      	movss	xmm1, dword ptr [r9 - 0x5c]
     799:      	movss	xmm0, dword ptr [r9 - 0xdc]
     7a2:      	movss	xmm3, dword ptr [r9 - 0x15c]
     7ab:      	movss	xmm2, dword ptr [r9 - 0x1dc]
     7b4:      	movss	xmm4, dword ptr [r9 - 0x1d8]
     7bd:      	unpcklps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     7c0:      	movss	xmm6, dword ptr [r9 - 0x1d4]
     7c9:      	movss	xmm1, dword ptr [r9 - 0x19c]
     7d2:      	movss	xmm5, dword ptr [r9 - 0x58]
     7d8:      	unpcklps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0],xmm2[1],xmm3[1]
     7db:      	movss	xmm3, dword ptr [r9 - 0xd8]
     7e4:      	unpcklps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0],xmm3[1],xmm5[1]
     7e7:      	movss	xmm5, dword ptr [r9 - 0x158]
     7f0:      	unpcklps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0],xmm4[1],xmm5[1]
     7f3:      	movss	xmm5, dword ptr [r9 - 0x54]
     7f9:      	movss	xmm7, dword ptr [r9 - 0xd4]
     802:      	movss	xmm8, dword ptr [r9 - 0x154]
     80b:      	unpcklps	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0],xmm7[1],xmm5[1]
     80e:      	unpcklps	xmm6, xmm8              # xmm6 = xmm6[0],xmm8[0],xmm6[1],xmm8[1]
     812:      	movss	xmm5, dword ptr [r9 - 0x18]
     818:      	movss	xmm8, dword ptr [r9 - 0x98]
     821:      	movlhps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0]
     824:      	unpcklps	xmm8, xmm5              # xmm8 = xmm8[0],xmm5[0],xmm8[1],xmm5[1]
     828:      	movss	xmm0, dword ptr [r9 - 0x118]
     831:      	movss	xmm5, dword ptr [r9 - 0x198]
     83a:      	movlhps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0]
     83d:      	unpcklps	xmm5, xmm0              # xmm5 = xmm5[0],xmm0[0],xmm5[1],xmm0[1]
     840:      	movss	xmm0, dword ptr [r9 - 0x14]
     846:      	movss	xmm9, dword ptr [r9 - 0x94]
     84f:      	movlhps	xmm6, xmm7              # xmm6 = xmm6[0],xmm7[0]
     852:      	unpcklps	xmm9, xmm0              # xmm9 = xmm9[0],xmm0[0],xmm9[1],xmm0[1]
     856:      	movss	xmm0, dword ptr [r9 - 0x114]
     85f:      	movss	xmm3, dword ptr [r9 - 0x194]
     868:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     86c:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
     86f:      	movlhps	xmm3, xmm9              # xmm3 = xmm3[0],xmm9[0]
     873:      	movss	xmm7, dword ptr [r9 - 0x1c]
     879:      	movaps	xmm0, xmm2
     87c:      	movss	xmm8, dword ptr [r9 - 0x9c]
     885:      	unpcklps	xmm8, xmm7              # xmm8 = xmm8[0],xmm7[0],xmm8[1],xmm7[1]
     889:      	movss	xmm7, dword ptr [r9 - 0x11c]
     892:      	mulps	xmm0, xmm3
     895:      	unpcklps	xmm1, xmm7              # xmm1 = xmm1[0],xmm7[0],xmm1[1],xmm7[1]
     898:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
     89c:      	movaps	xmm8, xmm6
     8a0:      	mulps	xmm8, xmm1
     8a4:      	movaps	xmm7, xmm4
     8a7:      	mulps	xmm7, xmm1
     8aa:      	movaps	xmm9, xmm2
     8ae:      	subps	xmm0, xmm8
     8b2:      	mulps	xmm9, xmm5
     8b6:      	subps	xmm7, xmm9
     8ba:      	movss	xmm8, dword ptr [r9 - 0x10]
     8c0:      	addps	xmm0, xmm0
     8c3:      	movss	xmm9, dword ptr [r9 - 0x90]
     8cc:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     8d0:      	movss	xmm10, dword ptr [r9 - 0x110]
     8d9:      	addps	xmm7, xmm7
     8dc:      	movss	xmm8, dword ptr [r9 - 0x190]
     8e5:      	unpcklps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0],xmm8[1],xmm10[1]
     8e9:      	movlhps	xmm8, xmm9              # xmm8 = xmm8[0],xmm9[0]
     8ed:      	movaps	xmm10, xmm8
     8f1:      	movaps	xmm9, xmm8
     8f5:      	mulps	xmm8, xmm7
     8f9:      	addps	xmm8, xmm6
     8fd:      	mulps	xmm9, xmm0
     901:      	addps	xmm9, xmm4
     905:      	mulps	xmm6, xmm5
     908:      	mulps	xmm4, xmm3
     90b:      	subps	xmm6, xmm4
     90e:      	addps	xmm6, xmm6
     911:      	mulps	xmm10, xmm6
     915:      	movaps	xmm4, xmm3
     918:      	mulps	xmm3, xmm6
     91b:      	mulps	xmm6, xmm5
     91e:      	addps	xmm10, xmm2
     922:      	mulps	xmm5, xmm7
     925:      	mulps	xmm4, xmm0
     928:      	subps	xmm5, xmm4
     92b:      	addps	xmm5, xmm10
     92f:      	mulps	xmm7, xmm1
     932:      	subps	xmm3, xmm7
     935:      	addps	xmm3, xmm9
     939:      	mulps	xmm0, xmm1
     93c:      	subps	xmm0, xmm6
     93f:      	addps	xmm0, xmm8
     943:      	movss	dword ptr [r11 + 0x18], xmm5
     949:      	movss	dword ptr [r11 + 0x1c], xmm3
     94f:      	movaps	xmm1, xmm3
     952:      	shufps	xmm1, xmm5, 0x11        # xmm1 = xmm1[1,0],xmm5[1,0]
     956:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
     95a:      	movlps	qword ptr [r11 + 0x48], xmm1
     95f:      	movaps	xmm1, xmm5
     962:      	unpckhps	xmm1, xmm3              # xmm1 = xmm1[2],xmm3[2],xmm1[3],xmm3[3]
     965:      	movlps	qword ptr [r11 + 0x78], xmm1
     96a:      	shufps	xmm3, xmm5, 0xff        # xmm3 = xmm3[3,3],xmm5[3,3]
     96e:      	shufps	xmm3, xmm5, 0xe2        # xmm3 = xmm3[2,0],xmm5[2,3]
     972:      	movlps	qword ptr [r11 + 0xa8], xmm3
     97a:      	movss	dword ptr [r11 + 0x20], xmm0
     980:      	movss	xmm1, dword ptr [r9 - 0x4c]
     986:      	movss	xmm3, dword ptr [r9 - 0xcc]
     98f:      	movss	xmm2, dword ptr [r9 - 0x14c]
     998:      	unpcklps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0],xmm3[1],xmm1[1]
     99b:      	movss	xmm1, dword ptr [r9 - 0x1cc]
     9a4:      	movss	xmm5, dword ptr [r9 - 0x1c8]
     9ad:      	movss	xmm7, dword ptr [r9 - 0x1c4]
     9b6:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
     9b9:      	movss	xmm2, dword ptr [r9 - 0x18c]
     9c2:      	movss	xmm4, dword ptr [r9 - 0x48]
     9c8:      	movss	xmm6, dword ptr [r9 - 0xc8]
     9d1:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
     9d4:      	movss	xmm4, dword ptr [r9 - 0x148]
     9dd:      	movss	xmm8, dword ptr [r9 - 0x44]
     9e3:      	movss	xmm9, dword ptr [r9 - 0xc4]
     9ec:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     9ef:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     9f3:      	movss	xmm4, dword ptr [r9 - 0x144]
     9fc:      	unpcklps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0],xmm7[1],xmm4[1]
     9ff:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
     a02:      	movss	xmm3, dword ptr [r9 - 0x8]
     a08:      	movss	xmm4, dword ptr [r9 - 0x88]
     a11:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     a14:      	movlhps	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0]
     a17:      	movss	xmm3, dword ptr [r9 - 0x108]
     a20:      	movss	xmm6, dword ptr [r9 - 0x188]
     a29:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     a2c:      	movlhps	xmm7, xmm9              # xmm7 = xmm7[0],xmm9[0]
     a30:      	movss	xmm3, dword ptr [r9 - 0x4]
     a36:      	movss	xmm8, dword ptr [r9 - 0x84]
     a3f:      	unpcklps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0],xmm8[1],xmm3[1]
     a43:      	movlhps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0]
     a46:      	movss	xmm4, dword ptr [r9 - 0x104]
     a4f:      	movss	xmm3, dword ptr [r9 - 0x184]
     a58:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     a5b:      	movlhps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0]
     a5f:      	movss	xmm4, dword ptr [r9 - 0xc]
     a65:      	movss	xmm8, dword ptr [r9 - 0x8c]
     a6e:      	unpcklps	xmm8, xmm4              # xmm8 = xmm8[0],xmm4[0],xmm8[1],xmm4[1]
     a72:      	movaps	xmm4, xmm1
     a75:      	movss	xmm9, dword ptr [r9 - 0x10c]
     a7e:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
     a82:      	movlhps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0]
     a86:      	mulps	xmm4, xmm3
     a89:      	movaps	xmm12, xmm7
     a8d:      	mulps	xmm12, xmm2
     a91:      	movaps	xmm8, xmm5
     a95:      	mulps	xmm8, xmm2
     a99:      	movaps	xmm10, xmm1
     a9d:      	mulps	xmm10, xmm6
     aa1:      	movss	xmm9, dword ptr [r9]
     aa6:      	movss	xmm11, dword ptr [r9 - 0x80]
     aac:      	unpcklps	xmm11, xmm9             # xmm11 = xmm11[0],xmm9[0],xmm11[1],xmm9[1]
     ab0:      	movss	xmm13, dword ptr [r9 - 0x100]
     ab9:      	movss	xmm9, dword ptr [r9 - 0x180]
     ac2:      	subps	xmm8, xmm10
     ac6:      	unpcklps	xmm9, xmm13             # xmm9 = xmm9[0],xmm13[0],xmm9[1],xmm13[1]
     aca:      	movlhps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0]
     ace:      	movaps	xmm11, xmm9
     ad2:      	addps	xmm8, xmm8
     ad6:      	movaps	xmm10, xmm9
     ada:      	mulps	xmm9, xmm8
     ade:      	addps	xmm9, xmm7
     ae2:      	subps	xmm4, xmm12
     ae6:      	addps	xmm4, xmm4
     ae9:      	mulps	xmm10, xmm4
     aed:      	mulps	xmm7, xmm6
     af0:      	addps	xmm10, xmm5
     af4:      	mulps	xmm5, xmm3
     af7:      	subps	xmm7, xmm5
     afa:      	addps	xmm7, xmm7
     afd:      	mulps	xmm11, xmm7
     b01:      	movaps	xmm5, xmm3
     b04:      	mulps	xmm3, xmm7
     b07:      	mulps	xmm7, xmm6
     b0a:      	mulps	xmm6, xmm8
     b0e:      	addps	xmm11, xmm1
     b12:      	mulps	xmm5, xmm4
     b15:      	subps	xmm6, xmm5
     b18:      	mulps	xmm8, xmm2
     b1c:      	addps	xmm6, xmm11
     b20:      	subps	xmm3, xmm8
     b24:      	mulps	xmm4, xmm2
     b27:      	subps	xmm4, xmm7
     b2a:      	addps	xmm3, xmm10
     b2e:      	addps	xmm4, xmm9
     b32:      	movss	dword ptr [r11 + 0x24], xmm6
     b38:      	movaps	xmm1, xmm6
     b3b:      	shufps	xmm1, xmm0, 0x11        # xmm1 = xmm1[1,0],xmm0[1,0]
     b3f:      	movaps	xmm2, xmm4
     b42:      	shufps	xmm2, xmm3, 0x11        # xmm2 = xmm2[1,0],xmm3[1,0]
     b46:      	movaps	xmm5, xmm0
     b49:      	shufps	xmm1, xmm2, 0x22        # xmm1 = xmm1[2,0],xmm2[2,0]
     b4d:      	unpckhps	xmm5, xmm6              # xmm5 = xmm5[2],xmm6[2],xmm5[3],xmm6[3]
     b50:      	movaps	xmm2, xmm3
     b53:      	unpckhps	xmm2, xmm4              # xmm2 = xmm2[2],xmm4[2],xmm2[3],xmm4[3]
     b56:      	movups	xmmword ptr [r11 + 0x50], xmm1
     b5b:      	movlhps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0]
     b5e:      	shufps	xmm6, xmm0, 0xff        # xmm6 = xmm6[3,3],xmm0[3,3]
     b62:      	movaps	xmm0, xmm4
     b65:      	movups	xmmword ptr [r11 + 0x80], xmm5
     b6d:      	shufps	xmm0, xmm3, 0xff        # xmm0 = xmm0[3,3],xmm3[3,3]
     b71:      	shufps	xmm6, xmm0, 0x22        # xmm6 = xmm6[2,0],xmm0[2,0]
     b75:      	movups	xmmword ptr [r11 + 0xb0], xmm6
     b7d:      	movss	dword ptr [r11 + 0x28], xmm3
     b83:      	movss	dword ptr [r11 + 0x2c], xmm4
     b89:      	add	r9, 0x200
     b90:      	add	r11, 0xc0
     b97:      	add	r10, -0x4
     b9b:      	jne	0x3a0 <mag_rotateSSE2_Quatf4_independent+0x3a0>
     ba1:      	cmp	r8, rax
     ba4:      	je	0x34b <mag_rotateSSE2_Quatf4_independent+0x34b>
     baa:      	jmp	0x6c <mag_rotateSSE2_Quatf4_independent+0x6c>

0000000000000000 <dex_inverse_Quatf4_independent>:
       0:      	sub	rsp, 0x28
       4:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       9:      	movaps	xmmword ptr [rsp], xmm6
       d:      	test	r8, r8
      10:      	je	0x85 <dex_inverse_Quatf4_independent+0x85>
      12:      	mov	eax, 0x30
      17:      	movaps	xmm0, xmmword ptr [rip] # 0x1e <dex_inverse_Quatf4_independent+0x1e>
		000000000000001a:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      1e:      	nop
      20:      	movaps	xmm1, xmmword ptr [rcx + rax - 0x30]
      25:      	movaps	xmm2, xmmword ptr [rcx + rax - 0x20]
      2a:      	movaps	xmm3, xmmword ptr [rcx + rax - 0x10]
      2f:      	movaps	xmm4, xmmword ptr [rcx + rax]
      33:      	movaps	xmm5, xmm3
      36:      	xorps	xmm5, xmm0
      39:      	movaps	xmm6, xmm2
      3c:      	xorps	xmm6, xmm0
      3f:      	movaps	xmm7, xmm1
      42:      	xorps	xmm7, xmm0
      45:      	mulps	xmm1, xmm1
      48:      	mulps	xmm2, xmm2
      4b:      	addps	xmm2, xmm1
      4e:      	mulps	xmm3, xmm3
      51:      	addps	xmm3, xmm2
      54:      	movaps	xmm1, xmm4
      57:      	mulps	xmm1, xmm4
      5a:      	addps	xmm1, xmm3
      5d:      	divps	xmm7, xmm1
      60:      	divps	xmm6, xmm1
      63:      	divps	xmm5, xmm1
      66:      	divps	xmm4, xmm1
      69:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm7
      6e:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm6
      73:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm5
      78:      	movaps	xmmword ptr [rdx + rax], xmm4
      7c:      	add	rax, 0x40
      80:      	dec	r8
      83:      	jne	0x20 <dex_inverse_Quatf4_independent+0x20>
      85:      	movaps	xmm6, xmmword ptr [rsp]
      89:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      8e:      	add	rsp, 0x28
      92:      	ret

0000000000000000 <mag_inverse_Quatf4_independent>:
       0:      	sub	rsp, 0x48
       4:      	movaps	xmmword ptr [rsp + 0x30], xmm9
       a:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      10:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      15:      	movaps	xmmword ptr [rsp], xmm6
      19:      	test	r8, r8
      1c:      	je	0x19b <mag_inverse_Quatf4_independent+0x19b>
      22:      	cmp	r8, 0x4
      26:      	jb	0x4c <mag_inverse_Quatf4_independent+0x4c>
      28:      	mov	rax, r8
      2b:      	shl	rax, 0x6
      2f:      	lea	r9, [rdx + rax]
      33:      	add	rax, rcx
      36:      	cmp	rdx, rax
      39:      	setb	al
      3c:      	cmp	rcx, r9
      3f:      	setb	r9b
      43:      	test	al, r9b
      46:      	je	0x1b5 <mag_inverse_Quatf4_independent+0x1b5>
      4c:      	xor	eax, eax
      4e:      	sub	r8, rax
      51:      	shl	rax, 0x6
      55:      	movaps	xmm0, xmmword ptr [rip] # 0x5c <mag_inverse_Quatf4_independent+0x5c>
		0000000000000058:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      5c:      	nop	dword ptr [rax]
      60:      	movsd	xmm1, qword ptr [rcx + rax]
      65:      	movsd	xmm2, qword ptr [rcx + rax + 0x8]
      6b:      	movaps	xmm3, xmm2
      6e:      	xorps	xmm3, xmm0
      71:      	movaps	xmm4, xmm2
      74:      	mulps	xmm4, xmm2
      77:      	movaps	xmm5, xmm1
      7a:      	mulps	xmm5, xmm1
      7d:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
      81:      	xorps	xmm1, xmm0
      84:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
      88:      	movaps	xmm2, xmm5
      8b:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
      8f:      	addss	xmm2, xmm5
      93:      	addss	xmm2, xmm4
      97:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      9b:      	addss	xmm4, xmm2
      9f:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
      a3:      	divps	xmm1, xmm4
      a6:      	movups	xmmword ptr [rdx + rax], xmm1
      aa:      	movsd	xmm1, qword ptr [rcx + rax + 0x10]
      b0:      	movsd	xmm2, qword ptr [rcx + rax + 0x18]
      b6:      	movaps	xmm3, xmm2
      b9:      	xorps	xmm3, xmm0
      bc:      	movaps	xmm4, xmm2
      bf:      	mulps	xmm4, xmm2
      c2:      	movaps	xmm5, xmm1
      c5:      	mulps	xmm5, xmm1
      c8:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
      cc:      	xorps	xmm1, xmm0
      cf:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
      d3:      	movaps	xmm2, xmm5
      d6:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
      da:      	addss	xmm2, xmm5
      de:      	addss	xmm2, xmm4
      e2:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      e6:      	addss	xmm4, xmm2
      ea:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
      ee:      	divps	xmm1, xmm4
      f1:      	movups	xmmword ptr [rdx + rax + 0x10], xmm1
      f6:      	movsd	xmm1, qword ptr [rcx + rax + 0x20]
      fc:      	movsd	xmm2, qword ptr [rcx + rax + 0x28]
     102:      	movaps	xmm3, xmm2
     105:      	xorps	xmm3, xmm0
     108:      	movaps	xmm4, xmm2
     10b:      	mulps	xmm4, xmm2
     10e:      	movaps	xmm5, xmm1
     111:      	mulps	xmm5, xmm1
     114:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
     118:      	xorps	xmm1, xmm0
     11b:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
     11f:      	movaps	xmm2, xmm5
     122:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
     126:      	addss	xmm2, xmm5
     12a:      	addss	xmm2, xmm4
     12e:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
     132:      	addss	xmm4, xmm2
     136:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
     13a:      	divps	xmm1, xmm4
     13d:      	movups	xmmword ptr [rdx + rax + 0x20], xmm1
     142:      	movsd	xmm1, qword ptr [rcx + rax + 0x30]
     148:      	movsd	xmm2, qword ptr [rcx + rax + 0x38]
     14e:      	movaps	xmm3, xmm2
     151:      	xorps	xmm3, xmm0
     154:      	movaps	xmm4, xmm2
     157:      	mulps	xmm4, xmm2
     15a:      	movaps	xmm5, xmm1
     15d:      	mulps	xmm5, xmm1
     160:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
     164:      	xorps	xmm1, xmm0
     167:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
     16b:      	movaps	xmm2, xmm5
     16e:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
     172:      	addss	xmm2, xmm5
     176:      	addss	xmm2, xmm4
     17a:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
     17e:      	addss	xmm4, xmm2
     182:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
     186:      	divps	xmm1, xmm4
     189:      	movups	xmmword ptr [rdx + rax + 0x30], xmm1
     18e:      	add	rax, 0x40
     192:      	dec	r8
     195:      	jne	0x60 <mag_inverse_Quatf4_independent+0x60>
     19b:      	movaps	xmm6, xmmword ptr [rsp]
     19f:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     1a4:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     1aa:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     1b0:      	add	rsp, 0x48
     1b4:      	ret
     1b5:      	mov	rax, r8
     1b8:      	and	rax, -0x4
     1bc:      	lea	r9, [rcx + 0xfc]
     1c3:      	xor	r10d, r10d
     1c6:      	movaps	xmm0, xmmword ptr [rip] # 0x1cd <mag_inverse_Quatf4_independent+0x1cd>
		00000000000001c9:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
     1cd:      	mov	r11, rax
     1d0:      	movss	xmm1, dword ptr [r9 + r10 - 0x3c]
     1d7:      	movss	xmm2, dword ptr [r9 + r10 - 0x7c]
     1de:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     1e1:      	movss	xmm1, dword ptr [r9 + r10 - 0xbc]
     1eb:      	movss	xmm6, dword ptr [r9 + r10 - 0xfc]
     1f5:      	unpcklps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0],xmm6[1],xmm1[1]
     1f8:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     1fb:      	movss	xmm7, dword ptr [r9 + r10 - 0xf8]
     205:      	movss	xmm5, dword ptr [r9 + r10 - 0xf4]
     20f:      	movss	xmm1, dword ptr [r9 + r10 - 0xf0]
     219:      	movaps	xmm2, xmm6
     21c:      	xorps	xmm2, xmm0
     21f:      	movss	xmm3, dword ptr [r9 + r10 - 0x38]
     226:      	movss	xmm4, dword ptr [r9 + r10 - 0x78]
     22d:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     230:      	movss	xmm3, dword ptr [r9 + r10 - 0xb8]
     23a:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     23d:      	movlhps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0]
     240:      	movaps	xmm3, xmm7
     243:      	xorps	xmm3, xmm0
     246:      	movss	xmm4, dword ptr [r9 + r10 - 0x34]
     24d:      	movss	xmm8, dword ptr [r9 + r10 - 0x74]
     254:      	unpcklps	xmm8, xmm4              # xmm8 = xmm8[0],xmm4[0],xmm8[1],xmm4[1]
     258:      	movss	xmm4, dword ptr [r9 + r10 - 0xb4]
     262:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     265:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     269:      	movaps	xmm4, xmm5
     26c:      	xorps	xmm4, xmm0
     26f:      	movss	xmm8, dword ptr [r9 + r10 - 0x30]
     276:      	movss	xmm9, dword ptr [r9 + r10 - 0x70]
     27d:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     281:      	movss	xmm8, dword ptr [r9 + r10 - 0xb0]
     28b:      	unpcklps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0],xmm1[1],xmm8[1]
     28f:      	movlhps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0]
     293:      	mulps	xmm6, xmm6
     296:      	mulps	xmm7, xmm7
     299:      	addps	xmm7, xmm6
     29c:      	mulps	xmm5, xmm5
     29f:      	addps	xmm5, xmm7
     2a2:      	movaps	xmm6, xmm1
     2a5:      	mulps	xmm6, xmm1
     2a8:      	addps	xmm6, xmm5
     2ab:      	divps	xmm2, xmm6
     2ae:      	divps	xmm3, xmm6
     2b1:      	divps	xmm4, xmm6
     2b4:      	divps	xmm1, xmm6
     2b7:      	movaps	xmm5, xmm1
     2ba:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
     2bd:      	movaps	xmm6, xmm2
     2c0:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     2c3:      	shufps	xmm6, xmm5, 0x24        # xmm6 = xmm6[0,1],xmm5[2,0]
     2c7:      	movups	xmmword ptr [rdx + r10], xmm6
     2cc:      	movaps	xmm5, xmm3
     2cf:      	shufps	xmm5, xmm2, 0x11        # xmm5 = xmm5[1,0],xmm2[1,0]
     2d3:      	movaps	xmm6, xmm1
     2d6:      	shufps	xmm6, xmm4, 0x11        # xmm6 = xmm6[1,0],xmm4[1,0]
     2da:      	shufps	xmm5, xmm6, 0x22        # xmm5 = xmm5[2,0],xmm6[2,0]
     2de:      	movups	xmmword ptr [rdx + r10 + 0x40], xmm5
     2e4:      	movaps	xmm5, xmm2
     2e7:      	unpckhps	xmm5, xmm3              # xmm5 = xmm5[2],xmm3[2],xmm5[3],xmm3[3]
     2ea:      	movaps	xmm6, xmm4
     2ed:      	unpckhps	xmm6, xmm1              # xmm6 = xmm6[2],xmm1[2],xmm6[3],xmm1[3]
     2f0:      	movlhps	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0]
     2f3:      	movups	xmmword ptr [rdx + r10 + 0x80], xmm5
     2fc:      	shufps	xmm3, xmm2, 0xff        # xmm3 = xmm3[3,3],xmm2[3,3]
     300:      	shufps	xmm1, xmm4, 0xff        # xmm1 = xmm1[3,3],xmm4[3,3]
     304:      	shufps	xmm3, xmm1, 0x22        # xmm3 = xmm3[2,0],xmm1[2,0]
     308:      	movups	xmmword ptr [rdx + r10 + 0xc0], xmm3
     311:      	movss	xmm1, dword ptr [r9 + r10 - 0x2c]
     318:      	movss	xmm2, dword ptr [r9 + r10 - 0x6c]
     31f:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     322:      	movss	xmm1, dword ptr [r9 + r10 - 0xac]
     32c:      	movss	xmm6, dword ptr [r9 + r10 - 0xec]
     336:      	unpcklps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0],xmm6[1],xmm1[1]
     339:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     33c:      	movss	xmm7, dword ptr [r9 + r10 - 0xe8]
     346:      	movss	xmm5, dword ptr [r9 + r10 - 0xe4]
     350:      	movss	xmm1, dword ptr [r9 + r10 - 0xe0]
     35a:      	movaps	xmm2, xmm6
     35d:      	xorps	xmm2, xmm0
     360:      	movss	xmm3, dword ptr [r9 + r10 - 0x28]
     367:      	movss	xmm4, dword ptr [r9 + r10 - 0x68]
     36e:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     371:      	movss	xmm3, dword ptr [r9 + r10 - 0xa8]
     37b:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     37e:      	movlhps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0]
     381:      	movaps	xmm3, xmm7
     384:      	xorps	xmm3, xmm0
     387:      	movss	xmm4, dword ptr [r9 + r10 - 0x24]
     38e:      	movss	xmm8, dword ptr [r9 + r10 - 0x64]
     395:      	unpcklps	xmm8, xmm4              # xmm8 = xmm8[0],xmm4[0],xmm8[1],xmm4[1]
     399:      	movss	xmm4, dword ptr [r9 + r10 - 0xa4]
     3a3:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     3a6:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     3aa:      	movaps	xmm4, xmm5
     3ad:      	xorps	xmm4, xmm0
     3b0:      	movss	xmm8, dword ptr [r9 + r10 - 0x20]
     3b7:      	movss	xmm9, dword ptr [r9 + r10 - 0x60]
     3be:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     3c2:      	movss	xmm8, dword ptr [r9 + r10 - 0xa0]
     3cc:      	unpcklps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0],xmm1[1],xmm8[1]
     3d0:      	movlhps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0]
     3d4:      	mulps	xmm6, xmm6
     3d7:      	mulps	xmm7, xmm7
     3da:      	addps	xmm7, xmm6
     3dd:      	mulps	xmm5, xmm5
     3e0:      	addps	xmm5, xmm7
     3e3:      	movaps	xmm6, xmm1
     3e6:      	mulps	xmm6, xmm1
     3e9:      	addps	xmm6, xmm5
     3ec:      	divps	xmm2, xmm6
     3ef:      	divps	xmm3, xmm6
     3f2:      	divps	xmm4, xmm6
     3f5:      	divps	xmm1, xmm6
     3f8:      	movaps	xmm5, xmm1
     3fb:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
     3fe:      	movaps	xmm6, xmm2
     401:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     404:      	shufps	xmm6, xmm5, 0x24        # xmm6 = xmm6[0,1],xmm5[2,0]
     408:      	movups	xmmword ptr [rdx + r10 + 0x10], xmm6
     40e:      	movaps	xmm5, xmm3
     411:      	shufps	xmm5, xmm2, 0x11        # xmm5 = xmm5[1,0],xmm2[1,0]
     415:      	movaps	xmm6, xmm1
     418:      	shufps	xmm6, xmm4, 0x11        # xmm6 = xmm6[1,0],xmm4[1,0]
     41c:      	shufps	xmm5, xmm6, 0x22        # xmm5 = xmm5[2,0],xmm6[2,0]
     420:      	movups	xmmword ptr [rdx + r10 + 0x50], xmm5
     426:      	movaps	xmm5, xmm2
     429:      	unpckhps	xmm5, xmm3              # xmm5 = xmm5[2],xmm3[2],xmm5[3],xmm3[3]
     42c:      	movaps	xmm6, xmm4
     42f:      	unpckhps	xmm6, xmm1              # xmm6 = xmm6[2],xmm1[2],xmm6[3],xmm1[3]
     432:      	movlhps	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0]
     435:      	movups	xmmword ptr [rdx + r10 + 0x90], xmm5
     43e:      	shufps	xmm3, xmm2, 0xff        # xmm3 = xmm3[3,3],xmm2[3,3]
     442:      	shufps	xmm1, xmm4, 0xff        # xmm1 = xmm1[3,3],xmm4[3,3]
     446:      	shufps	xmm3, xmm1, 0x22        # xmm3 = xmm3[2,0],xmm1[2,0]
     44a:      	movups	xmmword ptr [rdx + r10 + 0xd0], xmm3
     453:      	movss	xmm1, dword ptr [r9 + r10 - 0x1c]
     45a:      	movss	xmm2, dword ptr [r9 + r10 - 0x5c]
     461:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     464:      	movss	xmm1, dword ptr [r9 + r10 - 0x9c]
     46e:      	movss	xmm6, dword ptr [r9 + r10 - 0xdc]
     478:      	unpcklps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0],xmm6[1],xmm1[1]
     47b:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     47e:      	movss	xmm7, dword ptr [r9 + r10 - 0xd8]
     488:      	movss	xmm5, dword ptr [r9 + r10 - 0xd4]
     492:      	movss	xmm1, dword ptr [r9 + r10 - 0xd0]
     49c:      	movaps	xmm2, xmm6
     49f:      	xorps	xmm2, xmm0
     4a2:      	movss	xmm3, dword ptr [r9 + r10 - 0x18]
     4a9:      	movss	xmm4, dword ptr [r9 + r10 - 0x58]
     4b0:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     4b3:      	movss	xmm3, dword ptr [r9 + r10 - 0x98]
     4bd:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     4c0:      	movlhps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0]
     4c3:      	movaps	xmm3, xmm7
     4c6:      	xorps	xmm3, xmm0
     4c9:      	movss	xmm4, dword ptr [r9 + r10 - 0x14]
     4d0:      	movss	xmm8, dword ptr [r9 + r10 - 0x54]
     4d7:      	unpcklps	xmm8, xmm4              # xmm8 = xmm8[0],xmm4[0],xmm8[1],xmm4[1]
     4db:      	movss	xmm4, dword ptr [r9 + r10 - 0x94]
     4e5:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     4e8:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     4ec:      	movaps	xmm4, xmm5
     4ef:      	xorps	xmm4, xmm0
     4f2:      	movss	xmm8, dword ptr [r9 + r10 - 0x10]
     4f9:      	movss	xmm9, dword ptr [r9 + r10 - 0x50]
     500:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     504:      	movss	xmm8, dword ptr [r9 + r10 - 0x90]
     50e:      	unpcklps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0],xmm1[1],xmm8[1]
     512:      	movlhps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0]
     516:      	mulps	xmm6, xmm6
     519:      	mulps	xmm7, xmm7
     51c:      	addps	xmm7, xmm6
     51f:      	mulps	xmm5, xmm5
     522:      	addps	xmm5, xmm7
     525:      	movaps	xmm6, xmm1
     528:      	mulps	xmm6, xmm1
     52b:      	addps	xmm6, xmm5
     52e:      	divps	xmm2, xmm6
     531:      	divps	xmm3, xmm6
     534:      	divps	xmm4, xmm6
     537:      	divps	xmm1, xmm6
     53a:      	movaps	xmm5, xmm1
     53d:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
     540:      	movaps	xmm6, xmm2
     543:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     546:      	shufps	xmm6, xmm5, 0x24        # xmm6 = xmm6[0,1],xmm5[2,0]
     54a:      	movups	xmmword ptr [rdx + r10 + 0x20], xmm6
     550:      	movaps	xmm5, xmm3
     553:      	shufps	xmm5, xmm2, 0x11        # xmm5 = xmm5[1,0],xmm2[1,0]
     557:      	movaps	xmm6, xmm1
     55a:      	shufps	xmm6, xmm4, 0x11        # xmm6 = xmm6[1,0],xmm4[1,0]
     55e:      	shufps	xmm5, xmm6, 0x22        # xmm5 = xmm5[2,0],xmm6[2,0]
     562:      	movups	xmmword ptr [rdx + r10 + 0x60], xmm5
     568:      	movaps	xmm5, xmm2
     56b:      	unpckhps	xmm5, xmm3              # xmm5 = xmm5[2],xmm3[2],xmm5[3],xmm3[3]
     56e:      	movaps	xmm6, xmm4
     571:      	unpckhps	xmm6, xmm1              # xmm6 = xmm6[2],xmm1[2],xmm6[3],xmm1[3]
     574:      	movlhps	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0]
     577:      	movups	xmmword ptr [rdx + r10 + 0xa0], xmm5
     580:      	shufps	xmm3, xmm2, 0xff        # xmm3 = xmm3[3,3],xmm2[3,3]
     584:      	shufps	xmm1, xmm4, 0xff        # xmm1 = xmm1[3,3],xmm4[3,3]
     588:      	shufps	xmm3, xmm1, 0x22        # xmm3 = xmm3[2,0],xmm1[2,0]
     58c:      	movups	xmmword ptr [rdx + r10 + 0xe0], xmm3
     595:      	movss	xmm1, dword ptr [r9 + r10 - 0xc]
     59c:      	movss	xmm2, dword ptr [r9 + r10 - 0x4c]
     5a3:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     5a6:      	movss	xmm1, dword ptr [r9 + r10 - 0x8c]
     5b0:      	movss	xmm6, dword ptr [r9 + r10 - 0xcc]
     5ba:      	unpcklps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0],xmm6[1],xmm1[1]
     5bd:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     5c0:      	movss	xmm7, dword ptr [r9 + r10 - 0xc8]
     5ca:      	movss	xmm5, dword ptr [r9 + r10 - 0xc4]
     5d4:      	movss	xmm1, dword ptr [r9 + r10 - 0xc0]
     5de:      	movaps	xmm2, xmm6
     5e1:      	xorps	xmm2, xmm0
     5e4:      	movss	xmm3, dword ptr [r9 + r10 - 0x8]
     5eb:      	movss	xmm4, dword ptr [r9 + r10 - 0x48]
     5f2:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     5f5:      	movss	xmm3, dword ptr [r9 + r10 - 0x88]
     5ff:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     602:      	movlhps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0]
     605:      	movaps	xmm3, xmm7
     608:      	xorps	xmm3, xmm0
     60b:      	movss	xmm4, dword ptr [r9 + r10 - 0x4]
     612:      	movss	xmm8, dword ptr [r9 + r10 - 0x44]
     619:      	unpcklps	xmm8, xmm4              # xmm8 = xmm8[0],xmm4[0],xmm8[1],xmm4[1]
     61d:      	movss	xmm4, dword ptr [r9 + r10 - 0x84]
     627:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     62a:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     62e:      	movaps	xmm4, xmm5
     631:      	xorps	xmm4, xmm0
     634:      	movss	xmm8, dword ptr [r9 + r10]
     63a:      	movss	xmm9, dword ptr [r9 + r10 - 0x40]
     641:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     645:      	movss	xmm8, dword ptr [r9 + r10 - 0x80]
     64c:      	unpcklps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0],xmm1[1],xmm8[1]
     650:      	movlhps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0]
     654:      	mulps	xmm6, xmm6
     657:      	mulps	xmm7, xmm7
     65a:      	addps	xmm7, xmm6
     65d:      	mulps	xmm5, xmm5
     660:      	addps	xmm5, xmm7
     663:      	movaps	xmm6, xmm1
     666:      	mulps	xmm6, xmm1
     669:      	addps	xmm6, xmm5
     66c:      	divps	xmm2, xmm6
     66f:      	divps	xmm3, xmm6
     672:      	divps	xmm4, xmm6
     675:      	divps	xmm1, xmm6
     678:      	movaps	xmm5, xmm1
     67b:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
     67e:      	movaps	xmm6, xmm2
     681:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     684:      	shufps	xmm6, xmm5, 0x24        # xmm6 = xmm6[0,1],xmm5[2,0]
     688:      	movups	xmmword ptr [rdx + r10 + 0x30], xmm6
     68e:      	movaps	xmm5, xmm3
     691:      	shufps	xmm5, xmm2, 0x11        # xmm5 = xmm5[1,0],xmm2[1,0]
     695:      	movaps	xmm6, xmm1
     698:      	shufps	xmm6, xmm4, 0x11        # xmm6 = xmm6[1,0],xmm4[1,0]
     69c:      	shufps	xmm5, xmm6, 0x22        # xmm5 = xmm5[2,0],xmm6[2,0]
     6a0:      	movups	xmmword ptr [rdx + r10 + 0x70], xmm5
     6a6:      	movaps	xmm5, xmm2
     6a9:      	unpckhps	xmm5, xmm3              # xmm5 = xmm5[2],xmm3[2],xmm5[3],xmm3[3]
     6ac:      	movaps	xmm6, xmm4
     6af:      	unpckhps	xmm6, xmm1              # xmm6 = xmm6[2],xmm1[2],xmm6[3],xmm1[3]
     6b2:      	movlhps	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0]
     6b5:      	movups	xmmword ptr [rdx + r10 + 0xb0], xmm5
     6be:      	shufps	xmm3, xmm2, 0xff        # xmm3 = xmm3[3,3],xmm2[3,3]
     6c2:      	shufps	xmm1, xmm4, 0xff        # xmm1 = xmm1[3,3],xmm4[3,3]
     6c6:      	shufps	xmm3, xmm1, 0x22        # xmm3 = xmm3[2,0],xmm1[2,0]
     6ca:      	movups	xmmword ptr [rdx + r10 + 0xf0], xmm3
     6d3:      	add	r10, 0x100
     6da:      	add	r11, -0x4
     6de:      	jne	0x1d0 <mag_inverse_Quatf4_independent+0x1d0>
     6e4:      	cmp	r8, rax
     6e7:      	je	0x19b <mag_inverse_Quatf4_independent+0x19b>
     6ed:      	jmp	0x4e <mag_inverse_Quatf4_independent+0x4e>

0000000000000000 <dex_slerp_static_near_Quatd8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x140
       e:      	mov	rax, qword ptr [rip]    # 0x15 <dex_slerp_static_near_Quatd8_independent+0x15>
		0000000000000011:  IMAGE_REL_AMD64_REL32	__security_cookie
      15:      	xor	rax, rsp
      18:      	mov	qword ptr [rsp + 0x138], rax
      20:      	test	r8, r8
      23:      	je	0x7f <dex_slerp_static_near_Quatd8_independent+0x7f>
      25:      	mov	rsi, r8
      28:      	mov	rdi, rdx
      2b:      	mov	rbx, rcx
      2e:      	lea	r14, [rsp + 0x137]
      36:      	lea	r15, [rsp + 0x30]
      3b:      	nop	dword ptr [rax + rax]
      40:      	lea	r9, [rbx + 0x40]
      44:      	lea	r8, [rbx + 0x140]
      4b:      	mov	qword ptr [rsp + 0x20], rbx
      50:      	mov	rcx, r14
      53:      	mov	rdx, r15
      56:      	call	0x5b <dex_slerp_static_near_Quatd8_independent+0x5b>
		0000000000000057:  IMAGE_REL_AMD64_REL32	??$?RV?$Quaternion@VVec8d@@@dex@@V01@VVec8d@@@<lambda_1>@?0??gfx@?$Fixture@Uslerp_static_near_spec@quatbench@@N$07@quatbench@@SA@AEBV?$tuple@V?$Quaternion@VVec8d@@@dex@@V12@VVec8d@@@std@@@Z@QEBA?A?<auto>@@AEBV?$Quaternion@VVec8d@@@dex@@1AEBVVec8d@@@Z
      5b:      	mov	r8d, 0x100
      61:      	mov	rcx, rdi
      64:      	mov	rdx, r15
      67:      	call	0x6c <dex_slerp_static_near_Quatd8_independent+0x6c>
		0000000000000068:  IMAGE_REL_AMD64_REL32	memcpy
      6c:      	add	rbx, 0x240
      73:      	add	rdi, 0x100
      7a:      	dec	rsi
      7d:      	jne	0x40 <dex_slerp_static_near_Quatd8_independent+0x40>
      7f:      	mov	rcx, qword ptr [rsp + 0x138]
      87:      	xor	rcx, rsp
      8a:      	cmp	rcx, qword ptr [rip]    # 0x91 <dex_slerp_static_near_Quatd8_independent+0x91>
		000000000000008d:  IMAGE_REL_AMD64_REL32	__security_cookie
      91:      	jne	0xa2 <dex_slerp_static_near_Quatd8_independent+0xa2>
      93:      	add	rsp, 0x140
      9a:      	pop	rbx
      9b:      	pop	rdi
      9c:      	pop	rsi
      9d:      	pop	r14
      9f:      	pop	r15
      a1:      	ret
      a2:      	call	0xa7 <dex_slerp_static_near_Quatd8_independent+0xa7>
		00000000000000a3:  IMAGE_REL_AMD64_REL32	__security_check_cookie
      a7:      	int3

0000000000000000 <mag_slerp_static_near_Quatd8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xc0
       e:      	movapd	xmmword ptr [rsp + 0xb0], xmm15
      18:      	movapd	xmmword ptr [rsp + 0xa0], xmm14
      22:      	movapd	xmmword ptr [rsp + 0x90], xmm13
      2c:      	movapd	xmmword ptr [rsp + 0x80], xmm12
      36:      	movapd	xmmword ptr [rsp + 0x70], xmm11
      3d:      	movapd	xmmword ptr [rsp + 0x60], xmm10
      44:      	movapd	xmmword ptr [rsp + 0x50], xmm9
      4b:      	movapd	xmmword ptr [rsp + 0x40], xmm8
      52:      	movapd	xmmword ptr [rsp + 0x30], xmm7
      58:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      5e:      	test	r8, r8
      61:      	je	0x215 <mag_slerp_static_near_Quatd8_independent+0x215>
      67:      	mov	rsi, r8
      6a:      	mov	rdi, rdx
      6d:      	mov	rbx, rcx
      70:      	xor	r14d, r14d
      73:      	xorpd	xmm9, xmm9
      78:      	movapd	xmm11, xmmword ptr [rip] # 0x81 <mag_slerp_static_near_Quatd8_independent+0x81>
		000000000000007d:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
      81:      	movsd	xmm12, qword ptr [rip]  # 0x8a <mag_slerp_static_near_Quatd8_independent+0x8a>
		0000000000000086:  IMAGE_REL_AMD64_REL32	__real@3fefffffffffffa6
      8a:      	movsd	xmm13, qword ptr [rip]  # 0x93 <mag_slerp_static_near_Quatd8_independent+0x93>
		000000000000008f:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      93:      	jmp	0xba <mag_slerp_static_near_Quatd8_independent+0xba>
      95:      	nop	word ptr cs:[rax + rax]
      a0:      	inc	r14
      a3:      	add	rbx, 0x240
      aa:      	add	rdi, 0x100
      b1:      	cmp	r14, rsi
      b4:      	je	0x215 <mag_slerp_static_near_Quatd8_independent+0x215>
      ba:      	mov	r15d, 0x10
      c0:      	jmp	0x162 <mag_slerp_static_near_Quatd8_independent+0x162>
      c5:      	nop	word ptr cs:[rax + rax]
      d0:      	call	0xd5 <mag_slerp_static_near_Quatd8_independent+0xd5>
		00000000000000d1:  IMAGE_REL_AMD64_REL32	acos
      d5:      	movapd	xmm7, xmm0
      d9:      	movapd	xmm0, xmm13
      de:      	subsd	xmm0, xmm6
      e2:      	mulsd	xmm0, xmm7
      e6:      	call	0xeb <mag_slerp_static_near_Quatd8_independent+0xeb>
		00000000000000e7:  IMAGE_REL_AMD64_REL32	sin
      eb:      	movapd	xmm8, xmm0
      f0:      	mulsd	xmm6, xmm7
      f4:      	movapd	xmm0, xmm6
      f8:      	call	0xfd <mag_slerp_static_near_Quatd8_independent+0xfd>
		00000000000000f9:  IMAGE_REL_AMD64_REL32	sin
      fd:      	unpcklpd	xmm8, xmm8              # xmm8 = xmm8[0,0]
     102:      	mulpd	xmm15, xmm8
     107:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
     10b:      	movupd	xmm14, xmmword ptr [rbx + 4*r15]
     111:      	movupd	xmm6, xmmword ptr [rbx + 4*r15 + 0x10]
     118:      	mulpd	xmm14, xmm0
     11d:      	addpd	xmm14, xmm15
     122:      	mulpd	xmm10, xmm8
     127:      	mulpd	xmm6, xmm0
     12b:      	addpd	xmm6, xmm10
     130:      	movapd	xmm0, xmm7
     134:      	call	0x139 <mag_slerp_static_near_Quatd8_independent+0x139>
		0000000000000135:  IMAGE_REL_AMD64_REL32	sin
     139:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
     13d:      	divpd	xmm14, xmm0
     142:      	divpd	xmm6, xmm0
     146:      	movupd	xmmword ptr [rdi + 4*r15 - 0x40], xmm14
     14d:      	movupd	xmmword ptr [rdi + 4*r15 - 0x30], xmm6
     154:      	add	r15, 0x8
     158:      	cmp	r15, 0x50
     15c:      	je	0xa0 <mag_slerp_static_near_Quatd8_independent+0xa0>
     162:      	movupd	xmm14, xmmword ptr [rbx + 4*r15]
     168:      	movupd	xmm1, xmmword ptr [rbx + 4*r15 + 0x10]
     16f:      	movupd	xmm15, xmmword ptr [rbx + 4*r15 + 0x100]
     179:      	movupd	xmm10, xmmword ptr [rbx + 4*r15 + 0x110]
     183:      	movapd	xmm2, xmm14
     188:      	mulpd	xmm2, xmm15
     18d:      	movapd	xmm0, xmm2
     191:      	addsd	xmm0, xmm9
     196:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
     19a:      	addsd	xmm2, xmm0
     19e:      	movapd	xmm0, xmm10
     1a3:      	mulpd	xmm0, xmm1
     1a7:      	addsd	xmm2, xmm0
     1ab:      	unpckhpd	xmm0, xmm0              # xmm0 = xmm0[1,1]
     1af:      	addsd	xmm0, xmm2
     1b3:      	ucomisd	xmm9, xmm0
     1b8:      	jbe	0x1cc <mag_slerp_static_near_Quatd8_independent+0x1cc>
     1ba:      	movapd	xmm2, xmmword ptr [rip] # 0x1c2 <mag_slerp_static_near_Quatd8_independent+0x1c2>
		00000000000001be:  IMAGE_REL_AMD64_REL32	__xmm@80000000000000008000000000000000
     1c2:      	xorpd	xmm15, xmm2
     1c7:      	xorpd	xmm10, xmm2
     1cc:      	movsd	xmm6, qword ptr [rbx + r15 - 0x10]
     1d3:      	andpd	xmm0, xmm11
     1d8:      	ucomisd	xmm0, xmm12
     1dd:      	jb	0xd0 <mag_slerp_static_near_Quatd8_independent+0xd0>
     1e3:      	movapd	xmm0, xmm13
     1e8:      	subsd	xmm0, xmm6
     1ec:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
     1f0:      	mulpd	xmm15, xmm0
     1f5:      	mulpd	xmm0, xmm10
     1fa:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
     1fe:      	mulpd	xmm14, xmm6
     203:      	addpd	xmm14, xmm15
     208:      	mulpd	xmm6, xmm1
     20c:      	addpd	xmm6, xmm0
     210:      	jmp	0x146 <mag_slerp_static_near_Quatd8_independent+0x146>
     215:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     21a:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     21f:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     225:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     22b:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     231:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     237:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     240:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     249:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     252:      	movaps	xmm15, xmmword ptr [rsp + 0xb0]
     25b:      	add	rsp, 0xc0
     262:      	pop	rbx
     263:      	pop	rdi
     264:      	pop	rsi
     265:      	pop	r14
     267:      	pop	r15
     269:      	ret

0000000000000000 <dex_normalizex_Quatf_independent>:
       0:      	sub	rsp, 0x18
       4:      	movaps	xmmword ptr [rsp], xmm6
       8:      	test	r8, r8
       b:      	je	0x7a <dex_normalizex_Quatf_independent+0x7a>
       d:      	xor	eax, eax
       f:      	movss	xmm0, dword ptr [rip]   # 0x17 <dex_normalizex_Quatf_independent+0x17>
		0000000000000013:  IMAGE_REL_AMD64_REL32	__real@4b000000
      17:      	xorps	xmm1, xmm1
      1a:      	movss	xmm2, dword ptr [rip]   # 0x22 <dex_normalizex_Quatf_independent+0x22>
		000000000000001e:  IMAGE_REL_AMD64_REL32	__real@3f800000
      22:      	jmp	0x44 <dex_normalizex_Quatf_independent+0x44>
      24:      	nop	word ptr cs:[rax + rax]
      30:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
      34:      	mulps	xmm3, xmm4
      37:      	movaps	xmmword ptr [rdx + rax], xmm3
      3b:      	add	rax, 0x10
      3f:      	dec	r8
      42:      	je	0x7a <dex_normalizex_Quatf_independent+0x7a>
      44:      	movaps	xmm3, xmmword ptr [rcx + rax]
      48:      	movaps	xmm4, xmm3
      4b:      	mulps	xmm4, xmm3
      4e:      	movaps	xmm6, xmm4
      51:      	unpckhpd	xmm6, xmm4              # xmm6 = xmm6[1],xmm4[1]
      55:      	addps	xmm6, xmm4
      58:      	movaps	xmm5, xmm6
      5b:      	shufps	xmm5, xmm6, 0x55        # xmm5 = xmm5[1,1],xmm6[1,1]
      5f:      	addss	xmm5, xmm6
      63:      	ucomiss	xmm5, xmm1
      66:      	movaps	xmm4, xmm0
      69:      	jne	0x6d <dex_normalizex_Quatf_independent+0x6d>
      6b:      	jnp	0x30 <dex_normalizex_Quatf_independent+0x30>
      6d:      	sqrtss	xmm5, xmm5
      71:      	movaps	xmm4, xmm2
      74:      	divss	xmm4, xmm5
      78:      	jmp	0x30 <dex_normalizex_Quatf_independent+0x30>
      7a:      	movaps	xmm6, xmmword ptr [rsp]
      7e:      	add	rsp, 0x18
      82:      	ret

0000000000000000 <mag_normalizex_Quatf_independent>:
       0:      	sub	rsp, 0x28
       4:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       9:      	movaps	xmmword ptr [rsp], xmm6
       d:      	test	r8, r8
      10:      	je	0x92 <mag_normalizex_Quatf_independent+0x92>
      16:      	cmp	r8, 0x4
      1a:      	jb	0x3c <mag_normalizex_Quatf_independent+0x3c>
      1c:      	mov	rax, r8
      1f:      	shl	rax, 0x4
      23:      	lea	r9, [rdx + rax]
      27:      	add	rax, rcx
      2a:      	cmp	rdx, rax
      2d:      	setb	al
      30:      	cmp	rcx, r9
      33:      	setb	r9b
      37:      	test	al, r9b
      3a:      	je	0xa0 <mag_normalizex_Quatf_independent+0xa0>
      3c:      	xor	eax, eax
      3e:      	sub	r8, rax
      41:      	shl	rax, 0x4
      45:      	nop	word ptr cs:[rax + rax]
      50:      	movups	xmm0, xmmword ptr [rcx + rax]
      54:      	movaps	xmm1, xmm0
      57:      	mulps	xmm1, xmm0
      5a:      	movaps	xmm2, xmm1
      5d:      	movaps	xmm3, xmm1
      60:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      64:      	addss	xmm3, xmm1
      68:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      6c:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      6f:      	addss	xmm3, xmm2
      73:      	addss	xmm3, xmm1
      77:      	xorps	xmm1, xmm1
      7a:      	sqrtss	xmm1, xmm3
      7e:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      82:      	divps	xmm0, xmm1
      85:      	movups	xmmword ptr [rdx + rax], xmm0
      89:      	add	rax, 0x10
      8d:      	dec	r8
      90:      	jne	0x50 <mag_normalizex_Quatf_independent+0x50>
      92:      	movaps	xmm6, xmmword ptr [rsp]
      96:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      9b:      	add	rsp, 0x28
      9f:      	ret
      a0:      	mov	rax, r8
      a3:      	and	rax, -0x4
      a7:      	xor	r9d, r9d
      aa:      	mov	r10, rax
      ad:      	nop	dword ptr [rax]
      b0:      	movss	xmm0, dword ptr [rcx + r9 + 0x30]
      b7:      	movss	xmm1, dword ptr [rcx + r9 + 0x20]
      be:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
      c1:      	movss	xmm2, dword ptr [rcx + r9 + 0x10]
      c8:      	movss	xmm0, dword ptr [rcx + r9]
      ce:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
      d1:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
      d4:      	movss	xmm1, dword ptr [rcx + r9 + 0x4]
      db:      	movss	xmm2, dword ptr [rcx + r9 + 0x8]
      e2:      	movss	xmm3, dword ptr [rcx + r9 + 0xc]
      e9:      	movss	xmm4, dword ptr [rcx + r9 + 0x34]
      f0:      	movss	xmm5, dword ptr [rcx + r9 + 0x24]
      f7:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
      fa:      	movss	xmm4, dword ptr [rcx + r9 + 0x14]
     101:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     104:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     107:      	movss	xmm4, dword ptr [rcx + r9 + 0x38]
     10e:      	movss	xmm5, dword ptr [rcx + r9 + 0x28]
     115:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     118:      	movss	xmm4, dword ptr [rcx + r9 + 0x18]
     11f:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     122:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     125:      	movss	xmm4, dword ptr [rcx + r9 + 0x3c]
     12c:      	movss	xmm5, dword ptr [rcx + r9 + 0x2c]
     133:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     136:      	movss	xmm4, dword ptr [rcx + r9 + 0x1c]
     13d:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     140:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     143:      	movaps	xmm4, xmm0
     146:      	mulps	xmm4, xmm0
     149:      	movaps	xmm5, xmm1
     14c:      	mulps	xmm5, xmm1
     14f:      	addps	xmm5, xmm4
     152:      	movaps	xmm4, xmm2
     155:      	mulps	xmm4, xmm2
     158:      	addps	xmm4, xmm5
     15b:      	movaps	xmm5, xmm3
     15e:      	mulps	xmm5, xmm3
     161:      	addps	xmm5, xmm4
     164:      	sqrtps	xmm4, xmm5
     167:      	divps	xmm1, xmm4
     16a:      	divps	xmm0, xmm4
     16d:      	divps	xmm2, xmm4
     170:      	divps	xmm3, xmm4
     173:      	movaps	xmm4, xmm3
     176:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     179:      	movaps	xmm5, xmm0
     17c:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     17f:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     183:      	movaps	xmm4, xmm2
     186:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     189:      	movaps	xmm6, xmm1
     18c:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     190:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     194:      	movaps	xmm4, xmm3
     197:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     19b:      	movaps	xmm7, xmm0
     19e:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     1a1:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     1a5:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     1a8:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     1ac:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     1b0:      	movups	xmmword ptr [rdx + r9 + 0x30], xmm1
     1b6:      	movups	xmmword ptr [rdx + r9 + 0x20], xmm7
     1bc:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm6
     1c2:      	movups	xmmword ptr [rdx + r9], xmm5
     1c7:      	add	r9, 0x40
     1cb:      	add	r10, -0x4
     1cf:      	jne	0xb0 <mag_normalizex_Quatf_independent+0xb0>
     1d5:      	cmp	r8, rax
     1d8:      	je	0x92 <mag_normalizex_Quatf_independent+0x92>
     1de:      	jmp	0x3e <mag_normalizex_Quatf_independent+0x3e>

0000000000000000 <dex_hamilton_Quatf8_independent>:
       0:      	sub	rsp, 0x148
       7:      	movaps	xmmword ptr [rsp + 0x130], xmm15
      10:      	movaps	xmmword ptr [rsp + 0x120], xmm14
      19:      	movaps	xmmword ptr [rsp + 0x110], xmm13
      22:      	movaps	xmmword ptr [rsp + 0x100], xmm12
      2b:      	movaps	xmmword ptr [rsp + 0xf0], xmm11
      34:      	movaps	xmmword ptr [rsp + 0xe0], xmm10
      3d:      	movaps	xmmword ptr [rsp + 0xd0], xmm9
      46:      	movaps	xmmword ptr [rsp + 0xc0], xmm8
      4f:      	movaps	xmmword ptr [rsp + 0xb0], xmm7
      57:      	movaps	xmmword ptr [rsp + 0xa0], xmm6
      5f:      	test	r8, r8
      62:      	je	0x281 <dex_hamilton_Quatf8_independent+0x281>
      68:      	mov	eax, 0x70
      6d:      	nop	dword ptr [rax]
      70:      	movaps	xmm7, xmmword ptr [rcx + 2*rax - 0xe0]
      78:      	movaps	xmm9, xmmword ptr [rcx + 2*rax - 0xd0]
      81:      	movaps	xmm3, xmmword ptr [rcx + 2*rax - 0xb0]
      89:      	movaps	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      8e:      	movaps	xmm8, xmm3
      92:      	mulps	xmm8, xmm1
      96:      	movaps	xmmword ptr [rsp + 0x90], xmm1
      9e:      	movaps	xmm12, xmmword ptr [rcx + 2*rax - 0x90]
      a7:      	movaps	xmm6, xmmword ptr [rcx + 2*rax - 0x30]
      ac:      	movaps	xmm5, xmm12
      b0:      	mulps	xmm5, xmm6
      b3:      	movaps	xmmword ptr [rsp + 0x40], xmm6
      b8:      	movaps	xmm10, xmmword ptr [rcx + 2*rax - 0x70]
      be:      	movaps	xmm0, xmmword ptr [rcx + 2*rax - 0x50]
      c3:      	movaps	xmm13, xmm10
      c7:      	mulps	xmm13, xmm0
      cb:      	movaps	xmm4, xmmword ptr [rcx + 2*rax + 0x10]
      d0:      	mulps	xmm1, xmm9
      d4:      	movaps	xmmword ptr [rsp + 0x80], xmm1
      dc:      	movaps	xmm1, xmm12
      e0:      	mulps	xmm1, xmm0
      e3:      	movaps	xmmword ptr [rsp], xmm1
      e7:      	movaps	xmm1, xmm0
      ea:      	mulps	xmm6, xmm9
      ee:      	movaps	xmmword ptr [rsp + 0x70], xmm6
      f3:      	movaps	xmm2, xmm3
      f6:      	mulps	xmm2, xmm0
      f9:      	movaps	xmmword ptr [rsp + 0x60], xmm2
      fe:      	mulps	xmm1, xmm9
     102:      	movaps	xmmword ptr [rsp + 0x50], xmm1
     107:      	movaps	xmm2, xmm9
     10b:      	mulps	xmm2, xmm4
     10e:      	movaps	xmm0, xmm4
     111:      	movaps	xmmword ptr [rsp + 0x10], xmm4
     116:      	addps	xmm2, xmm13
     11a:      	movaps	xmm9, xmmword ptr [rcx + 2*rax - 0x80]
     120:      	addps	xmm2, xmm5
     123:      	movaps	xmm13, xmmword ptr [rcx + 2*rax - 0x60]
     129:      	subps	xmm2, xmm8
     12d:      	movaps	xmm1, xmm9
     131:      	mulps	xmm1, xmm13
     135:      	movaps	xmm8, xmmword ptr [rcx + 2*rax - 0x20]
     13b:      	movaps	xmm11, xmm8
     13f:      	mulps	xmm11, xmm7
     143:      	movaps	xmm5, xmmword ptr [rcx + 2*rax - 0xa0]
     14b:      	movaps	xmm4, xmm5
     14e:      	mulps	xmm4, xmm13
     152:      	movaps	xmm15, xmmword ptr [rcx + 2*rax - 0x40]
     158:      	movaps	xmm6, xmm15
     15c:      	mulps	xmm6, xmm7
     15f:      	movaps	xmmword ptr [rsp + 0x30], xmm6
     164:      	movaps	xmm14, xmmword ptr [rcx + 2*rax - 0xc0]
     16d:      	movaps	xmm6, xmm14
     171:      	mulps	xmm6, xmm13
     175:      	movaps	xmmword ptr [rsp + 0x20], xmm6
     17a:      	mulps	xmm13, xmm7
     17e:      	movaps	xmm6, xmmword ptr [rcx + 2*rax]
     182:      	mulps	xmm7, xmm6
     185:      	addps	xmm7, xmm1
     188:      	movaps	xmm1, xmm5
     18b:      	mulps	xmm1, xmm15
     18f:      	addps	xmm7, xmm1
     192:      	movaps	xmm1, xmm14
     196:      	mulps	xmm1, xmm8
     19a:      	subps	xmm7, xmm1
     19d:      	movaps	xmm1, xmm3
     1a0:      	mulps	xmm3, xmm0
     1a3:      	subps	xmm3, xmmword ptr [rsp]
     1a7:      	movaps	xmm0, xmmword ptr [rsp + 0x40]
     1ac:      	mulps	xmm1, xmm0
     1af:      	movaps	xmmword ptr [rsp], xmm1
     1b3:      	mulps	xmm0, xmm10
     1b7:      	addps	xmm3, xmm0
     1ba:      	addps	xmm3, xmmword ptr [rsp + 0x80]
     1c2:      	movaps	xmm1, xmm14
     1c6:      	mulps	xmm1, xmm6
     1c9:      	subps	xmm1, xmm4
     1cc:      	mulps	xmm14, xmm15
     1d0:      	mulps	xmm15, xmm9
     1d4:      	addps	xmm1, xmm15
     1d8:      	addps	xmm1, xmm11
     1dc:      	movaps	xmm11, xmmword ptr [rsp + 0x90]
     1e5:      	movaps	xmm4, xmm11
     1e9:      	mulps	xmm11, xmm12
     1ed:      	movaps	xmm15, xmmword ptr [rsp + 0x10]
     1f3:      	mulps	xmm12, xmm15
     1f7:      	addps	xmm12, xmmword ptr [rsp + 0x60]
     1fd:      	subps	xmm12, xmmword ptr [rsp + 0x70]
     203:      	mulps	xmm4, xmm10
     207:      	addps	xmm12, xmm4
     20b:      	movaps	xmm4, xmm8
     20f:      	mulps	xmm8, xmm5
     213:      	mulps	xmm5, xmm6
     216:      	addps	xmm5, xmmword ptr [rsp + 0x20]
     21b:      	subps	xmm5, xmmword ptr [rsp + 0x30]
     220:      	mulps	xmm4, xmm9
     224:      	addps	xmm5, xmm4
     227:      	mulps	xmm10, xmm15
     22b:      	subps	xmm10, xmmword ptr [rsp + 0x50]
     231:      	subps	xmm10, xmmword ptr [rsp]
     236:      	subps	xmm10, xmm11
     23a:      	mulps	xmm9, xmm6
     23e:      	subps	xmm9, xmm13
     242:      	subps	xmm9, xmm14
     246:      	subps	xmm9, xmm8
     24a:      	movaps	xmmword ptr [rdx + rax - 0x70], xmm7
     24f:      	movaps	xmmword ptr [rdx + rax - 0x60], xmm2
     254:      	movaps	xmmword ptr [rdx + rax - 0x50], xmm1
     259:      	movaps	xmmword ptr [rdx + rax - 0x40], xmm3
     25e:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm5
     263:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm12
     269:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm9
     26f:      	movaps	xmmword ptr [rdx + rax], xmm10
     274:      	sub	rax, -0x80
     278:      	dec	r8
     27b:      	jne	0x70 <dex_hamilton_Quatf8_independent+0x70>
     281:      	movaps	xmm6, xmmword ptr [rsp + 0xa0]
     289:      	movaps	xmm7, xmmword ptr [rsp + 0xb0]
     291:      	movaps	xmm8, xmmword ptr [rsp + 0xc0]
     29a:      	movaps	xmm9, xmmword ptr [rsp + 0xd0]
     2a3:      	movaps	xmm10, xmmword ptr [rsp + 0xe0]
     2ac:      	movaps	xmm11, xmmword ptr [rsp + 0xf0]
     2b5:      	movaps	xmm12, xmmword ptr [rsp + 0x100]
     2be:      	movaps	xmm13, xmmword ptr [rsp + 0x110]
     2c7:      	movaps	xmm14, xmmword ptr [rsp + 0x120]
     2d0:      	movaps	xmm15, xmmword ptr [rsp + 0x130]
     2d9:      	add	rsp, 0x148
     2e0:      	ret

0000000000000000 <mag_hamilton_Quatf8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0xa8
      10:      	movaps	xmmword ptr [rsp + 0x90], xmm15
      19:      	movaps	xmmword ptr [rsp + 0x80], xmm14
      22:      	movaps	xmmword ptr [rsp + 0x70], xmm13
      28:      	movaps	xmmword ptr [rsp + 0x60], xmm12
      2e:      	movaps	xmmword ptr [rsp + 0x50], xmm11
      34:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      3a:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      40:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      46:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      4b:      	movaps	xmmword ptr [rsp], xmm6
      4f:      	test	r8, r8
      52:      	je	0x777 <mag_hamilton_Quatf8_independent+0x777>
      58:      	cmp	r8, 0x4
      5c:      	jb	0x88 <mag_hamilton_Quatf8_independent+0x88>
      5e:      	mov	rax, r8
      61:      	shl	rax, 0x7
      65:      	add	rax, rdx
      68:      	mov	r9, r8
      6b:      	shl	r9, 0x8
      6f:      	add	r9, rcx
      72:      	cmp	rdx, r9
      75:      	setb	r9b
      79:      	cmp	rcx, rax
      7c:      	setb	al
      7f:      	test	r9b, al
      82:      	je	0x7c7 <mag_hamilton_Quatf8_independent+0x7c7>
      88:      	xor	eax, eax
      8a:      	mov	r9, rax
      8d:      	shl	r9, 0x8
      91:      	add	rcx, r9
      94:      	sub	r8, rax
      97:      	shl	rax, 0x7
      9b:      	add	rdx, rax
      9e:      	mov	eax, 0x70
      a3:      	xorps	xmm0, xmm0
      a6:      	nop	word ptr cs:[rax + rax]
      b0:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0xe0]
      b8:      	movss	xmm5, dword ptr [rcx + 2*rax - 0xdc]
      c1:      	movsd	xmm4, qword ptr [rcx + 2*rax - 0x60]
      c7:      	movsd	xmm1, qword ptr [rcx + 2*rax - 0x58]
      cd:      	movaps	xmm8, xmm2
      d1:      	unpckhpd	xmm8, xmm2              # xmm8 = xmm8[1],xmm2[1]
      d6:      	movsd	xmm7, qword ptr [rcx + 2*rax - 0x5c]
      dc:      	movaps	xmm3, xmm7
      df:      	shufps	xmm3, xmm7, 0x55        # xmm3 = xmm3[1,1],xmm7[1,1]
      e3:      	mulss	xmm3, xmm5
      e7:      	mulss	xmm8, xmm4
      ec:      	movlhps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
      f0:      	movaps	xmm6, xmm5
      f3:      	mulss	xmm6, xmm4
      f7:      	movaps	xmm9, xmm2
      fb:      	mulss	xmm9, xmm7
     100:      	movaps	xmm3, xmm2
     103:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     107:      	mulps	xmm3, xmm7
     10a:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
     10e:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
     112:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
     115:      	shufps	xmm9, xmm2, 0x30        # xmm9 = xmm9[0,0],xmm2[3,0]
     11a:      	shufps	xmm8, xmm9, 0x82        # xmm8 = xmm8[2,0],xmm9[0,2]
     11f:      	subps	xmm3, xmm8
     123:      	mulps	xmm6, xmm2
     126:      	movaps	xmm8, xmm2
     12a:      	mulss	xmm8, xmm4
     12f:      	addss	xmm8, xmm0
     134:      	mulss	xmm5, xmm7
     138:      	movaps	xmm7, xmm2
     13b:      	shufps	xmm7, xmm1, 0xdf        # xmm7 = xmm7[3,3],xmm1[1,3]
     13f:      	movaps	xmm9, xmm2
     143:      	shufps	xmm9, xmm8, 0x2f        # xmm9 = xmm9[3,3],xmm8[2,0]
     148:      	movaps	xmm8, xmm2
     14c:      	movsd	xmm8, xmm4              # xmm8 = xmm4[0],xmm8[1]
     151:      	mulps	xmm8, xmm7
     155:      	shufps	xmm4, xmm5, 0x24        # xmm4 = xmm4[0,1],xmm5[2,0]
     159:      	addps	xmm4, xmm9
     15d:      	shufps	xmm4, xmm8, 0x23        # xmm4 = xmm4[3,0],xmm8[2,0]
     162:      	shufps	xmm8, xmm4, 0x24        # xmm8 = xmm8[0,1],xmm4[2,0]
     167:      	shufps	xmm2, xmm2, 0xb4        # xmm2 = xmm2[0,1,3,2]
     16b:      	shufps	xmm1, xmm1, 0x5         # xmm1 = xmm1[1,1,0,0]
     16f:      	mulps	xmm1, xmm2
     172:      	addps	xmm1, xmm8
     176:      	addps	xmm3, xmm1
     179:      	subps	xmm6, xmm1
     17c:      	shufps	xmm6, xmm3, 0x23        # xmm6 = xmm6[3,0],xmm3[2,0]
     180:      	shufps	xmm3, xmm6, 0x24        # xmm3 = xmm3[0,1],xmm6[2,0]
     184:      	movups	xmmword ptr [rdx + rax - 0x70], xmm3
     189:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0xd0]
     191:      	movss	xmm5, dword ptr [rcx + 2*rax - 0xcc]
     19a:      	movsd	xmm4, qword ptr [rcx + 2*rax - 0x50]
     1a0:      	movsd	xmm1, qword ptr [rcx + 2*rax - 0x48]
     1a6:      	movaps	xmm8, xmm2
     1aa:      	unpckhpd	xmm8, xmm2              # xmm8 = xmm8[1],xmm2[1]
     1af:      	movsd	xmm7, qword ptr [rcx + 2*rax - 0x4c]
     1b5:      	movaps	xmm3, xmm7
     1b8:      	shufps	xmm3, xmm7, 0x55        # xmm3 = xmm3[1,1],xmm7[1,1]
     1bc:      	mulss	xmm3, xmm5
     1c0:      	mulss	xmm8, xmm4
     1c5:      	movlhps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
     1c9:      	movaps	xmm6, xmm5
     1cc:      	mulss	xmm6, xmm4
     1d0:      	movaps	xmm9, xmm2
     1d4:      	mulss	xmm9, xmm7
     1d9:      	movaps	xmm3, xmm2
     1dc:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     1e0:      	mulps	xmm3, xmm7
     1e3:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
     1e7:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
     1eb:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
     1ee:      	shufps	xmm9, xmm2, 0x30        # xmm9 = xmm9[0,0],xmm2[3,0]
     1f3:      	shufps	xmm8, xmm9, 0x82        # xmm8 = xmm8[2,0],xmm9[0,2]
     1f8:      	subps	xmm3, xmm8
     1fc:      	mulps	xmm6, xmm2
     1ff:      	movaps	xmm8, xmm2
     203:      	mulss	xmm8, xmm4
     208:      	addss	xmm8, xmm0
     20d:      	mulss	xmm5, xmm7
     211:      	movaps	xmm7, xmm2
     214:      	shufps	xmm7, xmm1, 0xdf        # xmm7 = xmm7[3,3],xmm1[1,3]
     218:      	movaps	xmm9, xmm2
     21c:      	shufps	xmm9, xmm8, 0x2f        # xmm9 = xmm9[3,3],xmm8[2,0]
     221:      	movaps	xmm8, xmm2
     225:      	movsd	xmm8, xmm4              # xmm8 = xmm4[0],xmm8[1]
     22a:      	mulps	xmm8, xmm7
     22e:      	shufps	xmm4, xmm5, 0x24        # xmm4 = xmm4[0,1],xmm5[2,0]
     232:      	addps	xmm4, xmm9
     236:      	shufps	xmm4, xmm8, 0x23        # xmm4 = xmm4[3,0],xmm8[2,0]
     23b:      	shufps	xmm8, xmm4, 0x24        # xmm8 = xmm8[0,1],xmm4[2,0]
     240:      	shufps	xmm2, xmm2, 0xb4        # xmm2 = xmm2[0,1,3,2]
     244:      	shufps	xmm1, xmm1, 0x5         # xmm1 = xmm1[1,1,0,0]
     248:      	mulps	xmm1, xmm2
     24b:      	addps	xmm1, xmm8
     24f:      	addps	xmm3, xmm1
     252:      	subps	xmm6, xmm1
     255:      	shufps	xmm6, xmm3, 0x23        # xmm6 = xmm6[3,0],xmm3[2,0]
     259:      	shufps	xmm3, xmm6, 0x24        # xmm3 = xmm3[0,1],xmm6[2,0]
     25d:      	movups	xmmword ptr [rdx + rax - 0x60], xmm3
     262:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0xc0]
     26a:      	movss	xmm5, dword ptr [rcx + 2*rax - 0xbc]
     273:      	movsd	xmm4, qword ptr [rcx + 2*rax - 0x40]
     279:      	movsd	xmm1, qword ptr [rcx + 2*rax - 0x38]
     27f:      	movaps	xmm8, xmm2
     283:      	unpckhpd	xmm8, xmm2              # xmm8 = xmm8[1],xmm2[1]
     288:      	movsd	xmm7, qword ptr [rcx + 2*rax - 0x3c]
     28e:      	movaps	xmm3, xmm7
     291:      	shufps	xmm3, xmm7, 0x55        # xmm3 = xmm3[1,1],xmm7[1,1]
     295:      	mulss	xmm3, xmm5
     299:      	mulss	xmm8, xmm4
     29e:      	movlhps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
     2a2:      	movaps	xmm6, xmm5
     2a5:      	mulss	xmm6, xmm4
     2a9:      	movaps	xmm9, xmm2
     2ad:      	mulss	xmm9, xmm7
     2b2:      	movaps	xmm3, xmm2
     2b5:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     2b9:      	mulps	xmm3, xmm7
     2bc:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
     2c0:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
     2c4:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
     2c7:      	shufps	xmm9, xmm2, 0x30        # xmm9 = xmm9[0,0],xmm2[3,0]
     2cc:      	shufps	xmm8, xmm9, 0x82        # xmm8 = xmm8[2,0],xmm9[0,2]
     2d1:      	subps	xmm3, xmm8
     2d5:      	mulps	xmm6, xmm2
     2d8:      	movaps	xmm8, xmm2
     2dc:      	mulss	xmm8, xmm4
     2e1:      	addss	xmm8, xmm0
     2e6:      	mulss	xmm5, xmm7
     2ea:      	movaps	xmm7, xmm2
     2ed:      	shufps	xmm7, xmm1, 0xdf        # xmm7 = xmm7[3,3],xmm1[1,3]
     2f1:      	movaps	xmm9, xmm2
     2f5:      	shufps	xmm9, xmm8, 0x2f        # xmm9 = xmm9[3,3],xmm8[2,0]
     2fa:      	movaps	xmm8, xmm2
     2fe:      	movsd	xmm8, xmm4              # xmm8 = xmm4[0],xmm8[1]
     303:      	mulps	xmm8, xmm7
     307:      	shufps	xmm4, xmm5, 0x24        # xmm4 = xmm4[0,1],xmm5[2,0]
     30b:      	addps	xmm4, xmm9
     30f:      	shufps	xmm4, xmm8, 0x23        # xmm4 = xmm4[3,0],xmm8[2,0]
     314:      	shufps	xmm8, xmm4, 0x24        # xmm8 = xmm8[0,1],xmm4[2,0]
     319:      	shufps	xmm2, xmm2, 0xb4        # xmm2 = xmm2[0,1,3,2]
     31d:      	shufps	xmm1, xmm1, 0x5         # xmm1 = xmm1[1,1,0,0]
     321:      	mulps	xmm1, xmm2
     324:      	addps	xmm1, xmm8
     328:      	addps	xmm3, xmm1
     32b:      	subps	xmm6, xmm1
     32e:      	shufps	xmm6, xmm3, 0x23        # xmm6 = xmm6[3,0],xmm3[2,0]
     332:      	shufps	xmm3, xmm6, 0x24        # xmm3 = xmm3[0,1],xmm6[2,0]
     336:      	movups	xmmword ptr [rdx + rax - 0x50], xmm3
     33b:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0xb0]
     343:      	movss	xmm5, dword ptr [rcx + 2*rax - 0xac]
     34c:      	movsd	xmm4, qword ptr [rcx + 2*rax - 0x30]
     352:      	movsd	xmm1, qword ptr [rcx + 2*rax - 0x28]
     358:      	movaps	xmm8, xmm2
     35c:      	unpckhpd	xmm8, xmm2              # xmm8 = xmm8[1],xmm2[1]
     361:      	movsd	xmm7, qword ptr [rcx + 2*rax - 0x2c]
     367:      	movaps	xmm3, xmm7
     36a:      	shufps	xmm3, xmm7, 0x55        # xmm3 = xmm3[1,1],xmm7[1,1]
     36e:      	mulss	xmm3, xmm5
     372:      	mulss	xmm8, xmm4
     377:      	movlhps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
     37b:      	movaps	xmm6, xmm5
     37e:      	mulss	xmm6, xmm4
     382:      	movaps	xmm9, xmm2
     386:      	mulss	xmm9, xmm7
     38b:      	movaps	xmm3, xmm2
     38e:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     392:      	mulps	xmm3, xmm7
     395:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
     399:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
     39d:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
     3a0:      	shufps	xmm9, xmm2, 0x30        # xmm9 = xmm9[0,0],xmm2[3,0]
     3a5:      	shufps	xmm8, xmm9, 0x82        # xmm8 = xmm8[2,0],xmm9[0,2]
     3aa:      	subps	xmm3, xmm8
     3ae:      	mulps	xmm6, xmm2
     3b1:      	movaps	xmm8, xmm2
     3b5:      	mulss	xmm8, xmm4
     3ba:      	addss	xmm8, xmm0
     3bf:      	mulss	xmm5, xmm7
     3c3:      	movaps	xmm7, xmm2
     3c6:      	shufps	xmm7, xmm1, 0xdf        # xmm7 = xmm7[3,3],xmm1[1,3]
     3ca:      	movaps	xmm9, xmm2
     3ce:      	shufps	xmm9, xmm8, 0x2f        # xmm9 = xmm9[3,3],xmm8[2,0]
     3d3:      	movaps	xmm8, xmm2
     3d7:      	movsd	xmm8, xmm4              # xmm8 = xmm4[0],xmm8[1]
     3dc:      	mulps	xmm8, xmm7
     3e0:      	shufps	xmm4, xmm5, 0x24        # xmm4 = xmm4[0,1],xmm5[2,0]
     3e4:      	addps	xmm4, xmm9
     3e8:      	shufps	xmm4, xmm8, 0x23        # xmm4 = xmm4[3,0],xmm8[2,0]
     3ed:      	shufps	xmm8, xmm4, 0x24        # xmm8 = xmm8[0,1],xmm4[2,0]
     3f2:      	shufps	xmm2, xmm2, 0xb4        # xmm2 = xmm2[0,1,3,2]
     3f6:      	shufps	xmm1, xmm1, 0x5         # xmm1 = xmm1[1,1,0,0]
     3fa:      	mulps	xmm1, xmm2
     3fd:      	addps	xmm1, xmm8
     401:      	addps	xmm3, xmm1
     404:      	subps	xmm6, xmm1
     407:      	shufps	xmm6, xmm3, 0x23        # xmm6 = xmm6[3,0],xmm3[2,0]
     40b:      	shufps	xmm3, xmm6, 0x24        # xmm3 = xmm3[0,1],xmm6[2,0]
     40f:      	movups	xmmword ptr [rdx + rax - 0x40], xmm3
     414:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0xa0]
     41c:      	movss	xmm5, dword ptr [rcx + 2*rax - 0x9c]
     425:      	movsd	xmm4, qword ptr [rcx + 2*rax - 0x20]
     42b:      	movsd	xmm1, qword ptr [rcx + 2*rax - 0x18]
     431:      	movaps	xmm8, xmm2
     435:      	unpckhpd	xmm8, xmm2              # xmm8 = xmm8[1],xmm2[1]
     43a:      	movsd	xmm7, qword ptr [rcx + 2*rax - 0x1c]
     440:      	movaps	xmm3, xmm7
     443:      	shufps	xmm3, xmm7, 0x55        # xmm3 = xmm3[1,1],xmm7[1,1]
     447:      	mulss	xmm3, xmm5
     44b:      	mulss	xmm8, xmm4
     450:      	movlhps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
     454:      	movaps	xmm6, xmm5
     457:      	mulss	xmm6, xmm4
     45b:      	movaps	xmm9, xmm2
     45f:      	mulss	xmm9, xmm7
     464:      	movaps	xmm3, xmm2
     467:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     46b:      	mulps	xmm3, xmm7
     46e:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
     472:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
     476:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
     479:      	shufps	xmm9, xmm2, 0x30        # xmm9 = xmm9[0,0],xmm2[3,0]
     47e:      	shufps	xmm8, xmm9, 0x82        # xmm8 = xmm8[2,0],xmm9[0,2]
     483:      	subps	xmm3, xmm8
     487:      	mulps	xmm6, xmm2
     48a:      	movaps	xmm8, xmm2
     48e:      	mulss	xmm8, xmm4
     493:      	addss	xmm8, xmm0
     498:      	mulss	xmm5, xmm7
     49c:      	movaps	xmm7, xmm2
     49f:      	shufps	xmm7, xmm1, 0xdf        # xmm7 = xmm7[3,3],xmm1[1,3]
     4a3:      	movaps	xmm9, xmm2
     4a7:      	shufps	xmm9, xmm8, 0x2f        # xmm9 = xmm9[3,3],xmm8[2,0]
     4ac:      	movaps	xmm8, xmm2
     4b0:      	movsd	xmm8, xmm4              # xmm8 = xmm4[0],xmm8[1]
     4b5:      	mulps	xmm8, xmm7
     4b9:      	shufps	xmm4, xmm5, 0x24        # xmm4 = xmm4[0,1],xmm5[2,0]
     4bd:      	addps	xmm4, xmm9
     4c1:      	shufps	xmm4, xmm8, 0x23        # xmm4 = xmm4[3,0],xmm8[2,0]
     4c6:      	shufps	xmm8, xmm4, 0x24        # xmm8 = xmm8[0,1],xmm4[2,0]
     4cb:      	shufps	xmm2, xmm2, 0xb4        # xmm2 = xmm2[0,1,3,2]
     4cf:      	shufps	xmm1, xmm1, 0x5         # xmm1 = xmm1[1,1,0,0]
     4d3:      	mulps	xmm1, xmm2
     4d6:      	addps	xmm1, xmm8
     4da:      	addps	xmm3, xmm1
     4dd:      	subps	xmm6, xmm1
     4e0:      	shufps	xmm6, xmm3, 0x23        # xmm6 = xmm6[3,0],xmm3[2,0]
     4e4:      	shufps	xmm3, xmm6, 0x24        # xmm3 = xmm3[0,1],xmm6[2,0]
     4e8:      	movups	xmmword ptr [rdx + rax - 0x30], xmm3
     4ed:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0x90]
     4f5:      	movss	xmm5, dword ptr [rcx + 2*rax - 0x8c]
     4fe:      	movsd	xmm4, qword ptr [rcx + 2*rax - 0x10]
     504:      	movsd	xmm1, qword ptr [rcx + 2*rax - 0x8]
     50a:      	movaps	xmm8, xmm2
     50e:      	unpckhpd	xmm8, xmm2              # xmm8 = xmm8[1],xmm2[1]
     513:      	movsd	xmm7, qword ptr [rcx + 2*rax - 0xc]
     519:      	movaps	xmm3, xmm7
     51c:      	shufps	xmm3, xmm7, 0x55        # xmm3 = xmm3[1,1],xmm7[1,1]
     520:      	mulss	xmm3, xmm5
     524:      	mulss	xmm8, xmm4
     529:      	movlhps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
     52d:      	movaps	xmm6, xmm5
     530:      	mulss	xmm6, xmm4
     534:      	movaps	xmm9, xmm2
     538:      	mulss	xmm9, xmm7
     53d:      	movaps	xmm3, xmm2
     540:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     544:      	mulps	xmm3, xmm7
     547:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
     54b:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
     54f:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
     552:      	shufps	xmm9, xmm2, 0x30        # xmm9 = xmm9[0,0],xmm2[3,0]
     557:      	shufps	xmm8, xmm9, 0x82        # xmm8 = xmm8[2,0],xmm9[0,2]
     55c:      	subps	xmm3, xmm8
     560:      	mulps	xmm6, xmm2
     563:      	movaps	xmm8, xmm2
     567:      	mulss	xmm8, xmm4
     56c:      	addss	xmm8, xmm0
     571:      	mulss	xmm5, xmm7
     575:      	movaps	xmm7, xmm2
     578:      	shufps	xmm7, xmm1, 0xdf        # xmm7 = xmm7[3,3],xmm1[1,3]
     57c:      	movaps	xmm9, xmm2
     580:      	shufps	xmm9, xmm8, 0x2f        # xmm9 = xmm9[3,3],xmm8[2,0]
     585:      	movaps	xmm8, xmm2
     589:      	movsd	xmm8, xmm4              # xmm8 = xmm4[0],xmm8[1]
     58e:      	mulps	xmm8, xmm7
     592:      	shufps	xmm4, xmm5, 0x24        # xmm4 = xmm4[0,1],xmm5[2,0]
     596:      	addps	xmm4, xmm9
     59a:      	shufps	xmm4, xmm8, 0x23        # xmm4 = xmm4[3,0],xmm8[2,0]
     59f:      	shufps	xmm8, xmm4, 0x24        # xmm8 = xmm8[0,1],xmm4[2,0]
     5a4:      	shufps	xmm2, xmm2, 0xb4        # xmm2 = xmm2[0,1,3,2]
     5a8:      	shufps	xmm1, xmm1, 0x5         # xmm1 = xmm1[1,1,0,0]
     5ac:      	mulps	xmm1, xmm2
     5af:      	addps	xmm1, xmm8
     5b3:      	addps	xmm3, xmm1
     5b6:      	subps	xmm6, xmm1
     5b9:      	shufps	xmm6, xmm3, 0x23        # xmm6 = xmm6[3,0],xmm3[2,0]
     5bd:      	shufps	xmm3, xmm6, 0x24        # xmm3 = xmm3[0,1],xmm6[2,0]
     5c1:      	movups	xmmword ptr [rdx + rax - 0x20], xmm3
     5c6:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0x80]
     5cb:      	movss	xmm5, dword ptr [rcx + 2*rax - 0x7c]
     5d1:      	movsd	xmm4, qword ptr [rcx + 2*rax]
     5d6:      	movsd	xmm1, qword ptr [rcx + 2*rax + 0x8]
     5dc:      	movaps	xmm8, xmm2
     5e0:      	unpckhpd	xmm8, xmm2              # xmm8 = xmm8[1],xmm2[1]
     5e5:      	movsd	xmm7, qword ptr [rcx + 2*rax + 0x4]
     5eb:      	movaps	xmm3, xmm7
     5ee:      	shufps	xmm3, xmm7, 0x55        # xmm3 = xmm3[1,1],xmm7[1,1]
     5f2:      	mulss	xmm3, xmm5
     5f6:      	mulss	xmm8, xmm4
     5fb:      	movlhps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
     5ff:      	movaps	xmm6, xmm5
     602:      	mulss	xmm6, xmm4
     606:      	movaps	xmm9, xmm2
     60a:      	mulss	xmm9, xmm7
     60f:      	movaps	xmm3, xmm2
     612:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     616:      	mulps	xmm3, xmm7
     619:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
     61d:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
     621:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
     624:      	shufps	xmm9, xmm2, 0x30        # xmm9 = xmm9[0,0],xmm2[3,0]
     629:      	shufps	xmm8, xmm9, 0x82        # xmm8 = xmm8[2,0],xmm9[0,2]
     62e:      	subps	xmm3, xmm8
     632:      	mulps	xmm6, xmm2
     635:      	movaps	xmm8, xmm2
     639:      	mulss	xmm8, xmm4
     63e:      	addss	xmm8, xmm0
     643:      	mulss	xmm5, xmm7
     647:      	movaps	xmm7, xmm2
     64a:      	shufps	xmm7, xmm1, 0xdf        # xmm7 = xmm7[3,3],xmm1[1,3]
     64e:      	movaps	xmm9, xmm2
     652:      	shufps	xmm9, xmm8, 0x2f        # xmm9 = xmm9[3,3],xmm8[2,0]
     657:      	movaps	xmm8, xmm2
     65b:      	movsd	xmm8, xmm4              # xmm8 = xmm4[0],xmm8[1]
     660:      	mulps	xmm8, xmm7
     664:      	shufps	xmm4, xmm5, 0x24        # xmm4 = xmm4[0,1],xmm5[2,0]
     668:      	addps	xmm4, xmm9
     66c:      	shufps	xmm4, xmm8, 0x23        # xmm4 = xmm4[3,0],xmm8[2,0]
     671:      	shufps	xmm8, xmm4, 0x24        # xmm8 = xmm8[0,1],xmm4[2,0]
     676:      	shufps	xmm2, xmm2, 0xb4        # xmm2 = xmm2[0,1,3,2]
     67a:      	shufps	xmm1, xmm1, 0x5         # xmm1 = xmm1[1,1,0,0]
     67e:      	mulps	xmm1, xmm2
     681:      	addps	xmm1, xmm8
     685:      	addps	xmm3, xmm1
     688:      	subps	xmm6, xmm1
     68b:      	shufps	xmm6, xmm3, 0x23        # xmm6 = xmm6[3,0],xmm3[2,0]
     68f:      	shufps	xmm3, xmm6, 0x24        # xmm3 = xmm3[0,1],xmm6[2,0]
     693:      	movups	xmmword ptr [rdx + rax - 0x10], xmm3
     698:      	movups	xmm2, xmmword ptr [rcx + 2*rax - 0x70]
     69d:      	movss	xmm5, dword ptr [rcx + 2*rax - 0x6c]
     6a3:      	movsd	xmm4, qword ptr [rcx + 2*rax + 0x10]
     6a9:      	movsd	xmm1, qword ptr [rcx + 2*rax + 0x18]
     6af:      	movaps	xmm8, xmm2
     6b3:      	unpckhpd	xmm8, xmm2              # xmm8 = xmm8[1],xmm2[1]
     6b8:      	movsd	xmm7, qword ptr [rcx + 2*rax + 0x14]
     6be:      	movaps	xmm3, xmm7
     6c1:      	shufps	xmm3, xmm7, 0x55        # xmm3 = xmm3[1,1],xmm7[1,1]
     6c5:      	mulss	xmm3, xmm5
     6c9:      	mulss	xmm8, xmm4
     6ce:      	movlhps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0]
     6d2:      	movaps	xmm6, xmm5
     6d5:      	mulss	xmm6, xmm4
     6d9:      	movaps	xmm9, xmm2
     6dd:      	mulss	xmm9, xmm7
     6e2:      	movaps	xmm3, xmm2
     6e5:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     6e9:      	mulps	xmm3, xmm7
     6ec:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
     6f0:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
     6f4:      	movlhps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
     6f7:      	shufps	xmm9, xmm2, 0x30        # xmm9 = xmm9[0,0],xmm2[3,0]
     6fc:      	shufps	xmm8, xmm9, 0x82        # xmm8 = xmm8[2,0],xmm9[0,2]
     701:      	subps	xmm3, xmm8
     705:      	mulps	xmm6, xmm2
     708:      	movaps	xmm8, xmm2
     70c:      	mulss	xmm8, xmm4
     711:      	addss	xmm8, xmm0
     716:      	mulss	xmm5, xmm7
     71a:      	movaps	xmm7, xmm2
     71d:      	shufps	xmm7, xmm1, 0xdf        # xmm7 = xmm7[3,3],xmm1[1,3]
     721:      	movaps	xmm9, xmm2
     725:      	shufps	xmm9, xmm8, 0x2f        # xmm9 = xmm9[3,3],xmm8[2,0]
     72a:      	movaps	xmm8, xmm2
     72e:      	movsd	xmm8, xmm4              # xmm8 = xmm4[0],xmm8[1]
     733:      	mulps	xmm8, xmm7
     737:      	shufps	xmm4, xmm5, 0x24        # xmm4 = xmm4[0,1],xmm5[2,0]
     73b:      	addps	xmm4, xmm9
     73f:      	shufps	xmm4, xmm8, 0x23        # xmm4 = xmm4[3,0],xmm8[2,0]
     744:      	shufps	xmm8, xmm4, 0x24        # xmm8 = xmm8[0,1],xmm4[2,0]
     749:      	shufps	xmm2, xmm2, 0xb4        # xmm2 = xmm2[0,1,3,2]
     74d:      	shufps	xmm1, xmm1, 0x5         # xmm1 = xmm1[1,1,0,0]
     751:      	mulps	xmm1, xmm2
     754:      	addps	xmm1, xmm8
     758:      	addps	xmm3, xmm1
     75b:      	subps	xmm6, xmm1
     75e:      	shufps	xmm6, xmm3, 0x23        # xmm6 = xmm6[3,0],xmm3[2,0]
     762:      	shufps	xmm3, xmm6, 0x24        # xmm3 = xmm3[0,1],xmm6[2,0]
     766:      	movups	xmmword ptr [rdx + rax], xmm3
     76a:      	sub	rax, -0x80
     76e:      	dec	r8
     771:      	jne	0xb0 <mag_hamilton_Quatf8_independent+0xb0>
     777:      	movaps	xmm6, xmmword ptr [rsp]
     77b:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     780:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     786:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     78c:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     792:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     798:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     79e:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     7a4:      	movaps	xmm14, xmmword ptr [rsp + 0x80]
     7ad:      	movaps	xmm15, xmmword ptr [rsp + 0x90]
     7b6:      	add	rsp, 0xa8
     7bd:      	pop	rbx
     7be:      	pop	rdi
     7bf:      	pop	rsi
     7c0:      	pop	r12
     7c2:      	pop	r14
     7c4:      	pop	r15
     7c6:      	ret
     7c7:      	mov	rax, r8
     7ca:      	and	rax, -0x4
     7ce:      	xor	r9d, r9d
     7d1:      	nop	word ptr cs:[rax + rax]
     7e0:      	mov	rsi, r9
     7e3:      	or	rsi, 0x1
     7e7:      	mov	r11, r9
     7ea:      	mov	r10, r9
     7ed:      	or	r11, 0x2
     7f1:      	or	r10, 0x3
     7f5:      	mov	rbx, r9
     7f8:      	shl	rbx, 0x8
     7fc:      	mov	r14, rsi
     7ff:      	shl	r14, 0x8
     803:      	mov	r15, r11
     806:      	mov	r12, r10
     809:      	shl	r15, 0x8
     80d:      	mov	rdi, r9
     810:      	shl	rdi, 0x7
     814:      	shl	rsi, 0x7
     818:      	shl	r12, 0x8
     81c:      	shl	r11, 0x7
     820:      	shl	r10, 0x7
     824:      	movss	xmm1, dword ptr [rcx + r12 + 0x8c]
     82e:      	movss	xmm6, dword ptr [rcx + r15 + 0x8c]
     838:      	movss	xmm5, dword ptr [rcx + rbx + 0x8c]
     841:      	movss	xmm2, dword ptr [rcx + r14 + 0x8c]
     84b:      	movss	xmm3, dword ptr [rcx + r12]
     851:      	unpcklps	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0],xmm6[1],xmm1[1]
     854:      	movss	xmm1, dword ptr [rcx + r12 + 0x4]
     85b:      	movss	xmm4, dword ptr [rcx + r12 + 0x8]
     862:      	movss	xmm7, dword ptr [rcx + r12 + 0xc]
     869:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     86c:      	movss	xmm8, dword ptr [rcx + r15]
     872:      	unpcklps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0],xmm8[1],xmm3[1]
     876:      	movss	xmm9, dword ptr [rcx + r15 + 0x4]
     87d:      	unpcklps	xmm9, xmm1              # xmm9 = xmm9[0],xmm1[0],xmm9[1],xmm1[1]
     881:      	movss	xmm10, dword ptr [rcx + r15 + 0x8]
     888:      	unpcklps	xmm10, xmm4             # xmm10 = xmm10[0],xmm4[0],xmm10[1],xmm4[1]
     88c:      	movss	xmm11, dword ptr [rcx + r15 + 0xc]
     893:      	unpcklps	xmm11, xmm7             # xmm11 = xmm11[0],xmm7[0],xmm11[1],xmm7[1]
     897:      	movss	xmm4, dword ptr [rcx + rbx]
     89c:      	movss	xmm2, dword ptr [rcx + rbx + 0x4]
     8a2:      	movss	xmm3, dword ptr [rcx + rbx + 0x8]
     8a8:      	movlhps	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0]
     8ab:      	movss	xmm1, dword ptr [rcx + rbx + 0xc]
     8b1:      	movss	xmm6, dword ptr [rcx + r14]
     8b7:      	unpcklps	xmm4, xmm6              # xmm4 = xmm4[0],xmm6[0],xmm4[1],xmm6[1]
     8ba:      	movlhps	xmm4, xmm8              # xmm4 = xmm4[0],xmm8[0]
     8be:      	movss	xmm6, dword ptr [rcx + r14 + 0x4]
     8c5:      	unpcklps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0],xmm2[1],xmm6[1]
     8c8:      	movss	xmm6, dword ptr [rcx + r14 + 0x8]
     8cf:      	movlhps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0]
     8d3:      	unpcklps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0],xmm3[1],xmm6[1]
     8d6:      	movss	xmm6, dword ptr [rcx + r14 + 0xc]
     8dd:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
     8e0:      	movlhps	xmm3, xmm10             # xmm3 = xmm3[0],xmm10[0]
     8e4:      	movlhps	xmm1, xmm11             # xmm1 = xmm1[0],xmm11[0]
     8e8:      	movaps	xmm8, xmm5
     8ec:      	movss	xmm6, dword ptr [rcx + r12 + 0x80]
     8f6:      	movaps	xmm9, xmm5
     8fa:      	movss	xmm12, dword ptr [rcx + r15 + 0x80]
     904:      	unpcklps	xmm12, xmm6             # xmm12 = xmm12[0],xmm6[0],xmm12[1],xmm6[1]
     908:      	movss	xmm6, dword ptr [rcx + rbx + 0x80]
     911:      	movaps	xmm7, xmm1
     914:      	movaps	xmm10, xmm1
     918:      	movaps	xmm11, xmm1
     91c:      	mulps	xmm1, xmm5
     91f:      	movss	xmm13, dword ptr [rcx + r14 + 0x80]
     929:      	unpcklps	xmm6, xmm13             # xmm6 = xmm6[0],xmm13[0],xmm6[1],xmm13[1]
     92d:      	movlhps	xmm6, xmm12             # xmm6 = xmm6[0],xmm12[0]
     931:      	mulps	xmm5, xmm4
     934:      	movss	xmm12, dword ptr [rcx + r12 + 0x84]
     93e:      	movss	xmm13, dword ptr [rcx + r15 + 0x84]
     948:      	unpcklps	xmm13, xmm12            # xmm13 = xmm13[0],xmm12[0],xmm13[1],xmm12[1]
     94c:      	mulps	xmm8, xmm2
     950:      	movss	xmm12, dword ptr [rcx + rbx + 0x84]
     95a:      	movss	xmm14, dword ptr [rcx + r14 + 0x84]
     964:      	unpcklps	xmm12, xmm14            # xmm12 = xmm12[0],xmm14[0],xmm12[1],xmm14[1]
     968:      	mulps	xmm9, xmm3
     96c:      	movlhps	xmm12, xmm13            # xmm12 = xmm12[0],xmm13[0]
     970:      	movss	xmm13, dword ptr [rcx + r12 + 0x88]
     97a:      	movss	xmm14, dword ptr [rcx + r15 + 0x88]
     984:      	mulps	xmm7, xmm6
     987:      	unpcklps	xmm14, xmm13            # xmm14 = xmm14[0],xmm13[0],xmm14[1],xmm13[1]
     98b:      	movss	xmm13, dword ptr [rcx + rbx + 0x88]
     995:      	movss	xmm15, dword ptr [rcx + r14 + 0x88]
     99f:      	mulps	xmm10, xmm12
     9a3:      	unpcklps	xmm13, xmm15            # xmm13 = xmm13[0],xmm15[0],xmm13[1],xmm15[1]
     9a7:      	movlhps	xmm13, xmm14            # xmm13 = xmm13[0],xmm14[0]
     9ab:      	movaps	xmm14, xmm2
     9af:      	mulps	xmm11, xmm13
     9b3:      	mulps	xmm14, xmm13
     9b7:      	movaps	xmm15, xmm3
     9bb:      	mulps	xmm15, xmm6
     9bf:      	addps	xmm7, xmm5
     9c2:      	movaps	xmm5, xmm2
     9c5:      	mulps	xmm5, xmm6
     9c8:      	movaps	xmm0, xmm4
     9cb:      	addps	xmm10, xmm8
     9cf:      	mulps	xmm6, xmm4
     9d2:      	mulps	xmm4, xmm13
     9d6:      	addps	xmm11, xmm9
     9da:      	mulps	xmm13, xmm3
     9de:      	mulps	xmm3, xmm12
     9e2:      	subps	xmm3, xmm14
     9e6:      	subps	xmm4, xmm15
     9ea:      	mulps	xmm0, xmm12
     9ee:      	subps	xmm5, xmm0
     9f1:      	addps	xmm4, xmm10
     9f5:      	addps	xmm5, xmm11
     9f9:      	xorps	xmm0, xmm0
     9fc:      	addps	xmm6, xmm0
     9ff:      	mulps	xmm12, xmm2
     a03:      	addps	xmm3, xmm7
     a06:      	addps	xmm12, xmm6
     a0a:      	addps	xmm13, xmm12
     a0e:      	movss	dword ptr [rdx + rdi], xmm3
     a13:      	subps	xmm1, xmm13
     a17:      	movss	dword ptr [rdx + rdi + 0x4], xmm4
     a1d:      	movaps	xmm0, xmm4
     a20:      	shufps	xmm0, xmm3, 0x11        # xmm0 = xmm0[1,0],xmm3[1,0]
     a24:      	shufps	xmm0, xmm3, 0xe2        # xmm0 = xmm0[2,0],xmm3[2,3]
     a28:      	movlps	qword ptr [rdx + rsi], xmm0
     a2c:      	movaps	xmm0, xmm3
     a2f:      	unpckhps	xmm0, xmm4              # xmm0 = xmm0[2],xmm4[2],xmm0[3],xmm4[3]
     a32:      	movlps	qword ptr [rdx + r11], xmm0
     a37:      	shufps	xmm4, xmm3, 0xff        # xmm4 = xmm4[3,3],xmm3[3,3]
     a3b:      	shufps	xmm4, xmm3, 0xe2        # xmm4 = xmm4[2,0],xmm3[2,3]
     a3f:      	movlps	qword ptr [rdx + r10], xmm4
     a44:      	movss	dword ptr [rdx + rdi + 0x8], xmm5
     a4a:      	movss	dword ptr [rdx + rdi + 0xc], xmm1
     a50:      	movaps	xmm0, xmm1
     a53:      	shufps	xmm0, xmm5, 0x11        # xmm0 = xmm0[1,0],xmm5[1,0]
     a57:      	shufps	xmm0, xmm5, 0xe2        # xmm0 = xmm0[2,0],xmm5[2,3]
     a5b:      	movlps	qword ptr [rdx + rsi + 0x8], xmm0
     a60:      	movaps	xmm0, xmm5
     a63:      	unpckhps	xmm0, xmm1              # xmm0 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     a66:      	movlps	qword ptr [rdx + r11 + 0x8], xmm0
     a6c:      	shufps	xmm1, xmm5, 0xff        # xmm1 = xmm1[3,3],xmm5[3,3]
     a70:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
     a74:      	movlps	qword ptr [rdx + r10 + 0x8], xmm1
     a7a:      	movss	xmm0, dword ptr [rcx + r12 + 0x9c]
     a84:      	movss	xmm1, dword ptr [rcx + r15 + 0x9c]
     a8e:      	movss	xmm2, dword ptr [rcx + r14 + 0x9c]
     a98:      	movss	xmm5, dword ptr [rcx + rbx + 0x9c]
     aa1:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     aa4:      	movss	xmm0, dword ptr [rcx + r12 + 0x10]
     aab:      	movss	xmm3, dword ptr [rcx + r12 + 0x14]
     ab2:      	movss	xmm4, dword ptr [rcx + r12 + 0x18]
     ab9:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     abc:      	movss	xmm2, dword ptr [rcx + r12 + 0x1c]
     ac3:      	movss	xmm6, dword ptr [rcx + r15 + 0x10]
     aca:      	movss	xmm7, dword ptr [rcx + r15 + 0x14]
     ad1:      	unpcklps	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
     ad4:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     ad7:      	movss	xmm0, dword ptr [rcx + r15 + 0x18]
     ade:      	movss	xmm8, dword ptr [rcx + r15 + 0x1c]
     ae5:      	unpcklps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0],xmm0[1],xmm4[1]
     ae8:      	movss	xmm4, dword ptr [rcx + r14 + 0x10]
     aef:      	movss	xmm9, dword ptr [rcx + r14 + 0x14]
     af6:      	movss	xmm10, dword ptr [rcx + r14 + 0x18]
     afd:      	unpcklps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0],xmm8[1],xmm2[1]
     b01:      	movss	xmm11, dword ptr [rcx + r14 + 0x1c]
     b08:      	movss	xmm3, dword ptr [rcx + rbx + 0x10]
     b0e:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     b11:      	movlhps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0]
     b14:      	movlhps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     b17:      	movss	xmm2, dword ptr [rcx + rbx + 0x14]
     b1d:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
     b21:      	movlhps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0]
     b24:      	movss	xmm4, dword ptr [rcx + rbx + 0x18]
     b2a:      	unpcklps	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0],xmm4[1],xmm10[1]
     b2e:      	movss	xmm1, dword ptr [rcx + rbx + 0x1c]
     b34:      	movlhps	xmm4, xmm0              # xmm4 = xmm4[0],xmm0[0]
     b37:      	unpcklps	xmm1, xmm11             # xmm1 = xmm1[0],xmm11[0],xmm1[1],xmm11[1]
     b3b:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
     b3f:      	movaps	xmm8, xmm5
     b43:      	movaps	xmm6, xmm5
     b46:      	movss	xmm0, dword ptr [rcx + r12 + 0x90]
     b50:      	movss	xmm11, dword ptr [rcx + r15 + 0x90]
     b5a:      	unpcklps	xmm11, xmm0             # xmm11 = xmm11[0],xmm0[0],xmm11[1],xmm0[1]
     b5e:      	movaps	xmm7, xmm1
     b61:      	movaps	xmm9, xmm1
     b65:      	movaps	xmm10, xmm1
     b69:      	mulps	xmm1, xmm5
     b6c:      	movss	xmm0, dword ptr [rcx + r14 + 0x90]
     b76:      	movss	xmm12, dword ptr [rcx + rbx + 0x90]
     b80:      	unpcklps	xmm12, xmm0             # xmm12 = xmm12[0],xmm0[0],xmm12[1],xmm0[1]
     b84:      	mulps	xmm5, xmm3
     b87:      	movlhps	xmm12, xmm11            # xmm12 = xmm12[0],xmm11[0]
     b8b:      	movss	xmm0, dword ptr [rcx + r12 + 0x94]
     b95:      	movss	xmm13, dword ptr [rcx + r15 + 0x94]
     b9f:      	mulps	xmm8, xmm2
     ba3:      	unpcklps	xmm13, xmm0             # xmm13 = xmm13[0],xmm0[0],xmm13[1],xmm0[1]
     ba7:      	movss	xmm0, dword ptr [rcx + r14 + 0x94]
     bb1:      	movss	xmm11, dword ptr [rcx + rbx + 0x94]
     bbb:      	mulps	xmm6, xmm4
     bbe:      	unpcklps	xmm11, xmm0             # xmm11 = xmm11[0],xmm0[0],xmm11[1],xmm0[1]
     bc2:      	movlhps	xmm11, xmm13            # xmm11 = xmm11[0],xmm13[0]
     bc6:      	movss	xmm0, dword ptr [rcx + r12 + 0x98]
     bd0:      	mulps	xmm7, xmm12
     bd4:      	movss	xmm14, dword ptr [rcx + r15 + 0x98]
     bde:      	unpcklps	xmm14, xmm0             # xmm14 = xmm14[0],xmm0[0],xmm14[1],xmm0[1]
     be2:      	movss	xmm0, dword ptr [rcx + r14 + 0x98]
     bec:      	mulps	xmm9, xmm11
     bf0:      	movss	xmm13, dword ptr [rcx + rbx + 0x98]
     bfa:      	unpcklps	xmm13, xmm0             # xmm13 = xmm13[0],xmm0[0],xmm13[1],xmm0[1]
     bfe:      	movlhps	xmm13, xmm14            # xmm13 = xmm13[0],xmm14[0]
     c02:      	mulps	xmm10, xmm13
     c06:      	movaps	xmm0, xmm2
     c09:      	mulps	xmm0, xmm13
     c0d:      	movaps	xmm14, xmm4
     c11:      	addps	xmm7, xmm5
     c14:      	mulps	xmm14, xmm12
     c18:      	movaps	xmm5, xmm2
     c1b:      	movaps	xmm15, xmm3
     c1f:      	mulps	xmm5, xmm12
     c23:      	mulps	xmm12, xmm3
     c27:      	mulps	xmm3, xmm13
     c2b:      	addps	xmm9, xmm8
     c2f:      	mulps	xmm13, xmm4
     c33:      	mulps	xmm4, xmm11
     c37:      	addps	xmm10, xmm6
     c3b:      	subps	xmm4, xmm0
     c3e:      	subps	xmm3, xmm14
     c42:      	mulps	xmm15, xmm11
     c46:      	addps	xmm3, xmm9
     c4a:      	subps	xmm5, xmm15
     c4e:      	addps	xmm5, xmm10
     c52:      	addps	xmm12, xmmword ptr [rip] # 0xc5a <mag_hamilton_Quatf8_independent+0xc5a>
		0000000000000c56:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000000000000000000
     c5a:      	addps	xmm4, xmm7
     c5d:      	mulps	xmm11, xmm2
     c61:      	addps	xmm11, xmm12
     c65:      	addps	xmm13, xmm11
     c69:      	movss	dword ptr [rdx + rdi + 0x10], xmm4
     c6f:      	movss	dword ptr [rdx + rdi + 0x14], xmm3
     c75:      	movaps	xmm0, xmm3
     c78:      	shufps	xmm0, xmm4, 0x11        # xmm0 = xmm0[1,0],xmm4[1,0]
     c7c:      	subps	xmm1, xmm13
     c80:      	shufps	xmm0, xmm4, 0xe2        # xmm0 = xmm0[2,0],xmm4[2,3]
     c84:      	movaps	xmm2, xmm4
     c87:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     c8a:      	movlps	qword ptr [rdx + rsi + 0x10], xmm0
     c8f:      	movlps	qword ptr [rdx + r11 + 0x10], xmm2
     c95:      	shufps	xmm3, xmm4, 0xff        # xmm3 = xmm3[3,3],xmm4[3,3]
     c99:      	shufps	xmm3, xmm4, 0xe2        # xmm3 = xmm3[2,0],xmm4[2,3]
     c9d:      	movlps	qword ptr [rdx + r10 + 0x10], xmm3
     ca3:      	movss	dword ptr [rdx + rdi + 0x18], xmm5
     ca9:      	movss	dword ptr [rdx + rdi + 0x1c], xmm1
     caf:      	movaps	xmm0, xmm1
     cb2:      	shufps	xmm0, xmm5, 0x11        # xmm0 = xmm0[1,0],xmm5[1,0]
     cb6:      	shufps	xmm0, xmm5, 0xe2        # xmm0 = xmm0[2,0],xmm5[2,3]
     cba:      	movaps	xmm2, xmm5
     cbd:      	unpckhps	xmm2, xmm1              # xmm2 = xmm2[2],xmm1[2],xmm2[3],xmm1[3]
     cc0:      	movlps	qword ptr [rdx + rsi + 0x18], xmm0
     cc5:      	movlps	qword ptr [rdx + r11 + 0x18], xmm2
     ccb:      	shufps	xmm1, xmm5, 0xff        # xmm1 = xmm1[3,3],xmm5[3,3]
     ccf:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
     cd3:      	movlps	qword ptr [rdx + r10 + 0x18], xmm1
     cd9:      	movss	xmm0, dword ptr [rcx + r12 + 0xac]
     ce3:      	movss	xmm1, dword ptr [rcx + r15 + 0xac]
     ced:      	movss	xmm2, dword ptr [rcx + r14 + 0xac]
     cf7:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     cfa:      	movss	xmm5, dword ptr [rcx + rbx + 0xac]
     d03:      	movss	xmm0, dword ptr [rcx + r12 + 0x20]
     d0a:      	movss	xmm3, dword ptr [rcx + r12 + 0x24]
     d11:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     d14:      	movss	xmm2, dword ptr [rcx + r12 + 0x28]
     d1b:      	movss	xmm4, dword ptr [rcx + r12 + 0x2c]
     d22:      	movss	xmm6, dword ptr [rcx + r15 + 0x20]
     d29:      	unpcklps	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
     d2c:      	movss	xmm0, dword ptr [rcx + r15 + 0x24]
     d33:      	unpcklps	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0],xmm0[1],xmm3[1]
     d36:      	movss	xmm7, dword ptr [rcx + r15 + 0x28]
     d3d:      	unpcklps	xmm7, xmm2              # xmm7 = xmm7[0],xmm2[0],xmm7[1],xmm2[1]
     d40:      	movss	xmm8, dword ptr [rcx + r15 + 0x2c]
     d47:      	movss	xmm2, dword ptr [rcx + r14 + 0x20]
     d4e:      	movss	xmm9, dword ptr [rcx + r14 + 0x24]
     d55:      	unpcklps	xmm8, xmm4              # xmm8 = xmm8[0],xmm4[0],xmm8[1],xmm4[1]
     d59:      	movss	xmm10, dword ptr [rcx + r14 + 0x28]
     d60:      	movss	xmm11, dword ptr [rcx + r14 + 0x2c]
     d67:      	movss	xmm3, dword ptr [rcx + rbx + 0x20]
     d6d:      	movlhps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0]
     d70:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     d73:      	movss	xmm2, dword ptr [rcx + rbx + 0x24]
     d79:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
     d7d:      	movlhps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     d80:      	movlhps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0]
     d83:      	movss	xmm4, dword ptr [rcx + rbx + 0x28]
     d89:      	unpcklps	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0],xmm4[1],xmm10[1]
     d8d:      	movlhps	xmm4, xmm7              # xmm4 = xmm4[0],xmm7[0]
     d90:      	movss	xmm1, dword ptr [rcx + rbx + 0x2c]
     d96:      	unpcklps	xmm1, xmm11             # xmm1 = xmm1[0],xmm11[0],xmm1[1],xmm11[1]
     d9a:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
     d9e:      	movaps	xmm9, xmm5
     da2:      	movss	xmm0, dword ptr [rcx + r12 + 0xa0]
     dac:      	movss	xmm12, dword ptr [rcx + r15 + 0xa0]
     db6:      	unpcklps	xmm12, xmm0             # xmm12 = xmm12[0],xmm0[0],xmm12[1],xmm0[1]
     dba:      	movaps	xmm8, xmm5
     dbe:      	movss	xmm0, dword ptr [rcx + r14 + 0xa0]
     dc8:      	movss	xmm6, dword ptr [rcx + rbx + 0xa0]
     dd1:      	unpcklps	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
     dd4:      	movaps	xmm7, xmm1
     dd7:      	movaps	xmm10, xmm1
     ddb:      	movaps	xmm11, xmm1
     ddf:      	mulps	xmm1, xmm5
     de2:      	movaps	xmm0, xmm5
     de5:      	movlhps	xmm6, xmm12             # xmm6 = xmm6[0],xmm12[0]
     de9:      	movss	xmm5, dword ptr [rcx + r12 + 0xa4]
     df3:      	movss	xmm13, dword ptr [rcx + r15 + 0xa4]
     dfd:      	mulps	xmm0, xmm3
     e00:      	unpcklps	xmm13, xmm5             # xmm13 = xmm13[0],xmm5[0],xmm13[1],xmm5[1]
     e04:      	movss	xmm5, dword ptr [rcx + r14 + 0xa4]
     e0e:      	movss	xmm12, dword ptr [rcx + rbx + 0xa4]
     e18:      	mulps	xmm9, xmm2
     e1c:      	unpcklps	xmm12, xmm5             # xmm12 = xmm12[0],xmm5[0],xmm12[1],xmm5[1]
     e20:      	movlhps	xmm12, xmm13            # xmm12 = xmm12[0],xmm13[0]
     e24:      	movss	xmm5, dword ptr [rcx + r12 + 0xa8]
     e2e:      	mulps	xmm8, xmm4
     e32:      	movss	xmm14, dword ptr [rcx + r15 + 0xa8]
     e3c:      	unpcklps	xmm14, xmm5             # xmm14 = xmm14[0],xmm5[0],xmm14[1],xmm5[1]
     e40:      	movss	xmm5, dword ptr [rcx + r14 + 0xa8]
     e4a:      	mulps	xmm7, xmm6
     e4d:      	movss	xmm13, dword ptr [rcx + rbx + 0xa8]
     e57:      	unpcklps	xmm13, xmm5             # xmm13 = xmm13[0],xmm5[0],xmm13[1],xmm5[1]
     e5b:      	movlhps	xmm13, xmm14            # xmm13 = xmm13[0],xmm14[0]
     e5f:      	mulps	xmm10, xmm12
     e63:      	mulps	xmm11, xmm13
     e67:      	movaps	xmm14, xmm2
     e6b:      	movaps	xmm15, xmm4
     e6f:      	mulps	xmm14, xmm13
     e73:      	mulps	xmm15, xmm6
     e77:      	movaps	xmm5, xmm2
     e7a:      	mulps	xmm5, xmm6
     e7d:      	addps	xmm7, xmm0
     e80:      	movaps	xmm0, xmm3
     e83:      	mulps	xmm6, xmm3
     e86:      	addps	xmm10, xmm9
     e8a:      	mulps	xmm3, xmm13
     e8e:      	mulps	xmm13, xmm4
     e92:      	addps	xmm11, xmm8
     e96:      	mulps	xmm4, xmm12
     e9a:      	subps	xmm3, xmm15
     e9e:      	mulps	xmm0, xmm12
     ea2:      	subps	xmm4, xmm14
     ea6:      	subps	xmm5, xmm0
     ea9:      	addps	xmm5, xmm11
     ead:      	addps	xmm6, xmmword ptr [rip] # 0xeb4 <mag_hamilton_Quatf8_independent+0xeb4>
		0000000000000eb0:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000000000000000000
     eb4:      	addps	xmm3, xmm10
     eb8:      	mulps	xmm12, xmm2
     ebc:      	addps	xmm12, xmm6
     ec0:      	addps	xmm13, xmm12
     ec4:      	addps	xmm4, xmm7
     ec7:      	movss	dword ptr [rdx + rdi + 0x20], xmm4
     ecd:      	movss	dword ptr [rdx + rdi + 0x24], xmm3
     ed3:      	movaps	xmm0, xmm3
     ed6:      	subps	xmm1, xmm13
     eda:      	shufps	xmm0, xmm4, 0x11        # xmm0 = xmm0[1,0],xmm4[1,0]
     ede:      	shufps	xmm0, xmm4, 0xe2        # xmm0 = xmm0[2,0],xmm4[2,3]
     ee2:      	movaps	xmm2, xmm4
     ee5:      	movlps	qword ptr [rdx + rsi + 0x20], xmm0
     eea:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     eed:      	movlps	qword ptr [rdx + r11 + 0x20], xmm2
     ef3:      	shufps	xmm3, xmm4, 0xff        # xmm3 = xmm3[3,3],xmm4[3,3]
     ef7:      	shufps	xmm3, xmm4, 0xe2        # xmm3 = xmm3[2,0],xmm4[2,3]
     efb:      	movlps	qword ptr [rdx + r10 + 0x20], xmm3
     f01:      	movss	dword ptr [rdx + rdi + 0x28], xmm5
     f07:      	movss	dword ptr [rdx + rdi + 0x2c], xmm1
     f0d:      	movaps	xmm0, xmm1
     f10:      	shufps	xmm0, xmm5, 0x11        # xmm0 = xmm0[1,0],xmm5[1,0]
     f14:      	shufps	xmm0, xmm5, 0xe2        # xmm0 = xmm0[2,0],xmm5[2,3]
     f18:      	movaps	xmm2, xmm5
     f1b:      	movlps	qword ptr [rdx + rsi + 0x28], xmm0
     f20:      	unpckhps	xmm2, xmm1              # xmm2 = xmm2[2],xmm1[2],xmm2[3],xmm1[3]
     f23:      	shufps	xmm1, xmm5, 0xff        # xmm1 = xmm1[3,3],xmm5[3,3]
     f27:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
     f2b:      	movlps	qword ptr [rdx + r11 + 0x28], xmm2
     f31:      	movlps	qword ptr [rdx + r10 + 0x28], xmm1
     f37:      	movss	xmm0, dword ptr [rcx + r12 + 0xbc]
     f41:      	movss	xmm1, dword ptr [rcx + r15 + 0xbc]
     f4b:      	movss	xmm2, dword ptr [rcx + r14 + 0xbc]
     f55:      	movss	xmm5, dword ptr [rcx + rbx + 0xbc]
     f5e:      	movss	xmm3, dword ptr [rcx + r12 + 0x30]
     f65:      	movss	xmm4, dword ptr [rcx + r12 + 0x34]
     f6c:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     f6f:      	movss	xmm0, dword ptr [rcx + r12 + 0x38]
     f76:      	movss	xmm6, dword ptr [rcx + r12 + 0x3c]
     f7d:      	movss	xmm7, dword ptr [rcx + r15 + 0x30]
     f84:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     f87:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     f8a:      	movss	xmm8, dword ptr [rcx + r15 + 0x34]
     f91:      	movss	xmm9, dword ptr [rcx + r15 + 0x38]
     f98:      	unpcklps	xmm8, xmm4              # xmm8 = xmm8[0],xmm4[0],xmm8[1],xmm4[1]
     f9c:      	unpcklps	xmm9, xmm0              # xmm9 = xmm9[0],xmm0[0],xmm9[1],xmm0[1]
     fa0:      	movss	xmm0, dword ptr [rcx + r15 + 0x3c]
     fa7:      	movss	xmm2, dword ptr [rcx + r14 + 0x30]
     fae:      	unpcklps	xmm0, xmm6              # xmm0 = xmm0[0],xmm6[0],xmm0[1],xmm6[1]
     fb1:      	movss	xmm4, dword ptr [rcx + r14 + 0x34]
     fb8:      	movss	xmm6, dword ptr [rcx + r14 + 0x38]
     fbf:      	movss	xmm10, dword ptr [rcx + r14 + 0x3c]
     fc6:      	movlhps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0]
     fc9:      	movss	xmm3, dword ptr [rcx + rbx + 0x30]
     fcf:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     fd2:      	movss	xmm2, dword ptr [rcx + rbx + 0x34]
     fd8:      	movlhps	xmm3, xmm7              # xmm3 = xmm3[0],xmm7[0]
     fdb:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     fde:      	movss	xmm4, dword ptr [rcx + rbx + 0x38]
     fe4:      	unpcklps	xmm4, xmm6              # xmm4 = xmm4[0],xmm6[0],xmm4[1],xmm6[1]
     fe7:      	movlhps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0]
     feb:      	movlhps	xmm4, xmm9              # xmm4 = xmm4[0],xmm9[0]
     fef:      	movss	xmm1, dword ptr [rcx + rbx + 0x3c]
     ff5:      	unpcklps	xmm1, xmm10             # xmm1 = xmm1[0],xmm10[0],xmm1[1],xmm10[1]
     ff9:      	movlhps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0]
     ffc:      	movaps	xmm9, xmm5
    1000:      	movss	xmm0, dword ptr [rcx + r12 + 0xb0]
    100a:      	movss	xmm12, dword ptr [rcx + r15 + 0xb0]
    1014:      	movaps	xmm8, xmm5
    1018:      	unpcklps	xmm12, xmm0             # xmm12 = xmm12[0],xmm0[0],xmm12[1],xmm0[1]
    101c:      	movss	xmm13, dword ptr [rcx + r14 + 0xb0]
    1026:      	movss	xmm6, dword ptr [rcx + rbx + 0xb0]
    102f:      	movaps	xmm7, xmm1
    1032:      	movaps	xmm10, xmm1
    1036:      	movaps	xmm11, xmm1
    103a:      	mulps	xmm1, xmm5
    103d:      	movaps	xmm0, xmm5
    1040:      	unpcklps	xmm6, xmm13             # xmm6 = xmm6[0],xmm13[0],xmm6[1],xmm13[1]
    1044:      	movlhps	xmm6, xmm12             # xmm6 = xmm6[0],xmm12[0]
    1048:      	movss	xmm5, dword ptr [rcx + r12 + 0xb4]
    1052:      	mulps	xmm0, xmm3
    1055:      	movss	xmm13, dword ptr [rcx + r15 + 0xb4]
    105f:      	unpcklps	xmm13, xmm5             # xmm13 = xmm13[0],xmm5[0],xmm13[1],xmm5[1]
    1063:      	movss	xmm5, dword ptr [rcx + r14 + 0xb4]
    106d:      	mulps	xmm9, xmm2
    1071:      	movss	xmm12, dword ptr [rcx + rbx + 0xb4]
    107b:      	unpcklps	xmm12, xmm5             # xmm12 = xmm12[0],xmm5[0],xmm12[1],xmm5[1]
    107f:      	movlhps	xmm12, xmm13            # xmm12 = xmm12[0],xmm13[0]
    1083:      	mulps	xmm8, xmm4
    1087:      	movss	xmm5, dword ptr [rcx + r12 + 0xb8]
    1091:      	movss	xmm14, dword ptr [rcx + r15 + 0xb8]
    109b:      	unpcklps	xmm14, xmm5             # xmm14 = xmm14[0],xmm5[0],xmm14[1],xmm5[1]
    109f:      	mulps	xmm7, xmm6
    10a2:      	movss	xmm5, dword ptr [rcx + r14 + 0xb8]
    10ac:      	movss	xmm13, dword ptr [rcx + rbx + 0xb8]
    10b6:      	unpcklps	xmm13, xmm5             # xmm13 = xmm13[0],xmm5[0],xmm13[1],xmm5[1]
    10ba:      	mulps	xmm10, xmm12
    10be:      	movlhps	xmm13, xmm14            # xmm13 = xmm13[0],xmm14[0]
    10c2:      	mulps	xmm11, xmm13
    10c6:      	movaps	xmm14, xmm2
    10ca:      	mulps	xmm14, xmm13
    10ce:      	movaps	xmm15, xmm4
    10d2:      	mulps	xmm15, xmm6
    10d6:      	movaps	xmm5, xmm2
    10d9:      	addps	xmm7, xmm0
    10dc:      	mulps	xmm5, xmm6
    10df:      	movaps	xmm0, xmm3
    10e2:      	mulps	xmm6, xmm3
    10e5:      	addps	xmm10, xmm9
    10e9:      	mulps	xmm3, xmm13
    10ed:      	mulps	xmm13, xmm4
    10f1:      	addps	xmm11, xmm8
    10f5:      	mulps	xmm4, xmm12
    10f9:      	subps	xmm3, xmm15
    10fd:      	subps	xmm4, xmm14
    1101:      	mulps	xmm0, xmm12
    1105:      	subps	xmm5, xmm0
    1108:      	addps	xmm5, xmm11
    110c:      	addps	xmm3, xmm10
    1110:      	addps	xmm6, xmmword ptr [rip] # 0x1117 <mag_hamilton_Quatf8_independent+0x1117>
		0000000000001113:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000000000000000000
    1117:      	mulps	xmm12, xmm2
    111b:      	addps	xmm12, xmm6
    111f:      	addps	xmm4, xmm7
    1122:      	addps	xmm13, xmm12
    1126:      	movss	dword ptr [rdx + rdi + 0x30], xmm4
    112c:      	movss	dword ptr [rdx + rdi + 0x34], xmm3
    1132:      	subps	xmm1, xmm13
    1136:      	movaps	xmm0, xmm3
    1139:      	shufps	xmm0, xmm4, 0x11        # xmm0 = xmm0[1,0],xmm4[1,0]
    113d:      	shufps	xmm0, xmm4, 0xe2        # xmm0 = xmm0[2,0],xmm4[2,3]
    1141:      	movlps	qword ptr [rdx + rsi + 0x30], xmm0
    1146:      	movaps	xmm0, xmm4
    1149:      	unpckhps	xmm0, xmm3              # xmm0 = xmm0[2],xmm3[2],xmm0[3],xmm3[3]
    114c:      	shufps	xmm3, xmm4, 0xff        # xmm3 = xmm3[3,3],xmm4[3,3]
    1150:      	movlps	qword ptr [rdx + r11 + 0x30], xmm0
    1156:      	shufps	xmm3, xmm4, 0xe2        # xmm3 = xmm3[2,0],xmm4[2,3]
    115a:      	movlps	qword ptr [rdx + r10 + 0x30], xmm3
    1160:      	movss	dword ptr [rdx + rdi + 0x38], xmm5
    1166:      	movss	dword ptr [rdx + rdi + 0x3c], xmm1
    116c:      	movaps	xmm0, xmm1
    116f:      	shufps	xmm0, xmm5, 0x11        # xmm0 = xmm0[1,0],xmm5[1,0]
    1173:      	shufps	xmm0, xmm5, 0xe2        # xmm0 = xmm0[2,0],xmm5[2,3]
    1177:      	movlps	qword ptr [rdx + rsi + 0x38], xmm0
    117c:      	movaps	xmm0, xmm5
    117f:      	unpckhps	xmm0, xmm1              # xmm0 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
    1182:      	shufps	xmm1, xmm5, 0xff        # xmm1 = xmm1[3,3],xmm5[3,3]
    1186:      	movlps	qword ptr [rdx + r11 + 0x38], xmm0
    118c:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
    1190:      	movlps	qword ptr [rdx + r10 + 0x38], xmm1
    1196:      	movss	xmm0, dword ptr [rcx + r12 + 0xcc]
    11a0:      	movss	xmm1, dword ptr [rcx + r15 + 0xcc]
    11aa:      	movss	xmm2, dword ptr [rcx + r14 + 0xcc]
    11b4:      	movss	xmm5, dword ptr [rcx + rbx + 0xcc]
    11bd:      	movss	xmm3, dword ptr [rcx + r12 + 0x40]
    11c4:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
    11c7:      	movss	xmm0, dword ptr [rcx + r12 + 0x44]
    11ce:      	movss	xmm4, dword ptr [rcx + r12 + 0x48]
    11d5:      	movss	xmm6, dword ptr [rcx + r12 + 0x4c]
    11dc:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
    11df:      	movss	xmm2, dword ptr [rcx + r15 + 0x40]
    11e6:      	unpcklps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0],xmm2[1],xmm3[1]
    11e9:      	movss	xmm7, dword ptr [rcx + r15 + 0x44]
    11f0:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
    11f3:      	movss	xmm0, dword ptr [rcx + r15 + 0x48]
    11fa:      	unpcklps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0],xmm0[1],xmm4[1]
    11fd:      	movss	xmm8, dword ptr [rcx + r15 + 0x4c]
    1204:      	unpcklps	xmm8, xmm6              # xmm8 = xmm8[0],xmm6[0],xmm8[1],xmm6[1]
    1208:      	movss	xmm3, dword ptr [rcx + r14 + 0x40]
    120f:      	movss	xmm6, dword ptr [rcx + r14 + 0x44]
    1216:      	movss	xmm9, dword ptr [rcx + r14 + 0x48]
    121d:      	movlhps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0]
    1220:      	movss	xmm10, dword ptr [rcx + r14 + 0x4c]
    1227:      	movss	xmm4, dword ptr [rcx + rbx + 0x40]
    122d:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
    1230:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
    1233:      	movss	xmm2, dword ptr [rcx + rbx + 0x44]
    1239:      	unpcklps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0],xmm2[1],xmm6[1]
    123c:      	movss	xmm3, dword ptr [rcx + rbx + 0x48]
    1242:      	movlhps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0]
    1245:      	unpcklps	xmm3, xmm9              # xmm3 = xmm3[0],xmm9[0],xmm3[1],xmm9[1]
    1249:      	movss	xmm1, dword ptr [rcx + rbx + 0x4c]
    124f:      	unpcklps	xmm1, xmm10             # xmm1 = xmm1[0],xmm10[0],xmm1[1],xmm10[1]
    1253:      	movlhps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0]
    1256:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
    125a:      	movaps	xmm7, xmm5
    125d:      	movss	xmm0, dword ptr [rcx + r12 + 0xc0]
    1267:      	movaps	xmm8, xmm5
    126b:      	movss	xmm11, dword ptr [rcx + r15 + 0xc0]
    1275:      	unpcklps	xmm11, xmm0             # xmm11 = xmm11[0],xmm0[0],xmm11[1],xmm0[1]
    1279:      	movss	xmm12, dword ptr [rcx + r14 + 0xc0]
    1283:      	movaps	xmm6, xmm1
    1286:      	movaps	xmm9, xmm1
    128a:      	movaps	xmm10, xmm1
    128e:      	mulps	xmm1, xmm5
    1291:      	movss	xmm13, dword ptr [rcx + rbx + 0xc0]
    129b:      	unpcklps	xmm13, xmm12            # xmm13 = xmm13[0],xmm12[0],xmm13[1],xmm12[1]
    129f:      	movlhps	xmm13, xmm11            # xmm13 = xmm13[0],xmm11[0]
    12a3:      	mulps	xmm5, xmm4
    12a6:      	movss	xmm0, dword ptr [rcx + r12 + 0xc4]
    12b0:      	movss	xmm12, dword ptr [rcx + r15 + 0xc4]
    12ba:      	unpcklps	xmm12, xmm0             # xmm12 = xmm12[0],xmm0[0],xmm12[1],xmm0[1]
    12be:      	mulps	xmm7, xmm2
    12c1:      	movss	xmm0, dword ptr [rcx + r14 + 0xc4]
    12cb:      	movss	xmm11, dword ptr [rcx + rbx + 0xc4]
    12d5:      	unpcklps	xmm11, xmm0             # xmm11 = xmm11[0],xmm0[0],xmm11[1],xmm0[1]
    12d9:      	mulps	xmm8, xmm3
    12dd:      	movlhps	xmm11, xmm12            # xmm11 = xmm11[0],xmm12[0]
    12e1:      	movss	xmm0, dword ptr [rcx + r12 + 0xc8]
    12eb:      	movss	xmm14, dword ptr [rcx + r15 + 0xc8]
    12f5:      	mulps	xmm6, xmm13
    12f9:      	unpcklps	xmm14, xmm0             # xmm14 = xmm14[0],xmm0[0],xmm14[1],xmm0[1]
    12fd:      	movss	xmm0, dword ptr [rcx + r14 + 0xc8]
    1307:      	movss	xmm12, dword ptr [rcx + rbx + 0xc8]
    1311:      	mulps	xmm9, xmm11
    1315:      	unpcklps	xmm12, xmm0             # xmm12 = xmm12[0],xmm0[0],xmm12[1],xmm0[1]
    1319:      	movlhps	xmm12, xmm14            # xmm12 = xmm12[0],xmm14[0]
    131d:      	movaps	xmm0, xmm2
    1320:      	mulps	xmm10, xmm12
    1324:      	mulps	xmm0, xmm12
    1328:      	movaps	xmm14, xmm3
    132c:      	mulps	xmm14, xmm13
    1330:      	addps	xmm6, xmm5
    1333:      	movaps	xmm5, xmm2
    1336:      	mulps	xmm5, xmm13
    133a:      	movaps	xmm15, xmm4
    133e:      	addps	xmm9, xmm7
    1342:      	mulps	xmm13, xmm4
    1346:      	mulps	xmm4, xmm12
    134a:      	addps	xmm10, xmm8
    134e:      	mulps	xmm12, xmm3
    1352:      	mulps	xmm3, xmm11
    1356:      	subps	xmm3, xmm0
    1359:      	subps	xmm4, xmm14
    135d:      	mulps	xmm15, xmm11
    1361:      	subps	xmm5, xmm15
    1365:      	addps	xmm4, xmm9
    1369:      	addps	xmm5, xmm10
    136d:      	addps	xmm13, xmmword ptr [rip] # 0x1375 <mag_hamilton_Quatf8_independent+0x1375>
		0000000000001371:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000000000000000000
    1375:      	mulps	xmm11, xmm2
    1379:      	addps	xmm3, xmm6
    137c:      	addps	xmm11, xmm13
    1380:      	addps	xmm12, xmm11
    1384:      	movss	dword ptr [rdx + rdi + 0x40], xmm3
    138a:      	subps	xmm1, xmm12
    138e:      	movss	dword ptr [rdx + rdi + 0x44], xmm4
    1394:      	movaps	xmm0, xmm4
    1397:      	shufps	xmm0, xmm3, 0x11        # xmm0 = xmm0[1,0],xmm3[1,0]
    139b:      	shufps	xmm0, xmm3, 0xe2        # xmm0 = xmm0[2,0],xmm3[2,3]
    139f:      	movlps	qword ptr [rdx + rsi + 0x40], xmm0
    13a4:      	movaps	xmm0, xmm3
    13a7:      	unpckhps	xmm0, xmm4              # xmm0 = xmm0[2],xmm4[2],xmm0[3],xmm4[3]
    13aa:      	movlps	qword ptr [rdx + r11 + 0x40], xmm0
    13b0:      	shufps	xmm4, xmm3, 0xff        # xmm4 = xmm4[3,3],xmm3[3,3]
    13b4:      	shufps	xmm4, xmm3, 0xe2        # xmm4 = xmm4[2,0],xmm3[2,3]
    13b8:      	movlps	qword ptr [rdx + r10 + 0x40], xmm4
    13be:      	movss	dword ptr [rdx + rdi + 0x48], xmm5
    13c4:      	movss	dword ptr [rdx + rdi + 0x4c], xmm1
    13ca:      	movaps	xmm0, xmm1
    13cd:      	shufps	xmm0, xmm5, 0x11        # xmm0 = xmm0[1,0],xmm5[1,0]
    13d1:      	shufps	xmm0, xmm5, 0xe2        # xmm0 = xmm0[2,0],xmm5[2,3]
    13d5:      	movlps	qword ptr [rdx + rsi + 0x48], xmm0
    13da:      	movaps	xmm0, xmm5
    13dd:      	unpckhps	xmm0, xmm1              # xmm0 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
    13e0:      	movlps	qword ptr [rdx + r11 + 0x48], xmm0
    13e6:      	shufps	xmm1, xmm5, 0xff        # xmm1 = xmm1[3,3],xmm5[3,3]
    13ea:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
    13ee:      	movlps	qword ptr [rdx + r10 + 0x48], xmm1
    13f4:      	movss	xmm0, dword ptr [rcx + r12 + 0xdc]
    13fe:      	movss	xmm1, dword ptr [rcx + r15 + 0xdc]
    1408:      	movss	xmm2, dword ptr [rcx + r14 + 0xdc]
    1412:      	movss	xmm5, dword ptr [rcx + rbx + 0xdc]
    141b:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
    141e:      	movss	xmm0, dword ptr [rcx + r12 + 0x50]
    1425:      	movss	xmm3, dword ptr [rcx + r12 + 0x54]
    142c:      	movss	xmm4, dword ptr [rcx + r12 + 0x58]
    1433:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
    1436:      	movss	xmm2, dword ptr [rcx + r12 + 0x5c]
    143d:      	movss	xmm6, dword ptr [rcx + r15 + 0x50]
    1444:      	movss	xmm7, dword ptr [rcx + r15 + 0x54]
    144b:      	unpcklps	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
    144e:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
    1451:      	movss	xmm0, dword ptr [rcx + r15 + 0x58]
    1458:      	movss	xmm8, dword ptr [rcx + r15 + 0x5c]
    145f:      	unpcklps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0],xmm0[1],xmm4[1]
    1462:      	movss	xmm4, dword ptr [rcx + r14 + 0x50]
    1469:      	movss	xmm9, dword ptr [rcx + r14 + 0x54]
    1470:      	movss	xmm10, dword ptr [rcx + r14 + 0x58]
    1477:      	unpcklps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0],xmm8[1],xmm2[1]
    147b:      	movss	xmm11, dword ptr [rcx + r14 + 0x5c]
    1482:      	movss	xmm3, dword ptr [rcx + rbx + 0x50]
    1488:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
    148b:      	movlhps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0]
    148e:      	movlhps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
    1491:      	movss	xmm2, dword ptr [rcx + rbx + 0x54]
    1497:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
    149b:      	movlhps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0]
    149e:      	movss	xmm4, dword ptr [rcx + rbx + 0x58]
    14a4:      	unpcklps	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0],xmm4[1],xmm10[1]
    14a8:      	movss	xmm1, dword ptr [rcx + rbx + 0x5c]
    14ae:      	movlhps	xmm4, xmm0              # xmm4 = xmm4[0],xmm0[0]
    14b1:      	unpcklps	xmm1, xmm11             # xmm1 = xmm1[0],xmm11[0],xmm1[1],xmm11[1]
    14b5:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
    14b9:      	movaps	xmm8, xmm5
    14bd:      	movaps	xmm6, xmm5
    14c0:      	movss	xmm0, dword ptr [rcx + r12 + 0xd0]
    14ca:      	movss	xmm11, dword ptr [rcx + r15 + 0xd0]
    14d4:      	unpcklps	xmm11, xmm0             # xmm11 = xmm11[0],xmm0[0],xmm11[1],xmm0[1]
    14d8:      	movaps	xmm7, xmm1
    14db:      	movaps	xmm9, xmm1
    14df:      	movaps	xmm10, xmm1
    14e3:      	mulps	xmm1, xmm5
    14e6:      	movss	xmm0, dword ptr [rcx + r14 + 0xd0]
    14f0:      	movss	xmm12, dword ptr [rcx + rbx + 0xd0]
    14fa:      	unpcklps	xmm12, xmm0             # xmm12 = xmm12[0],xmm0[0],xmm12[1],xmm0[1]
    14fe:      	mulps	xmm5, xmm3
    1501:      	movlhps	xmm12, xmm11            # xmm12 = xmm12[0],xmm11[0]
    1505:      	movss	xmm0, dword ptr [rcx + r12 + 0xd4]
    150f:      	movss	xmm13, dword ptr [rcx + r15 + 0xd4]
    1519:      	mulps	xmm8, xmm2
    151d:      	unpcklps	xmm13, xmm0             # xmm13 = xmm13[0],xmm0[0],xmm13[1],xmm0[1]
    1521:      	movss	xmm0, dword ptr [rcx + r14 + 0xd4]
    152b:      	movss	xmm11, dword ptr [rcx + rbx + 0xd4]
    1535:      	mulps	xmm6, xmm4
    1538:      	unpcklps	xmm11, xmm0             # xmm11 = xmm11[0],xmm0[0],xmm11[1],xmm0[1]
    153c:      	movlhps	xmm11, xmm13            # xmm11 = xmm11[0],xmm13[0]
    1540:      	movss	xmm0, dword ptr [rcx + r12 + 0xd8]
    154a:      	mulps	xmm7, xmm12
    154e:      	movss	xmm14, dword ptr [rcx + r15 + 0xd8]
    1558:      	unpcklps	xmm14, xmm0             # xmm14 = xmm14[0],xmm0[0],xmm14[1],xmm0[1]
    155c:      	movss	xmm0, dword ptr [rcx + r14 + 0xd8]
    1566:      	mulps	xmm9, xmm11
    156a:      	movss	xmm13, dword ptr [rcx + rbx + 0xd8]
    1574:      	unpcklps	xmm13, xmm0             # xmm13 = xmm13[0],xmm0[0],xmm13[1],xmm0[1]
    1578:      	movlhps	xmm13, xmm14            # xmm13 = xmm13[0],xmm14[0]
    157c:      	mulps	xmm10, xmm13
    1580:      	movaps	xmm0, xmm2
    1583:      	mulps	xmm0, xmm13
    1587:      	movaps	xmm14, xmm4
    158b:      	addps	xmm7, xmm5
    158e:      	mulps	xmm14, xmm12
    1592:      	movaps	xmm5, xmm2
    1595:      	movaps	xmm15, xmm3
    1599:      	mulps	xmm5, xmm12
    159d:      	mulps	xmm12, xmm3
    15a1:      	mulps	xmm3, xmm13
    15a5:      	addps	xmm9, xmm8
    15a9:      	mulps	xmm13, xmm4
    15ad:      	mulps	xmm4, xmm11
    15b1:      	addps	xmm10, xmm6
    15b5:      	subps	xmm4, xmm0
    15b8:      	subps	xmm3, xmm14
    15bc:      	mulps	xmm15, xmm11
    15c0:      	addps	xmm3, xmm9
    15c4:      	subps	xmm5, xmm15
    15c8:      	addps	xmm5, xmm10
    15cc:      	addps	xmm12, xmmword ptr [rip] # 0x15d4 <mag_hamilton_Quatf8_independent+0x15d4>
		00000000000015d0:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000000000000000000
    15d4:      	addps	xmm4, xmm7
    15d7:      	mulps	xmm11, xmm2
    15db:      	addps	xmm11, xmm12
    15df:      	addps	xmm13, xmm11
    15e3:      	movss	dword ptr [rdx + rdi + 0x50], xmm4
    15e9:      	movss	dword ptr [rdx + rdi + 0x54], xmm3
    15ef:      	movaps	xmm0, xmm3
    15f2:      	shufps	xmm0, xmm4, 0x11        # xmm0 = xmm0[1,0],xmm4[1,0]
    15f6:      	subps	xmm1, xmm13
    15fa:      	shufps	xmm0, xmm4, 0xe2        # xmm0 = xmm0[2,0],xmm4[2,3]
    15fe:      	movaps	xmm2, xmm4
    1601:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
    1604:      	movlps	qword ptr [rdx + rsi + 0x50], xmm0
    1609:      	movlps	qword ptr [rdx + r11 + 0x50], xmm2
    160f:      	shufps	xmm3, xmm4, 0xff        # xmm3 = xmm3[3,3],xmm4[3,3]
    1613:      	shufps	xmm3, xmm4, 0xe2        # xmm3 = xmm3[2,0],xmm4[2,3]
    1617:      	movlps	qword ptr [rdx + r10 + 0x50], xmm3
    161d:      	movss	dword ptr [rdx + rdi + 0x58], xmm5
    1623:      	movss	dword ptr [rdx + rdi + 0x5c], xmm1
    1629:      	movaps	xmm0, xmm1
    162c:      	shufps	xmm0, xmm5, 0x11        # xmm0 = xmm0[1,0],xmm5[1,0]
    1630:      	shufps	xmm0, xmm5, 0xe2        # xmm0 = xmm0[2,0],xmm5[2,3]
    1634:      	movaps	xmm2, xmm5
    1637:      	unpckhps	xmm2, xmm1              # xmm2 = xmm2[2],xmm1[2],xmm2[3],xmm1[3]
    163a:      	movlps	qword ptr [rdx + rsi + 0x58], xmm0
    163f:      	movlps	qword ptr [rdx + r11 + 0x58], xmm2
    1645:      	shufps	xmm1, xmm5, 0xff        # xmm1 = xmm1[3,3],xmm5[3,3]
    1649:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
    164d:      	movlps	qword ptr [rdx + r10 + 0x58], xmm1
    1653:      	movss	xmm0, dword ptr [rcx + r12 + 0xec]
    165d:      	movss	xmm1, dword ptr [rcx + r15 + 0xec]
    1667:      	movss	xmm2, dword ptr [rcx + r14 + 0xec]
    1671:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
    1674:      	movss	xmm5, dword ptr [rcx + rbx + 0xec]
    167d:      	movss	xmm0, dword ptr [rcx + r12 + 0x60]
    1684:      	movss	xmm3, dword ptr [rcx + r12 + 0x64]
    168b:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
    168e:      	movss	xmm2, dword ptr [rcx + r12 + 0x68]
    1695:      	movss	xmm4, dword ptr [rcx + r12 + 0x6c]
    169c:      	movss	xmm6, dword ptr [rcx + r15 + 0x60]
    16a3:      	unpcklps	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
    16a6:      	movss	xmm0, dword ptr [rcx + r15 + 0x64]
    16ad:      	unpcklps	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0],xmm0[1],xmm3[1]
    16b0:      	movss	xmm7, dword ptr [rcx + r15 + 0x68]
    16b7:      	unpcklps	xmm7, xmm2              # xmm7 = xmm7[0],xmm2[0],xmm7[1],xmm2[1]
    16ba:      	movss	xmm8, dword ptr [rcx + r15 + 0x6c]
    16c1:      	movss	xmm2, dword ptr [rcx + r14 + 0x60]
    16c8:      	movss	xmm9, dword ptr [rcx + r14 + 0x64]
    16cf:      	unpcklps	xmm8, xmm4              # xmm8 = xmm8[0],xmm4[0],xmm8[1],xmm4[1]
    16d3:      	movss	xmm10, dword ptr [rcx + r14 + 0x68]
    16da:      	movss	xmm11, dword ptr [rcx + r14 + 0x6c]
    16e1:      	movss	xmm3, dword ptr [rcx + rbx + 0x60]
    16e7:      	movlhps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0]
    16ea:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
    16ed:      	movss	xmm2, dword ptr [rcx + rbx + 0x64]
    16f3:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
    16f7:      	movlhps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
    16fa:      	movlhps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0]
    16fd:      	movss	xmm4, dword ptr [rcx + rbx + 0x68]
    1703:      	unpcklps	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0],xmm4[1],xmm10[1]
    1707:      	movlhps	xmm4, xmm7              # xmm4 = xmm4[0],xmm7[0]
    170a:      	movss	xmm1, dword ptr [rcx + rbx + 0x6c]
    1710:      	unpcklps	xmm1, xmm11             # xmm1 = xmm1[0],xmm11[0],xmm1[1],xmm11[1]
    1714:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
    1718:      	movaps	xmm9, xmm5
    171c:      	movss	xmm0, dword ptr [rcx + r12 + 0xe0]
    1726:      	movss	xmm12, dword ptr [rcx + r15 + 0xe0]
    1730:      	unpcklps	xmm12, xmm0             # xmm12 = xmm12[0],xmm0[0],xmm12[1],xmm0[1]
    1734:      	movaps	xmm8, xmm5
    1738:      	movss	xmm0, dword ptr [rcx + r14 + 0xe0]
    1742:      	movss	xmm6, dword ptr [rcx + rbx + 0xe0]
    174b:      	unpcklps	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
    174e:      	movaps	xmm7, xmm1
    1751:      	movaps	xmm10, xmm1
    1755:      	movaps	xmm11, xmm1
    1759:      	mulps	xmm1, xmm5
    175c:      	movaps	xmm0, xmm5
    175f:      	movlhps	xmm6, xmm12             # xmm6 = xmm6[0],xmm12[0]
    1763:      	movss	xmm5, dword ptr [rcx + r12 + 0xe4]
    176d:      	movss	xmm13, dword ptr [rcx + r15 + 0xe4]
    1777:      	mulps	xmm0, xmm3
    177a:      	unpcklps	xmm13, xmm5             # xmm13 = xmm13[0],xmm5[0],xmm13[1],xmm5[1]
    177e:      	movss	xmm5, dword ptr [rcx + r14 + 0xe4]
    1788:      	movss	xmm12, dword ptr [rcx + rbx + 0xe4]
    1792:      	mulps	xmm9, xmm2
    1796:      	unpcklps	xmm12, xmm5             # xmm12 = xmm12[0],xmm5[0],xmm12[1],xmm5[1]
    179a:      	movlhps	xmm12, xmm13            # xmm12 = xmm12[0],xmm13[0]
    179e:      	movss	xmm5, dword ptr [rcx + r12 + 0xe8]
    17a8:      	mulps	xmm8, xmm4
    17ac:      	movss	xmm14, dword ptr [rcx + r15 + 0xe8]
    17b6:      	unpcklps	xmm14, xmm5             # xmm14 = xmm14[0],xmm5[0],xmm14[1],xmm5[1]
    17ba:      	movss	xmm5, dword ptr [rcx + r14 + 0xe8]
    17c4:      	mulps	xmm7, xmm6
    17c7:      	movss	xmm13, dword ptr [rcx + rbx + 0xe8]
    17d1:      	unpcklps	xmm13, xmm5             # xmm13 = xmm13[0],xmm5[0],xmm13[1],xmm5[1]
    17d5:      	movlhps	xmm13, xmm14            # xmm13 = xmm13[0],xmm14[0]
    17d9:      	mulps	xmm10, xmm12
    17dd:      	mulps	xmm11, xmm13
    17e1:      	movaps	xmm14, xmm2
    17e5:      	movaps	xmm15, xmm4
    17e9:      	mulps	xmm14, xmm13
    17ed:      	mulps	xmm15, xmm6
    17f1:      	movaps	xmm5, xmm2
    17f4:      	mulps	xmm5, xmm6
    17f7:      	addps	xmm7, xmm0
    17fa:      	movaps	xmm0, xmm3
    17fd:      	mulps	xmm6, xmm3
    1800:      	addps	xmm10, xmm9
    1804:      	mulps	xmm3, xmm13
    1808:      	mulps	xmm13, xmm4
    180c:      	addps	xmm11, xmm8
    1810:      	mulps	xmm4, xmm12
    1814:      	subps	xmm4, xmm14
    1818:      	subps	xmm3, xmm15
    181c:      	addps	xmm3, xmm10
    1820:      	mulps	xmm0, xmm12
    1824:      	subps	xmm5, xmm0
    1827:      	xorps	xmm15, xmm15
    182b:      	addps	xmm6, xmm15
    182f:      	addps	xmm4, xmm7
    1832:      	mulps	xmm12, xmm2
    1836:      	addps	xmm12, xmm6
    183a:      	addps	xmm13, xmm12
    183e:      	addps	xmm5, xmm11
    1842:      	movss	dword ptr [rdx + rdi + 0x60], xmm4
    1848:      	movss	dword ptr [rdx + rdi + 0x64], xmm3
    184e:      	movaps	xmm0, xmm3
    1851:      	subps	xmm1, xmm13
    1855:      	shufps	xmm0, xmm4, 0x11        # xmm0 = xmm0[1,0],xmm4[1,0]
    1859:      	shufps	xmm0, xmm4, 0xe2        # xmm0 = xmm0[2,0],xmm4[2,3]
    185d:      	movaps	xmm2, xmm4
    1860:      	movlps	qword ptr [rdx + rsi + 0x60], xmm0
    1865:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
    1868:      	movlps	qword ptr [rdx + r11 + 0x60], xmm2
    186e:      	shufps	xmm3, xmm4, 0xff        # xmm3 = xmm3[3,3],xmm4[3,3]
    1872:      	shufps	xmm3, xmm4, 0xe2        # xmm3 = xmm3[2,0],xmm4[2,3]
    1876:      	movlps	qword ptr [rdx + r10 + 0x60], xmm3
    187c:      	movss	dword ptr [rdx + rdi + 0x68], xmm5
    1882:      	movss	dword ptr [rdx + rdi + 0x6c], xmm1
    1888:      	movaps	xmm0, xmm1
    188b:      	shufps	xmm0, xmm5, 0x11        # xmm0 = xmm0[1,0],xmm5[1,0]
    188f:      	shufps	xmm0, xmm5, 0xe2        # xmm0 = xmm0[2,0],xmm5[2,3]
    1893:      	movaps	xmm2, xmm5
    1896:      	movlps	qword ptr [rdx + rsi + 0x68], xmm0
    189b:      	unpckhps	xmm2, xmm1              # xmm2 = xmm2[2],xmm1[2],xmm2[3],xmm1[3]
    189e:      	shufps	xmm1, xmm5, 0xff        # xmm1 = xmm1[3,3],xmm5[3,3]
    18a2:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
    18a6:      	movlps	qword ptr [rdx + r11 + 0x68], xmm2
    18ac:      	movlps	qword ptr [rdx + r10 + 0x68], xmm1
    18b2:      	movss	xmm0, dword ptr [rcx + r12 + 0xfc]
    18bc:      	movss	xmm1, dword ptr [rcx + r15 + 0xfc]
    18c6:      	movss	xmm2, dword ptr [rcx + r14 + 0xfc]
    18d0:      	movss	xmm5, dword ptr [rcx + rbx + 0xfc]
    18d9:      	movss	xmm3, dword ptr [rcx + r12 + 0x70]
    18e0:      	movss	xmm4, dword ptr [rcx + r12 + 0x74]
    18e7:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
    18ea:      	movss	xmm0, dword ptr [rcx + r12 + 0x78]
    18f1:      	movss	xmm6, dword ptr [rcx + r12 + 0x7c]
    18f8:      	movss	xmm7, dword ptr [rcx + r15 + 0x70]
    18ff:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
    1902:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
    1905:      	movss	xmm8, dword ptr [rcx + r15 + 0x74]
    190c:      	movss	xmm9, dword ptr [rcx + r15 + 0x78]
    1913:      	unpcklps	xmm8, xmm4              # xmm8 = xmm8[0],xmm4[0],xmm8[1],xmm4[1]
    1917:      	unpcklps	xmm9, xmm0              # xmm9 = xmm9[0],xmm0[0],xmm9[1],xmm0[1]
    191b:      	movss	xmm0, dword ptr [rcx + r15 + 0x7c]
    1922:      	movss	xmm2, dword ptr [rcx + r14 + 0x70]
    1929:      	unpcklps	xmm0, xmm6              # xmm0 = xmm0[0],xmm6[0],xmm0[1],xmm6[1]
    192c:      	movss	xmm4, dword ptr [rcx + r14 + 0x74]
    1933:      	movss	xmm6, dword ptr [rcx + r14 + 0x78]
    193a:      	movss	xmm10, dword ptr [rcx + r14 + 0x7c]
    1941:      	movlhps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0]
    1944:      	movss	xmm3, dword ptr [rcx + rbx + 0x70]
    194a:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
    194d:      	movss	xmm2, dword ptr [rcx + rbx + 0x74]
    1953:      	movlhps	xmm3, xmm7              # xmm3 = xmm3[0],xmm7[0]
    1956:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
    1959:      	movss	xmm4, dword ptr [rcx + rbx + 0x78]
    195f:      	unpcklps	xmm4, xmm6              # xmm4 = xmm4[0],xmm6[0],xmm4[1],xmm6[1]
    1962:      	movlhps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0]
    1966:      	movlhps	xmm4, xmm9              # xmm4 = xmm4[0],xmm9[0]
    196a:      	movss	xmm1, dword ptr [rcx + rbx + 0x7c]
    1970:      	unpcklps	xmm1, xmm10             # xmm1 = xmm1[0],xmm10[0],xmm1[1],xmm10[1]
    1974:      	movlhps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0]
    1977:      	movaps	xmm8, xmm5
    197b:      	movss	xmm0, dword ptr [rcx + r12 + 0xf0]
    1985:      	movss	xmm12, dword ptr [rcx + r15 + 0xf0]
    198f:      	movaps	xmm9, xmm5
    1993:      	unpcklps	xmm12, xmm0             # xmm12 = xmm12[0],xmm0[0],xmm12[1],xmm0[1]
    1997:      	movss	xmm13, dword ptr [rcx + r14 + 0xf0]
    19a1:      	movss	xmm6, dword ptr [rcx + rbx + 0xf0]
    19aa:      	movaps	xmm7, xmm1
    19ad:      	movaps	xmm10, xmm1
    19b1:      	movaps	xmm11, xmm1
    19b5:      	mulps	xmm1, xmm5
    19b8:      	unpcklps	xmm6, xmm13             # xmm6 = xmm6[0],xmm13[0],xmm6[1],xmm13[1]
    19bc:      	movlhps	xmm6, xmm12             # xmm6 = xmm6[0],xmm12[0]
    19c0:      	movss	xmm0, dword ptr [rcx + r12 + 0xf4]
    19ca:      	mulps	xmm5, xmm3
    19cd:      	movss	xmm13, dword ptr [rcx + r15 + 0xf4]
    19d7:      	unpcklps	xmm13, xmm0             # xmm13 = xmm13[0],xmm0[0],xmm13[1],xmm0[1]
    19db:      	movss	xmm0, dword ptr [rcx + r14 + 0xf4]
    19e5:      	mulps	xmm8, xmm2
    19e9:      	movss	xmm12, dword ptr [rcx + rbx + 0xf4]
    19f3:      	unpcklps	xmm12, xmm0             # xmm12 = xmm12[0],xmm0[0],xmm12[1],xmm0[1]
    19f7:      	movlhps	xmm12, xmm13            # xmm12 = xmm12[0],xmm13[0]
    19fb:      	mulps	xmm9, xmm4
    19ff:      	movss	xmm0, dword ptr [rcx + r12 + 0xf8]
    1a09:      	movss	xmm14, dword ptr [rcx + r15 + 0xf8]
    1a13:      	unpcklps	xmm14, xmm0             # xmm14 = xmm14[0],xmm0[0],xmm14[1],xmm0[1]
    1a17:      	mulps	xmm7, xmm6
    1a1a:      	movss	xmm0, dword ptr [rcx + r14 + 0xf8]
    1a24:      	movss	xmm13, dword ptr [rcx + rbx + 0xf8]
    1a2e:      	unpcklps	xmm13, xmm0             # xmm13 = xmm13[0],xmm0[0],xmm13[1],xmm0[1]
    1a32:      	mulps	xmm10, xmm12
    1a36:      	movlhps	xmm13, xmm14            # xmm13 = xmm13[0],xmm14[0]
    1a3a:      	mulps	xmm11, xmm13
    1a3e:      	movaps	xmm0, xmm2
    1a41:      	addps	xmm7, xmm5
    1a44:      	mulps	xmm0, xmm13
    1a48:      	movaps	xmm14, xmm4
    1a4c:      	mulps	xmm14, xmm6
    1a50:      	addps	xmm10, xmm8
    1a54:      	movaps	xmm5, xmm2
    1a57:      	mulps	xmm5, xmm6
    1a5a:      	movaps	xmm8, xmm3
    1a5e:      	addps	xmm11, xmm9
    1a62:      	mulps	xmm6, xmm3
    1a65:      	mulps	xmm3, xmm13
    1a69:      	subps	xmm3, xmm14
    1a6d:      	mulps	xmm13, xmm4
    1a71:      	mulps	xmm4, xmm12
    1a75:      	subps	xmm4, xmm0
    1a78:      	mulps	xmm8, xmm12
    1a7c:      	subps	xmm5, xmm8
    1a80:      	addps	xmm5, xmm11
    1a84:      	addps	xmm3, xmm10
    1a88:      	addps	xmm6, xmm15
    1a8c:      	mulps	xmm12, xmm2
    1a90:      	addps	xmm12, xmm6
    1a94:      	addps	xmm4, xmm7
    1a97:      	addps	xmm13, xmm12
    1a9b:      	movss	dword ptr [rdx + rdi + 0x70], xmm4
    1aa1:      	movss	dword ptr [rdx + rdi + 0x74], xmm3
    1aa7:      	subps	xmm1, xmm13
    1aab:      	movaps	xmm0, xmm3
    1aae:      	shufps	xmm0, xmm4, 0x11        # xmm0 = xmm0[1,0],xmm4[1,0]
    1ab2:      	shufps	xmm0, xmm4, 0xe2        # xmm0 = xmm0[2,0],xmm4[2,3]
    1ab6:      	movlps	qword ptr [rdx + rsi + 0x70], xmm0
    1abb:      	movaps	xmm0, xmm4
    1abe:      	unpckhps	xmm0, xmm3              # xmm0 = xmm0[2],xmm3[2],xmm0[3],xmm3[3]
    1ac1:      	shufps	xmm3, xmm4, 0xff        # xmm3 = xmm3[3,3],xmm4[3,3]
    1ac5:      	movlps	qword ptr [rdx + r11 + 0x70], xmm0
    1acb:      	shufps	xmm3, xmm4, 0xe2        # xmm3 = xmm3[2,0],xmm4[2,3]
    1acf:      	movlps	qword ptr [rdx + r10 + 0x70], xmm3
    1ad5:      	movss	dword ptr [rdx + rdi + 0x78], xmm5
    1adb:      	movss	dword ptr [rdx + rdi + 0x7c], xmm1
    1ae1:      	movaps	xmm0, xmm1
    1ae4:      	shufps	xmm0, xmm5, 0x11        # xmm0 = xmm0[1,0],xmm5[1,0]
    1ae8:      	shufps	xmm0, xmm5, 0xe2        # xmm0 = xmm0[2,0],xmm5[2,3]
    1aec:      	movlps	qword ptr [rdx + rsi + 0x78], xmm0
    1af1:      	movaps	xmm0, xmm5
    1af4:      	unpckhps	xmm0, xmm1              # xmm0 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
    1af7:      	shufps	xmm1, xmm5, 0xff        # xmm1 = xmm1[3,3],xmm5[3,3]
    1afb:      	movlps	qword ptr [rdx + r11 + 0x78], xmm0
    1b01:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
    1b05:      	movlps	qword ptr [rdx + r10 + 0x78], xmm1
    1b0b:      	add	r9, 0x4
    1b0f:      	cmp	r9, rax
    1b12:      	jne	0x7e0 <mag_hamilton_Quatf8_independent+0x7e0>
    1b18:      	cmp	r8, rax
    1b1b:      	je	0x777 <mag_hamilton_Quatf8_independent+0x777>
    1b21:      	jmp	0x8a <mag_hamilton_Quatf8_independent+0x8a>

0000000000000000 <dex_general_rotate_Quatf_independent>:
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
      40:      	je	0x245 <dex_general_rotate_Quatf_independent+0x245>
      46:      	mov	eax, 0x8
      4b:      	xorps	xmm0, xmm0
      4e:      	movaps	xmm1, xmmword ptr [rip] # 0x55 <dex_general_rotate_Quatf_independent+0x55>
		0000000000000051:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      55:      	nop	word ptr cs:[rax + rax]
      60:      	movss	xmm6, dword ptr [rcx + 2*rax - 0x8]
      66:      	movss	xmm11, dword ptr [rcx + 2*rax - 0x10]
      6d:      	movss	xmm10, dword ptr [rcx + 2*rax - 0xc]
      74:      	movss	xmm7, dword ptr [rcx + 2*rax + 0xc]
      7a:      	movaps	xmm2, xmm11
      7e:      	mulss	xmm2, xmm7
      82:      	movss	xmm8, dword ptr [rcx + 2*rax]
      88:      	movaps	xmm5, xmm8
      8c:      	mulss	xmm5, xmm0
      90:      	addss	xmm5, xmm2
      94:      	movaps	xmm13, xmm10
      98:      	mulss	xmm13, xmm7
      9d:      	movaps	xmm2, xmm6
      a0:      	mulss	xmm2, xmm8
      a5:      	subss	xmm13, xmm2
      aa:      	movaps	xmm2, xmm6
      ad:      	mulss	xmm2, xmm7
      b1:      	movaps	xmm12, xmm10
      b5:      	mulss	xmm12, xmm8
      ba:      	addss	xmm12, xmm2
      bf:      	movaps	xmm3, xmm7
      c2:      	mulss	xmm3, xmm0
      c6:      	movaps	xmm2, xmm11
      ca:      	mulss	xmm2, xmm8
      cf:      	subss	xmm3, xmm2
      d3:      	movsd	xmm9, qword ptr [rcx + 2*rax + 0x4]
      da:      	movaps	xmm4, xmm6
      dd:      	mulss	xmm4, xmm9
      e2:      	addss	xmm4, xmm5
      e6:      	movaps	xmm2, xmm9
      ea:      	shufps	xmm2, xmm9, 0x55        # xmm2 = xmm2[1,1],xmm9[1,1]
      ef:      	movaps	xmm5, xmm10
      f3:      	mulss	xmm5, xmm2
      f7:      	subss	xmm4, xmm5
      fb:      	movaps	xmm14, xmm9
      ff:      	mulss	xmm14, xmm0
     104:      	addss	xmm14, xmm13
     109:      	movaps	xmm5, xmm11
     10d:      	mulss	xmm5, xmm2
     111:      	addss	xmm5, xmm14
     116:      	mulss	xmm11, xmm9
     11b:      	subss	xmm12, xmm11
     120:      	mulss	xmm6, xmm2
     124:      	mulss	xmm2, xmm0
     128:      	addss	xmm2, xmm12
     12d:      	mulss	xmm10, xmm9
     132:      	subss	xmm3, xmm10
     137:      	subss	xmm3, xmm6
     13b:      	movaps	xmm6, xmm8
     13f:      	xorps	xmm6, xmm1
     142:      	unpcklps	xmm8, xmm9              # xmm8 = xmm8[0],xmm9[0],xmm8[1],xmm9[1]
     146:      	movaps	xmm10, xmm7
     14a:      	shufps	xmm10, xmm9, 0xd4       # xmm10 = xmm10[0,1],xmm9[1,3]
     14f:      	shufps	xmm8, xmm10, 0x24       # xmm8 = xmm8[0,1],xmm10[2,0]
     154:      	mulps	xmm8, xmmword ptr [rcx + 2*rax]
     159:      	movaps	xmm10, xmm8
     15d:      	shufps	xmm10, xmm8, 0xff       # xmm10 = xmm10[3,3],xmm8[3,3]
     162:      	movaps	xmm11, xmm8
     166:      	shufps	xmm11, xmm8, 0x55       # xmm11 = xmm11[1,1],xmm8[1,1]
     16b:      	addss	xmm11, xmm8
     170:      	movhlps	xmm8, xmm8              # xmm8 = xmm8[1,1]
     174:      	addss	xmm8, xmm11
     179:      	shufps	xmm8, xmm8, 0x0         # xmm8 = xmm8[0,0,0,0]
     17e:      	addps	xmm8, xmm10
     182:      	xorps	xmm9, xmm1
     186:      	unpcklps	xmm6, xmm9              # xmm6 = xmm6[0],xmm9[0],xmm6[1],xmm9[1]
     18a:      	shufps	xmm7, xmm9, 0xd4        # xmm7 = xmm7[0,1],xmm9[1,3]
     18f:      	shufps	xmm6, xmm7, 0x24        # xmm6 = xmm6[0,1],xmm7[2,0]
     193:      	divps	xmm6, xmm8
     197:      	movaps	xmm7, xmm6
     19a:      	shufps	xmm7, xmm6, 0x55        # xmm7 = xmm7[1,1],xmm6[1,1]
     19e:      	movaps	xmm9, xmm6
     1a2:      	unpckhpd	xmm9, xmm6              # xmm9 = xmm9[1],xmm6[1]
     1a7:      	movaps	xmm8, xmm6
     1ab:      	shufps	xmm8, xmm6, 0xff        # xmm8 = xmm8[3,3],xmm6[3,3]
     1b0:      	movaps	xmm10, xmm5
     1b4:      	mulss	xmm10, xmm9
     1b9:      	movaps	xmm11, xmm3
     1bd:      	movaps	xmm12, xmm4
     1c1:      	mulss	xmm12, xmm9
     1c6:      	mulss	xmm9, xmm3
     1cb:      	mulss	xmm3, xmm6
     1cf:      	movaps	xmm13, xmm2
     1d3:      	mulss	xmm13, xmm7
     1d8:      	mulss	xmm11, xmm7
     1dd:      	mulss	xmm7, xmm4
     1e1:      	mulss	xmm4, xmm8
     1e6:      	addss	xmm4, xmm3
     1ea:      	addss	xmm10, xmm4
     1ef:      	subss	xmm10, xmm13
     1f4:      	subss	xmm11, xmm12
     1f9:      	movaps	xmm3, xmm2
     1fc:      	mulss	xmm3, xmm6
     200:      	mulss	xmm6, xmm5
     204:      	mulss	xmm5, xmm8
     209:      	addss	xmm5, xmm11
     20e:      	addss	xmm3, xmm5
     212:      	addss	xmm7, xmm9
     217:      	subss	xmm7, xmm6
     21b:      	mulss	xmm8, xmm2
     220:      	addss	xmm8, xmm7
     225:      	movss	dword ptr [rdx + rax - 0x8], xmm10
     22c:      	movss	dword ptr [rdx + rax - 0x4], xmm3
     232:      	movss	dword ptr [rdx + rax], xmm8
     238:      	add	rax, 0x10
     23c:      	dec	r8
     23f:      	jne	0x60 <dex_general_rotate_Quatf_independent+0x60>
     245:      	movaps	xmm6, xmmword ptr [rsp]
     249:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     24e:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     254:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     25a:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     260:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     266:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     26c:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     272:      	movaps	xmm14, xmmword ptr [rsp + 0x80]
     27b:      	add	rsp, 0x98
     282:      	ret

0000000000000000 <mag_general_rotate_Quatf_independent>:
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
      49:      	je	0x254 <mag_general_rotate_Quatf_independent+0x254>
      4f:      	cmp	r8, 0x4
      53:      	jb	0x79 <mag_general_rotate_Quatf_independent+0x79>
      55:      	mov	rax, r8
      58:      	shl	rax, 0x5
      5c:      	add	rax, rcx
      5f:      	cmp	rdx, rax
      62:      	jae	0x29b <mag_general_rotate_Quatf_independent+0x29b>
      68:      	lea	rax, [r8 + 2*r8]
      6c:      	lea	rax, [rdx + 4*rax]
      70:      	cmp	rcx, rax
      73:      	jae	0x29b <mag_general_rotate_Quatf_independent+0x29b>
      79:      	xor	eax, eax
      7b:      	mov	r9, rax
      7e:      	shl	r9, 0x5
      82:      	add	rcx, r9
      85:      	add	rcx, 0x18
      89:      	lea	r9, [rax + 2*rax]
      8d:      	lea	rdx, [rdx + 4*r9]
      91:      	add	rdx, 0x8
      95:      	sub	r8, rax
      98:      	xorps	xmm0, xmm0
      9b:      	movaps	xmm1, xmmword ptr [rip] # 0xa2 <mag_general_rotate_Quatf_independent+0xa2>
		000000000000009e:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      a2:      	xorps	xmm2, xmm2
      a5:      	nop	word ptr cs:[rax + rax]
      b0:      	movss	xmm7, dword ptr [rcx - 0x10]
      b5:      	movsd	xmm10, qword ptr [rcx]
      ba:      	movaps	xmm3, xmm10
      be:      	shufps	xmm3, xmm10, 0x55       # xmm3 = xmm3[1,1],xmm10[1,1]
      c3:      	movaps	xmm5, xmm7
      c6:      	movaps	xmm11, xmm10
      ca:      	movaps	xmm4, xmm10
      ce:      	mulss	xmm11, xmm0
      d3:      	movaps	xmm8, xmm10
      d7:      	movsd	xmm9, qword ptr [rcx - 0x18]
      dd:      	movaps	xmm14, xmm9
      e1:      	mulss	xmm5, xmm3
      e5:      	mulps	xmm14, xmm3
      e9:      	movsd	xmm12, qword ptr [rcx - 0x8]
      ef:      	movaps	xmm13, xmm12
      f3:      	addss	xmm11, xmm5
      f8:      	mulps	xmm13, xmm2
      fc:      	movaps	xmm6, xmm9
     100:      	shufps	xmm6, xmm9, 0xe1        # xmm6 = xmm6[1,0],xmm9[2,3]
     105:      	addps	xmm13, xmm14
     109:      	movaps	xmm14, xmm6
     10d:      	movaps	xmm5, xmm10
     111:      	shufps	xmm5, xmm12, 0x10       # xmm5 = xmm5[0,0],xmm12[1,0]
     116:      	movss	xmm14, xmm7             # xmm14 = xmm7[0],xmm14[1,2,3]
     11b:      	shufps	xmm5, xmm12, 0xe2       # xmm5 = xmm5[2,0],xmm12[2,3]
     120:      	mulps	xmm5, xmm14
     124:      	movsd	xmm14, qword ptr [rcx - 0x14]
     12a:      	mulss	xmm7, xmm10
     12f:      	unpcklps	xmm10, xmm12            # xmm10 = xmm10[0],xmm12[0],xmm10[1],xmm12[1]
     133:      	mulps	xmm10, xmm14
     137:      	mulps	xmm6, xmm12
     13b:      	subps	xmm5, xmm10
     13f:      	movaps	xmm10, xmm6
     143:      	shufps	xmm10, xmm6, 0x55       # xmm10 = xmm10[1,1],xmm6[1,1]
     148:      	subss	xmm6, xmm10
     14d:      	addps	xmm5, xmm13
     151:      	mulps	xmm9, xmm12
     155:      	movaps	xmm10, xmm9
     159:      	shufps	xmm9, xmm9, 0x55        # xmm9 = xmm9[1,1,1,1]
     15e:      	addss	xmm10, xmm0
     163:      	addss	xmm9, xmm10
     168:      	movaps	xmm10, xmm12
     16c:      	mulps	xmm12, xmm12
     170:      	addss	xmm6, xmm11
     175:      	movaps	xmm11, xmm12
     179:      	shufps	xmm11, xmm12, 0x55      # xmm11 = xmm11[1,1],xmm12[1,1]
     17e:      	addps	xmm11, xmm12
     182:      	mulps	xmm8, xmm8
     186:      	addps	xmm11, xmm8
     18a:      	shufps	xmm8, xmm8, 0x55        # xmm8 = xmm8[1,1,1,1]
     18f:      	addps	xmm8, xmm11
     193:      	addss	xmm9, xmm7
     198:      	movaps	xmm11, xmm3
     19c:      	xorps	xmm4, xmm1
     19f:      	xorps	xmm10, xmm1
     1a3:      	mulss	xmm11, xmm0
     1a8:      	divss	xmm4, xmm8
     1ad:      	divss	xmm3, xmm8
     1b2:      	subss	xmm11, xmm9
     1b7:      	shufps	xmm8, xmm8, 0x0         # xmm8 = xmm8[0,0,0,0]
     1bc:      	divps	xmm10, xmm8
     1c0:      	movaps	xmm8, xmm11
     1c4:      	unpcklps	xmm8, xmm11             # xmm8 = xmm8[0],xmm11[0],xmm8[1],xmm11[1]
     1c8:      	mulss	xmm11, xmm4
     1cd:      	movaps	xmm7, xmm6
     1d0:      	mulss	xmm7, xmm3
     1d4:      	mulps	xmm8, xmm10
     1d8:      	unpcklps	xmm3, xmm3              # xmm3 = xmm3[0,0,1,1]
     1db:      	mulps	xmm3, xmm5
     1de:      	addss	xmm7, xmm11
     1e3:      	addps	xmm3, xmm8
     1e7:      	movaps	xmm8, xmm6
     1eb:      	shufps	xmm8, xmm5, 0xd4        # xmm8 = xmm8[0,1],xmm5[1,3]
     1f0:      	shufps	xmm8, xmm5, 0x52        # xmm8 = xmm8[2,0],xmm5[1,1]
     1f5:      	movaps	xmm9, xmm4
     1f9:      	unpcklps	xmm9, xmm10             # xmm9 = xmm9[0],xmm10[0],xmm9[1],xmm10[1]
     1fd:      	mulps	xmm9, xmm8
     201:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     204:      	shufps	xmm4, xmm10, 0xd4       # xmm4 = xmm4[0,1],xmm10[1,3]
     209:      	shufps	xmm4, xmm10, 0xe2       # xmm4 = xmm4[2,0],xmm10[2,3]
     20e:      	mulps	xmm4, xmm6
     211:      	subps	xmm9, xmm4
     215:      	addps	xmm9, xmm3
     219:      	movaps	xmm3, xmm5
     21c:      	shufps	xmm3, xmm5, 0x55        # xmm3 = xmm3[1,1],xmm5[1,1]
     220:      	mulss	xmm3, xmm10
     225:      	shufps	xmm10, xmm10, 0x55      # xmm10 = xmm10[1,1,1,1]
     22a:      	mulss	xmm10, xmm5
     22f:      	subss	xmm10, xmm3
     234:      	addss	xmm10, xmm7
     239:      	movlps	qword ptr [rdx - 0x8], xmm9
     23e:      	movss	dword ptr [rdx], xmm10
     243:      	add	rcx, 0x20
     247:      	add	rdx, 0xc
     24b:      	dec	r8
     24e:      	jne	0xb0 <mag_general_rotate_Quatf_independent+0xb0>
     254:      	movaps	xmm6, xmmword ptr [rsp]
     258:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     25d:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     263:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     269:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     26f:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     275:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     27b:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     281:      	movaps	xmm14, xmmword ptr [rsp + 0x80]
     28a:      	movaps	xmm15, xmmword ptr [rsp + 0x90]
     293:      	add	rsp, 0xa8
     29a:      	ret
     29b:      	mov	rax, r8
     29e:      	and	rax, -0x4
     2a2:      	lea	r9, [rcx + 0x7c]
     2a6:      	mov	r10, rax
     2a9:      	mov	r11, rdx
     2ac:      	nop	dword ptr [rax]
     2b0:      	movss	xmm1, dword ptr [r9 - 0x1c]
     2b6:      	movss	xmm2, dword ptr [r9 - 0x3c]
     2bc:      	movss	xmm5, dword ptr [r9 - 0x5c]
     2c2:      	movss	xmm6, dword ptr [r9 - 0x7c]
     2c8:      	movss	xmm4, dword ptr [r9 - 0x78]
     2ce:      	movss	xmm0, dword ptr [r9 - 0x74]
     2d4:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     2d7:      	movss	xmm7, dword ptr [r9 - 0x6c]
     2dd:      	movss	xmm1, dword ptr [r9 - 0x18]
     2e3:      	movss	xmm8, dword ptr [r9 - 0x38]
     2e9:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     2ec:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     2f0:      	movss	xmm1, dword ptr [r9 - 0x58]
     2f6:      	movss	xmm5, dword ptr [r9 - 0x14]
     2fc:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
     2ff:      	movss	xmm1, dword ptr [r9 - 0x34]
     305:      	unpcklps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0],xmm1[1],xmm5[1]
     308:      	movss	xmm5, dword ptr [r9 - 0x54]
     30e:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     311:      	unpcklps	xmm0, xmm5              # xmm0 = xmm0[0],xmm5[0],xmm0[1],xmm5[1]
     314:      	movss	xmm2, dword ptr [r9]
     319:      	movss	xmm5, dword ptr [r9 - 0x20]
     31f:      	movlhps	xmm4, xmm8              # xmm4 = xmm4[0],xmm8[0]
     323:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     326:      	movss	xmm8, dword ptr [r9 - 0x40]
     32c:      	movss	xmm2, dword ptr [r9 - 0x60]
     332:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     335:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     339:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     33c:      	movaps	xmm10, xmm6
     340:      	movaps	xmm5, xmm4
     343:      	movss	xmm1, dword ptr [r9 - 0xc]
     349:      	movss	xmm8, dword ptr [r9 - 0x2c]
     34f:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     353:      	movaps	xmm9, xmm0
     357:      	movss	xmm1, dword ptr [r9 - 0x4c]
     35d:      	unpcklps	xmm7, xmm1              # xmm7 = xmm7[0],xmm1[0],xmm7[1],xmm1[1]
     360:      	movlhps	xmm7, xmm8              # xmm7 = xmm7[0],xmm8[0]
     364:      	movaps	xmm12, xmm7
     368:      	movss	xmm1, dword ptr [r9 - 0x8]
     36e:      	movss	xmm8, dword ptr [r9 - 0x28]
     374:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     378:      	mulps	xmm10, xmm2
     37c:      	movss	xmm1, dword ptr [r9 - 0x48]
     382:      	movss	xmm11, dword ptr [r9 - 0x68]
     388:      	unpcklps	xmm11, xmm1             # xmm11 = xmm11[0],xmm1[0],xmm11[1],xmm1[1]
     38c:      	mulps	xmm5, xmm2
     38f:      	movlhps	xmm11, xmm8             # xmm11 = xmm11[0],xmm8[0]
     393:      	movaps	xmm14, xmm11
     397:      	movss	xmm1, dword ptr [r9 - 0x4]
     39d:      	mulps	xmm9, xmm2
     3a1:      	movss	xmm8, dword ptr [r9 - 0x24]
     3a7:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     3ab:      	movss	xmm1, dword ptr [r9 - 0x44]
     3b1:      	xorps	xmm3, xmm3
     3b4:      	mulps	xmm12, xmm3
     3b8:      	movss	xmm13, dword ptr [r9 - 0x64]
     3be:      	unpcklps	xmm13, xmm1             # xmm13 = xmm13[0],xmm1[0],xmm13[1],xmm1[1]
     3c2:      	movlhps	xmm13, xmm8             # xmm13 = xmm13[0],xmm8[0]
     3c6:      	mulps	xmm14, xmm3
     3ca:      	movaps	xmm1, xmm13
     3ce:      	mulps	xmm1, xmm3
     3d1:      	movaps	xmm8, xmm0
     3d5:      	addps	xmm12, xmm10
     3d9:      	mulps	xmm8, xmm11
     3dd:      	movaps	xmm15, xmm4
     3e1:      	mulps	xmm15, xmm13
     3e5:      	addps	xmm14, xmm5
     3e9:      	movaps	xmm5, xmm6
     3ec:      	mulps	xmm5, xmm13
     3f0:      	movaps	xmm3, xmm0
     3f3:      	addps	xmm1, xmm9
     3f7:      	mulps	xmm3, xmm7
     3fa:      	movaps	xmm10, xmm4
     3fe:      	mulps	xmm10, xmm7
     402:      	subps	xmm8, xmm15
     406:      	movaps	xmm15, xmm6
     40a:      	mulps	xmm15, xmm11
     40e:      	mulps	xmm6, xmm7
     411:      	subps	xmm5, xmm3
     414:      	xorps	xmm3, xmm3
     417:      	addps	xmm6, xmm3
     41a:      	mulps	xmm4, xmm11
     41e:      	movaps	xmm9, xmm7
     422:      	subps	xmm10, xmm15
     426:      	movaps	xmm15, xmm11
     42a:      	mulps	xmm7, xmm7
     42d:      	mulps	xmm11, xmm11
     431:      	addps	xmm4, xmm6
     434:      	addps	xmm11, xmm7
     438:      	movaps	xmm7, xmm2
     43b:      	mulps	xmm7, xmm3
     43e:      	addps	xmm8, xmm12
     442:      	mulps	xmm0, xmm13
     446:      	movaps	xmm3, xmmword ptr [rip] # 0x44d <mag_general_rotate_Quatf_independent+0x44d>
		0000000000000449:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
     44d:      	xorps	xmm9, xmm3
     451:      	xorps	xmm15, xmm3
     455:      	addps	xmm5, xmm14
     459:      	movaps	xmm6, xmm13
     45d:      	xorps	xmm6, xmm3
     460:      	mulps	xmm13, xmm13
     464:      	addps	xmm10, xmm1
     468:      	addps	xmm13, xmm11
     46c:      	movaps	xmm1, xmm2
     46f:      	mulps	xmm1, xmm2
     472:      	addps	xmm0, xmm4
     475:      	addps	xmm1, xmm13
     479:      	divps	xmm9, xmm1
     47d:      	divps	xmm15, xmm1
     481:      	subps	xmm7, xmm0
     484:      	divps	xmm6, xmm1
     487:      	divps	xmm2, xmm1
     48a:      	movaps	xmm3, xmm7
     48d:      	mulps	xmm3, xmm6
     490:      	movaps	xmm1, xmm8
     494:      	mulps	xmm1, xmm15
     498:      	movaps	xmm0, xmm5
     49b:      	mulps	xmm0, xmm9
     49f:      	movaps	xmm4, xmm7
     4a2:      	mulps	xmm4, xmm15
     4a6:      	mulps	xmm7, xmm9
     4aa:      	mulps	xmm9, xmm10
     4ae:      	mulps	xmm15, xmm10
     4b2:      	mulps	xmm10, xmm2
     4b6:      	subps	xmm1, xmm0
     4b9:      	movaps	xmm0, xmm5
     4bc:      	mulps	xmm0, xmm2
     4bf:      	addps	xmm0, xmm4
     4c2:      	addps	xmm10, xmm3
     4c6:      	mulps	xmm2, xmm8
     4ca:      	addps	xmm2, xmm7
     4cd:      	mulps	xmm5, xmm6
     4d0:      	addps	xmm1, xmm10
     4d4:      	subps	xmm5, xmm15
     4d8:      	mulps	xmm6, xmm8
     4dc:      	subps	xmm9, xmm6
     4e0:      	addps	xmm5, xmm2
     4e3:      	addps	xmm9, xmm0
     4e7:      	movaps	xmm0, xmm1
     4ea:      	movaps	xmm2, xmm9
     4ee:      	shufps	xmm0, xmm5, 0xd4        # xmm0 = xmm0[0,1],xmm5[1,3]
     4f2:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     4f5:      	movaps	xmm3, xmm5
     4f8:      	unpckhpd	xmm3, xmm9              # xmm3 = xmm3[1],xmm9[1]
     4fd:      	shufps	xmm2, xmm0, 0x82        # xmm2 = xmm2[2,0],xmm0[0,2]
     501:      	shufps	xmm5, xmm9, 0xff        # xmm5 = xmm5[3,3],xmm9[3,3]
     506:      	shufps	xmm5, xmm1, 0xe9        # xmm5 = xmm5[1,2],xmm1[2,3]
     50a:      	shufps	xmm1, xmm9, 0x55        # xmm1 = xmm1[1,1],xmm9[1,1]
     50f:      	shufps	xmm1, xmm3, 0x82        # xmm1 = xmm1[2,0],xmm3[0,2]
     513:      	shufps	xmm5, xmm5, 0xd2        # xmm5 = xmm5[2,0,1,3]
     517:      	movups	xmmword ptr [r11], xmm2
     51b:      	movups	xmmword ptr [r11 + 0x10], xmm1
     520:      	movups	xmmword ptr [r11 + 0x20], xmm5
     525:      	sub	r9, -0x80
     529:      	add	r11, 0x30
     52d:      	add	r10, -0x4
     531:      	jne	0x2b0 <mag_general_rotate_Quatf_independent+0x2b0>
     537:      	cmp	r8, rax
     53a:      	je	0x254 <mag_general_rotate_Quatf_independent+0x254>
     540:      	jmp	0x7b <mag_general_rotate_Quatf_independent+0x7b>

0000000000000000 <dex_rotateSSE2_Quatf8_independent>:
       0:      	sub	rsp, 0x138
       7:      	movaps	xmmword ptr [rsp + 0x120], xmm15
      10:      	movaps	xmmword ptr [rsp + 0x110], xmm14
      19:      	movaps	xmmword ptr [rsp + 0x100], xmm13
      22:      	movaps	xmmword ptr [rsp + 0xf0], xmm12
      2b:      	movaps	xmmword ptr [rsp + 0xe0], xmm11
      34:      	movaps	xmmword ptr [rsp + 0xd0], xmm10
      3d:      	movaps	xmmword ptr [rsp + 0xc0], xmm9
      46:      	movaps	xmmword ptr [rsp + 0xb0], xmm8
      4f:      	movaps	xmmword ptr [rsp + 0xa0], xmm7
      57:      	movaps	xmmword ptr [rsp + 0x90], xmm6
      5f:      	test	r8, r8
      62:      	je	0x274 <dex_rotateSSE2_Quatf8_independent+0x274>
      68:      	add	rcx, 0xf0
      6f:      	add	rdx, 0x50
      73:      	nop	word ptr cs:[rax + rax]
      80:      	movaps	xmm3, xmmword ptr [rcx - 0x30]
      84:      	movaps	xmm12, xmmword ptr [rcx - 0x20]
      89:      	movaps	xmm9, xmmword ptr [rcx - 0x50]
      8e:      	movaps	xmm6, xmmword ptr [rcx - 0x40]
      92:      	movaps	xmm11, xmmword ptr [rcx - 0x70]
      97:      	movaps	xmm5, xmmword ptr [rcx - 0x60]
      9b:      	movaps	xmm0, xmmword ptr [rcx - 0xf0]
      a2:      	movaps	xmmword ptr [rsp], xmm0
      a6:      	movaps	xmm14, xmmword ptr [rcx - 0xe0]
      ae:      	movaps	xmm13, xmmword ptr [rcx - 0xd0]
      b6:      	movaps	xmm2, xmmword ptr [rcx - 0xc0]
      bd:      	movaps	xmmword ptr [rsp + 0x10], xmm2
      c2:      	movaps	xmm0, xmmword ptr [rcx - 0xb0]
      c9:      	movaps	xmm15, xmmword ptr [rcx - 0xa0]
      d1:      	movaps	xmm1, xmm12
      d5:      	mulps	xmm1, xmm2
      d8:      	movaps	xmm2, xmm3
      db:      	movaps	xmmword ptr [rsp + 0x40], xmm3
      e0:      	mulps	xmm2, xmm13
      e4:      	movaps	xmm7, xmm6
      e7:      	movaps	xmmword ptr [rsp + 0x50], xmm6
      ec:      	mulps	xmm7, xmm15
      f0:      	movaps	xmmword ptr [rsp + 0x30], xmm15
      f6:      	subps	xmm7, xmm1
      f9:      	movaps	xmm4, xmm9
      fd:      	movaps	xmmword ptr [rsp + 0x60], xmm9
     103:      	mulps	xmm4, xmm0
     106:      	movaps	xmmword ptr [rsp + 0x20], xmm0
     10b:      	subps	xmm4, xmm2
     10e:      	movaps	xmm1, xmm5
     111:      	movaps	xmm10, xmm5
     115:      	movaps	xmmword ptr [rsp + 0x80], xmm5
     11d:      	mulps	xmm1, xmm15
     121:      	movaps	xmm5, xmm12
     125:      	mulps	xmm5, xmm14
     129:      	subps	xmm5, xmm1
     12c:      	movaps	xmmword ptr [rsp + 0x70], xmm11
     132:      	movaps	xmm1, xmm11
     136:      	mulps	xmm1, xmm0
     139:      	movaps	xmm8, xmm3
     13d:      	movaps	xmm0, xmmword ptr [rsp]
     141:      	mulps	xmm8, xmm0
     145:      	subps	xmm8, xmm1
     149:      	mulps	xmm6, xmm14
     14d:      	movaps	xmm3, xmmword ptr [rsp + 0x10]
     152:      	mulps	xmm10, xmm3
     156:      	subps	xmm10, xmm6
     15a:      	mulps	xmm9, xmm0
     15e:      	movaps	xmm6, xmm0
     161:      	mulps	xmm11, xmm13
     165:      	subps	xmm11, xmm9
     169:      	addps	xmm7, xmm7
     16c:      	movaps	xmm15, xmmword ptr [rcx]
     170:      	movaps	xmm2, xmm15
     174:      	mulps	xmm2, xmm7
     177:      	addps	xmm2, xmm14
     17b:      	addps	xmm4, xmm4
     17e:      	movaps	xmm0, xmmword ptr [rcx - 0x10]
     182:      	movaps	xmm1, xmm0
     185:      	mulps	xmm1, xmm4
     188:      	addps	xmm1, xmm6
     18b:      	addps	xmm5, xmm5
     18e:      	addps	xmm10, xmm10
     192:      	movaps	xmm6, xmm10
     196:      	mulps	xmm6, xmm15
     19a:      	mulps	xmm15, xmm5
     19e:      	addps	xmm15, xmm3
     1a2:      	addps	xmm8, xmm8
     1a6:      	addps	xmm11, xmm11
     1aa:      	movaps	xmm9, xmm11
     1ae:      	mulps	xmm9, xmm0
     1b2:      	mulps	xmm0, xmm8
     1b6:      	addps	xmm0, xmm13
     1ba:      	addps	xmm6, xmmword ptr [rsp + 0x30]
     1bf:      	addps	xmm9, xmmword ptr [rsp + 0x20]
     1c5:      	movaps	xmm13, xmm12
     1c9:      	mulps	xmm12, xmm7
     1cd:      	movaps	xmm14, xmmword ptr [rsp + 0x50]
     1d3:      	mulps	xmm7, xmm14
     1d7:      	mulps	xmm13, xmm5
     1db:      	mulps	xmm14, xmm10
     1df:      	subps	xmm14, xmm13
     1e3:      	addps	xmm14, xmm2
     1e7:      	movaps	xmm3, xmmword ptr [rsp + 0x40]
     1ec:      	movaps	xmm2, xmm3
     1ef:      	mulps	xmm3, xmm4
     1f2:      	movaps	xmm13, xmmword ptr [rsp + 0x60]
     1f8:      	mulps	xmm4, xmm13
     1fc:      	mulps	xmm2, xmm8
     200:      	mulps	xmm13, xmm11
     204:      	subps	xmm13, xmm2
     208:      	addps	xmm13, xmm1
     20c:      	movaps	xmm1, xmmword ptr [rsp + 0x80]
     214:      	mulps	xmm10, xmm1
     218:      	subps	xmm12, xmm10
     21c:      	addps	xmm12, xmm15
     220:      	movaps	xmm2, xmmword ptr [rsp + 0x70]
     225:      	mulps	xmm11, xmm2
     229:      	subps	xmm3, xmm11
     22d:      	addps	xmm3, xmm0
     230:      	mulps	xmm5, xmm1
     233:      	subps	xmm5, xmm7
     236:      	addps	xmm5, xmm6
     239:      	mulps	xmm8, xmm2
     23d:      	subps	xmm8, xmm4
     241:      	addps	xmm8, xmm9
     245:      	movaps	xmmword ptr [rdx - 0x50], xmm13
     24a:      	movaps	xmmword ptr [rdx - 0x40], xmm14
     24f:      	movaps	xmmword ptr [rdx - 0x30], xmm3
     253:      	movaps	xmmword ptr [rdx - 0x20], xmm12
     258:      	movaps	xmmword ptr [rdx - 0x10], xmm8
     25d:      	movaps	xmmword ptr [rdx], xmm5
     260:      	add	rcx, 0x100
     267:      	add	rdx, 0x60
     26b:      	dec	r8
     26e:      	jne	0x80 <dex_rotateSSE2_Quatf8_independent+0x80>
     274:      	movaps	xmm6, xmmword ptr [rsp + 0x90]
     27c:      	movaps	xmm7, xmmword ptr [rsp + 0xa0]
     284:      	movaps	xmm8, xmmword ptr [rsp + 0xb0]
     28d:      	movaps	xmm9, xmmword ptr [rsp + 0xc0]
     296:      	movaps	xmm10, xmmword ptr [rsp + 0xd0]
     29f:      	movaps	xmm11, xmmword ptr [rsp + 0xe0]
     2a8:      	movaps	xmm12, xmmword ptr [rsp + 0xf0]
     2b1:      	movaps	xmm13, xmmword ptr [rsp + 0x100]
     2ba:      	movaps	xmm14, xmmword ptr [rsp + 0x110]
     2c3:      	movaps	xmm15, xmmword ptr [rsp + 0x120]
     2cc:      	add	rsp, 0x138
     2d3:      	ret

0000000000000000 <mag_rotateSSE2_Quatf8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x88
      10:      	movaps	xmmword ptr [rsp + 0x70], xmm13
      16:      	movaps	xmmword ptr [rsp + 0x60], xmm12
      1c:      	movaps	xmmword ptr [rsp + 0x50], xmm11
      22:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      28:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      2e:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      34:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      39:      	movaps	xmmword ptr [rsp], xmm6
      3d:      	test	r8, r8
      40:      	je	0x652 <mag_rotateSSE2_Quatf8_independent+0x652>
      46:      	cmp	r8, 0x4
      4a:      	jb	0x73 <mag_rotateSSE2_Quatf8_independent+0x73>
      4c:      	mov	rax, r8
      4f:      	shl	rax, 0x8
      53:      	add	rax, rcx
      56:      	cmp	rdx, rax
      59:      	jae	0x690 <mag_rotateSSE2_Quatf8_independent+0x690>
      5f:      	lea	rax, [r8 + 2*r8]
      63:      	shl	rax, 0x5
      67:      	add	rax, rdx
      6a:      	cmp	rcx, rax
      6d:      	jae	0x690 <mag_rotateSSE2_Quatf8_independent+0x690>
      73:      	xor	eax, eax
      75:      	mov	r9, rax
      78:      	shl	r9, 0x8
      7c:      	add	rcx, r9
      7f:      	add	rcx, 0xfc
      86:      	lea	r9, [rax + 2*rax]
      8a:      	shl	r9, 0x5
      8e:      	add	rdx, r9
      91:      	add	rdx, 0x5c
      95:      	sub	r8, rax
      98:      	nop	dword ptr [rax + rax]
      a0:      	movss	xmm4, dword ptr [rcx - 0xf4]
      a8:      	movss	xmm2, dword ptr [rcx - 0x7c]
      ad:      	movss	xmm0, dword ptr [rcx - 0x70]
      b2:      	movsd	xmm3, qword ptr [rcx - 0x78]
      b7:      	movsd	xmm6, qword ptr [rcx - 0xfc]
      bf:      	movsd	xmm7, qword ptr [rcx - 0xf8]
      c7:      	movaps	xmm1, xmm6
      ca:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
      ce:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
      d2:      	movaps	xmm5, xmm2
      d5:      	mulps	xmm1, xmm3
      d8:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
      dc:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
      e0:      	mulps	xmm7, xmm5
      e3:      	subps	xmm1, xmm7
      e6:      	addps	xmm1, xmm1
      e9:      	movaps	xmm7, xmm0
      ec:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
      ef:      	movaps	xmm8, xmm6
      f3:      	mulps	xmm7, xmm1
      f6:      	addps	xmm7, xmm6
      f9:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
      fd:      	mulss	xmm6, xmm2
     101:      	mulss	xmm8, xmm3
     106:      	subss	xmm6, xmm8
     10b:      	addss	xmm6, xmm6
     10f:      	mulss	xmm0, xmm6
     113:      	movaps	xmm8, xmm6
     117:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     11b:      	mulps	xmm8, xmm3
     11f:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     123:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     127:      	mulps	xmm6, xmm5
     12a:      	addss	xmm0, xmm4
     12e:      	subps	xmm8, xmm6
     132:      	mulss	xmm3, xmm1
     136:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     13a:      	addps	xmm8, xmm7
     13e:      	mulss	xmm1, xmm2
     142:      	subss	xmm1, xmm3
     146:      	addss	xmm1, xmm0
     14a:      	movlps	qword ptr [rdx - 0x5c], xmm8
     14f:      	movss	dword ptr [rdx - 0x54], xmm1
     154:      	movss	xmm4, dword ptr [rcx - 0xe4]
     15c:      	movss	xmm2, dword ptr [rcx - 0x6c]
     161:      	movss	xmm0, dword ptr [rcx - 0x60]
     166:      	movsd	xmm3, qword ptr [rcx - 0x68]
     16b:      	movsd	xmm6, qword ptr [rcx - 0xec]
     173:      	movsd	xmm7, qword ptr [rcx - 0xe8]
     17b:      	movaps	xmm1, xmm6
     17e:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     182:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     186:      	movaps	xmm5, xmm2
     189:      	mulps	xmm1, xmm3
     18c:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     190:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     194:      	mulps	xmm7, xmm5
     197:      	subps	xmm1, xmm7
     19a:      	addps	xmm1, xmm1
     19d:      	movaps	xmm7, xmm0
     1a0:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     1a3:      	movaps	xmm8, xmm6
     1a7:      	mulps	xmm7, xmm1
     1aa:      	addps	xmm7, xmm6
     1ad:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     1b1:      	mulss	xmm6, xmm2
     1b5:      	mulss	xmm8, xmm3
     1ba:      	subss	xmm6, xmm8
     1bf:      	addss	xmm6, xmm6
     1c3:      	mulss	xmm0, xmm6
     1c7:      	movaps	xmm8, xmm6
     1cb:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     1cf:      	mulps	xmm8, xmm3
     1d3:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     1d7:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     1db:      	mulps	xmm6, xmm5
     1de:      	addss	xmm0, xmm4
     1e2:      	subps	xmm8, xmm6
     1e6:      	mulss	xmm3, xmm1
     1ea:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     1ee:      	addps	xmm8, xmm7
     1f2:      	mulss	xmm1, xmm2
     1f6:      	subss	xmm1, xmm3
     1fa:      	addss	xmm1, xmm0
     1fe:      	movlps	qword ptr [rdx - 0x50], xmm8
     203:      	movss	dword ptr [rdx - 0x48], xmm1
     208:      	movss	xmm4, dword ptr [rcx - 0xd4]
     210:      	movss	xmm2, dword ptr [rcx - 0x5c]
     215:      	movss	xmm0, dword ptr [rcx - 0x50]
     21a:      	movsd	xmm3, qword ptr [rcx - 0x58]
     21f:      	movsd	xmm6, qword ptr [rcx - 0xdc]
     227:      	movsd	xmm7, qword ptr [rcx - 0xd8]
     22f:      	movaps	xmm1, xmm6
     232:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     236:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     23a:      	movaps	xmm5, xmm2
     23d:      	mulps	xmm1, xmm3
     240:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     244:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     248:      	mulps	xmm7, xmm5
     24b:      	subps	xmm1, xmm7
     24e:      	addps	xmm1, xmm1
     251:      	movaps	xmm7, xmm0
     254:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     257:      	movaps	xmm8, xmm6
     25b:      	mulps	xmm7, xmm1
     25e:      	addps	xmm7, xmm6
     261:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     265:      	mulss	xmm6, xmm2
     269:      	mulss	xmm8, xmm3
     26e:      	subss	xmm6, xmm8
     273:      	addss	xmm6, xmm6
     277:      	mulss	xmm0, xmm6
     27b:      	movaps	xmm8, xmm6
     27f:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     283:      	mulps	xmm8, xmm3
     287:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     28b:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     28f:      	mulps	xmm6, xmm5
     292:      	addss	xmm0, xmm4
     296:      	subps	xmm8, xmm6
     29a:      	mulss	xmm3, xmm1
     29e:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     2a2:      	addps	xmm8, xmm7
     2a6:      	mulss	xmm1, xmm2
     2aa:      	subss	xmm1, xmm3
     2ae:      	addss	xmm1, xmm0
     2b2:      	movlps	qword ptr [rdx - 0x44], xmm8
     2b7:      	movss	dword ptr [rdx - 0x3c], xmm1
     2bc:      	movss	xmm4, dword ptr [rcx - 0xc4]
     2c4:      	movss	xmm2, dword ptr [rcx - 0x4c]
     2c9:      	movss	xmm0, dword ptr [rcx - 0x40]
     2ce:      	movsd	xmm3, qword ptr [rcx - 0x48]
     2d3:      	movsd	xmm6, qword ptr [rcx - 0xcc]
     2db:      	movsd	xmm7, qword ptr [rcx - 0xc8]
     2e3:      	movaps	xmm1, xmm6
     2e6:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     2ea:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     2ee:      	movaps	xmm5, xmm2
     2f1:      	mulps	xmm1, xmm3
     2f4:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     2f8:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     2fc:      	mulps	xmm7, xmm5
     2ff:      	subps	xmm1, xmm7
     302:      	addps	xmm1, xmm1
     305:      	movaps	xmm7, xmm0
     308:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     30b:      	movaps	xmm8, xmm6
     30f:      	mulps	xmm7, xmm1
     312:      	addps	xmm7, xmm6
     315:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     319:      	mulss	xmm6, xmm2
     31d:      	mulss	xmm8, xmm3
     322:      	subss	xmm6, xmm8
     327:      	addss	xmm6, xmm6
     32b:      	mulss	xmm0, xmm6
     32f:      	movaps	xmm8, xmm6
     333:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     337:      	mulps	xmm8, xmm3
     33b:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     33f:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     343:      	mulps	xmm6, xmm5
     346:      	addss	xmm0, xmm4
     34a:      	subps	xmm8, xmm6
     34e:      	mulss	xmm3, xmm1
     352:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     356:      	addps	xmm8, xmm7
     35a:      	mulss	xmm1, xmm2
     35e:      	subss	xmm1, xmm3
     362:      	addss	xmm1, xmm0
     366:      	movlps	qword ptr [rdx - 0x38], xmm8
     36b:      	movss	dword ptr [rdx - 0x30], xmm1
     370:      	movss	xmm4, dword ptr [rcx - 0xb4]
     378:      	movss	xmm2, dword ptr [rcx - 0x3c]
     37d:      	movss	xmm0, dword ptr [rcx - 0x30]
     382:      	movsd	xmm3, qword ptr [rcx - 0x38]
     387:      	movsd	xmm6, qword ptr [rcx - 0xbc]
     38f:      	movsd	xmm7, qword ptr [rcx - 0xb8]
     397:      	movaps	xmm1, xmm6
     39a:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     39e:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     3a2:      	movaps	xmm5, xmm2
     3a5:      	mulps	xmm1, xmm3
     3a8:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     3ac:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     3b0:      	mulps	xmm7, xmm5
     3b3:      	subps	xmm1, xmm7
     3b6:      	addps	xmm1, xmm1
     3b9:      	movaps	xmm7, xmm0
     3bc:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     3bf:      	movaps	xmm8, xmm6
     3c3:      	mulps	xmm7, xmm1
     3c6:      	addps	xmm7, xmm6
     3c9:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     3cd:      	mulss	xmm6, xmm2
     3d1:      	mulss	xmm8, xmm3
     3d6:      	subss	xmm6, xmm8
     3db:      	addss	xmm6, xmm6
     3df:      	mulss	xmm0, xmm6
     3e3:      	movaps	xmm8, xmm6
     3e7:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     3eb:      	mulps	xmm8, xmm3
     3ef:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     3f3:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     3f7:      	mulps	xmm6, xmm5
     3fa:      	addss	xmm0, xmm4
     3fe:      	subps	xmm8, xmm6
     402:      	mulss	xmm3, xmm1
     406:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     40a:      	addps	xmm8, xmm7
     40e:      	mulss	xmm1, xmm2
     412:      	subss	xmm1, xmm3
     416:      	addss	xmm1, xmm0
     41a:      	movlps	qword ptr [rdx - 0x2c], xmm8
     41f:      	movss	dword ptr [rdx - 0x24], xmm1
     424:      	movss	xmm4, dword ptr [rcx - 0xa4]
     42c:      	movss	xmm2, dword ptr [rcx - 0x2c]
     431:      	movss	xmm0, dword ptr [rcx - 0x20]
     436:      	movsd	xmm3, qword ptr [rcx - 0x28]
     43b:      	movsd	xmm6, qword ptr [rcx - 0xac]
     443:      	movsd	xmm7, qword ptr [rcx - 0xa8]
     44b:      	movaps	xmm1, xmm6
     44e:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     452:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     456:      	movaps	xmm5, xmm2
     459:      	mulps	xmm1, xmm3
     45c:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     460:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     464:      	mulps	xmm7, xmm5
     467:      	subps	xmm1, xmm7
     46a:      	addps	xmm1, xmm1
     46d:      	movaps	xmm7, xmm0
     470:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     473:      	movaps	xmm8, xmm6
     477:      	mulps	xmm7, xmm1
     47a:      	addps	xmm7, xmm6
     47d:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     481:      	mulss	xmm6, xmm2
     485:      	mulss	xmm8, xmm3
     48a:      	subss	xmm6, xmm8
     48f:      	addss	xmm6, xmm6
     493:      	mulss	xmm0, xmm6
     497:      	movaps	xmm8, xmm6
     49b:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     49f:      	mulps	xmm8, xmm3
     4a3:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     4a7:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     4ab:      	mulps	xmm6, xmm5
     4ae:      	addss	xmm0, xmm4
     4b2:      	subps	xmm8, xmm6
     4b6:      	mulss	xmm3, xmm1
     4ba:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     4be:      	addps	xmm8, xmm7
     4c2:      	mulss	xmm1, xmm2
     4c6:      	subss	xmm1, xmm3
     4ca:      	addss	xmm1, xmm0
     4ce:      	movlps	qword ptr [rdx - 0x20], xmm8
     4d3:      	movss	dword ptr [rdx - 0x18], xmm1
     4d8:      	movss	xmm4, dword ptr [rcx - 0x94]
     4e0:      	movss	xmm2, dword ptr [rcx - 0x1c]
     4e5:      	movss	xmm0, dword ptr [rcx - 0x10]
     4ea:      	movsd	xmm3, qword ptr [rcx - 0x18]
     4ef:      	movsd	xmm6, qword ptr [rcx - 0x9c]
     4f7:      	movsd	xmm7, qword ptr [rcx - 0x98]
     4ff:      	movaps	xmm1, xmm6
     502:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     506:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     50a:      	movaps	xmm5, xmm2
     50d:      	mulps	xmm1, xmm3
     510:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     514:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     518:      	mulps	xmm7, xmm5
     51b:      	subps	xmm1, xmm7
     51e:      	addps	xmm1, xmm1
     521:      	movaps	xmm7, xmm0
     524:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     527:      	movaps	xmm8, xmm6
     52b:      	mulps	xmm7, xmm1
     52e:      	addps	xmm7, xmm6
     531:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     535:      	mulss	xmm6, xmm2
     539:      	mulss	xmm8, xmm3
     53e:      	subss	xmm6, xmm8
     543:      	addss	xmm6, xmm6
     547:      	mulss	xmm0, xmm6
     54b:      	movaps	xmm8, xmm6
     54f:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     553:      	mulps	xmm8, xmm3
     557:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     55b:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     55f:      	mulps	xmm6, xmm5
     562:      	addss	xmm0, xmm4
     566:      	subps	xmm8, xmm6
     56a:      	mulss	xmm3, xmm1
     56e:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     572:      	addps	xmm8, xmm7
     576:      	mulss	xmm1, xmm2
     57a:      	subss	xmm1, xmm3
     57e:      	addss	xmm1, xmm0
     582:      	movlps	qword ptr [rdx - 0x14], xmm8
     587:      	movss	dword ptr [rdx - 0xc], xmm1
     58c:      	movss	xmm4, dword ptr [rcx - 0x84]
     594:      	movss	xmm2, dword ptr [rcx - 0xc]
     599:      	movss	xmm0, dword ptr [rcx]
     59d:      	movsd	xmm3, qword ptr [rcx - 0x8]
     5a2:      	movsd	xmm6, qword ptr [rcx - 0x8c]
     5aa:      	movsd	xmm7, qword ptr [rcx - 0x88]
     5b2:      	movaps	xmm1, xmm6
     5b5:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     5b9:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     5bd:      	movaps	xmm5, xmm2
     5c0:      	mulps	xmm1, xmm3
     5c3:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     5c7:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     5cb:      	mulps	xmm7, xmm5
     5ce:      	subps	xmm1, xmm7
     5d1:      	addps	xmm1, xmm1
     5d4:      	movaps	xmm7, xmm0
     5d7:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     5da:      	movaps	xmm8, xmm6
     5de:      	mulps	xmm7, xmm1
     5e1:      	addps	xmm7, xmm6
     5e4:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     5e8:      	mulss	xmm6, xmm2
     5ec:      	mulss	xmm8, xmm3
     5f1:      	subss	xmm6, xmm8
     5f6:      	addss	xmm6, xmm6
     5fa:      	mulss	xmm0, xmm6
     5fe:      	movaps	xmm8, xmm6
     602:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     606:      	mulps	xmm8, xmm3
     60a:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     60e:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     612:      	mulps	xmm6, xmm5
     615:      	addss	xmm0, xmm4
     619:      	subps	xmm8, xmm6
     61d:      	mulss	xmm3, xmm1
     621:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     625:      	addps	xmm8, xmm7
     629:      	mulss	xmm1, xmm2
     62d:      	subss	xmm1, xmm3
     631:      	addss	xmm1, xmm0
     635:      	movlps	qword ptr [rdx - 0x8], xmm8
     63a:      	movss	dword ptr [rdx], xmm1
     63e:      	add	rcx, 0x100
     645:      	add	rdx, 0x60
     649:      	dec	r8
     64c:      	jne	0xa0 <mag_rotateSSE2_Quatf8_independent+0xa0>
     652:      	movaps	xmm6, xmmword ptr [rsp]
     656:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     65b:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     661:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     667:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     66d:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     673:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     679:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     67f:      	add	rsp, 0x88
     686:      	pop	rbx
     687:      	pop	rdi
     688:      	pop	rsi
     689:      	pop	r12
     68b:      	pop	r14
     68d:      	pop	r15
     68f:      	ret
     690:      	mov	rax, r8
     693:      	and	rax, -0x4
     697:      	xor	r9d, r9d
     69a:      	nop	word ptr [rax + rax]
     6a0:      	mov	rbx, r9
     6a3:      	or	rbx, 0x1
     6a7:      	mov	r15, r9
     6aa:      	mov	r12, r9
     6ad:      	or	r15, 0x2
     6b1:      	or	r12, 0x3
     6b5:      	mov	r14, r9
     6b8:      	lea	rsi, [r9 + 2*r9]
     6bc:      	shl	r14, 0x8
     6c0:      	shl	rsi, 0x5
     6c4:      	lea	r11, [rbx + 2*rbx]
     6c8:      	shl	rbx, 0x8
     6cc:      	shl	r11, 0x5
     6d0:      	lea	r10, [r15 + 2*r15]
     6d4:      	shl	r15, 0x8
     6d8:      	lea	rdi, [r12 + 2*r12]
     6dc:      	shl	r10, 0x5
     6e0:      	shl	r12, 0x8
     6e4:      	shl	rdi, 0x5
     6e8:      	movss	xmm0, dword ptr [rcx + r12]
     6ee:      	movss	xmm1, dword ptr [rcx + r12 + 0x4]
     6f5:      	movss	xmm2, dword ptr [rcx + r12 + 0x8]
     6fc:      	movss	xmm6, dword ptr [rcx + r12 + 0x80]
     706:      	movss	xmm7, dword ptr [rcx + r15]
     70c:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     70f:      	movss	xmm5, dword ptr [rcx + r15 + 0x4]
     716:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     719:      	movss	xmm3, dword ptr [rcx + r15 + 0x8]
     720:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     723:      	movss	xmm0, dword ptr [rcx + r15 + 0x80]
     72d:      	movss	xmm2, dword ptr [rcx + r14]
     733:      	movss	xmm4, dword ptr [rcx + r14 + 0x4]
     73a:      	unpcklps	xmm0, xmm6              # xmm0 = xmm0[0],xmm6[0],xmm0[1],xmm6[1]
     73d:      	movss	xmm6, dword ptr [rcx + r14 + 0x8]
     744:      	movss	xmm1, dword ptr [rcx + r14 + 0x80]
     74e:      	movss	xmm8, dword ptr [rcx + rbx]
     754:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     758:      	movss	xmm8, dword ptr [rcx + rbx + 0x4]
     75f:      	unpcklps	xmm4, xmm8              # xmm4 = xmm4[0],xmm8[0],xmm4[1],xmm8[1]
     763:      	movss	xmm8, dword ptr [rcx + rbx + 0x8]
     76a:      	movlhps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0]
     76d:      	unpcklps	xmm6, xmm8              # xmm6 = xmm6[0],xmm8[0],xmm6[1],xmm8[1]
     771:      	movss	xmm7, dword ptr [rcx + rbx + 0x80]
     77a:      	unpcklps	xmm1, xmm7              # xmm1 = xmm1[0],xmm7[0],xmm1[1],xmm7[1]
     77d:      	movlhps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     780:      	movss	xmm5, dword ptr [rcx + r12 + 0x84]
     78a:      	movss	xmm7, dword ptr [rcx + r15 + 0x84]
     794:      	unpcklps	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0],xmm7[1],xmm5[1]
     797:      	movlhps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0]
     79a:      	movss	xmm5, dword ptr [rcx + r14 + 0x84]
     7a4:      	movss	xmm3, dword ptr [rcx + rbx + 0x84]
     7ad:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     7b0:      	movlhps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0]
     7b3:      	movss	xmm0, dword ptr [rcx + r12 + 0x88]
     7bd:      	movss	xmm8, dword ptr [rcx + r15 + 0x88]
     7c7:      	unpcklps	xmm8, xmm0              # xmm8 = xmm8[0],xmm0[0],xmm8[1],xmm0[1]
     7cb:      	movlhps	xmm5, xmm7              # xmm5 = xmm5[0],xmm7[0]
     7ce:      	movss	xmm3, dword ptr [rcx + r14 + 0x88]
     7d8:      	movss	xmm0, dword ptr [rcx + rbx + 0x88]
     7e1:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
     7e4:      	movlhps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0]
     7e8:      	movaps	xmm0, xmm2
     7eb:      	mulps	xmm0, xmm3
     7ee:      	movaps	xmm8, xmm6
     7f2:      	mulps	xmm8, xmm1
     7f6:      	movaps	xmm7, xmm4
     7f9:      	mulps	xmm7, xmm1
     7fc:      	movaps	xmm9, xmm2
     800:      	subps	xmm0, xmm8
     804:      	mulps	xmm9, xmm5
     808:      	subps	xmm7, xmm9
     80c:      	movss	xmm8, dword ptr [rcx + r12 + 0x8c]
     816:      	addps	xmm0, xmm0
     819:      	movss	xmm9, dword ptr [rcx + r15 + 0x8c]
     823:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     827:      	movss	xmm8, dword ptr [rcx + r14 + 0x8c]
     831:      	addps	xmm7, xmm7
     834:      	movss	xmm10, dword ptr [rcx + rbx + 0x8c]
     83e:      	unpcklps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0],xmm8[1],xmm10[1]
     842:      	movlhps	xmm8, xmm9              # xmm8 = xmm8[0],xmm9[0]
     846:      	movaps	xmm10, xmm8
     84a:      	movaps	xmm9, xmm8
     84e:      	mulps	xmm8, xmm7
     852:      	addps	xmm8, xmm6
     856:      	mulps	xmm9, xmm0
     85a:      	addps	xmm9, xmm4
     85e:      	mulps	xmm6, xmm5
     861:      	mulps	xmm4, xmm3
     864:      	subps	xmm6, xmm4
     867:      	addps	xmm6, xmm6
     86a:      	mulps	xmm10, xmm6
     86e:      	movaps	xmm4, xmm3
     871:      	mulps	xmm3, xmm6
     874:      	mulps	xmm6, xmm5
     877:      	addps	xmm10, xmm2
     87b:      	mulps	xmm5, xmm7
     87e:      	mulps	xmm4, xmm0
     881:      	subps	xmm5, xmm4
     884:      	addps	xmm5, xmm10
     888:      	mulps	xmm7, xmm1
     88b:      	subps	xmm3, xmm7
     88e:      	addps	xmm3, xmm9
     892:      	mulps	xmm0, xmm1
     895:      	subps	xmm0, xmm6
     898:      	addps	xmm0, xmm8
     89c:      	movss	dword ptr [rdx + rsi], xmm5
     8a1:      	movss	dword ptr [rdx + rsi + 0x4], xmm3
     8a7:      	movaps	xmm1, xmm3
     8aa:      	shufps	xmm1, xmm5, 0x11        # xmm1 = xmm1[1,0],xmm5[1,0]
     8ae:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
     8b2:      	movlps	qword ptr [rdx + r11], xmm1
     8b7:      	movaps	xmm1, xmm5
     8ba:      	unpckhps	xmm1, xmm3              # xmm1 = xmm1[2],xmm3[2],xmm1[3],xmm3[3]
     8bd:      	movlps	qword ptr [rdx + r10], xmm1
     8c2:      	shufps	xmm3, xmm5, 0xff        # xmm3 = xmm3[3,3],xmm5[3,3]
     8c6:      	shufps	xmm3, xmm5, 0xe2        # xmm3 = xmm3[2,0],xmm5[2,3]
     8ca:      	movlps	qword ptr [rdx + rdi], xmm3
     8ce:      	movss	dword ptr [rdx + rsi + 0x8], xmm0
     8d4:      	movss	xmm1, dword ptr [rcx + r12 + 0x10]
     8db:      	movss	xmm2, dword ptr [rcx + r12 + 0x14]
     8e2:      	movss	xmm4, dword ptr [rcx + r12 + 0x18]
     8e9:      	movss	xmm6, dword ptr [rcx + r12 + 0x90]
     8f3:      	movss	xmm8, dword ptr [rcx + r15 + 0x10]
     8fa:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     8fe:      	movss	xmm5, dword ptr [rcx + r15 + 0x14]
     905:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     908:      	movss	xmm3, dword ptr [rcx + r15 + 0x18]
     90f:      	movss	xmm1, dword ptr [rcx + r15 + 0x90]
     919:      	movss	xmm7, dword ptr [rcx + rbx + 0x10]
     91f:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     922:      	movss	xmm4, dword ptr [rcx + rbx + 0x14]
     928:      	movss	xmm9, dword ptr [rcx + rbx + 0x18]
     92f:      	movss	xmm10, dword ptr [rcx + rbx + 0x90]
     939:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
     93c:      	movss	xmm2, dword ptr [rcx + r14 + 0x10]
     943:      	unpcklps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0],xmm2[1],xmm7[1]
     946:      	movss	xmm6, dword ptr [rcx + r14 + 0x14]
     94d:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
     950:      	movss	xmm7, dword ptr [rcx + r14 + 0x18]
     957:      	unpcklps	xmm7, xmm9              # xmm7 = xmm7[0],xmm9[0],xmm7[1],xmm9[1]
     95b:      	movss	xmm4, dword ptr [rcx + r14 + 0x90]
     965:      	movlhps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0]
     969:      	unpcklps	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0],xmm4[1],xmm10[1]
     96d:      	movss	xmm8, dword ptr [rcx + r12 + 0x94]
     977:      	movss	xmm9, dword ptr [rcx + r15 + 0x94]
     981:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     984:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     988:      	movss	xmm8, dword ptr [rcx + rbx + 0x94]
     992:      	movss	xmm5, dword ptr [rcx + r14 + 0x94]
     99c:      	movlhps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
     99f:      	unpcklps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0],xmm5[1],xmm8[1]
     9a3:      	movss	xmm3, dword ptr [rcx + r12 + 0x98]
     9ad:      	movss	xmm8, dword ptr [rcx + r15 + 0x98]
     9b7:      	movlhps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0]
     9ba:      	unpcklps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0],xmm8[1],xmm3[1]
     9be:      	movss	xmm3, dword ptr [rcx + rbx + 0x98]
     9c7:      	movss	xmm1, dword ptr [rcx + r14 + 0x98]
     9d1:      	movlhps	xmm5, xmm9              # xmm5 = xmm5[0],xmm9[0]
     9d5:      	unpcklps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0],xmm1[1],xmm3[1]
     9d8:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
     9dc:      	movaps	xmm3, xmm2
     9df:      	mulps	xmm3, xmm1
     9e2:      	movaps	xmm12, xmm7
     9e6:      	mulps	xmm12, xmm4
     9ea:      	movaps	xmm8, xmm6
     9ee:      	mulps	xmm8, xmm4
     9f2:      	movaps	xmm10, xmm2
     9f6:      	mulps	xmm10, xmm5
     9fa:      	movss	xmm9, dword ptr [rcx + r12 + 0x9c]
     a04:      	movss	xmm11, dword ptr [rcx + r15 + 0x9c]
     a0e:      	unpcklps	xmm11, xmm9             # xmm11 = xmm11[0],xmm9[0],xmm11[1],xmm9[1]
     a12:      	movss	xmm13, dword ptr [rcx + rbx + 0x9c]
     a1c:      	movss	xmm9, dword ptr [rcx + r14 + 0x9c]
     a26:      	subps	xmm8, xmm10
     a2a:      	unpcklps	xmm9, xmm13             # xmm9 = xmm9[0],xmm13[0],xmm9[1],xmm13[1]
     a2e:      	movlhps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0]
     a32:      	movaps	xmm11, xmm9
     a36:      	addps	xmm8, xmm8
     a3a:      	movaps	xmm10, xmm9
     a3e:      	mulps	xmm9, xmm8
     a42:      	addps	xmm9, xmm7
     a46:      	subps	xmm3, xmm12
     a4a:      	addps	xmm3, xmm3
     a4d:      	mulps	xmm10, xmm3
     a51:      	mulps	xmm7, xmm5
     a54:      	addps	xmm10, xmm6
     a58:      	mulps	xmm6, xmm1
     a5b:      	subps	xmm7, xmm6
     a5e:      	addps	xmm7, xmm7
     a61:      	mulps	xmm11, xmm7
     a65:      	movaps	xmm6, xmm1
     a68:      	mulps	xmm1, xmm7
     a6b:      	mulps	xmm7, xmm5
     a6e:      	mulps	xmm5, xmm8
     a72:      	addps	xmm11, xmm2
     a76:      	mulps	xmm6, xmm3
     a79:      	subps	xmm5, xmm6
     a7c:      	mulps	xmm8, xmm4
     a80:      	addps	xmm5, xmm11
     a84:      	subps	xmm1, xmm8
     a88:      	mulps	xmm3, xmm4
     a8b:      	subps	xmm3, xmm7
     a8e:      	addps	xmm1, xmm10
     a92:      	addps	xmm3, xmm9
     a96:      	movss	dword ptr [rdx + rsi + 0xc], xmm5
     a9c:      	movaps	xmm2, xmm5
     a9f:      	shufps	xmm2, xmm0, 0x11        # xmm2 = xmm2[1,0],xmm0[1,0]
     aa3:      	shufps	xmm2, xmm0, 0xe2        # xmm2 = xmm2[2,0],xmm0[2,3]
     aa7:      	movaps	xmm4, xmm0
     aaa:      	unpckhps	xmm4, xmm5              # xmm4 = xmm4[2],xmm5[2],xmm4[3],xmm5[3]
     aad:      	movlps	qword ptr [rdx + r11 + 0x8], xmm2
     ab3:      	movlps	qword ptr [rdx + r10 + 0x8], xmm4
     ab9:      	shufps	xmm5, xmm0, 0xff        # xmm5 = xmm5[3,3],xmm0[3,3]
     abd:      	shufps	xmm5, xmm0, 0xe2        # xmm5 = xmm5[2,0],xmm0[2,3]
     ac1:      	movlps	qword ptr [rdx + rdi + 0x8], xmm5
     ac6:      	movss	dword ptr [rdx + rsi + 0x10], xmm1
     acc:      	movaps	xmm0, xmm3
     acf:      	shufps	xmm0, xmm1, 0x11        # xmm0 = xmm0[1,0],xmm1[1,0]
     ad3:      	movss	dword ptr [rdx + rsi + 0x14], xmm3
     ad9:      	shufps	xmm0, xmm1, 0xe2        # xmm0 = xmm0[2,0],xmm1[2,3]
     add:      	movaps	xmm2, xmm1
     ae0:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     ae3:      	movlps	qword ptr [rdx + r11 + 0x10], xmm0
     ae9:      	movlps	qword ptr [rdx + r10 + 0x10], xmm2
     aef:      	shufps	xmm3, xmm1, 0xff        # xmm3 = xmm3[3,3],xmm1[3,3]
     af3:      	shufps	xmm3, xmm1, 0xe2        # xmm3 = xmm3[2,0],xmm1[2,3]
     af7:      	movlps	qword ptr [rdx + rdi + 0x10], xmm3
     afc:      	movss	xmm0, dword ptr [rcx + r12 + 0x20]
     b03:      	movss	xmm1, dword ptr [rcx + r12 + 0x24]
     b0a:      	movss	xmm2, dword ptr [rcx + r12 + 0x28]
     b11:      	movss	xmm5, dword ptr [rcx + r12 + 0xa0]
     b1b:      	movss	xmm7, dword ptr [rcx + r15 + 0x20]
     b22:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     b25:      	movss	xmm4, dword ptr [rcx + r15 + 0x24]
     b2c:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
     b2f:      	movss	xmm3, dword ptr [rcx + r15 + 0x28]
     b36:      	movss	xmm0, dword ptr [rcx + r15 + 0xa0]
     b40:      	movss	xmm6, dword ptr [rcx + rbx + 0x20]
     b46:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     b49:      	movss	xmm2, dword ptr [rcx + rbx + 0x24]
     b4f:      	movss	xmm8, dword ptr [rcx + rbx + 0x28]
     b56:      	movss	xmm9, dword ptr [rcx + rbx + 0xa0]
     b60:      	unpcklps	xmm0, xmm5              # xmm0 = xmm0[0],xmm5[0],xmm0[1],xmm5[1]
     b63:      	movss	xmm1, dword ptr [rcx + r14 + 0x20]
     b6a:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
     b6d:      	movss	xmm5, dword ptr [rcx + r14 + 0x24]
     b74:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     b77:      	movss	xmm6, dword ptr [rcx + r14 + 0x28]
     b7e:      	unpcklps	xmm6, xmm8              # xmm6 = xmm6[0],xmm8[0],xmm6[1],xmm8[1]
     b82:      	movss	xmm2, dword ptr [rcx + r14 + 0xa0]
     b8c:      	movlhps	xmm1, xmm7              # xmm1 = xmm1[0],xmm7[0]
     b8f:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
     b93:      	movss	xmm7, dword ptr [rcx + r12 + 0xa4]
     b9d:      	movss	xmm8, dword ptr [rcx + r15 + 0xa4]
     ba7:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
     baa:      	unpcklps	xmm8, xmm7              # xmm8 = xmm8[0],xmm7[0],xmm8[1],xmm7[1]
     bae:      	movss	xmm7, dword ptr [rcx + rbx + 0xa4]
     bb7:      	movss	xmm4, dword ptr [rcx + r14 + 0xa4]
     bc1:      	movlhps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0]
     bc4:      	unpcklps	xmm4, xmm7              # xmm4 = xmm4[0],xmm7[0],xmm4[1],xmm7[1]
     bc7:      	movss	xmm3, dword ptr [rcx + r12 + 0xa8]
     bd1:      	movss	xmm7, dword ptr [rcx + r15 + 0xa8]
     bdb:      	movlhps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0]
     bde:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     be1:      	movss	xmm0, dword ptr [rcx + rbx + 0xa8]
     bea:      	movss	xmm3, dword ptr [rcx + r14 + 0xa8]
     bf4:      	movlhps	xmm4, xmm8              # xmm4 = xmm4[0],xmm8[0]
     bf8:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
     bfb:      	movlhps	xmm3, xmm7              # xmm3 = xmm3[0],xmm7[0]
     bfe:      	movaps	xmm0, xmm1
     c01:      	mulps	xmm0, xmm3
     c04:      	movaps	xmm11, xmm6
     c08:      	mulps	xmm11, xmm2
     c0c:      	movaps	xmm7, xmm5
     c0f:      	mulps	xmm7, xmm2
     c12:      	movaps	xmm9, xmm1
     c16:      	mulps	xmm9, xmm4
     c1a:      	movss	xmm8, dword ptr [rcx + r12 + 0xac]
     c24:      	movss	xmm10, dword ptr [rcx + r15 + 0xac]
     c2e:      	unpcklps	xmm10, xmm8             # xmm10 = xmm10[0],xmm8[0],xmm10[1],xmm8[1]
     c32:      	movss	xmm12, dword ptr [rcx + rbx + 0xac]
     c3c:      	movss	xmm8, dword ptr [rcx + r14 + 0xac]
     c46:      	subps	xmm7, xmm9
     c4a:      	unpcklps	xmm8, xmm12             # xmm8 = xmm8[0],xmm12[0],xmm8[1],xmm12[1]
     c4e:      	movlhps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0]
     c52:      	movaps	xmm10, xmm8
     c56:      	addps	xmm7, xmm7
     c59:      	movaps	xmm9, xmm8
     c5d:      	mulps	xmm8, xmm7
     c61:      	addps	xmm8, xmm6
     c65:      	subps	xmm0, xmm11
     c69:      	addps	xmm0, xmm0
     c6c:      	mulps	xmm9, xmm0
     c70:      	mulps	xmm6, xmm4
     c73:      	addps	xmm9, xmm5
     c77:      	mulps	xmm5, xmm3
     c7a:      	subps	xmm6, xmm5
     c7d:      	addps	xmm6, xmm6
     c80:      	mulps	xmm10, xmm6
     c84:      	movaps	xmm5, xmm3
     c87:      	mulps	xmm3, xmm6
     c8a:      	mulps	xmm6, xmm4
     c8d:      	mulps	xmm4, xmm7
     c90:      	addps	xmm10, xmm1
     c94:      	mulps	xmm5, xmm0
     c97:      	subps	xmm4, xmm5
     c9a:      	mulps	xmm7, xmm2
     c9d:      	addps	xmm4, xmm10
     ca1:      	subps	xmm3, xmm7
     ca4:      	mulps	xmm0, xmm2
     ca7:      	subps	xmm0, xmm6
     caa:      	addps	xmm3, xmm9
     cae:      	addps	xmm0, xmm8
     cb2:      	movss	dword ptr [rdx + rsi + 0x18], xmm4
     cb8:      	movss	dword ptr [rdx + rsi + 0x1c], xmm3
     cbe:      	movaps	xmm1, xmm3
     cc1:      	shufps	xmm1, xmm4, 0x11        # xmm1 = xmm1[1,0],xmm4[1,0]
     cc5:      	shufps	xmm1, xmm4, 0xe2        # xmm1 = xmm1[2,0],xmm4[2,3]
     cc9:      	movaps	xmm2, xmm4
     ccc:      	movlps	qword ptr [rdx + r11 + 0x18], xmm1
     cd2:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     cd5:      	shufps	xmm3, xmm4, 0xff        # xmm3 = xmm3[3,3],xmm4[3,3]
     cd9:      	shufps	xmm3, xmm4, 0xe2        # xmm3 = xmm3[2,0],xmm4[2,3]
     cdd:      	movlps	qword ptr [rdx + r10 + 0x18], xmm2
     ce3:      	movlps	qword ptr [rdx + rdi + 0x18], xmm3
     ce8:      	movss	dword ptr [rdx + rsi + 0x20], xmm0
     cee:      	movss	xmm1, dword ptr [rcx + r12 + 0x30]
     cf5:      	movss	xmm2, dword ptr [rcx + r12 + 0x34]
     cfc:      	movss	xmm4, dword ptr [rcx + r12 + 0x38]
     d03:      	movss	xmm6, dword ptr [rcx + r12 + 0xb0]
     d0d:      	movss	xmm8, dword ptr [rcx + r15 + 0x30]
     d14:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     d18:      	movss	xmm5, dword ptr [rcx + r15 + 0x34]
     d1f:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     d22:      	movss	xmm3, dword ptr [rcx + r15 + 0x38]
     d29:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     d2c:      	movss	xmm1, dword ptr [rcx + r15 + 0xb0]
     d36:      	movss	xmm4, dword ptr [rcx + rbx + 0x30]
     d3c:      	movss	xmm7, dword ptr [rcx + rbx + 0x34]
     d42:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
     d45:      	movss	xmm9, dword ptr [rcx + rbx + 0x38]
     d4c:      	movss	xmm10, dword ptr [rcx + rbx + 0xb0]
     d56:      	movss	xmm2, dword ptr [rcx + r14 + 0x30]
     d5d:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     d60:      	movss	xmm6, dword ptr [rcx + r14 + 0x34]
     d67:      	unpcklps	xmm6, xmm7              # xmm6 = xmm6[0],xmm7[0],xmm6[1],xmm7[1]
     d6a:      	movss	xmm7, dword ptr [rcx + r14 + 0x38]
     d71:      	movlhps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0]
     d75:      	unpcklps	xmm7, xmm9              # xmm7 = xmm7[0],xmm9[0],xmm7[1],xmm9[1]
     d79:      	movss	xmm4, dword ptr [rcx + r14 + 0xb0]
     d83:      	unpcklps	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0],xmm4[1],xmm10[1]
     d87:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     d8a:      	movss	xmm5, dword ptr [rcx + r12 + 0xb4]
     d94:      	movss	xmm8, dword ptr [rcx + r15 + 0xb4]
     d9e:      	unpcklps	xmm8, xmm5              # xmm8 = xmm8[0],xmm5[0],xmm8[1],xmm5[1]
     da2:      	movlhps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
     da5:      	movss	xmm3, dword ptr [rcx + rbx + 0xb4]
     dae:      	movss	xmm5, dword ptr [rcx + r14 + 0xb4]
     db8:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     dbb:      	movlhps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0]
     dbe:      	movss	xmm1, dword ptr [rcx + r12 + 0xb8]
     dc8:      	movss	xmm3, dword ptr [rcx + r15 + 0xb8]
     dd2:      	unpcklps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0],xmm3[1],xmm1[1]
     dd5:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     dd9:      	movss	xmm8, dword ptr [rcx + rbx + 0xb8]
     de3:      	movss	xmm1, dword ptr [rcx + r14 + 0xb8]
     ded:      	unpcklps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0],xmm1[1],xmm8[1]
     df1:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
     df4:      	movaps	xmm3, xmm2
     df7:      	mulps	xmm3, xmm1
     dfa:      	movaps	xmm9, xmm7
     dfe:      	mulps	xmm9, xmm4
     e02:      	movaps	xmm8, xmm6
     e06:      	mulps	xmm8, xmm4
     e0a:      	movaps	xmm10, xmm2
     e0e:      	subps	xmm3, xmm9
     e12:      	mulps	xmm10, xmm5
     e16:      	subps	xmm8, xmm10
     e1a:      	movss	xmm9, dword ptr [rcx + r12 + 0xbc]
     e24:      	addps	xmm3, xmm3
     e27:      	movss	xmm10, dword ptr [rcx + r15 + 0xbc]
     e31:      	unpcklps	xmm10, xmm9             # xmm10 = xmm10[0],xmm9[0],xmm10[1],xmm9[1]
     e35:      	movss	xmm11, dword ptr [rcx + rbx + 0xbc]
     e3f:      	addps	xmm8, xmm8
     e43:      	movss	xmm9, dword ptr [rcx + r14 + 0xbc]
     e4d:      	unpcklps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0],xmm9[1],xmm11[1]
     e51:      	movlhps	xmm9, xmm10             # xmm9 = xmm9[0],xmm10[0]
     e55:      	movaps	xmm11, xmm9
     e59:      	movaps	xmm10, xmm9
     e5d:      	mulps	xmm9, xmm8
     e61:      	addps	xmm9, xmm7
     e65:      	mulps	xmm10, xmm3
     e69:      	addps	xmm10, xmm6
     e6d:      	mulps	xmm7, xmm5
     e70:      	mulps	xmm6, xmm1
     e73:      	subps	xmm7, xmm6
     e76:      	addps	xmm7, xmm7
     e79:      	mulps	xmm11, xmm7
     e7d:      	movaps	xmm6, xmm1
     e80:      	mulps	xmm1, xmm7
     e83:      	mulps	xmm7, xmm5
     e86:      	addps	xmm11, xmm2
     e8a:      	mulps	xmm5, xmm8
     e8e:      	mulps	xmm6, xmm3
     e91:      	subps	xmm5, xmm6
     e94:      	addps	xmm5, xmm11
     e98:      	mulps	xmm8, xmm4
     e9c:      	subps	xmm1, xmm8
     ea0:      	addps	xmm1, xmm10
     ea4:      	mulps	xmm3, xmm4
     ea7:      	subps	xmm3, xmm7
     eaa:      	addps	xmm3, xmm9
     eae:      	movss	dword ptr [rdx + rsi + 0x24], xmm5
     eb4:      	movaps	xmm2, xmm5
     eb7:      	shufps	xmm2, xmm0, 0x11        # xmm2 = xmm2[1,0],xmm0[1,0]
     ebb:      	shufps	xmm2, xmm0, 0xe2        # xmm2 = xmm2[2,0],xmm0[2,3]
     ebf:      	movlps	qword ptr [rdx + r11 + 0x20], xmm2
     ec5:      	movaps	xmm2, xmm0
     ec8:      	unpckhps	xmm2, xmm5              # xmm2 = xmm2[2],xmm5[2],xmm2[3],xmm5[3]
     ecb:      	shufps	xmm5, xmm0, 0xff        # xmm5 = xmm5[3,3],xmm0[3,3]
     ecf:      	movlps	qword ptr [rdx + r10 + 0x20], xmm2
     ed5:      	shufps	xmm5, xmm0, 0xe2        # xmm5 = xmm5[2,0],xmm0[2,3]
     ed9:      	movlps	qword ptr [rdx + rdi + 0x20], xmm5
     ede:      	movss	dword ptr [rdx + rsi + 0x28], xmm1
     ee4:      	movss	dword ptr [rdx + rsi + 0x2c], xmm3
     eea:      	movaps	xmm0, xmm3
     eed:      	shufps	xmm0, xmm1, 0x11        # xmm0 = xmm0[1,0],xmm1[1,0]
     ef1:      	shufps	xmm0, xmm1, 0xe2        # xmm0 = xmm0[2,0],xmm1[2,3]
     ef5:      	movlps	qword ptr [rdx + r11 + 0x28], xmm0
     efb:      	movaps	xmm0, xmm1
     efe:      	unpckhps	xmm0, xmm3              # xmm0 = xmm0[2],xmm3[2],xmm0[3],xmm3[3]
     f01:      	shufps	xmm3, xmm1, 0xff        # xmm3 = xmm3[3,3],xmm1[3,3]
     f05:      	movlps	qword ptr [rdx + r10 + 0x28], xmm0
     f0b:      	shufps	xmm3, xmm1, 0xe2        # xmm3 = xmm3[2,0],xmm1[2,3]
     f0f:      	movlps	qword ptr [rdx + rdi + 0x28], xmm3
     f14:      	movss	xmm0, dword ptr [rcx + r12 + 0x40]
     f1b:      	movss	xmm1, dword ptr [rcx + r12 + 0x44]
     f22:      	movss	xmm2, dword ptr [rcx + r12 + 0x48]
     f29:      	movss	xmm5, dword ptr [rcx + r12 + 0xc0]
     f33:      	movss	xmm7, dword ptr [rcx + r15 + 0x40]
     f3a:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     f3d:      	movss	xmm4, dword ptr [rcx + r15 + 0x44]
     f44:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
     f47:      	movss	xmm3, dword ptr [rcx + r15 + 0x48]
     f4e:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     f51:      	movss	xmm0, dword ptr [rcx + r15 + 0xc0]
     f5b:      	movss	xmm2, dword ptr [rcx + rbx + 0x40]
     f61:      	movss	xmm6, dword ptr [rcx + rbx + 0x44]
     f67:      	unpcklps	xmm0, xmm5              # xmm0 = xmm0[0],xmm5[0],xmm0[1],xmm5[1]
     f6a:      	movss	xmm8, dword ptr [rcx + rbx + 0x48]
     f71:      	movss	xmm9, dword ptr [rcx + rbx + 0xc0]
     f7b:      	movss	xmm1, dword ptr [rcx + r14 + 0x40]
     f82:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
     f85:      	movss	xmm5, dword ptr [rcx + r14 + 0x44]
     f8c:      	unpcklps	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0],xmm5[1],xmm6[1]
     f8f:      	movss	xmm6, dword ptr [rcx + r14 + 0x48]
     f96:      	movlhps	xmm1, xmm7              # xmm1 = xmm1[0],xmm7[0]
     f99:      	unpcklps	xmm6, xmm8              # xmm6 = xmm6[0],xmm8[0],xmm6[1],xmm8[1]
     f9d:      	movss	xmm2, dword ptr [rcx + r14 + 0xc0]
     fa7:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
     fab:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
     fae:      	movss	xmm4, dword ptr [rcx + r12 + 0xc4]
     fb8:      	movss	xmm7, dword ptr [rcx + r15 + 0xc4]
     fc2:      	unpcklps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0],xmm7[1],xmm4[1]
     fc5:      	movlhps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0]
     fc8:      	movss	xmm3, dword ptr [rcx + rbx + 0xc4]
     fd1:      	movss	xmm4, dword ptr [rcx + r14 + 0xc4]
     fdb:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     fde:      	movlhps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0]
     fe1:      	movss	xmm0, dword ptr [rcx + r12 + 0xc8]
     feb:      	movss	xmm8, dword ptr [rcx + r15 + 0xc8]
     ff5:      	unpcklps	xmm8, xmm0              # xmm8 = xmm8[0],xmm0[0],xmm8[1],xmm0[1]
     ff9:      	movlhps	xmm4, xmm7              # xmm4 = xmm4[0],xmm7[0]
     ffc:      	movss	xmm0, dword ptr [rcx + rbx + 0xc8]
    1005:      	movss	xmm3, dword ptr [rcx + r14 + 0xc8]
    100f:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
    1012:      	movlhps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0]
    1016:      	movaps	xmm0, xmm1
    1019:      	mulps	xmm0, xmm3
    101c:      	movaps	xmm8, xmm6
    1020:      	mulps	xmm8, xmm2
    1024:      	movaps	xmm7, xmm5
    1027:      	mulps	xmm7, xmm2
    102a:      	movaps	xmm9, xmm1
    102e:      	subps	xmm0, xmm8
    1032:      	mulps	xmm9, xmm4
    1036:      	subps	xmm7, xmm9
    103a:      	movss	xmm8, dword ptr [rcx + r12 + 0xcc]
    1044:      	addps	xmm0, xmm0
    1047:      	movss	xmm9, dword ptr [rcx + r15 + 0xcc]
    1051:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
    1055:      	movss	xmm10, dword ptr [rcx + rbx + 0xcc]
    105f:      	addps	xmm7, xmm7
    1062:      	movss	xmm8, dword ptr [rcx + r14 + 0xcc]
    106c:      	unpcklps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0],xmm8[1],xmm10[1]
    1070:      	movlhps	xmm8, xmm9              # xmm8 = xmm8[0],xmm9[0]
    1074:      	movaps	xmm10, xmm8
    1078:      	movaps	xmm9, xmm8
    107c:      	mulps	xmm8, xmm7
    1080:      	addps	xmm8, xmm6
    1084:      	mulps	xmm9, xmm0
    1088:      	addps	xmm9, xmm5
    108c:      	mulps	xmm6, xmm4
    108f:      	mulps	xmm5, xmm3
    1092:      	subps	xmm6, xmm5
    1095:      	addps	xmm6, xmm6
    1098:      	mulps	xmm10, xmm6
    109c:      	movaps	xmm5, xmm3
    109f:      	mulps	xmm3, xmm6
    10a2:      	mulps	xmm6, xmm4
    10a5:      	addps	xmm10, xmm1
    10a9:      	mulps	xmm4, xmm7
    10ac:      	mulps	xmm5, xmm0
    10af:      	subps	xmm4, xmm5
    10b2:      	addps	xmm4, xmm10
    10b6:      	mulps	xmm7, xmm2
    10b9:      	subps	xmm3, xmm7
    10bc:      	addps	xmm3, xmm9
    10c0:      	mulps	xmm0, xmm2
    10c3:      	subps	xmm0, xmm6
    10c6:      	addps	xmm0, xmm8
    10ca:      	movss	dword ptr [rdx + rsi + 0x30], xmm4
    10d0:      	movss	dword ptr [rdx + rsi + 0x34], xmm3
    10d6:      	movaps	xmm1, xmm3
    10d9:      	shufps	xmm1, xmm4, 0x11        # xmm1 = xmm1[1,0],xmm4[1,0]
    10dd:      	shufps	xmm1, xmm4, 0xe2        # xmm1 = xmm1[2,0],xmm4[2,3]
    10e1:      	movlps	qword ptr [rdx + r11 + 0x30], xmm1
    10e7:      	movaps	xmm1, xmm4
    10ea:      	unpckhps	xmm1, xmm3              # xmm1 = xmm1[2],xmm3[2],xmm1[3],xmm3[3]
    10ed:      	movlps	qword ptr [rdx + r10 + 0x30], xmm1
    10f3:      	shufps	xmm3, xmm4, 0xff        # xmm3 = xmm3[3,3],xmm4[3,3]
    10f7:      	shufps	xmm3, xmm4, 0xe2        # xmm3 = xmm3[2,0],xmm4[2,3]
    10fb:      	movlps	qword ptr [rdx + rdi + 0x30], xmm3
    1100:      	movss	dword ptr [rdx + rsi + 0x38], xmm0
    1106:      	movss	xmm1, dword ptr [rcx + r12 + 0x50]
    110d:      	movss	xmm2, dword ptr [rcx + r12 + 0x54]
    1114:      	movss	xmm4, dword ptr [rcx + r12 + 0x58]
    111b:      	movss	xmm6, dword ptr [rcx + r12 + 0xd0]
    1125:      	movss	xmm8, dword ptr [rcx + r15 + 0x50]
    112c:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
    1130:      	movss	xmm5, dword ptr [rcx + r15 + 0x54]
    1137:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
    113a:      	movss	xmm3, dword ptr [rcx + r15 + 0x58]
    1141:      	movss	xmm1, dword ptr [rcx + r15 + 0xd0]
    114b:      	movss	xmm7, dword ptr [rcx + rbx + 0x50]
    1151:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
    1154:      	movss	xmm4, dword ptr [rcx + rbx + 0x54]
    115a:      	movss	xmm9, dword ptr [rcx + rbx + 0x58]
    1161:      	movss	xmm10, dword ptr [rcx + rbx + 0xd0]
    116b:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
    116e:      	movss	xmm2, dword ptr [rcx + r14 + 0x50]
    1175:      	unpcklps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0],xmm2[1],xmm7[1]
    1178:      	movss	xmm6, dword ptr [rcx + r14 + 0x54]
    117f:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
    1182:      	movss	xmm7, dword ptr [rcx + r14 + 0x58]
    1189:      	unpcklps	xmm7, xmm9              # xmm7 = xmm7[0],xmm9[0],xmm7[1],xmm9[1]
    118d:      	movss	xmm4, dword ptr [rcx + r14 + 0xd0]
    1197:      	movlhps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0]
    119b:      	unpcklps	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0],xmm4[1],xmm10[1]
    119f:      	movss	xmm8, dword ptr [rcx + r12 + 0xd4]
    11a9:      	movss	xmm9, dword ptr [rcx + r15 + 0xd4]
    11b3:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
    11b6:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
    11ba:      	movss	xmm8, dword ptr [rcx + rbx + 0xd4]
    11c4:      	movss	xmm5, dword ptr [rcx + r14 + 0xd4]
    11ce:      	movlhps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
    11d1:      	unpcklps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0],xmm5[1],xmm8[1]
    11d5:      	movss	xmm3, dword ptr [rcx + r12 + 0xd8]
    11df:      	movss	xmm8, dword ptr [rcx + r15 + 0xd8]
    11e9:      	movlhps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0]
    11ec:      	unpcklps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0],xmm8[1],xmm3[1]
    11f0:      	movss	xmm3, dword ptr [rcx + rbx + 0xd8]
    11f9:      	movss	xmm1, dword ptr [rcx + r14 + 0xd8]
    1203:      	movlhps	xmm5, xmm9              # xmm5 = xmm5[0],xmm9[0]
    1207:      	unpcklps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0],xmm1[1],xmm3[1]
    120a:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
    120e:      	movaps	xmm3, xmm2
    1211:      	mulps	xmm3, xmm1
    1214:      	movaps	xmm12, xmm7
    1218:      	mulps	xmm12, xmm4
    121c:      	movaps	xmm8, xmm6
    1220:      	mulps	xmm8, xmm4
    1224:      	movaps	xmm10, xmm2
    1228:      	mulps	xmm10, xmm5
    122c:      	movss	xmm9, dword ptr [rcx + r12 + 0xdc]
    1236:      	movss	xmm11, dword ptr [rcx + r15 + 0xdc]
    1240:      	unpcklps	xmm11, xmm9             # xmm11 = xmm11[0],xmm9[0],xmm11[1],xmm9[1]
    1244:      	movss	xmm13, dword ptr [rcx + rbx + 0xdc]
    124e:      	movss	xmm9, dword ptr [rcx + r14 + 0xdc]
    1258:      	subps	xmm8, xmm10
    125c:      	unpcklps	xmm9, xmm13             # xmm9 = xmm9[0],xmm13[0],xmm9[1],xmm13[1]
    1260:      	movlhps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0]
    1264:      	movaps	xmm11, xmm9
    1268:      	addps	xmm8, xmm8
    126c:      	movaps	xmm10, xmm9
    1270:      	mulps	xmm9, xmm8
    1274:      	addps	xmm9, xmm7
    1278:      	subps	xmm3, xmm12
    127c:      	addps	xmm3, xmm3
    127f:      	mulps	xmm10, xmm3
    1283:      	mulps	xmm7, xmm5
    1286:      	addps	xmm10, xmm6
    128a:      	mulps	xmm6, xmm1
    128d:      	subps	xmm7, xmm6
    1290:      	addps	xmm7, xmm7
    1293:      	mulps	xmm11, xmm7
    1297:      	movaps	xmm6, xmm1
    129a:      	mulps	xmm1, xmm7
    129d:      	mulps	xmm7, xmm5
    12a0:      	mulps	xmm5, xmm8
    12a4:      	addps	xmm11, xmm2
    12a8:      	mulps	xmm6, xmm3
    12ab:      	subps	xmm5, xmm6
    12ae:      	mulps	xmm8, xmm4
    12b2:      	addps	xmm5, xmm11
    12b6:      	subps	xmm1, xmm8
    12ba:      	mulps	xmm3, xmm4
    12bd:      	subps	xmm3, xmm7
    12c0:      	addps	xmm1, xmm10
    12c4:      	addps	xmm3, xmm9
    12c8:      	movss	dword ptr [rdx + rsi + 0x3c], xmm5
    12ce:      	movaps	xmm2, xmm5
    12d1:      	shufps	xmm2, xmm0, 0x11        # xmm2 = xmm2[1,0],xmm0[1,0]
    12d5:      	shufps	xmm2, xmm0, 0xe2        # xmm2 = xmm2[2,0],xmm0[2,3]
    12d9:      	movaps	xmm4, xmm0
    12dc:      	unpckhps	xmm4, xmm5              # xmm4 = xmm4[2],xmm5[2],xmm4[3],xmm5[3]
    12df:      	movlps	qword ptr [rdx + r11 + 0x38], xmm2
    12e5:      	movlps	qword ptr [rdx + r10 + 0x38], xmm4
    12eb:      	shufps	xmm5, xmm0, 0xff        # xmm5 = xmm5[3,3],xmm0[3,3]
    12ef:      	shufps	xmm5, xmm0, 0xe2        # xmm5 = xmm5[2,0],xmm0[2,3]
    12f3:      	movlps	qword ptr [rdx + rdi + 0x38], xmm5
    12f8:      	movss	dword ptr [rdx + rsi + 0x40], xmm1
    12fe:      	movaps	xmm0, xmm3
    1301:      	shufps	xmm0, xmm1, 0x11        # xmm0 = xmm0[1,0],xmm1[1,0]
    1305:      	movss	dword ptr [rdx + rsi + 0x44], xmm3
    130b:      	shufps	xmm0, xmm1, 0xe2        # xmm0 = xmm0[2,0],xmm1[2,3]
    130f:      	movaps	xmm2, xmm1
    1312:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
    1315:      	movlps	qword ptr [rdx + r11 + 0x40], xmm0
    131b:      	movlps	qword ptr [rdx + r10 + 0x40], xmm2
    1321:      	shufps	xmm3, xmm1, 0xff        # xmm3 = xmm3[3,3],xmm1[3,3]
    1325:      	shufps	xmm3, xmm1, 0xe2        # xmm3 = xmm3[2,0],xmm1[2,3]
    1329:      	movlps	qword ptr [rdx + rdi + 0x40], xmm3
    132e:      	movss	xmm0, dword ptr [rcx + r12 + 0x60]
    1335:      	movss	xmm1, dword ptr [rcx + r12 + 0x64]
    133c:      	movss	xmm2, dword ptr [rcx + r12 + 0x68]
    1343:      	movss	xmm5, dword ptr [rcx + r12 + 0xe0]
    134d:      	movss	xmm7, dword ptr [rcx + r15 + 0x60]
    1354:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
    1357:      	movss	xmm4, dword ptr [rcx + r15 + 0x64]
    135e:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
    1361:      	movss	xmm3, dword ptr [rcx + r15 + 0x68]
    1368:      	movss	xmm0, dword ptr [rcx + r15 + 0xe0]
    1372:      	movss	xmm6, dword ptr [rcx + rbx + 0x60]
    1378:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
    137b:      	movss	xmm2, dword ptr [rcx + rbx + 0x64]
    1381:      	movss	xmm8, dword ptr [rcx + rbx + 0x68]
    1388:      	movss	xmm9, dword ptr [rcx + rbx + 0xe0]
    1392:      	unpcklps	xmm0, xmm5              # xmm0 = xmm0[0],xmm5[0],xmm0[1],xmm5[1]
    1395:      	movss	xmm1, dword ptr [rcx + r14 + 0x60]
    139c:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
    139f:      	movss	xmm5, dword ptr [rcx + r14 + 0x64]
    13a6:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
    13a9:      	movss	xmm6, dword ptr [rcx + r14 + 0x68]
    13b0:      	unpcklps	xmm6, xmm8              # xmm6 = xmm6[0],xmm8[0],xmm6[1],xmm8[1]
    13b4:      	movss	xmm2, dword ptr [rcx + r14 + 0xe0]
    13be:      	movlhps	xmm1, xmm7              # xmm1 = xmm1[0],xmm7[0]
    13c1:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
    13c5:      	movss	xmm7, dword ptr [rcx + r12 + 0xe4]
    13cf:      	movss	xmm8, dword ptr [rcx + r15 + 0xe4]
    13d9:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
    13dc:      	unpcklps	xmm8, xmm7              # xmm8 = xmm8[0],xmm7[0],xmm8[1],xmm7[1]
    13e0:      	movss	xmm7, dword ptr [rcx + rbx + 0xe4]
    13e9:      	movss	xmm4, dword ptr [rcx + r14 + 0xe4]
    13f3:      	movlhps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0]
    13f6:      	unpcklps	xmm4, xmm7              # xmm4 = xmm4[0],xmm7[0],xmm4[1],xmm7[1]
    13f9:      	movss	xmm3, dword ptr [rcx + r12 + 0xe8]
    1403:      	movss	xmm7, dword ptr [rcx + r15 + 0xe8]
    140d:      	movlhps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0]
    1410:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
    1413:      	movss	xmm0, dword ptr [rcx + rbx + 0xe8]
    141c:      	movss	xmm3, dword ptr [rcx + r14 + 0xe8]
    1426:      	movlhps	xmm4, xmm8              # xmm4 = xmm4[0],xmm8[0]
    142a:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
    142d:      	movlhps	xmm3, xmm7              # xmm3 = xmm3[0],xmm7[0]
    1430:      	movaps	xmm0, xmm1
    1433:      	mulps	xmm0, xmm3
    1436:      	movaps	xmm11, xmm6
    143a:      	mulps	xmm11, xmm2
    143e:      	movaps	xmm7, xmm5
    1441:      	mulps	xmm7, xmm2
    1444:      	movaps	xmm9, xmm1
    1448:      	mulps	xmm9, xmm4
    144c:      	movss	xmm8, dword ptr [rcx + r12 + 0xec]
    1456:      	movss	xmm10, dword ptr [rcx + r15 + 0xec]
    1460:      	unpcklps	xmm10, xmm8             # xmm10 = xmm10[0],xmm8[0],xmm10[1],xmm8[1]
    1464:      	movss	xmm12, dword ptr [rcx + rbx + 0xec]
    146e:      	movss	xmm8, dword ptr [rcx + r14 + 0xec]
    1478:      	subps	xmm7, xmm9
    147c:      	unpcklps	xmm8, xmm12             # xmm8 = xmm8[0],xmm12[0],xmm8[1],xmm12[1]
    1480:      	movlhps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0]
    1484:      	movaps	xmm10, xmm8
    1488:      	addps	xmm7, xmm7
    148b:      	movaps	xmm9, xmm8
    148f:      	mulps	xmm8, xmm7
    1493:      	addps	xmm8, xmm6
    1497:      	subps	xmm0, xmm11
    149b:      	addps	xmm0, xmm0
    149e:      	mulps	xmm9, xmm0
    14a2:      	mulps	xmm6, xmm4
    14a5:      	addps	xmm9, xmm5
    14a9:      	mulps	xmm5, xmm3
    14ac:      	subps	xmm6, xmm5
    14af:      	addps	xmm6, xmm6
    14b2:      	mulps	xmm10, xmm6
    14b6:      	movaps	xmm5, xmm3
    14b9:      	mulps	xmm3, xmm6
    14bc:      	mulps	xmm6, xmm4
    14bf:      	mulps	xmm4, xmm7
    14c2:      	addps	xmm10, xmm1
    14c6:      	mulps	xmm5, xmm0
    14c9:      	subps	xmm4, xmm5
    14cc:      	mulps	xmm7, xmm2
    14cf:      	addps	xmm4, xmm10
    14d3:      	subps	xmm3, xmm7
    14d6:      	mulps	xmm0, xmm2
    14d9:      	subps	xmm0, xmm6
    14dc:      	addps	xmm3, xmm9
    14e0:      	addps	xmm0, xmm8
    14e4:      	movss	dword ptr [rdx + rsi + 0x48], xmm4
    14ea:      	movss	dword ptr [rdx + rsi + 0x4c], xmm3
    14f0:      	movaps	xmm1, xmm3
    14f3:      	shufps	xmm1, xmm4, 0x11        # xmm1 = xmm1[1,0],xmm4[1,0]
    14f7:      	shufps	xmm1, xmm4, 0xe2        # xmm1 = xmm1[2,0],xmm4[2,3]
    14fb:      	movaps	xmm2, xmm4
    14fe:      	movlps	qword ptr [rdx + r11 + 0x48], xmm1
    1504:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
    1507:      	shufps	xmm3, xmm4, 0xff        # xmm3 = xmm3[3,3],xmm4[3,3]
    150b:      	shufps	xmm3, xmm4, 0xe2        # xmm3 = xmm3[2,0],xmm4[2,3]
    150f:      	movlps	qword ptr [rdx + r10 + 0x48], xmm2
    1515:      	movlps	qword ptr [rdx + rdi + 0x48], xmm3
    151a:      	movss	dword ptr [rdx + rsi + 0x50], xmm0
    1520:      	movss	xmm1, dword ptr [rcx + r12 + 0x70]
    1527:      	movss	xmm2, dword ptr [rcx + r12 + 0x74]
    152e:      	movss	xmm4, dword ptr [rcx + r12 + 0x78]
    1535:      	movss	xmm6, dword ptr [rcx + r12 + 0xf0]
    153f:      	movss	xmm8, dword ptr [rcx + r15 + 0x70]
    1546:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
    154a:      	movss	xmm5, dword ptr [rcx + r15 + 0x74]
    1551:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
    1554:      	movss	xmm3, dword ptr [rcx + r15 + 0x78]
    155b:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
    155e:      	movss	xmm1, dword ptr [rcx + r15 + 0xf0]
    1568:      	movss	xmm4, dword ptr [rcx + rbx + 0x70]
    156e:      	movss	xmm7, dword ptr [rcx + rbx + 0x74]
    1574:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
    1577:      	movss	xmm9, dword ptr [rcx + rbx + 0x78]
    157e:      	movss	xmm10, dword ptr [rcx + rbx + 0xf0]
    1588:      	movss	xmm2, dword ptr [rcx + r14 + 0x70]
    158f:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
    1592:      	movss	xmm6, dword ptr [rcx + r14 + 0x74]
    1599:      	unpcklps	xmm6, xmm7              # xmm6 = xmm6[0],xmm7[0],xmm6[1],xmm7[1]
    159c:      	movss	xmm7, dword ptr [rcx + r14 + 0x78]
    15a3:      	movlhps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0]
    15a7:      	unpcklps	xmm7, xmm9              # xmm7 = xmm7[0],xmm9[0],xmm7[1],xmm9[1]
    15ab:      	movss	xmm4, dword ptr [rcx + r14 + 0xf0]
    15b5:      	unpcklps	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0],xmm4[1],xmm10[1]
    15b9:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
    15bc:      	movss	xmm5, dword ptr [rcx + r12 + 0xf4]
    15c6:      	movss	xmm8, dword ptr [rcx + r15 + 0xf4]
    15d0:      	unpcklps	xmm8, xmm5              # xmm8 = xmm8[0],xmm5[0],xmm8[1],xmm5[1]
    15d4:      	movlhps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
    15d7:      	movss	xmm3, dword ptr [rcx + rbx + 0xf4]
    15e0:      	movss	xmm5, dword ptr [rcx + r14 + 0xf4]
    15ea:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
    15ed:      	movlhps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0]
    15f0:      	movss	xmm1, dword ptr [rcx + r12 + 0xf8]
    15fa:      	movss	xmm3, dword ptr [rcx + r15 + 0xf8]
    1604:      	unpcklps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0],xmm3[1],xmm1[1]
    1607:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
    160b:      	movss	xmm8, dword ptr [rcx + rbx + 0xf8]
    1615:      	movss	xmm1, dword ptr [rcx + r14 + 0xf8]
    161f:      	unpcklps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0],xmm1[1],xmm8[1]
    1623:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
    1626:      	movaps	xmm3, xmm2
    1629:      	mulps	xmm3, xmm1
    162c:      	movaps	xmm9, xmm7
    1630:      	mulps	xmm9, xmm4
    1634:      	movaps	xmm8, xmm6
    1638:      	mulps	xmm8, xmm4
    163c:      	movaps	xmm10, xmm2
    1640:      	subps	xmm3, xmm9
    1644:      	mulps	xmm10, xmm5
    1648:      	subps	xmm8, xmm10
    164c:      	movss	xmm9, dword ptr [rcx + r12 + 0xfc]
    1656:      	addps	xmm3, xmm3
    1659:      	movss	xmm10, dword ptr [rcx + r15 + 0xfc]
    1663:      	unpcklps	xmm10, xmm9             # xmm10 = xmm10[0],xmm9[0],xmm10[1],xmm9[1]
    1667:      	movss	xmm11, dword ptr [rcx + rbx + 0xfc]
    1671:      	addps	xmm8, xmm8
    1675:      	movss	xmm9, dword ptr [rcx + r14 + 0xfc]
    167f:      	unpcklps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0],xmm9[1],xmm11[1]
    1683:      	movlhps	xmm9, xmm10             # xmm9 = xmm9[0],xmm10[0]
    1687:      	movaps	xmm11, xmm9
    168b:      	movaps	xmm10, xmm9
    168f:      	mulps	xmm9, xmm8
    1693:      	addps	xmm9, xmm7
    1697:      	mulps	xmm10, xmm3
    169b:      	addps	xmm10, xmm6
    169f:      	mulps	xmm7, xmm5
    16a2:      	mulps	xmm6, xmm1
    16a5:      	subps	xmm7, xmm6
    16a8:      	addps	xmm7, xmm7
    16ab:      	mulps	xmm11, xmm7
    16af:      	movaps	xmm6, xmm1
    16b2:      	mulps	xmm1, xmm7
    16b5:      	mulps	xmm7, xmm5
    16b8:      	addps	xmm11, xmm2
    16bc:      	mulps	xmm5, xmm8
    16c0:      	mulps	xmm6, xmm3
    16c3:      	subps	xmm5, xmm6
    16c6:      	addps	xmm5, xmm11
    16ca:      	mulps	xmm8, xmm4
    16ce:      	subps	xmm1, xmm8
    16d2:      	addps	xmm1, xmm10
    16d6:      	mulps	xmm3, xmm4
    16d9:      	subps	xmm3, xmm7
    16dc:      	addps	xmm3, xmm9
    16e0:      	movss	dword ptr [rdx + rsi + 0x54], xmm5
    16e6:      	movaps	xmm2, xmm5
    16e9:      	shufps	xmm2, xmm0, 0x11        # xmm2 = xmm2[1,0],xmm0[1,0]
    16ed:      	shufps	xmm2, xmm0, 0xe2        # xmm2 = xmm2[2,0],xmm0[2,3]
    16f1:      	movlps	qword ptr [rdx + r11 + 0x50], xmm2
    16f7:      	movaps	xmm2, xmm0
    16fa:      	unpckhps	xmm2, xmm5              # xmm2 = xmm2[2],xmm5[2],xmm2[3],xmm5[3]
    16fd:      	shufps	xmm5, xmm0, 0xff        # xmm5 = xmm5[3,3],xmm0[3,3]
    1701:      	movlps	qword ptr [rdx + r10 + 0x50], xmm2
    1707:      	shufps	xmm5, xmm0, 0xe2        # xmm5 = xmm5[2,0],xmm0[2,3]
    170b:      	movlps	qword ptr [rdx + rdi + 0x50], xmm5
    1710:      	movss	dword ptr [rdx + rsi + 0x58], xmm1
    1716:      	movss	dword ptr [rdx + rsi + 0x5c], xmm3
    171c:      	movaps	xmm0, xmm3
    171f:      	shufps	xmm0, xmm1, 0x11        # xmm0 = xmm0[1,0],xmm1[1,0]
    1723:      	shufps	xmm0, xmm1, 0xe2        # xmm0 = xmm0[2,0],xmm1[2,3]
    1727:      	movlps	qword ptr [rdx + r11 + 0x58], xmm0
    172d:      	movaps	xmm0, xmm1
    1730:      	unpckhps	xmm0, xmm3              # xmm0 = xmm0[2],xmm3[2],xmm0[3],xmm3[3]
    1733:      	shufps	xmm3, xmm1, 0xff        # xmm3 = xmm3[3,3],xmm1[3,3]
    1737:      	movlps	qword ptr [rdx + r10 + 0x58], xmm0
    173d:      	shufps	xmm3, xmm1, 0xe2        # xmm3 = xmm3[2,0],xmm1[2,3]
    1741:      	movlps	qword ptr [rdx + rdi + 0x58], xmm3
    1746:      	add	r9, 0x4
    174a:      	cmp	r9, rax
    174d:      	jne	0x6a0 <mag_rotateSSE2_Quatf8_independent+0x6a0>
    1753:      	cmp	r8, rax
    1756:      	je	0x652 <mag_rotateSSE2_Quatf8_independent+0x652>
    175c:      	jmp	0x75 <mag_rotateSSE2_Quatf8_independent+0x75>

0000000000000000 <dex_rotate_Quatf_independent>:
       0:      	sub	rsp, 0x78
       4:      	movaps	xmmword ptr [rsp + 0x60], xmm12
       a:      	movaps	xmmword ptr [rsp + 0x50], xmm11
      10:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      16:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      1c:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      22:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      27:      	movaps	xmmword ptr [rsp], xmm6
      2b:      	test	r8, r8
      2e:      	je	0x16a <dex_rotate_Quatf_independent+0x16a>
      34:      	mov	eax, 0x8
      39:      	movss	xmm0, dword ptr [rip]   # 0x41 <dex_rotate_Quatf_independent+0x41>
		000000000000003d:  IMAGE_REL_AMD64_REL32	__real@bf800000
      41:      	nop	word ptr cs:[rax + rax]
      50:      	movss	xmm6, dword ptr [rcx + 2*rax]
      55:      	movss	xmm5, dword ptr [rcx + 2*rax - 0x10]
      5b:      	movsd	xmm3, qword ptr [rcx + 2*rax + 0x4]
      61:      	movss	xmm2, dword ptr [rcx + 2*rax]
      66:      	shufps	xmm2, xmm3, 0x4c        # xmm2 = xmm2[0,3],xmm3[0,1]
      6a:      	movaps	xmm8, xmm2
      6e:      	shufps	xmm8, xmm2, 0x78        # xmm8 = xmm8[0,2],xmm2[3,1]
      73:      	movss	xmm10, dword ptr [rcx + 2*rax + 0xc]
      7a:      	movaps	xmm1, xmm10
      7e:      	addss	xmm1, xmm10
      83:      	mulss	xmm10, xmm1
      88:      	addss	xmm10, xmm0
      8d:      	movaps	xmm9, xmm5
      91:      	mulss	xmm9, xmm10
      96:      	movsd	xmm7, qword ptr [rcx + 2*rax - 0xc]
      9c:      	movaps	xmm11, xmm5
      a0:      	movlhps	xmm11, xmm7             # xmm11 = xmm11[0],xmm7[0]
      a4:      	movaps	xmm4, xmm11
      a8:      	shufps	xmm4, xmm7, 0xd8        # xmm4 = xmm4[0,2],xmm7[1,3]
      ac:      	movss	xmm12, dword ptr [rcx + 2*rax - 0x4]
      b3:      	shufps	xmm12, xmm7, 0xd4       # xmm12 = xmm12[0,1],xmm7[1,3]
      b8:      	shufps	xmm11, xmm12, 0x28      # xmm11 = xmm11[0,2],xmm12[2,0]
      bd:      	mulps	xmm11, xmm8
      c1:      	movaps	xmm8, xmm11
      c5:      	unpckhpd	xmm8, xmm11             # xmm8 = xmm8[1],xmm11[1]
      ca:      	addps	xmm8, xmm11
      ce:      	movaps	xmm11, xmm8
      d2:      	shufps	xmm11, xmm8, 0x55       # xmm11 = xmm11[1,1],xmm8[1,1]
      d7:      	addss	xmm11, xmm8
      dc:      	addss	xmm11, xmm11
      e1:      	movaps	xmm8, xmm6
      e5:      	mulss	xmm8, xmm11
      ea:      	shufps	xmm10, xmm10, 0x0       # xmm10 = xmm10[0,0,0,0]
      ef:      	mulps	xmm10, xmm7
      f3:      	movlhps	xmm9, xmm10             # xmm9 = xmm9[0],xmm10[0]
      f7:      	shufps	xmm9, xmm10, 0xd8       # xmm9 = xmm9[0,2],xmm10[1,3]
      fc:      	shufps	xmm11, xmm11, 0x0       # xmm11 = xmm11[0,0,0,0]
     101:      	mulps	xmm11, xmm3
     105:      	movlhps	xmm8, xmm11             # xmm8 = xmm8[0],xmm11[0]
     109:      	shufps	xmm8, xmm11, 0xd8       # xmm8 = xmm8[0,2],xmm11[1,3]
     10e:      	addps	xmm8, xmm9
     112:      	shufps	xmm6, xmm3, 0x30        # xmm6 = xmm6[0,0],xmm3[3,0]
     116:      	shufps	xmm3, xmm6, 0x84        # xmm3 = xmm3[0,1],xmm6[0,2]
     11a:      	shufps	xmm5, xmm7, 0x30        # xmm5 = xmm5[0,0],xmm7[3,0]
     11e:      	shufps	xmm7, xmm5, 0x84        # xmm7 = xmm7[0,1],xmm5[0,2]
     122:      	shufps	xmm2, xmm2, 0x63        # xmm2 = xmm2[3,0,2,1]
     126:      	mulps	xmm2, xmm7
     129:      	shufps	xmm4, xmm4, 0xd2        # xmm4 = xmm4[2,0,1,3]
     12d:      	mulps	xmm4, xmm3
     130:      	subps	xmm4, xmm2
     133:      	movaps	xmm2, xmm1
     136:      	mulss	xmm2, xmm4
     13a:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     13e:      	shufps	xmm4, xmm4, 0xe9        # xmm4 = xmm4[1,2,2,3]
     142:      	mulps	xmm4, xmm1
     145:      	movlhps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0]
     148:      	shufps	xmm2, xmm4, 0xd8        # xmm2 = xmm2[0,2],xmm4[1,3]
     14c:      	addps	xmm2, xmm8
     150:      	movlps	qword ptr [rdx + rax - 0x8], xmm2
     155:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     158:      	movss	dword ptr [rdx + rax], xmm2
     15d:      	add	rax, 0x10
     161:      	dec	r8
     164:      	jne	0x50 <dex_rotate_Quatf_independent+0x50>
     16a:      	movaps	xmm6, xmmword ptr [rsp]
     16e:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     173:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     179:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     17f:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     185:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     18b:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     191:      	add	rsp, 0x78
     195:      	ret

0000000000000000 <mag_rotate_Quatf_independent>:
       0:      	sub	rsp, 0x68
       4:      	movaps	xmmword ptr [rsp + 0x50], xmm11
       a:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      10:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      16:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      1c:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      21:      	movaps	xmmword ptr [rsp], xmm6
      25:      	test	r8, r8
      28:      	je	0x13a <mag_rotate_Quatf_independent+0x13a>
      2e:      	cmp	r8, 0x4
      32:      	jb	0x58 <mag_rotate_Quatf_independent+0x58>
      34:      	mov	rax, r8
      37:      	shl	rax, 0x5
      3b:      	add	rax, rcx
      3e:      	cmp	rdx, rax
      41:      	jae	0x160 <mag_rotate_Quatf_independent+0x160>
      47:      	lea	rax, [r8 + 2*r8]
      4b:      	lea	rax, [rdx + 4*rax]
      4f:      	cmp	rcx, rax
      52:      	jae	0x160 <mag_rotate_Quatf_independent+0x160>
      58:      	xor	eax, eax
      5a:      	mov	r9, rax
      5d:      	shl	r9, 0x5
      61:      	add	rcx, r9
      64:      	add	rcx, 0x1c
      68:      	lea	r9, [rax + 2*rax]
      6c:      	lea	rdx, [rdx + 4*r9]
      70:      	add	rdx, 0x8
      74:      	sub	r8, rax
      77:      	nop	word ptr [rax + rax]
      80:      	movss	xmm4, dword ptr [rcx - 0x14]
      85:      	movss	xmm2, dword ptr [rcx - 0xc]
      8a:      	movss	xmm0, dword ptr [rcx]
      8e:      	movsd	xmm3, qword ptr [rcx - 0x8]
      93:      	movsd	xmm6, qword ptr [rcx - 0x1c]
      98:      	movsd	xmm7, qword ptr [rcx - 0x18]
      9d:      	movaps	xmm1, xmm6
      a0:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
      a4:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
      a8:      	movaps	xmm5, xmm2
      ab:      	mulps	xmm1, xmm3
      ae:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
      b2:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
      b6:      	mulps	xmm7, xmm5
      b9:      	subps	xmm1, xmm7
      bc:      	addps	xmm1, xmm1
      bf:      	movaps	xmm7, xmm0
      c2:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
      c5:      	movaps	xmm8, xmm6
      c9:      	mulps	xmm7, xmm1
      cc:      	addps	xmm7, xmm6
      cf:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
      d3:      	mulss	xmm6, xmm2
      d7:      	mulss	xmm8, xmm3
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
     129:      	add	rcx, 0x20
     12d:      	add	rdx, 0xc
     131:      	dec	r8
     134:      	jne	0x80 <mag_rotate_Quatf_independent+0x80>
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
     167:      	lea	r9, [rcx + 0x7c]
     16b:      	mov	r10, rax
     16e:      	mov	r11, rdx
     171:      	nop	word ptr cs:[rax + rax]
     180:      	movss	xmm0, dword ptr [r9 - 0x1c]
     186:      	movss	xmm4, dword ptr [r9 - 0x3c]
     18c:      	movss	xmm2, dword ptr [r9 - 0x5c]
     192:      	unpcklps	xmm4, xmm0              # xmm4 = xmm4[0],xmm0[0],xmm4[1],xmm0[1]
     195:      	movss	xmm1, dword ptr [r9 - 0x7c]
     19b:      	movss	xmm3, dword ptr [r9 - 0x78]
     1a1:      	movss	xmm5, dword ptr [r9 - 0x74]
     1a7:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
     1aa:      	movss	xmm2, dword ptr [r9 - 0x6c]
     1b0:      	movss	xmm0, dword ptr [r9 - 0x18]
     1b6:      	movss	xmm6, dword ptr [r9 - 0x38]
     1bc:      	unpcklps	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
     1bf:      	movss	xmm0, dword ptr [r9 - 0x58]
     1c5:      	movss	xmm7, dword ptr [r9 - 0x14]
     1cb:      	movss	xmm8, dword ptr [r9 - 0x34]
     1d1:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
     1d4:      	unpcklps	xmm8, xmm7              # xmm8 = xmm8[0],xmm7[0],xmm8[1],xmm7[1]
     1d8:      	movss	xmm0, dword ptr [r9 - 0x54]
     1de:      	unpcklps	xmm5, xmm0              # xmm5 = xmm5[0],xmm0[0],xmm5[1],xmm0[1]
     1e1:      	movlhps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0]
     1e4:      	movss	xmm0, dword ptr [r9 - 0x8]
     1ea:      	movss	xmm4, dword ptr [r9 - 0x28]
     1f0:      	unpcklps	xmm4, xmm0              # xmm4 = xmm4[0],xmm0[0],xmm4[1],xmm0[1]
     1f3:      	movlhps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     1f6:      	movss	xmm6, dword ptr [r9 - 0x48]
     1fc:      	movss	xmm0, dword ptr [r9 - 0x68]
     202:      	unpcklps	xmm0, xmm6              # xmm0 = xmm0[0],xmm6[0],xmm0[1],xmm6[1]
     205:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     209:      	movss	xmm6, dword ptr [r9 - 0x4]
     20f:      	movss	xmm7, dword ptr [r9 - 0x24]
     215:      	unpcklps	xmm7, xmm6              # xmm7 = xmm7[0],xmm6[0],xmm7[1],xmm6[1]
     218:      	movlhps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0]
     21b:      	movss	xmm6, dword ptr [r9 - 0x44]
     221:      	movss	xmm4, dword ptr [r9 - 0x64]
     227:      	unpcklps	xmm4, xmm6              # xmm4 = xmm4[0],xmm6[0],xmm4[1],xmm6[1]
     22a:      	movlhps	xmm4, xmm7              # xmm4 = xmm4[0],xmm7[0]
     22d:      	movss	xmm6, dword ptr [r9 - 0xc]
     233:      	movss	xmm7, dword ptr [r9 - 0x2c]
     239:      	unpcklps	xmm7, xmm6              # xmm7 = xmm7[0],xmm6[0],xmm7[1],xmm6[1]
     23c:      	movaps	xmm6, xmm1
     23f:      	movss	xmm8, dword ptr [r9 - 0x4c]
     245:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     249:      	movlhps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0]
     24c:      	mulps	xmm6, xmm4
     24f:      	movaps	xmm8, xmm5
     253:      	mulps	xmm8, xmm2
     257:      	movaps	xmm7, xmm3
     25a:      	mulps	xmm7, xmm2
     25d:      	movaps	xmm9, xmm1
     261:      	mulps	xmm9, xmm0
     265:      	movss	xmm10, dword ptr [r9]
     26a:      	subps	xmm6, xmm8
     26e:      	movss	xmm11, dword ptr [r9 - 0x20]
     274:      	unpcklps	xmm11, xmm10            # xmm11 = xmm11[0],xmm10[0],xmm11[1],xmm10[1]
     278:      	movss	xmm10, dword ptr [r9 - 0x40]
     27e:      	subps	xmm7, xmm9
     282:      	movss	xmm8, dword ptr [r9 - 0x60]
     288:      	unpcklps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0],xmm8[1],xmm10[1]
     28c:      	movlhps	xmm8, xmm11             # xmm8 = xmm8[0],xmm11[0]
     290:      	addps	xmm7, xmm7
     293:      	movaps	xmm9, xmm8
     297:      	mulps	xmm9, xmm7
     29b:      	addps	xmm9, xmm5
     29f:      	addps	xmm6, xmm6
     2a2:      	movaps	xmm10, xmm8
     2a6:      	mulps	xmm10, xmm6
     2aa:      	mulps	xmm5, xmm0
     2ad:      	addps	xmm10, xmm3
     2b1:      	mulps	xmm3, xmm4
     2b4:      	subps	xmm5, xmm3
     2b7:      	addps	xmm5, xmm5
     2ba:      	movaps	xmm3, xmm0
     2bd:      	mulps	xmm0, xmm7
     2c0:      	mulps	xmm7, xmm2
     2c3:      	mulps	xmm2, xmm6
     2c6:      	mulps	xmm3, xmm5
     2c9:      	subps	xmm2, xmm3
     2cc:      	mulps	xmm8, xmm5
     2d0:      	addps	xmm8, xmm1
     2d4:      	mulps	xmm5, xmm4
     2d7:      	addps	xmm2, xmm9
     2db:      	mulps	xmm6, xmm4
     2de:      	subps	xmm0, xmm6
     2e1:      	subps	xmm5, xmm7
     2e4:      	addps	xmm0, xmm8
     2e8:      	addps	xmm5, xmm10
     2ec:      	movaps	xmm1, xmm2
     2ef:      	movaps	xmm3, xmm5
     2f2:      	shufps	xmm1, xmm0, 0xd4        # xmm1 = xmm1[0,1],xmm0[1,3]
     2f6:      	movlhps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0]
     2f9:      	movaps	xmm4, xmm0
     2fc:      	unpckhpd	xmm4, xmm5              # xmm4 = xmm4[1],xmm5[1]
     300:      	shufps	xmm3, xmm1, 0x82        # xmm3 = xmm3[2,0],xmm1[0,2]
     304:      	shufps	xmm0, xmm5, 0xff        # xmm0 = xmm0[3,3],xmm5[3,3]
     308:      	shufps	xmm0, xmm2, 0xe9        # xmm0 = xmm0[1,2],xmm2[2,3]
     30c:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
     310:      	shufps	xmm2, xmm4, 0x82        # xmm2 = xmm2[2,0],xmm4[0,2]
     314:      	shufps	xmm0, xmm0, 0xd2        # xmm0 = xmm0[2,0,1,3]
     318:      	movups	xmmword ptr [r11], xmm3
     31c:      	movups	xmmword ptr [r11 + 0x10], xmm2
     321:      	movups	xmmword ptr [r11 + 0x20], xmm0
     326:      	sub	r9, -0x80
     32a:      	add	r11, 0x30
     32e:      	add	r10, -0x4
     332:      	jne	0x180 <mag_rotate_Quatf_independent+0x180>
     338:      	cmp	r8, rax
     33b:      	je	0x13a <mag_rotate_Quatf_independent+0x13a>
     341:      	jmp	0x5a <mag_rotate_Quatf_independent+0x5a>

0000000000000000 <dex_rotate_Quatf_dependent>:
       0:      	sub	rsp, 0x78
       4:      	movaps	xmmword ptr [rsp + 0x60], xmm12
       a:      	movaps	xmmword ptr [rsp + 0x50], xmm11
      10:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      16:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      1c:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      22:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      27:      	movaps	xmmword ptr [rsp], xmm6
      2b:      	test	r8, r8
      2e:      	je	0x169 <dex_rotate_Quatf_dependent+0x169>
      34:      	add	rcx, 0x1c
      38:      	movss	xmm6, dword ptr [rip]   # 0x40 <dex_rotate_Quatf_dependent+0x40>
		000000000000003c:  IMAGE_REL_AMD64_REL32	__real@3e800000
      40:      	movaps	xmm0, xmmword ptr [rip] # 0x47 <dex_rotate_Quatf_dependent+0x47>
		0000000000000043:  IMAGE_REL_AMD64_REL32	__xmm@0000000000000000000000003c800000
      47:      	movaps	xmm1, xmmword ptr [rip] # 0x4e <dex_rotate_Quatf_dependent+0x4e>
		000000000000004a:  IMAGE_REL_AMD64_REL32	__xmm@0000000000000000bf80000000000000
      4e:      	nop
      50:      	movss	xmm5, dword ptr [rcx - 0xc]
      55:      	movss	xmm2, dword ptr [rcx]
      59:      	movsd	xmm4, qword ptr [rcx - 0x8]
      5e:      	movss	xmm3, dword ptr [rcx - 0xc]
      63:      	shufps	xmm3, xmm4, 0x4c        # xmm3 = xmm3[0,3],xmm4[0,1]
      67:      	movaps	xmm8, xmm3
      6b:      	shufps	xmm8, xmm3, 0x78        # xmm8 = xmm8[0,2],xmm3[3,1]
      70:      	unpcklps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0],xmm6[1],xmm2[1]
      73:      	addss	xmm2, xmm2
      77:      	movaps	xmm7, xmm0
      7a:      	unpcklps	xmm7, xmm2              # xmm7 = xmm7[0],xmm2[0],xmm7[1],xmm2[1]
      7d:      	mulps	xmm7, xmm6
      80:      	movss	xmm6, dword ptr [rcx - 0x1c]
      85:      	movaps	xmm10, xmm1
      89:      	movss	xmm10, xmm6             # xmm10 = xmm6[0],xmm10[1,2,3]
      8e:      	addps	xmm10, xmm7
      92:      	movaps	xmm9, xmm10
      96:      	shufps	xmm9, xmm10, 0x55       # xmm9 = xmm9[1,1],xmm10[1,1]
      9b:      	movaps	xmm6, xmm10
      9f:      	mulps	xmm6, xmm9
      a3:      	movsd	xmm11, qword ptr [rcx - 0x18]
      a9:      	movlhps	xmm10, xmm11            # xmm10 = xmm10[0],xmm11[0]
      ad:      	movaps	xmm7, xmm10
      b1:      	shufps	xmm7, xmm11, 0xd8       # xmm7 = xmm7[0,2],xmm11[1,3]
      b6:      	movss	xmm12, dword ptr [rcx - 0x10]
      bc:      	shufps	xmm12, xmm11, 0xd4      # xmm12 = xmm12[0,1],xmm11[1,3]
      c1:      	shufps	xmm10, xmm12, 0x28      # xmm10 = xmm10[0,2],xmm12[2,0]
      c6:      	mulps	xmm10, xmm8
      ca:      	movaps	xmm8, xmm10
      ce:      	unpckhpd	xmm8, xmm10             # xmm8 = xmm8[1],xmm10[1]
      d3:      	addps	xmm8, xmm10
      d7:      	movaps	xmm10, xmm8
      db:      	shufps	xmm10, xmm8, 0x55       # xmm10 = xmm10[1,1],xmm8[1,1]
      e0:      	addss	xmm10, xmm8
      e5:      	addss	xmm10, xmm10
      ea:      	movaps	xmm8, xmm5
      ee:      	mulss	xmm8, xmm10
      f3:      	mulps	xmm9, xmm11
      f7:      	movlhps	xmm6, xmm9              # xmm6 = xmm6[0],xmm9[0]
      fb:      	shufps	xmm6, xmm9, 0xd8        # xmm6 = xmm6[0,2],xmm9[1,3]
     100:      	shufps	xmm10, xmm10, 0x0       # xmm10 = xmm10[0,0,0,0]
     105:      	mulps	xmm10, xmm4
     109:      	movlhps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0]
     10d:      	shufps	xmm8, xmm10, 0xd8       # xmm8 = xmm8[0,2],xmm10[1,3]
     112:      	addps	xmm8, xmm6
     116:      	shufps	xmm5, xmm4, 0x30        # xmm5 = xmm5[0,0],xmm4[3,0]
     11a:      	shufps	xmm4, xmm5, 0x84        # xmm4 = xmm4[0,1],xmm5[0,2]
     11e:      	movaps	xmm5, xmm7
     121:      	shufps	xmm5, xmm7, 0xc9        # xmm5 = xmm5[1,2],xmm7[0,3]
     125:      	shufps	xmm3, xmm3, 0x63        # xmm3 = xmm3[3,0,2,1]
     129:      	mulps	xmm3, xmm5
     12c:      	shufps	xmm7, xmm7, 0xd2        # xmm7 = xmm7[2,0,1,3]
     130:      	mulps	xmm7, xmm4
     133:      	subps	xmm7, xmm3
     136:      	movaps	xmm6, xmm2
     139:      	mulss	xmm6, xmm7
     13d:      	shufps	xmm2, xmm2, 0x0         # xmm2 = xmm2[0,0,0,0]
     141:      	shufps	xmm7, xmm7, 0xe9        # xmm7 = xmm7[1,2,2,3]
     145:      	mulps	xmm7, xmm2
     148:      	movlhps	xmm6, xmm7              # xmm6 = xmm6[0],xmm7[0]
     14b:      	shufps	xmm6, xmm7, 0xd8        # xmm6 = xmm6[0,2],xmm7[1,3]
     14f:      	addps	xmm6, xmm8
     153:      	add	rcx, 0x20
     157:      	dec	r8
     15a:      	jne	0x50 <dex_rotate_Quatf_dependent+0x50>
     160:      	movaps	xmm0, xmm6
     163:      	unpckhpd	xmm0, xmm6              # xmm0 = xmm0[1],xmm6[1]
     167:      	jmp	0x16f <dex_rotate_Quatf_dependent+0x16f>
     169:      	xorps	xmm6, xmm6
     16c:      	xorps	xmm0, xmm0
     16f:      	movlps	qword ptr [rdx], xmm6
     172:      	movss	dword ptr [rdx + 0x8], xmm0
     177:      	movaps	xmm6, xmmword ptr [rsp]
     17b:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     180:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     186:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     18c:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     192:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     198:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     19e:      	add	rsp, 0x78
     1a2:      	ret

0000000000000000 <mag_rotate_Quatf_dependent>:
       0:      	sub	rsp, 0x58
       4:      	movaps	xmmword ptr [rsp + 0x40], xmm10
       a:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      10:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      16:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      1b:      	movaps	xmmword ptr [rsp], xmm6
      1f:      	test	r8, r8
      22:      	je	0x10b <mag_rotate_Quatf_dependent+0x10b>
      28:      	add	rcx, 0x1c
      2c:      	movss	xmm0, dword ptr [rip]   # 0x34 <mag_rotate_Quatf_dependent+0x34>
		0000000000000030:  IMAGE_REL_AMD64_REL32	__real@3e800000
      34:      	movss	xmm4, dword ptr [rip]   # 0x3c <mag_rotate_Quatf_dependent+0x3c>
		0000000000000038:  IMAGE_REL_AMD64_REL32	__real@3c800000
      3c:      	nop	dword ptr [rax]
      40:      	movss	xmm8, dword ptr [rcx - 0x4]
      46:      	mulss	xmm0, xmm4
      4a:      	addss	xmm0, dword ptr [rcx - 0x1c]
      4f:      	movss	xmm2, dword ptr [rcx]
      53:      	movsd	xmm1, qword ptr [rcx - 0x18]
      58:      	movsd	xmm3, qword ptr [rcx - 0xc]
      5d:      	movaps	xmm5, xmm1
      60:      	shufps	xmm5, xmm1, 0x55        # xmm5 = xmm5[1,1],xmm1[1,1]
      64:      	movss	xmm9, dword ptr [rcx - 0x8]
      6a:      	mulss	xmm5, xmm9
      6f:      	movaps	xmm6, xmm1
      72:      	mulss	xmm6, xmm8
      77:      	subss	xmm5, xmm6
      7b:      	movaps	xmm7, xmm1
      7e:      	shufps	xmm7, xmm1, 0xe1        # xmm7 = xmm7[1,0],xmm1[2,3]
      82:      	movss	xmm7, xmm0              # xmm7 = xmm0[0],xmm7[1,2,3]
      86:      	movaps	xmm6, xmm3
      89:      	shufps	xmm6, xmm3, 0x0         # xmm6 = xmm6[0,0],xmm3[0,0]
      8d:      	movss	xmm6, xmm8              # xmm6 = xmm8[0],xmm6[1,2,3]
      92:      	mulps	xmm7, xmm6
      95:      	addss	xmm5, xmm5
      99:      	movaps	xmm10, xmm2
      9d:      	mulss	xmm10, xmm5
      a2:      	addss	xmm10, xmm0
      a7:      	shufps	xmm0, xmm1, 0xd4        # xmm0 = xmm0[0,1],xmm1[1,3]
      ab:      	shufps	xmm0, xmm1, 0xe2        # xmm0 = xmm0[2,0],xmm1[2,3]
      af:      	mulps	xmm0, xmm3
      b2:      	subps	xmm7, xmm0
      b5:      	addps	xmm7, xmm7
      b8:      	movaps	xmm0, xmm7
      bb:      	shufps	xmm0, xmm7, 0x55        # xmm0 = xmm0[1,1],xmm7[1,1]
      bf:      	mulss	xmm0, xmm9
      c4:      	mulss	xmm8, xmm7
      c9:      	subss	xmm0, xmm8
      ce:      	addss	xmm0, xmm10
      d3:      	add	rcx, 0x20
      d7:      	dec	r8
      da:      	jne	0x40 <mag_rotate_Quatf_dependent+0x40>
      e0:      	shufps	xmm2, xmm2, 0x0         # xmm2 = xmm2[0,0,0,0]
      e4:      	mulps	xmm2, xmm7
      e7:      	movaps	xmm4, xmm7
      ea:      	shufps	xmm4, xmm7, 0xe1        # xmm4 = xmm4[1,0],xmm7[2,3]
      ee:      	movss	xmm4, xmm5              # xmm4 = xmm5[0],xmm4[1,2,3]
      f2:      	mulps	xmm6, xmm4
      f5:      	shufps	xmm5, xmm7, 0xd4        # xmm5 = xmm5[0,1],xmm7[1,3]
      f9:      	shufps	xmm5, xmm7, 0xe2        # xmm5 = xmm5[2,0],xmm7[2,3]
      fd:      	mulps	xmm3, xmm5
     100:      	subps	xmm6, xmm3
     103:      	addps	xmm1, xmm2
     106:      	addps	xmm1, xmm6
     109:      	jmp	0x111 <mag_rotate_Quatf_dependent+0x111>
     10b:      	xorps	xmm1, xmm1
     10e:      	xorps	xmm0, xmm0
     111:      	movss	dword ptr [rdx], xmm0
     115:      	movlps	qword ptr [rdx + 0x4], xmm1
     119:      	movaps	xmm6, xmmword ptr [rsp]
     11d:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     122:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     128:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     12e:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     134:      	add	rsp, 0x58
     138:      	ret

0000000000000000 <dex_inverse_Quatf8_independent>:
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
      40:      	je	0x14d <dex_inverse_Quatf8_independent+0x14d>
      46:      	mov	eax, 0x70
      4b:      	movaps	xmm0, xmmword ptr [rip] # 0x52 <dex_inverse_Quatf8_independent+0x52>
		000000000000004e:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      52:      	nop	word ptr cs:[rax + rax]
      60:      	movaps	xmm2, xmmword ptr [rcx + rax - 0x10]
      65:      	movaps	xmm1, xmmword ptr [rcx + rax]
      69:      	movaps	xmm9, xmmword ptr [rcx + rax - 0x30]
      6f:      	movaps	xmm10, xmmword ptr [rcx + rax - 0x20]
      75:      	movaps	xmm3, xmm10
      79:      	xorps	xmm3, xmm0
      7c:      	movaps	xmm4, xmm9
      80:      	xorps	xmm4, xmm0
      83:      	movaps	xmm11, xmmword ptr [rcx + rax - 0x70]
      89:      	movaps	xmm12, xmmword ptr [rcx + rax - 0x60]
      8f:      	movaps	xmm13, xmmword ptr [rcx + rax - 0x50]
      95:      	movaps	xmm14, xmmword ptr [rcx + rax - 0x40]
      9b:      	movaps	xmm5, xmm14
      9f:      	xorps	xmm5, xmm0
      a2:      	movaps	xmm6, xmm13
      a6:      	xorps	xmm6, xmm0
      a9:      	movaps	xmm7, xmm12
      ad:      	xorps	xmm7, xmm0
      b0:      	movaps	xmm8, xmm11
      b4:      	xorps	xmm8, xmm0
      b8:      	mulps	xmm12, xmm12
      bc:      	mulps	xmm11, xmm11
      c0:      	mulps	xmm14, xmm14
      c4:      	addps	xmm14, xmm12
      c8:      	mulps	xmm13, xmm13
      cc:      	addps	xmm13, xmm11
      d0:      	mulps	xmm10, xmm10
      d4:      	addps	xmm10, xmm14
      d8:      	mulps	xmm9, xmm9
      dc:      	addps	xmm9, xmm13
      e0:      	movaps	xmm11, xmm1
      e4:      	mulps	xmm11, xmm1
      e8:      	addps	xmm11, xmm10
      ec:      	movaps	xmm10, xmm2
      f0:      	mulps	xmm10, xmm2
      f4:      	addps	xmm10, xmm9
      f8:      	divps	xmm7, xmm11
      fc:      	divps	xmm8, xmm10
     100:      	divps	xmm5, xmm11
     104:      	divps	xmm6, xmm10
     108:      	divps	xmm3, xmm11
     10c:      	divps	xmm4, xmm10
     110:      	divps	xmm1, xmm11
     114:      	divps	xmm2, xmm10
     118:      	movaps	xmmword ptr [rdx + rax - 0x70], xmm8
     11e:      	movaps	xmmword ptr [rdx + rax - 0x60], xmm7
     123:      	movaps	xmmword ptr [rdx + rax - 0x50], xmm6
     128:      	movaps	xmmword ptr [rdx + rax - 0x40], xmm5
     12d:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm4
     132:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm3
     137:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm2
     13c:      	movaps	xmmword ptr [rdx + rax], xmm1
     140:      	sub	rax, -0x80
     144:      	dec	r8
     147:      	jne	0x60 <dex_inverse_Quatf8_independent+0x60>
     14d:      	movaps	xmm6, xmmword ptr [rsp]
     151:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     156:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     15c:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     162:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     168:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     16e:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     174:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     17a:      	movaps	xmm14, xmmword ptr [rsp + 0x80]
     183:      	add	rsp, 0x98
     18a:      	ret

0000000000000000 <mag_inverse_Quatf8_independent>:
       0:      	sub	rsp, 0x48
       4:      	movaps	xmmword ptr [rsp + 0x30], xmm9
       a:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      10:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      15:      	movaps	xmmword ptr [rsp], xmm6
      19:      	test	r8, r8
      1c:      	je	0x2cb <mag_inverse_Quatf8_independent+0x2cb>
      22:      	cmp	r8, 0x4
      26:      	jb	0x4c <mag_inverse_Quatf8_independent+0x4c>
      28:      	mov	rax, r8
      2b:      	shl	rax, 0x7
      2f:      	lea	r9, [rdx + rax]
      33:      	add	rax, rcx
      36:      	cmp	rdx, rax
      39:      	setb	al
      3c:      	cmp	rcx, r9
      3f:      	setb	r9b
      43:      	test	al, r9b
      46:      	je	0x2e5 <mag_inverse_Quatf8_independent+0x2e5>
      4c:      	xor	eax, eax
      4e:      	sub	r8, rax
      51:      	shl	rax, 0x7
      55:      	movaps	xmm0, xmmword ptr [rip] # 0x5c <mag_inverse_Quatf8_independent+0x5c>
		0000000000000058:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      5c:      	nop	dword ptr [rax]
      60:      	movsd	xmm1, qword ptr [rcx + rax]
      65:      	movsd	xmm2, qword ptr [rcx + rax + 0x8]
      6b:      	movaps	xmm3, xmm2
      6e:      	xorps	xmm3, xmm0
      71:      	movaps	xmm4, xmm2
      74:      	mulps	xmm4, xmm2
      77:      	movaps	xmm5, xmm1
      7a:      	mulps	xmm5, xmm1
      7d:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
      81:      	xorps	xmm1, xmm0
      84:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
      88:      	movaps	xmm2, xmm5
      8b:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
      8f:      	addss	xmm2, xmm5
      93:      	addss	xmm2, xmm4
      97:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      9b:      	addss	xmm4, xmm2
      9f:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
      a3:      	divps	xmm1, xmm4
      a6:      	movups	xmmword ptr [rdx + rax], xmm1
      aa:      	movsd	xmm1, qword ptr [rcx + rax + 0x10]
      b0:      	movsd	xmm2, qword ptr [rcx + rax + 0x18]
      b6:      	movaps	xmm3, xmm2
      b9:      	xorps	xmm3, xmm0
      bc:      	movaps	xmm4, xmm2
      bf:      	mulps	xmm4, xmm2
      c2:      	movaps	xmm5, xmm1
      c5:      	mulps	xmm5, xmm1
      c8:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
      cc:      	xorps	xmm1, xmm0
      cf:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
      d3:      	movaps	xmm2, xmm5
      d6:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
      da:      	addss	xmm2, xmm5
      de:      	addss	xmm2, xmm4
      e2:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      e6:      	addss	xmm4, xmm2
      ea:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
      ee:      	divps	xmm1, xmm4
      f1:      	movups	xmmword ptr [rdx + rax + 0x10], xmm1
      f6:      	movsd	xmm1, qword ptr [rcx + rax + 0x20]
      fc:      	movsd	xmm2, qword ptr [rcx + rax + 0x28]
     102:      	movaps	xmm3, xmm2
     105:      	xorps	xmm3, xmm0
     108:      	movaps	xmm4, xmm2
     10b:      	mulps	xmm4, xmm2
     10e:      	movaps	xmm5, xmm1
     111:      	mulps	xmm5, xmm1
     114:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
     118:      	xorps	xmm1, xmm0
     11b:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
     11f:      	movaps	xmm2, xmm5
     122:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
     126:      	addss	xmm2, xmm5
     12a:      	addss	xmm2, xmm4
     12e:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
     132:      	addss	xmm4, xmm2
     136:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
     13a:      	divps	xmm1, xmm4
     13d:      	movups	xmmword ptr [rdx + rax + 0x20], xmm1
     142:      	movsd	xmm1, qword ptr [rcx + rax + 0x30]
     148:      	movsd	xmm2, qword ptr [rcx + rax + 0x38]
     14e:      	movaps	xmm3, xmm2
     151:      	xorps	xmm3, xmm0
     154:      	movaps	xmm4, xmm2
     157:      	mulps	xmm4, xmm2
     15a:      	movaps	xmm5, xmm1
     15d:      	mulps	xmm5, xmm1
     160:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
     164:      	xorps	xmm1, xmm0
     167:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
     16b:      	movaps	xmm2, xmm5
     16e:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
     172:      	addss	xmm2, xmm5
     176:      	addss	xmm2, xmm4
     17a:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
     17e:      	addss	xmm4, xmm2
     182:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
     186:      	divps	xmm1, xmm4
     189:      	movups	xmmword ptr [rdx + rax + 0x30], xmm1
     18e:      	movsd	xmm1, qword ptr [rcx + rax + 0x40]
     194:      	movsd	xmm2, qword ptr [rcx + rax + 0x48]
     19a:      	movaps	xmm3, xmm2
     19d:      	xorps	xmm3, xmm0
     1a0:      	movaps	xmm4, xmm2
     1a3:      	mulps	xmm4, xmm2
     1a6:      	movaps	xmm5, xmm1
     1a9:      	mulps	xmm5, xmm1
     1ac:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
     1b0:      	xorps	xmm1, xmm0
     1b3:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
     1b7:      	movaps	xmm2, xmm5
     1ba:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
     1be:      	addss	xmm2, xmm5
     1c2:      	addss	xmm2, xmm4
     1c6:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
     1ca:      	addss	xmm4, xmm2
     1ce:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
     1d2:      	divps	xmm1, xmm4
     1d5:      	movups	xmmword ptr [rdx + rax + 0x40], xmm1
     1da:      	movsd	xmm1, qword ptr [rcx + rax + 0x50]
     1e0:      	movsd	xmm2, qword ptr [rcx + rax + 0x58]
     1e6:      	movaps	xmm3, xmm2
     1e9:      	xorps	xmm3, xmm0
     1ec:      	movaps	xmm4, xmm2
     1ef:      	mulps	xmm4, xmm2
     1f2:      	movaps	xmm5, xmm1
     1f5:      	mulps	xmm5, xmm1
     1f8:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
     1fc:      	xorps	xmm1, xmm0
     1ff:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
     203:      	movaps	xmm2, xmm5
     206:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
     20a:      	addss	xmm2, xmm5
     20e:      	addss	xmm2, xmm4
     212:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
     216:      	addss	xmm4, xmm2
     21a:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
     21e:      	divps	xmm1, xmm4
     221:      	movups	xmmword ptr [rdx + rax + 0x50], xmm1
     226:      	movsd	xmm1, qword ptr [rcx + rax + 0x60]
     22c:      	movsd	xmm2, qword ptr [rcx + rax + 0x68]
     232:      	movaps	xmm3, xmm2
     235:      	xorps	xmm3, xmm0
     238:      	movaps	xmm4, xmm2
     23b:      	mulps	xmm4, xmm2
     23e:      	movaps	xmm5, xmm1
     241:      	mulps	xmm5, xmm1
     244:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
     248:      	xorps	xmm1, xmm0
     24b:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
     24f:      	movaps	xmm2, xmm5
     252:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
     256:      	addss	xmm2, xmm5
     25a:      	addss	xmm2, xmm4
     25e:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
     262:      	addss	xmm4, xmm2
     266:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
     26a:      	divps	xmm1, xmm4
     26d:      	movups	xmmword ptr [rdx + rax + 0x60], xmm1
     272:      	movsd	xmm1, qword ptr [rcx + rax + 0x70]
     278:      	movsd	xmm2, qword ptr [rcx + rax + 0x78]
     27e:      	movaps	xmm3, xmm2
     281:      	xorps	xmm3, xmm0
     284:      	movaps	xmm4, xmm2
     287:      	mulps	xmm4, xmm2
     28a:      	movaps	xmm5, xmm1
     28d:      	mulps	xmm5, xmm1
     290:      	shufps	xmm2, xmm3, 0xc5        # xmm2 = xmm2[1,1],xmm3[0,3]
     294:      	xorps	xmm1, xmm0
     297:      	shufps	xmm1, xmm2, 0x24        # xmm1 = xmm1[0,1],xmm2[2,0]
     29b:      	movaps	xmm2, xmm5
     29e:      	shufps	xmm2, xmm5, 0x55        # xmm2 = xmm2[1,1],xmm5[1,1]
     2a2:      	addss	xmm2, xmm5
     2a6:      	addss	xmm2, xmm4
     2aa:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
     2ae:      	addss	xmm4, xmm2
     2b2:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
     2b6:      	divps	xmm1, xmm4
     2b9:      	movups	xmmword ptr [rdx + rax + 0x70], xmm1
     2be:      	sub	rax, -0x80
     2c2:      	dec	r8
     2c5:      	jne	0x60 <mag_inverse_Quatf8_independent+0x60>
     2cb:      	movaps	xmm6, xmmword ptr [rsp]
     2cf:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     2d4:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     2da:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     2e0:      	add	rsp, 0x48
     2e4:      	ret
     2e5:      	mov	rax, r8
     2e8:      	and	rax, -0x4
     2ec:      	xor	r9d, r9d
     2ef:      	movaps	xmm0, xmmword ptr [rip] # 0x2f6 <mag_inverse_Quatf8_independent+0x2f6>
		00000000000002f2:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
     2f6:      	nop	word ptr cs:[rax + rax]
     300:      	mov	r10, r9
     303:      	shl	r10, 0x7
     307:      	movss	xmm1, dword ptr [rcx + r10 + 0x180]
     311:      	movss	xmm2, dword ptr [rcx + r10 + 0x100]
     31b:      	movss	xmm3, dword ptr [rcx + r10 + 0x80]
     325:      	movss	xmm6, dword ptr [rcx + r10]
     32b:      	movss	xmm7, dword ptr [rcx + r10 + 0x4]
     332:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     335:      	movss	xmm5, dword ptr [rcx + r10 + 0x8]
     33c:      	movss	xmm1, dword ptr [rcx + r10 + 0xc]
     343:      	movss	xmm4, dword ptr [rcx + r10 + 0x184]
     34d:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     350:      	movss	xmm3, dword ptr [rcx + r10 + 0x104]
     35a:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     35d:      	movss	xmm4, dword ptr [rcx + r10 + 0x84]
     367:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     36a:      	unpcklps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0],xmm7[1],xmm4[1]
     36d:      	movlhps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
     370:      	movss	xmm2, dword ptr [rcx + r10 + 0x188]
     37a:      	movaps	xmm3, xmm6
     37d:      	movss	xmm8, dword ptr [rcx + r10 + 0x108]
     387:      	unpcklps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0],xmm8[1],xmm2[1]
     38b:      	movss	xmm2, dword ptr [rcx + r10 + 0x88]
     395:      	movaps	xmm4, xmm7
     398:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     39b:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     39f:      	movss	xmm8, dword ptr [rcx + r10 + 0x18c]
     3a9:      	movaps	xmm2, xmm5
     3ac:      	movss	xmm9, dword ptr [rcx + r10 + 0x10c]
     3b6:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     3ba:      	movss	xmm8, dword ptr [rcx + r10 + 0x8c]
     3c4:      	xorps	xmm3, xmm0
     3c7:      	unpcklps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0],xmm1[1],xmm8[1]
     3cb:      	movlhps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0]
     3cf:      	mulps	xmm6, xmm6
     3d2:      	xorps	xmm4, xmm0
     3d5:      	mulps	xmm7, xmm7
     3d8:      	addps	xmm7, xmm6
     3db:      	mulps	xmm5, xmm5
     3de:      	addps	xmm5, xmm7
     3e1:      	movaps	xmm6, xmm1
     3e4:      	mulps	xmm6, xmm1
     3e7:      	addps	xmm6, xmm5
     3ea:      	xorps	xmm2, xmm0
     3ed:      	divps	xmm3, xmm6
     3f0:      	divps	xmm4, xmm6
     3f3:      	divps	xmm2, xmm6
     3f6:      	divps	xmm1, xmm6
     3f9:      	movss	dword ptr [rdx + r10], xmm3
     3ff:      	movss	dword ptr [rdx + r10 + 0x4], xmm4
     406:      	movaps	xmm5, xmm4
     409:      	shufps	xmm5, xmm3, 0x11        # xmm5 = xmm5[1,0],xmm3[1,0]
     40d:      	shufps	xmm5, xmm3, 0xe2        # xmm5 = xmm5[2,0],xmm3[2,3]
     411:      	movaps	xmm6, xmm3
     414:      	unpckhps	xmm6, xmm4              # xmm6 = xmm6[2],xmm4[2],xmm6[3],xmm4[3]
     417:      	movlps	qword ptr [rdx + r10 + 0x80], xmm5
     420:      	movlps	qword ptr [rdx + r10 + 0x100], xmm6
     429:      	shufps	xmm4, xmm3, 0xff        # xmm4 = xmm4[3,3],xmm3[3,3]
     42d:      	shufps	xmm4, xmm3, 0xe2        # xmm4 = xmm4[2,0],xmm3[2,3]
     431:      	movlps	qword ptr [rdx + r10 + 0x180], xmm4
     43a:      	movss	dword ptr [rdx + r10 + 0x8], xmm2
     441:      	movaps	xmm3, xmm1
     444:      	shufps	xmm3, xmm2, 0x11        # xmm3 = xmm3[1,0],xmm2[1,0]
     448:      	movss	dword ptr [rdx + r10 + 0xc], xmm1
     44f:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     453:      	movaps	xmm4, xmm2
     456:      	unpckhps	xmm4, xmm1              # xmm4 = xmm4[2],xmm1[2],xmm4[3],xmm1[3]
     459:      	movlps	qword ptr [rdx + r10 + 0x88], xmm3
     462:      	movlps	qword ptr [rdx + r10 + 0x108], xmm4
     46b:      	shufps	xmm1, xmm2, 0xff        # xmm1 = xmm1[3,3],xmm2[3,3]
     46f:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     473:      	movlps	qword ptr [rdx + r10 + 0x188], xmm1
     47c:      	movss	xmm1, dword ptr [rcx + r10 + 0x190]
     486:      	movss	xmm2, dword ptr [rcx + r10 + 0x110]
     490:      	movss	xmm3, dword ptr [rcx + r10 + 0x90]
     49a:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     49d:      	movss	xmm6, dword ptr [rcx + r10 + 0x10]
     4a4:      	movss	xmm7, dword ptr [rcx + r10 + 0x14]
     4ab:      	movss	xmm4, dword ptr [rcx + r10 + 0x18]
     4b2:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     4b5:      	movss	xmm1, dword ptr [rcx + r10 + 0x1c]
     4bc:      	movss	xmm3, dword ptr [rcx + r10 + 0x194]
     4c6:      	movss	xmm5, dword ptr [rcx + r10 + 0x114]
     4d0:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     4d3:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     4d6:      	movss	xmm2, dword ptr [rcx + r10 + 0x94]
     4e0:      	unpcklps	xmm7, xmm2              # xmm7 = xmm7[0],xmm2[0],xmm7[1],xmm2[1]
     4e3:      	movlhps	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0]
     4e6:      	movss	xmm2, dword ptr [rcx + r10 + 0x198]
     4f0:      	movss	xmm5, dword ptr [rcx + r10 + 0x118]
     4fa:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     4fd:      	movaps	xmm3, xmm6
     500:      	movss	xmm2, dword ptr [rcx + r10 + 0x98]
     50a:      	unpcklps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0],xmm4[1],xmm2[1]
     50d:      	movlhps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     510:      	movaps	xmm5, xmm7
     513:      	movss	xmm2, dword ptr [rcx + r10 + 0x19c]
     51d:      	movss	xmm8, dword ptr [rcx + r10 + 0x11c]
     527:      	unpcklps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0],xmm8[1],xmm2[1]
     52b:      	movaps	xmm2, xmm4
     52e:      	movss	xmm9, dword ptr [rcx + r10 + 0x9c]
     538:      	unpcklps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0],xmm1[1],xmm9[1]
     53c:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
     540:      	xorps	xmm3, xmm0
     543:      	mulps	xmm6, xmm6
     546:      	mulps	xmm7, xmm7
     549:      	mulps	xmm4, xmm4
     54c:      	addps	xmm7, xmm6
     54f:      	addps	xmm4, xmm7
     552:      	movaps	xmm6, xmm1
     555:      	mulps	xmm6, xmm1
     558:      	xorps	xmm5, xmm0
     55b:      	addps	xmm6, xmm4
     55e:      	divps	xmm3, xmm6
     561:      	divps	xmm5, xmm6
     564:      	xorps	xmm2, xmm0
     567:      	divps	xmm2, xmm6
     56a:      	divps	xmm1, xmm6
     56d:      	movss	dword ptr [rdx + r10 + 0x10], xmm3
     574:      	movss	dword ptr [rdx + r10 + 0x14], xmm5
     57b:      	movaps	xmm4, xmm5
     57e:      	shufps	xmm4, xmm3, 0x11        # xmm4 = xmm4[1,0],xmm3[1,0]
     582:      	shufps	xmm4, xmm3, 0xe2        # xmm4 = xmm4[2,0],xmm3[2,3]
     586:      	movlps	qword ptr [rdx + r10 + 0x90], xmm4
     58f:      	movaps	xmm4, xmm3
     592:      	unpckhps	xmm4, xmm5              # xmm4 = xmm4[2],xmm5[2],xmm4[3],xmm5[3]
     595:      	shufps	xmm5, xmm3, 0xff        # xmm5 = xmm5[3,3],xmm3[3,3]
     599:      	movlps	qword ptr [rdx + r10 + 0x110], xmm4
     5a2:      	shufps	xmm5, xmm3, 0xe2        # xmm5 = xmm5[2,0],xmm3[2,3]
     5a6:      	movlps	qword ptr [rdx + r10 + 0x190], xmm5
     5af:      	movss	dword ptr [rdx + r10 + 0x18], xmm2
     5b6:      	movss	dword ptr [rdx + r10 + 0x1c], xmm1
     5bd:      	movaps	xmm3, xmm1
     5c0:      	shufps	xmm3, xmm2, 0x11        # xmm3 = xmm3[1,0],xmm2[1,0]
     5c4:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     5c8:      	movlps	qword ptr [rdx + r10 + 0x98], xmm3
     5d1:      	movaps	xmm3, xmm2
     5d4:      	unpckhps	xmm3, xmm1              # xmm3 = xmm3[2],xmm1[2],xmm3[3],xmm1[3]
     5d7:      	shufps	xmm1, xmm2, 0xff        # xmm1 = xmm1[3,3],xmm2[3,3]
     5db:      	movlps	qword ptr [rdx + r10 + 0x118], xmm3
     5e4:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     5e8:      	movlps	qword ptr [rdx + r10 + 0x198], xmm1
     5f1:      	movss	xmm1, dword ptr [rcx + r10 + 0x1a0]
     5fb:      	movss	xmm2, dword ptr [rcx + r10 + 0x120]
     605:      	movss	xmm3, dword ptr [rcx + r10 + 0xa0]
     60f:      	movss	xmm6, dword ptr [rcx + r10 + 0x20]
     616:      	movss	xmm7, dword ptr [rcx + r10 + 0x24]
     61d:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     620:      	movss	xmm5, dword ptr [rcx + r10 + 0x28]
     627:      	movss	xmm1, dword ptr [rcx + r10 + 0x2c]
     62e:      	movss	xmm4, dword ptr [rcx + r10 + 0x1a4]
     638:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     63b:      	movss	xmm3, dword ptr [rcx + r10 + 0x124]
     645:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     648:      	movss	xmm4, dword ptr [rcx + r10 + 0xa4]
     652:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     655:      	unpcklps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0],xmm7[1],xmm4[1]
     658:      	movlhps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
     65b:      	movss	xmm2, dword ptr [rcx + r10 + 0x1a8]
     665:      	movaps	xmm3, xmm6
     668:      	movss	xmm8, dword ptr [rcx + r10 + 0x128]
     672:      	unpcklps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0],xmm8[1],xmm2[1]
     676:      	movss	xmm2, dword ptr [rcx + r10 + 0xa8]
     680:      	movaps	xmm4, xmm7
     683:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     686:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     68a:      	movss	xmm8, dword ptr [rcx + r10 + 0x1ac]
     694:      	movaps	xmm2, xmm5
     697:      	movss	xmm9, dword ptr [rcx + r10 + 0x12c]
     6a1:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     6a5:      	movss	xmm8, dword ptr [rcx + r10 + 0xac]
     6af:      	xorps	xmm3, xmm0
     6b2:      	unpcklps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0],xmm1[1],xmm8[1]
     6b6:      	movlhps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0]
     6ba:      	mulps	xmm6, xmm6
     6bd:      	xorps	xmm4, xmm0
     6c0:      	mulps	xmm7, xmm7
     6c3:      	addps	xmm7, xmm6
     6c6:      	mulps	xmm5, xmm5
     6c9:      	addps	xmm5, xmm7
     6cc:      	movaps	xmm6, xmm1
     6cf:      	mulps	xmm6, xmm1
     6d2:      	addps	xmm6, xmm5
     6d5:      	xorps	xmm2, xmm0
     6d8:      	divps	xmm3, xmm6
     6db:      	divps	xmm4, xmm6
     6de:      	divps	xmm2, xmm6
     6e1:      	divps	xmm1, xmm6
     6e4:      	movss	dword ptr [rdx + r10 + 0x20], xmm3
     6eb:      	movss	dword ptr [rdx + r10 + 0x24], xmm4
     6f2:      	movaps	xmm5, xmm4
     6f5:      	shufps	xmm5, xmm3, 0x11        # xmm5 = xmm5[1,0],xmm3[1,0]
     6f9:      	shufps	xmm5, xmm3, 0xe2        # xmm5 = xmm5[2,0],xmm3[2,3]
     6fd:      	movaps	xmm6, xmm3
     700:      	unpckhps	xmm6, xmm4              # xmm6 = xmm6[2],xmm4[2],xmm6[3],xmm4[3]
     703:      	movlps	qword ptr [rdx + r10 + 0xa0], xmm5
     70c:      	movlps	qword ptr [rdx + r10 + 0x120], xmm6
     715:      	shufps	xmm4, xmm3, 0xff        # xmm4 = xmm4[3,3],xmm3[3,3]
     719:      	shufps	xmm4, xmm3, 0xe2        # xmm4 = xmm4[2,0],xmm3[2,3]
     71d:      	movlps	qword ptr [rdx + r10 + 0x1a0], xmm4
     726:      	movss	dword ptr [rdx + r10 + 0x28], xmm2
     72d:      	movaps	xmm3, xmm1
     730:      	shufps	xmm3, xmm2, 0x11        # xmm3 = xmm3[1,0],xmm2[1,0]
     734:      	movss	dword ptr [rdx + r10 + 0x2c], xmm1
     73b:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     73f:      	movaps	xmm4, xmm2
     742:      	unpckhps	xmm4, xmm1              # xmm4 = xmm4[2],xmm1[2],xmm4[3],xmm1[3]
     745:      	movlps	qword ptr [rdx + r10 + 0xa8], xmm3
     74e:      	movlps	qword ptr [rdx + r10 + 0x128], xmm4
     757:      	shufps	xmm1, xmm2, 0xff        # xmm1 = xmm1[3,3],xmm2[3,3]
     75b:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     75f:      	movlps	qword ptr [rdx + r10 + 0x1a8], xmm1
     768:      	movss	xmm1, dword ptr [rcx + r10 + 0x1b0]
     772:      	movss	xmm2, dword ptr [rcx + r10 + 0x130]
     77c:      	movss	xmm3, dword ptr [rcx + r10 + 0xb0]
     786:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     789:      	movss	xmm6, dword ptr [rcx + r10 + 0x30]
     790:      	movss	xmm7, dword ptr [rcx + r10 + 0x34]
     797:      	movss	xmm4, dword ptr [rcx + r10 + 0x38]
     79e:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     7a1:      	movss	xmm1, dword ptr [rcx + r10 + 0x3c]
     7a8:      	movss	xmm3, dword ptr [rcx + r10 + 0x1b4]
     7b2:      	movss	xmm5, dword ptr [rcx + r10 + 0x134]
     7bc:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     7bf:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     7c2:      	movss	xmm2, dword ptr [rcx + r10 + 0xb4]
     7cc:      	unpcklps	xmm7, xmm2              # xmm7 = xmm7[0],xmm2[0],xmm7[1],xmm2[1]
     7cf:      	movlhps	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0]
     7d2:      	movss	xmm2, dword ptr [rcx + r10 + 0x1b8]
     7dc:      	movss	xmm5, dword ptr [rcx + r10 + 0x138]
     7e6:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     7e9:      	movaps	xmm3, xmm6
     7ec:      	movss	xmm2, dword ptr [rcx + r10 + 0xb8]
     7f6:      	unpcklps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0],xmm4[1],xmm2[1]
     7f9:      	movlhps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     7fc:      	movaps	xmm5, xmm7
     7ff:      	movss	xmm2, dword ptr [rcx + r10 + 0x1bc]
     809:      	movss	xmm8, dword ptr [rcx + r10 + 0x13c]
     813:      	unpcklps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0],xmm8[1],xmm2[1]
     817:      	movaps	xmm2, xmm4
     81a:      	movss	xmm9, dword ptr [rcx + r10 + 0xbc]
     824:      	unpcklps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0],xmm1[1],xmm9[1]
     828:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
     82c:      	xorps	xmm3, xmm0
     82f:      	mulps	xmm6, xmm6
     832:      	mulps	xmm7, xmm7
     835:      	mulps	xmm4, xmm4
     838:      	addps	xmm7, xmm6
     83b:      	addps	xmm4, xmm7
     83e:      	movaps	xmm6, xmm1
     841:      	mulps	xmm6, xmm1
     844:      	xorps	xmm5, xmm0
     847:      	addps	xmm6, xmm4
     84a:      	divps	xmm3, xmm6
     84d:      	divps	xmm5, xmm6
     850:      	xorps	xmm2, xmm0
     853:      	divps	xmm2, xmm6
     856:      	divps	xmm1, xmm6
     859:      	movss	dword ptr [rdx + r10 + 0x30], xmm3
     860:      	movss	dword ptr [rdx + r10 + 0x34], xmm5
     867:      	movaps	xmm4, xmm5
     86a:      	shufps	xmm4, xmm3, 0x11        # xmm4 = xmm4[1,0],xmm3[1,0]
     86e:      	shufps	xmm4, xmm3, 0xe2        # xmm4 = xmm4[2,0],xmm3[2,3]
     872:      	movlps	qword ptr [rdx + r10 + 0xb0], xmm4
     87b:      	movaps	xmm4, xmm3
     87e:      	unpckhps	xmm4, xmm5              # xmm4 = xmm4[2],xmm5[2],xmm4[3],xmm5[3]
     881:      	shufps	xmm5, xmm3, 0xff        # xmm5 = xmm5[3,3],xmm3[3,3]
     885:      	movlps	qword ptr [rdx + r10 + 0x130], xmm4
     88e:      	shufps	xmm5, xmm3, 0xe2        # xmm5 = xmm5[2,0],xmm3[2,3]
     892:      	movlps	qword ptr [rdx + r10 + 0x1b0], xmm5
     89b:      	movss	dword ptr [rdx + r10 + 0x38], xmm2
     8a2:      	movss	dword ptr [rdx + r10 + 0x3c], xmm1
     8a9:      	movaps	xmm3, xmm1
     8ac:      	shufps	xmm3, xmm2, 0x11        # xmm3 = xmm3[1,0],xmm2[1,0]
     8b0:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     8b4:      	movlps	qword ptr [rdx + r10 + 0xb8], xmm3
     8bd:      	movaps	xmm3, xmm2
     8c0:      	unpckhps	xmm3, xmm1              # xmm3 = xmm3[2],xmm1[2],xmm3[3],xmm1[3]
     8c3:      	shufps	xmm1, xmm2, 0xff        # xmm1 = xmm1[3,3],xmm2[3,3]
     8c7:      	movlps	qword ptr [rdx + r10 + 0x138], xmm3
     8d0:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     8d4:      	movlps	qword ptr [rdx + r10 + 0x1b8], xmm1
     8dd:      	movss	xmm1, dword ptr [rcx + r10 + 0x1c0]
     8e7:      	movss	xmm2, dword ptr [rcx + r10 + 0x140]
     8f1:      	movss	xmm3, dword ptr [rcx + r10 + 0xc0]
     8fb:      	movss	xmm6, dword ptr [rcx + r10 + 0x40]
     902:      	movss	xmm7, dword ptr [rcx + r10 + 0x44]
     909:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     90c:      	movss	xmm5, dword ptr [rcx + r10 + 0x48]
     913:      	movss	xmm1, dword ptr [rcx + r10 + 0x4c]
     91a:      	movss	xmm4, dword ptr [rcx + r10 + 0x1c4]
     924:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     927:      	movss	xmm3, dword ptr [rcx + r10 + 0x144]
     931:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     934:      	movss	xmm4, dword ptr [rcx + r10 + 0xc4]
     93e:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     941:      	unpcklps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0],xmm7[1],xmm4[1]
     944:      	movlhps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
     947:      	movss	xmm2, dword ptr [rcx + r10 + 0x1c8]
     951:      	movaps	xmm3, xmm6
     954:      	movss	xmm8, dword ptr [rcx + r10 + 0x148]
     95e:      	unpcklps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0],xmm8[1],xmm2[1]
     962:      	movss	xmm2, dword ptr [rcx + r10 + 0xc8]
     96c:      	movaps	xmm4, xmm7
     96f:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     972:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     976:      	movss	xmm8, dword ptr [rcx + r10 + 0x1cc]
     980:      	movaps	xmm2, xmm5
     983:      	movss	xmm9, dword ptr [rcx + r10 + 0x14c]
     98d:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     991:      	movss	xmm8, dword ptr [rcx + r10 + 0xcc]
     99b:      	xorps	xmm3, xmm0
     99e:      	unpcklps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0],xmm1[1],xmm8[1]
     9a2:      	movlhps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0]
     9a6:      	mulps	xmm6, xmm6
     9a9:      	xorps	xmm4, xmm0
     9ac:      	mulps	xmm7, xmm7
     9af:      	addps	xmm7, xmm6
     9b2:      	mulps	xmm5, xmm5
     9b5:      	addps	xmm5, xmm7
     9b8:      	movaps	xmm6, xmm1
     9bb:      	mulps	xmm6, xmm1
     9be:      	addps	xmm6, xmm5
     9c1:      	xorps	xmm2, xmm0
     9c4:      	divps	xmm3, xmm6
     9c7:      	divps	xmm4, xmm6
     9ca:      	divps	xmm2, xmm6
     9cd:      	divps	xmm1, xmm6
     9d0:      	movss	dword ptr [rdx + r10 + 0x40], xmm3
     9d7:      	movss	dword ptr [rdx + r10 + 0x44], xmm4
     9de:      	movaps	xmm5, xmm4
     9e1:      	shufps	xmm5, xmm3, 0x11        # xmm5 = xmm5[1,0],xmm3[1,0]
     9e5:      	shufps	xmm5, xmm3, 0xe2        # xmm5 = xmm5[2,0],xmm3[2,3]
     9e9:      	movaps	xmm6, xmm3
     9ec:      	unpckhps	xmm6, xmm4              # xmm6 = xmm6[2],xmm4[2],xmm6[3],xmm4[3]
     9ef:      	movlps	qword ptr [rdx + r10 + 0xc0], xmm5
     9f8:      	movlps	qword ptr [rdx + r10 + 0x140], xmm6
     a01:      	shufps	xmm4, xmm3, 0xff        # xmm4 = xmm4[3,3],xmm3[3,3]
     a05:      	shufps	xmm4, xmm3, 0xe2        # xmm4 = xmm4[2,0],xmm3[2,3]
     a09:      	movlps	qword ptr [rdx + r10 + 0x1c0], xmm4
     a12:      	movss	dword ptr [rdx + r10 + 0x48], xmm2
     a19:      	movaps	xmm3, xmm1
     a1c:      	shufps	xmm3, xmm2, 0x11        # xmm3 = xmm3[1,0],xmm2[1,0]
     a20:      	movss	dword ptr [rdx + r10 + 0x4c], xmm1
     a27:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     a2b:      	movaps	xmm4, xmm2
     a2e:      	unpckhps	xmm4, xmm1              # xmm4 = xmm4[2],xmm1[2],xmm4[3],xmm1[3]
     a31:      	movlps	qword ptr [rdx + r10 + 0xc8], xmm3
     a3a:      	movlps	qword ptr [rdx + r10 + 0x148], xmm4
     a43:      	shufps	xmm1, xmm2, 0xff        # xmm1 = xmm1[3,3],xmm2[3,3]
     a47:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     a4b:      	movlps	qword ptr [rdx + r10 + 0x1c8], xmm1
     a54:      	movss	xmm1, dword ptr [rcx + r10 + 0x1d0]
     a5e:      	movss	xmm2, dword ptr [rcx + r10 + 0x150]
     a68:      	movss	xmm3, dword ptr [rcx + r10 + 0xd0]
     a72:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     a75:      	movss	xmm6, dword ptr [rcx + r10 + 0x50]
     a7c:      	movss	xmm7, dword ptr [rcx + r10 + 0x54]
     a83:      	movss	xmm4, dword ptr [rcx + r10 + 0x58]
     a8a:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     a8d:      	movss	xmm1, dword ptr [rcx + r10 + 0x5c]
     a94:      	movss	xmm3, dword ptr [rcx + r10 + 0x1d4]
     a9e:      	movss	xmm5, dword ptr [rcx + r10 + 0x154]
     aa8:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     aab:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     aae:      	movss	xmm2, dword ptr [rcx + r10 + 0xd4]
     ab8:      	unpcklps	xmm7, xmm2              # xmm7 = xmm7[0],xmm2[0],xmm7[1],xmm2[1]
     abb:      	movlhps	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0]
     abe:      	movss	xmm2, dword ptr [rcx + r10 + 0x1d8]
     ac8:      	movss	xmm5, dword ptr [rcx + r10 + 0x158]
     ad2:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     ad5:      	movaps	xmm3, xmm6
     ad8:      	movss	xmm2, dword ptr [rcx + r10 + 0xd8]
     ae2:      	unpcklps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0],xmm4[1],xmm2[1]
     ae5:      	movlhps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     ae8:      	movaps	xmm5, xmm7
     aeb:      	movss	xmm2, dword ptr [rcx + r10 + 0x1dc]
     af5:      	movss	xmm8, dword ptr [rcx + r10 + 0x15c]
     aff:      	unpcklps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0],xmm8[1],xmm2[1]
     b03:      	movaps	xmm2, xmm4
     b06:      	movss	xmm9, dword ptr [rcx + r10 + 0xdc]
     b10:      	unpcklps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0],xmm1[1],xmm9[1]
     b14:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
     b18:      	xorps	xmm3, xmm0
     b1b:      	mulps	xmm6, xmm6
     b1e:      	mulps	xmm7, xmm7
     b21:      	mulps	xmm4, xmm4
     b24:      	addps	xmm7, xmm6
     b27:      	addps	xmm4, xmm7
     b2a:      	movaps	xmm6, xmm1
     b2d:      	mulps	xmm6, xmm1
     b30:      	xorps	xmm5, xmm0
     b33:      	addps	xmm6, xmm4
     b36:      	divps	xmm3, xmm6
     b39:      	divps	xmm5, xmm6
     b3c:      	xorps	xmm2, xmm0
     b3f:      	divps	xmm2, xmm6
     b42:      	divps	xmm1, xmm6
     b45:      	movss	dword ptr [rdx + r10 + 0x50], xmm3
     b4c:      	movss	dword ptr [rdx + r10 + 0x54], xmm5
     b53:      	movaps	xmm4, xmm5
     b56:      	shufps	xmm4, xmm3, 0x11        # xmm4 = xmm4[1,0],xmm3[1,0]
     b5a:      	shufps	xmm4, xmm3, 0xe2        # xmm4 = xmm4[2,0],xmm3[2,3]
     b5e:      	movlps	qword ptr [rdx + r10 + 0xd0], xmm4
     b67:      	movaps	xmm4, xmm3
     b6a:      	unpckhps	xmm4, xmm5              # xmm4 = xmm4[2],xmm5[2],xmm4[3],xmm5[3]
     b6d:      	shufps	xmm5, xmm3, 0xff        # xmm5 = xmm5[3,3],xmm3[3,3]
     b71:      	movlps	qword ptr [rdx + r10 + 0x150], xmm4
     b7a:      	shufps	xmm5, xmm3, 0xe2        # xmm5 = xmm5[2,0],xmm3[2,3]
     b7e:      	movlps	qword ptr [rdx + r10 + 0x1d0], xmm5
     b87:      	movss	dword ptr [rdx + r10 + 0x58], xmm2
     b8e:      	movss	dword ptr [rdx + r10 + 0x5c], xmm1
     b95:      	movaps	xmm3, xmm1
     b98:      	shufps	xmm3, xmm2, 0x11        # xmm3 = xmm3[1,0],xmm2[1,0]
     b9c:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     ba0:      	movlps	qword ptr [rdx + r10 + 0xd8], xmm3
     ba9:      	movaps	xmm3, xmm2
     bac:      	unpckhps	xmm3, xmm1              # xmm3 = xmm3[2],xmm1[2],xmm3[3],xmm1[3]
     baf:      	shufps	xmm1, xmm2, 0xff        # xmm1 = xmm1[3,3],xmm2[3,3]
     bb3:      	movlps	qword ptr [rdx + r10 + 0x158], xmm3
     bbc:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     bc0:      	movlps	qword ptr [rdx + r10 + 0x1d8], xmm1
     bc9:      	movss	xmm1, dword ptr [rcx + r10 + 0x1e0]
     bd3:      	movss	xmm2, dword ptr [rcx + r10 + 0x160]
     bdd:      	movss	xmm3, dword ptr [rcx + r10 + 0xe0]
     be7:      	movss	xmm6, dword ptr [rcx + r10 + 0x60]
     bee:      	movss	xmm7, dword ptr [rcx + r10 + 0x64]
     bf5:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     bf8:      	movss	xmm5, dword ptr [rcx + r10 + 0x68]
     bff:      	movss	xmm1, dword ptr [rcx + r10 + 0x6c]
     c06:      	movss	xmm4, dword ptr [rcx + r10 + 0x1e4]
     c10:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     c13:      	movss	xmm3, dword ptr [rcx + r10 + 0x164]
     c1d:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     c20:      	movss	xmm4, dword ptr [rcx + r10 + 0xe4]
     c2a:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     c2d:      	unpcklps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0],xmm7[1],xmm4[1]
     c30:      	movlhps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
     c33:      	movss	xmm2, dword ptr [rcx + r10 + 0x1e8]
     c3d:      	movaps	xmm3, xmm6
     c40:      	movss	xmm8, dword ptr [rcx + r10 + 0x168]
     c4a:      	unpcklps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0],xmm8[1],xmm2[1]
     c4e:      	movss	xmm2, dword ptr [rcx + r10 + 0xe8]
     c58:      	movaps	xmm4, xmm7
     c5b:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     c5e:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     c62:      	movss	xmm8, dword ptr [rcx + r10 + 0x1ec]
     c6c:      	movaps	xmm2, xmm5
     c6f:      	movss	xmm9, dword ptr [rcx + r10 + 0x16c]
     c79:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     c7d:      	movss	xmm8, dword ptr [rcx + r10 + 0xec]
     c87:      	xorps	xmm3, xmm0
     c8a:      	unpcklps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0],xmm1[1],xmm8[1]
     c8e:      	movlhps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0]
     c92:      	mulps	xmm6, xmm6
     c95:      	xorps	xmm4, xmm0
     c98:      	mulps	xmm7, xmm7
     c9b:      	addps	xmm7, xmm6
     c9e:      	mulps	xmm5, xmm5
     ca1:      	addps	xmm5, xmm7
     ca4:      	movaps	xmm6, xmm1
     ca7:      	mulps	xmm6, xmm1
     caa:      	addps	xmm6, xmm5
     cad:      	xorps	xmm2, xmm0
     cb0:      	divps	xmm3, xmm6
     cb3:      	divps	xmm4, xmm6
     cb6:      	divps	xmm2, xmm6
     cb9:      	divps	xmm1, xmm6
     cbc:      	movss	dword ptr [rdx + r10 + 0x60], xmm3
     cc3:      	movss	dword ptr [rdx + r10 + 0x64], xmm4
     cca:      	movaps	xmm5, xmm4
     ccd:      	shufps	xmm5, xmm3, 0x11        # xmm5 = xmm5[1,0],xmm3[1,0]
     cd1:      	shufps	xmm5, xmm3, 0xe2        # xmm5 = xmm5[2,0],xmm3[2,3]
     cd5:      	movaps	xmm6, xmm3
     cd8:      	unpckhps	xmm6, xmm4              # xmm6 = xmm6[2],xmm4[2],xmm6[3],xmm4[3]
     cdb:      	movlps	qword ptr [rdx + r10 + 0xe0], xmm5
     ce4:      	movlps	qword ptr [rdx + r10 + 0x160], xmm6
     ced:      	shufps	xmm4, xmm3, 0xff        # xmm4 = xmm4[3,3],xmm3[3,3]
     cf1:      	shufps	xmm4, xmm3, 0xe2        # xmm4 = xmm4[2,0],xmm3[2,3]
     cf5:      	movlps	qword ptr [rdx + r10 + 0x1e0], xmm4
     cfe:      	movss	dword ptr [rdx + r10 + 0x68], xmm2
     d05:      	movaps	xmm3, xmm1
     d08:      	shufps	xmm3, xmm2, 0x11        # xmm3 = xmm3[1,0],xmm2[1,0]
     d0c:      	movss	dword ptr [rdx + r10 + 0x6c], xmm1
     d13:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     d17:      	movaps	xmm4, xmm2
     d1a:      	unpckhps	xmm4, xmm1              # xmm4 = xmm4[2],xmm1[2],xmm4[3],xmm1[3]
     d1d:      	movlps	qword ptr [rdx + r10 + 0xe8], xmm3
     d26:      	movlps	qword ptr [rdx + r10 + 0x168], xmm4
     d2f:      	shufps	xmm1, xmm2, 0xff        # xmm1 = xmm1[3,3],xmm2[3,3]
     d33:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     d37:      	movlps	qword ptr [rdx + r10 + 0x1e8], xmm1
     d40:      	movss	xmm1, dword ptr [rcx + r10 + 0x1f0]
     d4a:      	movss	xmm2, dword ptr [rcx + r10 + 0x170]
     d54:      	movss	xmm3, dword ptr [rcx + r10 + 0xf0]
     d5e:      	unpcklps	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0],xmm2[1],xmm1[1]
     d61:      	movss	xmm6, dword ptr [rcx + r10 + 0x70]
     d68:      	movss	xmm7, dword ptr [rcx + r10 + 0x74]
     d6f:      	movss	xmm4, dword ptr [rcx + r10 + 0x78]
     d76:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     d79:      	movss	xmm1, dword ptr [rcx + r10 + 0x7c]
     d80:      	movss	xmm3, dword ptr [rcx + r10 + 0x1f4]
     d8a:      	movss	xmm5, dword ptr [rcx + r10 + 0x174]
     d94:      	movlhps	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     d97:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     d9a:      	movss	xmm2, dword ptr [rcx + r10 + 0xf4]
     da4:      	unpcklps	xmm7, xmm2              # xmm7 = xmm7[0],xmm2[0],xmm7[1],xmm2[1]
     da7:      	movlhps	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0]
     daa:      	movss	xmm2, dword ptr [rcx + r10 + 0x1f8]
     db4:      	movss	xmm5, dword ptr [rcx + r10 + 0x178]
     dbe:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     dc1:      	movaps	xmm3, xmm6
     dc4:      	movss	xmm2, dword ptr [rcx + r10 + 0xf8]
     dce:      	unpcklps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0],xmm4[1],xmm2[1]
     dd1:      	movlhps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     dd4:      	movaps	xmm5, xmm7
     dd7:      	movss	xmm2, dword ptr [rcx + r10 + 0x1fc]
     de1:      	movss	xmm8, dword ptr [rcx + r10 + 0x17c]
     deb:      	unpcklps	xmm8, xmm2              # xmm8 = xmm8[0],xmm2[0],xmm8[1],xmm2[1]
     def:      	movaps	xmm2, xmm4
     df2:      	movss	xmm9, dword ptr [rcx + r10 + 0xfc]
     dfc:      	unpcklps	xmm1, xmm9              # xmm1 = xmm1[0],xmm9[0],xmm1[1],xmm9[1]
     e00:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
     e04:      	xorps	xmm3, xmm0
     e07:      	mulps	xmm6, xmm6
     e0a:      	mulps	xmm7, xmm7
     e0d:      	mulps	xmm4, xmm4
     e10:      	addps	xmm7, xmm6
     e13:      	addps	xmm4, xmm7
     e16:      	movaps	xmm6, xmm1
     e19:      	mulps	xmm6, xmm1
     e1c:      	xorps	xmm5, xmm0
     e1f:      	addps	xmm6, xmm4
     e22:      	divps	xmm3, xmm6
     e25:      	divps	xmm5, xmm6
     e28:      	xorps	xmm2, xmm0
     e2b:      	divps	xmm2, xmm6
     e2e:      	divps	xmm1, xmm6
     e31:      	movss	dword ptr [rdx + r10 + 0x70], xmm3
     e38:      	movss	dword ptr [rdx + r10 + 0x74], xmm5
     e3f:      	movaps	xmm4, xmm5
     e42:      	shufps	xmm4, xmm3, 0x11        # xmm4 = xmm4[1,0],xmm3[1,0]
     e46:      	shufps	xmm4, xmm3, 0xe2        # xmm4 = xmm4[2,0],xmm3[2,3]
     e4a:      	movlps	qword ptr [rdx + r10 + 0xf0], xmm4
     e53:      	movaps	xmm4, xmm3
     e56:      	unpckhps	xmm4, xmm5              # xmm4 = xmm4[2],xmm5[2],xmm4[3],xmm5[3]
     e59:      	shufps	xmm5, xmm3, 0xff        # xmm5 = xmm5[3,3],xmm3[3,3]
     e5d:      	movlps	qword ptr [rdx + r10 + 0x170], xmm4
     e66:      	shufps	xmm5, xmm3, 0xe2        # xmm5 = xmm5[2,0],xmm3[2,3]
     e6a:      	movlps	qword ptr [rdx + r10 + 0x1f0], xmm5
     e73:      	movss	dword ptr [rdx + r10 + 0x78], xmm2
     e7a:      	movss	dword ptr [rdx + r10 + 0x7c], xmm1
     e81:      	movaps	xmm3, xmm1
     e84:      	shufps	xmm3, xmm2, 0x11        # xmm3 = xmm3[1,0],xmm2[1,0]
     e88:      	shufps	xmm3, xmm2, 0xe2        # xmm3 = xmm3[2,0],xmm2[2,3]
     e8c:      	movlps	qword ptr [rdx + r10 + 0xf8], xmm3
     e95:      	movaps	xmm3, xmm2
     e98:      	unpckhps	xmm3, xmm1              # xmm3 = xmm3[2],xmm1[2],xmm3[3],xmm1[3]
     e9b:      	shufps	xmm1, xmm2, 0xff        # xmm1 = xmm1[3,3],xmm2[3,3]
     e9f:      	movlps	qword ptr [rdx + r10 + 0x178], xmm3
     ea8:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     eac:      	movlps	qword ptr [rdx + r10 + 0x1f8], xmm1
     eb5:      	add	r9, 0x4
     eb9:      	cmp	r9, rax
     ebc:      	jne	0x300 <mag_inverse_Quatf8_independent+0x300>
     ec2:      	cmp	r8, rax
     ec5:      	je	0x2cb <mag_inverse_Quatf8_independent+0x2cb>
     ecb:      	jmp	0x4e <mag_inverse_Quatf8_independent+0x4e>

0000000000000000 <dex_ctor_vec4_Quatd8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x128
      10:      	test	r8, r8
      13:      	je	0x128 <dex_ctor_vec4_Quatd8_independent+0x128>
      19:      	mov	rsi, r8
      1c:      	mov	rdi, rdx
      1f:      	mov	rbx, rcx
      22:      	lea	r15, [rsp + 0x60]
      27:      	add	rbx, 0xc0
      2e:      	xor	r12d, r12d
      31:      	lea	r14, [rsp + 0x20]
      36:      	nop	word ptr cs:[rax + rax]
      40:      	movaps	xmm0, xmmword ptr [rbx + r12 - 0xc0]
      49:      	movaps	xmm1, xmmword ptr [rbx + r12 - 0xb0]
      52:      	movaps	xmm2, xmmword ptr [rbx + r12 - 0xa0]
      5b:      	movaps	xmm3, xmmword ptr [rbx + r12 - 0x90]
      64:      	movaps	xmmword ptr [rsp + 0x50], xmm3
      69:      	movaps	xmmword ptr [rsp + 0x40], xmm2
      6e:      	movaps	xmmword ptr [rsp + 0x30], xmm1
      73:      	movaps	xmmword ptr [rsp + 0x20], xmm0
      78:      	movaps	xmm0, xmmword ptr [rbx + r12 - 0x80]
      7e:      	movaps	xmm1, xmmword ptr [rbx + r12 - 0x70]
      84:      	movaps	xmm2, xmmword ptr [rbx + r12 - 0x60]
      8a:      	movaps	xmm3, xmmword ptr [rbx + r12 - 0x50]
      90:      	movaps	xmmword ptr [r15 + 0x30], xmm3
      95:      	movaps	xmmword ptr [r15 + 0x20], xmm2
      9a:      	movaps	xmmword ptr [r15 + 0x10], xmm1
      9f:      	movaps	xmmword ptr [r15], xmm0
      a3:      	movaps	xmm0, xmmword ptr [rbx + r12 - 0x40]
      a9:      	movaps	xmm1, xmmword ptr [rbx + r12 - 0x30]
      af:      	movaps	xmm2, xmmword ptr [rbx + r12 - 0x20]
      b5:      	movaps	xmm3, xmmword ptr [rbx + r12 - 0x10]
      bb:      	movaps	xmmword ptr [r15 + 0x70], xmm3
      c0:      	movaps	xmmword ptr [r15 + 0x60], xmm2
      c5:      	movaps	xmmword ptr [r15 + 0x50], xmm1
      ca:      	movaps	xmmword ptr [r15 + 0x40], xmm0
      cf:      	movaps	xmm0, xmmword ptr [rbx + r12]
      d4:      	movaps	xmm1, xmmword ptr [rbx + r12 + 0x10]
      da:      	movaps	xmm2, xmmword ptr [rbx + r12 + 0x20]
      e0:      	movaps	xmm3, xmmword ptr [rbx + r12 + 0x30]
      e6:      	movaps	xmmword ptr [r15 + 0xb0], xmm3
      ee:      	movaps	xmmword ptr [r15 + 0xa0], xmm2
      f6:      	movaps	xmmword ptr [r15 + 0x90], xmm1
      fe:      	movaps	xmmword ptr [r15 + 0x80], xmm0
     106:      	lea	rcx, [rdi + r12]
     10a:      	mov	r8d, 0x100
     110:      	mov	rdx, r14
     113:      	call	0x118 <dex_ctor_vec4_Quatd8_independent+0x118>
		0000000000000114:  IMAGE_REL_AMD64_REL32	memcpy
     118:      	add	r12, 0x100
     11f:      	dec	rsi
     122:      	jne	0x40 <dex_ctor_vec4_Quatd8_independent+0x40>
     128:      	add	rsp, 0x128
     12f:      	pop	rbx
     130:      	pop	rdi
     131:      	pop	rsi
     132:      	pop	r12
     134:      	pop	r14
     136:      	pop	r15
     138:      	ret

0000000000000000 <mag_ctor_vec4_Quatd8_independent>:
       0:      	test	r8, r8
       3:      	je	0xe7 <mag_ctor_vec4_Quatd8_independent+0xe7>
       9:      	mov	eax, 0xf0
       e:      	nop
      10:      	movups	xmm0, xmmword ptr [rcx + rax - 0xf0]
      18:      	movups	xmm1, xmmword ptr [rcx + rax - 0xe0]
      20:      	movups	xmmword ptr [rdx + rax - 0xf0], xmm0
      28:      	movups	xmmword ptr [rdx + rax - 0xe0], xmm1
      30:      	movups	xmm0, xmmword ptr [rcx + rax - 0xd0]
      38:      	movups	xmm1, xmmword ptr [rcx + rax - 0xc0]
      40:      	movups	xmmword ptr [rdx + rax - 0xd0], xmm0
      48:      	movups	xmmword ptr [rdx + rax - 0xc0], xmm1
      50:      	movups	xmm0, xmmword ptr [rcx + rax - 0xb0]
      58:      	movups	xmm1, xmmword ptr [rcx + rax - 0xa0]
      60:      	movups	xmmword ptr [rdx + rax - 0xb0], xmm0
      68:      	movups	xmmword ptr [rdx + rax - 0xa0], xmm1
      70:      	movups	xmm0, xmmword ptr [rcx + rax - 0x90]
      78:      	movups	xmm1, xmmword ptr [rcx + rax - 0x80]
      7d:      	movups	xmmword ptr [rdx + rax - 0x90], xmm0
      85:      	movups	xmmword ptr [rdx + rax - 0x80], xmm1
      8a:      	movups	xmm0, xmmword ptr [rcx + rax - 0x70]
      8f:      	movups	xmm1, xmmword ptr [rcx + rax - 0x60]
      94:      	movups	xmmword ptr [rdx + rax - 0x70], xmm0
      99:      	movups	xmmword ptr [rdx + rax - 0x60], xmm1
      9e:      	movups	xmm0, xmmword ptr [rcx + rax - 0x50]
      a3:      	movups	xmm1, xmmword ptr [rcx + rax - 0x40]
      a8:      	movups	xmmword ptr [rdx + rax - 0x50], xmm0
      ad:      	movups	xmmword ptr [rdx + rax - 0x40], xmm1
      b2:      	movups	xmm0, xmmword ptr [rcx + rax - 0x30]
      b7:      	movups	xmm1, xmmword ptr [rcx + rax - 0x20]
      bc:      	movups	xmmword ptr [rdx + rax - 0x30], xmm0
      c1:      	movups	xmmword ptr [rdx + rax - 0x20], xmm1
      c6:      	movups	xmm0, xmmword ptr [rcx + rax - 0x10]
      cb:      	movups	xmm1, xmmword ptr [rcx + rax]
      cf:      	movups	xmmword ptr [rdx + rax - 0x10], xmm0
      d4:      	movups	xmmword ptr [rdx + rax], xmm1
      d8:      	add	rax, 0x100
      de:      	dec	r8
      e1:      	jne	0x10 <mag_ctor_vec4_Quatd8_independent+0x10>
      e7:      	ret

0000000000000000 <dex_normalized_Quatf16_independent>:
       0:      	sub	rsp, 0x138
       7:      	movaps	xmmword ptr [rsp + 0x120], xmm15
      10:      	movaps	xmmword ptr [rsp + 0x110], xmm14
      19:      	movaps	xmmword ptr [rsp + 0x100], xmm13
      22:      	movaps	xmmword ptr [rsp + 0xf0], xmm12
      2b:      	movaps	xmmword ptr [rsp + 0xe0], xmm11
      34:      	movaps	xmmword ptr [rsp + 0xd0], xmm10
      3d:      	movaps	xmmword ptr [rsp + 0xc0], xmm9
      46:      	movaps	xmmword ptr [rsp + 0xb0], xmm8
      4f:      	movaps	xmmword ptr [rsp + 0xa0], xmm7
      57:      	movaps	xmmword ptr [rsp + 0x90], xmm6
      5f:      	test	r8, r8
      62:      	je	0x2b7 <dex_normalized_Quatf16_independent+0x2b7>
      68:      	mov	eax, 0xf0
      6d:      	nop	dword ptr [rax]
      70:      	movaps	xmm13, xmmword ptr [rcx + rax - 0xe0]
      79:      	movaps	xmmword ptr [rsp + 0x30], xmm13
      7f:      	movaps	xmm12, xmmword ptr [rcx + rax - 0xd0]
      88:      	movaps	xmm11, xmmword ptr [rcx + rax - 0xc0]
      91:      	movaps	xmm6, xmmword ptr [rcx + rax - 0xa0]
      99:      	movaps	xmmword ptr [rsp + 0x40], xmm6
      9e:      	movaps	xmm8, xmmword ptr [rcx + rax - 0x90]
      a7:      	movaps	xmmword ptr [rsp + 0x60], xmm8
      ad:      	movaps	xmm3, xmmword ptr [rcx + rax - 0x80]
      b2:      	movaps	xmmword ptr [rsp + 0x50], xmm3
      b7:      	movaps	xmm5, xmmword ptr [rcx + rax - 0x60]
      bc:      	movaps	xmmword ptr [rsp + 0x20], xmm5
      c1:      	movaps	xmm9, xmmword ptr [rcx + rax - 0x50]
      c7:      	movaps	xmm4, xmmword ptr [rcx + rax - 0x40]
      cc:      	movaps	xmm7, xmmword ptr [rcx + rax - 0x20]
      d1:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      d6:      	movaps	xmm2, xmmword ptr [rcx + rax - 0x10]
      db:      	movaps	xmmword ptr [rsp + 0x80], xmm2
      e3:      	movaps	xmm0, xmmword ptr [rcx + rax]
      e7:      	movaps	xmmword ptr [rsp + 0x70], xmm0
      ec:      	mulps	xmm0, xmm0
      ef:      	mulps	xmm2, xmm2
      f2:      	mulps	xmm3, xmm3
      f5:      	movaps	xmm1, xmm11
      f9:      	mulps	xmm1, xmm11
      fd:      	addps	xmm1, xmm3
     100:      	movaps	xmm3, xmm4
     103:      	movaps	xmm10, xmm4
     107:      	mulps	xmm3, xmm4
     10a:      	addps	xmm1, xmm3
     10d:      	movaps	xmm3, xmm8
     111:      	mulps	xmm3, xmm8
     115:      	addps	xmm1, xmm0
     118:      	movaps	xmm0, xmm12
     11c:      	movaps	xmm8, xmm12
     120:      	mulps	xmm0, xmm12
     124:      	addps	xmm0, xmm3
     127:      	movaps	xmm3, xmm9
     12b:      	mulps	xmm3, xmm9
     12f:      	addps	xmm0, xmm3
     132:      	movaps	xmm3, xmm6
     135:      	mulps	xmm3, xmm6
     138:      	addps	xmm0, xmm2
     13b:      	mulps	xmm13, xmm13
     13f:      	addps	xmm13, xmm3
     143:      	movaps	xmm2, xmm5
     146:      	mulps	xmm2, xmm5
     149:      	addps	xmm13, xmm2
     14d:      	movaps	xmm2, xmm7
     150:      	mulps	xmm2, xmm7
     153:      	addps	xmm13, xmm2
     157:      	movaps	xmm14, xmmword ptr [rcx + rax - 0xb0]
     160:      	movaps	xmm2, xmm14
     164:      	mulps	xmm2, xmm14
     168:      	movaps	xmm12, xmmword ptr [rcx + rax - 0xf0]
     171:      	movaps	xmm4, xmm12
     175:      	mulps	xmm4, xmm12
     179:      	addps	xmm4, xmm2
     17c:      	movaps	xmm15, xmmword ptr [rcx + rax - 0x70]
     182:      	movaps	xmm2, xmm15
     186:      	mulps	xmm2, xmm15
     18a:      	addps	xmm4, xmm2
     18d:      	movaps	xmm2, xmmword ptr [rcx + rax - 0x30]
     192:      	movaps	xmmword ptr [rsp], xmm2
     196:      	mulps	xmm2, xmm2
     199:      	addps	xmm4, xmm2
     19c:      	sqrtps	xmm1, xmm1
     19f:      	movaps	xmm6, xmmword ptr [rip] # 0x1a6 <dex_normalized_Quatf16_independent+0x1a6>
		00000000000001a2:  IMAGE_REL_AMD64_REL32	__xmm@34000000340000003400000034000000
     1a6:      	addps	xmm1, xmm6
     1a9:      	movaps	xmm5, xmmword ptr [rip] # 0x1b0 <dex_normalized_Quatf16_independent+0x1b0>
		00000000000001ac:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
     1b0:      	movaps	xmm3, xmm5
     1b3:      	divps	xmm3, xmm1
     1b6:      	sqrtps	xmm0, xmm0
     1b9:      	addps	xmm0, xmm6
     1bc:      	movaps	xmm2, xmm5
     1bf:      	divps	xmm2, xmm0
     1c2:      	sqrtps	xmm0, xmm13
     1c6:      	addps	xmm0, xmm6
     1c9:      	movaps	xmm1, xmm5
     1cc:      	divps	xmm1, xmm0
     1cf:      	sqrtps	xmm4, xmm4
     1d2:      	addps	xmm4, xmm6
     1d5:      	movaps	xmm0, xmm5
     1d8:      	divps	xmm0, xmm4
     1db:      	mulps	xmm11, xmm3
     1df:      	movaps	xmm13, xmmword ptr [rsp + 0x50]
     1e5:      	mulps	xmm13, xmm3
     1e9:      	mulps	xmm10, xmm3
     1ed:      	mulps	xmm3, xmmword ptr [rsp + 0x70]
     1f2:      	movaps	xmm7, xmm8
     1f6:      	mulps	xmm7, xmm2
     1f9:      	movaps	xmm8, xmmword ptr [rsp + 0x60]
     1ff:      	mulps	xmm8, xmm2
     203:      	mulps	xmm9, xmm2
     207:      	mulps	xmm2, xmmword ptr [rsp + 0x80]
     20f:      	movaps	xmm4, xmmword ptr [rsp + 0x30]
     214:      	mulps	xmm4, xmm1
     217:      	movaps	xmm6, xmmword ptr [rsp + 0x40]
     21c:      	mulps	xmm6, xmm1
     21f:      	movaps	xmm5, xmmword ptr [rsp + 0x20]
     224:      	mulps	xmm5, xmm1
     227:      	mulps	xmm1, xmmword ptr [rsp + 0x10]
     22c:      	mulps	xmm12, xmm0
     230:      	mulps	xmm14, xmm0
     234:      	mulps	xmm15, xmm0
     238:      	mulps	xmm0, xmmword ptr [rsp]
     23c:      	movaps	xmmword ptr [rdx + rax - 0xf0], xmm12
     245:      	movaps	xmmword ptr [rdx + rax - 0xe0], xmm4
     24d:      	movaps	xmmword ptr [rdx + rax - 0xd0], xmm7
     255:      	movaps	xmmword ptr [rdx + rax - 0xc0], xmm11
     25e:      	movaps	xmmword ptr [rdx + rax - 0xb0], xmm14
     267:      	movaps	xmmword ptr [rdx + rax - 0xa0], xmm6
     26f:      	movaps	xmmword ptr [rdx + rax - 0x90], xmm8
     278:      	movaps	xmmword ptr [rdx + rax - 0x80], xmm13
     27e:      	movaps	xmmword ptr [rdx + rax - 0x70], xmm15
     284:      	movaps	xmmword ptr [rdx + rax - 0x60], xmm5
     289:      	movaps	xmmword ptr [rdx + rax - 0x50], xmm9
     28f:      	movaps	xmmword ptr [rdx + rax - 0x40], xmm10
     295:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm0
     29a:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm1
     29f:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm2
     2a4:      	movaps	xmmword ptr [rdx + rax], xmm3
     2a8:      	add	rax, 0x100
     2ae:      	dec	r8
     2b1:      	jne	0x70 <dex_normalized_Quatf16_independent+0x70>
     2b7:      	movaps	xmm6, xmmword ptr [rsp + 0x90]
     2bf:      	movaps	xmm7, xmmword ptr [rsp + 0xa0]
     2c7:      	movaps	xmm8, xmmword ptr [rsp + 0xb0]
     2d0:      	movaps	xmm9, xmmword ptr [rsp + 0xc0]
     2d9:      	movaps	xmm10, xmmword ptr [rsp + 0xd0]
     2e2:      	movaps	xmm11, xmmword ptr [rsp + 0xe0]
     2eb:      	movaps	xmm12, xmmword ptr [rsp + 0xf0]
     2f4:      	movaps	xmm13, xmmword ptr [rsp + 0x100]
     2fd:      	movaps	xmm14, xmmword ptr [rsp + 0x110]
     306:      	movaps	xmm15, xmmword ptr [rsp + 0x120]
     30f:      	add	rsp, 0x138
     316:      	ret

0000000000000000 <mag_normalized_Quatf16_independent>:
       0:      	sub	rsp, 0x28
       4:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       9:      	movaps	xmmword ptr [rsp], xmm6
       d:      	test	r8, r8
      10:      	je	0x92b <mag_normalized_Quatf16_independent+0x92b>
      16:      	mov	rax, r8
      19:      	shl	rax, 0x8
      1d:      	lea	r9, [rdx + rax]
      21:      	add	rax, rcx
      24:      	cmp	rdx, rax
      27:      	setb	r10b
      2b:      	cmp	rcx, r9
      2e:      	setb	al
      31:      	and	al, r10b
      34:      	mov	r9d, 0xf0
      3a:      	jmp	0x448 <mag_normalized_Quatf16_independent+0x448>
      3f:      	nop
      40:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xf0]
      49:      	movaps	xmm1, xmm0
      4c:      	mulps	xmm1, xmm0
      4f:      	movaps	xmm2, xmm1
      52:      	movaps	xmm3, xmm1
      55:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      59:      	addss	xmm3, xmm1
      5d:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      61:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      64:      	addss	xmm3, xmm2
      68:      	addss	xmm3, xmm1
      6c:      	xorps	xmm1, xmm1
      6f:      	sqrtss	xmm1, xmm3
      73:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      77:      	divps	xmm0, xmm1
      7a:      	movups	xmmword ptr [rdx + r9 - 0xf0], xmm0
      83:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xe0]
      8c:      	movaps	xmm1, xmm0
      8f:      	mulps	xmm1, xmm0
      92:      	movaps	xmm2, xmm1
      95:      	movaps	xmm3, xmm1
      98:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      9c:      	addss	xmm3, xmm1
      a0:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      a4:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      a7:      	addss	xmm3, xmm2
      ab:      	addss	xmm3, xmm1
      af:      	xorps	xmm1, xmm1
      b2:      	sqrtss	xmm1, xmm3
      b6:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      ba:      	divps	xmm0, xmm1
      bd:      	movups	xmmword ptr [rdx + r9 - 0xe0], xmm0
      c6:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xd0]
      cf:      	movaps	xmm1, xmm0
      d2:      	mulps	xmm1, xmm0
      d5:      	movaps	xmm2, xmm1
      d8:      	movaps	xmm3, xmm1
      db:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      df:      	addss	xmm3, xmm1
      e3:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      e7:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      ea:      	addss	xmm3, xmm2
      ee:      	addss	xmm3, xmm1
      f2:      	xorps	xmm1, xmm1
      f5:      	sqrtss	xmm1, xmm3
      f9:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      fd:      	divps	xmm0, xmm1
     100:      	movups	xmmword ptr [rdx + r9 - 0xd0], xmm0
     109:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xc0]
     112:      	movaps	xmm1, xmm0
     115:      	mulps	xmm1, xmm0
     118:      	movaps	xmm2, xmm1
     11b:      	movaps	xmm3, xmm1
     11e:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     122:      	addss	xmm3, xmm1
     126:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     12a:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     12d:      	addss	xmm3, xmm2
     131:      	addss	xmm3, xmm1
     135:      	xorps	xmm1, xmm1
     138:      	sqrtss	xmm1, xmm3
     13c:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     140:      	divps	xmm0, xmm1
     143:      	movups	xmmword ptr [rdx + r9 - 0xc0], xmm0
     14c:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xb0]
     155:      	movaps	xmm1, xmm0
     158:      	mulps	xmm1, xmm0
     15b:      	movaps	xmm2, xmm1
     15e:      	movaps	xmm3, xmm1
     161:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     165:      	addss	xmm3, xmm1
     169:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     16d:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     170:      	addss	xmm3, xmm2
     174:      	addss	xmm3, xmm1
     178:      	xorps	xmm1, xmm1
     17b:      	sqrtss	xmm1, xmm3
     17f:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     183:      	divps	xmm0, xmm1
     186:      	movups	xmmword ptr [rdx + r9 - 0xb0], xmm0
     18f:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xa0]
     198:      	movaps	xmm1, xmm0
     19b:      	mulps	xmm1, xmm0
     19e:      	movaps	xmm2, xmm1
     1a1:      	movaps	xmm3, xmm1
     1a4:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     1a8:      	addss	xmm3, xmm1
     1ac:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     1b0:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     1b3:      	addss	xmm3, xmm2
     1b7:      	addss	xmm3, xmm1
     1bb:      	xorps	xmm1, xmm1
     1be:      	sqrtss	xmm1, xmm3
     1c2:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     1c6:      	divps	xmm0, xmm1
     1c9:      	movups	xmmword ptr [rdx + r9 - 0xa0], xmm0
     1d2:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x90]
     1db:      	movaps	xmm1, xmm0
     1de:      	mulps	xmm1, xmm0
     1e1:      	movaps	xmm2, xmm1
     1e4:      	movaps	xmm3, xmm1
     1e7:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     1eb:      	addss	xmm3, xmm1
     1ef:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     1f3:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     1f6:      	addss	xmm3, xmm2
     1fa:      	addss	xmm3, xmm1
     1fe:      	xorps	xmm1, xmm1
     201:      	sqrtss	xmm1, xmm3
     205:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     209:      	divps	xmm0, xmm1
     20c:      	movups	xmmword ptr [rdx + r9 - 0x90], xmm0
     215:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x80]
     21b:      	movaps	xmm1, xmm0
     21e:      	mulps	xmm1, xmm0
     221:      	movaps	xmm2, xmm1
     224:      	movaps	xmm3, xmm1
     227:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     22b:      	addss	xmm3, xmm1
     22f:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     233:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     236:      	addss	xmm3, xmm2
     23a:      	addss	xmm3, xmm1
     23e:      	xorps	xmm1, xmm1
     241:      	sqrtss	xmm1, xmm3
     245:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     249:      	divps	xmm0, xmm1
     24c:      	movups	xmmword ptr [rdx + r9 - 0x80], xmm0
     252:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x70]
     258:      	movaps	xmm1, xmm0
     25b:      	mulps	xmm1, xmm0
     25e:      	movaps	xmm2, xmm1
     261:      	movaps	xmm3, xmm1
     264:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     268:      	addss	xmm3, xmm1
     26c:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     270:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     273:      	addss	xmm3, xmm2
     277:      	addss	xmm3, xmm1
     27b:      	xorps	xmm1, xmm1
     27e:      	sqrtss	xmm1, xmm3
     282:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     286:      	divps	xmm0, xmm1
     289:      	movups	xmmword ptr [rdx + r9 - 0x70], xmm0
     28f:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x60]
     295:      	movaps	xmm1, xmm0
     298:      	mulps	xmm1, xmm0
     29b:      	movaps	xmm2, xmm1
     29e:      	movaps	xmm3, xmm1
     2a1:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     2a5:      	addss	xmm3, xmm1
     2a9:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     2ad:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     2b0:      	addss	xmm3, xmm2
     2b4:      	addss	xmm3, xmm1
     2b8:      	xorps	xmm1, xmm1
     2bb:      	sqrtss	xmm1, xmm3
     2bf:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     2c3:      	divps	xmm0, xmm1
     2c6:      	movups	xmmword ptr [rdx + r9 - 0x60], xmm0
     2cc:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x50]
     2d2:      	movaps	xmm1, xmm0
     2d5:      	mulps	xmm1, xmm0
     2d8:      	movaps	xmm2, xmm1
     2db:      	movaps	xmm3, xmm1
     2de:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     2e2:      	addss	xmm3, xmm1
     2e6:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     2ea:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     2ed:      	addss	xmm3, xmm2
     2f1:      	addss	xmm3, xmm1
     2f5:      	xorps	xmm1, xmm1
     2f8:      	sqrtss	xmm1, xmm3
     2fc:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     300:      	divps	xmm0, xmm1
     303:      	movups	xmmword ptr [rdx + r9 - 0x50], xmm0
     309:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x40]
     30f:      	movaps	xmm1, xmm0
     312:      	mulps	xmm1, xmm0
     315:      	movaps	xmm2, xmm1
     318:      	movaps	xmm3, xmm1
     31b:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     31f:      	addss	xmm3, xmm1
     323:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     327:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     32a:      	addss	xmm3, xmm2
     32e:      	addss	xmm3, xmm1
     332:      	xorps	xmm1, xmm1
     335:      	sqrtss	xmm1, xmm3
     339:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     33d:      	divps	xmm0, xmm1
     340:      	movups	xmmword ptr [rdx + r9 - 0x40], xmm0
     346:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x30]
     34c:      	movaps	xmm1, xmm0
     34f:      	mulps	xmm1, xmm0
     352:      	movaps	xmm2, xmm1
     355:      	movaps	xmm3, xmm1
     358:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     35c:      	addss	xmm3, xmm1
     360:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     364:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     367:      	addss	xmm3, xmm2
     36b:      	addss	xmm3, xmm1
     36f:      	xorps	xmm1, xmm1
     372:      	sqrtss	xmm1, xmm3
     376:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     37a:      	divps	xmm0, xmm1
     37d:      	movups	xmmword ptr [rdx + r9 - 0x30], xmm0
     383:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x20]
     389:      	movaps	xmm1, xmm0
     38c:      	mulps	xmm1, xmm0
     38f:      	movaps	xmm2, xmm1
     392:      	movaps	xmm3, xmm1
     395:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     399:      	addss	xmm3, xmm1
     39d:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     3a1:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     3a4:      	addss	xmm3, xmm2
     3a8:      	addss	xmm3, xmm1
     3ac:      	xorps	xmm1, xmm1
     3af:      	sqrtss	xmm1, xmm3
     3b3:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     3b7:      	divps	xmm0, xmm1
     3ba:      	movups	xmmword ptr [rdx + r9 - 0x20], xmm0
     3c0:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x10]
     3c6:      	movaps	xmm1, xmm0
     3c9:      	mulps	xmm1, xmm0
     3cc:      	movaps	xmm2, xmm1
     3cf:      	movaps	xmm3, xmm1
     3d2:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     3d6:      	addss	xmm3, xmm1
     3da:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     3de:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     3e1:      	addss	xmm3, xmm2
     3e5:      	addss	xmm3, xmm1
     3e9:      	xorps	xmm1, xmm1
     3ec:      	sqrtss	xmm1, xmm3
     3f0:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     3f4:      	divps	xmm0, xmm1
     3f7:      	movups	xmmword ptr [rdx + r9 - 0x10], xmm0
     3fd:      	movups	xmm0, xmmword ptr [rcx + r9]
     402:      	movaps	xmm1, xmm0
     405:      	mulps	xmm1, xmm0
     408:      	movaps	xmm2, xmm1
     40b:      	movaps	xmm3, xmm1
     40e:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     412:      	addss	xmm3, xmm1
     416:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     41a:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     41d:      	addss	xmm3, xmm2
     421:      	addss	xmm3, xmm1
     425:      	xorps	xmm1, xmm1
     428:      	sqrtss	xmm1, xmm3
     42c:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     430:      	divps	xmm0, xmm1
     433:      	movups	xmmword ptr [rdx + r9], xmm0
     438:      	add	r9, 0x100
     43f:      	dec	r8
     442:      	je	0x92b <mag_normalized_Quatf16_independent+0x92b>
     448:      	test	al, al
     44a:      	jne	0x40 <mag_normalized_Quatf16_independent+0x40>
     450:      	movss	xmm0, dword ptr [rcx + r9 - 0xc0]
     45a:      	movss	xmm1, dword ptr [rcx + r9 - 0xd0]
     464:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     467:      	movss	xmm2, dword ptr [rcx + r9 - 0xe0]
     471:      	movss	xmm0, dword ptr [rcx + r9 - 0xf0]
     47b:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     47e:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     481:      	movss	xmm1, dword ptr [rcx + r9 - 0xec]
     48b:      	movss	xmm2, dword ptr [rcx + r9 - 0xe8]
     495:      	movss	xmm3, dword ptr [rcx + r9 - 0xe4]
     49f:      	movss	xmm4, dword ptr [rcx + r9 - 0xbc]
     4a9:      	movss	xmm5, dword ptr [rcx + r9 - 0xcc]
     4b3:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     4b6:      	movss	xmm4, dword ptr [rcx + r9 - 0xdc]
     4c0:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     4c3:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     4c6:      	movss	xmm4, dword ptr [rcx + r9 - 0xb8]
     4d0:      	movss	xmm5, dword ptr [rcx + r9 - 0xc8]
     4da:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     4dd:      	movss	xmm4, dword ptr [rcx + r9 - 0xd8]
     4e7:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     4ea:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     4ed:      	movaps	xmm4, xmm0
     4f0:      	mulps	xmm4, xmm0
     4f3:      	movaps	xmm5, xmm1
     4f6:      	mulps	xmm5, xmm1
     4f9:      	addps	xmm5, xmm4
     4fc:      	movaps	xmm4, xmm2
     4ff:      	mulps	xmm4, xmm2
     502:      	addps	xmm4, xmm5
     505:      	movss	xmm5, dword ptr [rcx + r9 - 0xb4]
     50f:      	movss	xmm6, dword ptr [rcx + r9 - 0xc4]
     519:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     51c:      	movss	xmm5, dword ptr [rcx + r9 - 0xd4]
     526:      	unpcklps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0],xmm3[1],xmm5[1]
     529:      	movlhps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     52c:      	movaps	xmm5, xmm3
     52f:      	mulps	xmm5, xmm3
     532:      	addps	xmm5, xmm4
     535:      	sqrtps	xmm4, xmm5
     538:      	divps	xmm1, xmm4
     53b:      	divps	xmm0, xmm4
     53e:      	divps	xmm2, xmm4
     541:      	divps	xmm3, xmm4
     544:      	movaps	xmm4, xmm3
     547:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     54a:      	movaps	xmm5, xmm0
     54d:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     550:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     554:      	movaps	xmm4, xmm2
     557:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     55a:      	movaps	xmm6, xmm1
     55d:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     561:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     565:      	movaps	xmm4, xmm3
     568:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     56c:      	movaps	xmm7, xmm0
     56f:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     572:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     576:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     579:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     57d:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     581:      	movups	xmmword ptr [rdx + r9 - 0xc0], xmm1
     58a:      	movups	xmmword ptr [rdx + r9 - 0xd0], xmm7
     593:      	movups	xmmword ptr [rdx + r9 - 0xe0], xmm6
     59c:      	movups	xmmword ptr [rdx + r9 - 0xf0], xmm5
     5a5:      	movss	xmm0, dword ptr [rcx + r9 - 0x80]
     5ac:      	movss	xmm1, dword ptr [rcx + r9 - 0x90]
     5b6:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     5b9:      	movss	xmm2, dword ptr [rcx + r9 - 0xa0]
     5c3:      	movss	xmm0, dword ptr [rcx + r9 - 0xb0]
     5cd:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     5d0:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     5d3:      	movss	xmm1, dword ptr [rcx + r9 - 0xac]
     5dd:      	movss	xmm2, dword ptr [rcx + r9 - 0xa8]
     5e7:      	movss	xmm3, dword ptr [rcx + r9 - 0xa4]
     5f1:      	movss	xmm4, dword ptr [rcx + r9 - 0x7c]
     5f8:      	movss	xmm5, dword ptr [rcx + r9 - 0x8c]
     602:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     605:      	movss	xmm4, dword ptr [rcx + r9 - 0x9c]
     60f:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     612:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     615:      	movss	xmm4, dword ptr [rcx + r9 - 0x78]
     61c:      	movss	xmm5, dword ptr [rcx + r9 - 0x88]
     626:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     629:      	movss	xmm4, dword ptr [rcx + r9 - 0x98]
     633:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     636:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     639:      	movaps	xmm4, xmm0
     63c:      	mulps	xmm4, xmm0
     63f:      	movaps	xmm5, xmm1
     642:      	mulps	xmm5, xmm1
     645:      	addps	xmm5, xmm4
     648:      	movaps	xmm4, xmm2
     64b:      	mulps	xmm4, xmm2
     64e:      	addps	xmm4, xmm5
     651:      	movss	xmm5, dword ptr [rcx + r9 - 0x74]
     658:      	movss	xmm6, dword ptr [rcx + r9 - 0x84]
     662:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     665:      	movss	xmm5, dword ptr [rcx + r9 - 0x94]
     66f:      	unpcklps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0],xmm3[1],xmm5[1]
     672:      	movlhps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     675:      	movaps	xmm5, xmm3
     678:      	mulps	xmm5, xmm3
     67b:      	addps	xmm5, xmm4
     67e:      	sqrtps	xmm4, xmm5
     681:      	divps	xmm1, xmm4
     684:      	divps	xmm0, xmm4
     687:      	divps	xmm2, xmm4
     68a:      	divps	xmm3, xmm4
     68d:      	movaps	xmm4, xmm3
     690:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     693:      	movaps	xmm5, xmm0
     696:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     699:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     69d:      	movaps	xmm4, xmm2
     6a0:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     6a3:      	movaps	xmm6, xmm1
     6a6:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     6aa:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     6ae:      	movaps	xmm4, xmm3
     6b1:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     6b5:      	movaps	xmm7, xmm0
     6b8:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     6bb:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     6bf:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     6c2:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     6c6:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     6ca:      	movups	xmmword ptr [rdx + r9 - 0x80], xmm1
     6d0:      	movups	xmmword ptr [rdx + r9 - 0x90], xmm7
     6d9:      	movups	xmmword ptr [rdx + r9 - 0xa0], xmm6
     6e2:      	movups	xmmword ptr [rdx + r9 - 0xb0], xmm5
     6eb:      	movss	xmm0, dword ptr [rcx + r9 - 0x40]
     6f2:      	movss	xmm1, dword ptr [rcx + r9 - 0x50]
     6f9:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     6fc:      	movss	xmm2, dword ptr [rcx + r9 - 0x60]
     703:      	movss	xmm0, dword ptr [rcx + r9 - 0x70]
     70a:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     70d:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     710:      	movss	xmm1, dword ptr [rcx + r9 - 0x6c]
     717:      	movss	xmm2, dword ptr [rcx + r9 - 0x68]
     71e:      	movss	xmm3, dword ptr [rcx + r9 - 0x64]
     725:      	movss	xmm4, dword ptr [rcx + r9 - 0x3c]
     72c:      	movss	xmm5, dword ptr [rcx + r9 - 0x4c]
     733:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     736:      	movss	xmm4, dword ptr [rcx + r9 - 0x5c]
     73d:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     740:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     743:      	movss	xmm4, dword ptr [rcx + r9 - 0x38]
     74a:      	movss	xmm5, dword ptr [rcx + r9 - 0x48]
     751:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     754:      	movss	xmm4, dword ptr [rcx + r9 - 0x58]
     75b:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     75e:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     761:      	movaps	xmm4, xmm0
     764:      	mulps	xmm4, xmm0
     767:      	movaps	xmm5, xmm1
     76a:      	mulps	xmm5, xmm1
     76d:      	addps	xmm5, xmm4
     770:      	movaps	xmm4, xmm2
     773:      	mulps	xmm4, xmm2
     776:      	addps	xmm4, xmm5
     779:      	movss	xmm5, dword ptr [rcx + r9 - 0x34]
     780:      	movss	xmm6, dword ptr [rcx + r9 - 0x44]
     787:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     78a:      	movss	xmm5, dword ptr [rcx + r9 - 0x54]
     791:      	unpcklps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0],xmm3[1],xmm5[1]
     794:      	movlhps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     797:      	movaps	xmm5, xmm3
     79a:      	mulps	xmm5, xmm3
     79d:      	addps	xmm5, xmm4
     7a0:      	sqrtps	xmm4, xmm5
     7a3:      	divps	xmm1, xmm4
     7a6:      	divps	xmm0, xmm4
     7a9:      	divps	xmm2, xmm4
     7ac:      	divps	xmm3, xmm4
     7af:      	movaps	xmm4, xmm3
     7b2:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     7b5:      	movaps	xmm5, xmm0
     7b8:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     7bb:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     7bf:      	movaps	xmm4, xmm2
     7c2:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     7c5:      	movaps	xmm6, xmm1
     7c8:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     7cc:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     7d0:      	movaps	xmm4, xmm3
     7d3:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     7d7:      	movaps	xmm7, xmm0
     7da:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     7dd:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     7e1:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     7e4:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     7e8:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     7ec:      	movups	xmmword ptr [rdx + r9 - 0x40], xmm1
     7f2:      	movups	xmmword ptr [rdx + r9 - 0x50], xmm7
     7f8:      	movups	xmmword ptr [rdx + r9 - 0x60], xmm6
     7fe:      	movups	xmmword ptr [rdx + r9 - 0x70], xmm5
     804:      	movss	xmm0, dword ptr [rcx + r9]
     80a:      	movss	xmm1, dword ptr [rcx + r9 - 0x10]
     811:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     814:      	movss	xmm2, dword ptr [rcx + r9 - 0x20]
     81b:      	movss	xmm0, dword ptr [rcx + r9 - 0x30]
     822:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     825:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     828:      	movss	xmm1, dword ptr [rcx + r9 - 0x2c]
     82f:      	movss	xmm2, dword ptr [rcx + r9 - 0x28]
     836:      	movss	xmm3, dword ptr [rcx + r9 - 0x24]
     83d:      	movss	xmm4, dword ptr [rcx + r9 + 0x4]
     844:      	movss	xmm5, dword ptr [rcx + r9 - 0xc]
     84b:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     84e:      	movss	xmm4, dword ptr [rcx + r9 - 0x1c]
     855:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     858:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     85b:      	movss	xmm4, dword ptr [rcx + r9 + 0x8]
     862:      	movss	xmm5, dword ptr [rcx + r9 - 0x8]
     869:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     86c:      	movss	xmm4, dword ptr [rcx + r9 - 0x18]
     873:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     876:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     879:      	movaps	xmm4, xmm0
     87c:      	mulps	xmm4, xmm0
     87f:      	movaps	xmm5, xmm1
     882:      	mulps	xmm5, xmm1
     885:      	addps	xmm5, xmm4
     888:      	movaps	xmm4, xmm2
     88b:      	mulps	xmm4, xmm2
     88e:      	addps	xmm4, xmm5
     891:      	movss	xmm5, dword ptr [rcx + r9 + 0xc]
     898:      	movss	xmm6, dword ptr [rcx + r9 - 0x4]
     89f:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     8a2:      	movss	xmm5, dword ptr [rcx + r9 - 0x14]
     8a9:      	unpcklps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0],xmm3[1],xmm5[1]
     8ac:      	movlhps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     8af:      	movaps	xmm5, xmm3
     8b2:      	mulps	xmm5, xmm3
     8b5:      	addps	xmm5, xmm4
     8b8:      	sqrtps	xmm4, xmm5
     8bb:      	divps	xmm1, xmm4
     8be:      	divps	xmm0, xmm4
     8c1:      	divps	xmm2, xmm4
     8c4:      	divps	xmm3, xmm4
     8c7:      	movaps	xmm4, xmm3
     8ca:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     8cd:      	movaps	xmm5, xmm0
     8d0:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     8d3:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     8d7:      	movaps	xmm4, xmm2
     8da:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     8dd:      	movaps	xmm6, xmm1
     8e0:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     8e4:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     8e8:      	movaps	xmm4, xmm3
     8eb:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     8ef:      	movaps	xmm7, xmm0
     8f2:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     8f5:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     8f9:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     8fc:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     900:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     904:      	movups	xmmword ptr [rdx + r9], xmm1
     909:      	movups	xmmword ptr [rdx + r9 - 0x10], xmm7
     90f:      	movups	xmmword ptr [rdx + r9 - 0x20], xmm6
     915:      	movups	xmmword ptr [rdx + r9 - 0x30], xmm5
     91b:      	add	r9, 0x100
     922:      	dec	r8
     925:      	jne	0x448 <mag_normalized_Quatf16_independent+0x448>
     92b:      	movaps	xmm6, xmmword ptr [rsp]
     92f:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     934:      	add	rsp, 0x28
     938:      	ret

0000000000000000 <dex_rotate_Quatf4_independent>:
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
      40:      	je	0x145 <dex_rotate_Quatf4_independent+0x145>
      46:      	add	rcx, 0x70
      4a:      	add	rdx, 0x20
      4e:      	xorps	xmm0, xmm0
      51:      	movaps	xmm1, xmmword ptr [rip] # 0x58 <dex_rotate_Quatf4_independent+0x58>
		0000000000000054:  IMAGE_REL_AMD64_REL32	__xmm@bf800000bf800000bf800000bf800000
      58:      	nop	dword ptr [rax + rax]
      60:      	movaps	xmm2, xmmword ptr [rcx - 0x10]
      64:      	movaps	xmm4, xmmword ptr [rcx - 0x20]
      68:      	movaps	xmm8, xmmword ptr [rcx - 0x70]
      6d:      	movaps	xmm5, xmmword ptr [rcx - 0x60]
      71:      	movaps	xmm6, xmmword ptr [rcx - 0x50]
      75:      	movaps	xmm3, xmmword ptr [rcx - 0x30]
      79:      	movaps	xmm7, xmmword ptr [rcx - 0x40]
      7d:      	mulps	xmm7, xmm0
      80:      	movaps	xmm9, xmm2
      84:      	mulps	xmm9, xmm6
      88:      	movaps	xmm11, xmm4
      8c:      	mulps	xmm11, xmm5
      90:      	movaps	xmm10, xmm3
      94:      	mulps	xmm10, xmm8
      98:      	addps	xmm10, xmm11
      9c:      	addps	xmm10, xmm9
      a0:      	addps	xmm10, xmm7
      a4:      	addps	xmm10, xmm10
      a8:      	movaps	xmm12, xmm3
      ac:      	mulps	xmm12, xmm10
      b0:      	movaps	xmm11, xmm4
      b4:      	mulps	xmm11, xmm10
      b8:      	mulps	xmm10, xmm2
      bc:      	movaps	xmm7, xmmword ptr [rcx]
      bf:      	movaps	xmm9, xmm7
      c3:      	addps	xmm9, xmm7
      c7:      	mulps	xmm7, xmm9
      cb:      	addps	xmm7, xmm1
      ce:      	movaps	xmm14, xmm2
      d2:      	movaps	xmm13, xmm4
      d6:      	mulps	xmm2, xmm8
      da:      	mulps	xmm4, xmm8
      de:      	mulps	xmm8, xmm7
      e2:      	addps	xmm8, xmm12
      e6:      	movaps	xmm12, xmm5
      ea:      	mulps	xmm12, xmm7
      ee:      	addps	xmm12, xmm11
      f2:      	mulps	xmm7, xmm6
      f5:      	addps	xmm7, xmm10
      f9:      	mulps	xmm14, xmm5
      fd:      	mulps	xmm13, xmm6
     101:      	subps	xmm13, xmm14
     105:      	mulps	xmm6, xmm3
     108:      	subps	xmm2, xmm6
     10b:      	mulps	xmm3, xmm5
     10e:      	subps	xmm3, xmm4
     111:      	mulps	xmm13, xmm9
     115:      	addps	xmm13, xmm8
     119:      	mulps	xmm2, xmm9
     11d:      	addps	xmm2, xmm12
     121:      	mulps	xmm3, xmm9
     125:      	addps	xmm3, xmm7
     128:      	movaps	xmmword ptr [rdx - 0x20], xmm13
     12d:      	movaps	xmmword ptr [rdx - 0x10], xmm2
     131:      	movaps	xmmword ptr [rdx], xmm3
     134:      	sub	rcx, -0x80
     138:      	add	rdx, 0x30
     13c:      	dec	r8
     13f:      	jne	0x60 <dex_rotate_Quatf4_independent+0x60>
     145:      	movaps	xmm6, xmmword ptr [rsp]
     149:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     14e:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     154:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     15a:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     160:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     166:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     16c:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     172:      	movaps	xmm14, xmmword ptr [rsp + 0x80]
     17b:      	add	rsp, 0x98
     182:      	ret

0000000000000000 <mag_rotate_Quatf4_independent>:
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
      37:      	je	0x34b <mag_rotate_Quatf4_independent+0x34b>
      3d:      	cmp	r8, 0x4
      41:      	jb	0x6a <mag_rotate_Quatf4_independent+0x6a>
      43:      	mov	rax, r8
      46:      	shl	rax, 0x7
      4a:      	add	rax, rcx
      4d:      	cmp	rdx, rax
      50:      	jae	0x380 <mag_rotate_Quatf4_independent+0x380>
      56:      	lea	rax, [r8 + 2*r8]
      5a:      	shl	rax, 0x4
      5e:      	add	rax, rdx
      61:      	cmp	rcx, rax
      64:      	jae	0x380 <mag_rotate_Quatf4_independent+0x380>
      6a:      	xor	eax, eax
      6c:      	mov	r9, rax
      6f:      	shl	r9, 0x7
      73:      	add	rcx, r9
      76:      	add	rcx, 0x7c
      7a:      	lea	r9, [rax + 2*rax]
      7e:      	shl	r9, 0x4
      82:      	add	rdx, r9
      85:      	add	rdx, 0x2c
      89:      	sub	r8, rax
      8c:      	nop	dword ptr [rax]
      90:      	movss	xmm4, dword ptr [rcx - 0x74]
      95:      	movss	xmm2, dword ptr [rcx - 0x3c]
      9a:      	movss	xmm0, dword ptr [rcx - 0x30]
      9f:      	movsd	xmm3, qword ptr [rcx - 0x38]
      a4:      	movsd	xmm6, qword ptr [rcx - 0x7c]
      a9:      	movsd	xmm7, qword ptr [rcx - 0x78]
      ae:      	movaps	xmm1, xmm6
      b1:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
      b5:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
      b9:      	movaps	xmm5, xmm2
      bc:      	mulps	xmm1, xmm3
      bf:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
      c3:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
      c7:      	mulps	xmm7, xmm5
      ca:      	subps	xmm1, xmm7
      cd:      	addps	xmm1, xmm1
      d0:      	movaps	xmm7, xmm0
      d3:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
      d6:      	movaps	xmm8, xmm6
      da:      	mulps	xmm7, xmm1
      dd:      	addps	xmm7, xmm6
      e0:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
      e4:      	mulss	xmm6, xmm2
      e8:      	mulss	xmm8, xmm3
      ed:      	subss	xmm6, xmm8
      f2:      	addss	xmm6, xmm6
      f6:      	mulss	xmm0, xmm6
      fa:      	movaps	xmm8, xmm6
      fe:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     102:      	mulps	xmm8, xmm3
     106:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     10a:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     10e:      	mulps	xmm6, xmm5
     111:      	addss	xmm0, xmm4
     115:      	subps	xmm8, xmm6
     119:      	mulss	xmm3, xmm1
     11d:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     121:      	addps	xmm8, xmm7
     125:      	mulss	xmm1, xmm2
     129:      	subss	xmm1, xmm3
     12d:      	addss	xmm1, xmm0
     131:      	movlps	qword ptr [rdx - 0x2c], xmm8
     136:      	movss	dword ptr [rdx - 0x24], xmm1
     13b:      	movss	xmm4, dword ptr [rcx - 0x64]
     140:      	movss	xmm2, dword ptr [rcx - 0x2c]
     145:      	movss	xmm0, dword ptr [rcx - 0x20]
     14a:      	movsd	xmm3, qword ptr [rcx - 0x28]
     14f:      	movsd	xmm6, qword ptr [rcx - 0x6c]
     154:      	movsd	xmm7, qword ptr [rcx - 0x68]
     159:      	movaps	xmm1, xmm6
     15c:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     160:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     164:      	movaps	xmm5, xmm2
     167:      	mulps	xmm1, xmm3
     16a:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     16e:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     172:      	mulps	xmm7, xmm5
     175:      	subps	xmm1, xmm7
     178:      	addps	xmm1, xmm1
     17b:      	movaps	xmm7, xmm0
     17e:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     181:      	movaps	xmm8, xmm6
     185:      	mulps	xmm7, xmm1
     188:      	addps	xmm7, xmm6
     18b:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     18f:      	mulss	xmm6, xmm2
     193:      	mulss	xmm8, xmm3
     198:      	subss	xmm6, xmm8
     19d:      	addss	xmm6, xmm6
     1a1:      	mulss	xmm0, xmm6
     1a5:      	movaps	xmm8, xmm6
     1a9:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     1ad:      	mulps	xmm8, xmm3
     1b1:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     1b5:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     1b9:      	mulps	xmm6, xmm5
     1bc:      	addss	xmm0, xmm4
     1c0:      	subps	xmm8, xmm6
     1c4:      	mulss	xmm3, xmm1
     1c8:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     1cc:      	addps	xmm8, xmm7
     1d0:      	mulss	xmm1, xmm2
     1d4:      	subss	xmm1, xmm3
     1d8:      	addss	xmm1, xmm0
     1dc:      	movlps	qword ptr [rdx - 0x20], xmm8
     1e1:      	movss	dword ptr [rdx - 0x18], xmm1
     1e6:      	movss	xmm4, dword ptr [rcx - 0x54]
     1eb:      	movss	xmm2, dword ptr [rcx - 0x1c]
     1f0:      	movss	xmm0, dword ptr [rcx - 0x10]
     1f5:      	movsd	xmm3, qword ptr [rcx - 0x18]
     1fa:      	movsd	xmm6, qword ptr [rcx - 0x5c]
     1ff:      	movsd	xmm7, qword ptr [rcx - 0x58]
     204:      	movaps	xmm1, xmm6
     207:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     20b:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     20f:      	movaps	xmm5, xmm2
     212:      	mulps	xmm1, xmm3
     215:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     219:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     21d:      	mulps	xmm7, xmm5
     220:      	subps	xmm1, xmm7
     223:      	addps	xmm1, xmm1
     226:      	movaps	xmm7, xmm0
     229:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     22c:      	movaps	xmm8, xmm6
     230:      	mulps	xmm7, xmm1
     233:      	addps	xmm7, xmm6
     236:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     23a:      	mulss	xmm6, xmm2
     23e:      	mulss	xmm8, xmm3
     243:      	subss	xmm6, xmm8
     248:      	addss	xmm6, xmm6
     24c:      	mulss	xmm0, xmm6
     250:      	movaps	xmm8, xmm6
     254:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     258:      	mulps	xmm8, xmm3
     25c:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     260:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     264:      	mulps	xmm6, xmm5
     267:      	addss	xmm0, xmm4
     26b:      	subps	xmm8, xmm6
     26f:      	mulss	xmm3, xmm1
     273:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     277:      	addps	xmm8, xmm7
     27b:      	mulss	xmm1, xmm2
     27f:      	subss	xmm1, xmm3
     283:      	addss	xmm1, xmm0
     287:      	movlps	qword ptr [rdx - 0x14], xmm8
     28c:      	movss	dword ptr [rdx - 0xc], xmm1
     291:      	movss	xmm4, dword ptr [rcx - 0x44]
     296:      	movss	xmm2, dword ptr [rcx - 0xc]
     29b:      	movss	xmm0, dword ptr [rcx]
     29f:      	movsd	xmm3, qword ptr [rcx - 0x8]
     2a4:      	movsd	xmm6, qword ptr [rcx - 0x4c]
     2a9:      	movsd	xmm7, qword ptr [rcx - 0x48]
     2ae:      	movaps	xmm1, xmm6
     2b1:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     2b5:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     2b9:      	movaps	xmm5, xmm2
     2bc:      	mulps	xmm1, xmm3
     2bf:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     2c3:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     2c7:      	mulps	xmm7, xmm5
     2ca:      	subps	xmm1, xmm7
     2cd:      	addps	xmm1, xmm1
     2d0:      	movaps	xmm7, xmm0
     2d3:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     2d6:      	movaps	xmm8, xmm6
     2da:      	mulps	xmm7, xmm1
     2dd:      	addps	xmm7, xmm6
     2e0:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     2e4:      	mulss	xmm6, xmm2
     2e8:      	mulss	xmm8, xmm3
     2ed:      	subss	xmm6, xmm8
     2f2:      	addss	xmm6, xmm6
     2f6:      	mulss	xmm0, xmm6
     2fa:      	movaps	xmm8, xmm6
     2fe:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     302:      	mulps	xmm8, xmm3
     306:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     30a:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     30e:      	mulps	xmm6, xmm5
     311:      	addss	xmm0, xmm4
     315:      	subps	xmm8, xmm6
     319:      	mulss	xmm3, xmm1
     31d:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     321:      	addps	xmm8, xmm7
     325:      	mulss	xmm1, xmm2
     329:      	subss	xmm1, xmm3
     32d:      	addss	xmm1, xmm0
     331:      	movlps	qword ptr [rdx - 0x8], xmm8
     336:      	movss	dword ptr [rdx], xmm1
     33a:      	sub	rcx, -0x80
     33e:      	add	rdx, 0x30
     342:      	dec	r8
     345:      	jne	0x90 <mag_rotate_Quatf4_independent+0x90>
     34b:      	movaps	xmm6, xmmword ptr [rsp]
     34f:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     354:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     35a:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     360:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     366:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     36c:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     372:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     378:      	add	rsp, 0x88
     37f:      	ret
     380:      	mov	rax, r8
     383:      	and	rax, -0x4
     387:      	lea	r9, [rcx + 0x1fc]
     38e:      	mov	r10, rax
     391:      	mov	r11, rdx
     394:      	nop	word ptr cs:[rax + rax]
     3a0:      	movss	xmm2, dword ptr [r9 - 0x7c]
     3a6:      	movss	xmm0, dword ptr [r9 - 0xfc]
     3af:      	movss	xmm3, dword ptr [r9 - 0x17c]
     3b8:      	movss	xmm1, dword ptr [r9 - 0x1fc]
     3c1:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     3c4:      	movss	xmm4, dword ptr [r9 - 0x1f8]
     3cd:      	movss	xmm6, dword ptr [r9 - 0x1f4]
     3d6:      	movss	xmm2, dword ptr [r9 - 0x1bc]
     3df:      	unpcklps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0],xmm1[1],xmm3[1]
     3e2:      	movss	xmm3, dword ptr [r9 - 0x78]
     3e8:      	movss	xmm5, dword ptr [r9 - 0xf8]
     3f1:      	movss	xmm7, dword ptr [r9 - 0x178]
     3fa:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     3fd:      	unpcklps	xmm4, xmm7              # xmm4 = xmm4[0],xmm7[0],xmm4[1],xmm7[1]
     400:      	movss	xmm3, dword ptr [r9 - 0x74]
     406:      	movss	xmm7, dword ptr [r9 - 0xf4]
     40f:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     412:      	movss	xmm3, dword ptr [r9 - 0x174]
     41b:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     41e:      	movss	xmm3, dword ptr [r9 - 0x38]
     424:      	movlhps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0]
     427:      	movss	xmm0, dword ptr [r9 - 0xb8]
     430:      	unpcklps	xmm0, xmm3              # xmm0 = xmm0[0],xmm3[0],xmm0[1],xmm3[1]
     433:      	movss	xmm3, dword ptr [r9 - 0x138]
     43c:      	movlhps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     43f:      	movss	xmm5, dword ptr [r9 - 0x1b8]
     448:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     44b:      	movss	xmm3, dword ptr [r9 - 0x34]
     451:      	movlhps	xmm6, xmm7              # xmm6 = xmm6[0],xmm7[0]
     454:      	movss	xmm7, dword ptr [r9 - 0xb4]
     45d:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     460:      	movss	xmm8, dword ptr [r9 - 0x134]
     469:      	movlhps	xmm5, xmm0              # xmm5 = xmm5[0],xmm0[0]
     46c:      	movss	xmm3, dword ptr [r9 - 0x1b4]
     475:      	unpcklps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0],xmm3[1],xmm8[1]
     479:      	movss	xmm0, dword ptr [r9 - 0x3c]
     47f:      	movlhps	xmm3, xmm7              # xmm3 = xmm3[0],xmm7[0]
     482:      	movss	xmm7, dword ptr [r9 - 0xbc]
     48b:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     48e:      	movss	xmm8, dword ptr [r9 - 0x13c]
     497:      	movaps	xmm0, xmm1
     49a:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     49e:      	movlhps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0]
     4a1:      	movaps	xmm8, xmm6
     4a5:      	mulps	xmm0, xmm3
     4a8:      	mulps	xmm8, xmm2
     4ac:      	movaps	xmm7, xmm4
     4af:      	mulps	xmm7, xmm2
     4b2:      	subps	xmm0, xmm8
     4b6:      	movaps	xmm8, xmm1
     4ba:      	mulps	xmm8, xmm5
     4be:      	movss	xmm9, dword ptr [r9 - 0x30]
     4c4:      	subps	xmm7, xmm8
     4c8:      	movss	xmm10, dword ptr [r9 - 0xb0]
     4d1:      	movss	xmm11, dword ptr [r9 - 0x130]
     4da:      	movss	xmm8, dword ptr [r9 - 0x1b0]
     4e3:      	unpcklps	xmm10, xmm9             # xmm10 = xmm10[0],xmm9[0],xmm10[1],xmm9[1]
     4e7:      	unpcklps	xmm8, xmm11             # xmm8 = xmm8[0],xmm11[0],xmm8[1],xmm11[1]
     4eb:      	movlhps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0]
     4ef:      	movaps	xmm9, xmm8
     4f3:      	addps	xmm7, xmm7
     4f6:      	movaps	xmm10, xmm8
     4fa:      	mulps	xmm8, xmm7
     4fe:      	addps	xmm8, xmm6
     502:      	addps	xmm0, xmm0
     505:      	mulps	xmm10, xmm0
     509:      	addps	xmm10, xmm4
     50d:      	mulps	xmm6, xmm5
     510:      	mulps	xmm4, xmm3
     513:      	subps	xmm6, xmm4
     516:      	addps	xmm6, xmm6
     519:      	mulps	xmm9, xmm6
     51d:      	movaps	xmm4, xmm3
     520:      	mulps	xmm3, xmm6
     523:      	mulps	xmm6, xmm5
     526:      	mulps	xmm5, xmm7
     529:      	mulps	xmm4, xmm0
     52c:      	addps	xmm9, xmm1
     530:      	subps	xmm5, xmm4
     533:      	mulps	xmm7, xmm2
     536:      	subps	xmm3, xmm7
     539:      	addps	xmm5, xmm9
     53d:      	addps	xmm3, xmm10
     541:      	mulps	xmm0, xmm2
     544:      	subps	xmm0, xmm6
     547:      	addps	xmm0, xmm8
     54b:      	movss	dword ptr [r11], xmm5
     550:      	movss	dword ptr [r11 + 0x4], xmm3
     556:      	movaps	xmm1, xmm3
     559:      	shufps	xmm1, xmm5, 0x11        # xmm1 = xmm1[1,0],xmm5[1,0]
     55d:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
     561:      	movaps	xmm2, xmm5
     564:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     567:      	movlps	qword ptr [r11 + 0x30], xmm1
     56c:      	movlps	qword ptr [r11 + 0x60], xmm2
     571:      	shufps	xmm3, xmm5, 0xff        # xmm3 = xmm3[3,3],xmm5[3,3]
     575:      	shufps	xmm3, xmm5, 0xe2        # xmm3 = xmm3[2,0],xmm5[2,3]
     579:      	movlps	qword ptr [r11 + 0x90], xmm3
     581:      	movss	dword ptr [r11 + 0x8], xmm0
     587:      	movss	xmm2, dword ptr [r9 - 0x6c]
     58d:      	movss	xmm3, dword ptr [r9 - 0xec]
     596:      	movss	xmm4, dword ptr [r9 - 0x16c]
     59f:      	movss	xmm1, dword ptr [r9 - 0x1ec]
     5a8:      	movss	xmm5, dword ptr [r9 - 0x1e8]
     5b1:      	movss	xmm7, dword ptr [r9 - 0x1e4]
     5ba:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     5bd:      	movss	xmm2, dword ptr [r9 - 0x1ac]
     5c6:      	movss	xmm6, dword ptr [r9 - 0x68]
     5cc:      	movss	xmm8, dword ptr [r9 - 0xe8]
     5d5:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     5d8:      	unpcklps	xmm8, xmm6              # xmm8 = xmm8[0],xmm6[0],xmm8[1],xmm6[1]
     5dc:      	movss	xmm4, dword ptr [r9 - 0x168]
     5e5:      	movss	xmm6, dword ptr [r9 - 0x64]
     5eb:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     5ee:      	movss	xmm4, dword ptr [r9 - 0xe4]
     5f7:      	unpcklps	xmm4, xmm6              # xmm4 = xmm4[0],xmm6[0],xmm4[1],xmm6[1]
     5fa:      	movss	xmm6, dword ptr [r9 - 0x164]
     603:      	unpcklps	xmm7, xmm6              # xmm7 = xmm7[0],xmm6[0],xmm7[1],xmm6[1]
     606:      	movss	xmm6, dword ptr [r9 - 0x28]
     60c:      	movss	xmm9, dword ptr [r9 - 0xa8]
     615:      	unpcklps	xmm9, xmm6              # xmm9 = xmm9[0],xmm6[0],xmm9[1],xmm6[1]
     619:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
     61c:      	movss	xmm3, dword ptr [r9 - 0x128]
     625:      	movss	xmm6, dword ptr [r9 - 0x1a8]
     62e:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     631:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     635:      	movss	xmm3, dword ptr [r9 - 0x24]
     63b:      	movss	xmm8, dword ptr [r9 - 0xa4]
     644:      	unpcklps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0],xmm8[1],xmm3[1]
     648:      	movlhps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0]
     64b:      	movss	xmm4, dword ptr [r9 - 0x124]
     654:      	movss	xmm3, dword ptr [r9 - 0x1a4]
     65d:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     660:      	movlhps	xmm6, xmm9              # xmm6 = xmm6[0],xmm9[0]
     664:      	movlhps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0]
     668:      	movss	xmm8, dword ptr [r9 - 0x2c]
     66e:      	movss	xmm9, dword ptr [r9 - 0xac]
     677:      	movaps	xmm4, xmm1
     67a:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     67e:      	movss	xmm8, dword ptr [r9 - 0x12c]
     687:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     68b:      	mulps	xmm4, xmm3
     68e:      	movlhps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0]
     692:      	movaps	xmm12, xmm7
     696:      	movaps	xmm8, xmm5
     69a:      	mulps	xmm8, xmm2
     69e:      	movaps	xmm10, xmm1
     6a2:      	movss	xmm9, dword ptr [r9 - 0x20]
     6a8:      	movss	xmm11, dword ptr [r9 - 0xa0]
     6b1:      	mulps	xmm10, xmm6
     6b5:      	unpcklps	xmm11, xmm9             # xmm11 = xmm11[0],xmm9[0],xmm11[1],xmm9[1]
     6b9:      	movss	xmm13, dword ptr [r9 - 0x120]
     6c2:      	movss	xmm9, dword ptr [r9 - 0x1a0]
     6cb:      	subps	xmm8, xmm10
     6cf:      	unpcklps	xmm9, xmm13             # xmm9 = xmm9[0],xmm13[0],xmm9[1],xmm13[1]
     6d3:      	movlhps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0]
     6d7:      	movaps	xmm11, xmm9
     6db:      	addps	xmm8, xmm8
     6df:      	movaps	xmm10, xmm9
     6e3:      	mulps	xmm9, xmm8
     6e7:      	addps	xmm9, xmm7
     6eb:      	mulps	xmm12, xmm2
     6ef:      	subps	xmm4, xmm12
     6f3:      	addps	xmm4, xmm4
     6f6:      	mulps	xmm7, xmm6
     6f9:      	mulps	xmm10, xmm4
     6fd:      	addps	xmm10, xmm5
     701:      	mulps	xmm5, xmm3
     704:      	subps	xmm7, xmm5
     707:      	addps	xmm7, xmm7
     70a:      	movaps	xmm5, xmm3
     70d:      	mulps	xmm11, xmm7
     711:      	mulps	xmm3, xmm7
     714:      	mulps	xmm7, xmm6
     717:      	addps	xmm11, xmm1
     71b:      	mulps	xmm6, xmm8
     71f:      	mulps	xmm5, xmm4
     722:      	subps	xmm6, xmm5
     725:      	addps	xmm6, xmm11
     729:      	mulps	xmm8, xmm2
     72d:      	subps	xmm3, xmm8
     731:      	mulps	xmm4, xmm2
     734:      	addps	xmm3, xmm10
     738:      	subps	xmm4, xmm7
     73b:      	addps	xmm4, xmm9
     73f:      	movss	dword ptr [r11 + 0xc], xmm6
     745:      	movaps	xmm1, xmm6
     748:      	shufps	xmm1, xmm0, 0x11        # xmm1 = xmm1[1,0],xmm0[1,0]
     74c:      	movaps	xmm2, xmm4
     74f:      	shufps	xmm2, xmm3, 0x11        # xmm2 = xmm2[1,0],xmm3[1,0]
     753:      	shufps	xmm1, xmm2, 0x22        # xmm1 = xmm1[2,0],xmm2[2,0]
     757:      	movaps	xmm2, xmm0
     75a:      	unpckhps	xmm2, xmm6              # xmm2 = xmm2[2],xmm6[2],xmm2[3],xmm6[3]
     75d:      	movaps	xmm5, xmm3
     760:      	movups	xmmword ptr [r11 + 0x38], xmm1
     765:      	unpckhps	xmm5, xmm4              # xmm5 = xmm5[2],xmm4[2],xmm5[3],xmm4[3]
     768:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     76b:      	shufps	xmm6, xmm0, 0xff        # xmm6 = xmm6[3,3],xmm0[3,3]
     76f:      	movups	xmmword ptr [r11 + 0x68], xmm2
     774:      	movaps	xmm0, xmm4
     777:      	shufps	xmm0, xmm3, 0xff        # xmm0 = xmm0[3,3],xmm3[3,3]
     77b:      	shufps	xmm6, xmm0, 0x22        # xmm6 = xmm6[2,0],xmm0[2,0]
     77f:      	movups	xmmword ptr [r11 + 0x98], xmm6
     787:      	movss	dword ptr [r11 + 0x10], xmm3
     78d:      	movss	dword ptr [r11 + 0x14], xmm4
     793:      	movss	xmm1, dword ptr [r9 - 0x5c]
     799:      	movss	xmm0, dword ptr [r9 - 0xdc]
     7a2:      	movss	xmm3, dword ptr [r9 - 0x15c]
     7ab:      	movss	xmm2, dword ptr [r9 - 0x1dc]
     7b4:      	movss	xmm4, dword ptr [r9 - 0x1d8]
     7bd:      	unpcklps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     7c0:      	movss	xmm6, dword ptr [r9 - 0x1d4]
     7c9:      	movss	xmm1, dword ptr [r9 - 0x19c]
     7d2:      	movss	xmm5, dword ptr [r9 - 0x58]
     7d8:      	unpcklps	xmm2, xmm3              # xmm2 = xmm2[0],xmm3[0],xmm2[1],xmm3[1]
     7db:      	movss	xmm3, dword ptr [r9 - 0xd8]
     7e4:      	unpcklps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0],xmm3[1],xmm5[1]
     7e7:      	movss	xmm5, dword ptr [r9 - 0x158]
     7f0:      	unpcklps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0],xmm4[1],xmm5[1]
     7f3:      	movss	xmm5, dword ptr [r9 - 0x54]
     7f9:      	movss	xmm7, dword ptr [r9 - 0xd4]
     802:      	movss	xmm8, dword ptr [r9 - 0x154]
     80b:      	unpcklps	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0],xmm7[1],xmm5[1]
     80e:      	unpcklps	xmm6, xmm8              # xmm6 = xmm6[0],xmm8[0],xmm6[1],xmm8[1]
     812:      	movss	xmm5, dword ptr [r9 - 0x18]
     818:      	movss	xmm8, dword ptr [r9 - 0x98]
     821:      	movlhps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0]
     824:      	unpcklps	xmm8, xmm5              # xmm8 = xmm8[0],xmm5[0],xmm8[1],xmm5[1]
     828:      	movss	xmm0, dword ptr [r9 - 0x118]
     831:      	movss	xmm5, dword ptr [r9 - 0x198]
     83a:      	movlhps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0]
     83d:      	unpcklps	xmm5, xmm0              # xmm5 = xmm5[0],xmm0[0],xmm5[1],xmm0[1]
     840:      	movss	xmm0, dword ptr [r9 - 0x14]
     846:      	movss	xmm9, dword ptr [r9 - 0x94]
     84f:      	movlhps	xmm6, xmm7              # xmm6 = xmm6[0],xmm7[0]
     852:      	unpcklps	xmm9, xmm0              # xmm9 = xmm9[0],xmm0[0],xmm9[1],xmm0[1]
     856:      	movss	xmm0, dword ptr [r9 - 0x114]
     85f:      	movss	xmm3, dword ptr [r9 - 0x194]
     868:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     86c:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
     86f:      	movlhps	xmm3, xmm9              # xmm3 = xmm3[0],xmm9[0]
     873:      	movss	xmm7, dword ptr [r9 - 0x1c]
     879:      	movaps	xmm0, xmm2
     87c:      	movss	xmm8, dword ptr [r9 - 0x9c]
     885:      	unpcklps	xmm8, xmm7              # xmm8 = xmm8[0],xmm7[0],xmm8[1],xmm7[1]
     889:      	movss	xmm7, dword ptr [r9 - 0x11c]
     892:      	mulps	xmm0, xmm3
     895:      	unpcklps	xmm1, xmm7              # xmm1 = xmm1[0],xmm7[0],xmm1[1],xmm7[1]
     898:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
     89c:      	movaps	xmm8, xmm6
     8a0:      	mulps	xmm8, xmm1
     8a4:      	movaps	xmm7, xmm4
     8a7:      	mulps	xmm7, xmm1
     8aa:      	movaps	xmm9, xmm2
     8ae:      	subps	xmm0, xmm8
     8b2:      	mulps	xmm9, xmm5
     8b6:      	subps	xmm7, xmm9
     8ba:      	movss	xmm8, dword ptr [r9 - 0x10]
     8c0:      	addps	xmm0, xmm0
     8c3:      	movss	xmm9, dword ptr [r9 - 0x90]
     8cc:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     8d0:      	movss	xmm10, dword ptr [r9 - 0x110]
     8d9:      	addps	xmm7, xmm7
     8dc:      	movss	xmm8, dword ptr [r9 - 0x190]
     8e5:      	unpcklps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0],xmm8[1],xmm10[1]
     8e9:      	movlhps	xmm8, xmm9              # xmm8 = xmm8[0],xmm9[0]
     8ed:      	movaps	xmm10, xmm8
     8f1:      	movaps	xmm9, xmm8
     8f5:      	mulps	xmm8, xmm7
     8f9:      	addps	xmm8, xmm6
     8fd:      	mulps	xmm9, xmm0
     901:      	addps	xmm9, xmm4
     905:      	mulps	xmm6, xmm5
     908:      	mulps	xmm4, xmm3
     90b:      	subps	xmm6, xmm4
     90e:      	addps	xmm6, xmm6
     911:      	mulps	xmm10, xmm6
     915:      	movaps	xmm4, xmm3
     918:      	mulps	xmm3, xmm6
     91b:      	mulps	xmm6, xmm5
     91e:      	addps	xmm10, xmm2
     922:      	mulps	xmm5, xmm7
     925:      	mulps	xmm4, xmm0
     928:      	subps	xmm5, xmm4
     92b:      	addps	xmm5, xmm10
     92f:      	mulps	xmm7, xmm1
     932:      	subps	xmm3, xmm7
     935:      	addps	xmm3, xmm9
     939:      	mulps	xmm0, xmm1
     93c:      	subps	xmm0, xmm6
     93f:      	addps	xmm0, xmm8
     943:      	movss	dword ptr [r11 + 0x18], xmm5
     949:      	movss	dword ptr [r11 + 0x1c], xmm3
     94f:      	movaps	xmm1, xmm3
     952:      	shufps	xmm1, xmm5, 0x11        # xmm1 = xmm1[1,0],xmm5[1,0]
     956:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
     95a:      	movlps	qword ptr [r11 + 0x48], xmm1
     95f:      	movaps	xmm1, xmm5
     962:      	unpckhps	xmm1, xmm3              # xmm1 = xmm1[2],xmm3[2],xmm1[3],xmm3[3]
     965:      	movlps	qword ptr [r11 + 0x78], xmm1
     96a:      	shufps	xmm3, xmm5, 0xff        # xmm3 = xmm3[3,3],xmm5[3,3]
     96e:      	shufps	xmm3, xmm5, 0xe2        # xmm3 = xmm3[2,0],xmm5[2,3]
     972:      	movlps	qword ptr [r11 + 0xa8], xmm3
     97a:      	movss	dword ptr [r11 + 0x20], xmm0
     980:      	movss	xmm1, dword ptr [r9 - 0x4c]
     986:      	movss	xmm3, dword ptr [r9 - 0xcc]
     98f:      	movss	xmm2, dword ptr [r9 - 0x14c]
     998:      	unpcklps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0],xmm3[1],xmm1[1]
     99b:      	movss	xmm1, dword ptr [r9 - 0x1cc]
     9a4:      	movss	xmm5, dword ptr [r9 - 0x1c8]
     9ad:      	movss	xmm7, dword ptr [r9 - 0x1c4]
     9b6:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
     9b9:      	movss	xmm2, dword ptr [r9 - 0x18c]
     9c2:      	movss	xmm4, dword ptr [r9 - 0x48]
     9c8:      	movss	xmm6, dword ptr [r9 - 0xc8]
     9d1:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
     9d4:      	movss	xmm4, dword ptr [r9 - 0x148]
     9dd:      	movss	xmm8, dword ptr [r9 - 0x44]
     9e3:      	movss	xmm9, dword ptr [r9 - 0xc4]
     9ec:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     9ef:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     9f3:      	movss	xmm4, dword ptr [r9 - 0x144]
     9fc:      	unpcklps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0],xmm7[1],xmm4[1]
     9ff:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
     a02:      	movss	xmm3, dword ptr [r9 - 0x8]
     a08:      	movss	xmm4, dword ptr [r9 - 0x88]
     a11:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     a14:      	movlhps	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0]
     a17:      	movss	xmm3, dword ptr [r9 - 0x108]
     a20:      	movss	xmm6, dword ptr [r9 - 0x188]
     a29:      	unpcklps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0],xmm6[1],xmm3[1]
     a2c:      	movlhps	xmm7, xmm9              # xmm7 = xmm7[0],xmm9[0]
     a30:      	movss	xmm3, dword ptr [r9 - 0x4]
     a36:      	movss	xmm8, dword ptr [r9 - 0x84]
     a3f:      	unpcklps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0],xmm8[1],xmm3[1]
     a43:      	movlhps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0]
     a46:      	movss	xmm4, dword ptr [r9 - 0x104]
     a4f:      	movss	xmm3, dword ptr [r9 - 0x184]
     a58:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     a5b:      	movlhps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0]
     a5f:      	movss	xmm4, dword ptr [r9 - 0xc]
     a65:      	movss	xmm8, dword ptr [r9 - 0x8c]
     a6e:      	unpcklps	xmm8, xmm4              # xmm8 = xmm8[0],xmm4[0],xmm8[1],xmm4[1]
     a72:      	movaps	xmm4, xmm1
     a75:      	movss	xmm9, dword ptr [r9 - 0x10c]
     a7e:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
     a82:      	movlhps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0]
     a86:      	mulps	xmm4, xmm3
     a89:      	movaps	xmm12, xmm7
     a8d:      	mulps	xmm12, xmm2
     a91:      	movaps	xmm8, xmm5
     a95:      	mulps	xmm8, xmm2
     a99:      	movaps	xmm10, xmm1
     a9d:      	mulps	xmm10, xmm6
     aa1:      	movss	xmm9, dword ptr [r9]
     aa6:      	movss	xmm11, dword ptr [r9 - 0x80]
     aac:      	unpcklps	xmm11, xmm9             # xmm11 = xmm11[0],xmm9[0],xmm11[1],xmm9[1]
     ab0:      	movss	xmm13, dword ptr [r9 - 0x100]
     ab9:      	movss	xmm9, dword ptr [r9 - 0x180]
     ac2:      	subps	xmm8, xmm10
     ac6:      	unpcklps	xmm9, xmm13             # xmm9 = xmm9[0],xmm13[0],xmm9[1],xmm13[1]
     aca:      	movlhps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0]
     ace:      	movaps	xmm11, xmm9
     ad2:      	addps	xmm8, xmm8
     ad6:      	movaps	xmm10, xmm9
     ada:      	mulps	xmm9, xmm8
     ade:      	addps	xmm9, xmm7
     ae2:      	subps	xmm4, xmm12
     ae6:      	addps	xmm4, xmm4
     ae9:      	mulps	xmm10, xmm4
     aed:      	mulps	xmm7, xmm6
     af0:      	addps	xmm10, xmm5
     af4:      	mulps	xmm5, xmm3
     af7:      	subps	xmm7, xmm5
     afa:      	addps	xmm7, xmm7
     afd:      	mulps	xmm11, xmm7
     b01:      	movaps	xmm5, xmm3
     b04:      	mulps	xmm3, xmm7
     b07:      	mulps	xmm7, xmm6
     b0a:      	mulps	xmm6, xmm8
     b0e:      	addps	xmm11, xmm1
     b12:      	mulps	xmm5, xmm4
     b15:      	subps	xmm6, xmm5
     b18:      	mulps	xmm8, xmm2
     b1c:      	addps	xmm6, xmm11
     b20:      	subps	xmm3, xmm8
     b24:      	mulps	xmm4, xmm2
     b27:      	subps	xmm4, xmm7
     b2a:      	addps	xmm3, xmm10
     b2e:      	addps	xmm4, xmm9
     b32:      	movss	dword ptr [r11 + 0x24], xmm6
     b38:      	movaps	xmm1, xmm6
     b3b:      	shufps	xmm1, xmm0, 0x11        # xmm1 = xmm1[1,0],xmm0[1,0]
     b3f:      	movaps	xmm2, xmm4
     b42:      	shufps	xmm2, xmm3, 0x11        # xmm2 = xmm2[1,0],xmm3[1,0]
     b46:      	movaps	xmm5, xmm0
     b49:      	shufps	xmm1, xmm2, 0x22        # xmm1 = xmm1[2,0],xmm2[2,0]
     b4d:      	unpckhps	xmm5, xmm6              # xmm5 = xmm5[2],xmm6[2],xmm5[3],xmm6[3]
     b50:      	movaps	xmm2, xmm3
     b53:      	unpckhps	xmm2, xmm4              # xmm2 = xmm2[2],xmm4[2],xmm2[3],xmm4[3]
     b56:      	movups	xmmword ptr [r11 + 0x50], xmm1
     b5b:      	movlhps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0]
     b5e:      	shufps	xmm6, xmm0, 0xff        # xmm6 = xmm6[3,3],xmm0[3,3]
     b62:      	movaps	xmm0, xmm4
     b65:      	movups	xmmword ptr [r11 + 0x80], xmm5
     b6d:      	shufps	xmm0, xmm3, 0xff        # xmm0 = xmm0[3,3],xmm3[3,3]
     b71:      	shufps	xmm6, xmm0, 0x22        # xmm6 = xmm6[2,0],xmm0[2,0]
     b75:      	movups	xmmword ptr [r11 + 0xb0], xmm6
     b7d:      	movss	dword ptr [r11 + 0x28], xmm3
     b83:      	movss	dword ptr [r11 + 0x2c], xmm4
     b89:      	add	r9, 0x200
     b90:      	add	r11, 0xc0
     b97:      	add	r10, -0x4
     b9b:      	jne	0x3a0 <mag_rotate_Quatf4_independent+0x3a0>
     ba1:      	cmp	r8, rax
     ba4:      	je	0x34b <mag_rotate_Quatf4_independent+0x34b>
     baa:      	jmp	0x6c <mag_rotate_Quatf4_independent+0x6c>

0000000000000000 <dex_rotate_Quatd8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xf0
       e:      	mov	rax, qword ptr [rip]    # 0x15 <dex_rotate_Quatd8_independent+0x15>
		0000000000000011:  IMAGE_REL_AMD64_REL32	__security_cookie
      15:      	xor	rax, rsp
      18:      	mov	qword ptr [rsp + 0xe8], rax
      20:      	test	r8, r8
      23:      	je	0x79 <dex_rotate_Quatd8_independent+0x79>
      25:      	mov	rsi, r8
      28:      	mov	rdi, rdx
      2b:      	mov	rbx, rcx
      2e:      	lea	r14, [rsp + 0x20]
      33:      	lea	r15, [rsp + 0xe7]
      3b:      	nop	dword ptr [rax + rax]
      40:      	lea	r8, [rbx + 0x100]
      47:      	mov	rcx, r14
      4a:      	mov	rdx, r15
      4d:      	mov	r9, rbx
      50:      	call	0x55 <dex_rotate_Quatd8_independent+0x55>
		0000000000000051:  IMAGE_REL_AMD64_REL32	??$invoke@V<lambda_1>@?0??gfx@?$Fixture@Urotate_spec@quatbench@@N$07@quatbench@@SA@AEBV?$tuple@V?$Quaternion@VVec8d@@@dex@@V?$vec4@VVec8d@@@2@@std@@@Z@AEBV?$Quaternion@VVec8d@@@dex@@AEBV?$vec4@VVec8d@@@8@@std@@YA?AV?$vec3@VVec8d@@$0A@@dex@@$$QEAV<lambda_1>@?0??gfx@?$Fixture@Urotate_spec@quatbench@@N$07@quatbench@@SA@AEBV?$tuple@V?$Quaternion@VVec8d@@@dex@@V?$vec4@VVec8d@@@2@@0@@Z@AEBV?$Quaternion@VVec8d@@@2@AEBV?$vec4@VVec8d@@@2@@Z
      55:      	mov	r8d, 0xc0
      5b:      	mov	rcx, rdi
      5e:      	mov	rdx, r14
      61:      	call	0x66 <dex_rotate_Quatd8_independent+0x66>
		0000000000000062:  IMAGE_REL_AMD64_REL32	memcpy
      66:      	add	rbx, 0x200
      6d:      	add	rdi, 0xc0
      74:      	dec	rsi
      77:      	jne	0x40 <dex_rotate_Quatd8_independent+0x40>
      79:      	mov	rcx, qword ptr [rsp + 0xe8]
      81:      	xor	rcx, rsp
      84:      	cmp	rcx, qword ptr [rip]    # 0x8b <dex_rotate_Quatd8_independent+0x8b>
		0000000000000087:  IMAGE_REL_AMD64_REL32	__security_cookie
      8b:      	jne	0x9c <dex_rotate_Quatd8_independent+0x9c>
      8d:      	add	rsp, 0xf0
      94:      	pop	rbx
      95:      	pop	rdi
      96:      	pop	rsi
      97:      	pop	r14
      99:      	pop	r15
      9b:      	ret
      9c:      	call	0xa1 <dex_rotate_Quatd8_independent+0xa1>
		000000000000009d:  IMAGE_REL_AMD64_REL32	__security_check_cookie
      a1:      	int3

0000000000000000 <mag_rotate_Quatd8_independent>:
       0:      	sub	rsp, 0x78
       4:      	movapd	xmmword ptr [rsp + 0x60], xmm12
       b:      	movapd	xmmword ptr [rsp + 0x50], xmm11
      12:      	movapd	xmmword ptr [rsp + 0x40], xmm10
      19:      	movapd	xmmword ptr [rsp + 0x30], xmm9
      20:      	movapd	xmmword ptr [rsp + 0x20], xmm8
      27:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      2d:      	movapd	xmmword ptr [rsp], xmm6
      32:      	test	r8, r8
      35:      	je	0x695 <mag_rotate_Quatd8_independent+0x695>
      3b:      	cmp	r8, 0x1
      3f:      	je	0x68 <mag_rotate_Quatd8_independent+0x68>
      41:      	mov	rax, r8
      44:      	shl	rax, 0x9
      48:      	add	rax, rcx
      4b:      	cmp	rdx, rax
      4e:      	jae	0x6c1 <mag_rotate_Quatd8_independent+0x6c1>
      54:      	lea	rax, [r8 + 2*r8]
      58:      	shl	rax, 0x6
      5c:      	add	rax, rdx
      5f:      	cmp	rcx, rax
      62:      	jae	0x6c1 <mag_rotate_Quatd8_independent+0x6c1>
      68:      	xor	eax, eax
      6a:      	mov	r9, rax
      6d:      	shl	r9, 0x9
      71:      	add	rcx, r9
      74:      	add	rcx, 0x1f8
      7b:      	lea	r9, [rax + 2*rax]
      7f:      	shl	r9, 0x6
      83:      	add	rdx, r9
      86:      	add	rdx, 0xb8
      8d:      	sub	r8, rax
      90:      	movsd	xmm6, qword ptr [rcx - 0x1e8]
      98:      	movsd	xmm0, qword ptr [rcx - 0xf8]
      a0:      	movupd	xmm4, xmmword ptr [rcx - 0x1f8]
      a8:      	movupd	xmm1, xmmword ptr [rcx - 0xf0]
      b0:      	movapd	xmm5, xmm1
      b4:      	unpcklpd	xmm5, xmm0              # xmm5 = xmm5[0],xmm0[0]
      b8:      	movsd	xmm2, qword ptr [rcx - 0xe0]
      c0:      	mulpd	xmm5, xmm4
      c4:      	movapd	xmm3, xmm5
      c8:      	unpckhpd	xmm3, xmm5              # xmm3 = xmm3[1],xmm5[1]
      cc:      	movapd	xmm7, xmm4
      d0:      	subsd	xmm3, xmm5
      d4:      	addsd	xmm3, xmm3
      d8:      	movapd	xmm5, xmm2
      dc:      	shufpd	xmm7, xmm6, 0x1         # xmm7 = xmm7[1],xmm6[0]
      e1:      	mulsd	xmm2, xmm3
      e5:      	addsd	xmm2, xmm6
      e9:      	unpcklpd	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0]
      ed:      	movapd	xmm8, xmm1
      f2:      	shufpd	xmm8, xmm0, 0x1         # xmm8 = xmm8[1],xmm0[0]
      f8:      	mulpd	xmm7, xmm8
      fd:      	mulpd	xmm6, xmm1
     101:      	subpd	xmm6, xmm7
     105:      	addpd	xmm6, xmm6
     109:      	unpcklpd	xmm5, xmm5              # xmm5 = xmm5[0,0]
     10d:      	mulpd	xmm5, xmm6
     111:      	movapd	xmm7, xmm6
     115:      	shufpd	xmm7, xmm3, 0x1         # xmm7 = xmm7[1],xmm3[0]
     11a:      	unpcklpd	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     11e:      	addpd	xmm5, xmm4
     122:      	mulpd	xmm3, xmm1
     126:      	mulpd	xmm7, xmm8
     12b:      	mulsd	xmm1, xmm6
     12f:      	subpd	xmm3, xmm7
     133:      	unpckhpd	xmm6, xmm6              # xmm6 = xmm6[1,1]
     137:      	mulsd	xmm6, xmm0
     13b:      	subsd	xmm6, xmm1
     13f:      	addpd	xmm3, xmm5
     143:      	addsd	xmm6, xmm2
     147:      	movupd	xmmword ptr [rdx - 0xb8], xmm3
     14f:      	movsd	qword ptr [rdx - 0xa8], xmm6
     157:      	movsd	xmm5, qword ptr [rcx - 0x1c8]
     15f:      	movsd	xmm0, qword ptr [rcx - 0xd8]
     167:      	movupd	xmm3, xmmword ptr [rcx - 0x1d8]
     16f:      	movupd	xmm2, xmmword ptr [rcx - 0xd0]
     177:      	movsd	xmm1, qword ptr [rcx - 0xc0]
     17f:      	movapd	xmm6, xmm2
     183:      	unpcklpd	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0]
     187:      	mulpd	xmm6, xmm3
     18b:      	movapd	xmm7, xmm3
     18f:      	movapd	xmm4, xmm6
     193:      	unpckhpd	xmm4, xmm6              # xmm4 = xmm4[1],xmm6[1]
     197:      	subsd	xmm4, xmm6
     19b:      	shufpd	xmm7, xmm5, 0x1         # xmm7 = xmm7[1],xmm5[0]
     1a0:      	addsd	xmm4, xmm4
     1a4:      	movapd	xmm6, xmm1
     1a8:      	mulsd	xmm1, xmm4
     1ac:      	addsd	xmm1, xmm5
     1b0:      	unpcklpd	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0]
     1b4:      	movapd	xmm8, xmm2
     1b9:      	mulpd	xmm5, xmm2
     1bd:      	shufpd	xmm8, xmm0, 0x1         # xmm8 = xmm8[1],xmm0[0]
     1c3:      	mulpd	xmm7, xmm8
     1c8:      	subpd	xmm5, xmm7
     1cc:      	addpd	xmm5, xmm5
     1d0:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
     1d4:      	mulpd	xmm6, xmm5
     1d8:      	movapd	xmm7, xmm5
     1dc:      	shufpd	xmm7, xmm4, 0x1         # xmm7 = xmm7[1],xmm4[0]
     1e1:      	unpcklpd	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     1e5:      	mulpd	xmm4, xmm2
     1e9:      	mulpd	xmm7, xmm8
     1ee:      	addpd	xmm6, xmm3
     1f2:      	subpd	xmm4, xmm7
     1f6:      	mulsd	xmm2, xmm5
     1fa:      	unpckhpd	xmm5, xmm5              # xmm5 = xmm5[1,1]
     1fe:      	addpd	xmm4, xmm6
     202:      	mulsd	xmm5, xmm0
     206:      	subsd	xmm5, xmm2
     20a:      	addsd	xmm5, xmm1
     20e:      	movupd	xmmword ptr [rdx - 0xa0], xmm4
     216:      	movsd	qword ptr [rdx - 0x90], xmm5
     21e:      	movsd	xmm6, qword ptr [rcx - 0x1a8]
     226:      	movsd	xmm0, qword ptr [rcx - 0xb8]
     22e:      	movupd	xmm4, xmmword ptr [rcx - 0x1b8]
     236:      	movupd	xmm1, xmmword ptr [rcx - 0xb0]
     23e:      	movapd	xmm5, xmm1
     242:      	unpcklpd	xmm5, xmm0              # xmm5 = xmm5[0],xmm0[0]
     246:      	movsd	xmm2, qword ptr [rcx - 0xa0]
     24e:      	mulpd	xmm5, xmm4
     252:      	movapd	xmm3, xmm5
     256:      	unpckhpd	xmm3, xmm5              # xmm3 = xmm3[1],xmm5[1]
     25a:      	movapd	xmm7, xmm4
     25e:      	subsd	xmm3, xmm5
     262:      	addsd	xmm3, xmm3
     266:      	movapd	xmm5, xmm2
     26a:      	shufpd	xmm7, xmm6, 0x1         # xmm7 = xmm7[1],xmm6[0]
     26f:      	mulsd	xmm2, xmm3
     273:      	addsd	xmm2, xmm6
     277:      	unpcklpd	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0]
     27b:      	movapd	xmm8, xmm1
     280:      	shufpd	xmm8, xmm0, 0x1         # xmm8 = xmm8[1],xmm0[0]
     286:      	mulpd	xmm7, xmm8
     28b:      	mulpd	xmm6, xmm1
     28f:      	subpd	xmm6, xmm7
     293:      	addpd	xmm6, xmm6
     297:      	unpcklpd	xmm5, xmm5              # xmm5 = xmm5[0,0]
     29b:      	mulpd	xmm5, xmm6
     29f:      	movapd	xmm7, xmm6
     2a3:      	shufpd	xmm7, xmm3, 0x1         # xmm7 = xmm7[1],xmm3[0]
     2a8:      	unpcklpd	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     2ac:      	addpd	xmm5, xmm4
     2b0:      	mulpd	xmm3, xmm1
     2b4:      	mulpd	xmm7, xmm8
     2b9:      	mulsd	xmm1, xmm6
     2bd:      	subpd	xmm3, xmm7
     2c1:      	unpckhpd	xmm6, xmm6              # xmm6 = xmm6[1,1]
     2c5:      	mulsd	xmm6, xmm0
     2c9:      	subsd	xmm6, xmm1
     2cd:      	addpd	xmm3, xmm5
     2d1:      	addsd	xmm6, xmm2
     2d5:      	movupd	xmmword ptr [rdx - 0x88], xmm3
     2dd:      	movsd	qword ptr [rdx - 0x78], xmm6
     2e2:      	movsd	xmm5, qword ptr [rcx - 0x188]
     2ea:      	movsd	xmm0, qword ptr [rcx - 0x98]
     2f2:      	movupd	xmm3, xmmword ptr [rcx - 0x198]
     2fa:      	movupd	xmm2, xmmword ptr [rcx - 0x90]
     302:      	movsd	xmm1, qword ptr [rcx - 0x80]
     307:      	movapd	xmm6, xmm2
     30b:      	unpcklpd	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0]
     30f:      	mulpd	xmm6, xmm3
     313:      	movapd	xmm7, xmm3
     317:      	movapd	xmm4, xmm6
     31b:      	unpckhpd	xmm4, xmm6              # xmm4 = xmm4[1],xmm6[1]
     31f:      	subsd	xmm4, xmm6
     323:      	shufpd	xmm7, xmm5, 0x1         # xmm7 = xmm7[1],xmm5[0]
     328:      	addsd	xmm4, xmm4
     32c:      	movapd	xmm6, xmm1
     330:      	mulsd	xmm1, xmm4
     334:      	addsd	xmm1, xmm5
     338:      	unpcklpd	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0]
     33c:      	movapd	xmm8, xmm2
     341:      	mulpd	xmm5, xmm2
     345:      	shufpd	xmm8, xmm0, 0x1         # xmm8 = xmm8[1],xmm0[0]
     34b:      	mulpd	xmm7, xmm8
     350:      	subpd	xmm5, xmm7
     354:      	addpd	xmm5, xmm5
     358:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
     35c:      	mulpd	xmm6, xmm5
     360:      	movapd	xmm7, xmm5
     364:      	shufpd	xmm7, xmm4, 0x1         # xmm7 = xmm7[1],xmm4[0]
     369:      	unpcklpd	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     36d:      	mulpd	xmm4, xmm2
     371:      	mulpd	xmm7, xmm8
     376:      	addpd	xmm6, xmm3
     37a:      	subpd	xmm4, xmm7
     37e:      	mulsd	xmm2, xmm5
     382:      	unpckhpd	xmm5, xmm5              # xmm5 = xmm5[1,1]
     386:      	addpd	xmm4, xmm6
     38a:      	mulsd	xmm5, xmm0
     38e:      	subsd	xmm5, xmm2
     392:      	addsd	xmm5, xmm1
     396:      	movupd	xmmword ptr [rdx - 0x70], xmm4
     39b:      	movsd	qword ptr [rdx - 0x60], xmm5
     3a0:      	movsd	xmm6, qword ptr [rcx - 0x168]
     3a8:      	movsd	xmm0, qword ptr [rcx - 0x78]
     3ad:      	movupd	xmm4, xmmword ptr [rcx - 0x178]
     3b5:      	movupd	xmm1, xmmword ptr [rcx - 0x70]
     3ba:      	movapd	xmm5, xmm1
     3be:      	unpcklpd	xmm5, xmm0              # xmm5 = xmm5[0],xmm0[0]
     3c2:      	movsd	xmm2, qword ptr [rcx - 0x60]
     3c7:      	mulpd	xmm5, xmm4
     3cb:      	movapd	xmm3, xmm5
     3cf:      	unpckhpd	xmm3, xmm5              # xmm3 = xmm3[1],xmm5[1]
     3d3:      	movapd	xmm7, xmm4
     3d7:      	subsd	xmm3, xmm5
     3db:      	addsd	xmm3, xmm3
     3df:      	movapd	xmm5, xmm2
     3e3:      	shufpd	xmm7, xmm6, 0x1         # xmm7 = xmm7[1],xmm6[0]
     3e8:      	mulsd	xmm2, xmm3
     3ec:      	addsd	xmm2, xmm6
     3f0:      	unpcklpd	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0]
     3f4:      	movapd	xmm8, xmm1
     3f9:      	shufpd	xmm8, xmm0, 0x1         # xmm8 = xmm8[1],xmm0[0]
     3ff:      	mulpd	xmm7, xmm8
     404:      	mulpd	xmm6, xmm1
     408:      	subpd	xmm6, xmm7
     40c:      	addpd	xmm6, xmm6
     410:      	unpcklpd	xmm5, xmm5              # xmm5 = xmm5[0,0]
     414:      	mulpd	xmm5, xmm6
     418:      	movapd	xmm7, xmm6
     41c:      	shufpd	xmm7, xmm3, 0x1         # xmm7 = xmm7[1],xmm3[0]
     421:      	unpcklpd	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     425:      	addpd	xmm5, xmm4
     429:      	mulpd	xmm3, xmm1
     42d:      	mulpd	xmm7, xmm8
     432:      	mulsd	xmm1, xmm6
     436:      	subpd	xmm3, xmm7
     43a:      	unpckhpd	xmm6, xmm6              # xmm6 = xmm6[1,1]
     43e:      	mulsd	xmm6, xmm0
     442:      	subsd	xmm6, xmm1
     446:      	addpd	xmm3, xmm5
     44a:      	addsd	xmm6, xmm2
     44e:      	movupd	xmmword ptr [rdx - 0x58], xmm3
     453:      	movsd	qword ptr [rdx - 0x48], xmm6
     458:      	movsd	xmm5, qword ptr [rcx - 0x148]
     460:      	movsd	xmm0, qword ptr [rcx - 0x58]
     465:      	movupd	xmm3, xmmword ptr [rcx - 0x158]
     46d:      	movupd	xmm2, xmmword ptr [rcx - 0x50]
     472:      	movsd	xmm1, qword ptr [rcx - 0x40]
     477:      	movapd	xmm6, xmm2
     47b:      	unpcklpd	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0]
     47f:      	mulpd	xmm6, xmm3
     483:      	movapd	xmm7, xmm3
     487:      	movapd	xmm4, xmm6
     48b:      	unpckhpd	xmm4, xmm6              # xmm4 = xmm4[1],xmm6[1]
     48f:      	subsd	xmm4, xmm6
     493:      	shufpd	xmm7, xmm5, 0x1         # xmm7 = xmm7[1],xmm5[0]
     498:      	addsd	xmm4, xmm4
     49c:      	movapd	xmm6, xmm1
     4a0:      	mulsd	xmm1, xmm4
     4a4:      	addsd	xmm1, xmm5
     4a8:      	unpcklpd	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0]
     4ac:      	movapd	xmm8, xmm2
     4b1:      	mulpd	xmm5, xmm2
     4b5:      	shufpd	xmm8, xmm0, 0x1         # xmm8 = xmm8[1],xmm0[0]
     4bb:      	mulpd	xmm7, xmm8
     4c0:      	subpd	xmm5, xmm7
     4c4:      	addpd	xmm5, xmm5
     4c8:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
     4cc:      	mulpd	xmm6, xmm5
     4d0:      	movapd	xmm7, xmm5
     4d4:      	shufpd	xmm7, xmm4, 0x1         # xmm7 = xmm7[1],xmm4[0]
     4d9:      	unpcklpd	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     4dd:      	mulpd	xmm4, xmm2
     4e1:      	mulpd	xmm7, xmm8
     4e6:      	addpd	xmm6, xmm3
     4ea:      	subpd	xmm4, xmm7
     4ee:      	mulsd	xmm2, xmm5
     4f2:      	unpckhpd	xmm5, xmm5              # xmm5 = xmm5[1,1]
     4f6:      	addpd	xmm4, xmm6
     4fa:      	mulsd	xmm5, xmm0
     4fe:      	subsd	xmm5, xmm2
     502:      	addsd	xmm5, xmm1
     506:      	movupd	xmmword ptr [rdx - 0x40], xmm4
     50b:      	movsd	qword ptr [rdx - 0x30], xmm5
     510:      	movsd	xmm6, qword ptr [rcx - 0x128]
     518:      	movsd	xmm0, qword ptr [rcx - 0x38]
     51d:      	movupd	xmm4, xmmword ptr [rcx - 0x138]
     525:      	movupd	xmm1, xmmword ptr [rcx - 0x30]
     52a:      	movapd	xmm5, xmm1
     52e:      	unpcklpd	xmm5, xmm0              # xmm5 = xmm5[0],xmm0[0]
     532:      	movsd	xmm2, qword ptr [rcx - 0x20]
     537:      	mulpd	xmm5, xmm4
     53b:      	movapd	xmm3, xmm5
     53f:      	unpckhpd	xmm3, xmm5              # xmm3 = xmm3[1],xmm5[1]
     543:      	movapd	xmm7, xmm4
     547:      	subsd	xmm3, xmm5
     54b:      	addsd	xmm3, xmm3
     54f:      	movapd	xmm5, xmm2
     553:      	shufpd	xmm7, xmm6, 0x1         # xmm7 = xmm7[1],xmm6[0]
     558:      	mulsd	xmm2, xmm3
     55c:      	addsd	xmm2, xmm6
     560:      	unpcklpd	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0]
     564:      	movapd	xmm8, xmm1
     569:      	shufpd	xmm8, xmm0, 0x1         # xmm8 = xmm8[1],xmm0[0]
     56f:      	mulpd	xmm7, xmm8
     574:      	mulpd	xmm6, xmm1
     578:      	subpd	xmm6, xmm7
     57c:      	addpd	xmm6, xmm6
     580:      	unpcklpd	xmm5, xmm5              # xmm5 = xmm5[0,0]
     584:      	mulpd	xmm5, xmm6
     588:      	movapd	xmm7, xmm6
     58c:      	shufpd	xmm7, xmm3, 0x1         # xmm7 = xmm7[1],xmm3[0]
     591:      	unpcklpd	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     595:      	addpd	xmm5, xmm4
     599:      	mulpd	xmm3, xmm1
     59d:      	mulpd	xmm7, xmm8
     5a2:      	mulsd	xmm1, xmm6
     5a6:      	subpd	xmm3, xmm7
     5aa:      	unpckhpd	xmm6, xmm6              # xmm6 = xmm6[1,1]
     5ae:      	mulsd	xmm6, xmm0
     5b2:      	subsd	xmm6, xmm1
     5b6:      	addpd	xmm3, xmm5
     5ba:      	addsd	xmm6, xmm2
     5be:      	movupd	xmmword ptr [rdx - 0x28], xmm3
     5c3:      	movsd	qword ptr [rdx - 0x18], xmm6
     5c8:      	movsd	xmm5, qword ptr [rcx - 0x108]
     5d0:      	movsd	xmm0, qword ptr [rcx - 0x18]
     5d5:      	movupd	xmm3, xmmword ptr [rcx - 0x118]
     5dd:      	movupd	xmm2, xmmword ptr [rcx - 0x10]
     5e2:      	movsd	xmm1, qword ptr [rcx]
     5e6:      	movapd	xmm6, xmm2
     5ea:      	unpcklpd	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0]
     5ee:      	mulpd	xmm6, xmm3
     5f2:      	movapd	xmm7, xmm3
     5f6:      	movapd	xmm4, xmm6
     5fa:      	unpckhpd	xmm4, xmm6              # xmm4 = xmm4[1],xmm6[1]
     5fe:      	subsd	xmm4, xmm6
     602:      	shufpd	xmm7, xmm5, 0x1         # xmm7 = xmm7[1],xmm5[0]
     607:      	addsd	xmm4, xmm4
     60b:      	movapd	xmm6, xmm1
     60f:      	mulsd	xmm1, xmm4
     613:      	addsd	xmm1, xmm5
     617:      	unpcklpd	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0]
     61b:      	movapd	xmm8, xmm2
     620:      	mulpd	xmm5, xmm2
     624:      	shufpd	xmm8, xmm0, 0x1         # xmm8 = xmm8[1],xmm0[0]
     62a:      	mulpd	xmm7, xmm8
     62f:      	subpd	xmm5, xmm7
     633:      	addpd	xmm5, xmm5
     637:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
     63b:      	mulpd	xmm6, xmm5
     63f:      	movapd	xmm7, xmm5
     643:      	shufpd	xmm7, xmm4, 0x1         # xmm7 = xmm7[1],xmm4[0]
     648:      	unpcklpd	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     64c:      	mulpd	xmm4, xmm2
     650:      	mulpd	xmm7, xmm8
     655:      	addpd	xmm6, xmm3
     659:      	subpd	xmm4, xmm7
     65d:      	mulsd	xmm2, xmm5
     661:      	unpckhpd	xmm5, xmm5              # xmm5 = xmm5[1,1]
     665:      	addpd	xmm4, xmm6
     669:      	mulsd	xmm5, xmm0
     66d:      	subsd	xmm5, xmm2
     671:      	addsd	xmm5, xmm1
     675:      	movupd	xmmword ptr [rdx - 0x10], xmm4
     67a:      	movsd	qword ptr [rdx], xmm5
     67e:      	add	rcx, 0x200
     685:      	add	rdx, 0xc0
     68c:      	dec	r8
     68f:      	jne	0x90 <mag_rotate_Quatd8_independent+0x90>
     695:      	movaps	xmm6, xmmword ptr [rsp]
     699:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     69e:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     6a4:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     6aa:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     6b0:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     6b6:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     6bc:      	add	rsp, 0x78
     6c0:      	ret
     6c1:      	mov	rax, r8
     6c4:      	and	rax, -0x2
     6c8:      	lea	r9, [rcx + 0x3f8]
     6cf:      	mov	r10, rax
     6d2:      	mov	r11, rdx
     6d5:      	nop	word ptr cs:[rax + rax]
     6e0:      	movsd	xmm2, qword ptr [r9 - 0x3f8]
     6e9:      	movsd	xmm6, qword ptr [r9 - 0x3f0]
     6f2:      	movsd	xmm8, qword ptr [r9 - 0x3e8]
     6fb:      	movhpd	xmm2, qword ptr [r9 - 0x1f8] # xmm2 = xmm2[0],mem[0]
     704:      	movhpd	xmm6, qword ptr [r9 - 0x1f0] # xmm6 = xmm6[0],mem[0]
     70d:      	movhpd	xmm8, qword ptr [r9 - 0x1e8] # xmm8 = xmm8[0],mem[0]
     716:      	movsd	xmm0, qword ptr [r9 - 0x2f0]
     71f:      	movhpd	xmm0, qword ptr [r9 - 0xf0] # xmm0 = xmm0[0],mem[0]
     728:      	movsd	xmm4, qword ptr [r9 - 0x2f8]
     731:      	movsd	xmm1, qword ptr [r9 - 0x2e8]
     73a:      	movhpd	xmm1, qword ptr [r9 - 0xe8] # xmm1 = xmm1[0],mem[0]
     743:      	movapd	xmm3, xmm2
     747:      	movhpd	xmm4, qword ptr [r9 - 0xf8] # xmm4 = xmm4[0],mem[0]
     750:      	mulpd	xmm3, xmm1
     754:      	movapd	xmm11, xmm8
     759:      	mulpd	xmm11, xmm4
     75e:      	movapd	xmm5, xmm6
     762:      	mulpd	xmm5, xmm4
     766:      	movapd	xmm9, xmm2
     76b:      	mulpd	xmm9, xmm0
     770:      	movsd	xmm7, qword ptr [r9 - 0x2e0]
     779:      	subpd	xmm5, xmm9
     77e:      	movhpd	xmm7, qword ptr [r9 - 0xe0] # xmm7 = xmm7[0],mem[0]
     787:      	movapd	xmm10, xmm7
     78c:      	addpd	xmm5, xmm5
     790:      	movapd	xmm9, xmm7
     795:      	mulpd	xmm7, xmm5
     799:      	addpd	xmm7, xmm8
     79e:      	subpd	xmm3, xmm11
     7a3:      	addpd	xmm3, xmm3
     7a7:      	mulpd	xmm9, xmm3
     7ac:      	mulpd	xmm8, xmm0
     7b1:      	addpd	xmm9, xmm6
     7b6:      	mulpd	xmm6, xmm1
     7ba:      	subpd	xmm8, xmm6
     7bf:      	addpd	xmm8, xmm8
     7c4:      	mulpd	xmm10, xmm8
     7c9:      	movapd	xmm6, xmm1
     7cd:      	mulpd	xmm1, xmm8
     7d2:      	mulpd	xmm8, xmm0
     7d7:      	mulpd	xmm0, xmm5
     7db:      	addpd	xmm10, xmm2
     7e0:      	mulpd	xmm6, xmm3
     7e4:      	subpd	xmm0, xmm6
     7e8:      	mulpd	xmm5, xmm4
     7ec:      	addpd	xmm0, xmm10
     7f1:      	subpd	xmm1, xmm5
     7f5:      	mulpd	xmm3, xmm4
     7f9:      	subpd	xmm3, xmm8
     7fe:      	addpd	xmm1, xmm9
     803:      	addpd	xmm3, xmm7
     807:      	movapd	xmm2, xmm0
     80b:      	unpcklpd	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0]
     80f:      	movupd	xmmword ptr [r11], xmm2
     814:      	movlpd	qword ptr [r11 + 0x10], xmm3
     81a:      	movhlps	xmm3, xmm1              # xmm3 = xmm1[1],xmm3[1]
     81d:      	movups	xmmword ptr [r11 + 0xc8], xmm3
     825:      	movsd	xmm3, qword ptr [r9 - 0x3d8]
     82e:      	movsd	xmm7, qword ptr [r9 - 0x3d0]
     837:      	movsd	xmm9, qword ptr [r9 - 0x3c8]
     840:      	movhpd	xmm3, qword ptr [r9 - 0x1d8] # xmm3 = xmm3[0],mem[0]
     849:      	movhpd	xmm7, qword ptr [r9 - 0x1d0] # xmm7 = xmm7[0],mem[0]
     852:      	movhpd	xmm9, qword ptr [r9 - 0x1c8] # xmm9 = xmm9[0],mem[0]
     85b:      	movsd	xmm5, qword ptr [r9 - 0x2d0]
     864:      	movhpd	xmm5, qword ptr [r9 - 0xd0] # xmm5 = xmm5[0],mem[0]
     86d:      	movsd	xmm4, qword ptr [r9 - 0x2d8]
     876:      	movsd	xmm2, qword ptr [r9 - 0x2c8]
     87f:      	movhpd	xmm2, qword ptr [r9 - 0xc8] # xmm2 = xmm2[0],mem[0]
     888:      	movapd	xmm1, xmm3
     88c:      	movhpd	xmm4, qword ptr [r9 - 0xd8] # xmm4 = xmm4[0],mem[0]
     895:      	mulpd	xmm1, xmm2
     899:      	movapd	xmm12, xmm9
     89e:      	mulpd	xmm12, xmm4
     8a3:      	movapd	xmm6, xmm7
     8a7:      	mulpd	xmm6, xmm4
     8ab:      	movapd	xmm10, xmm3
     8b0:      	mulpd	xmm10, xmm5
     8b5:      	movsd	xmm8, qword ptr [r9 - 0x2c0]
     8be:      	subpd	xmm6, xmm10
     8c3:      	movhpd	xmm8, qword ptr [r9 - 0xc0] # xmm8 = xmm8[0],mem[0]
     8cc:      	movapd	xmm11, xmm8
     8d1:      	addpd	xmm6, xmm6
     8d5:      	movapd	xmm10, xmm8
     8da:      	mulpd	xmm8, xmm6
     8df:      	addpd	xmm8, xmm9
     8e4:      	subpd	xmm1, xmm12
     8e9:      	addpd	xmm1, xmm1
     8ed:      	mulpd	xmm10, xmm1
     8f2:      	mulpd	xmm9, xmm5
     8f7:      	addpd	xmm10, xmm7
     8fc:      	mulpd	xmm7, xmm2
     900:      	subpd	xmm9, xmm7
     905:      	addpd	xmm9, xmm9
     90a:      	mulpd	xmm11, xmm9
     90f:      	movapd	xmm7, xmm2
     913:      	mulpd	xmm2, xmm9
     918:      	mulpd	xmm9, xmm5
     91d:      	mulpd	xmm5, xmm6
     921:      	addpd	xmm11, xmm3
     926:      	mulpd	xmm7, xmm1
     92a:      	subpd	xmm5, xmm7
     92e:      	mulpd	xmm6, xmm4
     932:      	addpd	xmm5, xmm11
     937:      	subpd	xmm2, xmm6
     93b:      	mulpd	xmm1, xmm4
     93f:      	subpd	xmm1, xmm9
     944:      	addpd	xmm2, xmm10
     949:      	addpd	xmm1, xmm8
     94e:      	movapd	xmm3, xmm5
     952:      	unpcklpd	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0]
     956:      	movupd	xmmword ptr [r11 + 0x18], xmm3
     95c:      	movhlps	xmm2, xmm5              # xmm2 = xmm5[1],xmm2[1]
     95f:      	movups	xmmword ptr [r11 + 0xd8], xmm2
     967:      	movlpd	qword ptr [r11 + 0x28], xmm1
     96d:      	movsd	xmm3, qword ptr [r9 - 0x3b8]
     976:      	movsd	xmm7, qword ptr [r9 - 0x3b0]
     97f:      	movsd	xmm9, qword ptr [r9 - 0x3a8]
     988:      	movhpd	xmm3, qword ptr [r9 - 0x1b8] # xmm3 = xmm3[0],mem[0]
     991:      	movhpd	xmm7, qword ptr [r9 - 0x1b0] # xmm7 = xmm7[0],mem[0]
     99a:      	movhpd	xmm9, qword ptr [r9 - 0x1a8] # xmm9 = xmm9[0],mem[0]
     9a3:      	movsd	xmm5, qword ptr [r9 - 0x2b8]
     9ac:      	movsd	xmm6, qword ptr [r9 - 0x2b0]
     9b5:      	movhpd	xmm6, qword ptr [r9 - 0xb0] # xmm6 = xmm6[0],mem[0]
     9be:      	movsd	xmm2, qword ptr [r9 - 0x2a8]
     9c7:      	movhpd	xmm2, qword ptr [r9 - 0xa8] # xmm2 = xmm2[0],mem[0]
     9d0:      	movapd	xmm4, xmm3
     9d4:      	movhpd	xmm5, qword ptr [r9 - 0xb8] # xmm5 = xmm5[0],mem[0]
     9dd:      	movapd	xmm10, xmm9
     9e2:      	mulpd	xmm4, xmm2
     9e6:      	mulpd	xmm10, xmm5
     9eb:      	movapd	xmm8, xmm7
     9f0:      	mulpd	xmm8, xmm5
     9f5:      	subpd	xmm4, xmm10
     9fa:      	movapd	xmm11, xmm3
     9ff:      	mulpd	xmm11, xmm6
     a04:      	movsd	xmm10, qword ptr [r9 - 0x2a0]
     a0d:      	subpd	xmm8, xmm11
     a12:      	movhpd	xmm10, qword ptr [r9 - 0xa0] # xmm10 = xmm10[0],mem[0]
     a1b:      	movapd	xmm11, xmm10
     a20:      	addpd	xmm8, xmm8
     a25:      	movapd	xmm12, xmm10
     a2a:      	mulpd	xmm10, xmm8
     a2f:      	addpd	xmm10, xmm9
     a34:      	addpd	xmm4, xmm4
     a38:      	mulpd	xmm12, xmm4
     a3d:      	addpd	xmm12, xmm7
     a42:      	mulpd	xmm9, xmm6
     a47:      	mulpd	xmm7, xmm2
     a4b:      	subpd	xmm9, xmm7
     a50:      	addpd	xmm9, xmm9
     a55:      	mulpd	xmm11, xmm9
     a5a:      	movapd	xmm7, xmm2
     a5e:      	mulpd	xmm2, xmm9
     a63:      	mulpd	xmm9, xmm6
     a68:      	mulpd	xmm6, xmm8
     a6d:      	mulpd	xmm7, xmm4
     a71:      	addpd	xmm11, xmm3
     a76:      	subpd	xmm6, xmm7
     a7a:      	mulpd	xmm8, xmm5
     a7f:      	subpd	xmm2, xmm8
     a84:      	addpd	xmm6, xmm11
     a89:      	addpd	xmm2, xmm12
     a8e:      	mulpd	xmm4, xmm5
     a92:      	subpd	xmm4, xmm9
     a97:      	addpd	xmm4, xmm10
     a9c:      	unpckhpd	xmm1, xmm6              # xmm1 = xmm1[1],xmm6[1]
     aa0:      	unpcklpd	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     aa4:      	movupd	xmmword ptr [r11 + 0x30], xmm6
     aaa:      	movupd	xmmword ptr [r11 + 0xe8], xmm1
     ab3:      	movlpd	qword ptr [r11 + 0x40], xmm4
     ab9:      	movhlps	xmm4, xmm2              # xmm4 = xmm2[1],xmm4[1]
     abc:      	movups	xmmword ptr [r11 + 0xf8], xmm4
     ac4:      	movsd	xmm3, qword ptr [r9 - 0x398]
     acd:      	movsd	xmm7, qword ptr [r9 - 0x390]
     ad6:      	movsd	xmm9, qword ptr [r9 - 0x388]
     adf:      	movhpd	xmm3, qword ptr [r9 - 0x198] # xmm3 = xmm3[0],mem[0]
     ae8:      	movhpd	xmm7, qword ptr [r9 - 0x190] # xmm7 = xmm7[0],mem[0]
     af1:      	movhpd	xmm9, qword ptr [r9 - 0x188] # xmm9 = xmm9[0],mem[0]
     afa:      	movsd	xmm5, qword ptr [r9 - 0x290]
     b03:      	movhpd	xmm5, qword ptr [r9 - 0x90] # xmm5 = xmm5[0],mem[0]
     b0c:      	movsd	xmm4, qword ptr [r9 - 0x298]
     b15:      	movsd	xmm2, qword ptr [r9 - 0x288]
     b1e:      	movhpd	xmm2, qword ptr [r9 - 0x88] # xmm2 = xmm2[0],mem[0]
     b27:      	movapd	xmm1, xmm3
     b2b:      	movhpd	xmm4, qword ptr [r9 - 0x98] # xmm4 = xmm4[0],mem[0]
     b34:      	mulpd	xmm1, xmm2
     b38:      	movapd	xmm12, xmm9
     b3d:      	mulpd	xmm12, xmm4
     b42:      	movapd	xmm6, xmm7
     b46:      	mulpd	xmm6, xmm4
     b4a:      	movapd	xmm10, xmm3
     b4f:      	mulpd	xmm10, xmm5
     b54:      	movsd	xmm8, qword ptr [r9 - 0x280]
     b5d:      	subpd	xmm6, xmm10
     b62:      	movhpd	xmm8, qword ptr [r9 - 0x80] # xmm8 = xmm8[0],mem[0]
     b68:      	movapd	xmm11, xmm8
     b6d:      	addpd	xmm6, xmm6
     b71:      	movapd	xmm10, xmm8
     b76:      	mulpd	xmm8, xmm6
     b7b:      	addpd	xmm8, xmm9
     b80:      	subpd	xmm1, xmm12
     b85:      	addpd	xmm1, xmm1
     b89:      	mulpd	xmm10, xmm1
     b8e:      	mulpd	xmm9, xmm5
     b93:      	addpd	xmm10, xmm7
     b98:      	mulpd	xmm7, xmm2
     b9c:      	subpd	xmm9, xmm7
     ba1:      	addpd	xmm9, xmm9
     ba6:      	mulpd	xmm11, xmm9
     bab:      	movapd	xmm7, xmm2
     baf:      	mulpd	xmm2, xmm9
     bb4:      	mulpd	xmm9, xmm5
     bb9:      	mulpd	xmm5, xmm6
     bbd:      	addpd	xmm11, xmm3
     bc2:      	mulpd	xmm7, xmm1
     bc6:      	subpd	xmm5, xmm7
     bca:      	mulpd	xmm6, xmm4
     bce:      	addpd	xmm5, xmm11
     bd3:      	subpd	xmm2, xmm6
     bd7:      	mulpd	xmm1, xmm4
     bdb:      	subpd	xmm1, xmm9
     be0:      	addpd	xmm2, xmm10
     be5:      	addpd	xmm1, xmm8
     bea:      	movapd	xmm3, xmm5
     bee:      	unpcklpd	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0]
     bf2:      	movupd	xmmword ptr [r11 + 0x48], xmm3
     bf8:      	movhlps	xmm2, xmm5              # xmm2 = xmm5[1],xmm2[1]
     bfb:      	movups	xmmword ptr [r11 + 0x108], xmm2
     c03:      	movlpd	qword ptr [r11 + 0x58], xmm1
     c09:      	movsd	xmm3, qword ptr [r9 - 0x378]
     c12:      	movsd	xmm7, qword ptr [r9 - 0x370]
     c1b:      	movsd	xmm9, qword ptr [r9 - 0x368]
     c24:      	movhpd	xmm3, qword ptr [r9 - 0x178] # xmm3 = xmm3[0],mem[0]
     c2d:      	movhpd	xmm7, qword ptr [r9 - 0x170] # xmm7 = xmm7[0],mem[0]
     c36:      	movhpd	xmm9, qword ptr [r9 - 0x168] # xmm9 = xmm9[0],mem[0]
     c3f:      	movsd	xmm5, qword ptr [r9 - 0x278]
     c48:      	movsd	xmm6, qword ptr [r9 - 0x270]
     c51:      	movhpd	xmm6, qword ptr [r9 - 0x70] # xmm6 = xmm6[0],mem[0]
     c57:      	movsd	xmm2, qword ptr [r9 - 0x268]
     c60:      	movhpd	xmm2, qword ptr [r9 - 0x68] # xmm2 = xmm2[0],mem[0]
     c66:      	movapd	xmm4, xmm3
     c6a:      	movhpd	xmm5, qword ptr [r9 - 0x78] # xmm5 = xmm5[0],mem[0]
     c70:      	movapd	xmm10, xmm9
     c75:      	mulpd	xmm4, xmm2
     c79:      	mulpd	xmm10, xmm5
     c7e:      	movapd	xmm8, xmm7
     c83:      	mulpd	xmm8, xmm5
     c88:      	subpd	xmm4, xmm10
     c8d:      	movapd	xmm11, xmm3
     c92:      	mulpd	xmm11, xmm6
     c97:      	movsd	xmm10, qword ptr [r9 - 0x260]
     ca0:      	subpd	xmm8, xmm11
     ca5:      	movhpd	xmm10, qword ptr [r9 - 0x60] # xmm10 = xmm10[0],mem[0]
     cab:      	movapd	xmm11, xmm10
     cb0:      	addpd	xmm8, xmm8
     cb5:      	movapd	xmm12, xmm10
     cba:      	mulpd	xmm10, xmm8
     cbf:      	addpd	xmm10, xmm9
     cc4:      	addpd	xmm4, xmm4
     cc8:      	mulpd	xmm12, xmm4
     ccd:      	addpd	xmm12, xmm7
     cd2:      	mulpd	xmm9, xmm6
     cd7:      	mulpd	xmm7, xmm2
     cdb:      	subpd	xmm9, xmm7
     ce0:      	addpd	xmm9, xmm9
     ce5:      	mulpd	xmm11, xmm9
     cea:      	movapd	xmm7, xmm2
     cee:      	mulpd	xmm2, xmm9
     cf3:      	mulpd	xmm9, xmm6
     cf8:      	mulpd	xmm6, xmm8
     cfd:      	mulpd	xmm7, xmm4
     d01:      	addpd	xmm11, xmm3
     d06:      	subpd	xmm6, xmm7
     d0a:      	mulpd	xmm8, xmm5
     d0f:      	subpd	xmm2, xmm8
     d14:      	addpd	xmm6, xmm11
     d19:      	addpd	xmm2, xmm12
     d1e:      	mulpd	xmm4, xmm5
     d22:      	subpd	xmm4, xmm9
     d27:      	addpd	xmm4, xmm10
     d2c:      	unpckhpd	xmm1, xmm6              # xmm1 = xmm1[1],xmm6[1]
     d30:      	unpcklpd	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     d34:      	movupd	xmmword ptr [r11 + 0x60], xmm6
     d3a:      	movupd	xmmword ptr [r11 + 0x118], xmm1
     d43:      	movlpd	qword ptr [r11 + 0x70], xmm4
     d49:      	movhlps	xmm4, xmm2              # xmm4 = xmm2[1],xmm4[1]
     d4c:      	movups	xmmword ptr [r11 + 0x128], xmm4
     d54:      	movsd	xmm3, qword ptr [r9 - 0x358]
     d5d:      	movsd	xmm7, qword ptr [r9 - 0x350]
     d66:      	movsd	xmm9, qword ptr [r9 - 0x348]
     d6f:      	movhpd	xmm3, qword ptr [r9 - 0x158] # xmm3 = xmm3[0],mem[0]
     d78:      	movhpd	xmm7, qword ptr [r9 - 0x150] # xmm7 = xmm7[0],mem[0]
     d81:      	movhpd	xmm9, qword ptr [r9 - 0x148] # xmm9 = xmm9[0],mem[0]
     d8a:      	movsd	xmm5, qword ptr [r9 - 0x250]
     d93:      	movhpd	xmm5, qword ptr [r9 - 0x50] # xmm5 = xmm5[0],mem[0]
     d99:      	movsd	xmm4, qword ptr [r9 - 0x258]
     da2:      	movsd	xmm2, qword ptr [r9 - 0x248]
     dab:      	movhpd	xmm2, qword ptr [r9 - 0x48] # xmm2 = xmm2[0],mem[0]
     db1:      	movapd	xmm1, xmm3
     db5:      	movhpd	xmm4, qword ptr [r9 - 0x58] # xmm4 = xmm4[0],mem[0]
     dbb:      	mulpd	xmm1, xmm2
     dbf:      	movapd	xmm12, xmm9
     dc4:      	mulpd	xmm12, xmm4
     dc9:      	movapd	xmm6, xmm7
     dcd:      	mulpd	xmm6, xmm4
     dd1:      	movapd	xmm10, xmm3
     dd6:      	mulpd	xmm10, xmm5
     ddb:      	movsd	xmm8, qword ptr [r9 - 0x240]
     de4:      	subpd	xmm6, xmm10
     de9:      	movhpd	xmm8, qword ptr [r9 - 0x40] # xmm8 = xmm8[0],mem[0]
     def:      	movapd	xmm11, xmm8
     df4:      	addpd	xmm6, xmm6
     df8:      	movapd	xmm10, xmm8
     dfd:      	mulpd	xmm8, xmm6
     e02:      	addpd	xmm8, xmm9
     e07:      	subpd	xmm1, xmm12
     e0c:      	addpd	xmm1, xmm1
     e10:      	mulpd	xmm10, xmm1
     e15:      	mulpd	xmm9, xmm5
     e1a:      	addpd	xmm10, xmm7
     e1f:      	mulpd	xmm7, xmm2
     e23:      	subpd	xmm9, xmm7
     e28:      	addpd	xmm9, xmm9
     e2d:      	mulpd	xmm11, xmm9
     e32:      	movapd	xmm7, xmm2
     e36:      	mulpd	xmm2, xmm9
     e3b:      	mulpd	xmm9, xmm5
     e40:      	mulpd	xmm5, xmm6
     e44:      	addpd	xmm11, xmm3
     e49:      	mulpd	xmm7, xmm1
     e4d:      	subpd	xmm5, xmm7
     e51:      	mulpd	xmm6, xmm4
     e55:      	addpd	xmm5, xmm11
     e5a:      	subpd	xmm2, xmm6
     e5e:      	mulpd	xmm1, xmm4
     e62:      	subpd	xmm1, xmm9
     e67:      	addpd	xmm2, xmm10
     e6c:      	addpd	xmm1, xmm8
     e71:      	movapd	xmm3, xmm5
     e75:      	unpcklpd	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0]
     e79:      	movupd	xmmword ptr [r11 + 0x78], xmm3
     e7f:      	movhlps	xmm2, xmm5              # xmm2 = xmm5[1],xmm2[1]
     e82:      	movups	xmmword ptr [r11 + 0x138], xmm2
     e8a:      	movlpd	qword ptr [r11 + 0x88], xmm1
     e93:      	movsd	xmm3, qword ptr [r9 - 0x338]
     e9c:      	movsd	xmm7, qword ptr [r9 - 0x330]
     ea5:      	movsd	xmm9, qword ptr [r9 - 0x328]
     eae:      	movhpd	xmm3, qword ptr [r9 - 0x138] # xmm3 = xmm3[0],mem[0]
     eb7:      	movhpd	xmm7, qword ptr [r9 - 0x130] # xmm7 = xmm7[0],mem[0]
     ec0:      	movhpd	xmm9, qword ptr [r9 - 0x128] # xmm9 = xmm9[0],mem[0]
     ec9:      	movsd	xmm5, qword ptr [r9 - 0x238]
     ed2:      	movsd	xmm6, qword ptr [r9 - 0x230]
     edb:      	movhpd	xmm6, qword ptr [r9 - 0x30] # xmm6 = xmm6[0],mem[0]
     ee1:      	movsd	xmm2, qword ptr [r9 - 0x228]
     eea:      	movhpd	xmm2, qword ptr [r9 - 0x28] # xmm2 = xmm2[0],mem[0]
     ef0:      	movapd	xmm4, xmm3
     ef4:      	movhpd	xmm5, qword ptr [r9 - 0x38] # xmm5 = xmm5[0],mem[0]
     efa:      	movapd	xmm10, xmm9
     eff:      	mulpd	xmm4, xmm2
     f03:      	mulpd	xmm10, xmm5
     f08:      	movapd	xmm8, xmm7
     f0d:      	mulpd	xmm8, xmm5
     f12:      	subpd	xmm4, xmm10
     f17:      	movapd	xmm11, xmm3
     f1c:      	mulpd	xmm11, xmm6
     f21:      	movsd	xmm10, qword ptr [r9 - 0x220]
     f2a:      	subpd	xmm8, xmm11
     f2f:      	movhpd	xmm10, qword ptr [r9 - 0x20] # xmm10 = xmm10[0],mem[0]
     f35:      	movapd	xmm11, xmm10
     f3a:      	addpd	xmm8, xmm8
     f3f:      	movapd	xmm12, xmm10
     f44:      	mulpd	xmm10, xmm8
     f49:      	addpd	xmm10, xmm9
     f4e:      	addpd	xmm4, xmm4
     f52:      	mulpd	xmm12, xmm4
     f57:      	addpd	xmm12, xmm7
     f5c:      	mulpd	xmm9, xmm6
     f61:      	mulpd	xmm7, xmm2
     f65:      	subpd	xmm9, xmm7
     f6a:      	addpd	xmm9, xmm9
     f6f:      	mulpd	xmm11, xmm9
     f74:      	movapd	xmm7, xmm2
     f78:      	mulpd	xmm2, xmm9
     f7d:      	mulpd	xmm9, xmm6
     f82:      	mulpd	xmm6, xmm8
     f87:      	mulpd	xmm7, xmm4
     f8b:      	addpd	xmm11, xmm3
     f90:      	subpd	xmm6, xmm7
     f94:      	mulpd	xmm8, xmm5
     f99:      	subpd	xmm2, xmm8
     f9e:      	addpd	xmm6, xmm11
     fa3:      	addpd	xmm2, xmm12
     fa8:      	mulpd	xmm4, xmm5
     fac:      	subpd	xmm4, xmm9
     fb1:      	addpd	xmm4, xmm10
     fb6:      	unpckhpd	xmm1, xmm6              # xmm1 = xmm1[1],xmm6[1]
     fba:      	unpcklpd	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
     fbe:      	movupd	xmmword ptr [r11 + 0x90], xmm6
     fc7:      	movupd	xmmword ptr [r11 + 0x148], xmm1
     fd0:      	movlpd	qword ptr [r11 + 0xa0], xmm4
     fd9:      	movhlps	xmm4, xmm2              # xmm4 = xmm2[1],xmm4[1]
     fdc:      	movups	xmmword ptr [r11 + 0x158], xmm4
     fe4:      	movsd	xmm2, qword ptr [r9 - 0x318]
     fed:      	movsd	xmm7, qword ptr [r9 - 0x310]
     ff6:      	movsd	xmm9, qword ptr [r9 - 0x308]
     fff:      	movhpd	xmm2, qword ptr [r9 - 0x118] # xmm2 = xmm2[0],mem[0]
    1008:      	movhpd	xmm7, qword ptr [r9 - 0x110] # xmm7 = xmm7[0],mem[0]
    1011:      	movhpd	xmm9, qword ptr [r9 - 0x108] # xmm9 = xmm9[0],mem[0]
    101a:      	movsd	xmm5, qword ptr [r9 - 0x210]
    1023:      	movhpd	xmm5, qword ptr [r9 - 0x10] # xmm5 = xmm5[0],mem[0]
    1029:      	movsd	xmm4, qword ptr [r9 - 0x218]
    1032:      	movsd	xmm1, qword ptr [r9 - 0x208]
    103b:      	movhpd	xmm1, qword ptr [r9 - 0x8] # xmm1 = xmm1[0],mem[0]
    1041:      	movapd	xmm3, xmm2
    1045:      	movhpd	xmm4, qword ptr [r9 - 0x18] # xmm4 = xmm4[0],mem[0]
    104b:      	mulpd	xmm3, xmm1
    104f:      	movapd	xmm12, xmm9
    1054:      	mulpd	xmm12, xmm4
    1059:      	movapd	xmm6, xmm7
    105d:      	mulpd	xmm6, xmm4
    1061:      	movapd	xmm10, xmm2
    1066:      	mulpd	xmm10, xmm5
    106b:      	movsd	xmm8, qword ptr [r9 - 0x200]
    1074:      	subpd	xmm6, xmm10
    1079:      	movhpd	xmm8, qword ptr [r9]    # xmm8 = xmm8[0],mem[0]
    107e:      	movapd	xmm11, xmm8
    1083:      	addpd	xmm6, xmm6
    1087:      	movapd	xmm10, xmm8
    108c:      	mulpd	xmm8, xmm6
    1091:      	addpd	xmm8, xmm9
    1096:      	subpd	xmm3, xmm12
    109b:      	addpd	xmm3, xmm3
    109f:      	mulpd	xmm10, xmm3
    10a4:      	mulpd	xmm9, xmm5
    10a9:      	addpd	xmm10, xmm7
    10ae:      	mulpd	xmm7, xmm1
    10b2:      	subpd	xmm9, xmm7
    10b7:      	addpd	xmm9, xmm9
    10bc:      	mulpd	xmm11, xmm9
    10c1:      	movapd	xmm7, xmm1
    10c5:      	mulpd	xmm1, xmm9
    10ca:      	mulpd	xmm9, xmm5
    10cf:      	mulpd	xmm5, xmm6
    10d3:      	addpd	xmm11, xmm2
    10d8:      	mulpd	xmm7, xmm3
    10dc:      	subpd	xmm5, xmm7
    10e0:      	mulpd	xmm6, xmm4
    10e4:      	addpd	xmm5, xmm11
    10e9:      	subpd	xmm1, xmm6
    10ed:      	mulpd	xmm3, xmm4
    10f1:      	subpd	xmm3, xmm9
    10f6:      	addpd	xmm1, xmm10
    10fb:      	addpd	xmm3, xmm8
    1100:      	movapd	xmm2, xmm5
    1104:      	unpcklpd	xmm2, xmm1              # xmm2 = xmm2[0],xmm1[0]
    1108:      	movupd	xmmword ptr [r11 + 0xa8], xmm2
    1111:      	movhlps	xmm1, xmm5              # xmm1 = xmm5[1],xmm1[1]
    1114:      	movups	xmmword ptr [r11 + 0x168], xmm1
    111c:      	movsd	xmm0, xmm3              # xmm0 = xmm3[0],xmm0[1]
    1120:      	movupd	xmmword ptr [r11 + 0xb8], xmm0
    1129:      	movhpd	qword ptr [r11 + 0x178], xmm3
    1132:      	add	r9, 0x400
    1139:      	add	r11, 0x180
    1140:      	add	r10, -0x2
    1144:      	jne	0x6e0 <mag_rotate_Quatd8_independent+0x6e0>
    114a:      	cmp	r8, rax
    114d:      	je	0x695 <mag_rotate_Quatd8_independent+0x695>
    1153:      	jmp	0x6a <mag_rotate_Quatd8_independent+0x6a>

0000000000000000 <dex_normalize_Quatf_independent>:
       0:      	test	r8, r8
       3:      	je	0x62 <dex_normalize_Quatf_independent+0x62>
       5:      	xor	eax, eax
       7:      	movss	xmm0, dword ptr [rip]   # 0xf <dex_normalize_Quatf_independent+0xf>
		000000000000000b:  IMAGE_REL_AMD64_REL32	__real@34000000
       f:      	movss	xmm1, dword ptr [rip]   # 0x17 <dex_normalize_Quatf_independent+0x17>
		0000000000000013:  IMAGE_REL_AMD64_REL32	__real@3f800000
      17:      	nop	word ptr [rax + rax]
      20:      	movaps	xmm2, xmmword ptr [rcx + rax]
      24:      	movaps	xmm3, xmm2
      27:      	mulps	xmm3, xmm2
      2a:      	movaps	xmm4, xmm3
      2d:      	unpckhpd	xmm4, xmm3              # xmm4 = xmm4[1],xmm3[1]
      31:      	addps	xmm4, xmm3
      34:      	movaps	xmm3, xmm4
      37:      	shufps	xmm3, xmm4, 0x55        # xmm3 = xmm3[1,1],xmm4[1,1]
      3b:      	addss	xmm3, xmm4
      3f:      	sqrtss	xmm3, xmm3
      43:      	addss	xmm3, xmm0
      47:      	movaps	xmm4, xmm1
      4a:      	divss	xmm4, xmm3
      4e:      	shufps	xmm4, xmm4, 0x0         # xmm4 = xmm4[0,0,0,0]
      52:      	mulps	xmm4, xmm2
      55:      	movaps	xmmword ptr [rdx + rax], xmm4
      59:      	add	rax, 0x10
      5d:      	dec	r8
      60:      	jne	0x20 <dex_normalize_Quatf_independent+0x20>
      62:      	ret

0000000000000000 <mag_normalize_Quatf_independent>:
       0:      	sub	rsp, 0x28
       4:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       9:      	movaps	xmmword ptr [rsp], xmm6
       d:      	test	r8, r8
      10:      	je	0x92 <mag_normalize_Quatf_independent+0x92>
      16:      	cmp	r8, 0x4
      1a:      	jb	0x3c <mag_normalize_Quatf_independent+0x3c>
      1c:      	mov	rax, r8
      1f:      	shl	rax, 0x4
      23:      	lea	r9, [rdx + rax]
      27:      	add	rax, rcx
      2a:      	cmp	rdx, rax
      2d:      	setb	al
      30:      	cmp	rcx, r9
      33:      	setb	r9b
      37:      	test	al, r9b
      3a:      	je	0xa0 <mag_normalize_Quatf_independent+0xa0>
      3c:      	xor	eax, eax
      3e:      	sub	r8, rax
      41:      	shl	rax, 0x4
      45:      	nop	word ptr cs:[rax + rax]
      50:      	movups	xmm0, xmmword ptr [rcx + rax]
      54:      	movaps	xmm1, xmm0
      57:      	mulps	xmm1, xmm0
      5a:      	movaps	xmm2, xmm1
      5d:      	movaps	xmm3, xmm1
      60:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      64:      	addss	xmm3, xmm1
      68:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      6c:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      6f:      	addss	xmm3, xmm2
      73:      	addss	xmm3, xmm1
      77:      	xorps	xmm1, xmm1
      7a:      	sqrtss	xmm1, xmm3
      7e:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      82:      	divps	xmm0, xmm1
      85:      	movups	xmmword ptr [rdx + rax], xmm0
      89:      	add	rax, 0x10
      8d:      	dec	r8
      90:      	jne	0x50 <mag_normalize_Quatf_independent+0x50>
      92:      	movaps	xmm6, xmmword ptr [rsp]
      96:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      9b:      	add	rsp, 0x28
      9f:      	ret
      a0:      	mov	rax, r8
      a3:      	and	rax, -0x4
      a7:      	xor	r9d, r9d
      aa:      	mov	r10, rax
      ad:      	nop	dword ptr [rax]
      b0:      	movss	xmm0, dword ptr [rcx + r9 + 0x30]
      b7:      	movss	xmm1, dword ptr [rcx + r9 + 0x20]
      be:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
      c1:      	movss	xmm2, dword ptr [rcx + r9 + 0x10]
      c8:      	movss	xmm0, dword ptr [rcx + r9]
      ce:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
      d1:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
      d4:      	movss	xmm1, dword ptr [rcx + r9 + 0x4]
      db:      	movss	xmm2, dword ptr [rcx + r9 + 0x8]
      e2:      	movss	xmm3, dword ptr [rcx + r9 + 0xc]
      e9:      	movss	xmm4, dword ptr [rcx + r9 + 0x34]
      f0:      	movss	xmm5, dword ptr [rcx + r9 + 0x24]
      f7:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
      fa:      	movss	xmm4, dword ptr [rcx + r9 + 0x14]
     101:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     104:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     107:      	movss	xmm4, dword ptr [rcx + r9 + 0x38]
     10e:      	movss	xmm5, dword ptr [rcx + r9 + 0x28]
     115:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     118:      	movss	xmm4, dword ptr [rcx + r9 + 0x18]
     11f:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     122:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     125:      	movss	xmm4, dword ptr [rcx + r9 + 0x3c]
     12c:      	movss	xmm5, dword ptr [rcx + r9 + 0x2c]
     133:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     136:      	movss	xmm4, dword ptr [rcx + r9 + 0x1c]
     13d:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     140:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     143:      	movaps	xmm4, xmm0
     146:      	mulps	xmm4, xmm0
     149:      	movaps	xmm5, xmm1
     14c:      	mulps	xmm5, xmm1
     14f:      	addps	xmm5, xmm4
     152:      	movaps	xmm4, xmm2
     155:      	mulps	xmm4, xmm2
     158:      	addps	xmm4, xmm5
     15b:      	movaps	xmm5, xmm3
     15e:      	mulps	xmm5, xmm3
     161:      	addps	xmm5, xmm4
     164:      	sqrtps	xmm4, xmm5
     167:      	divps	xmm1, xmm4
     16a:      	divps	xmm0, xmm4
     16d:      	divps	xmm2, xmm4
     170:      	divps	xmm3, xmm4
     173:      	movaps	xmm4, xmm3
     176:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     179:      	movaps	xmm5, xmm0
     17c:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     17f:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     183:      	movaps	xmm4, xmm2
     186:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     189:      	movaps	xmm6, xmm1
     18c:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     190:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     194:      	movaps	xmm4, xmm3
     197:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     19b:      	movaps	xmm7, xmm0
     19e:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     1a1:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     1a5:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     1a8:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     1ac:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     1b0:      	movups	xmmword ptr [rdx + r9 + 0x30], xmm1
     1b6:      	movups	xmmword ptr [rdx + r9 + 0x20], xmm7
     1bc:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm6
     1c2:      	movups	xmmword ptr [rdx + r9], xmm5
     1c7:      	add	r9, 0x40
     1cb:      	add	r10, -0x4
     1cf:      	jne	0xb0 <mag_normalize_Quatf_independent+0xb0>
     1d5:      	cmp	r8, rax
     1d8:      	je	0x92 <mag_normalize_Quatf_independent+0x92>
     1de:      	jmp	0x3e <mag_normalize_Quatf_independent+0x3e>

0000000000000000 <dex_normalize_Quatf_dependent>:
       0:      	test	r8, r8
       3:      	je	0x82 <dex_normalize_Quatf_dependent+0x82>
       5:      	add	rcx, 0x8
       9:      	movss	xmm0, dword ptr [rip]   # 0x11 <dex_normalize_Quatf_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	movss	xmm1, dword ptr [rip]   # 0x19 <dex_normalize_Quatf_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3c800000
      19:      	movss	xmm2, dword ptr [rip]   # 0x21 <dex_normalize_Quatf_dependent+0x21>
		000000000000001d:  IMAGE_REL_AMD64_REL32	__real@34000000
      21:      	movss	xmm3, dword ptr [rip]   # 0x29 <dex_normalize_Quatf_dependent+0x29>
		0000000000000025:  IMAGE_REL_AMD64_REL32	__real@3f800000
      29:      	nop	dword ptr [rax]
      30:      	mulss	xmm0, xmm1
      34:      	addss	xmm0, dword ptr [rcx - 0x8]
      39:      	movss	xmm4, dword ptr [rcx - 0x4]
      3e:      	unpcklps	xmm0, xmm4              # xmm0 = xmm0[0],xmm4[0],xmm0[1],xmm4[1]
      41:      	movhps	xmm0, qword ptr [rcx]   # xmm0 = xmm0[0,1],mem[0,1]
      44:      	movaps	xmm4, xmm0
      47:      	mulps	xmm4, xmm0
      4a:      	movaps	xmm5, xmm4
      4d:      	unpckhpd	xmm5, xmm4              # xmm5 = xmm5[1],xmm4[1]
      51:      	addps	xmm5, xmm4
      54:      	movaps	xmm4, xmm5
      57:      	shufps	xmm4, xmm5, 0x55        # xmm4 = xmm4[1,1],xmm5[1,1]
      5b:      	addss	xmm4, xmm5
      5f:      	sqrtss	xmm4, xmm4
      63:      	addss	xmm4, xmm2
      67:      	movaps	xmm5, xmm3
      6a:      	divss	xmm5, xmm4
      6e:      	shufps	xmm5, xmm5, 0x0         # xmm5 = xmm5[0,0,0,0]
      72:      	mulps	xmm0, xmm5
      75:      	add	rcx, 0x10
      79:      	dec	r8
      7c:      	jne	0x30 <dex_normalize_Quatf_dependent+0x30>
      7e:      	movaps	xmmword ptr [rdx], xmm0
      81:      	ret
      82:      	movaps	xmm0, xmmword ptr [rip] # 0x89 <dex_normalize_Quatf_dependent+0x89>
		0000000000000085:  IMAGE_REL_AMD64_REL32	__xmm@3f800000000000000000000000000000
      89:      	movaps	xmmword ptr [rdx], xmm0
      8c:      	ret

0000000000000000 <mag_normalize_Quatf_dependent>:
       0:      	test	r8, r8
       3:      	je	0x7b <mag_normalize_Quatf_dependent+0x7b>
       5:      	add	rcx, 0x8
       9:      	movss	xmm0, dword ptr [rip]   # 0x11 <mag_normalize_Quatf_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	movss	xmm3, dword ptr [rip]   # 0x19 <mag_normalize_Quatf_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3c800000
      19:      	nop	dword ptr [rax]
      20:      	movss	xmm2, dword ptr [rcx - 0x4]
      25:      	movsd	xmm1, qword ptr [rcx]
      29:      	mulss	xmm0, xmm3
      2d:      	addss	xmm0, dword ptr [rcx - 0x8]
      32:      	movaps	xmm4, xmm0
      35:      	mulss	xmm4, xmm0
      39:      	movaps	xmm5, xmm2
      3c:      	mulss	xmm5, xmm2
      40:      	addss	xmm5, xmm4
      44:      	movaps	xmm4, xmm1
      47:      	mulps	xmm4, xmm1
      4a:      	addss	xmm5, xmm4
      4e:      	shufps	xmm4, xmm4, 0x55        # xmm4 = xmm4[1,1,1,1]
      52:      	addss	xmm4, xmm5
      56:      	sqrtss	xmm4, xmm4
      5a:      	divss	xmm0, xmm4
      5e:      	add	rcx, 0x10
      62:      	dec	r8
      65:      	jne	0x20 <mag_normalize_Quatf_dependent+0x20>
      67:      	divss	xmm2, xmm4
      6b:      	unpcklps	xmm4, xmm4              # xmm4 = xmm4[0,0,1,1]
      6e:      	divps	xmm1, xmm4
      71:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
      74:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
      77:      	movups	xmmword ptr [rdx], xmm0
      7a:      	ret
      7b:      	movaps	xmm0, xmmword ptr [rip] # 0x82 <mag_normalize_Quatf_dependent+0x82>
		000000000000007e:  IMAGE_REL_AMD64_REL32	__xmm@3f800000000000000000000000000000
      82:      	movups	xmmword ptr [rdx], xmm0
      85:      	ret

0000000000000000 <dex_normalizedx_Quatf_independent>:
       0:      	test	r8, r8
       3:      	je	0x6b <dex_normalizedx_Quatf_independent+0x6b>
       5:      	xor	eax, eax
       7:      	xorps	xmm0, xmm0
       a:      	movss	xmm1, dword ptr [rip]   # 0x12 <dex_normalizedx_Quatf_independent+0x12>
		000000000000000e:  IMAGE_REL_AMD64_REL32	__real@34000000
      12:      	nop	word ptr cs:[rax + rax]
      20:      	movaps	xmm2, xmmword ptr [rcx + rax]
      24:      	movaps	xmm3, xmm2
      27:      	mulps	xmm3, xmm2
      2a:      	movaps	xmm4, xmm3
      2d:      	unpckhpd	xmm4, xmm3              # xmm4 = xmm4[1],xmm3[1]
      31:      	addps	xmm4, xmm3
      34:      	movaps	xmm3, xmm4
      37:      	shufps	xmm3, xmm4, 0x55        # xmm3 = xmm3[1,1],xmm4[1,1]
      3b:      	addss	xmm3, xmm4
      3f:      	xorps	xmm4, xmm4
      42:      	sqrtss	xmm4, xmm3
      46:      	cmpeqss	xmm3, xmm0
      4b:      	movaps	xmm5, xmm3
      4e:      	andnps	xmm5, xmm4
      51:      	andps	xmm3, xmm1
      54:      	orps	xmm3, xmm5
      57:      	shufps	xmm3, xmm3, 0x0         # xmm3 = xmm3[0,0,0,0]
      5b:      	divps	xmm2, xmm3
      5e:      	movaps	xmmword ptr [rdx + rax], xmm2
      62:      	add	rax, 0x10
      66:      	dec	r8
      69:      	jne	0x20 <dex_normalizedx_Quatf_independent+0x20>
      6b:      	ret

0000000000000000 <mag_normalizedx_Quatf_independent>:
       0:      	sub	rsp, 0x28
       4:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       9:      	movaps	xmmword ptr [rsp], xmm6
       d:      	test	r8, r8
      10:      	je	0x92 <mag_normalizedx_Quatf_independent+0x92>
      16:      	cmp	r8, 0x4
      1a:      	jb	0x3c <mag_normalizedx_Quatf_independent+0x3c>
      1c:      	mov	rax, r8
      1f:      	shl	rax, 0x4
      23:      	lea	r9, [rdx + rax]
      27:      	add	rax, rcx
      2a:      	cmp	rdx, rax
      2d:      	setb	al
      30:      	cmp	rcx, r9
      33:      	setb	r9b
      37:      	test	al, r9b
      3a:      	je	0xa0 <mag_normalizedx_Quatf_independent+0xa0>
      3c:      	xor	eax, eax
      3e:      	sub	r8, rax
      41:      	shl	rax, 0x4
      45:      	nop	word ptr cs:[rax + rax]
      50:      	movups	xmm0, xmmword ptr [rcx + rax]
      54:      	movaps	xmm1, xmm0
      57:      	mulps	xmm1, xmm0
      5a:      	movaps	xmm2, xmm1
      5d:      	movaps	xmm3, xmm1
      60:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      64:      	addss	xmm3, xmm1
      68:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      6c:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      6f:      	addss	xmm3, xmm2
      73:      	addss	xmm3, xmm1
      77:      	xorps	xmm1, xmm1
      7a:      	sqrtss	xmm1, xmm3
      7e:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      82:      	divps	xmm0, xmm1
      85:      	movups	xmmword ptr [rdx + rax], xmm0
      89:      	add	rax, 0x10
      8d:      	dec	r8
      90:      	jne	0x50 <mag_normalizedx_Quatf_independent+0x50>
      92:      	movaps	xmm6, xmmword ptr [rsp]
      96:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      9b:      	add	rsp, 0x28
      9f:      	ret
      a0:      	mov	rax, r8
      a3:      	and	rax, -0x4
      a7:      	xor	r9d, r9d
      aa:      	mov	r10, rax
      ad:      	nop	dword ptr [rax]
      b0:      	movss	xmm0, dword ptr [rcx + r9 + 0x30]
      b7:      	movss	xmm1, dword ptr [rcx + r9 + 0x20]
      be:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
      c1:      	movss	xmm2, dword ptr [rcx + r9 + 0x10]
      c8:      	movss	xmm0, dword ptr [rcx + r9]
      ce:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
      d1:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
      d4:      	movss	xmm1, dword ptr [rcx + r9 + 0x4]
      db:      	movss	xmm2, dword ptr [rcx + r9 + 0x8]
      e2:      	movss	xmm3, dword ptr [rcx + r9 + 0xc]
      e9:      	movss	xmm4, dword ptr [rcx + r9 + 0x34]
      f0:      	movss	xmm5, dword ptr [rcx + r9 + 0x24]
      f7:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
      fa:      	movss	xmm4, dword ptr [rcx + r9 + 0x14]
     101:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     104:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     107:      	movss	xmm4, dword ptr [rcx + r9 + 0x38]
     10e:      	movss	xmm5, dword ptr [rcx + r9 + 0x28]
     115:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     118:      	movss	xmm4, dword ptr [rcx + r9 + 0x18]
     11f:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     122:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     125:      	movaps	xmm4, xmm0
     128:      	mulps	xmm4, xmm0
     12b:      	movaps	xmm5, xmm1
     12e:      	mulps	xmm5, xmm1
     131:      	addps	xmm5, xmm4
     134:      	movaps	xmm4, xmm2
     137:      	mulps	xmm4, xmm2
     13a:      	addps	xmm4, xmm5
     13d:      	movss	xmm5, dword ptr [rcx + r9 + 0x3c]
     144:      	movss	xmm6, dword ptr [rcx + r9 + 0x2c]
     14b:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     14e:      	movss	xmm5, dword ptr [rcx + r9 + 0x1c]
     155:      	unpcklps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0],xmm3[1],xmm5[1]
     158:      	movlhps	xmm3, xmm6              # xmm3 = xmm3[0],xmm6[0]
     15b:      	movaps	xmm5, xmm3
     15e:      	mulps	xmm5, xmm3
     161:      	addps	xmm5, xmm4
     164:      	sqrtps	xmm4, xmm5
     167:      	divps	xmm1, xmm4
     16a:      	divps	xmm0, xmm4
     16d:      	divps	xmm2, xmm4
     170:      	divps	xmm3, xmm4
     173:      	movaps	xmm4, xmm3
     176:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     179:      	movaps	xmm5, xmm0
     17c:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     17f:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     183:      	movaps	xmm4, xmm2
     186:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     189:      	movaps	xmm6, xmm1
     18c:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     190:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     194:      	movaps	xmm4, xmm3
     197:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     19b:      	movaps	xmm7, xmm0
     19e:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     1a1:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     1a5:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     1a8:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     1ac:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     1b0:      	movups	xmmword ptr [rdx + r9 + 0x30], xmm1
     1b6:      	movups	xmmword ptr [rdx + r9 + 0x20], xmm7
     1bc:      	movups	xmmword ptr [rdx + r9 + 0x10], xmm6
     1c2:      	movups	xmmword ptr [rdx + r9], xmm5
     1c7:      	add	r9, 0x40
     1cb:      	add	r10, -0x4
     1cf:      	jne	0xb0 <mag_normalizedx_Quatf_independent+0xb0>
     1d5:      	cmp	r8, rax
     1d8:      	je	0x92 <mag_normalizedx_Quatf_independent+0x92>
     1de:      	jmp	0x3e <mag_normalizedx_Quatf_independent+0x3e>

0000000000000000 <dex_hamilton_Quatd_dependent>:
       0:      	sub	rsp, 0x68
       4:      	movapd	xmmword ptr [rsp + 0x50], xmm11
       b:      	movapd	xmmword ptr [rsp + 0x40], xmm10
      12:      	movapd	xmmword ptr [rsp + 0x30], xmm9
      19:      	movapd	xmmword ptr [rsp + 0x20], xmm8
      20:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      26:      	movapd	xmmword ptr [rsp], xmm6
      2b:      	test	r8, r8
      2e:      	je	0x14f <dex_hamilton_Quatd_dependent+0x14f>
      34:      	add	rcx, 0x38
      38:      	movsd	xmm0, qword ptr [rip]   # 0x40 <dex_hamilton_Quatd_dependent+0x40>
		000000000000003c:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      40:      	movsd	xmm7, qword ptr [rip]   # 0x48 <dex_hamilton_Quatd_dependent+0x48>
		0000000000000044:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      48:      	nop	dword ptr [rax + rax]
      50:      	movsd	xmm3, qword ptr [rcx - 0x38]
      55:      	movupd	xmm2, xmmword ptr [rcx - 0x30]
      5a:      	movsd	xmm1, qword ptr [rcx - 0x20]
      5f:      	movupd	xmm4, xmmword ptr [rcx - 0x10]
      64:      	movsd	xmm5, qword ptr [rcx]
      68:      	mulsd	xmm0, xmm7
      6c:      	movapd	xmm6, xmm0
      70:      	addsd	xmm6, qword ptr [rcx - 0x18]
      75:      	movapd	xmm0, xmm3
      79:      	mulsd	xmm0, xmm5
      7d:      	movapd	xmm8, xmm1
      82:      	mulsd	xmm8, xmm6
      87:      	addsd	xmm8, xmm0
      8c:      	movapd	xmm0, xmm2
      90:      	unpckhpd	xmm0, xmm2              # xmm0 = xmm0[1],xmm2[1]
      94:      	mulsd	xmm0, xmm4
      98:      	addsd	xmm0, xmm8
      9d:      	movapd	xmm8, xmm4
      a2:      	unpckhpd	xmm8, xmm4              # xmm8 = xmm8[1],xmm4[1]
      a7:      	movapd	xmm9, xmm2
      ac:      	mulsd	xmm9, xmm8
      b1:      	subsd	xmm0, xmm9
      b6:      	add	rcx, 0x40
      ba:      	dec	r8
      bd:      	jne	0x50 <dex_hamilton_Quatd_dependent+0x50>
      bf:      	movapd	xmm9, xmm5
      c4:      	unpcklpd	xmm9, xmm5              # xmm9 = xmm9[0],xmm5[0]
      c9:      	mulpd	xmm9, xmm2
      ce:      	movapd	xmm10, xmm2
      d3:      	shufpd	xmm10, xmm2, 0x1        # xmm10 = xmm10[1],xmm2[0]
      d9:      	movapd	xmm7, xmm6
      dd:      	unpcklpd	xmm7, xmm6              # xmm7 = xmm7[0],xmm6[0]
      e1:      	mulpd	xmm7, xmm10
      e6:      	movapd	xmm10, xmm1
      eb:      	unpcklpd	xmm10, xmm3             # xmm10 = xmm10[0],xmm3[0]
      f0:      	movapd	xmm11, xmm4
      f5:      	unpcklpd	xmm11, xmm4             # xmm11 = xmm11[0],xmm4[0]
      fa:      	mulpd	xmm11, xmm10
      ff:      	movapd	xmm10, xmm3
     104:      	unpcklpd	xmm10, xmm1             # xmm10 = xmm10[0],xmm1[0]
     109:      	mulpd	xmm10, xmm8
     10e:      	movapd	xmm8, xmm9
     113:      	subpd	xmm8, xmm7
     118:      	addpd	xmm7, xmm9
     11d:      	addpd	xmm8, xmm11
     122:      	subpd	xmm7, xmm11
     127:      	movsd	xmm7, xmm8              # xmm7 = xmm8[0],xmm7[1]
     12c:      	addpd	xmm7, xmm10
     131:      	mulsd	xmm1, xmm5
     135:      	mulsd	xmm3, xmm6
     139:      	subsd	xmm1, xmm3
     13d:      	mulpd	xmm2, xmm4
     141:      	subsd	xmm1, xmm2
     145:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
     149:      	subsd	xmm1, xmm2
     14d:      	jmp	0x15f <dex_hamilton_Quatd_dependent+0x15f>
     14f:      	xorpd	xmm7, xmm7
     153:      	xorpd	xmm0, xmm0
     157:      	movsd	xmm1, qword ptr [rip]   # 0x15f <dex_hamilton_Quatd_dependent+0x15f>
		000000000000015b:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     15f:      	movsd	qword ptr [rdx], xmm0
     163:      	movupd	xmmword ptr [rdx + 0x8], xmm7
     168:      	movsd	qword ptr [rdx + 0x18], xmm1
     16d:      	movaps	xmm6, xmmword ptr [rsp]
     171:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     176:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     17c:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     182:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     188:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     18e:      	add	rsp, 0x68
     192:      	ret

0000000000000000 <mag_hamilton_Quatd_dependent>:
       0:      	sub	rsp, 0x48
       4:      	movapd	xmmword ptr [rsp + 0x30], xmm9
       b:      	movapd	xmmword ptr [rsp + 0x20], xmm8
      12:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      18:      	movapd	xmmword ptr [rsp], xmm6
      1d:      	test	r8, r8
      20:      	je	0x11e <mag_hamilton_Quatd_dependent+0x11e>
      26:      	add	rcx, 0x38
      2a:      	movsd	xmm1, qword ptr [rip]   # 0x32 <mag_hamilton_Quatd_dependent+0x32>
		000000000000002e:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      32:      	movsd	xmm7, qword ptr [rip]   # 0x3a <mag_hamilton_Quatd_dependent+0x3a>
		0000000000000036:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      3a:      	nop	word ptr [rax + rax]
      40:      	movsd	xmm5, qword ptr [rcx - 0x28]
      45:      	movsd	xmm0, qword ptr [rcx - 0x20]
      4a:      	movupd	xmm3, xmmword ptr [rcx - 0x38]
      4f:      	movupd	xmm2, xmmword ptr [rcx - 0x10]
      54:      	movsd	xmm4, qword ptr [rcx]
      58:      	mulsd	xmm1, xmm7
      5c:      	movapd	xmm6, xmm1
      60:      	addsd	xmm6, qword ptr [rcx - 0x18]
      65:      	movapd	xmm1, xmm3
      69:      	mulsd	xmm1, xmm4
      6d:      	movapd	xmm8, xmm0
      72:      	mulsd	xmm8, xmm6
      77:      	addsd	xmm8, xmm1
      7c:      	movapd	xmm1, xmm3
      80:      	movsd	xmm1, xmm5              # xmm1 = xmm5[0],xmm1[1]
      84:      	mulpd	xmm1, xmm2
      88:      	movapd	xmm9, xmm1
      8d:      	unpckhpd	xmm9, xmm1              # xmm9 = xmm9[1],xmm1[1]
      92:      	subsd	xmm1, xmm9
      97:      	addsd	xmm1, xmm8
      9c:      	add	rcx, 0x40
      a0:      	dec	r8
      a3:      	jne	0x40 <mag_hamilton_Quatd_dependent+0x40>
      a5:      	movapd	xmm8, xmm3
      aa:      	shufpd	xmm8, xmm5, 0x1         # xmm8 = xmm8[1],xmm5[0]
      b0:      	movapd	xmm7, xmm4
      b4:      	unpcklpd	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0]
      b8:      	mulpd	xmm7, xmm8
      bd:      	movapd	xmm9, xmm0
      c2:      	unpcklpd	xmm9, xmm0              # xmm9 = xmm9[0],xmm0[0]
      c7:      	mulpd	xmm9, xmm2
      cc:      	addpd	xmm9, xmm7
      d1:      	movapd	xmm7, xmm2
      d5:      	shufpd	xmm7, xmm6, 0x1         # xmm7 = xmm7[1],xmm6[0]
      da:      	mulpd	xmm7, xmm3
      de:      	unpcklpd	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0]
      e2:      	mulsd	xmm3, xmm6
      e6:      	unpcklpd	xmm6, xmm2              # xmm6 = xmm6[0],xmm2[0]
      ea:      	mulpd	xmm6, xmm5
      ee:      	subpd	xmm7, xmm6
      f2:      	addpd	xmm7, xmm9
      f7:      	mulsd	xmm0, xmm4
      fb:      	xorpd	xmm4, xmm4
      ff:      	addsd	xmm4, xmm3
     103:      	mulpd	xmm8, xmm2
     108:      	addsd	xmm4, xmm8
     10d:      	unpckhpd	xmm8, xmm8              # xmm8 = xmm8[1,1]
     112:      	addsd	xmm8, xmm4
     117:      	subsd	xmm0, xmm8
     11c:      	jmp	0x12e <mag_hamilton_Quatd_dependent+0x12e>
     11e:      	xorpd	xmm7, xmm7
     122:      	movsd	xmm0, qword ptr [rip]   # 0x12a <mag_hamilton_Quatd_dependent+0x12a>
		0000000000000126:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     12a:      	xorpd	xmm1, xmm1
     12e:      	movsd	qword ptr [rdx], xmm1
     132:      	movupd	xmmword ptr [rdx + 0x8], xmm7
     137:      	movsd	qword ptr [rdx + 0x18], xmm0
     13c:      	movaps	xmm6, xmmword ptr [rsp]
     140:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     145:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     14b:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     151:      	add	rsp, 0x48
     155:      	ret

0000000000000000 <dex_general_rotate_Quatf8_independent>:
       0:      	sub	rsp, 0x168
       7:      	movaps	xmmword ptr [rsp + 0x150], xmm15
      10:      	movaps	xmmword ptr [rsp + 0x140], xmm14
      19:      	movaps	xmmword ptr [rsp + 0x130], xmm13
      22:      	movaps	xmmword ptr [rsp + 0x120], xmm12
      2b:      	movaps	xmmword ptr [rsp + 0x110], xmm11
      34:      	movaps	xmmword ptr [rsp + 0x100], xmm10
      3d:      	movaps	xmmword ptr [rsp + 0xf0], xmm9
      46:      	movaps	xmmword ptr [rsp + 0xe0], xmm8
      4f:      	movaps	xmmword ptr [rsp + 0xd0], xmm7
      57:      	movaps	xmmword ptr [rsp + 0xc0], xmm6
      5f:      	test	r8, r8
      62:      	je	0x4c4 <dex_general_rotate_Quatf8_independent+0x4c4>
      68:      	add	rcx, 0xf0
      6f:      	add	rdx, 0x50
      73:      	nop	word ptr cs:[rax + rax]
      80:      	movaps	xmm13, xmmword ptr [rcx - 0xb0]
      88:      	movaps	xmm6, xmmword ptr [rcx - 0xa0]
      8f:      	movaps	xmmword ptr [rsp + 0x30], xmm6
      94:      	movaps	xmm2, xmmword ptr [rcx - 0xf0]
      9b:      	movaps	xmmword ptr [rsp], xmm2
      9f:      	movaps	xmm14, xmmword ptr [rcx - 0xe0]
      a7:      	movaps	xmm12, xmmword ptr [rcx - 0xd0]
      af:      	movaps	xmm0, xmmword ptr [rcx - 0xc0]
      b6:      	movaps	xmmword ptr [rsp + 0x50], xmm0
      bb:      	movaps	xmm15, xmmword ptr [rcx - 0x20]
      c0:      	movaps	xmm9, xmmword ptr [rcx - 0x50]
      c5:      	movaps	xmm3, xmmword ptr [rcx - 0x40]
      c9:      	mulps	xmm0, xmm15
      cd:      	movaps	xmm11, xmmword ptr [rcx - 0x70]
      d2:      	movaps	xmm1, xmmword ptr [rcx - 0x60]
      d6:      	mulps	xmm6, xmm3
      d9:      	movaps	xmm7, xmm1
      dc:      	movaps	xmm4, xmm1
      df:      	movaps	xmmword ptr [rsp + 0x20], xmm1
      e4:      	movaps	xmm1, xmmword ptr [rcx]
      e7:      	movaps	xmm8, xmm14
      eb:      	xorps	xmm10, xmm10
      ef:      	mulps	xmm7, xmm10
      f3:      	xorps	xmm5, xmm5
      f6:      	mulps	xmm8, xmm1
      fa:      	movaps	xmm10, xmm1
      fe:      	addps	xmm8, xmm7
     102:      	movaps	xmm7, xmm11
     106:      	addps	xmm8, xmm6
     10a:      	movaps	xmm1, xmmword ptr [rcx - 0x10]
     10e:      	subps	xmm8, xmm0
     112:      	movaps	xmmword ptr [rsp + 0x90], xmm8
     11b:      	movaps	xmm8, xmm2
     11f:      	mulps	xmm7, xmm5
     122:      	mulps	xmm8, xmm1
     126:      	movaps	xmm5, xmm1
     129:      	movaps	xmmword ptr [rsp + 0x10], xmm1
     12e:      	addps	xmm8, xmm7
     132:      	movaps	xmm1, xmm13
     136:      	movaps	xmmword ptr [rsp + 0x40], xmm13
     13c:      	movaps	xmm0, xmm13
     140:      	mulps	xmm0, xmm9
     144:      	addps	xmm8, xmm0
     148:      	movaps	xmm2, xmmword ptr [rcx - 0x30]
     14c:      	movaps	xmm6, xmm12
     150:      	mulps	xmm6, xmm2
     153:      	subps	xmm8, xmm6
     157:      	movaps	xmmword ptr [rsp + 0x60], xmm8
     15d:      	movaps	xmm13, xmmword ptr [rsp + 0x30]
     163:      	movaps	xmm7, xmm13
     167:      	mulps	xmm7, xmm4
     16a:      	movaps	xmm4, xmmword ptr [rsp + 0x50]
     16f:      	movaps	xmm0, xmm4
     172:      	movaps	xmm6, xmm10
     176:      	mulps	xmm0, xmm10
     17a:      	subps	xmm0, xmm7
     17d:      	movaps	xmm7, xmm3
     180:      	xorps	xmm10, xmm10
     184:      	mulps	xmm7, xmm10
     188:      	addps	xmm0, xmm7
     18b:      	mulps	xmm1, xmm11
     18f:      	movaps	xmm7, xmm12
     193:      	mulps	xmm7, xmm5
     196:      	subps	xmm7, xmm1
     199:      	movaps	xmm8, xmm9
     19d:      	mulps	xmm8, xmm10
     1a1:      	addps	xmm7, xmm8
     1a5:      	movaps	xmm8, xmm14
     1a9:      	mulps	xmm8, xmm15
     1ad:      	addps	xmm0, xmm8
     1b1:      	movaps	xmmword ptr [rsp + 0x80], xmm0
     1b9:      	movaps	xmm8, xmm4
     1bd:      	movaps	xmm10, xmm4
     1c1:      	movaps	xmm4, xmmword ptr [rsp + 0x20]
     1c6:      	mulps	xmm10, xmm4
     1ca:      	movaps	xmm5, xmm13
     1ce:      	movaps	xmm0, xmm13
     1d2:      	mulps	xmm0, xmm6
     1d5:      	movaps	xmm13, xmm6
     1d9:      	addps	xmm0, xmm10
     1dd:      	movaps	xmm1, xmmword ptr [rsp]
     1e1:      	movaps	xmm10, xmm1
     1e5:      	mulps	xmm10, xmm2
     1e9:      	addps	xmm7, xmm10
     1ed:      	movaps	xmmword ptr [rsp + 0x70], xmm7
     1f2:      	movaps	xmm10, xmm14
     1f6:      	mulps	xmm10, xmm3
     1fa:      	subps	xmm0, xmm10
     1fe:      	movaps	xmm10, xmm15
     202:      	xorps	xmm6, xmm6
     205:      	mulps	xmm10, xmm6
     209:      	addps	xmm0, xmm10
     20d:      	movaps	xmmword ptr [rsp + 0xa0], xmm0
     215:      	movaps	xmm10, xmm12
     219:      	mulps	xmm12, xmm11
     21d:      	movaps	xmm7, xmmword ptr [rsp + 0x40]
     222:      	movaps	xmm0, xmm7
     225:      	movaps	xmm6, xmmword ptr [rsp + 0x10]
     22a:      	mulps	xmm0, xmm6
     22d:      	addps	xmm0, xmm12
     231:      	movaps	xmm12, xmm1
     235:      	mulps	xmm12, xmm9
     239:      	subps	xmm0, xmm12
     23d:      	movaps	xmm12, xmm2
     241:      	mulps	xmm12, xmmword ptr [rip] # 0x249 <dex_general_rotate_Quatf8_independent+0x249>
		0000000000000245:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000000000000000000000
     249:      	addps	xmm0, xmm12
     24d:      	movaps	xmmword ptr [rsp + 0xb0], xmm0
     255:      	mulps	xmm14, xmm4
     259:      	movaps	xmm0, xmm13
     25d:      	xorps	xmm12, xmm12
     261:      	mulps	xmm13, xmm12
     265:      	subps	xmm13, xmm14
     269:      	mulps	xmm8, xmm3
     26d:      	subps	xmm13, xmm8
     271:      	mulps	xmm5, xmm15
     275:      	subps	xmm13, xmm5
     279:      	mulps	xmm1, xmm11
     27d:      	movaps	xmm14, xmm6
     281:      	mulps	xmm14, xmm12
     285:      	subps	xmm14, xmm1
     289:      	movaps	xmm5, xmm10
     28d:      	mulps	xmm5, xmm9
     291:      	subps	xmm14, xmm5
     295:      	movaps	xmm5, xmm7
     298:      	mulps	xmm5, xmm2
     29b:      	subps	xmm14, xmm5
     29f:      	movaps	xmm1, xmm4
     2a2:      	movaps	xmm5, xmm4
     2a5:      	mulps	xmm1, xmm4
     2a8:      	movaps	xmm12, xmm3
     2ac:      	mulps	xmm3, xmm3
     2af:      	addps	xmm3, xmm1
     2b2:      	movaps	xmm7, xmm11
     2b6:      	mulps	xmm11, xmm11
     2ba:      	movaps	xmm8, xmm9
     2be:      	mulps	xmm9, xmm9
     2c2:      	addps	xmm9, xmm11
     2c6:      	movaps	xmm6, xmm15
     2ca:      	mulps	xmm15, xmm15
     2ce:      	addps	xmm15, xmm3
     2d2:      	movaps	xmm11, xmm2
     2d6:      	mulps	xmm2, xmm2
     2d9:      	addps	xmm2, xmm9
     2dd:      	movaps	xmm4, xmm0
     2e0:      	mulps	xmm4, xmm0
     2e3:      	addps	xmm4, xmm15
     2e7:      	movaps	xmm10, xmmword ptr [rsp + 0x10]
     2ed:      	movaps	xmm9, xmm10
     2f1:      	mulps	xmm9, xmm10
     2f5:      	addps	xmm9, xmm2
     2f9:      	movaps	xmm1, xmmword ptr [rip] # 0x300 <dex_general_rotate_Quatf8_independent+0x300>
		00000000000002fc:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
     300:      	xorps	xmm6, xmm1
     303:      	xorps	xmm12, xmm1
     307:      	xorps	xmm5, xmm1
     30a:      	divps	xmm5, xmm4
     30d:      	movaps	xmm2, xmm5
     310:      	movaps	xmmword ptr [rsp + 0x50], xmm5
     315:      	divps	xmm12, xmm4
     319:      	movaps	xmmword ptr [rsp + 0x30], xmm12
     31f:      	divps	xmm6, xmm4
     322:      	divps	xmm0, xmm4
     325:      	movaps	xmm4, xmm0
     328:      	movaps	xmmword ptr [rsp], xmm0
     32c:      	xorps	xmm11, xmm1
     330:      	xorps	xmm8, xmm1
     334:      	xorps	xmm7, xmm1
     337:      	divps	xmm7, xmm9
     33b:      	movaps	xmm0, xmm7
     33e:      	movaps	xmmword ptr [rsp + 0x40], xmm7
     343:      	divps	xmm8, xmm9
     347:      	movaps	xmm1, xmm8
     34b:      	divps	xmm11, xmm9
     34f:      	movaps	xmm3, xmm10
     353:      	divps	xmm3, xmm9
     357:      	movaps	xmmword ptr [rsp + 0x10], xmm3
     35c:      	movaps	xmm5, xmmword ptr [rsp + 0x90]
     364:      	mulps	xmm4, xmm5
     367:      	movaps	xmm7, xmm2
     36a:      	mulps	xmm7, xmm13
     36e:      	addps	xmm7, xmm4
     371:      	movaps	xmm4, xmm6
     374:      	movaps	xmm2, xmmword ptr [rsp + 0x80]
     37c:      	mulps	xmm4, xmm2
     37f:      	addps	xmm7, xmm4
     382:      	movaps	xmm9, xmm3
     386:      	mulps	xmm9, xmmword ptr [rsp + 0x60]
     38c:      	movaps	xmm4, xmm0
     38f:      	mulps	xmm4, xmm14
     393:      	addps	xmm4, xmm9
     397:      	movaps	xmm9, xmm11
     39b:      	movaps	xmm8, xmmword ptr [rsp + 0x70]
     3a1:      	mulps	xmm9, xmm8
     3a5:      	addps	xmm4, xmm9
     3a9:      	movaps	xmm15, xmm6
     3ad:      	mulps	xmm15, xmm5
     3b1:      	movaps	xmm9, xmm12
     3b5:      	mulps	xmm9, xmm13
     3b9:      	subps	xmm9, xmm15
     3bd:      	movaps	xmm0, xmmword ptr [rsp]
     3c1:      	movaps	xmm15, xmm0
     3c5:      	mulps	xmm15, xmm2
     3c9:      	addps	xmm9, xmm15
     3cd:      	movaps	xmm3, xmm11
     3d1:      	mulps	xmm3, xmmword ptr [rsp + 0x60]
     3d6:      	movaps	xmm2, xmm1
     3d9:      	movaps	xmmword ptr [rsp + 0x20], xmm1
     3de:      	movaps	xmm15, xmm1
     3e2:      	mulps	xmm15, xmm14
     3e6:      	subps	xmm15, xmm3
     3ea:      	movaps	xmm1, xmmword ptr [rsp + 0x10]
     3ef:      	movaps	xmm3, xmm1
     3f2:      	mulps	xmm3, xmm8
     3f6:      	addps	xmm15, xmm3
     3fa:      	movaps	xmm3, xmm12
     3fe:      	movaps	xmm5, xmmword ptr [rsp + 0xa0]
     406:      	mulps	xmm3, xmm5
     409:      	movaps	xmm12, xmmword ptr [rsp + 0x50]
     40f:      	movaps	xmm10, xmm12
     413:      	mulps	xmm10, xmm5
     417:      	mulps	xmm0, xmm5
     41a:      	movaps	xmmword ptr [rsp], xmm0
     41e:      	movaps	xmm8, xmm2
     422:      	movaps	xmm0, xmmword ptr [rsp + 0xb0]
     42a:      	mulps	xmm8, xmm0
     42e:      	movaps	xmm5, xmmword ptr [rsp + 0x40]
     433:      	movaps	xmm2, xmm5
     436:      	mulps	xmm2, xmm0
     439:      	mulps	xmm1, xmm0
     43c:      	subps	xmm7, xmm3
     43f:      	movaps	xmm0, xmm12
     443:      	mulps	xmm0, xmmword ptr [rsp + 0x80]
     44b:      	mulps	xmm5, xmmword ptr [rsp + 0x70]
     450:      	movaps	xmm12, xmmword ptr [rsp + 0x30]
     456:      	mulps	xmm12, xmmword ptr [rsp + 0x90]
     45f:      	subps	xmm4, xmm8
     463:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     469:      	mulps	xmm8, xmmword ptr [rsp + 0x60]
     46f:      	mulps	xmm6, xmm13
     473:      	addps	xmm6, xmm12
     477:      	addps	xmm9, xmm10
     47b:      	subps	xmm6, xmm0
     47e:      	addps	xmm6, xmmword ptr [rsp]
     482:      	mulps	xmm11, xmm14
     486:      	addps	xmm15, xmm2
     48a:      	addps	xmm11, xmm8
     48e:      	subps	xmm11, xmm5
     492:      	addps	xmm11, xmm1
     496:      	movaps	xmmword ptr [rdx - 0x50], xmm4
     49a:      	movaps	xmmword ptr [rdx - 0x40], xmm7
     49e:      	movaps	xmmword ptr [rdx - 0x30], xmm15
     4a3:      	movaps	xmmword ptr [rdx - 0x20], xmm9
     4a8:      	movaps	xmmword ptr [rdx - 0x10], xmm11
     4ad:      	movaps	xmmword ptr [rdx], xmm6
     4b0:      	add	rcx, 0x100
     4b7:      	add	rdx, 0x60
     4bb:      	dec	r8
     4be:      	jne	0x80 <dex_general_rotate_Quatf8_independent+0x80>
     4c4:      	movaps	xmm6, xmmword ptr [rsp + 0xc0]
     4cc:      	movaps	xmm7, xmmword ptr [rsp + 0xd0]
     4d4:      	movaps	xmm8, xmmword ptr [rsp + 0xe0]
     4dd:      	movaps	xmm9, xmmword ptr [rsp + 0xf0]
     4e6:      	movaps	xmm10, xmmword ptr [rsp + 0x100]
     4ef:      	movaps	xmm11, xmmword ptr [rsp + 0x110]
     4f8:      	movaps	xmm12, xmmword ptr [rsp + 0x120]
     501:      	movaps	xmm13, xmmword ptr [rsp + 0x130]
     50a:      	movaps	xmm14, xmmword ptr [rsp + 0x140]
     513:      	movaps	xmm15, xmmword ptr [rsp + 0x150]
     51c:      	add	rsp, 0x168
     523:      	ret

0000000000000000 <mag_general_rotate_Quatf8_independent>:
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
      40:      	je	0x22c <mag_general_rotate_Quatf8_independent+0x22c>
      46:      	add	rcx, 0x88
      4d:      	add	rdx, 0x8
      51:      	xor	eax, eax
      53:      	xorps	xmm0, xmm0
      56:      	movaps	xmm1, xmmword ptr [rip] # 0x5d <mag_general_rotate_Quatf8_independent+0x5d>
		0000000000000059:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      5d:      	xorps	xmm2, xmm2
      60:      	mov	r9, -0x80
      67:      	mov	r10, rdx
      6a:      	nop	word ptr [rax + rax]
      70:      	movss	xmm8, dword ptr [rcx + r9]
      76:      	movsd	xmm12, qword ptr [rcx + r9 + 0x80]
      80:      	movaps	xmm3, xmm12
      84:      	shufps	xmm3, xmm12, 0x55       # xmm3 = xmm3[1,1],xmm12[1,1]
      89:      	movaps	xmm4, xmm8
      8d:      	mulss	xmm4, xmm3
      91:      	movaps	xmm11, xmm12
      95:      	mulss	xmm11, xmm0
      9a:      	addss	xmm11, xmm4
      9f:      	movaps	xmm4, xmm12
      a3:      	movaps	xmm7, xmm12
      a7:      	movsd	xmm10, qword ptr [rcx + r9 - 0x8]
      ae:      	movaps	xmm5, xmm10
      b2:      	mulps	xmm5, xmm3
      b5:      	movsd	xmm9, qword ptr [rcx + r9 + 0x78]
      bc:      	movaps	xmm13, xmm9
      c0:      	mulps	xmm13, xmm2
      c4:      	addps	xmm13, xmm5
      c8:      	movaps	xmm6, xmm10
      cc:      	shufps	xmm6, xmm10, 0xe1       # xmm6 = xmm6[1,0],xmm10[2,3]
      d1:      	movaps	xmm14, xmm6
      d5:      	movss	xmm14, xmm8             # xmm14 = xmm8[0],xmm14[1,2,3]
      da:      	movaps	xmm5, xmm12
      de:      	shufps	xmm5, xmm9, 0x10        # xmm5 = xmm5[0,0],xmm9[1,0]
      e3:      	shufps	xmm5, xmm9, 0xe2        # xmm5 = xmm5[2,0],xmm9[2,3]
      e8:      	mulps	xmm5, xmm14
      ec:      	movsd	xmm14, qword ptr [rcx + r9 - 0x4]
      f3:      	mulss	xmm8, xmm12
      f8:      	unpcklps	xmm12, xmm9             # xmm12 = xmm12[0],xmm9[0],xmm12[1],xmm9[1]
      fc:      	mulps	xmm12, xmm14
     100:      	subps	xmm5, xmm12
     104:      	addps	xmm5, xmm13
     108:      	mulps	xmm6, xmm9
     10c:      	movaps	xmm12, xmm6
     110:      	shufps	xmm12, xmm6, 0x55       # xmm12 = xmm12[1,1],xmm6[1,1]
     115:      	subss	xmm6, xmm12
     11a:      	addss	xmm6, xmm11
     11f:      	mulps	xmm10, xmm9
     123:      	movaps	xmm11, xmm10
     127:      	addss	xmm11, xmm0
     12c:      	shufps	xmm10, xmm10, 0x55      # xmm10 = xmm10[1,1,1,1]
     131:      	addss	xmm10, xmm11
     136:      	movaps	xmm11, xmm3
     13a:      	mulss	xmm11, xmm0
     13f:      	addss	xmm10, xmm8
     144:      	subss	xmm11, xmm10
     149:      	movaps	xmm8, xmm9
     14d:      	mulps	xmm9, xmm9
     151:      	movaps	xmm10, xmm9
     155:      	shufps	xmm10, xmm9, 0x55       # xmm10 = xmm10[1,1],xmm9[1,1]
     15a:      	addps	xmm10, xmm9
     15e:      	xorps	xmm4, xmm1
     161:      	mulps	xmm7, xmm7
     164:      	xorps	xmm8, xmm1
     168:      	addps	xmm10, xmm7
     16c:      	shufps	xmm7, xmm7, 0x55        # xmm7 = xmm7[1,1,1,1]
     170:      	addps	xmm7, xmm10
     174:      	divss	xmm4, xmm7
     178:      	divss	xmm3, xmm7
     17c:      	shufps	xmm7, xmm7, 0x0         # xmm7 = xmm7[0,0,0,0]
     180:      	divps	xmm8, xmm7
     184:      	movaps	xmm9, xmm11
     188:      	unpcklps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0],xmm9[1],xmm11[1]
     18c:      	mulps	xmm9, xmm8
     190:      	mulss	xmm11, xmm4
     195:      	movaps	xmm7, xmm6
     198:      	mulss	xmm7, xmm3
     19c:      	unpcklps	xmm3, xmm3              # xmm3 = xmm3[0,0,1,1]
     19f:      	mulps	xmm3, xmm5
     1a2:      	addps	xmm3, xmm9
     1a6:      	addss	xmm7, xmm11
     1ab:      	movaps	xmm9, xmm6
     1af:      	shufps	xmm9, xmm5, 0xd4        # xmm9 = xmm9[0,1],xmm5[1,3]
     1b4:      	shufps	xmm9, xmm5, 0x52        # xmm9 = xmm9[2,0],xmm5[1,1]
     1b9:      	movaps	xmm10, xmm4
     1bd:      	unpcklps	xmm10, xmm8             # xmm10 = xmm10[0],xmm8[0],xmm10[1],xmm8[1]
     1c1:      	mulps	xmm10, xmm9
     1c5:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     1c8:      	shufps	xmm4, xmm8, 0xd4        # xmm4 = xmm4[0,1],xmm8[1,3]
     1cd:      	shufps	xmm4, xmm8, 0xe2        # xmm4 = xmm4[2,0],xmm8[2,3]
     1d2:      	mulps	xmm4, xmm6
     1d5:      	subps	xmm10, xmm4
     1d9:      	addps	xmm10, xmm3
     1dd:      	movaps	xmm3, xmm5
     1e0:      	shufps	xmm3, xmm5, 0x55        # xmm3 = xmm3[1,1],xmm5[1,1]
     1e4:      	mulss	xmm3, xmm8
     1e9:      	shufps	xmm8, xmm8, 0x55        # xmm8 = xmm8[1,1,1,1]
     1ee:      	mulss	xmm8, xmm5
     1f3:      	subss	xmm8, xmm3
     1f8:      	addss	xmm8, xmm7
     1fd:      	movlps	qword ptr [r10 - 0x8], xmm10
     202:      	movss	dword ptr [r10], xmm8
     207:      	add	r10, 0xc
     20b:      	add	r9, 0x10
     20f:      	jne	0x70 <mag_general_rotate_Quatf8_independent+0x70>
     215:      	inc	rax
     218:      	add	rcx, 0x100
     21f:      	add	rdx, 0x60
     223:      	cmp	rax, r8
     226:      	jne	0x60 <mag_general_rotate_Quatf8_independent+0x60>
     22c:      	movaps	xmm6, xmmword ptr [rsp]
     230:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     235:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     23b:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     241:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     247:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     24d:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     253:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     259:      	movaps	xmm14, xmmword ptr [rsp + 0x80]
     262:      	add	rsp, 0x98
     269:      	ret

0000000000000000 <dex_rotateSSE2_Quatd_independent>:
       0:      	sub	rsp, 0x38
       4:      	movapd	xmmword ptr [rsp + 0x20], xmm8
       b:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      11:      	movapd	xmmword ptr [rsp], xmm6
      16:      	test	r8, r8
      19:      	je	0x104 <dex_rotateSSE2_Quatd_independent+0x104>
      1f:      	xor	eax, eax
      21:      	nop	word ptr cs:[rax + rax]
      30:      	movsd	xmm3, qword ptr [rcx + 2*rax + 0x30]
      36:      	movapd	xmm6, xmmword ptr [rcx + 2*rax]
      3b:      	movapd	xmm2, xmmword ptr [rcx + 2*rax + 0x10]
      41:      	movapd	xmm0, xmmword ptr [rcx + 2*rax + 0x20]
      47:      	movapd	xmm4, xmm0
      4b:      	shufpd	xmm4, xmm3, 0x1         # xmm4 = xmm4[1],xmm3[0]
      50:      	movapd	xmm5, xmm6
      54:      	shufpd	xmm5, xmm2, 0x1         # xmm5 = xmm5[1],xmm2[0]
      59:      	unpcklpd	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0]
      5d:      	movapd	xmm1, xmm2
      61:      	unpcklpd	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0]
      65:      	mulpd	xmm5, xmm3
      69:      	mulpd	xmm1, xmm4
      6d:      	subpd	xmm1, xmm5
      71:      	movsd	xmm5, qword ptr [rcx + 2*rax + 0x38]
      77:      	addpd	xmm1, xmm1
      7b:      	movapd	xmm7, xmm5
      7f:      	unpcklpd	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0]
      83:      	mulpd	xmm7, xmm1
      87:      	addpd	xmm7, xmm6
      8b:      	shufpd	xmm6, xmm6, 0x1         # xmm6 = xmm6[1,0]
      90:      	mulpd	xmm6, xmm0
      94:      	movapd	xmm8, xmm6
      99:      	unpckhpd	xmm8, xmm6              # xmm8 = xmm8[1],xmm6[1]
      9e:      	subsd	xmm6, xmm8
      a3:      	addsd	xmm6, xmm6
      a7:      	mulsd	xmm5, xmm6
      ab:      	movapd	xmm8, xmm1
      b0:      	shufpd	xmm8, xmm6, 0x1         # xmm8 = xmm8[1],xmm6[0]
      b6:      	unpcklpd	xmm6, xmm1              # xmm6 = xmm6[0],xmm1[0]
      ba:      	mulpd	xmm8, xmm3
      bf:      	mulpd	xmm6, xmm4
      c3:      	subpd	xmm6, xmm8
      c8:      	addpd	xmm6, xmm7
      cc:      	addsd	xmm5, xmm2
      d0:      	movapd	xmm2, xmm0
      d4:      	unpckhpd	xmm2, xmm0              # xmm2 = xmm2[1],xmm0[1]
      d8:      	mulsd	xmm2, xmm1
      dc:      	unpckhpd	xmm1, xmm1              # xmm1 = xmm1[1,1]
      e0:      	mulsd	xmm1, xmm0
      e4:      	subsd	xmm1, xmm2
      e8:      	addsd	xmm1, xmm5
      ec:      	movapd	xmmword ptr [rdx + rax], xmm6
      f1:      	movsd	qword ptr [rdx + rax + 0x10], xmm1
      f7:      	add	rax, 0x20
      fb:      	dec	r8
      fe:      	jne	0x30 <dex_rotateSSE2_Quatd_independent+0x30>
     104:      	movaps	xmm6, xmmword ptr [rsp]
     108:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     10d:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     113:      	add	rsp, 0x38
     117:      	ret

0000000000000000 <mag_rotateSSE2_Quatd_independent>:
       0:      	sub	rsp, 0x58
       4:      	movapd	xmmword ptr [rsp + 0x40], xmm10
       b:      	movapd	xmmword ptr [rsp + 0x30], xmm9
      12:      	movapd	xmmword ptr [rsp + 0x20], xmm8
      19:      	movapd	xmmword ptr [rsp + 0x10], xmm7
      1f:      	movapd	xmmword ptr [rsp], xmm6
      24:      	test	r8, r8
      27:      	je	0x141 <mag_rotateSSE2_Quatd_independent+0x141>
      2d:      	cmp	r8, 0x1
      31:      	je	0x57 <mag_rotateSSE2_Quatd_independent+0x57>
      33:      	mov	rax, r8
      36:      	shl	rax, 0x6
      3a:      	add	rax, rcx
      3d:      	cmp	rdx, rax
      40:      	jae	0x161 <mag_rotateSSE2_Quatd_independent+0x161>
      46:      	lea	rax, [r8 + 2*r8]
      4a:      	lea	rax, [rdx + 8*rax]
      4e:      	cmp	rcx, rax
      51:      	jae	0x161 <mag_rotateSSE2_Quatd_independent+0x161>
      57:      	xor	eax, eax
      59:      	mov	r9, rax
      5c:      	shl	r9, 0x6
      60:      	add	rcx, r9
      63:      	add	rcx, 0x38
      67:      	lea	r9, [rax + 2*rax]
      6b:      	lea	rdx, [rdx + 8*r9]
      6f:      	add	rdx, 0x10
      73:      	sub	r8, rax
      76:      	nop	word ptr cs:[rax + rax]
      80:      	movsd	xmm5, qword ptr [rcx - 0x28]
      85:      	movsd	xmm0, qword ptr [rcx - 0x18]
      8a:      	movupd	xmm3, xmmword ptr [rcx - 0x38]
      8f:      	movupd	xmm2, xmmword ptr [rcx - 0x10]
      94:      	movsd	xmm1, qword ptr [rcx]
      98:      	movapd	xmm6, xmm2
      9c:      	unpcklpd	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0]
      a0:      	mulpd	xmm6, xmm3
      a4:      	movapd	xmm7, xmm3
      a8:      	movapd	xmm4, xmm6
      ac:      	unpckhpd	xmm4, xmm6              # xmm4 = xmm4[1],xmm6[1]
      b0:      	subsd	xmm4, xmm6
      b4:      	shufpd	xmm7, xmm5, 0x1         # xmm7 = xmm7[1],xmm5[0]
      b9:      	addsd	xmm4, xmm4
      bd:      	movapd	xmm6, xmm1
      c1:      	mulsd	xmm1, xmm4
      c5:      	addsd	xmm1, xmm5
      c9:      	unpcklpd	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0]
      cd:      	movapd	xmm8, xmm2
      d2:      	mulpd	xmm5, xmm2
      d6:      	shufpd	xmm8, xmm0, 0x1         # xmm8 = xmm8[1],xmm0[0]
      dc:      	mulpd	xmm7, xmm8
      e1:      	subpd	xmm5, xmm7
      e5:      	addpd	xmm5, xmm5
      e9:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
      ed:      	mulpd	xmm6, xmm5
      f1:      	movapd	xmm7, xmm5
      f5:      	shufpd	xmm7, xmm4, 0x1         # xmm7 = xmm7[1],xmm4[0]
      fa:      	unpcklpd	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
      fe:      	mulpd	xmm4, xmm2
     102:      	mulpd	xmm7, xmm8
     107:      	addpd	xmm6, xmm3
     10b:      	subpd	xmm4, xmm7
     10f:      	mulsd	xmm2, xmm5
     113:      	unpckhpd	xmm5, xmm5              # xmm5 = xmm5[1,1]
     117:      	addpd	xmm4, xmm6
     11b:      	mulsd	xmm5, xmm0
     11f:      	subsd	xmm5, xmm2
     123:      	addsd	xmm5, xmm1
     127:      	movupd	xmmword ptr [rdx - 0x10], xmm4
     12c:      	movsd	qword ptr [rdx], xmm5
     130:      	add	rcx, 0x40
     134:      	add	rdx, 0x18
     138:      	dec	r8
     13b:      	jne	0x80 <mag_rotateSSE2_Quatd_independent+0x80>
     141:      	movaps	xmm6, xmmword ptr [rsp]
     145:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     14a:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     150:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     156:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     15c:      	add	rsp, 0x58
     160:      	ret
     161:      	mov	rax, r8
     164:      	and	rax, -0x2
     168:      	lea	r9, [rcx + 0x78]
     16c:      	mov	r10, rax
     16f:      	mov	r11, rdx
     172:      	nop	word ptr cs:[rax + rax]
     180:      	movsd	xmm1, qword ptr [r9 - 0x78]
     186:      	movsd	xmm3, qword ptr [r9 - 0x70]
     18c:      	movsd	xmm7, qword ptr [r9 - 0x68]
     192:      	movhpd	xmm1, qword ptr [r9 - 0x38] # xmm1 = xmm1[0],mem[0]
     198:      	movhpd	xmm3, qword ptr [r9 - 0x30] # xmm3 = xmm3[0],mem[0]
     19e:      	movhpd	xmm7, qword ptr [r9 - 0x28] # xmm7 = xmm7[0],mem[0]
     1a4:      	movsd	xmm0, qword ptr [r9 - 0x50]
     1aa:      	movhpd	xmm0, qword ptr [r9 - 0x10] # xmm0 = xmm0[0],mem[0]
     1b0:      	movsd	xmm2, qword ptr [r9 - 0x48]
     1b6:      	movhpd	xmm2, qword ptr [r9 - 0x8] # xmm2 = xmm2[0],mem[0]
     1bc:      	movsd	xmm4, qword ptr [r9 - 0x58]
     1c2:      	movhpd	xmm4, qword ptr [r9 - 0x18] # xmm4 = xmm4[0],mem[0]
     1c8:      	movapd	xmm5, xmm1
     1cc:      	mulpd	xmm5, xmm2
     1d0:      	movapd	xmm10, xmm7
     1d5:      	movapd	xmm6, xmm3
     1d9:      	mulpd	xmm10, xmm4
     1de:      	mulpd	xmm6, xmm4
     1e2:      	movapd	xmm8, xmm1
     1e7:      	mulpd	xmm8, xmm0
     1ec:      	subpd	xmm6, xmm8
     1f1:      	movsd	xmm8, qword ptr [r9 - 0x40]
     1f7:      	movhpd	xmm8, qword ptr [r9]    # xmm8 = xmm8[0],mem[0]
     1fc:      	addpd	xmm6, xmm6
     200:      	movapd	xmm9, xmm8
     205:      	mulpd	xmm9, xmm6
     20a:      	addpd	xmm9, xmm7
     20f:      	subpd	xmm5, xmm10
     214:      	addpd	xmm5, xmm5
     218:      	movapd	xmm10, xmm8
     21d:      	mulpd	xmm7, xmm0
     221:      	mulpd	xmm10, xmm5
     226:      	addpd	xmm10, xmm3
     22b:      	mulpd	xmm3, xmm2
     22f:      	subpd	xmm7, xmm3
     233:      	addpd	xmm7, xmm7
     237:      	movapd	xmm3, xmm0
     23b:      	mulpd	xmm0, xmm6
     23f:      	mulpd	xmm6, xmm4
     243:      	mulpd	xmm4, xmm5
     247:      	mulpd	xmm3, xmm7
     24b:      	subpd	xmm4, xmm3
     24f:      	mulpd	xmm8, xmm7
     254:      	addpd	xmm8, xmm1
     259:      	addpd	xmm4, xmm9
     25e:      	mulpd	xmm7, xmm2
     262:      	mulpd	xmm5, xmm2
     266:      	subpd	xmm0, xmm5
     26a:      	addpd	xmm0, xmm8
     26f:      	subpd	xmm7, xmm6
     273:      	addpd	xmm7, xmm10
     278:      	movapd	xmm1, xmm0
     27c:      	unpcklpd	xmm1, xmm7              # xmm1 = xmm1[0],xmm7[0]
     280:      	movsd	xmm0, xmm4              # xmm0 = xmm4[0],xmm0[1]
     284:      	unpckhpd	xmm7, xmm4              # xmm7 = xmm7[1],xmm4[1]
     288:      	movupd	xmmword ptr [r11 + 0x10], xmm0
     28e:      	movupd	xmmword ptr [r11 + 0x20], xmm7
     294:      	movupd	xmmword ptr [r11], xmm1
     299:      	sub	r9, -0x80
     29d:      	add	r11, 0x30
     2a1:      	add	r10, -0x2
     2a5:      	jne	0x180 <mag_rotateSSE2_Quatd_independent+0x180>
     2ab:      	cmp	r8, rax
     2ae:      	je	0x141 <mag_rotateSSE2_Quatd_independent+0x141>
     2b4:      	jmp	0x59 <mag_rotateSSE2_Quatd_independent+0x59>

0000000000000000 <dex_rotate_Quatf8_independent>:
       0:      	sub	rsp, 0x178
       7:      	movaps	xmmword ptr [rsp + 0x160], xmm15
      10:      	movaps	xmmword ptr [rsp + 0x150], xmm14
      19:      	movaps	xmmword ptr [rsp + 0x140], xmm13
      22:      	movaps	xmmword ptr [rsp + 0x130], xmm12
      2b:      	movaps	xmmword ptr [rsp + 0x120], xmm11
      34:      	movaps	xmmword ptr [rsp + 0x110], xmm10
      3d:      	movaps	xmmword ptr [rsp + 0x100], xmm9
      46:      	movaps	xmmword ptr [rsp + 0xf0], xmm8
      4f:      	movaps	xmmword ptr [rsp + 0xe0], xmm7
      57:      	movaps	xmmword ptr [rsp + 0xd0], xmm6
      5f:      	test	r8, r8
      62:      	je	0x305 <dex_rotate_Quatf8_independent+0x305>
      68:      	add	rcx, 0xf0
      6f:      	add	rdx, 0x50
      73:      	nop	word ptr cs:[rax + rax]
      80:      	movaps	xmm3, xmmword ptr [rcx - 0x30]
      84:      	movaps	xmm6, xmmword ptr [rcx - 0x20]
      88:      	movaps	xmm12, xmmword ptr [rcx - 0x50]
      8d:      	movaps	xmm4, xmmword ptr [rcx - 0x40]
      91:      	movaps	xmm10, xmmword ptr [rcx - 0x70]
      96:      	movaps	xmm15, xmmword ptr [rcx - 0x60]
      9b:      	movaps	xmm13, xmmword ptr [rcx - 0xf0]
      a3:      	movaps	xmmword ptr [rsp + 0x70], xmm13
      a9:      	movaps	xmm9, xmmword ptr [rcx - 0xe0]
      b1:      	movaps	xmm11, xmmword ptr [rcx - 0xd0]
      b9:      	movaps	xmmword ptr [rsp + 0xa0], xmm11
      c2:      	movaps	xmm5, xmmword ptr [rcx - 0xc0]
      c9:      	movaps	xmmword ptr [rsp + 0xc0], xmm5
      d1:      	movaps	xmm7, xmmword ptr [rcx - 0xb0]
      d8:      	movaps	xmmword ptr [rsp + 0x90], xmm7
      e0:      	movaps	xmm8, xmmword ptr [rcx - 0xa0]
      e8:      	movaps	xmmword ptr [rsp + 0xb0], xmm8
      f1:      	movaps	xmm0, xmmword ptr [rcx - 0x80]
      f5:      	xorps	xmm2, xmm2
      f8:      	mulps	xmm0, xmm2
      fb:      	movaps	xmm1, xmmword ptr [rcx - 0x90]
     102:      	mulps	xmm1, xmm2
     105:      	movaps	xmm2, xmm4
     108:      	mulps	xmm2, xmm5
     10b:      	movaps	xmm14, xmm15
     10f:      	mulps	xmm14, xmm9
     113:      	addps	xmm14, xmm2
     117:      	movaps	xmm2, xmm6
     11a:      	mulps	xmm2, xmm8
     11e:      	addps	xmm14, xmm2
     122:      	movaps	xmm2, xmm12
     126:      	mulps	xmm2, xmm11
     12a:      	addps	xmm14, xmm0
     12e:      	movaps	xmm5, xmm10
     132:      	movaps	xmm8, xmm10
     136:      	movaps	xmmword ptr [rsp + 0x20], xmm10
     13c:      	mulps	xmm5, xmm13
     140:      	addps	xmm5, xmm2
     143:      	movaps	xmm0, xmm3
     146:      	mulps	xmm0, xmm7
     149:      	addps	xmm5, xmm0
     14c:      	addps	xmm5, xmm1
     14f:      	addps	xmm14, xmm14
     153:      	movaps	xmm0, xmm15
     157:      	mulps	xmm0, xmm14
     15b:      	movaps	xmm1, xmm4
     15e:      	mulps	xmm1, xmm14
     162:      	movaps	xmmword ptr [rsp + 0x60], xmm1
     167:      	mulps	xmm14, xmm6
     16b:      	movaps	xmm13, xmmword ptr [rcx]
     16f:      	movaps	xmm1, xmm13
     173:      	addps	xmm1, xmm13
     177:      	movaps	xmmword ptr [rsp + 0x80], xmm1
     17f:      	mulps	xmm13, xmm1
     183:      	movaps	xmm1, xmmword ptr [rip] # 0x18a <dex_rotate_Quatf8_independent+0x18a>
		0000000000000186:  IMAGE_REL_AMD64_REL32	__xmm@bf800000bf800000bf800000bf800000
     18a:      	addps	xmm13, xmm1
     18e:      	movaps	xmmword ptr [rsp + 0x50], xmm6
     193:      	mulps	xmm6, xmm9
     197:      	movaps	xmmword ptr [rsp + 0x40], xmm6
     19c:      	movaps	xmm7, xmm4
     19f:      	mulps	xmm4, xmm9
     1a3:      	movaps	xmmword ptr [rsp + 0x30], xmm4
     1a8:      	movaps	xmm10, xmm9
     1ac:      	mulps	xmm10, xmm13
     1b0:      	addps	xmm10, xmm0
     1b4:      	addps	xmm5, xmm5
     1b7:      	movaps	xmm2, xmm8
     1bb:      	mulps	xmm2, xmm5
     1be:      	movaps	xmm4, xmm12
     1c2:      	mulps	xmm4, xmm5
     1c5:      	mulps	xmm5, xmm3
     1c8:      	movaps	xmm0, xmmword ptr [rcx - 0x10]
     1cc:      	movaps	xmm9, xmm0
     1d0:      	addps	xmm9, xmm0
     1d4:      	mulps	xmm0, xmm9
     1d8:      	addps	xmm0, xmm1
     1db:      	movaps	xmm11, xmm3
     1df:      	movaps	xmm6, xmmword ptr [rsp + 0x70]
     1e4:      	mulps	xmm3, xmm6
     1e7:      	movaps	xmmword ptr [rsp], xmm3
     1eb:      	movaps	xmm1, xmm12
     1ef:      	mulps	xmm1, xmm6
     1f2:      	movaps	xmmword ptr [rsp + 0x10], xmm1
     1f7:      	movaps	xmm1, xmm6
     1fa:      	mulps	xmm1, xmm0
     1fd:      	addps	xmm1, xmm2
     200:      	movaps	xmm8, xmmword ptr [rsp + 0xc0]
     209:      	movaps	xmm2, xmm8
     20d:      	mulps	xmm2, xmm13
     211:      	addps	xmm2, xmmword ptr [rsp + 0x60]
     216:      	movaps	xmm6, xmmword ptr [rsp + 0xa0]
     21e:      	movaps	xmm3, xmm6
     221:      	mulps	xmm3, xmm0
     224:      	addps	xmm3, xmm4
     227:      	movaps	xmm4, xmmword ptr [rsp + 0xb0]
     22f:      	mulps	xmm13, xmm4
     233:      	addps	xmm13, xmm14
     237:      	movaps	xmm14, xmmword ptr [rsp + 0x90]
     240:      	mulps	xmm0, xmm14
     244:      	addps	xmm0, xmm5
     247:      	movaps	xmm5, xmm8
     24b:      	movaps	xmm8, xmmword ptr [rsp + 0x50]
     251:      	mulps	xmm8, xmm5
     255:      	mulps	xmm7, xmm4
     258:      	subps	xmm7, xmm8
     25c:      	mulps	xmm11, xmm6
     260:      	mulps	xmm12, xmm14
     264:      	subps	xmm12, xmm11
     268:      	mulps	xmm4, xmm15
     26c:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     272:      	subps	xmm8, xmm4
     276:      	movaps	xmm4, xmmword ptr [rsp + 0x20]
     27b:      	mulps	xmm14, xmm4
     27f:      	movaps	xmm11, xmmword ptr [rsp]
     284:      	subps	xmm11, xmm14
     288:      	mulps	xmm15, xmm5
     28c:      	subps	xmm15, xmmword ptr [rsp + 0x30]
     292:      	mulps	xmm4, xmm6
     295:      	subps	xmm4, xmmword ptr [rsp + 0x10]
     29a:      	movaps	xmm5, xmmword ptr [rsp + 0x80]
     2a2:      	mulps	xmm7, xmm5
     2a5:      	addps	xmm7, xmm10
     2a9:      	mulps	xmm12, xmm9
     2ad:      	addps	xmm12, xmm1
     2b1:      	movaps	xmm1, xmm8
     2b5:      	mulps	xmm1, xmm5
     2b8:      	addps	xmm1, xmm2
     2bb:      	movaps	xmm2, xmm1
     2be:      	movaps	xmm1, xmm11
     2c2:      	mulps	xmm1, xmm9
     2c6:      	addps	xmm1, xmm3
     2c9:      	mulps	xmm15, xmm5
     2cd:      	addps	xmm15, xmm13
     2d1:      	mulps	xmm4, xmm9
     2d5:      	addps	xmm4, xmm0
     2d8:      	movaps	xmmword ptr [rdx - 0x50], xmm12
     2dd:      	movaps	xmmword ptr [rdx - 0x40], xmm7
     2e1:      	movaps	xmmword ptr [rdx - 0x30], xmm1
     2e5:      	movaps	xmmword ptr [rdx - 0x20], xmm2
     2e9:      	movaps	xmmword ptr [rdx - 0x10], xmm4
     2ed:      	movaps	xmmword ptr [rdx], xmm15
     2f1:      	add	rcx, 0x100
     2f8:      	add	rdx, 0x60
     2fc:      	dec	r8
     2ff:      	jne	0x80 <dex_rotate_Quatf8_independent+0x80>
     305:      	movaps	xmm6, xmmword ptr [rsp + 0xd0]
     30d:      	movaps	xmm7, xmmword ptr [rsp + 0xe0]
     315:      	movaps	xmm8, xmmword ptr [rsp + 0xf0]
     31e:      	movaps	xmm9, xmmword ptr [rsp + 0x100]
     327:      	movaps	xmm10, xmmword ptr [rsp + 0x110]
     330:      	movaps	xmm11, xmmword ptr [rsp + 0x120]
     339:      	movaps	xmm12, xmmword ptr [rsp + 0x130]
     342:      	movaps	xmm13, xmmword ptr [rsp + 0x140]
     34b:      	movaps	xmm14, xmmword ptr [rsp + 0x150]
     354:      	movaps	xmm15, xmmword ptr [rsp + 0x160]
     35d:      	add	rsp, 0x178
     364:      	ret

0000000000000000 <mag_rotate_Quatf8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x88
      10:      	movaps	xmmword ptr [rsp + 0x70], xmm13
      16:      	movaps	xmmword ptr [rsp + 0x60], xmm12
      1c:      	movaps	xmmword ptr [rsp + 0x50], xmm11
      22:      	movaps	xmmword ptr [rsp + 0x40], xmm10
      28:      	movaps	xmmword ptr [rsp + 0x30], xmm9
      2e:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      34:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      39:      	movaps	xmmword ptr [rsp], xmm6
      3d:      	test	r8, r8
      40:      	je	0x652 <mag_rotate_Quatf8_independent+0x652>
      46:      	cmp	r8, 0x4
      4a:      	jb	0x73 <mag_rotate_Quatf8_independent+0x73>
      4c:      	mov	rax, r8
      4f:      	shl	rax, 0x8
      53:      	add	rax, rcx
      56:      	cmp	rdx, rax
      59:      	jae	0x690 <mag_rotate_Quatf8_independent+0x690>
      5f:      	lea	rax, [r8 + 2*r8]
      63:      	shl	rax, 0x5
      67:      	add	rax, rdx
      6a:      	cmp	rcx, rax
      6d:      	jae	0x690 <mag_rotate_Quatf8_independent+0x690>
      73:      	xor	eax, eax
      75:      	mov	r9, rax
      78:      	shl	r9, 0x8
      7c:      	add	rcx, r9
      7f:      	add	rcx, 0xfc
      86:      	lea	r9, [rax + 2*rax]
      8a:      	shl	r9, 0x5
      8e:      	add	rdx, r9
      91:      	add	rdx, 0x5c
      95:      	sub	r8, rax
      98:      	nop	dword ptr [rax + rax]
      a0:      	movss	xmm4, dword ptr [rcx - 0xf4]
      a8:      	movss	xmm2, dword ptr [rcx - 0x7c]
      ad:      	movss	xmm0, dword ptr [rcx - 0x70]
      b2:      	movsd	xmm3, qword ptr [rcx - 0x78]
      b7:      	movsd	xmm6, qword ptr [rcx - 0xfc]
      bf:      	movsd	xmm7, qword ptr [rcx - 0xf8]
      c7:      	movaps	xmm1, xmm6
      ca:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
      ce:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
      d2:      	movaps	xmm5, xmm2
      d5:      	mulps	xmm1, xmm3
      d8:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
      dc:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
      e0:      	mulps	xmm7, xmm5
      e3:      	subps	xmm1, xmm7
      e6:      	addps	xmm1, xmm1
      e9:      	movaps	xmm7, xmm0
      ec:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
      ef:      	movaps	xmm8, xmm6
      f3:      	mulps	xmm7, xmm1
      f6:      	addps	xmm7, xmm6
      f9:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
      fd:      	mulss	xmm6, xmm2
     101:      	mulss	xmm8, xmm3
     106:      	subss	xmm6, xmm8
     10b:      	addss	xmm6, xmm6
     10f:      	mulss	xmm0, xmm6
     113:      	movaps	xmm8, xmm6
     117:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     11b:      	mulps	xmm8, xmm3
     11f:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     123:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     127:      	mulps	xmm6, xmm5
     12a:      	addss	xmm0, xmm4
     12e:      	subps	xmm8, xmm6
     132:      	mulss	xmm3, xmm1
     136:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     13a:      	addps	xmm8, xmm7
     13e:      	mulss	xmm1, xmm2
     142:      	subss	xmm1, xmm3
     146:      	addss	xmm1, xmm0
     14a:      	movlps	qword ptr [rdx - 0x5c], xmm8
     14f:      	movss	dword ptr [rdx - 0x54], xmm1
     154:      	movss	xmm4, dword ptr [rcx - 0xe4]
     15c:      	movss	xmm2, dword ptr [rcx - 0x6c]
     161:      	movss	xmm0, dword ptr [rcx - 0x60]
     166:      	movsd	xmm3, qword ptr [rcx - 0x68]
     16b:      	movsd	xmm6, qword ptr [rcx - 0xec]
     173:      	movsd	xmm7, qword ptr [rcx - 0xe8]
     17b:      	movaps	xmm1, xmm6
     17e:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     182:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     186:      	movaps	xmm5, xmm2
     189:      	mulps	xmm1, xmm3
     18c:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     190:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     194:      	mulps	xmm7, xmm5
     197:      	subps	xmm1, xmm7
     19a:      	addps	xmm1, xmm1
     19d:      	movaps	xmm7, xmm0
     1a0:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     1a3:      	movaps	xmm8, xmm6
     1a7:      	mulps	xmm7, xmm1
     1aa:      	addps	xmm7, xmm6
     1ad:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     1b1:      	mulss	xmm6, xmm2
     1b5:      	mulss	xmm8, xmm3
     1ba:      	subss	xmm6, xmm8
     1bf:      	addss	xmm6, xmm6
     1c3:      	mulss	xmm0, xmm6
     1c7:      	movaps	xmm8, xmm6
     1cb:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     1cf:      	mulps	xmm8, xmm3
     1d3:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     1d7:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     1db:      	mulps	xmm6, xmm5
     1de:      	addss	xmm0, xmm4
     1e2:      	subps	xmm8, xmm6
     1e6:      	mulss	xmm3, xmm1
     1ea:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     1ee:      	addps	xmm8, xmm7
     1f2:      	mulss	xmm1, xmm2
     1f6:      	subss	xmm1, xmm3
     1fa:      	addss	xmm1, xmm0
     1fe:      	movlps	qword ptr [rdx - 0x50], xmm8
     203:      	movss	dword ptr [rdx - 0x48], xmm1
     208:      	movss	xmm4, dword ptr [rcx - 0xd4]
     210:      	movss	xmm2, dword ptr [rcx - 0x5c]
     215:      	movss	xmm0, dword ptr [rcx - 0x50]
     21a:      	movsd	xmm3, qword ptr [rcx - 0x58]
     21f:      	movsd	xmm6, qword ptr [rcx - 0xdc]
     227:      	movsd	xmm7, qword ptr [rcx - 0xd8]
     22f:      	movaps	xmm1, xmm6
     232:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     236:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     23a:      	movaps	xmm5, xmm2
     23d:      	mulps	xmm1, xmm3
     240:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     244:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     248:      	mulps	xmm7, xmm5
     24b:      	subps	xmm1, xmm7
     24e:      	addps	xmm1, xmm1
     251:      	movaps	xmm7, xmm0
     254:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     257:      	movaps	xmm8, xmm6
     25b:      	mulps	xmm7, xmm1
     25e:      	addps	xmm7, xmm6
     261:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     265:      	mulss	xmm6, xmm2
     269:      	mulss	xmm8, xmm3
     26e:      	subss	xmm6, xmm8
     273:      	addss	xmm6, xmm6
     277:      	mulss	xmm0, xmm6
     27b:      	movaps	xmm8, xmm6
     27f:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     283:      	mulps	xmm8, xmm3
     287:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     28b:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     28f:      	mulps	xmm6, xmm5
     292:      	addss	xmm0, xmm4
     296:      	subps	xmm8, xmm6
     29a:      	mulss	xmm3, xmm1
     29e:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     2a2:      	addps	xmm8, xmm7
     2a6:      	mulss	xmm1, xmm2
     2aa:      	subss	xmm1, xmm3
     2ae:      	addss	xmm1, xmm0
     2b2:      	movlps	qword ptr [rdx - 0x44], xmm8
     2b7:      	movss	dword ptr [rdx - 0x3c], xmm1
     2bc:      	movss	xmm4, dword ptr [rcx - 0xc4]
     2c4:      	movss	xmm2, dword ptr [rcx - 0x4c]
     2c9:      	movss	xmm0, dword ptr [rcx - 0x40]
     2ce:      	movsd	xmm3, qword ptr [rcx - 0x48]
     2d3:      	movsd	xmm6, qword ptr [rcx - 0xcc]
     2db:      	movsd	xmm7, qword ptr [rcx - 0xc8]
     2e3:      	movaps	xmm1, xmm6
     2e6:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     2ea:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     2ee:      	movaps	xmm5, xmm2
     2f1:      	mulps	xmm1, xmm3
     2f4:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     2f8:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     2fc:      	mulps	xmm7, xmm5
     2ff:      	subps	xmm1, xmm7
     302:      	addps	xmm1, xmm1
     305:      	movaps	xmm7, xmm0
     308:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     30b:      	movaps	xmm8, xmm6
     30f:      	mulps	xmm7, xmm1
     312:      	addps	xmm7, xmm6
     315:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     319:      	mulss	xmm6, xmm2
     31d:      	mulss	xmm8, xmm3
     322:      	subss	xmm6, xmm8
     327:      	addss	xmm6, xmm6
     32b:      	mulss	xmm0, xmm6
     32f:      	movaps	xmm8, xmm6
     333:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     337:      	mulps	xmm8, xmm3
     33b:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     33f:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     343:      	mulps	xmm6, xmm5
     346:      	addss	xmm0, xmm4
     34a:      	subps	xmm8, xmm6
     34e:      	mulss	xmm3, xmm1
     352:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     356:      	addps	xmm8, xmm7
     35a:      	mulss	xmm1, xmm2
     35e:      	subss	xmm1, xmm3
     362:      	addss	xmm1, xmm0
     366:      	movlps	qword ptr [rdx - 0x38], xmm8
     36b:      	movss	dword ptr [rdx - 0x30], xmm1
     370:      	movss	xmm4, dword ptr [rcx - 0xb4]
     378:      	movss	xmm2, dword ptr [rcx - 0x3c]
     37d:      	movss	xmm0, dword ptr [rcx - 0x30]
     382:      	movsd	xmm3, qword ptr [rcx - 0x38]
     387:      	movsd	xmm6, qword ptr [rcx - 0xbc]
     38f:      	movsd	xmm7, qword ptr [rcx - 0xb8]
     397:      	movaps	xmm1, xmm6
     39a:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     39e:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     3a2:      	movaps	xmm5, xmm2
     3a5:      	mulps	xmm1, xmm3
     3a8:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     3ac:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     3b0:      	mulps	xmm7, xmm5
     3b3:      	subps	xmm1, xmm7
     3b6:      	addps	xmm1, xmm1
     3b9:      	movaps	xmm7, xmm0
     3bc:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     3bf:      	movaps	xmm8, xmm6
     3c3:      	mulps	xmm7, xmm1
     3c6:      	addps	xmm7, xmm6
     3c9:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     3cd:      	mulss	xmm6, xmm2
     3d1:      	mulss	xmm8, xmm3
     3d6:      	subss	xmm6, xmm8
     3db:      	addss	xmm6, xmm6
     3df:      	mulss	xmm0, xmm6
     3e3:      	movaps	xmm8, xmm6
     3e7:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     3eb:      	mulps	xmm8, xmm3
     3ef:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     3f3:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     3f7:      	mulps	xmm6, xmm5
     3fa:      	addss	xmm0, xmm4
     3fe:      	subps	xmm8, xmm6
     402:      	mulss	xmm3, xmm1
     406:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     40a:      	addps	xmm8, xmm7
     40e:      	mulss	xmm1, xmm2
     412:      	subss	xmm1, xmm3
     416:      	addss	xmm1, xmm0
     41a:      	movlps	qword ptr [rdx - 0x2c], xmm8
     41f:      	movss	dword ptr [rdx - 0x24], xmm1
     424:      	movss	xmm4, dword ptr [rcx - 0xa4]
     42c:      	movss	xmm2, dword ptr [rcx - 0x2c]
     431:      	movss	xmm0, dword ptr [rcx - 0x20]
     436:      	movsd	xmm3, qword ptr [rcx - 0x28]
     43b:      	movsd	xmm6, qword ptr [rcx - 0xac]
     443:      	movsd	xmm7, qword ptr [rcx - 0xa8]
     44b:      	movaps	xmm1, xmm6
     44e:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     452:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     456:      	movaps	xmm5, xmm2
     459:      	mulps	xmm1, xmm3
     45c:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     460:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     464:      	mulps	xmm7, xmm5
     467:      	subps	xmm1, xmm7
     46a:      	addps	xmm1, xmm1
     46d:      	movaps	xmm7, xmm0
     470:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     473:      	movaps	xmm8, xmm6
     477:      	mulps	xmm7, xmm1
     47a:      	addps	xmm7, xmm6
     47d:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     481:      	mulss	xmm6, xmm2
     485:      	mulss	xmm8, xmm3
     48a:      	subss	xmm6, xmm8
     48f:      	addss	xmm6, xmm6
     493:      	mulss	xmm0, xmm6
     497:      	movaps	xmm8, xmm6
     49b:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     49f:      	mulps	xmm8, xmm3
     4a3:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     4a7:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     4ab:      	mulps	xmm6, xmm5
     4ae:      	addss	xmm0, xmm4
     4b2:      	subps	xmm8, xmm6
     4b6:      	mulss	xmm3, xmm1
     4ba:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     4be:      	addps	xmm8, xmm7
     4c2:      	mulss	xmm1, xmm2
     4c6:      	subss	xmm1, xmm3
     4ca:      	addss	xmm1, xmm0
     4ce:      	movlps	qword ptr [rdx - 0x20], xmm8
     4d3:      	movss	dword ptr [rdx - 0x18], xmm1
     4d8:      	movss	xmm4, dword ptr [rcx - 0x94]
     4e0:      	movss	xmm2, dword ptr [rcx - 0x1c]
     4e5:      	movss	xmm0, dword ptr [rcx - 0x10]
     4ea:      	movsd	xmm3, qword ptr [rcx - 0x18]
     4ef:      	movsd	xmm6, qword ptr [rcx - 0x9c]
     4f7:      	movsd	xmm7, qword ptr [rcx - 0x98]
     4ff:      	movaps	xmm1, xmm6
     502:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     506:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     50a:      	movaps	xmm5, xmm2
     50d:      	mulps	xmm1, xmm3
     510:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     514:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     518:      	mulps	xmm7, xmm5
     51b:      	subps	xmm1, xmm7
     51e:      	addps	xmm1, xmm1
     521:      	movaps	xmm7, xmm0
     524:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     527:      	movaps	xmm8, xmm6
     52b:      	mulps	xmm7, xmm1
     52e:      	addps	xmm7, xmm6
     531:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     535:      	mulss	xmm6, xmm2
     539:      	mulss	xmm8, xmm3
     53e:      	subss	xmm6, xmm8
     543:      	addss	xmm6, xmm6
     547:      	mulss	xmm0, xmm6
     54b:      	movaps	xmm8, xmm6
     54f:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     553:      	mulps	xmm8, xmm3
     557:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     55b:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     55f:      	mulps	xmm6, xmm5
     562:      	addss	xmm0, xmm4
     566:      	subps	xmm8, xmm6
     56a:      	mulss	xmm3, xmm1
     56e:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     572:      	addps	xmm8, xmm7
     576:      	mulss	xmm1, xmm2
     57a:      	subss	xmm1, xmm3
     57e:      	addss	xmm1, xmm0
     582:      	movlps	qword ptr [rdx - 0x14], xmm8
     587:      	movss	dword ptr [rdx - 0xc], xmm1
     58c:      	movss	xmm4, dword ptr [rcx - 0x84]
     594:      	movss	xmm2, dword ptr [rcx - 0xc]
     599:      	movss	xmm0, dword ptr [rcx]
     59d:      	movsd	xmm3, qword ptr [rcx - 0x8]
     5a2:      	movsd	xmm6, qword ptr [rcx - 0x8c]
     5aa:      	movsd	xmm7, qword ptr [rcx - 0x88]
     5b2:      	movaps	xmm1, xmm6
     5b5:      	shufps	xmm1, xmm6, 0x0         # xmm1 = xmm1[0,0],xmm6[0,0]
     5b9:      	movss	xmm1, xmm4              # xmm1 = xmm4[0],xmm1[1,2,3]
     5bd:      	movaps	xmm5, xmm2
     5c0:      	mulps	xmm1, xmm3
     5c3:      	shufps	xmm5, xmm3, 0xd4        # xmm5 = xmm5[0,1],xmm3[1,3]
     5c7:      	shufps	xmm5, xmm3, 0x52        # xmm5 = xmm5[2,0],xmm3[1,1]
     5cb:      	mulps	xmm7, xmm5
     5ce:      	subps	xmm1, xmm7
     5d1:      	addps	xmm1, xmm1
     5d4:      	movaps	xmm7, xmm0
     5d7:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     5da:      	movaps	xmm8, xmm6
     5de:      	mulps	xmm7, xmm1
     5e1:      	addps	xmm7, xmm6
     5e4:      	shufps	xmm6, xmm6, 0x55        # xmm6 = xmm6[1,1,1,1]
     5e8:      	mulss	xmm6, xmm2
     5ec:      	mulss	xmm8, xmm3
     5f1:      	subss	xmm6, xmm8
     5f6:      	addss	xmm6, xmm6
     5fa:      	mulss	xmm0, xmm6
     5fe:      	movaps	xmm8, xmm6
     602:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     606:      	mulps	xmm8, xmm3
     60a:      	shufps	xmm6, xmm1, 0xd4        # xmm6 = xmm6[0,1],xmm1[1,3]
     60e:      	shufps	xmm6, xmm1, 0xe2        # xmm6 = xmm6[2,0],xmm1[2,3]
     612:      	mulps	xmm6, xmm5
     615:      	addss	xmm0, xmm4
     619:      	subps	xmm8, xmm6
     61d:      	mulss	xmm3, xmm1
     621:      	shufps	xmm1, xmm1, 0x55        # xmm1 = xmm1[1,1,1,1]
     625:      	addps	xmm8, xmm7
     629:      	mulss	xmm1, xmm2
     62d:      	subss	xmm1, xmm3
     631:      	addss	xmm1, xmm0
     635:      	movlps	qword ptr [rdx - 0x8], xmm8
     63a:      	movss	dword ptr [rdx], xmm1
     63e:      	add	rcx, 0x100
     645:      	add	rdx, 0x60
     649:      	dec	r8
     64c:      	jne	0xa0 <mag_rotate_Quatf8_independent+0xa0>
     652:      	movaps	xmm6, xmmword ptr [rsp]
     656:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     65b:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
     661:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
     667:      	movaps	xmm10, xmmword ptr [rsp + 0x40]
     66d:      	movaps	xmm11, xmmword ptr [rsp + 0x50]
     673:      	movaps	xmm12, xmmword ptr [rsp + 0x60]
     679:      	movaps	xmm13, xmmword ptr [rsp + 0x70]
     67f:      	add	rsp, 0x88
     686:      	pop	rbx
     687:      	pop	rdi
     688:      	pop	rsi
     689:      	pop	r12
     68b:      	pop	r14
     68d:      	pop	r15
     68f:      	ret
     690:      	mov	rax, r8
     693:      	and	rax, -0x4
     697:      	xor	r9d, r9d
     69a:      	nop	word ptr [rax + rax]
     6a0:      	mov	rbx, r9
     6a3:      	or	rbx, 0x1
     6a7:      	mov	r15, r9
     6aa:      	mov	r12, r9
     6ad:      	or	r15, 0x2
     6b1:      	or	r12, 0x3
     6b5:      	mov	r14, r9
     6b8:      	lea	rsi, [r9 + 2*r9]
     6bc:      	shl	r14, 0x8
     6c0:      	shl	rsi, 0x5
     6c4:      	lea	r11, [rbx + 2*rbx]
     6c8:      	shl	rbx, 0x8
     6cc:      	shl	r11, 0x5
     6d0:      	lea	r10, [r15 + 2*r15]
     6d4:      	shl	r15, 0x8
     6d8:      	lea	rdi, [r12 + 2*r12]
     6dc:      	shl	r10, 0x5
     6e0:      	shl	r12, 0x8
     6e4:      	shl	rdi, 0x5
     6e8:      	movss	xmm0, dword ptr [rcx + r12]
     6ee:      	movss	xmm1, dword ptr [rcx + r12 + 0x4]
     6f5:      	movss	xmm2, dword ptr [rcx + r12 + 0x8]
     6fc:      	movss	xmm6, dword ptr [rcx + r12 + 0x80]
     706:      	movss	xmm7, dword ptr [rcx + r15]
     70c:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     70f:      	movss	xmm5, dword ptr [rcx + r15 + 0x4]
     716:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     719:      	movss	xmm3, dword ptr [rcx + r15 + 0x8]
     720:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     723:      	movss	xmm0, dword ptr [rcx + r15 + 0x80]
     72d:      	movss	xmm2, dword ptr [rcx + r14]
     733:      	movss	xmm4, dword ptr [rcx + r14 + 0x4]
     73a:      	unpcklps	xmm0, xmm6              # xmm0 = xmm0[0],xmm6[0],xmm0[1],xmm6[1]
     73d:      	movss	xmm6, dword ptr [rcx + r14 + 0x8]
     744:      	movss	xmm1, dword ptr [rcx + r14 + 0x80]
     74e:      	movss	xmm8, dword ptr [rcx + rbx]
     754:      	unpcklps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0],xmm2[1],xmm8[1]
     758:      	movss	xmm8, dword ptr [rcx + rbx + 0x4]
     75f:      	unpcklps	xmm4, xmm8              # xmm4 = xmm4[0],xmm8[0],xmm4[1],xmm8[1]
     763:      	movss	xmm8, dword ptr [rcx + rbx + 0x8]
     76a:      	movlhps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0]
     76d:      	unpcklps	xmm6, xmm8              # xmm6 = xmm6[0],xmm8[0],xmm6[1],xmm8[1]
     771:      	movss	xmm7, dword ptr [rcx + rbx + 0x80]
     77a:      	unpcklps	xmm1, xmm7              # xmm1 = xmm1[0],xmm7[0],xmm1[1],xmm7[1]
     77d:      	movlhps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     780:      	movss	xmm5, dword ptr [rcx + r12 + 0x84]
     78a:      	movss	xmm7, dword ptr [rcx + r15 + 0x84]
     794:      	unpcklps	xmm7, xmm5              # xmm7 = xmm7[0],xmm5[0],xmm7[1],xmm5[1]
     797:      	movlhps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0]
     79a:      	movss	xmm5, dword ptr [rcx + r14 + 0x84]
     7a4:      	movss	xmm3, dword ptr [rcx + rbx + 0x84]
     7ad:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     7b0:      	movlhps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0]
     7b3:      	movss	xmm0, dword ptr [rcx + r12 + 0x88]
     7bd:      	movss	xmm8, dword ptr [rcx + r15 + 0x88]
     7c7:      	unpcklps	xmm8, xmm0              # xmm8 = xmm8[0],xmm0[0],xmm8[1],xmm0[1]
     7cb:      	movlhps	xmm5, xmm7              # xmm5 = xmm5[0],xmm7[0]
     7ce:      	movss	xmm3, dword ptr [rcx + r14 + 0x88]
     7d8:      	movss	xmm0, dword ptr [rcx + rbx + 0x88]
     7e1:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
     7e4:      	movlhps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0]
     7e8:      	movaps	xmm0, xmm2
     7eb:      	mulps	xmm0, xmm3
     7ee:      	movaps	xmm8, xmm6
     7f2:      	mulps	xmm8, xmm1
     7f6:      	movaps	xmm7, xmm4
     7f9:      	mulps	xmm7, xmm1
     7fc:      	movaps	xmm9, xmm2
     800:      	subps	xmm0, xmm8
     804:      	mulps	xmm9, xmm5
     808:      	subps	xmm7, xmm9
     80c:      	movss	xmm8, dword ptr [rcx + r12 + 0x8c]
     816:      	addps	xmm0, xmm0
     819:      	movss	xmm9, dword ptr [rcx + r15 + 0x8c]
     823:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     827:      	movss	xmm8, dword ptr [rcx + r14 + 0x8c]
     831:      	addps	xmm7, xmm7
     834:      	movss	xmm10, dword ptr [rcx + rbx + 0x8c]
     83e:      	unpcklps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0],xmm8[1],xmm10[1]
     842:      	movlhps	xmm8, xmm9              # xmm8 = xmm8[0],xmm9[0]
     846:      	movaps	xmm10, xmm8
     84a:      	movaps	xmm9, xmm8
     84e:      	mulps	xmm8, xmm7
     852:      	addps	xmm8, xmm6
     856:      	mulps	xmm9, xmm0
     85a:      	addps	xmm9, xmm4
     85e:      	mulps	xmm6, xmm5
     861:      	mulps	xmm4, xmm3
     864:      	subps	xmm6, xmm4
     867:      	addps	xmm6, xmm6
     86a:      	mulps	xmm10, xmm6
     86e:      	movaps	xmm4, xmm3
     871:      	mulps	xmm3, xmm6
     874:      	mulps	xmm6, xmm5
     877:      	addps	xmm10, xmm2
     87b:      	mulps	xmm5, xmm7
     87e:      	mulps	xmm4, xmm0
     881:      	subps	xmm5, xmm4
     884:      	addps	xmm5, xmm10
     888:      	mulps	xmm7, xmm1
     88b:      	subps	xmm3, xmm7
     88e:      	addps	xmm3, xmm9
     892:      	mulps	xmm0, xmm1
     895:      	subps	xmm0, xmm6
     898:      	addps	xmm0, xmm8
     89c:      	movss	dword ptr [rdx + rsi], xmm5
     8a1:      	movss	dword ptr [rdx + rsi + 0x4], xmm3
     8a7:      	movaps	xmm1, xmm3
     8aa:      	shufps	xmm1, xmm5, 0x11        # xmm1 = xmm1[1,0],xmm5[1,0]
     8ae:      	shufps	xmm1, xmm5, 0xe2        # xmm1 = xmm1[2,0],xmm5[2,3]
     8b2:      	movlps	qword ptr [rdx + r11], xmm1
     8b7:      	movaps	xmm1, xmm5
     8ba:      	unpckhps	xmm1, xmm3              # xmm1 = xmm1[2],xmm3[2],xmm1[3],xmm3[3]
     8bd:      	movlps	qword ptr [rdx + r10], xmm1
     8c2:      	shufps	xmm3, xmm5, 0xff        # xmm3 = xmm3[3,3],xmm5[3,3]
     8c6:      	shufps	xmm3, xmm5, 0xe2        # xmm3 = xmm3[2,0],xmm5[2,3]
     8ca:      	movlps	qword ptr [rdx + rdi], xmm3
     8ce:      	movss	dword ptr [rdx + rsi + 0x8], xmm0
     8d4:      	movss	xmm1, dword ptr [rcx + r12 + 0x10]
     8db:      	movss	xmm2, dword ptr [rcx + r12 + 0x14]
     8e2:      	movss	xmm4, dword ptr [rcx + r12 + 0x18]
     8e9:      	movss	xmm6, dword ptr [rcx + r12 + 0x90]
     8f3:      	movss	xmm8, dword ptr [rcx + r15 + 0x10]
     8fa:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     8fe:      	movss	xmm5, dword ptr [rcx + r15 + 0x14]
     905:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     908:      	movss	xmm3, dword ptr [rcx + r15 + 0x18]
     90f:      	movss	xmm1, dword ptr [rcx + r15 + 0x90]
     919:      	movss	xmm7, dword ptr [rcx + rbx + 0x10]
     91f:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     922:      	movss	xmm4, dword ptr [rcx + rbx + 0x14]
     928:      	movss	xmm9, dword ptr [rcx + rbx + 0x18]
     92f:      	movss	xmm10, dword ptr [rcx + rbx + 0x90]
     939:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
     93c:      	movss	xmm2, dword ptr [rcx + r14 + 0x10]
     943:      	unpcklps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0],xmm2[1],xmm7[1]
     946:      	movss	xmm6, dword ptr [rcx + r14 + 0x14]
     94d:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
     950:      	movss	xmm7, dword ptr [rcx + r14 + 0x18]
     957:      	unpcklps	xmm7, xmm9              # xmm7 = xmm7[0],xmm9[0],xmm7[1],xmm9[1]
     95b:      	movss	xmm4, dword ptr [rcx + r14 + 0x90]
     965:      	movlhps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0]
     969:      	unpcklps	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0],xmm4[1],xmm10[1]
     96d:      	movss	xmm8, dword ptr [rcx + r12 + 0x94]
     977:      	movss	xmm9, dword ptr [rcx + r15 + 0x94]
     981:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     984:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
     988:      	movss	xmm8, dword ptr [rcx + rbx + 0x94]
     992:      	movss	xmm5, dword ptr [rcx + r14 + 0x94]
     99c:      	movlhps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
     99f:      	unpcklps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0],xmm5[1],xmm8[1]
     9a3:      	movss	xmm3, dword ptr [rcx + r12 + 0x98]
     9ad:      	movss	xmm8, dword ptr [rcx + r15 + 0x98]
     9b7:      	movlhps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0]
     9ba:      	unpcklps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0],xmm8[1],xmm3[1]
     9be:      	movss	xmm3, dword ptr [rcx + rbx + 0x98]
     9c7:      	movss	xmm1, dword ptr [rcx + r14 + 0x98]
     9d1:      	movlhps	xmm5, xmm9              # xmm5 = xmm5[0],xmm9[0]
     9d5:      	unpcklps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0],xmm1[1],xmm3[1]
     9d8:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
     9dc:      	movaps	xmm3, xmm2
     9df:      	mulps	xmm3, xmm1
     9e2:      	movaps	xmm12, xmm7
     9e6:      	mulps	xmm12, xmm4
     9ea:      	movaps	xmm8, xmm6
     9ee:      	mulps	xmm8, xmm4
     9f2:      	movaps	xmm10, xmm2
     9f6:      	mulps	xmm10, xmm5
     9fa:      	movss	xmm9, dword ptr [rcx + r12 + 0x9c]
     a04:      	movss	xmm11, dword ptr [rcx + r15 + 0x9c]
     a0e:      	unpcklps	xmm11, xmm9             # xmm11 = xmm11[0],xmm9[0],xmm11[1],xmm9[1]
     a12:      	movss	xmm13, dword ptr [rcx + rbx + 0x9c]
     a1c:      	movss	xmm9, dword ptr [rcx + r14 + 0x9c]
     a26:      	subps	xmm8, xmm10
     a2a:      	unpcklps	xmm9, xmm13             # xmm9 = xmm9[0],xmm13[0],xmm9[1],xmm13[1]
     a2e:      	movlhps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0]
     a32:      	movaps	xmm11, xmm9
     a36:      	addps	xmm8, xmm8
     a3a:      	movaps	xmm10, xmm9
     a3e:      	mulps	xmm9, xmm8
     a42:      	addps	xmm9, xmm7
     a46:      	subps	xmm3, xmm12
     a4a:      	addps	xmm3, xmm3
     a4d:      	mulps	xmm10, xmm3
     a51:      	mulps	xmm7, xmm5
     a54:      	addps	xmm10, xmm6
     a58:      	mulps	xmm6, xmm1
     a5b:      	subps	xmm7, xmm6
     a5e:      	addps	xmm7, xmm7
     a61:      	mulps	xmm11, xmm7
     a65:      	movaps	xmm6, xmm1
     a68:      	mulps	xmm1, xmm7
     a6b:      	mulps	xmm7, xmm5
     a6e:      	mulps	xmm5, xmm8
     a72:      	addps	xmm11, xmm2
     a76:      	mulps	xmm6, xmm3
     a79:      	subps	xmm5, xmm6
     a7c:      	mulps	xmm8, xmm4
     a80:      	addps	xmm5, xmm11
     a84:      	subps	xmm1, xmm8
     a88:      	mulps	xmm3, xmm4
     a8b:      	subps	xmm3, xmm7
     a8e:      	addps	xmm1, xmm10
     a92:      	addps	xmm3, xmm9
     a96:      	movss	dword ptr [rdx + rsi + 0xc], xmm5
     a9c:      	movaps	xmm2, xmm5
     a9f:      	shufps	xmm2, xmm0, 0x11        # xmm2 = xmm2[1,0],xmm0[1,0]
     aa3:      	shufps	xmm2, xmm0, 0xe2        # xmm2 = xmm2[2,0],xmm0[2,3]
     aa7:      	movaps	xmm4, xmm0
     aaa:      	unpckhps	xmm4, xmm5              # xmm4 = xmm4[2],xmm5[2],xmm4[3],xmm5[3]
     aad:      	movlps	qword ptr [rdx + r11 + 0x8], xmm2
     ab3:      	movlps	qword ptr [rdx + r10 + 0x8], xmm4
     ab9:      	shufps	xmm5, xmm0, 0xff        # xmm5 = xmm5[3,3],xmm0[3,3]
     abd:      	shufps	xmm5, xmm0, 0xe2        # xmm5 = xmm5[2,0],xmm0[2,3]
     ac1:      	movlps	qword ptr [rdx + rdi + 0x8], xmm5
     ac6:      	movss	dword ptr [rdx + rsi + 0x10], xmm1
     acc:      	movaps	xmm0, xmm3
     acf:      	shufps	xmm0, xmm1, 0x11        # xmm0 = xmm0[1,0],xmm1[1,0]
     ad3:      	movss	dword ptr [rdx + rsi + 0x14], xmm3
     ad9:      	shufps	xmm0, xmm1, 0xe2        # xmm0 = xmm0[2,0],xmm1[2,3]
     add:      	movaps	xmm2, xmm1
     ae0:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     ae3:      	movlps	qword ptr [rdx + r11 + 0x10], xmm0
     ae9:      	movlps	qword ptr [rdx + r10 + 0x10], xmm2
     aef:      	shufps	xmm3, xmm1, 0xff        # xmm3 = xmm3[3,3],xmm1[3,3]
     af3:      	shufps	xmm3, xmm1, 0xe2        # xmm3 = xmm3[2,0],xmm1[2,3]
     af7:      	movlps	qword ptr [rdx + rdi + 0x10], xmm3
     afc:      	movss	xmm0, dword ptr [rcx + r12 + 0x20]
     b03:      	movss	xmm1, dword ptr [rcx + r12 + 0x24]
     b0a:      	movss	xmm2, dword ptr [rcx + r12 + 0x28]
     b11:      	movss	xmm5, dword ptr [rcx + r12 + 0xa0]
     b1b:      	movss	xmm7, dword ptr [rcx + r15 + 0x20]
     b22:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     b25:      	movss	xmm4, dword ptr [rcx + r15 + 0x24]
     b2c:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
     b2f:      	movss	xmm3, dword ptr [rcx + r15 + 0x28]
     b36:      	movss	xmm0, dword ptr [rcx + r15 + 0xa0]
     b40:      	movss	xmm6, dword ptr [rcx + rbx + 0x20]
     b46:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     b49:      	movss	xmm2, dword ptr [rcx + rbx + 0x24]
     b4f:      	movss	xmm8, dword ptr [rcx + rbx + 0x28]
     b56:      	movss	xmm9, dword ptr [rcx + rbx + 0xa0]
     b60:      	unpcklps	xmm0, xmm5              # xmm0 = xmm0[0],xmm5[0],xmm0[1],xmm5[1]
     b63:      	movss	xmm1, dword ptr [rcx + r14 + 0x20]
     b6a:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
     b6d:      	movss	xmm5, dword ptr [rcx + r14 + 0x24]
     b74:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     b77:      	movss	xmm6, dword ptr [rcx + r14 + 0x28]
     b7e:      	unpcklps	xmm6, xmm8              # xmm6 = xmm6[0],xmm8[0],xmm6[1],xmm8[1]
     b82:      	movss	xmm2, dword ptr [rcx + r14 + 0xa0]
     b8c:      	movlhps	xmm1, xmm7              # xmm1 = xmm1[0],xmm7[0]
     b8f:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
     b93:      	movss	xmm7, dword ptr [rcx + r12 + 0xa4]
     b9d:      	movss	xmm8, dword ptr [rcx + r15 + 0xa4]
     ba7:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
     baa:      	unpcklps	xmm8, xmm7              # xmm8 = xmm8[0],xmm7[0],xmm8[1],xmm7[1]
     bae:      	movss	xmm7, dword ptr [rcx + rbx + 0xa4]
     bb7:      	movss	xmm4, dword ptr [rcx + r14 + 0xa4]
     bc1:      	movlhps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0]
     bc4:      	unpcklps	xmm4, xmm7              # xmm4 = xmm4[0],xmm7[0],xmm4[1],xmm7[1]
     bc7:      	movss	xmm3, dword ptr [rcx + r12 + 0xa8]
     bd1:      	movss	xmm7, dword ptr [rcx + r15 + 0xa8]
     bdb:      	movlhps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0]
     bde:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
     be1:      	movss	xmm0, dword ptr [rcx + rbx + 0xa8]
     bea:      	movss	xmm3, dword ptr [rcx + r14 + 0xa8]
     bf4:      	movlhps	xmm4, xmm8              # xmm4 = xmm4[0],xmm8[0]
     bf8:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
     bfb:      	movlhps	xmm3, xmm7              # xmm3 = xmm3[0],xmm7[0]
     bfe:      	movaps	xmm0, xmm1
     c01:      	mulps	xmm0, xmm3
     c04:      	movaps	xmm11, xmm6
     c08:      	mulps	xmm11, xmm2
     c0c:      	movaps	xmm7, xmm5
     c0f:      	mulps	xmm7, xmm2
     c12:      	movaps	xmm9, xmm1
     c16:      	mulps	xmm9, xmm4
     c1a:      	movss	xmm8, dword ptr [rcx + r12 + 0xac]
     c24:      	movss	xmm10, dword ptr [rcx + r15 + 0xac]
     c2e:      	unpcklps	xmm10, xmm8             # xmm10 = xmm10[0],xmm8[0],xmm10[1],xmm8[1]
     c32:      	movss	xmm12, dword ptr [rcx + rbx + 0xac]
     c3c:      	movss	xmm8, dword ptr [rcx + r14 + 0xac]
     c46:      	subps	xmm7, xmm9
     c4a:      	unpcklps	xmm8, xmm12             # xmm8 = xmm8[0],xmm12[0],xmm8[1],xmm12[1]
     c4e:      	movlhps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0]
     c52:      	movaps	xmm10, xmm8
     c56:      	addps	xmm7, xmm7
     c59:      	movaps	xmm9, xmm8
     c5d:      	mulps	xmm8, xmm7
     c61:      	addps	xmm8, xmm6
     c65:      	subps	xmm0, xmm11
     c69:      	addps	xmm0, xmm0
     c6c:      	mulps	xmm9, xmm0
     c70:      	mulps	xmm6, xmm4
     c73:      	addps	xmm9, xmm5
     c77:      	mulps	xmm5, xmm3
     c7a:      	subps	xmm6, xmm5
     c7d:      	addps	xmm6, xmm6
     c80:      	mulps	xmm10, xmm6
     c84:      	movaps	xmm5, xmm3
     c87:      	mulps	xmm3, xmm6
     c8a:      	mulps	xmm6, xmm4
     c8d:      	mulps	xmm4, xmm7
     c90:      	addps	xmm10, xmm1
     c94:      	mulps	xmm5, xmm0
     c97:      	subps	xmm4, xmm5
     c9a:      	mulps	xmm7, xmm2
     c9d:      	addps	xmm4, xmm10
     ca1:      	subps	xmm3, xmm7
     ca4:      	mulps	xmm0, xmm2
     ca7:      	subps	xmm0, xmm6
     caa:      	addps	xmm3, xmm9
     cae:      	addps	xmm0, xmm8
     cb2:      	movss	dword ptr [rdx + rsi + 0x18], xmm4
     cb8:      	movss	dword ptr [rdx + rsi + 0x1c], xmm3
     cbe:      	movaps	xmm1, xmm3
     cc1:      	shufps	xmm1, xmm4, 0x11        # xmm1 = xmm1[1,0],xmm4[1,0]
     cc5:      	shufps	xmm1, xmm4, 0xe2        # xmm1 = xmm1[2,0],xmm4[2,3]
     cc9:      	movaps	xmm2, xmm4
     ccc:      	movlps	qword ptr [rdx + r11 + 0x18], xmm1
     cd2:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     cd5:      	shufps	xmm3, xmm4, 0xff        # xmm3 = xmm3[3,3],xmm4[3,3]
     cd9:      	shufps	xmm3, xmm4, 0xe2        # xmm3 = xmm3[2,0],xmm4[2,3]
     cdd:      	movlps	qword ptr [rdx + r10 + 0x18], xmm2
     ce3:      	movlps	qword ptr [rdx + rdi + 0x18], xmm3
     ce8:      	movss	dword ptr [rdx + rsi + 0x20], xmm0
     cee:      	movss	xmm1, dword ptr [rcx + r12 + 0x30]
     cf5:      	movss	xmm2, dword ptr [rcx + r12 + 0x34]
     cfc:      	movss	xmm4, dword ptr [rcx + r12 + 0x38]
     d03:      	movss	xmm6, dword ptr [rcx + r12 + 0xb0]
     d0d:      	movss	xmm8, dword ptr [rcx + r15 + 0x30]
     d14:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
     d18:      	movss	xmm5, dword ptr [rcx + r15 + 0x34]
     d1f:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
     d22:      	movss	xmm3, dword ptr [rcx + r15 + 0x38]
     d29:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     d2c:      	movss	xmm1, dword ptr [rcx + r15 + 0xb0]
     d36:      	movss	xmm4, dword ptr [rcx + rbx + 0x30]
     d3c:      	movss	xmm7, dword ptr [rcx + rbx + 0x34]
     d42:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
     d45:      	movss	xmm9, dword ptr [rcx + rbx + 0x38]
     d4c:      	movss	xmm10, dword ptr [rcx + rbx + 0xb0]
     d56:      	movss	xmm2, dword ptr [rcx + r14 + 0x30]
     d5d:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     d60:      	movss	xmm6, dword ptr [rcx + r14 + 0x34]
     d67:      	unpcklps	xmm6, xmm7              # xmm6 = xmm6[0],xmm7[0],xmm6[1],xmm7[1]
     d6a:      	movss	xmm7, dword ptr [rcx + r14 + 0x38]
     d71:      	movlhps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0]
     d75:      	unpcklps	xmm7, xmm9              # xmm7 = xmm7[0],xmm9[0],xmm7[1],xmm9[1]
     d79:      	movss	xmm4, dword ptr [rcx + r14 + 0xb0]
     d83:      	unpcklps	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0],xmm4[1],xmm10[1]
     d87:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
     d8a:      	movss	xmm5, dword ptr [rcx + r12 + 0xb4]
     d94:      	movss	xmm8, dword ptr [rcx + r15 + 0xb4]
     d9e:      	unpcklps	xmm8, xmm5              # xmm8 = xmm8[0],xmm5[0],xmm8[1],xmm5[1]
     da2:      	movlhps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
     da5:      	movss	xmm3, dword ptr [rcx + rbx + 0xb4]
     dae:      	movss	xmm5, dword ptr [rcx + r14 + 0xb4]
     db8:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
     dbb:      	movlhps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0]
     dbe:      	movss	xmm1, dword ptr [rcx + r12 + 0xb8]
     dc8:      	movss	xmm3, dword ptr [rcx + r15 + 0xb8]
     dd2:      	unpcklps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0],xmm3[1],xmm1[1]
     dd5:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
     dd9:      	movss	xmm8, dword ptr [rcx + rbx + 0xb8]
     de3:      	movss	xmm1, dword ptr [rcx + r14 + 0xb8]
     ded:      	unpcklps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0],xmm1[1],xmm8[1]
     df1:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
     df4:      	movaps	xmm3, xmm2
     df7:      	mulps	xmm3, xmm1
     dfa:      	movaps	xmm9, xmm7
     dfe:      	mulps	xmm9, xmm4
     e02:      	movaps	xmm8, xmm6
     e06:      	mulps	xmm8, xmm4
     e0a:      	movaps	xmm10, xmm2
     e0e:      	subps	xmm3, xmm9
     e12:      	mulps	xmm10, xmm5
     e16:      	subps	xmm8, xmm10
     e1a:      	movss	xmm9, dword ptr [rcx + r12 + 0xbc]
     e24:      	addps	xmm3, xmm3
     e27:      	movss	xmm10, dword ptr [rcx + r15 + 0xbc]
     e31:      	unpcklps	xmm10, xmm9             # xmm10 = xmm10[0],xmm9[0],xmm10[1],xmm9[1]
     e35:      	movss	xmm11, dword ptr [rcx + rbx + 0xbc]
     e3f:      	addps	xmm8, xmm8
     e43:      	movss	xmm9, dword ptr [rcx + r14 + 0xbc]
     e4d:      	unpcklps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0],xmm9[1],xmm11[1]
     e51:      	movlhps	xmm9, xmm10             # xmm9 = xmm9[0],xmm10[0]
     e55:      	movaps	xmm11, xmm9
     e59:      	movaps	xmm10, xmm9
     e5d:      	mulps	xmm9, xmm8
     e61:      	addps	xmm9, xmm7
     e65:      	mulps	xmm10, xmm3
     e69:      	addps	xmm10, xmm6
     e6d:      	mulps	xmm7, xmm5
     e70:      	mulps	xmm6, xmm1
     e73:      	subps	xmm7, xmm6
     e76:      	addps	xmm7, xmm7
     e79:      	mulps	xmm11, xmm7
     e7d:      	movaps	xmm6, xmm1
     e80:      	mulps	xmm1, xmm7
     e83:      	mulps	xmm7, xmm5
     e86:      	addps	xmm11, xmm2
     e8a:      	mulps	xmm5, xmm8
     e8e:      	mulps	xmm6, xmm3
     e91:      	subps	xmm5, xmm6
     e94:      	addps	xmm5, xmm11
     e98:      	mulps	xmm8, xmm4
     e9c:      	subps	xmm1, xmm8
     ea0:      	addps	xmm1, xmm10
     ea4:      	mulps	xmm3, xmm4
     ea7:      	subps	xmm3, xmm7
     eaa:      	addps	xmm3, xmm9
     eae:      	movss	dword ptr [rdx + rsi + 0x24], xmm5
     eb4:      	movaps	xmm2, xmm5
     eb7:      	shufps	xmm2, xmm0, 0x11        # xmm2 = xmm2[1,0],xmm0[1,0]
     ebb:      	shufps	xmm2, xmm0, 0xe2        # xmm2 = xmm2[2,0],xmm0[2,3]
     ebf:      	movlps	qword ptr [rdx + r11 + 0x20], xmm2
     ec5:      	movaps	xmm2, xmm0
     ec8:      	unpckhps	xmm2, xmm5              # xmm2 = xmm2[2],xmm5[2],xmm2[3],xmm5[3]
     ecb:      	shufps	xmm5, xmm0, 0xff        # xmm5 = xmm5[3,3],xmm0[3,3]
     ecf:      	movlps	qword ptr [rdx + r10 + 0x20], xmm2
     ed5:      	shufps	xmm5, xmm0, 0xe2        # xmm5 = xmm5[2,0],xmm0[2,3]
     ed9:      	movlps	qword ptr [rdx + rdi + 0x20], xmm5
     ede:      	movss	dword ptr [rdx + rsi + 0x28], xmm1
     ee4:      	movss	dword ptr [rdx + rsi + 0x2c], xmm3
     eea:      	movaps	xmm0, xmm3
     eed:      	shufps	xmm0, xmm1, 0x11        # xmm0 = xmm0[1,0],xmm1[1,0]
     ef1:      	shufps	xmm0, xmm1, 0xe2        # xmm0 = xmm0[2,0],xmm1[2,3]
     ef5:      	movlps	qword ptr [rdx + r11 + 0x28], xmm0
     efb:      	movaps	xmm0, xmm1
     efe:      	unpckhps	xmm0, xmm3              # xmm0 = xmm0[2],xmm3[2],xmm0[3],xmm3[3]
     f01:      	shufps	xmm3, xmm1, 0xff        # xmm3 = xmm3[3,3],xmm1[3,3]
     f05:      	movlps	qword ptr [rdx + r10 + 0x28], xmm0
     f0b:      	shufps	xmm3, xmm1, 0xe2        # xmm3 = xmm3[2,0],xmm1[2,3]
     f0f:      	movlps	qword ptr [rdx + rdi + 0x28], xmm3
     f14:      	movss	xmm0, dword ptr [rcx + r12 + 0x40]
     f1b:      	movss	xmm1, dword ptr [rcx + r12 + 0x44]
     f22:      	movss	xmm2, dword ptr [rcx + r12 + 0x48]
     f29:      	movss	xmm5, dword ptr [rcx + r12 + 0xc0]
     f33:      	movss	xmm7, dword ptr [rcx + r15 + 0x40]
     f3a:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     f3d:      	movss	xmm4, dword ptr [rcx + r15 + 0x44]
     f44:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
     f47:      	movss	xmm3, dword ptr [rcx + r15 + 0x48]
     f4e:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
     f51:      	movss	xmm0, dword ptr [rcx + r15 + 0xc0]
     f5b:      	movss	xmm2, dword ptr [rcx + rbx + 0x40]
     f61:      	movss	xmm6, dword ptr [rcx + rbx + 0x44]
     f67:      	unpcklps	xmm0, xmm5              # xmm0 = xmm0[0],xmm5[0],xmm0[1],xmm5[1]
     f6a:      	movss	xmm8, dword ptr [rcx + rbx + 0x48]
     f71:      	movss	xmm9, dword ptr [rcx + rbx + 0xc0]
     f7b:      	movss	xmm1, dword ptr [rcx + r14 + 0x40]
     f82:      	unpcklps	xmm1, xmm2              # xmm1 = xmm1[0],xmm2[0],xmm1[1],xmm2[1]
     f85:      	movss	xmm5, dword ptr [rcx + r14 + 0x44]
     f8c:      	unpcklps	xmm5, xmm6              # xmm5 = xmm5[0],xmm6[0],xmm5[1],xmm6[1]
     f8f:      	movss	xmm6, dword ptr [rcx + r14 + 0x48]
     f96:      	movlhps	xmm1, xmm7              # xmm1 = xmm1[0],xmm7[0]
     f99:      	unpcklps	xmm6, xmm8              # xmm6 = xmm6[0],xmm8[0],xmm6[1],xmm8[1]
     f9d:      	movss	xmm2, dword ptr [rcx + r14 + 0xc0]
     fa7:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
     fab:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
     fae:      	movss	xmm4, dword ptr [rcx + r12 + 0xc4]
     fb8:      	movss	xmm7, dword ptr [rcx + r15 + 0xc4]
     fc2:      	unpcklps	xmm7, xmm4              # xmm7 = xmm7[0],xmm4[0],xmm7[1],xmm4[1]
     fc5:      	movlhps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0]
     fc8:      	movss	xmm3, dword ptr [rcx + rbx + 0xc4]
     fd1:      	movss	xmm4, dword ptr [rcx + r14 + 0xc4]
     fdb:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     fde:      	movlhps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0]
     fe1:      	movss	xmm0, dword ptr [rcx + r12 + 0xc8]
     feb:      	movss	xmm8, dword ptr [rcx + r15 + 0xc8]
     ff5:      	unpcklps	xmm8, xmm0              # xmm8 = xmm8[0],xmm0[0],xmm8[1],xmm0[1]
     ff9:      	movlhps	xmm4, xmm7              # xmm4 = xmm4[0],xmm7[0]
     ffc:      	movss	xmm0, dword ptr [rcx + rbx + 0xc8]
    1005:      	movss	xmm3, dword ptr [rcx + r14 + 0xc8]
    100f:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
    1012:      	movlhps	xmm3, xmm8              # xmm3 = xmm3[0],xmm8[0]
    1016:      	movaps	xmm0, xmm1
    1019:      	mulps	xmm0, xmm3
    101c:      	movaps	xmm8, xmm6
    1020:      	mulps	xmm8, xmm2
    1024:      	movaps	xmm7, xmm5
    1027:      	mulps	xmm7, xmm2
    102a:      	movaps	xmm9, xmm1
    102e:      	subps	xmm0, xmm8
    1032:      	mulps	xmm9, xmm4
    1036:      	subps	xmm7, xmm9
    103a:      	movss	xmm8, dword ptr [rcx + r12 + 0xcc]
    1044:      	addps	xmm0, xmm0
    1047:      	movss	xmm9, dword ptr [rcx + r15 + 0xcc]
    1051:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
    1055:      	movss	xmm10, dword ptr [rcx + rbx + 0xcc]
    105f:      	addps	xmm7, xmm7
    1062:      	movss	xmm8, dword ptr [rcx + r14 + 0xcc]
    106c:      	unpcklps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0],xmm8[1],xmm10[1]
    1070:      	movlhps	xmm8, xmm9              # xmm8 = xmm8[0],xmm9[0]
    1074:      	movaps	xmm10, xmm8
    1078:      	movaps	xmm9, xmm8
    107c:      	mulps	xmm8, xmm7
    1080:      	addps	xmm8, xmm6
    1084:      	mulps	xmm9, xmm0
    1088:      	addps	xmm9, xmm5
    108c:      	mulps	xmm6, xmm4
    108f:      	mulps	xmm5, xmm3
    1092:      	subps	xmm6, xmm5
    1095:      	addps	xmm6, xmm6
    1098:      	mulps	xmm10, xmm6
    109c:      	movaps	xmm5, xmm3
    109f:      	mulps	xmm3, xmm6
    10a2:      	mulps	xmm6, xmm4
    10a5:      	addps	xmm10, xmm1
    10a9:      	mulps	xmm4, xmm7
    10ac:      	mulps	xmm5, xmm0
    10af:      	subps	xmm4, xmm5
    10b2:      	addps	xmm4, xmm10
    10b6:      	mulps	xmm7, xmm2
    10b9:      	subps	xmm3, xmm7
    10bc:      	addps	xmm3, xmm9
    10c0:      	mulps	xmm0, xmm2
    10c3:      	subps	xmm0, xmm6
    10c6:      	addps	xmm0, xmm8
    10ca:      	movss	dword ptr [rdx + rsi + 0x30], xmm4
    10d0:      	movss	dword ptr [rdx + rsi + 0x34], xmm3
    10d6:      	movaps	xmm1, xmm3
    10d9:      	shufps	xmm1, xmm4, 0x11        # xmm1 = xmm1[1,0],xmm4[1,0]
    10dd:      	shufps	xmm1, xmm4, 0xe2        # xmm1 = xmm1[2,0],xmm4[2,3]
    10e1:      	movlps	qword ptr [rdx + r11 + 0x30], xmm1
    10e7:      	movaps	xmm1, xmm4
    10ea:      	unpckhps	xmm1, xmm3              # xmm1 = xmm1[2],xmm3[2],xmm1[3],xmm3[3]
    10ed:      	movlps	qword ptr [rdx + r10 + 0x30], xmm1
    10f3:      	shufps	xmm3, xmm4, 0xff        # xmm3 = xmm3[3,3],xmm4[3,3]
    10f7:      	shufps	xmm3, xmm4, 0xe2        # xmm3 = xmm3[2,0],xmm4[2,3]
    10fb:      	movlps	qword ptr [rdx + rdi + 0x30], xmm3
    1100:      	movss	dword ptr [rdx + rsi + 0x38], xmm0
    1106:      	movss	xmm1, dword ptr [rcx + r12 + 0x50]
    110d:      	movss	xmm2, dword ptr [rcx + r12 + 0x54]
    1114:      	movss	xmm4, dword ptr [rcx + r12 + 0x58]
    111b:      	movss	xmm6, dword ptr [rcx + r12 + 0xd0]
    1125:      	movss	xmm8, dword ptr [rcx + r15 + 0x50]
    112c:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
    1130:      	movss	xmm5, dword ptr [rcx + r15 + 0x54]
    1137:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
    113a:      	movss	xmm3, dword ptr [rcx + r15 + 0x58]
    1141:      	movss	xmm1, dword ptr [rcx + r15 + 0xd0]
    114b:      	movss	xmm7, dword ptr [rcx + rbx + 0x50]
    1151:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
    1154:      	movss	xmm4, dword ptr [rcx + rbx + 0x54]
    115a:      	movss	xmm9, dword ptr [rcx + rbx + 0x58]
    1161:      	movss	xmm10, dword ptr [rcx + rbx + 0xd0]
    116b:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
    116e:      	movss	xmm2, dword ptr [rcx + r14 + 0x50]
    1175:      	unpcklps	xmm2, xmm7              # xmm2 = xmm2[0],xmm7[0],xmm2[1],xmm7[1]
    1178:      	movss	xmm6, dword ptr [rcx + r14 + 0x54]
    117f:      	unpcklps	xmm6, xmm4              # xmm6 = xmm6[0],xmm4[0],xmm6[1],xmm4[1]
    1182:      	movss	xmm7, dword ptr [rcx + r14 + 0x58]
    1189:      	unpcklps	xmm7, xmm9              # xmm7 = xmm7[0],xmm9[0],xmm7[1],xmm9[1]
    118d:      	movss	xmm4, dword ptr [rcx + r14 + 0xd0]
    1197:      	movlhps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0]
    119b:      	unpcklps	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0],xmm4[1],xmm10[1]
    119f:      	movss	xmm8, dword ptr [rcx + r12 + 0xd4]
    11a9:      	movss	xmm9, dword ptr [rcx + r15 + 0xd4]
    11b3:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
    11b6:      	unpcklps	xmm9, xmm8              # xmm9 = xmm9[0],xmm8[0],xmm9[1],xmm8[1]
    11ba:      	movss	xmm8, dword ptr [rcx + rbx + 0xd4]
    11c4:      	movss	xmm5, dword ptr [rcx + r14 + 0xd4]
    11ce:      	movlhps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
    11d1:      	unpcklps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0],xmm5[1],xmm8[1]
    11d5:      	movss	xmm3, dword ptr [rcx + r12 + 0xd8]
    11df:      	movss	xmm8, dword ptr [rcx + r15 + 0xd8]
    11e9:      	movlhps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0]
    11ec:      	unpcklps	xmm8, xmm3              # xmm8 = xmm8[0],xmm3[0],xmm8[1],xmm3[1]
    11f0:      	movss	xmm3, dword ptr [rcx + rbx + 0xd8]
    11f9:      	movss	xmm1, dword ptr [rcx + r14 + 0xd8]
    1203:      	movlhps	xmm5, xmm9              # xmm5 = xmm5[0],xmm9[0]
    1207:      	unpcklps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0],xmm1[1],xmm3[1]
    120a:      	movlhps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0]
    120e:      	movaps	xmm3, xmm2
    1211:      	mulps	xmm3, xmm1
    1214:      	movaps	xmm12, xmm7
    1218:      	mulps	xmm12, xmm4
    121c:      	movaps	xmm8, xmm6
    1220:      	mulps	xmm8, xmm4
    1224:      	movaps	xmm10, xmm2
    1228:      	mulps	xmm10, xmm5
    122c:      	movss	xmm9, dword ptr [rcx + r12 + 0xdc]
    1236:      	movss	xmm11, dword ptr [rcx + r15 + 0xdc]
    1240:      	unpcklps	xmm11, xmm9             # xmm11 = xmm11[0],xmm9[0],xmm11[1],xmm9[1]
    1244:      	movss	xmm13, dword ptr [rcx + rbx + 0xdc]
    124e:      	movss	xmm9, dword ptr [rcx + r14 + 0xdc]
    1258:      	subps	xmm8, xmm10
    125c:      	unpcklps	xmm9, xmm13             # xmm9 = xmm9[0],xmm13[0],xmm9[1],xmm13[1]
    1260:      	movlhps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0]
    1264:      	movaps	xmm11, xmm9
    1268:      	addps	xmm8, xmm8
    126c:      	movaps	xmm10, xmm9
    1270:      	mulps	xmm9, xmm8
    1274:      	addps	xmm9, xmm7
    1278:      	subps	xmm3, xmm12
    127c:      	addps	xmm3, xmm3
    127f:      	mulps	xmm10, xmm3
    1283:      	mulps	xmm7, xmm5
    1286:      	addps	xmm10, xmm6
    128a:      	mulps	xmm6, xmm1
    128d:      	subps	xmm7, xmm6
    1290:      	addps	xmm7, xmm7
    1293:      	mulps	xmm11, xmm7
    1297:      	movaps	xmm6, xmm1
    129a:      	mulps	xmm1, xmm7
    129d:      	mulps	xmm7, xmm5
    12a0:      	mulps	xmm5, xmm8
    12a4:      	addps	xmm11, xmm2
    12a8:      	mulps	xmm6, xmm3
    12ab:      	subps	xmm5, xmm6
    12ae:      	mulps	xmm8, xmm4
    12b2:      	addps	xmm5, xmm11
    12b6:      	subps	xmm1, xmm8
    12ba:      	mulps	xmm3, xmm4
    12bd:      	subps	xmm3, xmm7
    12c0:      	addps	xmm1, xmm10
    12c4:      	addps	xmm3, xmm9
    12c8:      	movss	dword ptr [rdx + rsi + 0x3c], xmm5
    12ce:      	movaps	xmm2, xmm5
    12d1:      	shufps	xmm2, xmm0, 0x11        # xmm2 = xmm2[1,0],xmm0[1,0]
    12d5:      	shufps	xmm2, xmm0, 0xe2        # xmm2 = xmm2[2,0],xmm0[2,3]
    12d9:      	movaps	xmm4, xmm0
    12dc:      	unpckhps	xmm4, xmm5              # xmm4 = xmm4[2],xmm5[2],xmm4[3],xmm5[3]
    12df:      	movlps	qword ptr [rdx + r11 + 0x38], xmm2
    12e5:      	movlps	qword ptr [rdx + r10 + 0x38], xmm4
    12eb:      	shufps	xmm5, xmm0, 0xff        # xmm5 = xmm5[3,3],xmm0[3,3]
    12ef:      	shufps	xmm5, xmm0, 0xe2        # xmm5 = xmm5[2,0],xmm0[2,3]
    12f3:      	movlps	qword ptr [rdx + rdi + 0x38], xmm5
    12f8:      	movss	dword ptr [rdx + rsi + 0x40], xmm1
    12fe:      	movaps	xmm0, xmm3
    1301:      	shufps	xmm0, xmm1, 0x11        # xmm0 = xmm0[1,0],xmm1[1,0]
    1305:      	movss	dword ptr [rdx + rsi + 0x44], xmm3
    130b:      	shufps	xmm0, xmm1, 0xe2        # xmm0 = xmm0[2,0],xmm1[2,3]
    130f:      	movaps	xmm2, xmm1
    1312:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
    1315:      	movlps	qword ptr [rdx + r11 + 0x40], xmm0
    131b:      	movlps	qword ptr [rdx + r10 + 0x40], xmm2
    1321:      	shufps	xmm3, xmm1, 0xff        # xmm3 = xmm3[3,3],xmm1[3,3]
    1325:      	shufps	xmm3, xmm1, 0xe2        # xmm3 = xmm3[2,0],xmm1[2,3]
    1329:      	movlps	qword ptr [rdx + rdi + 0x40], xmm3
    132e:      	movss	xmm0, dword ptr [rcx + r12 + 0x60]
    1335:      	movss	xmm1, dword ptr [rcx + r12 + 0x64]
    133c:      	movss	xmm2, dword ptr [rcx + r12 + 0x68]
    1343:      	movss	xmm5, dword ptr [rcx + r12 + 0xe0]
    134d:      	movss	xmm7, dword ptr [rcx + r15 + 0x60]
    1354:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
    1357:      	movss	xmm4, dword ptr [rcx + r15 + 0x64]
    135e:      	unpcklps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0],xmm4[1],xmm1[1]
    1361:      	movss	xmm3, dword ptr [rcx + r15 + 0x68]
    1368:      	movss	xmm0, dword ptr [rcx + r15 + 0xe0]
    1372:      	movss	xmm6, dword ptr [rcx + rbx + 0x60]
    1378:      	unpcklps	xmm3, xmm2              # xmm3 = xmm3[0],xmm2[0],xmm3[1],xmm2[1]
    137b:      	movss	xmm2, dword ptr [rcx + rbx + 0x64]
    1381:      	movss	xmm8, dword ptr [rcx + rbx + 0x68]
    1388:      	movss	xmm9, dword ptr [rcx + rbx + 0xe0]
    1392:      	unpcklps	xmm0, xmm5              # xmm0 = xmm0[0],xmm5[0],xmm0[1],xmm5[1]
    1395:      	movss	xmm1, dword ptr [rcx + r14 + 0x60]
    139c:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
    139f:      	movss	xmm5, dword ptr [rcx + r14 + 0x64]
    13a6:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
    13a9:      	movss	xmm6, dword ptr [rcx + r14 + 0x68]
    13b0:      	unpcklps	xmm6, xmm8              # xmm6 = xmm6[0],xmm8[0],xmm6[1],xmm8[1]
    13b4:      	movss	xmm2, dword ptr [rcx + r14 + 0xe0]
    13be:      	movlhps	xmm1, xmm7              # xmm1 = xmm1[0],xmm7[0]
    13c1:      	unpcklps	xmm2, xmm9              # xmm2 = xmm2[0],xmm9[0],xmm2[1],xmm9[1]
    13c5:      	movss	xmm7, dword ptr [rcx + r12 + 0xe4]
    13cf:      	movss	xmm8, dword ptr [rcx + r15 + 0xe4]
    13d9:      	movlhps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0]
    13dc:      	unpcklps	xmm8, xmm7              # xmm8 = xmm8[0],xmm7[0],xmm8[1],xmm7[1]
    13e0:      	movss	xmm7, dword ptr [rcx + rbx + 0xe4]
    13e9:      	movss	xmm4, dword ptr [rcx + r14 + 0xe4]
    13f3:      	movlhps	xmm6, xmm3              # xmm6 = xmm6[0],xmm3[0]
    13f6:      	unpcklps	xmm4, xmm7              # xmm4 = xmm4[0],xmm7[0],xmm4[1],xmm7[1]
    13f9:      	movss	xmm3, dword ptr [rcx + r12 + 0xe8]
    1403:      	movss	xmm7, dword ptr [rcx + r15 + 0xe8]
    140d:      	movlhps	xmm2, xmm0              # xmm2 = xmm2[0],xmm0[0]
    1410:      	unpcklps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0],xmm7[1],xmm3[1]
    1413:      	movss	xmm0, dword ptr [rcx + rbx + 0xe8]
    141c:      	movss	xmm3, dword ptr [rcx + r14 + 0xe8]
    1426:      	movlhps	xmm4, xmm8              # xmm4 = xmm4[0],xmm8[0]
    142a:      	unpcklps	xmm3, xmm0              # xmm3 = xmm3[0],xmm0[0],xmm3[1],xmm0[1]
    142d:      	movlhps	xmm3, xmm7              # xmm3 = xmm3[0],xmm7[0]
    1430:      	movaps	xmm0, xmm1
    1433:      	mulps	xmm0, xmm3
    1436:      	movaps	xmm11, xmm6
    143a:      	mulps	xmm11, xmm2
    143e:      	movaps	xmm7, xmm5
    1441:      	mulps	xmm7, xmm2
    1444:      	movaps	xmm9, xmm1
    1448:      	mulps	xmm9, xmm4
    144c:      	movss	xmm8, dword ptr [rcx + r12 + 0xec]
    1456:      	movss	xmm10, dword ptr [rcx + r15 + 0xec]
    1460:      	unpcklps	xmm10, xmm8             # xmm10 = xmm10[0],xmm8[0],xmm10[1],xmm8[1]
    1464:      	movss	xmm12, dword ptr [rcx + rbx + 0xec]
    146e:      	movss	xmm8, dword ptr [rcx + r14 + 0xec]
    1478:      	subps	xmm7, xmm9
    147c:      	unpcklps	xmm8, xmm12             # xmm8 = xmm8[0],xmm12[0],xmm8[1],xmm12[1]
    1480:      	movlhps	xmm8, xmm10             # xmm8 = xmm8[0],xmm10[0]
    1484:      	movaps	xmm10, xmm8
    1488:      	addps	xmm7, xmm7
    148b:      	movaps	xmm9, xmm8
    148f:      	mulps	xmm8, xmm7
    1493:      	addps	xmm8, xmm6
    1497:      	subps	xmm0, xmm11
    149b:      	addps	xmm0, xmm0
    149e:      	mulps	xmm9, xmm0
    14a2:      	mulps	xmm6, xmm4
    14a5:      	addps	xmm9, xmm5
    14a9:      	mulps	xmm5, xmm3
    14ac:      	subps	xmm6, xmm5
    14af:      	addps	xmm6, xmm6
    14b2:      	mulps	xmm10, xmm6
    14b6:      	movaps	xmm5, xmm3
    14b9:      	mulps	xmm3, xmm6
    14bc:      	mulps	xmm6, xmm4
    14bf:      	mulps	xmm4, xmm7
    14c2:      	addps	xmm10, xmm1
    14c6:      	mulps	xmm5, xmm0
    14c9:      	subps	xmm4, xmm5
    14cc:      	mulps	xmm7, xmm2
    14cf:      	addps	xmm4, xmm10
    14d3:      	subps	xmm3, xmm7
    14d6:      	mulps	xmm0, xmm2
    14d9:      	subps	xmm0, xmm6
    14dc:      	addps	xmm3, xmm9
    14e0:      	addps	xmm0, xmm8
    14e4:      	movss	dword ptr [rdx + rsi + 0x48], xmm4
    14ea:      	movss	dword ptr [rdx + rsi + 0x4c], xmm3
    14f0:      	movaps	xmm1, xmm3
    14f3:      	shufps	xmm1, xmm4, 0x11        # xmm1 = xmm1[1,0],xmm4[1,0]
    14f7:      	shufps	xmm1, xmm4, 0xe2        # xmm1 = xmm1[2,0],xmm4[2,3]
    14fb:      	movaps	xmm2, xmm4
    14fe:      	movlps	qword ptr [rdx + r11 + 0x48], xmm1
    1504:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
    1507:      	shufps	xmm3, xmm4, 0xff        # xmm3 = xmm3[3,3],xmm4[3,3]
    150b:      	shufps	xmm3, xmm4, 0xe2        # xmm3 = xmm3[2,0],xmm4[2,3]
    150f:      	movlps	qword ptr [rdx + r10 + 0x48], xmm2
    1515:      	movlps	qword ptr [rdx + rdi + 0x48], xmm3
    151a:      	movss	dword ptr [rdx + rsi + 0x50], xmm0
    1520:      	movss	xmm1, dword ptr [rcx + r12 + 0x70]
    1527:      	movss	xmm2, dword ptr [rcx + r12 + 0x74]
    152e:      	movss	xmm4, dword ptr [rcx + r12 + 0x78]
    1535:      	movss	xmm6, dword ptr [rcx + r12 + 0xf0]
    153f:      	movss	xmm8, dword ptr [rcx + r15 + 0x70]
    1546:      	unpcklps	xmm8, xmm1              # xmm8 = xmm8[0],xmm1[0],xmm8[1],xmm1[1]
    154a:      	movss	xmm5, dword ptr [rcx + r15 + 0x74]
    1551:      	unpcklps	xmm5, xmm2              # xmm5 = xmm5[0],xmm2[0],xmm5[1],xmm2[1]
    1554:      	movss	xmm3, dword ptr [rcx + r15 + 0x78]
    155b:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
    155e:      	movss	xmm1, dword ptr [rcx + r15 + 0xf0]
    1568:      	movss	xmm4, dword ptr [rcx + rbx + 0x70]
    156e:      	movss	xmm7, dword ptr [rcx + rbx + 0x74]
    1574:      	unpcklps	xmm1, xmm6              # xmm1 = xmm1[0],xmm6[0],xmm1[1],xmm6[1]
    1577:      	movss	xmm9, dword ptr [rcx + rbx + 0x78]
    157e:      	movss	xmm10, dword ptr [rcx + rbx + 0xf0]
    1588:      	movss	xmm2, dword ptr [rcx + r14 + 0x70]
    158f:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
    1592:      	movss	xmm6, dword ptr [rcx + r14 + 0x74]
    1599:      	unpcklps	xmm6, xmm7              # xmm6 = xmm6[0],xmm7[0],xmm6[1],xmm7[1]
    159c:      	movss	xmm7, dword ptr [rcx + r14 + 0x78]
    15a3:      	movlhps	xmm2, xmm8              # xmm2 = xmm2[0],xmm8[0]
    15a7:      	unpcklps	xmm7, xmm9              # xmm7 = xmm7[0],xmm9[0],xmm7[1],xmm9[1]
    15ab:      	movss	xmm4, dword ptr [rcx + r14 + 0xf0]
    15b5:      	unpcklps	xmm4, xmm10             # xmm4 = xmm4[0],xmm10[0],xmm4[1],xmm10[1]
    15b9:      	movlhps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0]
    15bc:      	movss	xmm5, dword ptr [rcx + r12 + 0xf4]
    15c6:      	movss	xmm8, dword ptr [rcx + r15 + 0xf4]
    15d0:      	unpcklps	xmm8, xmm5              # xmm8 = xmm8[0],xmm5[0],xmm8[1],xmm5[1]
    15d4:      	movlhps	xmm7, xmm3              # xmm7 = xmm7[0],xmm3[0]
    15d7:      	movss	xmm3, dword ptr [rcx + rbx + 0xf4]
    15e0:      	movss	xmm5, dword ptr [rcx + r14 + 0xf4]
    15ea:      	unpcklps	xmm5, xmm3              # xmm5 = xmm5[0],xmm3[0],xmm5[1],xmm3[1]
    15ed:      	movlhps	xmm4, xmm1              # xmm4 = xmm4[0],xmm1[0]
    15f0:      	movss	xmm1, dword ptr [rcx + r12 + 0xf8]
    15fa:      	movss	xmm3, dword ptr [rcx + r15 + 0xf8]
    1604:      	unpcklps	xmm3, xmm1              # xmm3 = xmm3[0],xmm1[0],xmm3[1],xmm1[1]
    1607:      	movlhps	xmm5, xmm8              # xmm5 = xmm5[0],xmm8[0]
    160b:      	movss	xmm8, dword ptr [rcx + rbx + 0xf8]
    1615:      	movss	xmm1, dword ptr [rcx + r14 + 0xf8]
    161f:      	unpcklps	xmm1, xmm8              # xmm1 = xmm1[0],xmm8[0],xmm1[1],xmm8[1]
    1623:      	movlhps	xmm1, xmm3              # xmm1 = xmm1[0],xmm3[0]
    1626:      	movaps	xmm3, xmm2
    1629:      	mulps	xmm3, xmm1
    162c:      	movaps	xmm9, xmm7
    1630:      	mulps	xmm9, xmm4
    1634:      	movaps	xmm8, xmm6
    1638:      	mulps	xmm8, xmm4
    163c:      	movaps	xmm10, xmm2
    1640:      	subps	xmm3, xmm9
    1644:      	mulps	xmm10, xmm5
    1648:      	subps	xmm8, xmm10
    164c:      	movss	xmm9, dword ptr [rcx + r12 + 0xfc]
    1656:      	addps	xmm3, xmm3
    1659:      	movss	xmm10, dword ptr [rcx + r15 + 0xfc]
    1663:      	unpcklps	xmm10, xmm9             # xmm10 = xmm10[0],xmm9[0],xmm10[1],xmm9[1]
    1667:      	movss	xmm11, dword ptr [rcx + rbx + 0xfc]
    1671:      	addps	xmm8, xmm8
    1675:      	movss	xmm9, dword ptr [rcx + r14 + 0xfc]
    167f:      	unpcklps	xmm9, xmm11             # xmm9 = xmm9[0],xmm11[0],xmm9[1],xmm11[1]
    1683:      	movlhps	xmm9, xmm10             # xmm9 = xmm9[0],xmm10[0]
    1687:      	movaps	xmm11, xmm9
    168b:      	movaps	xmm10, xmm9
    168f:      	mulps	xmm9, xmm8
    1693:      	addps	xmm9, xmm7
    1697:      	mulps	xmm10, xmm3
    169b:      	addps	xmm10, xmm6
    169f:      	mulps	xmm7, xmm5
    16a2:      	mulps	xmm6, xmm1
    16a5:      	subps	xmm7, xmm6
    16a8:      	addps	xmm7, xmm7
    16ab:      	mulps	xmm11, xmm7
    16af:      	movaps	xmm6, xmm1
    16b2:      	mulps	xmm1, xmm7
    16b5:      	mulps	xmm7, xmm5
    16b8:      	addps	xmm11, xmm2
    16bc:      	mulps	xmm5, xmm8
    16c0:      	mulps	xmm6, xmm3
    16c3:      	subps	xmm5, xmm6
    16c6:      	addps	xmm5, xmm11
    16ca:      	mulps	xmm8, xmm4
    16ce:      	subps	xmm1, xmm8
    16d2:      	addps	xmm1, xmm10
    16d6:      	mulps	xmm3, xmm4
    16d9:      	subps	xmm3, xmm7
    16dc:      	addps	xmm3, xmm9
    16e0:      	movss	dword ptr [rdx + rsi + 0x54], xmm5
    16e6:      	movaps	xmm2, xmm5
    16e9:      	shufps	xmm2, xmm0, 0x11        # xmm2 = xmm2[1,0],xmm0[1,0]
    16ed:      	shufps	xmm2, xmm0, 0xe2        # xmm2 = xmm2[2,0],xmm0[2,3]
    16f1:      	movlps	qword ptr [rdx + r11 + 0x50], xmm2
    16f7:      	movaps	xmm2, xmm0
    16fa:      	unpckhps	xmm2, xmm5              # xmm2 = xmm2[2],xmm5[2],xmm2[3],xmm5[3]
    16fd:      	shufps	xmm5, xmm0, 0xff        # xmm5 = xmm5[3,3],xmm0[3,3]
    1701:      	movlps	qword ptr [rdx + r10 + 0x50], xmm2
    1707:      	shufps	xmm5, xmm0, 0xe2        # xmm5 = xmm5[2,0],xmm0[2,3]
    170b:      	movlps	qword ptr [rdx + rdi + 0x50], xmm5
    1710:      	movss	dword ptr [rdx + rsi + 0x58], xmm1
    1716:      	movss	dword ptr [rdx + rsi + 0x5c], xmm3
    171c:      	movaps	xmm0, xmm3
    171f:      	shufps	xmm0, xmm1, 0x11        # xmm0 = xmm0[1,0],xmm1[1,0]
    1723:      	shufps	xmm0, xmm1, 0xe2        # xmm0 = xmm0[2,0],xmm1[2,3]
    1727:      	movlps	qword ptr [rdx + r11 + 0x58], xmm0
    172d:      	movaps	xmm0, xmm1
    1730:      	unpckhps	xmm0, xmm3              # xmm0 = xmm0[2],xmm3[2],xmm0[3],xmm3[3]
    1733:      	shufps	xmm3, xmm1, 0xff        # xmm3 = xmm3[3,3],xmm1[3,3]
    1737:      	movlps	qword ptr [rdx + r10 + 0x58], xmm0
    173d:      	shufps	xmm3, xmm1, 0xe2        # xmm3 = xmm3[2,0],xmm1[2,3]
    1741:      	movlps	qword ptr [rdx + rdi + 0x58], xmm3
    1746:      	add	r9, 0x4
    174a:      	cmp	r9, rax
    174d:      	jne	0x6a0 <mag_rotate_Quatf8_independent+0x6a0>
    1753:      	cmp	r8, rax
    1756:      	je	0x652 <mag_rotate_Quatf8_independent+0x652>
    175c:      	jmp	0x75 <mag_rotate_Quatf8_independent+0x75>

0000000000000000 <dex_slerp_static_near_Quatd_independent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0xc0
       a:      	movapd	xmmword ptr [rsp + 0xb0], xmm15
      14:      	movapd	xmmword ptr [rsp + 0xa0], xmm14
      1e:      	movapd	xmmword ptr [rsp + 0x90], xmm13
      28:      	movapd	xmmword ptr [rsp + 0x80], xmm12
      32:      	movapd	xmmword ptr [rsp + 0x70], xmm11
      39:      	movapd	xmmword ptr [rsp + 0x60], xmm10
      40:      	movapd	xmmword ptr [rsp + 0x50], xmm9
      47:      	movapd	xmmword ptr [rsp + 0x40], xmm8
      4e:      	movapd	xmmword ptr [rsp + 0x30], xmm7
      54:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      5a:      	test	r8, r8
      5d:      	je	0x274 <dex_slerp_static_near_Quatd_independent+0x274>
      63:      	mov	rsi, r8
      66:      	mov	rdi, rdx
      69:      	mov	rbx, rcx
      6c:      	add	rbx, 0x40
      70:      	add	rdi, 0x10
      74:      	movapd	xmm12, xmmword ptr [rip] # 0x7d <dex_slerp_static_near_Quatd_independent+0x7d>
		0000000000000079:  IMAGE_REL_AMD64_REL32	__xmm@80000000000000008000000000000000
      7d:      	movsd	xmm8, qword ptr [rip]   # 0x86 <dex_slerp_static_near_Quatd_independent+0x86>
		0000000000000082:  IMAGE_REL_AMD64_REL32	__real@bff0000000000000
      86:      	movsd	xmm14, qword ptr [rip]  # 0x8f <dex_slerp_static_near_Quatd_independent+0x8f>
		000000000000008b:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      8f:      	movsd	xmm5, qword ptr [rip]   # 0x97 <dex_slerp_static_near_Quatd_independent+0x97>
		0000000000000093:  IMAGE_REL_AMD64_REL32	__real@3feffbe76c8b4396
      97:      	movsd	xmm9, qword ptr [rip]   # 0xa0 <dex_slerp_static_near_Quatd_independent+0xa0>
		000000000000009c:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      a0:      	jmp	0x131 <dex_slerp_static_near_Quatd_independent+0x131>
      a5:      	nop	word ptr cs:[rax + rax]
      b0:      	subpd	xmm15, xmm1
      b5:      	subpd	xmm13, xmm0
      ba:      	unpcklpd	xmm6, xmm6              # xmm6 = xmm6[0,0]
      be:      	mulpd	xmm15, xmm6
      c3:      	addpd	xmm15, xmmword ptr [rbx]
      c8:      	mulpd	xmm6, xmm13
      cd:      	addpd	xmm6, xmmword ptr [rbx - 0x10]
      d2:      	movapd	xmm1, xmm15
      d7:      	mulpd	xmm1, xmm15
      dc:      	movapd	xmm0, xmm6
      e0:      	mulpd	xmm0, xmm6
      e4:      	addpd	xmm0, xmm1
      e8:      	movapd	xmm1, xmm0
      ec:      	unpckhpd	xmm1, xmm0              # xmm1 = xmm1[1],xmm0[1]
      f0:      	addsd	xmm1, xmm0
      f4:      	xorps	xmm0, xmm0
      f7:      	sqrtsd	xmm0, xmm1
      fb:      	addsd	xmm0, xmm9
     100:      	movapd	xmm1, xmm14
     105:      	divsd	xmm1, xmm0
     109:      	unpcklpd	xmm1, xmm1              # xmm1 = xmm1[0,0]
     10d:      	mulpd	xmm15, xmm1
     112:      	mulpd	xmm1, xmm6
     116:      	movapd	xmmword ptr [rdi - 0x10], xmm1
     11b:      	movapd	xmmword ptr [rdi], xmm15
     120:      	add	rbx, 0x50
     124:      	add	rdi, 0x20
     128:      	dec	rsi
     12b:      	je	0x274 <dex_slerp_static_near_Quatd_independent+0x274>
     131:      	movapd	xmm0, xmmword ptr [rbx - 0x10]
     136:      	movapd	xmm13, xmmword ptr [rbx - 0x30]
     13c:      	movapd	xmm3, xmm0
     140:      	mulpd	xmm3, xmm13
     145:      	movapd	xmm1, xmmword ptr [rbx]
     149:      	movapd	xmm15, xmmword ptr [rbx - 0x20]
     14f:      	movapd	xmm2, xmm1
     153:      	mulpd	xmm2, xmm15
     158:      	movapd	xmm4, xmm3
     15c:      	unpckhpd	xmm4, xmm3              # xmm4 = xmm4[1],xmm3[1]
     160:      	addsd	xmm4, xmm3
     164:      	addsd	xmm4, xmm2
     168:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
     16c:      	addsd	xmm2, xmm4
     170:      	movapd	xmm3, xmm2
     174:      	xorpd	xmm3, xmm12
     179:      	ucomisd	xmm3, xmm2
     17d:      	jbe	0x189 <dex_slerp_static_near_Quatd_independent+0x189>
     17f:      	xorpd	xmm15, xmm12
     184:      	xorpd	xmm13, xmm12
     189:      	movsd	xmm6, qword ptr [rbx - 0x40]
     18e:      	maxsd	xmm3, xmm2
     192:      	movapd	xmm2, xmm8
     197:      	maxsd	xmm2, xmm3
     19b:      	movapd	xmm7, xmm14
     1a0:      	cmpltsd	xmm7, xmm3
     1a5:      	movapd	xmm3, xmm7
     1a9:      	andnpd	xmm3, xmm2
     1ad:      	andpd	xmm7, xmm14
     1b2:      	orpd	xmm7, xmm3
     1b6:      	ucomisd	xmm7, xmm5
     1ba:      	ja	0xb0 <dex_slerp_static_near_Quatd_independent+0xb0>
     1c0:      	movapd	xmm0, xmm7
     1c4:      	movapd	xmm11, xmm5
     1c9:      	call	0x1ce <dex_slerp_static_near_Quatd_independent+0x1ce>
		00000000000001ca:  IMAGE_REL_AMD64_REL32	acos
     1ce:      	movapd	xmm10, xmm9
     1d3:      	movapd	xmm9, xmm0
     1d8:      	mulsd	xmm6, xmm0
     1dc:      	movapd	xmm0, xmm6
     1e0:      	call	0x1e5 <dex_slerp_static_near_Quatd_independent+0x1e5>
		00000000000001e1:  IMAGE_REL_AMD64_REL32	sin
     1e5:      	movapd	xmm8, xmm0
     1ea:      	movapd	xmm0, xmm9
     1ef:      	call	0x1f4 <dex_slerp_static_near_Quatd_independent+0x1f4>
		00000000000001f0:  IMAGE_REL_AMD64_REL32	sin
     1f4:      	movapd	xmm9, xmm0
     1f9:      	movapd	xmm0, xmm6
     1fd:      	call	0x202 <dex_slerp_static_near_Quatd_independent+0x202>
		00000000000001fe:  IMAGE_REL_AMD64_REL32	cos
     202:      	movapd	xmm5, xmm11
     207:      	mulsd	xmm7, xmm8
     20c:      	divsd	xmm7, xmm9
     211:      	subsd	xmm0, xmm7
     215:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
     219:      	movapd	xmm1, xmmword ptr [rbx]
     21d:      	mulpd	xmm1, xmm0
     221:      	mulpd	xmm0, xmmword ptr [rbx - 0x10]
     226:      	divsd	xmm8, xmm9
     22b:      	movapd	xmm9, xmm10
     230:      	unpcklpd	xmm8, xmm8              # xmm8 = xmm8[0,0]
     235:      	mulpd	xmm15, xmm8
     23a:      	addpd	xmm15, xmm1
     23f:      	mulpd	xmm13, xmm8
     244:      	movsd	xmm8, qword ptr [rip]   # 0x24d <dex_slerp_static_near_Quatd_independent+0x24d>
		0000000000000249:  IMAGE_REL_AMD64_REL32	__real@bff0000000000000
     24d:      	addpd	xmm13, xmm0
     252:      	movapd	xmm1, xmm15
     257:      	mulpd	xmm1, xmm15
     25c:      	movapd	xmm0, xmm13
     261:      	mulpd	xmm0, xmm13
     266:      	addpd	xmm0, xmm1
     26a:      	movapd	xmm6, xmm13
     26f:      	jmp	0xe8 <dex_slerp_static_near_Quatd_independent+0xe8>
     274:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     279:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     27e:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     284:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     28a:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     290:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     296:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     29f:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     2a8:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     2b1:      	movaps	xmm15, xmmword ptr [rsp + 0xb0]
     2ba:      	add	rsp, 0xc0
     2c1:      	pop	rbx
     2c2:      	pop	rdi
     2c3:      	pop	rsi
     2c4:      	ret

0000000000000000 <mag_slerp_static_near_Quatd_independent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0xc0
       a:      	movapd	xmmword ptr [rsp + 0xb0], xmm15
      14:      	movapd	xmmword ptr [rsp + 0xa0], xmm14
      1e:      	movapd	xmmword ptr [rsp + 0x90], xmm13
      28:      	movapd	xmmword ptr [rsp + 0x80], xmm12
      32:      	movapd	xmmword ptr [rsp + 0x70], xmm11
      39:      	movapd	xmmword ptr [rsp + 0x60], xmm10
      40:      	movapd	xmmword ptr [rsp + 0x50], xmm9
      47:      	movapd	xmmword ptr [rsp + 0x40], xmm8
      4e:      	movapd	xmmword ptr [rsp + 0x30], xmm7
      54:      	movapd	xmmword ptr [rsp + 0x20], xmm6
      5a:      	test	r8, r8
      5d:      	je	0x1ef <mag_slerp_static_near_Quatd_independent+0x1ef>
      63:      	mov	rsi, r8
      66:      	mov	rdi, rdx
      69:      	mov	rbx, rcx
      6c:      	add	rdi, 0x10
      70:      	xorpd	xmm9, xmm9
      75:      	movapd	xmm11, xmmword ptr [rip] # 0x7e <mag_slerp_static_near_Quatd_independent+0x7e>
		000000000000007a:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
      7e:      	movsd	xmm12, qword ptr [rip]  # 0x87 <mag_slerp_static_near_Quatd_independent+0x87>
		0000000000000083:  IMAGE_REL_AMD64_REL32	__real@3fefffffffffffa6
      87:      	movsd	xmm13, qword ptr [rip]  # 0x90 <mag_slerp_static_near_Quatd_independent+0x90>
		000000000000008c:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      90:      	jmp	0x132 <mag_slerp_static_near_Quatd_independent+0x132>
      95:      	nop	word ptr cs:[rax + rax]
      a0:      	call	0xa5 <mag_slerp_static_near_Quatd_independent+0xa5>
		00000000000000a1:  IMAGE_REL_AMD64_REL32	acos
      a5:      	movapd	xmm7, xmm0
      a9:      	movapd	xmm0, xmm13
      ae:      	subsd	xmm0, xmm10
      b3:      	mulsd	xmm0, xmm7
      b7:      	call	0xbc <mag_slerp_static_near_Quatd_independent+0xbc>
		00000000000000b8:  IMAGE_REL_AMD64_REL32	sin
      bc:      	movapd	xmm8, xmm0
      c1:      	mulsd	xmm10, xmm7
      c6:      	movapd	xmm0, xmm10
      cb:      	call	0xd0 <mag_slerp_static_near_Quatd_independent+0xd0>
		00000000000000cc:  IMAGE_REL_AMD64_REL32	sin
      d0:      	unpcklpd	xmm8, xmm8              # xmm8 = xmm8[0,0]
      d5:      	mulpd	xmm14, xmm8
      da:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
      de:      	movupd	xmm6, xmmword ptr [rbx + 0x8]
      e3:      	movupd	xmm10, xmmword ptr [rbx + 0x18]
      e9:      	mulpd	xmm6, xmm0
      ed:      	addpd	xmm6, xmm14
      f2:      	mulpd	xmm15, xmm8
      f7:      	mulpd	xmm10, xmm0
      fc:      	addpd	xmm10, xmm15
     101:      	movapd	xmm0, xmm7
     105:      	call	0x10a <mag_slerp_static_near_Quatd_independent+0x10a>
		0000000000000106:  IMAGE_REL_AMD64_REL32	sin
     10a:      	unpcklpd	xmm0, xmm0              # xmm0 = xmm0[0,0]
     10e:      	divpd	xmm6, xmm0
     112:      	divpd	xmm10, xmm0
     117:      	movupd	xmmword ptr [rdi - 0x10], xmm6
     11c:      	movupd	xmmword ptr [rdi], xmm10
     121:      	add	rbx, 0x48
     125:      	add	rdi, 0x20
     129:      	dec	rsi
     12c:      	je	0x1ef <mag_slerp_static_near_Quatd_independent+0x1ef>
     132:      	movupd	xmm2, xmmword ptr [rbx + 0x8]
     137:      	movupd	xmm14, xmmword ptr [rbx + 0x28]
     13d:      	mulpd	xmm2, xmm14
     142:      	movapd	xmm0, xmm2
     146:      	addsd	xmm0, xmm9
     14b:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
     14f:      	addsd	xmm2, xmm0
     153:      	movupd	xmm15, xmmword ptr [rbx + 0x38]
     159:      	movupd	xmm1, xmmword ptr [rbx + 0x18]
     15e:      	movapd	xmm0, xmm15
     163:      	mulpd	xmm0, xmm1
     167:      	addsd	xmm2, xmm0
     16b:      	unpckhpd	xmm0, xmm0              # xmm0 = xmm0[1,1]
     16f:      	addsd	xmm0, xmm2
     173:      	ucomisd	xmm9, xmm0
     178:      	jbe	0x18c <mag_slerp_static_near_Quatd_independent+0x18c>
     17a:      	movapd	xmm2, xmmword ptr [rip] # 0x182 <mag_slerp_static_near_Quatd_independent+0x182>
		000000000000017e:  IMAGE_REL_AMD64_REL32	__xmm@80000000000000008000000000000000
     182:      	xorpd	xmm14, xmm2
     187:      	xorpd	xmm15, xmm2
     18c:      	movupd	xmm10, xmmword ptr [rbx]
     191:      	andpd	xmm0, xmm11
     196:      	ucomisd	xmm0, xmm12
     19b:      	jb	0xa0 <mag_slerp_static_near_Quatd_independent+0xa0>
     1a1:      	movsd	xmm0, qword ptr [rbx + 0x10]
     1a6:      	movapd	xmm2, xmm10
     1ab:      	shufpd	xmm2, xmm10, 0x1        # xmm2 = xmm2[1],xmm10[0]
     1b1:      	movapd	xmm3, xmm13
     1b6:      	subsd	xmm3, xmm10
     1bb:      	unpcklpd	xmm3, xmm3              # xmm3 = xmm3[0,0]
     1bf:      	mulpd	xmm14, xmm3
     1c4:      	movapd	xmm6, xmm10
     1c9:      	unpcklpd	xmm6, xmm0              # xmm6 = xmm6[0],xmm0[0]
     1cd:      	mulpd	xmm6, xmm2
     1d1:      	addpd	xmm6, xmm14
     1d6:      	mulpd	xmm3, xmm15
     1db:      	unpcklpd	xmm10, xmm10            # xmm10 = xmm10[0,0]
     1e0:      	mulpd	xmm10, xmm1
     1e5:      	addpd	xmm10, xmm3
     1ea:      	jmp	0x117 <mag_slerp_static_near_Quatd_independent+0x117>
     1ef:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     1f4:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     1f9:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     1ff:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     205:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     20b:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     211:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     21a:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     223:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     22c:      	movaps	xmm15, xmmword ptr [rsp + 0xb0]
     235:      	add	rsp, 0xc0
     23c:      	pop	rbx
     23d:      	pop	rdi
     23e:      	pop	rsi
     23f:      	ret

0000000000000000 <dex_slerp_static_transition_Quatf_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0xc8
      10:      	movaps	xmmword ptr [rsp + 0xb0], xmm15
      19:      	movaps	xmmword ptr [rsp + 0xa0], xmm14
      22:      	movaps	xmmword ptr [rsp + 0x90], xmm13
      2b:      	movaps	xmmword ptr [rsp + 0x80], xmm12
      34:      	movaps	xmmword ptr [rsp + 0x70], xmm11
      3a:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      40:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      46:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      4c:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      51:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      56:      	test	r8, r8
      59:      	je	0x1d4 <dex_slerp_static_transition_Quatf_independent+0x1d4>
      5f:      	mov	rsi, r8
      62:      	mov	rdi, rdx
      65:      	mov	rbx, rcx
      68:      	add	rbx, 0x20
      6c:      	movaps	xmm10, xmmword ptr [rip] # 0x74 <dex_slerp_static_transition_Quatf_independent+0x74>
		0000000000000070:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      74:      	movss	xmm11, dword ptr [rip]  # 0x7d <dex_slerp_static_transition_Quatf_independent+0x7d>
		0000000000000079:  IMAGE_REL_AMD64_REL32	__real@bf800000
      7d:      	movss	xmm12, dword ptr [rip]  # 0x86 <dex_slerp_static_transition_Quatf_independent+0x86>
		0000000000000082:  IMAGE_REL_AMD64_REL32	__real@3f800000
      86:      	movss	xmm13, dword ptr [rip]  # 0x8f <dex_slerp_static_transition_Quatf_independent+0x8f>
		000000000000008b:  IMAGE_REL_AMD64_REL32	__real@3f7fdf3b
      8f:      	movss	xmm14, dword ptr [rip]  # 0x98 <dex_slerp_static_transition_Quatf_independent+0x98>
		0000000000000094:  IMAGE_REL_AMD64_REL32	__real@34000000
      98:      	mov	r14, qword ptr [rip]    # 0x9f <dex_slerp_static_transition_Quatf_independent+0x9f>
		000000000000009b:  IMAGE_REL_AMD64_REL32	__imp_acosf
      9f:      	mov	r15, qword ptr [rip]    # 0xa6 <dex_slerp_static_transition_Quatf_independent+0xa6>
		00000000000000a2:  IMAGE_REL_AMD64_REL32	__imp_sinf
      a6:      	mov	r12, qword ptr [rip]    # 0xad <dex_slerp_static_transition_Quatf_independent+0xad>
		00000000000000a9:  IMAGE_REL_AMD64_REL32	__imp_cosf
      ad:      	jmp	0x106 <dex_slerp_static_transition_Quatf_independent+0x106>
      af:      	nop
      b0:      	subps	xmm15, xmm0
      b4:      	shufps	xmm6, xmm6, 0x0         # xmm6 = xmm6[0,0,0,0]
      b8:      	mulps	xmm6, xmm15
      bc:      	addps	xmm6, xmmword ptr [rbx]
      bf:      	movaps	xmm0, xmm6
      c2:      	mulps	xmm0, xmm6
      c5:      	movaps	xmm1, xmm0
      c8:      	unpckhpd	xmm1, xmm0              # xmm1 = xmm1[1],xmm0[1]
      cc:      	addps	xmm1, xmm0
      cf:      	movaps	xmm0, xmm1
      d2:      	shufps	xmm0, xmm1, 0x55        # xmm0 = xmm0[1,1],xmm1[1,1]
      d6:      	addss	xmm0, xmm1
      da:      	sqrtss	xmm0, xmm0
      de:      	addss	xmm0, xmm14
      e3:      	movaps	xmm1, xmm12
      e7:      	divss	xmm1, xmm0
      eb:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      ef:      	mulps	xmm1, xmm6
      f2:      	movaps	xmmword ptr [rdi], xmm1
      f5:      	add	rbx, 0x30
      f9:      	add	rdi, 0x10
      fd:      	dec	rsi
     100:      	je	0x1d4 <dex_slerp_static_transition_Quatf_independent+0x1d4>
     106:      	movaps	xmm0, xmmword ptr [rbx]
     109:      	movaps	xmm15, xmmword ptr [rbx - 0x10]
     10e:      	movaps	xmm2, xmm0
     111:      	mulps	xmm2, xmm15
     115:      	movaps	xmm3, xmm2
     118:      	movaps	xmm1, xmm2
     11b:      	shufps	xmm1, xmm2, 0x55        # xmm1 = xmm1[1,1],xmm2[1,1]
     11f:      	addss	xmm1, xmm2
     123:      	shufps	xmm2, xmm2, 0xff        # xmm2 = xmm2[3,3,3,3]
     127:      	movhlps	xmm3, xmm3              # xmm3 = xmm3[1,1]
     12a:      	addss	xmm1, xmm3
     12e:      	addss	xmm1, xmm2
     132:      	movaps	xmm2, xmm1
     135:      	xorps	xmm2, xmm10
     139:      	ucomiss	xmm2, xmm1
     13c:      	jbe	0x142 <dex_slerp_static_transition_Quatf_independent+0x142>
     13e:      	xorps	xmm15, xmm10
     142:      	movss	xmm6, dword ptr [rbx - 0x20]
     147:      	maxss	xmm2, xmm1
     14b:      	movaps	xmm1, xmm11
     14f:      	maxss	xmm1, xmm2
     153:      	movaps	xmm7, xmm12
     157:      	cmpltss	xmm7, xmm2
     15c:      	movaps	xmm2, xmm7
     15f:      	andnps	xmm2, xmm1
     162:      	andps	xmm7, xmm12
     166:      	orps	xmm7, xmm2
     169:      	ucomiss	xmm7, xmm13
     16d:      	ja	0xb0 <dex_slerp_static_transition_Quatf_independent+0xb0>
     173:      	movaps	xmm0, xmm7
     176:      	call	r14
     179:      	movaps	xmm8, xmm0
     17d:      	mulss	xmm6, xmm0
     181:      	movaps	xmm0, xmm6
     184:      	call	r15
     187:      	movaps	xmm9, xmm0
     18b:      	movaps	xmm0, xmm8
     18f:      	call	r15
     192:      	movaps	xmm8, xmm0
     196:      	movaps	xmm0, xmm6
     199:      	call	r12
     19c:      	mulss	xmm7, xmm9
     1a1:      	divss	xmm7, xmm8
     1a6:      	subss	xmm0, xmm7
     1aa:      	divss	xmm9, xmm8
     1af:      	shufps	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
     1b3:      	mulps	xmm0, xmmword ptr [rbx]
     1b6:      	shufps	xmm9, xmm9, 0x0         # xmm9 = xmm9[0,0,0,0]
     1bb:      	mulps	xmm15, xmm9
     1bf:      	addps	xmm15, xmm0
     1c3:      	movaps	xmm0, xmm15
     1c7:      	mulps	xmm0, xmm15
     1cb:      	movaps	xmm6, xmm15
     1cf:      	jmp	0xc5 <dex_slerp_static_transition_Quatf_independent+0xc5>
     1d4:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     1d9:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     1de:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     1e4:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     1ea:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     1f0:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     1f6:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     1ff:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     208:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     211:      	movaps	xmm15, xmmword ptr [rsp + 0xb0]
     21a:      	add	rsp, 0xc8
     221:      	pop	rbx
     222:      	pop	rdi
     223:      	pop	rsi
     224:      	pop	r12
     226:      	pop	r14
     228:      	pop	r15
     22a:      	ret

0000000000000000 <mag_slerp_static_transition_Quatf_independent>:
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
      4e:      	je	0x169 <mag_slerp_static_transition_Quatf_independent+0x169>
      54:      	mov	rsi, r8
      57:      	mov	rdi, rdx
      5a:      	mov	rbx, rcx
      5d:      	xorps	xmm9, xmm9
      61:      	movaps	xmm10, xmmword ptr [rip] # 0x69 <mag_slerp_static_transition_Quatf_independent+0x69>
		0000000000000065:  IMAGE_REL_AMD64_REL32	__xmm@80000000800000008000000080000000
      69:      	movaps	xmm11, xmmword ptr [rip] # 0x71 <mag_slerp_static_transition_Quatf_independent+0x71>
		000000000000006d:  IMAGE_REL_AMD64_REL32	__xmm@7fffffff7fffffff7fffffff7fffffff
      71:      	movss	xmm12, dword ptr [rip]  # 0x7a <mag_slerp_static_transition_Quatf_independent+0x7a>
		0000000000000076:  IMAGE_REL_AMD64_REL32	__real@3f7fff58
      7a:      	mov	r14, qword ptr [rip]    # 0x81 <mag_slerp_static_transition_Quatf_independent+0x81>
		000000000000007d:  IMAGE_REL_AMD64_REL32	__imp_acosf
      81:      	movss	xmm13, dword ptr [rip]  # 0x8a <mag_slerp_static_transition_Quatf_independent+0x8a>
		0000000000000086:  IMAGE_REL_AMD64_REL32	__real@3f800000
      8a:      	mov	r15, qword ptr [rip]    # 0x91 <mag_slerp_static_transition_Quatf_independent+0x91>
		000000000000008d:  IMAGE_REL_AMD64_REL32	__imp_sinf
      91:      	jmp	0xfb <mag_slerp_static_transition_Quatf_independent+0xfb>
      93:      	nop	word ptr cs:[rax + rax]
      a0:      	call	r14
      a3:      	movaps	xmm7, xmm0
      a6:      	movaps	xmm0, xmm13
      aa:      	subss	xmm0, xmm6
      ae:      	mulss	xmm0, xmm7
      b2:      	call	r15
      b5:      	movaps	xmm8, xmm0
      b9:      	mulss	xmm6, xmm7
      bd:      	movaps	xmm0, xmm6
      c0:      	call	r15
      c3:      	movaps	xmm6, xmm0
      c6:      	shufps	xmm8, xmm8, 0x0         # xmm8 = xmm8[0,0,0,0]
      cb:      	mulps	xmm14, xmm8
      cf:      	movups	xmm0, xmmword ptr [rbx + 0x4]
      d3:      	shufps	xmm6, xmm6, 0x0         # xmm6 = xmm6[0,0,0,0]
      d7:      	mulps	xmm6, xmm0
      da:      	addps	xmm6, xmm14
      de:      	movaps	xmm0, xmm7
      e1:      	call	r15
      e4:      	shufps	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
      e8:      	divps	xmm6, xmm0
      eb:      	movups	xmmword ptr [rdi], xmm6
      ee:      	add	rbx, 0x24
      f2:      	add	rdi, 0x10
      f6:      	dec	rsi
      f9:      	je	0x169 <mag_slerp_static_transition_Quatf_independent+0x169>
      fb:      	movups	xmm14, xmmword ptr [rbx + 0x14]
     100:      	movups	xmm1, xmmword ptr [rbx + 0x4]
     104:      	movaps	xmm0, xmm1
     107:      	mulps	xmm0, xmm14
     10b:      	movaps	xmm2, xmm0
     10e:      	addss	xmm2, xmm9
     113:      	movaps	xmm3, xmm0
     116:      	shufps	xmm3, xmm0, 0x55        # xmm3 = xmm3[1,1],xmm0[1,1]
     11a:      	addss	xmm3, xmm2
     11e:      	movaps	xmm2, xmm0
     121:      	unpckhpd	xmm2, xmm0              # xmm2 = xmm2[1],xmm0[1]
     125:      	addss	xmm2, xmm3
     129:      	shufps	xmm0, xmm0, 0xff        # xmm0 = xmm0[3,3,3,3]
     12d:      	addss	xmm0, xmm2
     131:      	ucomiss	xmm9, xmm0
     135:      	jbe	0x13b <mag_slerp_static_transition_Quatf_independent+0x13b>
     137:      	xorps	xmm14, xmm10
     13b:      	movss	xmm6, dword ptr [rbx]
     13f:      	andps	xmm0, xmm11
     143:      	ucomiss	xmm0, xmm12
     147:      	jb	0xa0 <mag_slerp_static_transition_Quatf_independent+0xa0>
     14d:      	movaps	xmm0, xmm13
     151:      	subss	xmm0, xmm6
     155:      	shufps	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
     159:      	mulps	xmm0, xmm14
     15d:      	shufps	xmm6, xmm6, 0x0         # xmm6 = xmm6[0,0,0,0]
     161:      	mulps	xmm6, xmm1
     164:      	addps	xmm6, xmm0
     167:      	jmp	0xeb <mag_slerp_static_transition_Quatf_independent+0xeb>
     169:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     16e:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     173:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     179:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     17f:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     185:      	movaps	xmm11, xmmword ptr [rsp + 0x70]
     18b:      	movaps	xmm12, xmmword ptr [rsp + 0x80]
     194:      	movaps	xmm13, xmmword ptr [rsp + 0x90]
     19d:      	movaps	xmm14, xmmword ptr [rsp + 0xa0]
     1a6:      	add	rsp, 0xb0
     1ad:      	pop	rbx
     1ae:      	pop	rdi
     1af:      	pop	rsi
     1b0:      	pop	r14
     1b2:      	pop	r15
     1b4:      	ret

0000000000000000 <dex_identity_Quatd2_independent>:
       0:      	test	r8, r8
       3:      	je	0xec <dex_identity_Quatd2_independent+0xec>
       9:      	mov	eax, r8d
       c:      	and	eax, 0x3
       f:      	cmp	r8, 0x4
      13:      	jae	0x1c <dex_identity_Quatd2_independent+0x1c>
      15:      	xor	ecx, ecx
      17:      	jmp	0xb4 <dex_identity_Quatd2_independent+0xb4>
      1c:      	and	r8, -0x4
      20:      	lea	r9, [rdx + 0xf0]
      27:      	xor	ecx, ecx
      29:      	xorps	xmm0, xmm0
      2c:      	movaps	xmm1, xmmword ptr [rip] # 0x33 <dex_identity_Quatd2_independent+0x33>
		000000000000002f:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      33:      	nop	word ptr cs:[rax + rax]
      40:      	movaps	xmmword ptr [r9 - 0xd0], xmm0
      48:      	movaps	xmmword ptr [r9 - 0xe0], xmm0
      50:      	movaps	xmmword ptr [r9 - 0xf0], xmm0
      58:      	movaps	xmmword ptr [r9 - 0xc0], xmm1
      60:      	movaps	xmmword ptr [r9 - 0xb0], xmm0
      68:      	movaps	xmmword ptr [r9 - 0xa0], xmm0
      70:      	movaps	xmmword ptr [r9 - 0x90], xmm0
      78:      	movaps	xmmword ptr [r9 - 0x80], xmm1
      7d:      	movaps	xmmword ptr [r9 - 0x70], xmm0
      82:      	movaps	xmmword ptr [r9 - 0x60], xmm0
      87:      	movaps	xmmword ptr [r9 - 0x50], xmm0
      8c:      	movaps	xmmword ptr [r9 - 0x40], xmm1
      91:      	movaps	xmmword ptr [r9 - 0x30], xmm0
      96:      	movaps	xmmword ptr [r9 - 0x20], xmm0
      9b:      	movaps	xmmword ptr [r9 - 0x10], xmm0
      a0:      	movaps	xmmword ptr [r9], xmm1
      a4:      	add	rcx, 0x4
      a8:      	add	r9, 0x100
      af:      	cmp	r8, rcx
      b2:      	jne	0x40 <dex_identity_Quatd2_independent+0x40>
      b4:      	test	rax, rax
      b7:      	je	0xec <dex_identity_Quatd2_independent+0xec>
      b9:      	shl	rcx, 0x6
      bd:      	add	rdx, rcx
      c0:      	shl	eax, 0x6
      c3:      	xor	ecx, ecx
      c5:      	xorps	xmm0, xmm0
      c8:      	movaps	xmm1, xmmword ptr [rip] # 0xcf <dex_identity_Quatd2_independent+0xcf>
		00000000000000cb:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
      cf:      	nop
      d0:      	movaps	xmmword ptr [rdx + rcx + 0x20], xmm0
      d5:      	movaps	xmmword ptr [rdx + rcx + 0x10], xmm0
      da:      	movaps	xmmword ptr [rdx + rcx], xmm0
      de:      	movaps	xmmword ptr [rdx + rcx + 0x30], xmm1
      e3:      	add	rcx, 0x40
      e7:      	cmp	rax, rcx
      ea:      	jne	0xd0 <dex_identity_Quatd2_independent+0xd0>
      ec:      	ret

0000000000000000 <mag_identity_Quatd2_independent>:
       0:      	test	r8, r8
       3:      	je	0x150 <mag_identity_Quatd2_independent+0x150>
       9:      	mov	eax, r8d
       c:      	and	eax, 0x3
       f:      	movabs	rcx, 0x3ff0000000000000
      19:      	cmp	r8, 0x4
      1d:      	jae	0x27 <mag_identity_Quatd2_independent+0x27>
      1f:      	xor	r9d, r9d
      22:      	jmp	0xfc <mag_identity_Quatd2_independent+0xfc>
      27:      	and	r8, -0x4
      2b:      	lea	r10, [rdx + 0xf8]
      32:      	xor	r9d, r9d
      35:      	xorps	xmm0, xmm0
      38:      	nop	dword ptr [rax + rax]
      40:      	movups	xmmword ptr [r10 - 0xf8], xmm0
      48:      	mov	qword ptr [r10 - 0xe8], 0x0
      53:      	mov	qword ptr [r10 - 0xe0], rcx
      5a:      	movups	xmmword ptr [r10 - 0xd8], xmm0
      62:      	mov	qword ptr [r10 - 0xc8], 0x0
      6d:      	mov	qword ptr [r10 - 0xc0], rcx
      74:      	movups	xmmword ptr [r10 - 0xb8], xmm0
      7c:      	mov	qword ptr [r10 - 0xa8], 0x0
      87:      	mov	qword ptr [r10 - 0xa0], rcx
      8e:      	movups	xmmword ptr [r10 - 0x98], xmm0
      96:      	mov	qword ptr [r10 - 0x88], 0x0
      a1:      	mov	qword ptr [r10 - 0x80], rcx
      a5:      	movups	xmmword ptr [r10 - 0x78], xmm0
      aa:      	mov	qword ptr [r10 - 0x68], 0x0
      b2:      	mov	qword ptr [r10 - 0x60], rcx
      b6:      	movups	xmmword ptr [r10 - 0x58], xmm0
      bb:      	mov	qword ptr [r10 - 0x48], 0x0
      c3:      	mov	qword ptr [r10 - 0x40], rcx
      c7:      	movups	xmmword ptr [r10 - 0x38], xmm0
      cc:      	mov	qword ptr [r10 - 0x28], 0x0
      d4:      	mov	qword ptr [r10 - 0x20], rcx
      d8:      	movups	xmmword ptr [r10 - 0x18], xmm0
      dd:      	mov	qword ptr [r10 - 0x8], 0x0
      e5:      	mov	qword ptr [r10], rcx
      e8:      	add	r9, 0x4
      ec:      	add	r10, 0x100
      f3:      	cmp	r8, r9
      f6:      	jne	0x40 <mag_identity_Quatd2_independent+0x40>
      fc:      	test	rax, rax
      ff:      	je	0x150 <mag_identity_Quatd2_independent+0x150>
     101:      	shl	r9, 0x6
     105:      	add	rdx, r9
     108:      	add	rdx, 0x38
     10c:      	shl	eax, 0x6
     10f:      	xor	r8d, r8d
     112:      	xorps	xmm0, xmm0
     115:      	nop	word ptr cs:[rax + rax]
     120:      	movups	xmmword ptr [rdx + r8 - 0x38], xmm0
     126:      	mov	qword ptr [rdx + r8 - 0x28], 0x0
     12f:      	mov	qword ptr [rdx + r8 - 0x20], rcx
     134:      	movups	xmmword ptr [rdx + r8 - 0x18], xmm0
     13a:      	mov	qword ptr [rdx + r8 - 0x8], 0x0
     143:      	mov	qword ptr [rdx + r8], rcx
     147:      	add	r8, 0x40
     14b:      	cmp	rax, r8
     14e:      	jne	0x120 <mag_identity_Quatd2_independent+0x120>
     150:      	ret

0000000000000000 <dex_ctor_xyzw_Quatf4_independent>:
       0:      	test	r8, r8
       3:      	je	0xcb <dex_ctor_xyzw_Quatf4_independent+0xcb>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_ctor_xyzw_Quatf4_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x9b <dex_ctor_xyzw_Quatf4_independent+0x9b>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0x70
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	movaps	xmm0, xmmword ptr [rcx + r10 - 0x70]
      36:      	movaps	xmm1, xmmword ptr [rcx + r10 - 0x60]
      3c:      	movaps	xmm2, xmmword ptr [rcx + r10 - 0x50]
      42:      	movaps	xmm3, xmmword ptr [rcx + r10 - 0x40]
      48:      	movaps	xmmword ptr [rdx + r10 - 0x70], xmm3
      4e:      	movaps	xmmword ptr [rdx + r10 - 0x60], xmm2
      54:      	movaps	xmmword ptr [rdx + r10 - 0x50], xmm1
      5a:      	movaps	xmmword ptr [rdx + r10 - 0x40], xmm0
      60:      	movaps	xmm0, xmmword ptr [rcx + r10 - 0x30]
      66:      	movaps	xmm1, xmmword ptr [rcx + r10 - 0x20]
      6c:      	movaps	xmm2, xmmword ptr [rcx + r10 - 0x10]
      72:      	movaps	xmm3, xmmword ptr [rcx + r10]
      77:      	movaps	xmmword ptr [rdx + r10 - 0x30], xmm3
      7d:      	movaps	xmmword ptr [rdx + r10 - 0x20], xmm2
      83:      	movaps	xmmword ptr [rdx + r10 - 0x10], xmm1
      89:      	movaps	xmmword ptr [rdx + r10], xmm0
      8e:      	add	rax, 0x2
      92:      	sub	r10, -0x80
      96:      	cmp	r9, rax
      99:      	jne	0x30 <dex_ctor_xyzw_Quatf4_independent+0x30>
      9b:      	test	r8b, 0x1
      9f:      	je	0xcb <dex_ctor_xyzw_Quatf4_independent+0xcb>
      a1:      	shl	rax, 0x6
      a5:      	movaps	xmm0, xmmword ptr [rcx + rax]
      a9:      	movaps	xmm1, xmmword ptr [rcx + rax + 0x10]
      ae:      	movaps	xmm2, xmmword ptr [rcx + rax + 0x20]
      b3:      	movaps	xmm3, xmmword ptr [rcx + rax + 0x30]
      b8:      	movaps	xmmword ptr [rdx + rax], xmm3
      bc:      	movaps	xmmword ptr [rdx + rax + 0x10], xmm2
      c1:      	movaps	xmmword ptr [rdx + rax + 0x20], xmm1
      c6:      	movaps	xmmword ptr [rdx + rax + 0x30], xmm0
      cb:      	ret

0000000000000000 <mag_ctor_xyzw_Quatf4_independent>:
       0:      	test	r8, r8
       3:      	je	0xdb <mag_ctor_xyzw_Quatf4_independent+0xdb>
       9:      	mov	eax, 0x3c
       e:      	nop
      10:      	movss	xmm0, dword ptr [rcx + rax - 0xc]
      16:      	movss	xmm1, dword ptr [rcx + rax - 0x1c]
      1c:      	movss	xmm2, dword ptr [rcx + rax - 0x3c]
      22:      	movss	xmm3, dword ptr [rcx + rax - 0x2c]
      28:      	movss	dword ptr [rdx + rax - 0x3c], xmm0
      2e:      	movss	dword ptr [rdx + rax - 0x38], xmm1
      34:      	movss	dword ptr [rdx + rax - 0x34], xmm3
      3a:      	movss	dword ptr [rdx + rax - 0x30], xmm2
      40:      	movss	xmm0, dword ptr [rcx + rax - 0x8]
      46:      	movss	xmm1, dword ptr [rcx + rax - 0x18]
      4c:      	movss	xmm2, dword ptr [rcx + rax - 0x38]
      52:      	movss	xmm3, dword ptr [rcx + rax - 0x28]
      58:      	movss	dword ptr [rdx + rax - 0x2c], xmm0
      5e:      	movss	dword ptr [rdx + rax - 0x28], xmm1
      64:      	movss	dword ptr [rdx + rax - 0x24], xmm3
      6a:      	movss	dword ptr [rdx + rax - 0x20], xmm2
      70:      	movss	xmm0, dword ptr [rcx + rax - 0x4]
      76:      	movss	xmm1, dword ptr [rcx + rax - 0x14]
      7c:      	movss	xmm2, dword ptr [rcx + rax - 0x34]
      82:      	movss	xmm3, dword ptr [rcx + rax - 0x24]
      88:      	movss	dword ptr [rdx + rax - 0x1c], xmm0
      8e:      	movss	dword ptr [rdx + rax - 0x18], xmm1
      94:      	movss	dword ptr [rdx + rax - 0x14], xmm3
      9a:      	movss	dword ptr [rdx + rax - 0x10], xmm2
      a0:      	movss	xmm0, dword ptr [rcx + rax]
      a5:      	movss	xmm1, dword ptr [rcx + rax - 0x10]
      ab:      	movss	xmm2, dword ptr [rcx + rax - 0x30]
      b1:      	movss	xmm3, dword ptr [rcx + rax - 0x20]
      b7:      	movss	dword ptr [rdx + rax - 0xc], xmm0
      bd:      	movss	dword ptr [rdx + rax - 0x8], xmm1
      c3:      	movss	dword ptr [rdx + rax - 0x4], xmm3
      c9:      	movss	dword ptr [rdx + rax], xmm2
      ce:      	add	rax, 0x40
      d2:      	dec	r8
      d5:      	jne	0x10 <mag_ctor_xyzw_Quatf4_independent+0x10>
      db:      	ret

0000000000000000 <dex_ctor_xyzw_Quatd8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0x128
      10:      	test	r8, r8
      13:      	je	0x11c <dex_ctor_xyzw_Quatd8_independent+0x11c>
      19:      	mov	rsi, r8
      1c:      	mov	rdi, rdx
      1f:      	mov	rbx, rcx
      22:      	lea	r15, [rsp + 0xe0]
      2a:      	add	rbx, 0xc0
      31:      	xor	r12d, r12d
      34:      	lea	r14, [rsp + 0x20]
      39:      	nop	dword ptr [rax]
      40:      	movaps	xmm0, xmmword ptr [rbx + r12 - 0xc0]
      49:      	movaps	xmm1, xmmword ptr [rbx + r12 - 0xb0]
      52:      	movaps	xmm2, xmmword ptr [rbx + r12 - 0xa0]
      5b:      	movaps	xmm3, xmmword ptr [rbx + r12 - 0x90]
      64:      	movaps	xmmword ptr [r15 + 0x30], xmm3
      69:      	movaps	xmmword ptr [r15 + 0x20], xmm2
      6e:      	movaps	xmmword ptr [r15 + 0x10], xmm1
      73:      	movaps	xmmword ptr [r15], xmm0
      77:      	movaps	xmm0, xmmword ptr [rbx + r12 - 0x80]
      7d:      	movaps	xmm1, xmmword ptr [rbx + r12 - 0x70]
      83:      	movaps	xmm2, xmmword ptr [rbx + r12 - 0x60]
      89:      	movaps	xmm3, xmmword ptr [rbx + r12 - 0x50]
      8f:      	movaps	xmmword ptr [r15 - 0x10], xmm3
      94:      	movaps	xmmword ptr [r15 - 0x20], xmm2
      99:      	movaps	xmmword ptr [r15 - 0x30], xmm1
      9e:      	movaps	xmmword ptr [r15 - 0x40], xmm0
      a3:      	movaps	xmm0, xmmword ptr [rbx + r12 - 0x40]
      a9:      	movaps	xmm1, xmmword ptr [rbx + r12 - 0x30]
      af:      	movaps	xmm2, xmmword ptr [rbx + r12 - 0x20]
      b5:      	movaps	xmm3, xmmword ptr [rbx + r12 - 0x10]
      bb:      	movaps	xmmword ptr [r15 - 0x50], xmm3
      c0:      	movaps	xmmword ptr [r15 - 0x60], xmm2
      c5:      	movaps	xmmword ptr [r15 - 0x70], xmm1
      ca:      	movaps	xmmword ptr [r15 - 0x80], xmm0
      cf:      	movaps	xmm0, xmmword ptr [rbx + r12]
      d4:      	movaps	xmm1, xmmword ptr [rbx + r12 + 0x10]
      da:      	movaps	xmm2, xmmword ptr [rbx + r12 + 0x20]
      e0:      	movaps	xmm3, xmmword ptr [rbx + r12 + 0x30]
      e6:      	movaps	xmmword ptr [rsp + 0x50], xmm3
      eb:      	movaps	xmmword ptr [rsp + 0x40], xmm2
      f0:      	movaps	xmmword ptr [rsp + 0x30], xmm1
      f5:      	movaps	xmmword ptr [rsp + 0x20], xmm0
      fa:      	lea	rcx, [rdi + r12]
      fe:      	mov	r8d, 0x100
     104:      	mov	rdx, r14
     107:      	call	0x10c <dex_ctor_xyzw_Quatd8_independent+0x10c>
		0000000000000108:  IMAGE_REL_AMD64_REL32	memcpy
     10c:      	add	r12, 0x100
     113:      	dec	rsi
     116:      	jne	0x40 <dex_ctor_xyzw_Quatd8_independent+0x40>
     11c:      	add	rsp, 0x128
     123:      	pop	rbx
     124:      	pop	rdi
     125:      	pop	rsi
     126:      	pop	r12
     128:      	pop	r14
     12a:      	pop	r15
     12c:      	ret

0000000000000000 <mag_ctor_xyzw_Quatd8_independent>:
       0:      	test	r8, r8
       3:      	je	0x1f7 <mag_ctor_xyzw_Quatd8_independent+0x1f7>
       9:      	mov	eax, 0xf8
       e:      	nop
      10:      	movsd	xmm0, qword ptr [rcx + rax - 0x38]
      16:      	movsd	xmm1, qword ptr [rcx + rax - 0x78]
      1c:      	movsd	xmm2, qword ptr [rcx + rax - 0xf8]
      25:      	movsd	xmm3, qword ptr [rcx + rax - 0xb8]
      2e:      	movsd	qword ptr [rdx + rax - 0xf8], xmm0
      37:      	movsd	qword ptr [rdx + rax - 0xf0], xmm1
      40:      	movsd	qword ptr [rdx + rax - 0xe8], xmm3
      49:      	movsd	qword ptr [rdx + rax - 0xe0], xmm2
      52:      	movsd	xmm0, qword ptr [rcx + rax - 0x30]
      58:      	movsd	xmm1, qword ptr [rcx + rax - 0x70]
      5e:      	movsd	xmm2, qword ptr [rcx + rax - 0xf0]
      67:      	movsd	xmm3, qword ptr [rcx + rax - 0xb0]
      70:      	movsd	qword ptr [rdx + rax - 0xd8], xmm0
      79:      	movsd	qword ptr [rdx + rax - 0xd0], xmm1
      82:      	movsd	qword ptr [rdx + rax - 0xc8], xmm3
      8b:      	movsd	qword ptr [rdx + rax - 0xc0], xmm2
      94:      	movsd	xmm0, qword ptr [rcx + rax - 0x28]
      9a:      	movsd	xmm1, qword ptr [rcx + rax - 0x68]
      a0:      	movsd	xmm2, qword ptr [rcx + rax - 0xe8]
      a9:      	movsd	xmm3, qword ptr [rcx + rax - 0xa8]
      b2:      	movsd	qword ptr [rdx + rax - 0xb8], xmm0
      bb:      	movsd	qword ptr [rdx + rax - 0xb0], xmm1
      c4:      	movsd	qword ptr [rdx + rax - 0xa8], xmm3
      cd:      	movsd	qword ptr [rdx + rax - 0xa0], xmm2
      d6:      	movsd	xmm0, qword ptr [rcx + rax - 0x20]
      dc:      	movsd	xmm1, qword ptr [rcx + rax - 0x60]
      e2:      	movsd	xmm2, qword ptr [rcx + rax - 0xe0]
      eb:      	movsd	xmm3, qword ptr [rcx + rax - 0xa0]
      f4:      	movsd	qword ptr [rdx + rax - 0x98], xmm0
      fd:      	movsd	qword ptr [rdx + rax - 0x90], xmm1
     106:      	movsd	qword ptr [rdx + rax - 0x88], xmm3
     10f:      	movsd	qword ptr [rdx + rax - 0x80], xmm2
     115:      	movsd	xmm0, qword ptr [rcx + rax - 0x18]
     11b:      	movsd	xmm1, qword ptr [rcx + rax - 0x58]
     121:      	movsd	xmm2, qword ptr [rcx + rax - 0xd8]
     12a:      	movsd	xmm3, qword ptr [rcx + rax - 0x98]
     133:      	movsd	qword ptr [rdx + rax - 0x78], xmm0
     139:      	movsd	qword ptr [rdx + rax - 0x70], xmm1
     13f:      	movsd	qword ptr [rdx + rax - 0x68], xmm3
     145:      	movsd	qword ptr [rdx + rax - 0x60], xmm2
     14b:      	movsd	xmm0, qword ptr [rcx + rax - 0x10]
     151:      	movsd	xmm1, qword ptr [rcx + rax - 0x50]
     157:      	movsd	xmm2, qword ptr [rcx + rax - 0xd0]
     160:      	movsd	xmm3, qword ptr [rcx + rax - 0x90]
     169:      	movsd	qword ptr [rdx + rax - 0x58], xmm0
     16f:      	movsd	qword ptr [rdx + rax - 0x50], xmm1
     175:      	movsd	qword ptr [rdx + rax - 0x48], xmm3
     17b:      	movsd	qword ptr [rdx + rax - 0x40], xmm2
     181:      	movsd	xmm0, qword ptr [rcx + rax - 0x8]
     187:      	movsd	xmm1, qword ptr [rcx + rax - 0x48]
     18d:      	movsd	xmm2, qword ptr [rcx + rax - 0xc8]
     196:      	movsd	xmm3, qword ptr [rcx + rax - 0x88]
     19f:      	movsd	qword ptr [rdx + rax - 0x38], xmm0
     1a5:      	movsd	qword ptr [rdx + rax - 0x30], xmm1
     1ab:      	movsd	qword ptr [rdx + rax - 0x28], xmm3
     1b1:      	movsd	qword ptr [rdx + rax - 0x20], xmm2
     1b7:      	movsd	xmm0, qword ptr [rcx + rax]
     1bc:      	movsd	xmm1, qword ptr [rcx + rax - 0x40]
     1c2:      	movsd	xmm2, qword ptr [rcx + rax - 0xc0]
     1cb:      	movsd	xmm3, qword ptr [rcx + rax - 0x80]
     1d1:      	movsd	qword ptr [rdx + rax - 0x18], xmm0
     1d7:      	movsd	qword ptr [rdx + rax - 0x10], xmm1
     1dd:      	movsd	qword ptr [rdx + rax - 0x8], xmm3
     1e3:      	movsd	qword ptr [rdx + rax], xmm2
     1e8:      	add	rax, 0x100
     1ee:      	dec	r8
     1f1:      	jne	0x10 <mag_ctor_xyzw_Quatd8_independent+0x10>
     1f7:      	ret

0000000000000000 <dex_axis_angle_Quatf16_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbp
       b:      	push	rbx
       c:      	sub	rsp, 0x168
      13:      	movaps	xmmword ptr [rsp + 0x150], xmm15
      1c:      	movaps	xmmword ptr [rsp + 0x140], xmm14
      25:      	movaps	xmmword ptr [rsp + 0x130], xmm13
      2e:      	movaps	xmmword ptr [rsp + 0x120], xmm12
      37:      	movaps	xmmword ptr [rsp + 0x110], xmm11
      40:      	movaps	xmmword ptr [rsp + 0x100], xmm10
      49:      	movaps	xmmword ptr [rsp + 0xf0], xmm9
      52:      	movaps	xmmword ptr [rsp + 0xe0], xmm8
      5b:      	movaps	xmmword ptr [rsp + 0xd0], xmm7
      63:      	movaps	xmmword ptr [rsp + 0xc0], xmm6
      6b:      	mov	qword ptr [rsp + 0x20], rcx
      70:      	mov	qword ptr [rsp + 0x28], r8
      75:      	test	r8, r8
      78:      	je	0x37a <dex_axis_angle_Quatf16_independent+0x37a>
      7e:      	mov	rdi, rdx
      81:      	xor	r14d, r14d
      84:      	mov	r12, qword ptr [rip]    # 0x8b <dex_axis_angle_Quatf16_independent+0x8b>
		0000000000000087:  IMAGE_REL_AMD64_REL32	__imp_sinf
      8b:      	mov	r13, qword ptr [rip]    # 0x92 <dex_axis_angle_Quatf16_independent+0x92>
		000000000000008e:  IMAGE_REL_AMD64_REL32	__imp_cosf
      92:      	lea	rbp, [rip]              # 0x99 <dex_axis_angle_Quatf16_independent+0x99>
		0000000000000095:  IMAGE_REL_AMD64_REL32	.rdata
      99:      	jmp	0x1a6 <dex_axis_angle_Quatf16_independent+0x1a6>
      9e:      	nop
      a0:      	movaps	xmm0, xmmword ptr [rsi + 0xf0]
      a7:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
      ad:      	mulps	xmm0, xmm9
      b1:      	movaps	xmm1, xmmword ptr [rsi + 0xe0]
      b8:      	mulps	xmm1, xmm14
      bc:      	movaps	xmm2, xmmword ptr [rsi + 0xd0]
      c3:      	mulps	xmm2, xmm15
      c7:      	movaps	xmm3, xmmword ptr [rsi + 0xc0]
      ce:      	mulps	xmm3, xmm8
      d2:      	movaps	xmm4, xmmword ptr [rsi + 0xb0]
      d9:      	mulps	xmm4, xmm9
      dd:      	movaps	xmm5, xmmword ptr [rsi + 0xa0]
      e4:      	mulps	xmm5, xmm14
      e8:      	movaps	xmm6, xmmword ptr [rsi + 0x90]
      ef:      	mulps	xmm6, xmm15
      f3:      	movaps	xmm7, xmmword ptr [rsi + 0x80]
      fa:      	mulps	xmm7, xmm8
      fe:      	mulps	xmm9, xmmword ptr [rsi + 0x70]
     103:      	mulps	xmm14, xmmword ptr [rsi + 0x60]
     108:      	mulps	xmm15, xmmword ptr [rsi + 0x50]
     10d:      	mulps	xmm8, xmmword ptr [rsi + 0x40]
     112:      	mov	rax, r14
     115:      	shl	rax, 0x8
     119:      	movaps	xmmword ptr [rdi + rax], xmm8
     11e:      	movaps	xmmword ptr [rdi + rax + 0x10], xmm15
     124:      	movaps	xmmword ptr [rdi + rax + 0x20], xmm14
     12a:      	movaps	xmmword ptr [rdi + rax + 0x30], xmm9
     130:      	movaps	xmmword ptr [rdi + rax + 0x40], xmm7
     135:      	movaps	xmmword ptr [rdi + rax + 0x50], xmm6
     13a:      	movaps	xmmword ptr [rdi + rax + 0x60], xmm5
     13f:      	movaps	xmmword ptr [rdi + rax + 0x70], xmm4
     144:      	movaps	xmmword ptr [rdi + rax + 0x80], xmm3
     14c:      	movaps	xmmword ptr [rdi + rax + 0x90], xmm2
     154:      	movaps	xmmword ptr [rdi + rax + 0xa0], xmm1
     15c:      	movaps	xmmword ptr [rdi + rax + 0xb0], xmm0
     164:      	movaps	xmm0, xmmword ptr [rsp + 0x40]
     169:      	movaps	xmmword ptr [rdi + rax + 0xc0], xmm0
     171:      	movaps	xmm0, xmmword ptr [rsp + 0x50]
     176:      	movaps	xmmword ptr [rdi + rax + 0xd0], xmm0
     17e:      	movaps	xmm0, xmmword ptr [rsp + 0x60]
     183:      	movaps	xmmword ptr [rdi + rax + 0xe0], xmm0
     18b:      	movaps	xmm0, xmmword ptr [rsp + 0x70]
     190:      	movaps	xmmword ptr [rdi + rax + 0xf0], xmm0
     198:      	inc	r14
     19b:      	cmp	r14, qword ptr [rsp + 0x28]
     1a0:      	je	0x37a <dex_axis_angle_Quatf16_independent+0x37a>
     1a6:      	lea	rax, [r14 + 4*r14]
     1aa:      	shl	rax, 0x6
     1ae:      	mov	rcx, qword ptr [rsp + 0x20]
     1b3:      	lea	rsi, [rcx + rax]
     1b7:      	movaps	xmm9, xmmword ptr [rcx + rax]
     1bc:      	movaps	xmm10, xmmword ptr [rcx + rax + 0x10]
     1c2:      	movaps	xmm11, xmmword ptr [rcx + rax + 0x20]
     1c8:      	movaps	xmm12, xmmword ptr [rcx + rax + 0x30]
     1ce:      	lea	rbx, [rip + 0x30]       # 0x205 <dex_axis_angle_Quatf16_independent+0x205>
		00000000000001d1:  IMAGE_REL_AMD64_REL32	.rdata
     1d5:      	xor	r15d, r15d
     1d8:      	jmp	0x238 <dex_axis_angle_Quatf16_independent+0x238>
     1da:      	nop	word ptr [rax + rax]
     1e0:      	mov	eax, r15d
     1e3:      	and	eax, 0x3
     1e6:      	shl	eax, 0x2
     1e9:      	mov	rcx, rbp
     1ec:      	sub	rcx, rax
     1ef:      	movups	xmm13, xmmword ptr [rcx + 0x10]
     1f4:      	movaps	xmm0, xmm13
     1f8:      	andnps	xmm0, xmmword ptr [rsp + 0x30]
     1fd:      	andps	xmm6, xmm13
     201:      	orps	xmm6, xmm0
     204:      	movaps	xmm0, xmm7
     207:      	call	r13
     20a:      	shufps	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
     20e:      	andps	xmm0, xmm13
     212:      	andnps	xmm13, xmmword ptr [rsp + 0x70]
     218:      	orps	xmm13, xmm0
     21c:      	movaps	xmmword ptr [rsp + 0x30], xmm6
     221:      	movaps	xmmword ptr [rsp + 0x70], xmm13
     227:      	inc	r15
     22a:      	add	rbx, -0x4
     22e:      	cmp	r15, 0x10
     232:      	je	0xa0 <dex_axis_angle_Quatf16_independent+0xa0>
     238:      	movaps	xmmword ptr [rsp + 0x80], xmm9
     241:      	movaps	xmmword ptr [rsp + 0x90], xmm10
     24a:      	movaps	xmmword ptr [rsp + 0xa0], xmm11
     253:      	movaps	xmmword ptr [rsp + 0xb0], xmm12
     25c:      	movss	xmm7, dword ptr [rsp + 4*r15 + 0x80]
     266:      	mulss	xmm7, dword ptr [rip]   # 0x26e <dex_axis_angle_Quatf16_independent+0x26e>
		000000000000026a:  IMAGE_REL_AMD64_REL32	__real@3f000000
     26e:      	movaps	xmm0, xmm7
     271:      	call	r12
     274:      	movaps	xmm6, xmm0
     277:      	cmp	r15, 0x7
     27b:      	ja	0x2d0 <dex_axis_angle_Quatf16_independent+0x2d0>
     27d:      	shufps	xmm6, xmm6, 0x0         # xmm6 = xmm6[0,0,0,0]
     281:      	cmp	r15, 0x4
     285:      	jae	0x330 <dex_axis_angle_Quatf16_independent+0x330>
     28b:      	movups	xmm13, xmmword ptr [rbx - 0x20]
     290:      	movaps	xmm0, xmm13
     294:      	andnps	xmm0, xmm8
     298:      	andps	xmm6, xmm13
     29c:      	orps	xmm6, xmm0
     29f:      	movaps	xmm0, xmm7
     2a2:      	call	r13
     2a5:      	shufps	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
     2a9:      	andps	xmm0, xmm13
     2ad:      	andnps	xmm13, xmmword ptr [rsp + 0x40]
     2b3:      	orps	xmm13, xmm0
     2b7:      	movaps	xmm8, xmm6
     2bb:      	movaps	xmmword ptr [rsp + 0x40], xmm13
     2c1:      	jmp	0x227 <dex_axis_angle_Quatf16_independent+0x227>
     2c6:      	nop	word ptr cs:[rax + rax]
     2d0:      	mov	rax, r15
     2d3:      	movabs	rcx, 0x7ffffffffffffffc
     2dd:      	and	rax, rcx
     2e0:      	shufps	xmm6, xmm6, 0x0         # xmm6 = xmm6[0,0,0,0]
     2e4:      	cmp	rax, 0x8
     2e8:      	jne	0x1e0 <dex_axis_angle_Quatf16_independent+0x1e0>
     2ee:      	movups	xmm13, xmmword ptr [rbx]
     2f2:      	movaps	xmm0, xmm13
     2f6:      	andnps	xmm0, xmm14
     2fa:      	andps	xmm6, xmm13
     2fe:      	orps	xmm6, xmm0
     301:      	movaps	xmm0, xmm7
     304:      	call	r13
     307:      	shufps	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
     30b:      	andps	xmm0, xmm13
     30f:      	andnps	xmm13, xmmword ptr [rsp + 0x60]
     315:      	orps	xmm13, xmm0
     319:      	movaps	xmm14, xmm6
     31d:      	movaps	xmmword ptr [rsp + 0x60], xmm13
     323:      	jmp	0x227 <dex_axis_angle_Quatf16_independent+0x227>
     328:      	nop	dword ptr [rax + rax]
     330:      	mov	eax, r15d
     333:      	and	eax, 0x3
     336:      	shl	eax, 0x2
     339:      	mov	rcx, rbp
     33c:      	sub	rcx, rax
     33f:      	movups	xmm13, xmmword ptr [rcx + 0x10]
     344:      	movaps	xmm0, xmm13
     348:      	andnps	xmm0, xmm15
     34c:      	andps	xmm6, xmm13
     350:      	orps	xmm6, xmm0
     353:      	movaps	xmm0, xmm7
     356:      	call	r13
     359:      	shufps	xmm0, xmm0, 0x0         # xmm0 = xmm0[0,0,0,0]
     35d:      	andps	xmm0, xmm13
     361:      	andnps	xmm13, xmmword ptr [rsp + 0x50]
     367:      	orps	xmm13, xmm0
     36b:      	movaps	xmm15, xmm6
     36f:      	movaps	xmmword ptr [rsp + 0x50], xmm13
     375:      	jmp	0x227 <dex_axis_angle_Quatf16_independent+0x227>
     37a:      	movaps	xmm6, xmmword ptr [rsp + 0xc0]
     382:      	movaps	xmm7, xmmword ptr [rsp + 0xd0]
     38a:      	movaps	xmm8, xmmword ptr [rsp + 0xe0]
     393:      	movaps	xmm9, xmmword ptr [rsp + 0xf0]
     39c:      	movaps	xmm10, xmmword ptr [rsp + 0x100]
     3a5:      	movaps	xmm11, xmmword ptr [rsp + 0x110]
     3ae:      	movaps	xmm12, xmmword ptr [rsp + 0x120]
     3b7:      	movaps	xmm13, xmmword ptr [rsp + 0x130]
     3c0:      	movaps	xmm14, xmmword ptr [rsp + 0x140]
     3c9:      	movaps	xmm15, xmmword ptr [rsp + 0x150]
     3d2:      	add	rsp, 0x168
     3d9:      	pop	rbx
     3da:      	pop	rbp
     3db:      	pop	rdi
     3dc:      	pop	rsi
     3dd:      	pop	r12
     3df:      	pop	r13
     3e1:      	pop	r14
     3e3:      	pop	r15
     3e5:      	ret

0000000000000000 <mag_axis_angle_Quatf16_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x70
       b:      	movaps	xmmword ptr [rsp + 0x60], xmm10
      11:      	movaps	xmmword ptr [rsp + 0x50], xmm9
      17:      	movaps	xmmword ptr [rsp + 0x40], xmm8
      1d:      	movaps	xmmword ptr [rsp + 0x30], xmm7
      22:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      27:      	test	r8, r8
      2a:      	je	0x502 <mag_axis_angle_Quatf16_independent+0x502>
      30:      	mov	rsi, r8
      33:      	mov	rdi, rdx
      36:      	mov	rbx, rcx
      39:      	add	rdi, 0xfc
      40:      	movss	xmm8, dword ptr [rip]   # 0x49 <mag_axis_angle_Quatf16_independent+0x49>
		0000000000000045:  IMAGE_REL_AMD64_REL32	__real@3f000000
      49:      	mov	r14, qword ptr [rip]    # 0x50 <mag_axis_angle_Quatf16_independent+0x50>
		000000000000004c:  IMAGE_REL_AMD64_REL32	__imp_sinf
      50:      	mov	r15, qword ptr [rip]    # 0x57 <mag_axis_angle_Quatf16_independent+0x57>
		0000000000000053:  IMAGE_REL_AMD64_REL32	__imp_cosf
      57:      	nop	word ptr [rax + rax]
      60:      	movss	xmm9, dword ptr [rbx + 0x48]
      66:      	movss	xmm6, dword ptr [rbx]
      6a:      	mulss	xmm6, xmm8
      6f:      	movsd	xmm10, qword ptr [rbx + 0x40]
      75:      	movaps	xmm0, xmm6
      78:      	call	r14
      7b:      	movaps	xmm7, xmm0
      7e:      	mulss	xmm9, xmm0
      83:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
      86:      	mulps	xmm7, xmm10
      8a:      	movaps	xmm0, xmm6
      8d:      	call	r15
      90:      	movlps	qword ptr [rdi - 0xfc], xmm7
      97:      	movss	dword ptr [rdi - 0xf4], xmm9
      a0:      	movss	dword ptr [rdi - 0xf0], xmm0
      a8:      	movss	xmm9, dword ptr [rbx + 0x58]
      ae:      	movss	xmm6, dword ptr [rbx + 0x4]
      b3:      	mulss	xmm6, xmm8
      b8:      	movsd	xmm10, qword ptr [rbx + 0x50]
      be:      	movaps	xmm0, xmm6
      c1:      	call	r14
      c4:      	movaps	xmm7, xmm0
      c7:      	mulss	xmm9, xmm0
      cc:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
      cf:      	mulps	xmm7, xmm10
      d3:      	movaps	xmm0, xmm6
      d6:      	call	r15
      d9:      	movlps	qword ptr [rdi - 0xec], xmm7
      e0:      	movss	dword ptr [rdi - 0xe4], xmm9
      e9:      	movss	dword ptr [rdi - 0xe0], xmm0
      f1:      	movss	xmm9, dword ptr [rbx + 0x68]
      f7:      	movss	xmm6, dword ptr [rbx + 0x8]
      fc:      	mulss	xmm6, xmm8
     101:      	movsd	xmm10, qword ptr [rbx + 0x60]
     107:      	movaps	xmm0, xmm6
     10a:      	call	r14
     10d:      	movaps	xmm7, xmm0
     110:      	mulss	xmm9, xmm0
     115:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     118:      	mulps	xmm7, xmm10
     11c:      	movaps	xmm0, xmm6
     11f:      	call	r15
     122:      	movlps	qword ptr [rdi - 0xdc], xmm7
     129:      	movss	dword ptr [rdi - 0xd4], xmm9
     132:      	movss	dword ptr [rdi - 0xd0], xmm0
     13a:      	movss	xmm9, dword ptr [rbx + 0x78]
     140:      	movss	xmm6, dword ptr [rbx + 0xc]
     145:      	mulss	xmm6, xmm8
     14a:      	movsd	xmm10, qword ptr [rbx + 0x70]
     150:      	movaps	xmm0, xmm6
     153:      	call	r14
     156:      	movaps	xmm7, xmm0
     159:      	mulss	xmm9, xmm0
     15e:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     161:      	mulps	xmm7, xmm10
     165:      	movaps	xmm0, xmm6
     168:      	call	r15
     16b:      	movlps	qword ptr [rdi - 0xcc], xmm7
     172:      	movss	dword ptr [rdi - 0xc4], xmm9
     17b:      	movss	dword ptr [rdi - 0xc0], xmm0
     183:      	movss	xmm9, dword ptr [rbx + 0x88]
     18c:      	movss	xmm6, dword ptr [rbx + 0x10]
     191:      	mulss	xmm6, xmm8
     196:      	movsd	xmm10, qword ptr [rbx + 0x80]
     19f:      	movaps	xmm0, xmm6
     1a2:      	call	r14
     1a5:      	movaps	xmm7, xmm0
     1a8:      	mulss	xmm9, xmm0
     1ad:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     1b0:      	mulps	xmm7, xmm10
     1b4:      	movaps	xmm0, xmm6
     1b7:      	call	r15
     1ba:      	movlps	qword ptr [rdi - 0xbc], xmm7
     1c1:      	movss	dword ptr [rdi - 0xb4], xmm9
     1ca:      	movss	dword ptr [rdi - 0xb0], xmm0
     1d2:      	movss	xmm9, dword ptr [rbx + 0x98]
     1db:      	movss	xmm6, dword ptr [rbx + 0x14]
     1e0:      	mulss	xmm6, xmm8
     1e5:      	movsd	xmm10, qword ptr [rbx + 0x90]
     1ee:      	movaps	xmm0, xmm6
     1f1:      	call	r14
     1f4:      	movaps	xmm7, xmm0
     1f7:      	mulss	xmm9, xmm0
     1fc:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     1ff:      	mulps	xmm7, xmm10
     203:      	movaps	xmm0, xmm6
     206:      	call	r15
     209:      	movlps	qword ptr [rdi - 0xac], xmm7
     210:      	movss	dword ptr [rdi - 0xa4], xmm9
     219:      	movss	dword ptr [rdi - 0xa0], xmm0
     221:      	movss	xmm9, dword ptr [rbx + 0xa8]
     22a:      	movss	xmm6, dword ptr [rbx + 0x18]
     22f:      	mulss	xmm6, xmm8
     234:      	movsd	xmm10, qword ptr [rbx + 0xa0]
     23d:      	movaps	xmm0, xmm6
     240:      	call	r14
     243:      	movaps	xmm7, xmm0
     246:      	mulss	xmm9, xmm0
     24b:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     24e:      	mulps	xmm7, xmm10
     252:      	movaps	xmm0, xmm6
     255:      	call	r15
     258:      	movlps	qword ptr [rdi - 0x9c], xmm7
     25f:      	movss	dword ptr [rdi - 0x94], xmm9
     268:      	movss	dword ptr [rdi - 0x90], xmm0
     270:      	movss	xmm9, dword ptr [rbx + 0xb8]
     279:      	movss	xmm6, dword ptr [rbx + 0x1c]
     27e:      	mulss	xmm6, xmm8
     283:      	movsd	xmm10, qword ptr [rbx + 0xb0]
     28c:      	movaps	xmm0, xmm6
     28f:      	call	r14
     292:      	movaps	xmm7, xmm0
     295:      	mulss	xmm9, xmm0
     29a:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     29d:      	mulps	xmm7, xmm10
     2a1:      	movaps	xmm0, xmm6
     2a4:      	call	r15
     2a7:      	movlps	qword ptr [rdi - 0x8c], xmm7
     2ae:      	movss	dword ptr [rdi - 0x84], xmm9
     2b7:      	movss	dword ptr [rdi - 0x80], xmm0
     2bc:      	movss	xmm9, dword ptr [rbx + 0xc8]
     2c5:      	movss	xmm6, dword ptr [rbx + 0x20]
     2ca:      	mulss	xmm6, xmm8
     2cf:      	movsd	xmm10, qword ptr [rbx + 0xc0]
     2d8:      	movaps	xmm0, xmm6
     2db:      	call	r14
     2de:      	movaps	xmm7, xmm0
     2e1:      	mulss	xmm9, xmm0
     2e6:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     2e9:      	mulps	xmm7, xmm10
     2ed:      	movaps	xmm0, xmm6
     2f0:      	call	r15
     2f3:      	movlps	qword ptr [rdi - 0x7c], xmm7
     2f7:      	movss	dword ptr [rdi - 0x74], xmm9
     2fd:      	movss	dword ptr [rdi - 0x70], xmm0
     302:      	movss	xmm9, dword ptr [rbx + 0xd8]
     30b:      	movss	xmm6, dword ptr [rbx + 0x24]
     310:      	mulss	xmm6, xmm8
     315:      	movsd	xmm10, qword ptr [rbx + 0xd0]
     31e:      	movaps	xmm0, xmm6
     321:      	call	r14
     324:      	movaps	xmm7, xmm0
     327:      	mulss	xmm9, xmm0
     32c:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     32f:      	mulps	xmm7, xmm10
     333:      	movaps	xmm0, xmm6
     336:      	call	r15
     339:      	movlps	qword ptr [rdi - 0x6c], xmm7
     33d:      	movss	dword ptr [rdi - 0x64], xmm9
     343:      	movss	dword ptr [rdi - 0x60], xmm0
     348:      	movss	xmm9, dword ptr [rbx + 0xe8]
     351:      	movss	xmm6, dword ptr [rbx + 0x28]
     356:      	mulss	xmm6, xmm8
     35b:      	movsd	xmm10, qword ptr [rbx + 0xe0]
     364:      	movaps	xmm0, xmm6
     367:      	call	r14
     36a:      	movaps	xmm7, xmm0
     36d:      	mulss	xmm9, xmm0
     372:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     375:      	mulps	xmm7, xmm10
     379:      	movaps	xmm0, xmm6
     37c:      	call	r15
     37f:      	movlps	qword ptr [rdi - 0x5c], xmm7
     383:      	movss	dword ptr [rdi - 0x54], xmm9
     389:      	movss	dword ptr [rdi - 0x50], xmm0
     38e:      	movss	xmm9, dword ptr [rbx + 0xf8]
     397:      	movss	xmm6, dword ptr [rbx + 0x2c]
     39c:      	mulss	xmm6, xmm8
     3a1:      	movsd	xmm10, qword ptr [rbx + 0xf0]
     3aa:      	movaps	xmm0, xmm6
     3ad:      	call	r14
     3b0:      	movaps	xmm7, xmm0
     3b3:      	mulss	xmm9, xmm0
     3b8:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     3bb:      	mulps	xmm7, xmm10
     3bf:      	movaps	xmm0, xmm6
     3c2:      	call	r15
     3c5:      	movlps	qword ptr [rdi - 0x4c], xmm7
     3c9:      	movss	dword ptr [rdi - 0x44], xmm9
     3cf:      	movss	dword ptr [rdi - 0x40], xmm0
     3d4:      	movss	xmm9, dword ptr [rbx + 0x108]
     3dd:      	movss	xmm6, dword ptr [rbx + 0x30]
     3e2:      	mulss	xmm6, xmm8
     3e7:      	movsd	xmm10, qword ptr [rbx + 0x100]
     3f0:      	movaps	xmm0, xmm6
     3f3:      	call	r14
     3f6:      	movaps	xmm7, xmm0
     3f9:      	mulss	xmm9, xmm0
     3fe:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     401:      	mulps	xmm7, xmm10
     405:      	movaps	xmm0, xmm6
     408:      	call	r15
     40b:      	movlps	qword ptr [rdi - 0x3c], xmm7
     40f:      	movss	dword ptr [rdi - 0x34], xmm9
     415:      	movss	dword ptr [rdi - 0x30], xmm0
     41a:      	movss	xmm9, dword ptr [rbx + 0x118]
     423:      	movss	xmm6, dword ptr [rbx + 0x34]
     428:      	mulss	xmm6, xmm8
     42d:      	movsd	xmm10, qword ptr [rbx + 0x110]
     436:      	movaps	xmm0, xmm6
     439:      	call	r14
     43c:      	movaps	xmm7, xmm0
     43f:      	mulss	xmm9, xmm0
     444:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     447:      	mulps	xmm7, xmm10
     44b:      	movaps	xmm0, xmm6
     44e:      	call	r15
     451:      	movlps	qword ptr [rdi - 0x2c], xmm7
     455:      	movss	dword ptr [rdi - 0x24], xmm9
     45b:      	movss	dword ptr [rdi - 0x20], xmm0
     460:      	movss	xmm9, dword ptr [rbx + 0x128]
     469:      	movss	xmm6, dword ptr [rbx + 0x38]
     46e:      	mulss	xmm6, xmm8
     473:      	movsd	xmm10, qword ptr [rbx + 0x120]
     47c:      	movaps	xmm0, xmm6
     47f:      	call	r14
     482:      	movaps	xmm7, xmm0
     485:      	mulss	xmm9, xmm0
     48a:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     48d:      	mulps	xmm7, xmm10
     491:      	movaps	xmm0, xmm6
     494:      	call	r15
     497:      	movlps	qword ptr [rdi - 0x1c], xmm7
     49b:      	movss	dword ptr [rdi - 0x14], xmm9
     4a1:      	movss	dword ptr [rdi - 0x10], xmm0
     4a6:      	movss	xmm9, dword ptr [rbx + 0x138]
     4af:      	movss	xmm6, dword ptr [rbx + 0x3c]
     4b4:      	mulss	xmm6, xmm8
     4b9:      	movsd	xmm10, qword ptr [rbx + 0x130]
     4c2:      	movaps	xmm0, xmm6
     4c5:      	call	r14
     4c8:      	movaps	xmm7, xmm0
     4cb:      	mulss	xmm9, xmm0
     4d0:      	unpcklps	xmm7, xmm0              # xmm7 = xmm7[0],xmm0[0],xmm7[1],xmm0[1]
     4d3:      	mulps	xmm7, xmm10
     4d7:      	movaps	xmm0, xmm6
     4da:      	call	r15
     4dd:      	movlps	qword ptr [rdi - 0xc], xmm7
     4e1:      	movss	dword ptr [rdi - 0x4], xmm9
     4e7:      	movss	dword ptr [rdi], xmm0
     4eb:      	add	rbx, 0x140
     4f2:      	add	rdi, 0x100
     4f9:      	dec	rsi
     4fc:      	jne	0x60 <mag_axis_angle_Quatf16_independent+0x60>
     502:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     507:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
     50c:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     512:      	movaps	xmm9, xmmword ptr [rsp + 0x50]
     518:      	movaps	xmm10, xmmword ptr [rsp + 0x60]
     51e:      	add	rsp, 0x70
     522:      	pop	rbx
     523:      	pop	rdi
     524:      	pop	rsi
     525:      	pop	r14
     527:      	pop	r15
     529:      	ret

0000000000000000 <dex_normalizex_Quatf16_independent>:
       0:      	sub	rsp, 0x158
       7:      	movaps	xmmword ptr [rsp + 0x140], xmm15
      10:      	movaps	xmmword ptr [rsp + 0x130], xmm14
      19:      	movaps	xmmword ptr [rsp + 0x120], xmm13
      22:      	movaps	xmmword ptr [rsp + 0x110], xmm12
      2b:      	movaps	xmmword ptr [rsp + 0x100], xmm11
      34:      	movaps	xmmword ptr [rsp + 0xf0], xmm10
      3d:      	movaps	xmmword ptr [rsp + 0xe0], xmm9
      46:      	movaps	xmmword ptr [rsp + 0xd0], xmm8
      4f:      	movaps	xmmword ptr [rsp + 0xc0], xmm7
      57:      	movaps	xmmword ptr [rsp + 0xb0], xmm6
      5f:      	test	r8, r8
      62:      	je	0x30e <dex_normalizex_Quatf16_independent+0x30e>
      68:      	mov	eax, 0xf0
      6d:      	nop	dword ptr [rax]
      70:      	movaps	xmm11, xmmword ptr [rcx + rax - 0xe0]
      79:      	movaps	xmmword ptr [rsp + 0x30], xmm11
      7f:      	movaps	xmm12, xmmword ptr [rcx + rax - 0xd0]
      88:      	movaps	xmm15, xmmword ptr [rcx + rax - 0xc0]
      91:      	movaps	xmm5, xmmword ptr [rcx + rax - 0xa0]
      99:      	movaps	xmmword ptr [rsp + 0x50], xmm5
      9e:      	movaps	xmm8, xmmword ptr [rcx + rax - 0x90]
      a7:      	movaps	xmmword ptr [rsp + 0x80], xmm8
      b0:      	movaps	xmm2, xmmword ptr [rcx + rax - 0x80]
      b5:      	movaps	xmmword ptr [rsp + 0x70], xmm2
      ba:      	movaps	xmm6, xmmword ptr [rcx + rax - 0x60]
      bf:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      c4:      	movaps	xmm9, xmmword ptr [rcx + rax - 0x50]
      ca:      	movaps	xmmword ptr [rsp + 0x40], xmm9
      d0:      	movaps	xmm3, xmmword ptr [rcx + rax - 0x40]
      d5:      	movaps	xmmword ptr [rsp + 0x60], xmm3
      da:      	movaps	xmm7, xmmword ptr [rcx + rax - 0x20]
      df:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      e4:      	movaps	xmm0, xmmword ptr [rcx + rax - 0x10]
      e9:      	movaps	xmmword ptr [rsp + 0xa0], xmm0
      f1:      	movaps	xmm1, xmmword ptr [rcx + rax]
      f5:      	movaps	xmmword ptr [rsp + 0x90], xmm1
      fd:      	mulps	xmm1, xmm1
     100:      	mulps	xmm0, xmm0
     103:      	mulps	xmm2, xmm2
     106:      	movaps	xmm14, xmm15
     10a:      	mulps	xmm14, xmm15
     10e:      	addps	xmm14, xmm2
     112:      	movaps	xmm2, xmm3
     115:      	mulps	xmm2, xmm3
     118:      	addps	xmm14, xmm2
     11c:      	movaps	xmm2, xmm8
     120:      	mulps	xmm2, xmm8
     124:      	addps	xmm14, xmm1
     128:      	movaps	xmm4, xmm12
     12c:      	movaps	xmm8, xmm12
     130:      	mulps	xmm4, xmm12
     134:      	addps	xmm4, xmm2
     137:      	movaps	xmm1, xmm9
     13b:      	mulps	xmm1, xmm9
     13f:      	addps	xmm4, xmm1
     142:      	movaps	xmm1, xmm5
     145:      	mulps	xmm1, xmm5
     148:      	addps	xmm4, xmm0
     14b:      	movaps	xmm5, xmm11
     14f:      	mulps	xmm5, xmm11
     153:      	addps	xmm5, xmm1
     156:      	movaps	xmm0, xmm6
     159:      	mulps	xmm0, xmm6
     15c:      	addps	xmm5, xmm0
     15f:      	movaps	xmm0, xmm7
     162:      	mulps	xmm0, xmm7
     165:      	addps	xmm5, xmm0
     168:      	movaps	xmm13, xmmword ptr [rcx + rax - 0xb0]
     171:      	movaps	xmm1, xmm13
     175:      	mulps	xmm1, xmm13
     179:      	movaps	xmm11, xmmword ptr [rcx + rax - 0xf0]
     182:      	movaps	xmm2, xmm11
     186:      	mulps	xmm2, xmm11
     18a:      	addps	xmm2, xmm1
     18d:      	movaps	xmm12, xmmword ptr [rcx + rax - 0x70]
     193:      	movaps	xmm6, xmm12
     197:      	mulps	xmm6, xmm12
     19b:      	addps	xmm2, xmm6
     19e:      	movaps	xmm6, xmmword ptr [rcx + rax - 0x30]
     1a3:      	movaps	xmmword ptr [rsp], xmm6
     1a7:      	mulps	xmm6, xmm6
     1aa:      	addps	xmm2, xmm6
     1ad:      	sqrtps	xmm6, xmm14
     1b1:      	movaps	xmm1, xmmword ptr [rip] # 0x1b8 <dex_normalizex_Quatf16_independent+0x1b8>
		00000000000001b4:  IMAGE_REL_AMD64_REL32	__xmm@3f8000003f8000003f8000003f800000
     1b8:      	movaps	xmm0, xmm1
     1bb:      	divps	xmm0, xmm6
     1be:      	xorps	xmm7, xmm7
     1c1:      	cmpeqps	xmm14, xmm7
     1c6:      	movaps	xmm3, xmmword ptr [rip] # 0x1cd <dex_normalizex_Quatf16_independent+0x1cd>
		00000000000001c9:  IMAGE_REL_AMD64_REL32	__xmm@4b0000004b0000004b0000004b000000
     1cd:      	movaps	xmm6, xmm3
     1d0:      	andps	xmm6, xmm14
     1d4:      	andnps	xmm14, xmm0
     1d8:      	orps	xmm14, xmm6
     1dc:      	sqrtps	xmm0, xmm4
     1df:      	movaps	xmm6, xmm1
     1e2:      	divps	xmm6, xmm0
     1e5:      	cmpeqps	xmm4, xmm7
     1e9:      	movaps	xmm0, xmm3
     1ec:      	andps	xmm0, xmm4
     1ef:      	andnps	xmm4, xmm6
     1f2:      	orps	xmm4, xmm0
     1f5:      	sqrtps	xmm0, xmm5
     1f8:      	movaps	xmm6, xmm1
     1fb:      	divps	xmm6, xmm0
     1fe:      	cmpeqps	xmm5, xmm7
     202:      	movaps	xmm0, xmm3
     205:      	andps	xmm0, xmm5
     208:      	andnps	xmm5, xmm6
     20b:      	orps	xmm5, xmm0
     20e:      	sqrtps	xmm0, xmm2
     211:      	divps	xmm1, xmm0
     214:      	cmpeqps	xmm2, xmm7
     218:      	andps	xmm3, xmm2
     21b:      	andnps	xmm2, xmm1
     21e:      	orps	xmm2, xmm3
     221:      	mulps	xmm15, xmm14
     225:      	movaps	xmm10, xmmword ptr [rsp + 0x70]
     22b:      	mulps	xmm10, xmm14
     22f:      	movaps	xmm9, xmmword ptr [rsp + 0x60]
     235:      	mulps	xmm9, xmm14
     239:      	mulps	xmm14, xmmword ptr [rsp + 0x90]
     242:      	movaps	xmm3, xmm8
     246:      	mulps	xmm3, xmm4
     249:      	movaps	xmm7, xmmword ptr [rsp + 0x80]
     251:      	mulps	xmm7, xmm4
     254:      	movaps	xmm8, xmmword ptr [rsp + 0x40]
     25a:      	mulps	xmm8, xmm4
     25e:      	mulps	xmm4, xmmword ptr [rsp + 0xa0]
     266:      	movaps	xmm0, xmmword ptr [rsp + 0x30]
     26b:      	mulps	xmm0, xmm5
     26e:      	movaps	xmm1, xmmword ptr [rsp + 0x50]
     273:      	mulps	xmm1, xmm5
     276:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
     27b:      	mulps	xmm6, xmm5
     27e:      	mulps	xmm5, xmmword ptr [rsp + 0x10]
     283:      	mulps	xmm11, xmm2
     287:      	mulps	xmm13, xmm2
     28b:      	mulps	xmm12, xmm2
     28f:      	mulps	xmm2, xmmword ptr [rsp]
     293:      	movaps	xmmword ptr [rdx + rax - 0xf0], xmm11
     29c:      	movaps	xmmword ptr [rdx + rax - 0xe0], xmm0
     2a4:      	movaps	xmmword ptr [rdx + rax - 0xd0], xmm3
     2ac:      	movaps	xmmword ptr [rdx + rax - 0xc0], xmm15
     2b5:      	movaps	xmmword ptr [rdx + rax - 0xb0], xmm13
     2be:      	movaps	xmmword ptr [rdx + rax - 0xa0], xmm1
     2c6:      	movaps	xmmword ptr [rdx + rax - 0x90], xmm7
     2ce:      	movaps	xmmword ptr [rdx + rax - 0x80], xmm10
     2d4:      	movaps	xmmword ptr [rdx + rax - 0x70], xmm12
     2da:      	movaps	xmmword ptr [rdx + rax - 0x60], xmm6
     2df:      	movaps	xmmword ptr [rdx + rax - 0x50], xmm8
     2e5:      	movaps	xmmword ptr [rdx + rax - 0x40], xmm9
     2eb:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm2
     2f0:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm5
     2f5:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm4
     2fa:      	movaps	xmmword ptr [rdx + rax], xmm14
     2ff:      	add	rax, 0x100
     305:      	dec	r8
     308:      	jne	0x70 <dex_normalizex_Quatf16_independent+0x70>
     30e:      	movaps	xmm6, xmmword ptr [rsp + 0xb0]
     316:      	movaps	xmm7, xmmword ptr [rsp + 0xc0]
     31e:      	movaps	xmm8, xmmword ptr [rsp + 0xd0]
     327:      	movaps	xmm9, xmmword ptr [rsp + 0xe0]
     330:      	movaps	xmm10, xmmword ptr [rsp + 0xf0]
     339:      	movaps	xmm11, xmmword ptr [rsp + 0x100]
     342:      	movaps	xmm12, xmmword ptr [rsp + 0x110]
     34b:      	movaps	xmm13, xmmword ptr [rsp + 0x120]
     354:      	movaps	xmm14, xmmword ptr [rsp + 0x130]
     35d:      	movaps	xmm15, xmmword ptr [rsp + 0x140]
     366:      	add	rsp, 0x158
     36d:      	ret

0000000000000000 <mag_normalizex_Quatf16_independent>:
       0:      	sub	rsp, 0x28
       4:      	movaps	xmmword ptr [rsp + 0x10], xmm7
       9:      	movaps	xmmword ptr [rsp], xmm6
       d:      	test	r8, r8
      10:      	je	0x92b <mag_normalizex_Quatf16_independent+0x92b>
      16:      	mov	rax, r8
      19:      	shl	rax, 0x8
      1d:      	lea	r9, [rdx + rax]
      21:      	add	rax, rcx
      24:      	cmp	rdx, rax
      27:      	setb	r10b
      2b:      	cmp	rcx, r9
      2e:      	setb	al
      31:      	and	al, r10b
      34:      	mov	r9d, 0xf0
      3a:      	jmp	0x448 <mag_normalizex_Quatf16_independent+0x448>
      3f:      	nop
      40:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xf0]
      49:      	movaps	xmm1, xmm0
      4c:      	mulps	xmm1, xmm0
      4f:      	movaps	xmm2, xmm1
      52:      	movaps	xmm3, xmm1
      55:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      59:      	addss	xmm3, xmm1
      5d:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      61:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      64:      	addss	xmm3, xmm2
      68:      	addss	xmm3, xmm1
      6c:      	xorps	xmm1, xmm1
      6f:      	sqrtss	xmm1, xmm3
      73:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      77:      	divps	xmm0, xmm1
      7a:      	movups	xmmword ptr [rdx + r9 - 0xf0], xmm0
      83:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xe0]
      8c:      	movaps	xmm1, xmm0
      8f:      	mulps	xmm1, xmm0
      92:      	movaps	xmm2, xmm1
      95:      	movaps	xmm3, xmm1
      98:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      9c:      	addss	xmm3, xmm1
      a0:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      a4:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      a7:      	addss	xmm3, xmm2
      ab:      	addss	xmm3, xmm1
      af:      	xorps	xmm1, xmm1
      b2:      	sqrtss	xmm1, xmm3
      b6:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      ba:      	divps	xmm0, xmm1
      bd:      	movups	xmmword ptr [rdx + r9 - 0xe0], xmm0
      c6:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xd0]
      cf:      	movaps	xmm1, xmm0
      d2:      	mulps	xmm1, xmm0
      d5:      	movaps	xmm2, xmm1
      d8:      	movaps	xmm3, xmm1
      db:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      df:      	addss	xmm3, xmm1
      e3:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      e7:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      ea:      	addss	xmm3, xmm2
      ee:      	addss	xmm3, xmm1
      f2:      	xorps	xmm1, xmm1
      f5:      	sqrtss	xmm1, xmm3
      f9:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      fd:      	divps	xmm0, xmm1
     100:      	movups	xmmword ptr [rdx + r9 - 0xd0], xmm0
     109:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xc0]
     112:      	movaps	xmm1, xmm0
     115:      	mulps	xmm1, xmm0
     118:      	movaps	xmm2, xmm1
     11b:      	movaps	xmm3, xmm1
     11e:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     122:      	addss	xmm3, xmm1
     126:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     12a:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     12d:      	addss	xmm3, xmm2
     131:      	addss	xmm3, xmm1
     135:      	xorps	xmm1, xmm1
     138:      	sqrtss	xmm1, xmm3
     13c:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     140:      	divps	xmm0, xmm1
     143:      	movups	xmmword ptr [rdx + r9 - 0xc0], xmm0
     14c:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xb0]
     155:      	movaps	xmm1, xmm0
     158:      	mulps	xmm1, xmm0
     15b:      	movaps	xmm2, xmm1
     15e:      	movaps	xmm3, xmm1
     161:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     165:      	addss	xmm3, xmm1
     169:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     16d:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     170:      	addss	xmm3, xmm2
     174:      	addss	xmm3, xmm1
     178:      	xorps	xmm1, xmm1
     17b:      	sqrtss	xmm1, xmm3
     17f:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     183:      	divps	xmm0, xmm1
     186:      	movups	xmmword ptr [rdx + r9 - 0xb0], xmm0
     18f:      	movups	xmm0, xmmword ptr [rcx + r9 - 0xa0]
     198:      	movaps	xmm1, xmm0
     19b:      	mulps	xmm1, xmm0
     19e:      	movaps	xmm2, xmm1
     1a1:      	movaps	xmm3, xmm1
     1a4:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     1a8:      	addss	xmm3, xmm1
     1ac:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     1b0:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     1b3:      	addss	xmm3, xmm2
     1b7:      	addss	xmm3, xmm1
     1bb:      	xorps	xmm1, xmm1
     1be:      	sqrtss	xmm1, xmm3
     1c2:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     1c6:      	divps	xmm0, xmm1
     1c9:      	movups	xmmword ptr [rdx + r9 - 0xa0], xmm0
     1d2:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x90]
     1db:      	movaps	xmm1, xmm0
     1de:      	mulps	xmm1, xmm0
     1e1:      	movaps	xmm2, xmm1
     1e4:      	movaps	xmm3, xmm1
     1e7:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     1eb:      	addss	xmm3, xmm1
     1ef:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     1f3:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     1f6:      	addss	xmm3, xmm2
     1fa:      	addss	xmm3, xmm1
     1fe:      	xorps	xmm1, xmm1
     201:      	sqrtss	xmm1, xmm3
     205:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     209:      	divps	xmm0, xmm1
     20c:      	movups	xmmword ptr [rdx + r9 - 0x90], xmm0
     215:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x80]
     21b:      	movaps	xmm1, xmm0
     21e:      	mulps	xmm1, xmm0
     221:      	movaps	xmm2, xmm1
     224:      	movaps	xmm3, xmm1
     227:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     22b:      	addss	xmm3, xmm1
     22f:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     233:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     236:      	addss	xmm3, xmm2
     23a:      	addss	xmm3, xmm1
     23e:      	xorps	xmm1, xmm1
     241:      	sqrtss	xmm1, xmm3
     245:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     249:      	divps	xmm0, xmm1
     24c:      	movups	xmmword ptr [rdx + r9 - 0x80], xmm0
     252:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x70]
     258:      	movaps	xmm1, xmm0
     25b:      	mulps	xmm1, xmm0
     25e:      	movaps	xmm2, xmm1
     261:      	movaps	xmm3, xmm1
     264:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     268:      	addss	xmm3, xmm1
     26c:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     270:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     273:      	addss	xmm3, xmm2
     277:      	addss	xmm3, xmm1
     27b:      	xorps	xmm1, xmm1
     27e:      	sqrtss	xmm1, xmm3
     282:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     286:      	divps	xmm0, xmm1
     289:      	movups	xmmword ptr [rdx + r9 - 0x70], xmm0
     28f:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x60]
     295:      	movaps	xmm1, xmm0
     298:      	mulps	xmm1, xmm0
     29b:      	movaps	xmm2, xmm1
     29e:      	movaps	xmm3, xmm1
     2a1:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     2a5:      	addss	xmm3, xmm1
     2a9:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     2ad:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     2b0:      	addss	xmm3, xmm2
     2b4:      	addss	xmm3, xmm1
     2b8:      	xorps	xmm1, xmm1
     2bb:      	sqrtss	xmm1, xmm3
     2bf:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     2c3:      	divps	xmm0, xmm1
     2c6:      	movups	xmmword ptr [rdx + r9 - 0x60], xmm0
     2cc:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x50]
     2d2:      	movaps	xmm1, xmm0
     2d5:      	mulps	xmm1, xmm0
     2d8:      	movaps	xmm2, xmm1
     2db:      	movaps	xmm3, xmm1
     2de:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     2e2:      	addss	xmm3, xmm1
     2e6:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     2ea:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     2ed:      	addss	xmm3, xmm2
     2f1:      	addss	xmm3, xmm1
     2f5:      	xorps	xmm1, xmm1
     2f8:      	sqrtss	xmm1, xmm3
     2fc:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     300:      	divps	xmm0, xmm1
     303:      	movups	xmmword ptr [rdx + r9 - 0x50], xmm0
     309:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x40]
     30f:      	movaps	xmm1, xmm0
     312:      	mulps	xmm1, xmm0
     315:      	movaps	xmm2, xmm1
     318:      	movaps	xmm3, xmm1
     31b:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     31f:      	addss	xmm3, xmm1
     323:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     327:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     32a:      	addss	xmm3, xmm2
     32e:      	addss	xmm3, xmm1
     332:      	xorps	xmm1, xmm1
     335:      	sqrtss	xmm1, xmm3
     339:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     33d:      	divps	xmm0, xmm1
     340:      	movups	xmmword ptr [rdx + r9 - 0x40], xmm0
     346:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x30]
     34c:      	movaps	xmm1, xmm0
     34f:      	mulps	xmm1, xmm0
     352:      	movaps	xmm2, xmm1
     355:      	movaps	xmm3, xmm1
     358:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     35c:      	addss	xmm3, xmm1
     360:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     364:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     367:      	addss	xmm3, xmm2
     36b:      	addss	xmm3, xmm1
     36f:      	xorps	xmm1, xmm1
     372:      	sqrtss	xmm1, xmm3
     376:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     37a:      	divps	xmm0, xmm1
     37d:      	movups	xmmword ptr [rdx + r9 - 0x30], xmm0
     383:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x20]
     389:      	movaps	xmm1, xmm0
     38c:      	mulps	xmm1, xmm0
     38f:      	movaps	xmm2, xmm1
     392:      	movaps	xmm3, xmm1
     395:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     399:      	addss	xmm3, xmm1
     39d:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     3a1:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     3a4:      	addss	xmm3, xmm2
     3a8:      	addss	xmm3, xmm1
     3ac:      	xorps	xmm1, xmm1
     3af:      	sqrtss	xmm1, xmm3
     3b3:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     3b7:      	divps	xmm0, xmm1
     3ba:      	movups	xmmword ptr [rdx + r9 - 0x20], xmm0
     3c0:      	movups	xmm0, xmmword ptr [rcx + r9 - 0x10]
     3c6:      	movaps	xmm1, xmm0
     3c9:      	mulps	xmm1, xmm0
     3cc:      	movaps	xmm2, xmm1
     3cf:      	movaps	xmm3, xmm1
     3d2:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     3d6:      	addss	xmm3, xmm1
     3da:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     3de:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     3e1:      	addss	xmm3, xmm2
     3e5:      	addss	xmm3, xmm1
     3e9:      	xorps	xmm1, xmm1
     3ec:      	sqrtss	xmm1, xmm3
     3f0:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     3f4:      	divps	xmm0, xmm1
     3f7:      	movups	xmmword ptr [rdx + r9 - 0x10], xmm0
     3fd:      	movups	xmm0, xmmword ptr [rcx + r9]
     402:      	movaps	xmm1, xmm0
     405:      	mulps	xmm1, xmm0
     408:      	movaps	xmm2, xmm1
     40b:      	movaps	xmm3, xmm1
     40e:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     412:      	addss	xmm3, xmm1
     416:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     41a:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     41d:      	addss	xmm3, xmm2
     421:      	addss	xmm3, xmm1
     425:      	xorps	xmm1, xmm1
     428:      	sqrtss	xmm1, xmm3
     42c:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     430:      	divps	xmm0, xmm1
     433:      	movups	xmmword ptr [rdx + r9], xmm0
     438:      	add	r9, 0x100
     43f:      	dec	r8
     442:      	je	0x92b <mag_normalizex_Quatf16_independent+0x92b>
     448:      	test	al, al
     44a:      	jne	0x40 <mag_normalizex_Quatf16_independent+0x40>
     450:      	movss	xmm0, dword ptr [rcx + r9 - 0xc0]
     45a:      	movss	xmm1, dword ptr [rcx + r9 - 0xd0]
     464:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     467:      	movss	xmm2, dword ptr [rcx + r9 - 0xe0]
     471:      	movss	xmm0, dword ptr [rcx + r9 - 0xf0]
     47b:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     47e:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     481:      	movss	xmm1, dword ptr [rcx + r9 - 0xec]
     48b:      	movss	xmm2, dword ptr [rcx + r9 - 0xe8]
     495:      	movss	xmm3, dword ptr [rcx + r9 - 0xe4]
     49f:      	movss	xmm4, dword ptr [rcx + r9 - 0xbc]
     4a9:      	movss	xmm5, dword ptr [rcx + r9 - 0xcc]
     4b3:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     4b6:      	movss	xmm4, dword ptr [rcx + r9 - 0xdc]
     4c0:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     4c3:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     4c6:      	movss	xmm4, dword ptr [rcx + r9 - 0xb8]
     4d0:      	movss	xmm5, dword ptr [rcx + r9 - 0xc8]
     4da:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     4dd:      	movss	xmm4, dword ptr [rcx + r9 - 0xd8]
     4e7:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     4ea:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     4ed:      	movss	xmm4, dword ptr [rcx + r9 - 0xb4]
     4f7:      	movss	xmm5, dword ptr [rcx + r9 - 0xc4]
     501:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     504:      	movss	xmm4, dword ptr [rcx + r9 - 0xd4]
     50e:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     511:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     514:      	movaps	xmm4, xmm0
     517:      	mulps	xmm4, xmm0
     51a:      	movaps	xmm5, xmm1
     51d:      	mulps	xmm5, xmm1
     520:      	addps	xmm5, xmm4
     523:      	movaps	xmm4, xmm2
     526:      	mulps	xmm4, xmm2
     529:      	addps	xmm4, xmm5
     52c:      	movaps	xmm5, xmm3
     52f:      	mulps	xmm5, xmm3
     532:      	addps	xmm5, xmm4
     535:      	sqrtps	xmm4, xmm5
     538:      	divps	xmm1, xmm4
     53b:      	divps	xmm0, xmm4
     53e:      	divps	xmm2, xmm4
     541:      	divps	xmm3, xmm4
     544:      	movaps	xmm4, xmm3
     547:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     54a:      	movaps	xmm5, xmm0
     54d:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     550:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     554:      	movaps	xmm4, xmm2
     557:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     55a:      	movaps	xmm6, xmm1
     55d:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     561:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     565:      	movaps	xmm4, xmm3
     568:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     56c:      	movaps	xmm7, xmm0
     56f:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     572:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     576:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     579:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     57d:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     581:      	movups	xmmword ptr [rdx + r9 - 0xc0], xmm1
     58a:      	movups	xmmword ptr [rdx + r9 - 0xd0], xmm7
     593:      	movups	xmmword ptr [rdx + r9 - 0xe0], xmm6
     59c:      	movups	xmmword ptr [rdx + r9 - 0xf0], xmm5
     5a5:      	movss	xmm0, dword ptr [rcx + r9 - 0x80]
     5ac:      	movss	xmm1, dword ptr [rcx + r9 - 0x90]
     5b6:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     5b9:      	movss	xmm2, dword ptr [rcx + r9 - 0xa0]
     5c3:      	movss	xmm0, dword ptr [rcx + r9 - 0xb0]
     5cd:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     5d0:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     5d3:      	movss	xmm1, dword ptr [rcx + r9 - 0xac]
     5dd:      	movss	xmm2, dword ptr [rcx + r9 - 0xa8]
     5e7:      	movss	xmm3, dword ptr [rcx + r9 - 0xa4]
     5f1:      	movss	xmm4, dword ptr [rcx + r9 - 0x7c]
     5f8:      	movss	xmm5, dword ptr [rcx + r9 - 0x8c]
     602:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     605:      	movss	xmm4, dword ptr [rcx + r9 - 0x9c]
     60f:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     612:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     615:      	movss	xmm4, dword ptr [rcx + r9 - 0x78]
     61c:      	movss	xmm5, dword ptr [rcx + r9 - 0x88]
     626:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     629:      	movss	xmm4, dword ptr [rcx + r9 - 0x98]
     633:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     636:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     639:      	movss	xmm4, dword ptr [rcx + r9 - 0x74]
     640:      	movss	xmm5, dword ptr [rcx + r9 - 0x84]
     64a:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     64d:      	movss	xmm4, dword ptr [rcx + r9 - 0x94]
     657:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     65a:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     65d:      	movaps	xmm4, xmm0
     660:      	mulps	xmm4, xmm0
     663:      	movaps	xmm5, xmm1
     666:      	mulps	xmm5, xmm1
     669:      	addps	xmm5, xmm4
     66c:      	movaps	xmm4, xmm2
     66f:      	mulps	xmm4, xmm2
     672:      	addps	xmm4, xmm5
     675:      	movaps	xmm5, xmm3
     678:      	mulps	xmm5, xmm3
     67b:      	addps	xmm5, xmm4
     67e:      	sqrtps	xmm4, xmm5
     681:      	divps	xmm1, xmm4
     684:      	divps	xmm0, xmm4
     687:      	divps	xmm2, xmm4
     68a:      	divps	xmm3, xmm4
     68d:      	movaps	xmm4, xmm3
     690:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     693:      	movaps	xmm5, xmm0
     696:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     699:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     69d:      	movaps	xmm4, xmm2
     6a0:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     6a3:      	movaps	xmm6, xmm1
     6a6:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     6aa:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     6ae:      	movaps	xmm4, xmm3
     6b1:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     6b5:      	movaps	xmm7, xmm0
     6b8:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     6bb:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     6bf:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     6c2:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     6c6:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     6ca:      	movups	xmmword ptr [rdx + r9 - 0x80], xmm1
     6d0:      	movups	xmmword ptr [rdx + r9 - 0x90], xmm7
     6d9:      	movups	xmmword ptr [rdx + r9 - 0xa0], xmm6
     6e2:      	movups	xmmword ptr [rdx + r9 - 0xb0], xmm5
     6eb:      	movss	xmm0, dword ptr [rcx + r9 - 0x40]
     6f2:      	movss	xmm1, dword ptr [rcx + r9 - 0x50]
     6f9:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     6fc:      	movss	xmm2, dword ptr [rcx + r9 - 0x60]
     703:      	movss	xmm0, dword ptr [rcx + r9 - 0x70]
     70a:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     70d:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     710:      	movss	xmm1, dword ptr [rcx + r9 - 0x6c]
     717:      	movss	xmm2, dword ptr [rcx + r9 - 0x68]
     71e:      	movss	xmm3, dword ptr [rcx + r9 - 0x64]
     725:      	movss	xmm4, dword ptr [rcx + r9 - 0x3c]
     72c:      	movss	xmm5, dword ptr [rcx + r9 - 0x4c]
     733:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     736:      	movss	xmm4, dword ptr [rcx + r9 - 0x5c]
     73d:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     740:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     743:      	movss	xmm4, dword ptr [rcx + r9 - 0x38]
     74a:      	movss	xmm5, dword ptr [rcx + r9 - 0x48]
     751:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     754:      	movss	xmm4, dword ptr [rcx + r9 - 0x58]
     75b:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     75e:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     761:      	movss	xmm4, dword ptr [rcx + r9 - 0x34]
     768:      	movss	xmm5, dword ptr [rcx + r9 - 0x44]
     76f:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     772:      	movss	xmm4, dword ptr [rcx + r9 - 0x54]
     779:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     77c:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     77f:      	movaps	xmm4, xmm0
     782:      	mulps	xmm4, xmm0
     785:      	movaps	xmm5, xmm1
     788:      	mulps	xmm5, xmm1
     78b:      	addps	xmm5, xmm4
     78e:      	movaps	xmm4, xmm2
     791:      	mulps	xmm4, xmm2
     794:      	addps	xmm4, xmm5
     797:      	movaps	xmm5, xmm3
     79a:      	mulps	xmm5, xmm3
     79d:      	addps	xmm5, xmm4
     7a0:      	sqrtps	xmm4, xmm5
     7a3:      	divps	xmm1, xmm4
     7a6:      	divps	xmm0, xmm4
     7a9:      	divps	xmm2, xmm4
     7ac:      	divps	xmm3, xmm4
     7af:      	movaps	xmm4, xmm3
     7b2:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     7b5:      	movaps	xmm5, xmm0
     7b8:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     7bb:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     7bf:      	movaps	xmm4, xmm2
     7c2:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     7c5:      	movaps	xmm6, xmm1
     7c8:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     7cc:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     7d0:      	movaps	xmm4, xmm3
     7d3:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     7d7:      	movaps	xmm7, xmm0
     7da:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     7dd:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     7e1:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     7e4:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     7e8:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     7ec:      	movups	xmmword ptr [rdx + r9 - 0x40], xmm1
     7f2:      	movups	xmmword ptr [rdx + r9 - 0x50], xmm7
     7f8:      	movups	xmmword ptr [rdx + r9 - 0x60], xmm6
     7fe:      	movups	xmmword ptr [rdx + r9 - 0x70], xmm5
     804:      	movss	xmm0, dword ptr [rcx + r9]
     80a:      	movss	xmm1, dword ptr [rcx + r9 - 0x10]
     811:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     814:      	movss	xmm2, dword ptr [rcx + r9 - 0x20]
     81b:      	movss	xmm0, dword ptr [rcx + r9 - 0x30]
     822:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     825:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     828:      	movss	xmm1, dword ptr [rcx + r9 - 0x2c]
     82f:      	movss	xmm2, dword ptr [rcx + r9 - 0x28]
     836:      	movss	xmm3, dword ptr [rcx + r9 - 0x24]
     83d:      	movss	xmm4, dword ptr [rcx + r9 + 0x4]
     844:      	movss	xmm5, dword ptr [rcx + r9 - 0xc]
     84b:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     84e:      	movss	xmm4, dword ptr [rcx + r9 - 0x1c]
     855:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     858:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     85b:      	movss	xmm4, dword ptr [rcx + r9 + 0x8]
     862:      	movss	xmm5, dword ptr [rcx + r9 - 0x8]
     869:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     86c:      	movss	xmm4, dword ptr [rcx + r9 - 0x18]
     873:      	unpcklps	xmm2, xmm4              # xmm2 = xmm2[0],xmm4[0],xmm2[1],xmm4[1]
     876:      	movlhps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0]
     879:      	movss	xmm4, dword ptr [rcx + r9 + 0xc]
     880:      	movss	xmm5, dword ptr [rcx + r9 - 0x4]
     887:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     88a:      	movss	xmm4, dword ptr [rcx + r9 - 0x14]
     891:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     894:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     897:      	movaps	xmm4, xmm0
     89a:      	mulps	xmm4, xmm0
     89d:      	movaps	xmm5, xmm1
     8a0:      	mulps	xmm5, xmm1
     8a3:      	addps	xmm5, xmm4
     8a6:      	movaps	xmm4, xmm2
     8a9:      	mulps	xmm4, xmm2
     8ac:      	addps	xmm4, xmm5
     8af:      	movaps	xmm5, xmm3
     8b2:      	mulps	xmm5, xmm3
     8b5:      	addps	xmm5, xmm4
     8b8:      	sqrtps	xmm4, xmm5
     8bb:      	divps	xmm1, xmm4
     8be:      	divps	xmm0, xmm4
     8c1:      	divps	xmm2, xmm4
     8c4:      	divps	xmm3, xmm4
     8c7:      	movaps	xmm4, xmm3
     8ca:      	movlhps	xmm4, xmm2              # xmm4 = xmm4[0],xmm2[0]
     8cd:      	movaps	xmm5, xmm0
     8d0:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     8d3:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     8d7:      	movaps	xmm4, xmm2
     8da:      	unpcklps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0],xmm4[1],xmm3[1]
     8dd:      	movaps	xmm6, xmm1
     8e0:      	shufps	xmm6, xmm0, 0x11        # xmm6 = xmm6[1,0],xmm0[1,0]
     8e4:      	shufps	xmm6, xmm4, 0xe2        # xmm6 = xmm6[2,0],xmm4[2,3]
     8e8:      	movaps	xmm4, xmm3
     8eb:      	unpckhpd	xmm4, xmm2              # xmm4 = xmm4[1],xmm2[1]
     8ef:      	movaps	xmm7, xmm0
     8f2:      	unpckhps	xmm7, xmm1              # xmm7 = xmm7[2],xmm1[2],xmm7[3],xmm1[3]
     8f5:      	shufps	xmm7, xmm4, 0x24        # xmm7 = xmm7[0,1],xmm4[2,0]
     8f9:      	unpckhps	xmm2, xmm3              # xmm2 = xmm2[2],xmm3[2],xmm2[3],xmm3[3]
     8fc:      	shufps	xmm1, xmm0, 0x33        # xmm1 = xmm1[3,0],xmm0[3,0]
     900:      	shufps	xmm1, xmm2, 0xe2        # xmm1 = xmm1[2,0],xmm2[2,3]
     904:      	movups	xmmword ptr [rdx + r9], xmm1
     909:      	movups	xmmword ptr [rdx + r9 - 0x10], xmm7
     90f:      	movups	xmmword ptr [rdx + r9 - 0x20], xmm6
     915:      	movups	xmmword ptr [rdx + r9 - 0x30], xmm5
     91b:      	add	r9, 0x100
     922:      	dec	r8
     925:      	jne	0x448 <mag_normalizex_Quatf16_independent+0x448>
     92b:      	movaps	xmm6, xmmword ptr [rsp]
     92f:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
     934:      	add	rsp, 0x28
     938:      	ret

0000000000000000 <dex_normalizedx_Quatf4_independent>:
       0:      	sub	rsp, 0x48
       4:      	movaps	xmmword ptr [rsp + 0x30], xmm9
       a:      	movaps	xmmword ptr [rsp + 0x20], xmm8
      10:      	movaps	xmmword ptr [rsp + 0x10], xmm7
      15:      	movaps	xmmword ptr [rsp], xmm6
      19:      	test	r8, r8
      1c:      	je	0xbf <dex_normalizedx_Quatf4_independent+0xbf>
      22:      	mov	eax, 0x30
      27:      	xorps	xmm0, xmm0
      2a:      	movaps	xmm1, xmmword ptr [rip] # 0x31 <dex_normalizedx_Quatf4_independent+0x31>
		000000000000002d:  IMAGE_REL_AMD64_REL32	__xmm@34000000340000003400000034000000
      31:      	nop	word ptr cs:[rax + rax]
      40:      	movaps	xmm2, xmmword ptr [rcx + rax - 0x30]
      45:      	movaps	xmm3, xmmword ptr [rcx + rax - 0x20]
      4a:      	movaps	xmm4, xmmword ptr [rcx + rax - 0x10]
      4f:      	movaps	xmm5, xmmword ptr [rcx + rax]
      53:      	movaps	xmm6, xmm5
      56:      	mulps	xmm6, xmm5
      59:      	movaps	xmm7, xmm4
      5c:      	mulps	xmm7, xmm4
      5f:      	movaps	xmm8, xmm3
      63:      	mulps	xmm8, xmm3
      67:      	movaps	xmm9, xmm2
      6b:      	mulps	xmm9, xmm2
      6f:      	addps	xmm9, xmm8
      73:      	addps	xmm9, xmm7
      77:      	addps	xmm9, xmm6
      7b:      	sqrtps	xmm6, xmm9
      7f:      	cmpeqps	xmm9, xmm0
      84:      	movaps	xmm7, xmm9
      88:      	andnps	xmm7, xmm6
      8b:      	andps	xmm9, xmm1
      8f:      	orps	xmm9, xmm7
      93:      	divps	xmm2, xmm9
      97:      	divps	xmm3, xmm9
      9b:      	divps	xmm4, xmm9
      9f:      	divps	xmm5, xmm9
      a3:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm2
      a8:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm3
      ad:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm4
      b2:      	movaps	xmmword ptr [rdx + rax], xmm5
      b6:      	add	rax, 0x40
      ba:      	dec	r8
      bd:      	jne	0x40 <dex_normalizedx_Quatf4_independent+0x40>
      bf:      	movaps	xmm6, xmmword ptr [rsp]
      c3:      	movaps	xmm7, xmmword ptr [rsp + 0x10]
      c8:      	movaps	xmm8, xmmword ptr [rsp + 0x20]
      ce:      	movaps	xmm9, xmmword ptr [rsp + 0x30]
      d4:      	add	rsp, 0x48
      d8:      	ret

0000000000000000 <mag_normalizedx_Quatf4_independent>:
       0:      	sub	rsp, 0x18
       4:      	movaps	xmmword ptr [rsp], xmm6
       8:      	test	r8, r8
       b:      	je	0x147 <mag_normalizedx_Quatf4_independent+0x147>
      11:      	cmp	r8, 0x4
      15:      	jb	0x3b <mag_normalizedx_Quatf4_independent+0x3b>
      17:      	mov	rax, r8
      1a:      	shl	rax, 0x6
      1e:      	lea	r9, [rdx + rax]
      22:      	add	rax, rcx
      25:      	cmp	rdx, rax
      28:      	setb	al
      2b:      	cmp	rcx, r9
      2e:      	setb	r9b
      32:      	test	al, r9b
      35:      	je	0x150 <mag_normalizedx_Quatf4_independent+0x150>
      3b:      	xor	eax, eax
      3d:      	sub	r8, rax
      40:      	shl	rax, 0x6
      44:      	or	rax, 0x30
      48:      	nop	dword ptr [rax + rax]
      50:      	movups	xmm0, xmmword ptr [rcx + rax - 0x30]
      55:      	movaps	xmm1, xmm0
      58:      	mulps	xmm1, xmm0
      5b:      	movaps	xmm2, xmm1
      5e:      	movaps	xmm3, xmm1
      61:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      65:      	addss	xmm3, xmm1
      69:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      6d:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      70:      	addss	xmm3, xmm2
      74:      	addss	xmm3, xmm1
      78:      	xorps	xmm1, xmm1
      7b:      	sqrtss	xmm1, xmm3
      7f:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      83:      	divps	xmm0, xmm1
      86:      	movups	xmmword ptr [rdx + rax - 0x30], xmm0
      8b:      	movups	xmm0, xmmword ptr [rcx + rax - 0x20]
      90:      	movaps	xmm1, xmm0
      93:      	mulps	xmm1, xmm0
      96:      	movaps	xmm2, xmm1
      99:      	movaps	xmm3, xmm1
      9c:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      a0:      	addss	xmm3, xmm1
      a4:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      a8:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      ab:      	addss	xmm3, xmm2
      af:      	addss	xmm3, xmm1
      b3:      	xorps	xmm1, xmm1
      b6:      	sqrtss	xmm1, xmm3
      ba:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      be:      	divps	xmm0, xmm1
      c1:      	movups	xmmword ptr [rdx + rax - 0x20], xmm0
      c6:      	movups	xmm0, xmmword ptr [rcx + rax - 0x10]
      cb:      	movaps	xmm1, xmm0
      ce:      	mulps	xmm1, xmm0
      d1:      	movaps	xmm2, xmm1
      d4:      	movaps	xmm3, xmm1
      d7:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
      db:      	addss	xmm3, xmm1
      df:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
      e3:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
      e6:      	addss	xmm3, xmm2
      ea:      	addss	xmm3, xmm1
      ee:      	xorps	xmm1, xmm1
      f1:      	sqrtss	xmm1, xmm3
      f5:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
      f9:      	divps	xmm0, xmm1
      fc:      	movups	xmmword ptr [rdx + rax - 0x10], xmm0
     101:      	movups	xmm0, xmmword ptr [rcx + rax]
     105:      	movaps	xmm1, xmm0
     108:      	mulps	xmm1, xmm0
     10b:      	movaps	xmm2, xmm1
     10e:      	movaps	xmm3, xmm1
     111:      	shufps	xmm3, xmm1, 0x55        # xmm3 = xmm3[1,1],xmm1[1,1]
     115:      	addss	xmm3, xmm1
     119:      	shufps	xmm1, xmm1, 0xff        # xmm1 = xmm1[3,3,3,3]
     11d:      	movhlps	xmm2, xmm2              # xmm2 = xmm2[1,1]
     120:      	addss	xmm3, xmm2
     124:      	addss	xmm3, xmm1
     128:      	xorps	xmm1, xmm1
     12b:      	sqrtss	xmm1, xmm3
     12f:      	shufps	xmm1, xmm1, 0x0         # xmm1 = xmm1[0,0,0,0]
     133:      	divps	xmm0, xmm1
     136:      	movups	xmmword ptr [rdx + rax], xmm0
     13a:      	add	rax, 0x40
     13e:      	dec	r8
     141:      	jne	0x50 <mag_normalizedx_Quatf4_independent+0x50>
     147:      	movaps	xmm6, xmmword ptr [rsp]
     14b:      	add	rsp, 0x18
     14f:      	ret
     150:      	mov	rax, r8
     153:      	and	rax, -0x4
     157:      	lea	r9, [rcx + 0xfc]
     15e:      	xor	r10d, r10d
     161:      	mov	r11, rax
     164:      	nop	word ptr cs:[rax + rax]
     170:      	movss	xmm0, dword ptr [r9 + r10 - 0x3c]
     177:      	movss	xmm1, dword ptr [r9 + r10 - 0x7c]
     17e:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     181:      	movss	xmm2, dword ptr [r9 + r10 - 0xbc]
     18b:      	movss	xmm0, dword ptr [r9 + r10 - 0xfc]
     195:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     198:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     19b:      	movss	xmm1, dword ptr [r9 + r10 - 0xf8]
     1a5:      	movss	xmm3, dword ptr [r9 + r10 - 0xf4]
     1af:      	movss	xmm2, dword ptr [r9 + r10 - 0xf0]
     1b9:      	movss	xmm4, dword ptr [r9 + r10 - 0x38]
     1c0:      	movss	xmm5, dword ptr [r9 + r10 - 0x78]
     1c7:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     1ca:      	movss	xmm4, dword ptr [r9 + r10 - 0xb8]
     1d4:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     1d7:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     1da:      	movss	xmm4, dword ptr [r9 + r10 - 0x34]
     1e1:      	movss	xmm5, dword ptr [r9 + r10 - 0x74]
     1e8:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     1eb:      	movss	xmm4, dword ptr [r9 + r10 - 0xb4]
     1f5:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     1f8:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     1fb:      	movaps	xmm4, xmm0
     1fe:      	mulps	xmm4, xmm0
     201:      	movaps	xmm5, xmm1
     204:      	mulps	xmm5, xmm1
     207:      	addps	xmm5, xmm4
     20a:      	movaps	xmm4, xmm3
     20d:      	mulps	xmm4, xmm3
     210:      	addps	xmm4, xmm5
     213:      	movss	xmm5, dword ptr [r9 + r10 - 0x30]
     21a:      	movss	xmm6, dword ptr [r9 + r10 - 0x70]
     221:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     224:      	movss	xmm5, dword ptr [r9 + r10 - 0xb0]
     22e:      	unpcklps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0],xmm2[1],xmm5[1]
     231:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
     234:      	movaps	xmm5, xmm2
     237:      	mulps	xmm5, xmm2
     23a:      	addps	xmm5, xmm4
     23d:      	sqrtps	xmm4, xmm5
     240:      	divps	xmm0, xmm4
     243:      	divps	xmm1, xmm4
     246:      	divps	xmm3, xmm4
     249:      	divps	xmm2, xmm4
     24c:      	movaps	xmm4, xmm2
     24f:      	movlhps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0]
     252:      	movaps	xmm5, xmm0
     255:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     258:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     25c:      	movups	xmmword ptr [rdx + r10], xmm5
     261:      	movaps	xmm4, xmm1
     264:      	shufps	xmm4, xmm0, 0x11        # xmm4 = xmm4[1,0],xmm0[1,0]
     268:      	movaps	xmm5, xmm2
     26b:      	shufps	xmm5, xmm3, 0x11        # xmm5 = xmm5[1,0],xmm3[1,0]
     26f:      	shufps	xmm4, xmm5, 0x22        # xmm4 = xmm4[2,0],xmm5[2,0]
     273:      	movups	xmmword ptr [rdx + r10 + 0x40], xmm4
     279:      	movaps	xmm4, xmm0
     27c:      	unpckhps	xmm4, xmm1              # xmm4 = xmm4[2],xmm1[2],xmm4[3],xmm1[3]
     27f:      	movaps	xmm5, xmm3
     282:      	unpckhps	xmm5, xmm2              # xmm5 = xmm5[2],xmm2[2],xmm5[3],xmm2[3]
     285:      	movlhps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     288:      	movups	xmmword ptr [rdx + r10 + 0x80], xmm4
     291:      	shufps	xmm1, xmm0, 0xff        # xmm1 = xmm1[3,3],xmm0[3,3]
     295:      	shufps	xmm2, xmm3, 0xff        # xmm2 = xmm2[3,3],xmm3[3,3]
     299:      	shufps	xmm1, xmm2, 0x22        # xmm1 = xmm1[2,0],xmm2[2,0]
     29d:      	movups	xmmword ptr [rdx + r10 + 0xc0], xmm1
     2a6:      	movss	xmm0, dword ptr [r9 + r10 - 0x2c]
     2ad:      	movss	xmm1, dword ptr [r9 + r10 - 0x6c]
     2b4:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     2b7:      	movss	xmm2, dword ptr [r9 + r10 - 0xac]
     2c1:      	movss	xmm0, dword ptr [r9 + r10 - 0xec]
     2cb:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     2ce:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     2d1:      	movss	xmm1, dword ptr [r9 + r10 - 0xe8]
     2db:      	movss	xmm3, dword ptr [r9 + r10 - 0xe4]
     2e5:      	movss	xmm2, dword ptr [r9 + r10 - 0xe0]
     2ef:      	movss	xmm4, dword ptr [r9 + r10 - 0x28]
     2f6:      	movss	xmm5, dword ptr [r9 + r10 - 0x68]
     2fd:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     300:      	movss	xmm4, dword ptr [r9 + r10 - 0xa8]
     30a:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     30d:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     310:      	movss	xmm4, dword ptr [r9 + r10 - 0x24]
     317:      	movss	xmm5, dword ptr [r9 + r10 - 0x64]
     31e:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     321:      	movss	xmm4, dword ptr [r9 + r10 - 0xa4]
     32b:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     32e:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     331:      	movaps	xmm4, xmm0
     334:      	mulps	xmm4, xmm0
     337:      	movaps	xmm5, xmm1
     33a:      	mulps	xmm5, xmm1
     33d:      	addps	xmm5, xmm4
     340:      	movaps	xmm4, xmm3
     343:      	mulps	xmm4, xmm3
     346:      	addps	xmm4, xmm5
     349:      	movss	xmm5, dword ptr [r9 + r10 - 0x20]
     350:      	movss	xmm6, dword ptr [r9 + r10 - 0x60]
     357:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     35a:      	movss	xmm5, dword ptr [r9 + r10 - 0xa0]
     364:      	unpcklps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0],xmm2[1],xmm5[1]
     367:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
     36a:      	movaps	xmm5, xmm2
     36d:      	mulps	xmm5, xmm2
     370:      	addps	xmm5, xmm4
     373:      	sqrtps	xmm4, xmm5
     376:      	divps	xmm0, xmm4
     379:      	divps	xmm1, xmm4
     37c:      	divps	xmm3, xmm4
     37f:      	divps	xmm2, xmm4
     382:      	movaps	xmm4, xmm2
     385:      	movlhps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0]
     388:      	movaps	xmm5, xmm0
     38b:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     38e:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     392:      	movups	xmmword ptr [rdx + r10 + 0x10], xmm5
     398:      	movaps	xmm4, xmm1
     39b:      	shufps	xmm4, xmm0, 0x11        # xmm4 = xmm4[1,0],xmm0[1,0]
     39f:      	movaps	xmm5, xmm2
     3a2:      	shufps	xmm5, xmm3, 0x11        # xmm5 = xmm5[1,0],xmm3[1,0]
     3a6:      	shufps	xmm4, xmm5, 0x22        # xmm4 = xmm4[2,0],xmm5[2,0]
     3aa:      	movups	xmmword ptr [rdx + r10 + 0x50], xmm4
     3b0:      	movaps	xmm4, xmm0
     3b3:      	unpckhps	xmm4, xmm1              # xmm4 = xmm4[2],xmm1[2],xmm4[3],xmm1[3]
     3b6:      	movaps	xmm5, xmm3
     3b9:      	unpckhps	xmm5, xmm2              # xmm5 = xmm5[2],xmm2[2],xmm5[3],xmm2[3]
     3bc:      	movlhps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     3bf:      	movups	xmmword ptr [rdx + r10 + 0x90], xmm4
     3c8:      	shufps	xmm1, xmm0, 0xff        # xmm1 = xmm1[3,3],xmm0[3,3]
     3cc:      	shufps	xmm2, xmm3, 0xff        # xmm2 = xmm2[3,3],xmm3[3,3]
     3d0:      	shufps	xmm1, xmm2, 0x22        # xmm1 = xmm1[2,0],xmm2[2,0]
     3d4:      	movups	xmmword ptr [rdx + r10 + 0xd0], xmm1
     3dd:      	movss	xmm0, dword ptr [r9 + r10 - 0x1c]
     3e4:      	movss	xmm1, dword ptr [r9 + r10 - 0x5c]
     3eb:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     3ee:      	movss	xmm2, dword ptr [r9 + r10 - 0x9c]
     3f8:      	movss	xmm0, dword ptr [r9 + r10 - 0xdc]
     402:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     405:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     408:      	movss	xmm1, dword ptr [r9 + r10 - 0xd8]
     412:      	movss	xmm3, dword ptr [r9 + r10 - 0xd4]
     41c:      	movss	xmm2, dword ptr [r9 + r10 - 0xd0]
     426:      	movss	xmm4, dword ptr [r9 + r10 - 0x18]
     42d:      	movss	xmm5, dword ptr [r9 + r10 - 0x58]
     434:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     437:      	movss	xmm4, dword ptr [r9 + r10 - 0x98]
     441:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     444:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     447:      	movss	xmm4, dword ptr [r9 + r10 - 0x14]
     44e:      	movss	xmm5, dword ptr [r9 + r10 - 0x54]
     455:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     458:      	movss	xmm4, dword ptr [r9 + r10 - 0x94]
     462:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     465:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     468:      	movaps	xmm4, xmm0
     46b:      	mulps	xmm4, xmm0
     46e:      	movaps	xmm5, xmm1
     471:      	mulps	xmm5, xmm1
     474:      	addps	xmm5, xmm4
     477:      	movaps	xmm4, xmm3
     47a:      	mulps	xmm4, xmm3
     47d:      	addps	xmm4, xmm5
     480:      	movss	xmm5, dword ptr [r9 + r10 - 0x10]
     487:      	movss	xmm6, dword ptr [r9 + r10 - 0x50]
     48e:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     491:      	movss	xmm5, dword ptr [r9 + r10 - 0x90]
     49b:      	unpcklps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0],xmm2[1],xmm5[1]
     49e:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
     4a1:      	movaps	xmm5, xmm2
     4a4:      	mulps	xmm5, xmm2
     4a7:      	addps	xmm5, xmm4
     4aa:      	sqrtps	xmm4, xmm5
     4ad:      	divps	xmm0, xmm4
     4b0:      	divps	xmm1, xmm4
     4b3:      	divps	xmm3, xmm4
     4b6:      	divps	xmm2, xmm4
     4b9:      	movaps	xmm4, xmm2
     4bc:      	movlhps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0]
     4bf:      	movaps	xmm5, xmm0
     4c2:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     4c5:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     4c9:      	movups	xmmword ptr [rdx + r10 + 0x20], xmm5
     4cf:      	movaps	xmm4, xmm1
     4d2:      	shufps	xmm4, xmm0, 0x11        # xmm4 = xmm4[1,0],xmm0[1,0]
     4d6:      	movaps	xmm5, xmm2
     4d9:      	shufps	xmm5, xmm3, 0x11        # xmm5 = xmm5[1,0],xmm3[1,0]
     4dd:      	shufps	xmm4, xmm5, 0x22        # xmm4 = xmm4[2,0],xmm5[2,0]
     4e1:      	movups	xmmword ptr [rdx + r10 + 0x60], xmm4
     4e7:      	movaps	xmm4, xmm0
     4ea:      	unpckhps	xmm4, xmm1              # xmm4 = xmm4[2],xmm1[2],xmm4[3],xmm1[3]
     4ed:      	movaps	xmm5, xmm3
     4f0:      	unpckhps	xmm5, xmm2              # xmm5 = xmm5[2],xmm2[2],xmm5[3],xmm2[3]
     4f3:      	movlhps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     4f6:      	movups	xmmword ptr [rdx + r10 + 0xa0], xmm4
     4ff:      	shufps	xmm1, xmm0, 0xff        # xmm1 = xmm1[3,3],xmm0[3,3]
     503:      	shufps	xmm2, xmm3, 0xff        # xmm2 = xmm2[3,3],xmm3[3,3]
     507:      	shufps	xmm1, xmm2, 0x22        # xmm1 = xmm1[2,0],xmm2[2,0]
     50b:      	movups	xmmword ptr [rdx + r10 + 0xe0], xmm1
     514:      	movss	xmm0, dword ptr [r9 + r10 - 0xc]
     51b:      	movss	xmm1, dword ptr [r9 + r10 - 0x4c]
     522:      	unpcklps	xmm1, xmm0              # xmm1 = xmm1[0],xmm0[0],xmm1[1],xmm0[1]
     525:      	movss	xmm2, dword ptr [r9 + r10 - 0x8c]
     52f:      	movss	xmm0, dword ptr [r9 + r10 - 0xcc]
     539:      	unpcklps	xmm0, xmm2              # xmm0 = xmm0[0],xmm2[0],xmm0[1],xmm2[1]
     53c:      	movlhps	xmm0, xmm1              # xmm0 = xmm0[0],xmm1[0]
     53f:      	movss	xmm1, dword ptr [r9 + r10 - 0xc8]
     549:      	movss	xmm3, dword ptr [r9 + r10 - 0xc4]
     553:      	movss	xmm2, dword ptr [r9 + r10 - 0xc0]
     55d:      	movss	xmm4, dword ptr [r9 + r10 - 0x8]
     564:      	movss	xmm5, dword ptr [r9 + r10 - 0x48]
     56b:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     56e:      	movss	xmm4, dword ptr [r9 + r10 - 0x88]
     578:      	unpcklps	xmm1, xmm4              # xmm1 = xmm1[0],xmm4[0],xmm1[1],xmm4[1]
     57b:      	movlhps	xmm1, xmm5              # xmm1 = xmm1[0],xmm5[0]
     57e:      	movss	xmm4, dword ptr [r9 + r10 - 0x4]
     585:      	movss	xmm5, dword ptr [r9 + r10 - 0x44]
     58c:      	unpcklps	xmm5, xmm4              # xmm5 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     58f:      	movss	xmm4, dword ptr [r9 + r10 - 0x84]
     599:      	unpcklps	xmm3, xmm4              # xmm3 = xmm3[0],xmm4[0],xmm3[1],xmm4[1]
     59c:      	movlhps	xmm3, xmm5              # xmm3 = xmm3[0],xmm5[0]
     59f:      	movaps	xmm4, xmm0
     5a2:      	mulps	xmm4, xmm0
     5a5:      	movaps	xmm5, xmm1
     5a8:      	mulps	xmm5, xmm1
     5ab:      	addps	xmm5, xmm4
     5ae:      	movaps	xmm4, xmm3
     5b1:      	mulps	xmm4, xmm3
     5b4:      	addps	xmm4, xmm5
     5b7:      	movss	xmm5, dword ptr [r9 + r10]
     5bd:      	movss	xmm6, dword ptr [r9 + r10 - 0x40]
     5c4:      	unpcklps	xmm6, xmm5              # xmm6 = xmm6[0],xmm5[0],xmm6[1],xmm5[1]
     5c7:      	movss	xmm5, dword ptr [r9 + r10 - 0x80]
     5ce:      	unpcklps	xmm2, xmm5              # xmm2 = xmm2[0],xmm5[0],xmm2[1],xmm5[1]
     5d1:      	movlhps	xmm2, xmm6              # xmm2 = xmm2[0],xmm6[0]
     5d4:      	movaps	xmm5, xmm2
     5d7:      	mulps	xmm5, xmm2
     5da:      	addps	xmm5, xmm4
     5dd:      	sqrtps	xmm4, xmm5
     5e0:      	divps	xmm0, xmm4
     5e3:      	divps	xmm1, xmm4
     5e6:      	divps	xmm3, xmm4
     5e9:      	divps	xmm2, xmm4
     5ec:      	movaps	xmm4, xmm2
     5ef:      	movlhps	xmm4, xmm3              # xmm4 = xmm4[0],xmm3[0]
     5f2:      	movaps	xmm5, xmm0
     5f5:      	unpcklps	xmm5, xmm1              # xmm5 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     5f8:      	shufps	xmm5, xmm4, 0x24        # xmm5 = xmm5[0,1],xmm4[2,0]
     5fc:      	movups	xmmword ptr [rdx + r10 + 0x30], xmm5
     602:      	movaps	xmm4, xmm1
     605:      	shufps	xmm4, xmm0, 0x11        # xmm4 = xmm4[1,0],xmm0[1,0]
     609:      	movaps	xmm5, xmm2
     60c:      	shufps	xmm5, xmm3, 0x11        # xmm5 = xmm5[1,0],xmm3[1,0]
     610:      	shufps	xmm4, xmm5, 0x22        # xmm4 = xmm4[2,0],xmm5[2,0]
     614:      	movups	xmmword ptr [rdx + r10 + 0x70], xmm4
     61a:      	movaps	xmm4, xmm0
     61d:      	unpckhps	xmm4, xmm1              # xmm4 = xmm4[2],xmm1[2],xmm4[3],xmm1[3]
     620:      	movaps	xmm5, xmm3
     623:      	unpckhps	xmm5, xmm2              # xmm5 = xmm5[2],xmm2[2],xmm5[3],xmm2[3]
     626:      	movlhps	xmm4, xmm5              # xmm4 = xmm4[0],xmm5[0]
     629:      	movups	xmmword ptr [rdx + r10 + 0xb0], xmm4
     632:      	shufps	xmm1, xmm0, 0xff        # xmm1 = xmm1[3,3],xmm0[3,3]
     636:      	shufps	xmm2, xmm3, 0xff        # xmm2 = xmm2[3,3],xmm3[3,3]
     63a:      	shufps	xmm1, xmm2, 0x22        # xmm1 = xmm1[2,0],xmm2[2,0]
     63e:      	movups	xmmword ptr [rdx + r10 + 0xf0], xmm1
     647:      	add	r10, 0x100
     64e:      	add	r11, -0x4
     652:      	jne	0x170 <mag_normalizedx_Quatf4_independent+0x170>
     658:      	cmp	r8, rax
     65b:      	je	0x147 <mag_normalizedx_Quatf4_independent+0x147>
     661:      	jmp	0x3d <mag_normalizedx_Quatf4_independent+0x3d>

